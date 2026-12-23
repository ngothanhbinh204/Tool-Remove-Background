"""Quản lý nguồn dữ liệu đầu vào: Google Drive API v3 (OAuth2) & thư mục Local.

Hỗ trợ quét đệ quy cấu trúc:
    [Thư mục cha] / [Mã sản phẩm] / _raw_original / [*.jpg, *.png, *.webp]
Tự động bỏ qua file không phải ảnh (vd: expected_files.txt) và phát hiện
ảnh trùng lặp hoàn toàn trong cùng một thư mục `_raw_original` bằng MD5.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, urlparse

logger = logging.getLogger(__name__)

DRIVE_FOLDER_MIME = "application/vnd.google-apps.folder"
_DRIVE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{10,}$")
_FOLDER_PATH_RE = re.compile(r"/(?:folders|file/d)/([A-Za-z0-9_-]{10,})")
_COPY_SUFFIX_RE = re.compile(r"(?:\(\d+\)|[\s_-]+copy(?:\s*\d+)?)$", re.IGNORECASE)


@dataclass
class ImageItem:
    """Thông tin một file ảnh trong thư mục `_raw_original`."""

    product_folder: str
    product_dir: Path
    source_path: Path
    original_filename: str
    md5: str
    duplicate_of: Optional[str] = None
    drive_file_id: Optional[str] = None
    remote_product_folder_id: Optional[str] = None


@dataclass
class ProductBatch:
    """Một thư mục sản phẩm kèm danh sách ảnh gốc và file bị bỏ qua."""

    product_folder: str
    product_dir: Path
    raw_dir: Path
    items: list[ImageItem] = field(default_factory=list)
    skipped_non_images: list[str] = field(default_factory=list)
    remote_product_folder_id: Optional[str] = None


def extract_drive_folder_id(url_or_id: str) -> str:
    """Trích xuất Google Drive Folder ID từ URL chia sẻ hoặc ID trực tiếp.

    Hỗ trợ các dạng:
    - https://drive.google.com/drive/folders/<ID>
    - https://drive.google.com/drive/u/0/folders/<ID>?usp=sharing
    - https://drive.google.com/open?id=<ID>
    - https://drive.google.com/drive/folders/<ID>/...
    - <ID> trực tiếp (>= 10 ký tự hợp lệ)
    """
    value = (url_or_id or "").strip()
    if not value:
        raise ValueError("URL hoặc Folder ID Google Drive đang để trống.")

    if _DRIVE_ID_RE.match(value):
        return value

    parsed = urlparse(value)
    if parsed.scheme in ("http", "https") and "google.com" in parsed.netloc.lower():
        match = _FOLDER_PATH_RE.search(parsed.path)
        if match:
            return match.group(1)

        query_params = parse_qs(parsed.query)
        if "id" in query_params and query_params["id"]:
            candidate = query_params["id"][0].strip()
            if _DRIVE_ID_RE.match(candidate):
                return candidate

    # Thử tìm trực tiếp pattern /folders/<id> kể cả khi thiếu scheme
    match = _FOLDER_PATH_RE.search(value)
    if match:
        return match.group(1)

    raise ValueError(
        f"Không thể trích xuất Google Drive Folder ID từ: {url_or_id!r}. "
        "Hãy nhập URL dạng https://drive.google.com/drive/folders/<ID> hoặc ID trực tiếp."
    )


def compute_md5(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Tính MD5 hash của một file theo từng chunk để tiết kiệm RAM."""
    digest = hashlib.md5()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def normalize_extensions(allowed_extensions: list[str] | set[str]) -> set[str]:
    """Chuẩn hóa danh sách phần mở rộng sang chữ thường có dấu chấm đầu."""
    result: set[str] = set()
    for ext in allowed_extensions:
        clean = ext.strip().lower()
        if not clean:
            continue
        if not clean.startswith("."):
            clean = "." + clean
        result.add(clean)
    return result


def is_supported_image(filename: str, allowed_extensions: set[str]) -> bool:
    """Kiểm tra file có phải ảnh hợp lệ không (bỏ qua file ẩn/tạm và file .txt)."""
    name = filename.strip()
    if not name or name.startswith(".") or name.startswith("~"):
        return False
    ext = Path(name).suffix.lower()
    return ext in allowed_extensions


def _sanitize_path_segment(name: str) -> str:
    """Loại bỏ ký tự không hợp lệ cho tên thư mục/file trên Windows."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name.strip())
    return cleaned.rstrip(" .") or "unnamed"


def image_priority_sort_key(filename: str) -> tuple[int, int, str]:
    """Khóa sắp xếp ưu tiên trong từng thư mục `_raw_original`:

    0: chứa "hero" (ưu tiên cao nhất, vd: `*-01-hero*`)
    1: chứa "spec"
    2: chứa "application"
    3: các ảnh còn lại (swatch / jar / packshot)
    """
    lower = filename.lower()
    if "hero" in lower:
        bucket = 0
    elif "spec" in lower:
        bucket = 1
    elif "application" in lower:
        bucket = 2
    else:
        bucket = 3
    copy_penalty = 1 if _COPY_SUFFIX_RE.search(Path(filename).stem.strip()) else 0
    return (bucket, copy_penalty, lower)


def deduplicate_folder_images(
    entries: list[dict[str, Any]],
    product_folder: str,
    product_dir: Path,
    enable_md5: bool = True,
    remote_product_folder_id: Optional[str] = None,
) -> list[ImageItem]:
    """Khử trùng lặp MD5 bên trong một thư mục `_raw_original`.

    entries: danh sách dict có khóa:
        - path (Path)
        - name (str)
        - md5 (Optional[str])
        - drive_file_id (Optional[str])
    """
    sorted_entries = sorted(
        entries,
        key=lambda e: (
            1 if _COPY_SUFFIX_RE.search(Path(str(e["name"])).stem.strip()) else 0,
            len(Path(str(e["name"])).stem),
            str(e["name"]).lower(),
        ),
    )
    seen_hashes: dict[str, str] = {}
    items: list[ImageItem] = []

    for entry in sorted_entries:
        path: Path = entry["path"]
        name: str = entry["name"]
        md5_val: str = entry.get("md5") or compute_md5(path)
        duplicate_of: Optional[str] = None

        if enable_md5:
            if md5_val in seen_hashes:
                duplicate_of = seen_hashes[md5_val]
            else:
                seen_hashes[md5_val] = name

        items.append(
            ImageItem(
                product_folder=product_folder,
                product_dir=product_dir,
                source_path=path,
                original_filename=name,
                md5=md5_val,
                duplicate_of=duplicate_of,
                drive_file_id=entry.get("drive_file_id"),
                remote_product_folder_id=remote_product_folder_id,
            )
        )

    # Sau khi khử trùng lặp (ưu tiên tên sạch trước), sắp xếp lại theo thứ tự nghiệp vụ:
    # hero -> spec -> application -> các ảnh hũ/khác
    items.sort(key=lambda it: image_priority_sort_key(it.original_filename))
    return items


class LocalScanner:
    """Quét đệ quy thư mục Local (hoặc Google Drive for Desktop)."""

    def __init__(
        self,
        raw_folder_name: str = "_raw_original",
        allowed_extensions: list[str] | set[str] | None = None,
        deduplicate_md5: bool = True,
        ignore_dir_names: set[str] | None = None,
        allow_direct_folder_fallback: bool = True,
    ) -> None:
        self.raw_folder_name = raw_folder_name
        self.allowed_extensions = normalize_extensions(
            allowed_extensions or [".jpg", ".jpeg", ".png", ".webp"]
        )
        self.deduplicate_md5 = deduplicate_md5
        self.allow_direct_folder_fallback = allow_direct_folder_fallback
        self.ignore_dir_names = ignore_dir_names or {
            "_output_web",
            "_output_social",
            "__pycache__",
            ".git",
        }

    def scan(
        self,
        local_root: str | Path,
        dry_run: bool = False,
        dry_run_limit: int = 1,
        hero_only: bool = False,
    ) -> list[ProductBatch]:
        root = Path(local_root).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Thư mục nguồn Local không tồn tại: {root}")
        if not root.is_dir():
            raise NotADirectoryError(f"Đường dẫn nguồn không phải thư mục: {root}")

        raw_dirs: list[Path] = []
        for dirpath, dirnames, _ in os.walk(root):
            # Bỏ qua thư mục đầu ra & thư mục hệ thống để không quét thừa
            dirnames[:] = sorted(
                d for d in dirnames if d not in self.ignore_dir_names and not d.startswith(".")
            )
            if self.raw_folder_name in dirnames:
                raw_dirs.append(Path(dirpath) / self.raw_folder_name)
                # Không đi sâu tiếp vào bên trong _raw_original
                dirnames.remove(self.raw_folder_name)

        raw_dirs.sort(key=lambda p: str(p.parent.relative_to(root) if p.parent != root else p.parent.name).lower())

        using_direct_fallback = False
        if not raw_dirs and self.allow_direct_folder_fallback:
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = sorted(
                    d for d in dirnames if d not in self.ignore_dir_names and not d.startswith(".")
                )
                if any(is_supported_image(fname, self.allowed_extensions) for fname in filenames):
                    raw_dirs.append(Path(dirpath))
            raw_dirs.sort(
                key=lambda p: str(p.relative_to(root) if p != root else p.name).lower()
            )
            if raw_dirs:
                using_direct_fallback = True
                logger.info(
                    "LocalScanner: không thấy '%s', chuyển sang chế độ quét trực tiếp (%d thư mục chứa ảnh).",
                    self.raw_folder_name,
                    len(raw_dirs),
                )

        if dry_run and dry_run_limit > 0:
            raw_dirs = raw_dirs[:dry_run_limit]

        batches: list[ProductBatch] = []
        for raw_dir in raw_dirs:
            product_dir = raw_dir if using_direct_fallback else raw_dir.parent
            if product_dir == root:
                product_folder = product_dir.name
            else:
                product_folder = product_dir.relative_to(root).as_posix()

            entries: list[dict[str, Any]] = []
            skipped_non_images: list[str] = []

            for child in sorted(raw_dir.iterdir(), key=lambda p: p.name.lower()):
                if not child.is_file():
                    continue
                if not is_supported_image(child.name, self.allowed_extensions):
                    skipped_non_images.append(child.name)
                    continue
                if hero_only and "hero" not in child.name.lower():
                    continue
                entries.append({"path": child, "name": child.name, "md5": None})

            items = deduplicate_folder_images(
                entries=entries,
                product_folder=product_folder,
                product_dir=product_dir,
                enable_md5=self.deduplicate_md5,
            )

            batches.append(
                ProductBatch(
                    product_folder=product_folder,
                    product_dir=product_dir,
                    raw_dir=raw_dir,
                    items=items,
                    skipped_non_images=skipped_non_images,
                )
            )

        logger.info(
            "LocalScanner: tìm thấy %d thư mục '%s' trong %s (dry_run=%s).",
            len(batches),
            self.raw_folder_name,
            root,
            dry_run,
        )
        return batches


class GoogleDriveHandler:
    """Quét và tải ảnh từ Google Drive API v3 qua OAuth2 (tránh giới hạn của gdown)."""

    def __init__(
        self,
        credentials_file: str | Path = "credentials.json",
        token_file: str | Path = "token.json",
        scopes: list[str] | None = None,
        max_retries: int = 3,
        chunk_size_mb: int = 8,
        raw_folder_name: str = "_raw_original",
        allowed_extensions: list[str] | set[str] | None = None,
        deduplicate_md5: bool = True,
        allow_direct_folder_fallback: bool = True,
        service: Any = None,
    ) -> None:
        self.credentials_file = Path(credentials_file)
        self.token_file = Path(token_file)
        self.scopes = scopes or ["https://www.googleapis.com/auth/drive.readonly"]
        self.max_retries = max(1, int(max_retries))
        self.chunk_size_bytes = max(1, int(chunk_size_mb)) * 1024 * 1024
        self.raw_folder_name = raw_folder_name
        self.allowed_extensions = normalize_extensions(
            allowed_extensions or [".jpg", ".jpeg", ".png", ".webp"]
        )
        self.deduplicate_md5 = deduplicate_md5
        self.allow_direct_folder_fallback = allow_direct_folder_fallback
        self.service = service

    def authenticate(self) -> Any:
        """Xác thực OAuth2 và trả về đối tượng Google Drive API v3 service."""
        if self.service is not None:
            return self.service

        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build

        creds: Optional[Credentials] = None
        if self.token_file.exists():
            try:
                creds = Credentials.from_authorized_user_file(str(self.token_file), self.scopes)
            except Exception as exc:
                logger.warning("Không đọc được %s (%s). Sẽ xác thực lại.", self.token_file, exc)
                creds = None

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                try:
                    creds.refresh(Request())
                except Exception as exc:
                    logger.warning("Refresh token thất bại (%s). Sẽ mở đăng nhập lại.", exc)
                    creds = None

            if not creds or not creds.valid:
                if not self.credentials_file.exists():
                    raise FileNotFoundError(
                        f"Không tìm thấy file OAuth2 '{self.credentials_file}'. "
                        "Hãy tải OAuth Client ID (Desktop App) từ Google Cloud Console, "
                        "đổi tên thành 'credentials.json' và đặt cạnh main.py. "
                        "Xem hướng dẫn chi tiết trong README.md."
                    )
                flow = InstalledAppFlow.from_client_secrets_file(
                    str(self.credentials_file), self.scopes
                )
                creds = flow.run_local_server(port=0)

            self.token_file.parent.mkdir(parents=True, exist_ok=True)
            self.token_file.write_text(creds.to_json(), encoding="utf-8")

        self.service = build("drive", "v3", credentials=creds, cache_discovery=False)
        return self.service

    def _execute_with_retry(self, callable_fn: Callable[[], Any], description: str) -> Any:
        """Thực thi request API với exponential backoff khi gặp lỗi tạm thời."""
        last_exc: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return callable_fn()
            except Exception as exc:
                last_exc = exc
                status = getattr(getattr(exc, "resp", None), "status", None)
                retriable = status in (429, 500, 502, 503, 504) or isinstance(
                    exc, (TimeoutError, ConnectionError, OSError)
                )
                if not retriable or attempt == self.max_retries:
                    break
                wait_s = min(30.0, (2 ** (attempt - 1)) + random.uniform(0.1, 0.8))
                logger.warning(
                    "Lỗi %s (lần %d/%d): %s. Thử lại sau %.1fs...",
                    description,
                    attempt,
                    self.max_retries,
                    exc,
                    wait_s,
                )
                time.sleep(wait_s)
        raise RuntimeError(f"Thất bại khi {description}: {last_exc}") from last_exc

    def list_children(self, folder_id: str) -> list[dict[str, Any]]:
        """Liệt kê toàn bộ file và thư mục con trực tiếp (có xử lý pagination)."""
        service = self.authenticate()
        results: list[dict[str, Any]] = []
        page_token: Optional[str] = None
        query = f"'{folder_id}' in parents and trashed = false"

        while True:
            def _req() -> dict[str, Any]:
                return (
                    service.files()
                    .list(
                        q=query,
                        spaces="drive",
                        fields="nextPageToken, files(id, name, mimeType, size, md5Checksum)",
                        pageSize=200,
                        pageToken=page_token,
                        supportsAllDrives=True,
                        includeItemsFromAllDrives=True,
                    )
                    .execute()
                )

            response = self._execute_with_retry(_req, f"liệt kê thư mục Drive {folder_id}")
            results.extend(response.get("files", []))
            page_token = response.get("nextPageToken")
            if not page_token:
                break

        return results

    def _download_file(self, file_id: str, dest_path: Path, expected_md5: Optional[str] = None) -> None:
        """Tải một file từ Drive xuống dest_path (bỏ qua nếu local đã khớp MD5)."""
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if expected_md5 and dest_path.exists() and dest_path.stat().st_size > 0:
            try:
                if compute_md5(dest_path) == expected_md5.lower():
                    logger.debug("Bỏ qua tải lại (khớp MD5): %s", dest_path.name)
                    return
            except OSError:
                pass

        from googleapiclient.http import MediaIoBaseDownload

        service = self.authenticate()
        tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")

        def _do_download() -> None:
            request = service.files().get_media(fileId=file_id, supportsAllDrives=True)
            with io.FileIO(str(tmp_path), "wb") as fh:
                downloader = MediaIoBaseDownload(fh, request, chunksize=self.chunk_size_bytes)
                done = False
                while not done:
                    _, done = downloader.next_chunk()

        try:
            self._execute_with_retry(_do_download, f"tải file Drive {dest_path.name}")
            os.replace(tmp_path, dest_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def _discover_raw_folders(
        self,
        folder_id: str,
        rel_parts: list[str],
        discovered: list[dict[str, Any]],
        max_batches: Optional[int] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Duyệt đệ quy trên Google Drive để tìm thư mục `_raw_original`."""
        if max_batches is not None and len(discovered) >= max_batches:
            return

        children = self.list_children(folder_id)
        subfolders = sorted(
            [c for c in children if c.get("mimeType") == DRIVE_FOLDER_MIME],
            key=lambda x: str(x.get("name", "")).lower(),
        )

        # Kiểm tra xem thư mục hiện tại có chứa `_raw_original` không
        for sub in subfolders:
            if sub.get("name") == self.raw_folder_name:
                product_rel = "/".join(rel_parts) if rel_parts else _sanitize_path_segment(folder_id)
                if progress_cb:
                    progress_cb(f"Đã tìm thấy: {product_rel}/{self.raw_folder_name}")
                discovered.append(
                    {
                        "product_folder": product_rel,
                        "product_folder_id": folder_id,
                        "raw_folder_id": sub["id"],
                    }
                )
                if max_batches is not None and len(discovered) >= max_batches:
                    return
                break

        # Tiếp tục quét các thư mục con khác (bỏ qua _raw_original & _output_*)
        skip_names = {self.raw_folder_name, "_output_web", "_output_social"}
        for sub in subfolders:
            sub_name = str(sub.get("name", ""))
            if sub_name in skip_names or sub_name.startswith("."):
                continue
            self._discover_raw_folders(
                folder_id=sub["id"],
                rel_parts=rel_parts + [_sanitize_path_segment(sub_name)],
                discovered=discovered,
                max_batches=max_batches,
                progress_cb=progress_cb,
            )
            if max_batches is not None and len(discovered) >= max_batches:
                return

    def _discover_direct_image_folders(
        self,
        folder_id: str,
        rel_parts: list[str],
        discovered: list[dict[str, Any]],
        max_batches: Optional[int] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Fallback trên Drive: tìm thư mục chứa trực tiếp file ảnh khi không có `_raw_original`."""
        if max_batches is not None and len(discovered) >= max_batches:
            return

        children = self.list_children(folder_id)
        has_images = any(
            c.get("mimeType") != DRIVE_FOLDER_MIME
            and is_supported_image(str(c.get("name", "")), self.allowed_extensions)
            for c in children
        )
        if has_images:
            product_rel = "/".join(rel_parts) if rel_parts else _sanitize_path_segment(folder_id)
            if progress_cb:
                progress_cb(f"Đã tìm thấy (trực tiếp): {product_rel}")
            discovered.append(
                {
                    "product_folder": product_rel,
                    "product_folder_id": folder_id,
                    "raw_folder_id": folder_id,
                }
            )
            if max_batches is not None and len(discovered) >= max_batches:
                return

        subfolders = sorted(
            [c for c in children if c.get("mimeType") == DRIVE_FOLDER_MIME],
            key=lambda x: str(x.get("name", "")).lower(),
        )
        skip_names = {self.raw_folder_name, "_output_web", "_output_social"}
        for sub in subfolders:
            sub_name = str(sub.get("name", ""))
            if sub_name in skip_names or sub_name.startswith("."):
                continue
            self._discover_direct_image_folders(
                folder_id=sub["id"],
                rel_parts=rel_parts + [_sanitize_path_segment(sub_name)],
                discovered=discovered,
                max_batches=max_batches,
                progress_cb=progress_cb,
            )
            if max_batches is not None and len(discovered) >= max_batches:
                return

    def sync_drive_folder(
        self,
        url_or_id: str,
        local_workspace: str | Path,
        dry_run: bool = False,
        dry_run_limit: int = 1,
        hero_only: bool = False,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> list[ProductBatch]:
        """Quét và đồng bộ các thư mục `_raw_original` từ Google Drive về máy.

        Khi `dry_run=True`, sẽ dừng ngay sau khi phát hiện/tải đủ `dry_run_limit`
        thư mục sản phẩm đầu tiên thay vì tải toàn bộ 80+ thư mục.
        """
        root_folder_id = extract_drive_folder_id(url_or_id)
        workspace = Path(local_workspace).expanduser().resolve()
        workspace.mkdir(parents=True, exist_ok=True)

        self.authenticate()
        max_batches = dry_run_limit if (dry_run and dry_run_limit > 0) else None

        discovered: list[dict[str, Any]] = []
        self._discover_raw_folders(
            folder_id=root_folder_id,
            rel_parts=[],
            discovered=discovered,
            max_batches=max_batches,
            progress_cb=progress_cb,
        )
        if not discovered and self.allow_direct_folder_fallback:
            logger.info(
                "GoogleDriveHandler: không thấy '%s', chuyển sang quét trực tiếp thư mục chứa ảnh.",
                self.raw_folder_name,
            )
            self._discover_direct_image_folders(
                folder_id=root_folder_id,
                rel_parts=[],
                discovered=discovered,
                max_batches=max_batches,
                progress_cb=progress_cb,
            )

        batches: list[ProductBatch] = []
        for info in discovered:
            product_folder = info["product_folder"]
            product_folder_id = info["product_folder_id"]
            raw_folder_id = info["raw_folder_id"]

            product_dir = workspace / Path(*product_folder.split("/"))
            raw_dir = product_dir / self.raw_folder_name
            raw_dir.mkdir(parents=True, exist_ok=True)

            raw_children = self.list_children(raw_folder_id)
            entries: list[dict[str, Any]] = []
            skipped_non_images: list[str] = []

            # Theo dõi hash để không cần tải file trùng MD5 nếu Drive đã trả md5Checksum
            for child in sorted(raw_children, key=lambda x: str(x.get("name", "")).lower()):
                if child.get("mimeType") == DRIVE_FOLDER_MIME:
                    continue
                filename = _sanitize_path_segment(str(child.get("name", "")))
                if not is_supported_image(filename, self.allowed_extensions):
                    skipped_non_images.append(filename)
                    continue
                if hero_only and "hero" not in filename.lower():
                    continue

                dest_file = raw_dir / filename
                remote_md5 = child.get("md5Checksum")
                if progress_cb:
                    progress_cb(f"Đang tải: {product_folder}/{filename}")
                self._download_file(child["id"], dest_file, expected_md5=remote_md5)
                entries.append(
                    {
                        "path": dest_file,
                        "name": filename,
                        "md5": (remote_md5.lower() if remote_md5 else None),
                        "drive_file_id": child["id"],
                    }
                )

            items = deduplicate_folder_images(
                entries=entries,
                product_folder=product_folder,
                product_dir=product_dir,
                enable_md5=self.deduplicate_md5,
                remote_product_folder_id=product_folder_id,
            )

            batches.append(
                ProductBatch(
                    product_folder=product_folder,
                    product_dir=product_dir,
                    raw_dir=raw_dir,
                    items=items,
                    skipped_non_images=skipped_non_images,
                    remote_product_folder_id=product_folder_id,
                )
            )

        logger.info(
            "GoogleDriveHandler: đã đồng bộ %d thư mục sản phẩm từ Drive ID %s.",
            len(batches),
            root_folder_id,
        )
        return batches

    def _get_or_create_subfolder(self, parent_id: str, folder_name: str) -> str:
        """Tìm hoặc tạo mới thư mục con trên Google Drive (dùng khi upload_outputs=true)."""
        service = self.authenticate()
        for child in self.list_children(parent_id):
            if child.get("mimeType") == DRIVE_FOLDER_MIME and child.get("name") == folder_name:
                return str(child["id"])

        def _create() -> dict[str, Any]:
            metadata = {
                "name": folder_name,
                "mimeType": DRIVE_FOLDER_MIME,
                "parents": [parent_id],
            }
            return (
                service.files()
                .create(body=metadata, fields="id", supportsAllDrives=True)
                .execute()
            )

        created = self._execute_with_retry(_create, f"tạo thư mục Drive {folder_name}")
        return str(created["id"])

    def upload_product_outputs(
        self,
        batch: ProductBatch,
        output_folder_names: list[str],
    ) -> int:
        """Upload các thư mục kết quả (_output_web, _output_social) ngược lên Drive."""
        if not batch.remote_product_folder_id:
            return 0

        from googleapiclient.http import MediaFileUpload

        service = self.authenticate()
        uploaded_count = 0

        for folder_name in output_folder_names:
            local_out_dir = batch.product_dir / folder_name
            if not local_out_dir.exists():
                continue

            remote_out_id = self._get_or_create_subfolder(
                batch.remote_product_folder_id, folder_name
            )
            existing = {
                str(c.get("name")): str(c.get("id"))
                for c in self.list_children(remote_out_id)
                if c.get("mimeType") != DRIVE_FOLDER_MIME
            }

            for file_path in sorted(local_out_dir.iterdir()):
                if not file_path.is_file():
                    continue
                mime_type = (
                    "image/webp" if file_path.suffix.lower() == ".webp" else "image/jpeg"
                )
                media = MediaFileUpload(str(file_path), mimetype=mime_type, resumable=True)
                if file_path.name in existing:
                    file_id = existing[file_path.name]
                    self._execute_with_retry(
                        lambda fid=file_id, m=media: service.files()
                        .update(fileId=fid, media_body=m, supportsAllDrives=True)
                        .execute(),
                        f"cập nhật {file_path.name} lên Drive",
                    )
                else:
                    body = {"name": file_path.name, "parents": [remote_out_id]}
                    self._execute_with_retry(
                        lambda b=body, m=media: service.files()
                        .create(body=b, media_body=m, fields="id", supportsAllDrives=True)
                        .execute(),
                        f"upload {file_path.name} lên Drive",
                    )
                uploaded_count += 1

        return uploaded_count
