"""Quản lý nguồn dữ liệu đầu vào: Google Drive API v3 (OAuth2) & thư mục Local.

Hỗ trợ quét đệ quy cấu trúc:
    [Thư mục cha] / [Mã sản phẩm] / _raw_original / [*.jpg, *.png, *.webp]
Tự động bỏ qua file không phải ảnh (vd: expected_files.txt) và phát hiện
ảnh trùng lặp hoàn toàn trong cùng một thư mục `_raw_original` bằng MD5.
"""

from __future__ import annotations

import hashlib
import io
import json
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


def resolve_upload_folders(
    upload_format: Any = None,
    export_cfg: dict[str, Any] | None = None,
) -> tuple[str, list[tuple[str, str]]]:
    """Chuẩn hóa `upload_format` (fallback về `export.output_format` hoặc `'both'`).

    Trả về: `(effective_fmt, [(fmt_key, folder_name), ...])`.
    """
    export_cfg = export_cfg or {}
    raw = str(upload_format or "").strip().lower()
    if not raw:
        raw = str(export_cfg.get("output_format", "both") or "both").strip().lower()

    if raw in ("jpg", "jpeg", "social"):
        fmt = "jpg"
    elif raw in ("webp", "web"):
        fmt = "webp"
    else:
        fmt = "both"

    social_name = str(export_cfg.get("social_folder_name", "_output_social"))
    web_name = str(export_cfg.get("web_folder_name", "_output_web"))
    specs: list[tuple[str, str]] = []
    if fmt in ("both", "jpg"):
        specs.append(("jpg", social_name))
    if fmt in ("both", "webp"):
        specs.append(("webp", web_name))
    return fmt, specs


def format_upload_status(fmt_outcomes: dict[str, str]) -> str:
    """Chuyển kết quả upload theo từng định dạng sang nhãn trạng thái cho CSV."""
    if not fmt_outcomes:
        return ""
    values = set(fmt_outcomes.values())
    if "error" in values:
        return "Upload Error"
    jpg_up = fmt_outcomes.get("jpg") in ("created", "updated")
    webp_up = fmt_outcomes.get("webp") in ("created", "updated")
    if jpg_up and webp_up:
        return "Uploaded: Both"
    if jpg_up:
        return "Uploaded: JPG"
    if webp_up:
        return "Uploaded: WebP"
    if any(v in ("created", "updated") for v in values):
        return "Uploaded: Both"
    if "skipped_md5" in values:
        return "Skipped (Same MD5)"
    return ""


def _iter_output_files(
    local_out_dir: Path,
    folder_name: str,
    web_folder_name: str = "_output_web",
    social_folder_name: str = "_output_social",
) -> list[Path]:
    """Liệt kê file hợp lệ trong thư mục output (lọc đúng đuôi theo loại thư mục)."""
    if not local_out_dir.is_dir():
        return []
    files = sorted(p for p in local_out_dir.iterdir() if p.is_file())
    if folder_name == social_folder_name:
        return [p for p in files if p.suffix.lower() in (".jpg", ".jpeg")]
    if folder_name == web_folder_name:
        return [p for p in files if p.suffix.lower() == ".webp"]
    return files


def token_has_required_scopes(token_file: str | Path, required_scopes: list[str]) -> bool:
    """Kiểm tra trực tiếp field `scopes` lưu trong `token.json` có đủ quyền yêu cầu không.

    Tránh bẫy `Credentials.from_authorized_user_file(path, scopes)` có thể ghi đè
    danh sách scopes hiển thị thay vì phản ánh đúng quyền thực tế đã cấp.
    """
    path = Path(token_file)
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        granted = set(data.get("scopes") or [])
    except Exception:
        return False

    # Scope đầy đủ `drive` bao hàm luôn `drive.readonly`
    full_drive = "https://www.googleapis.com/auth/drive"
    if full_drive in granted:
        return True
    return set(required_scopes).issubset(granted)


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
            if not token_has_required_scopes(self.token_file, self.scopes):
                logger.warning(
                    "File '%s' chưa có đủ quyền %s (đang là token chỉ đọc). "
                    "Sẽ mở trình duyệt để xác thực lại quyền ghi/upload...",
                    self.token_file,
                    self.scopes,
                )
                creds = None
            else:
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
        progress_cb: Optional[Callable[[str], None]] = None,
        return_details: bool = False,
        web_folder_name: str = "_output_web",
        social_folder_name: str = "_output_social",
    ) -> int | dict[str, Any]:
        """Upload các thư mục kết quả (_output_social / _output_web) ngược lên Drive.

        - Kiểm tra quyền `canAddChildren` trước khi tạo thư mục/upload.
        - Smart Sync chống tạo file trùng:
          * Chưa có file cùng tên (`trashed = false`) -> `files().create()`
          * Đã có và khớp `md5Checksum` -> bỏ qua (`skipped_md5`)
          * Đã có nhưng khác `md5Checksum` -> `files().update()` ghi đè file cũ
        - Nếu thiếu thư mục/file ở local (lệch định dạng), bỏ qua nhẹ nhàng kèm cảnh báo.
        """
        details: dict[str, Any] = {
            "uploaded_files": 0,
            "created_files": 0,
            "updated_files": 0,
            "skipped_md5": 0,
            "errors": 0,
            "error_details": [],
            "warnings": [],
            "file_statuses": {},
        }
        if not batch.remote_product_folder_id:
            return details if return_details else 0

        from googleapiclient.http import MediaFileUpload

        service = self.authenticate()

        # Kiểm tra quyền ghi vào thư mục sản phẩm
        meta = self._execute_with_retry(
            lambda: service.files()
            .get(
                fileId=batch.remote_product_folder_id,
                fields="name, capabilities(canAddChildren)",
                supportsAllDrives=True,
            )
            .execute(),
            f"kiểm tra quyền ghi Drive cho {batch.product_folder}",
        )
        caps = meta.get("capabilities", {}) or {}
        if caps.get("canAddChildren") is False:
            raise PermissionError(
                f"Tài khoản không có quyền Chỉnh sửa / Upload (canAddChildren=False) "
                f"vào thư mục Drive '{batch.product_folder}' ({batch.remote_product_folder_id})."
            )

        for folder_name in output_folder_names:
            local_out_dir = batch.product_dir / folder_name
            files_to_sync = _iter_output_files(
                local_out_dir,
                folder_name,
                web_folder_name=web_folder_name,
                social_folder_name=social_folder_name,
            )
            if not files_to_sync:
                warn_msg = (
                    f"Bỏ qua upload '{batch.product_folder}/{folder_name}': "
                    "không tìm thấy file phù hợp ở local."
                )
                logger.warning("%s", warn_msg)
                details["warnings"].append(warn_msg)
                continue

            fmt_key = (
                "webp"
                if folder_name == web_folder_name
                else ("jpg" if folder_name == social_folder_name else folder_name)
            )
            remote_out_id = self._get_or_create_subfolder(
                batch.remote_product_folder_id, folder_name
            )
            existing = {
                str(c.get("name")): (str(c.get("id")), (c.get("md5Checksum") or "").lower())
                for c in self.list_children(remote_out_id)
                if c.get("mimeType") != DRIVE_FOLDER_MIME
            }

            for file_path in files_to_sync:
                label = f"{batch.product_folder}/{folder_name}/{file_path.name}"
                try:
                    local_md5 = compute_md5(file_path)
                    if file_path.name in existing:
                        file_id, remote_md5 = existing[file_path.name]
                        if remote_md5 and remote_md5 == local_md5:
                            details["skipped_md5"] += 1
                            details["file_statuses"].setdefault(file_path.stem, {})[fmt_key] = "skipped_md5"
                            logger.debug("Bỏ qua upload (khớp MD5 trên Drive): %s", label)
                            continue
                        mime_type = (
                            "image/webp" if file_path.suffix.lower() == ".webp" else "image/jpeg"
                        )
                        if progress_cb:
                            progress_cb(f"Đang cập nhật lên Drive: {label}")
                        media = MediaFileUpload(str(file_path), mimetype=mime_type, resumable=True)
                        self._execute_with_retry(
                            lambda fid=file_id, m=media: service.files()
                            .update(fileId=fid, media_body=m, supportsAllDrives=True)
                            .execute(),
                            f"cập nhật {file_path.name} lên Drive",
                        )
                        details["updated_files"] += 1
                        details["uploaded_files"] += 1
                        details["file_statuses"].setdefault(file_path.stem, {})[fmt_key] = "updated"
                    else:
                        mime_type = (
                            "image/webp" if file_path.suffix.lower() == ".webp" else "image/jpeg"
                        )
                        if progress_cb:
                            progress_cb(f"Đang upload lên Drive: {label}")
                        media = MediaFileUpload(str(file_path), mimetype=mime_type, resumable=True)
                        body = {"name": file_path.name, "parents": [remote_out_id]}
                        self._execute_with_retry(
                            lambda b=body, m=media: service.files()
                            .create(body=b, media_body=m, fields="id", supportsAllDrives=True)
                            .execute(),
                            f"upload {file_path.name} lên Drive",
                        )
                        details["created_files"] += 1
                        details["uploaded_files"] += 1
                        details["file_statuses"].setdefault(file_path.stem, {})[fmt_key] = "created"
                except Exception as exc:
                    details["errors"] += 1
                    details["error_details"].append(f"{label}: {exc}")
                    details["file_statuses"].setdefault(file_path.stem, {})[fmt_key] = "error"
                    logger.error("Lỗi upload '%s': %s", label, exc)

        if details["skipped_md5"] or details["updated_files"]:
            logger.info(
                "Drive upload (%s): tạo mới %d, cập nhật %d, bỏ qua %d file khớp MD5.",
                batch.product_folder,
                details["created_files"],
                details["updated_files"],
                details["skipped_md5"],
            )
        return details if return_details else int(details["uploaded_files"])

    def upload_local_outputs_only(
        self,
        local_root: str | Path,
        drive_url_or_id: str,
        output_folder_names: list[str] | None = None,
        dry_run: bool = False,
        dry_run_limit: int = 1,
        create_missing_folders: bool = False,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        status_cb: Optional[Callable[[str], None]] = None,
        web_folder_name: str = "_output_web",
        social_folder_name: str = "_output_social",
    ) -> dict[str, Any]:
        """Chỉ upload các thư mục kết quả đã xử lý sẵn ở local lên Drive (Smart Sync).

        Không tải ảnh gốc, không chạy tách nền/AI. Tự động bỏ qua file khớp MD5,
        ghi đè (`files().update()`) nếu khác MD5, và cảnh báo nhẹ nhàng nếu lệch định dạng.
        """
        local_base = Path(local_root).expanduser().resolve()
        if not local_base.exists():
            raise FileNotFoundError(f"Thư mục local chứa ảnh đã xử lý không tồn tại: {local_base}")

        out_names = list(output_folder_names) if output_folder_names else [social_folder_name, web_folder_name]
        out_name_set = set(out_names)
        known_out_set = out_name_set | {web_folder_name, social_folder_name}
        skip_walk = known_out_set | {self.raw_folder_name, "__pycache__", ".git"}

        # 1. Tìm các thư mục sản phẩm local có chứa thư mục output theo đúng định dạng đang chọn
        local_products: list[tuple[str, Path]] = []
        if any(_iter_output_files(local_base / on, on, web_folder_name, social_folder_name) for on in out_names):
            local_products.append((local_base.name, local_base))
        else:
            for dirpath, dirnames, _ in os.walk(local_base):
                cur = Path(dirpath)
                has_output = any(
                    d in out_name_set
                    and bool(_iter_output_files(cur / d, d, web_folder_name, social_folder_name))
                    for d in dirnames
                )
                if has_output and cur != local_base:
                    rel_name = cur.relative_to(local_base).as_posix()
                    local_products.append((rel_name, cur))
                    dirnames[:] = []
                else:
                    dirnames[:] = sorted(d for d in dirnames if d not in skip_walk and not d.startswith("."))

        local_products.sort(key=lambda item: item[0].lower())
        if dry_run and dry_run_limit > 0:
            local_products = local_products[:dry_run_limit]

        # Tính tổng số file cần kiểm tra/upload
        total_files = 0
        for _, prod_dir in local_products:
            for on in out_names:
                total_files += len(
                    _iter_output_files(prod_dir / on, on, web_folder_name, social_folder_name)
                )

        result: dict[str, Any] = {
            "total_folders": len(local_products),
            "matched_folders": 0,
            "unmatched_folders": [],
            "total_files": total_files,
            "uploaded_files": 0,
            "created_files": 0,
            "updated_files": 0,
            "skipped_md5": 0,
            "errors": 0,
            "error_details": [],
            "warnings": [],
            "file_records": [],
        }

        if not local_products or total_files == 0:
            warn_msg = (
                f"Không tìm thấy file ảnh hợp lệ trong {out_names} tại '{local_base}' "
                "(kiểm tra lại định dạng Upload so với định dạng đã xuất)."
            )
            logger.warning("%s", warn_msg)
            result["warnings"].append(warn_msg)
            if status_cb:
                status_cb(warn_msg)
            return result

        # 2. Xác thực & lập map thư mục con trực tiếp trên Google Drive đích
        root_folder_id = extract_drive_folder_id(drive_url_or_id)
        if status_cb:
            status_cb(f"Đang quét danh sách thư mục trên Google Drive ({root_folder_id})...")
        service = self.authenticate()

        from googleapiclient.http import MediaFileUpload

        remote_children = self.list_children(root_folder_id)
        remote_map: dict[str, str] = {
            _sanitize_path_segment(str(c.get("name", ""))).lower(): str(c["id"])
            for c in remote_children
            if c.get("mimeType") == DRIVE_FOLDER_MIME
        }

        done = 0
        for product_rel, prod_dir in local_products:
            leaf_name = prod_dir.name
            remote_prod_id = remote_map.get(_sanitize_path_segment(leaf_name).lower())

            if not remote_prod_id:
                if create_missing_folders:
                    remote_prod_id = self._get_or_create_subfolder(root_folder_id, leaf_name)
                    remote_map[_sanitize_path_segment(leaf_name).lower()] = remote_prod_id
                else:
                    result["unmatched_folders"].append(product_rel)
                    logger.warning("Không tìm thấy thư mục tương ứng trên Drive cho '%s'.", product_rel)
                    for on in out_names:
                        done += len(
                            _iter_output_files(prod_dir / on, on, web_folder_name, social_folder_name)
                        )
                    if progress_cb:
                        progress_cb(done, total_files, f"Bỏ qua (không khớp trên Drive): {product_rel}")
                    continue

            # Kiểm tra quyền ghi vào thư mục sản phẩm trên Drive
            try:
                meta = self._execute_with_retry(
                    lambda rid=remote_prod_id: service.files()
                    .get(
                        fileId=rid,
                        fields="name, capabilities(canAddChildren)",
                        supportsAllDrives=True,
                    )
                    .execute(),
                    f"kiểm tra quyền ghi Drive cho {product_rel}",
                )
                caps = meta.get("capabilities", {}) or {}
                if caps.get("canAddChildren") is False:
                    raise PermissionError(
                        f"Thư mục '{product_rel}' ({remote_prod_id}) chỉ có quyền xem (canAddChildren=False)."
                    )
            except Exception as exc:
                result["errors"] += 1
                result["error_details"].append(f"{product_rel}: {exc}")
                logger.error("Lỗi quyền Drive ở '%s': %s", product_rel, exc)
                for on in out_names:
                    for fp in _iter_output_files(prod_dir / on, on, web_folder_name, social_folder_name):
                        done += 1
                        result["file_records"].append(
                            {
                                "product_folder": product_rel,
                                "output_basename": fp.stem,
                                "upload_status": "Upload Error",
                                "web_size_kb": round(fp.stat().st_size / 1024.0, 2) if on == web_folder_name else "",
                                "social_size_kb": round(fp.stat().st_size / 1024.0, 2) if on == social_folder_name else "",
                                "warnings": "upload_permission_error",
                                "notes": str(exc),
                            }
                        )
                if progress_cb:
                    progress_cb(done, total_files, f"Lỗi quyền: {product_rel}")
                continue

            result["matched_folders"] += 1
            prod_outcomes: dict[str, dict[str, str]] = {}
            prod_sizes: dict[str, dict[str, float]] = {}
            prod_notes: dict[str, list[str]] = {}

            for on in out_names:
                local_out_dir = prod_dir / on
                files_to_sync = _iter_output_files(
                    local_out_dir, on, web_folder_name, social_folder_name
                )
                if not files_to_sync:
                    warn_msg = (
                        f"Bỏ qua '{product_rel}/{on}': không có file phù hợp để upload."
                    )
                    logger.warning("%s", warn_msg)
                    result["warnings"].append(warn_msg)
                    continue

                fmt_key = (
                    "webp"
                    if on == web_folder_name
                    else ("jpg" if on == social_folder_name else on)
                )

                try:
                    remote_out_id = self._get_or_create_subfolder(remote_prod_id, on)
                    existing = {
                        str(c.get("name")): (str(c.get("id")), (c.get("md5Checksum") or "").lower())
                        for c in self.list_children(remote_out_id)
                        if c.get("mimeType") != DRIVE_FOLDER_MIME
                    }
                except Exception as exc:
                    result["errors"] += 1
                    result["error_details"].append(f"{product_rel}/{on}: {exc}")
                    logger.error("Lỗi tạo/đọc thư mục '%s/%s': %s", product_rel, on, exc)
                    for fp in files_to_sync:
                        prod_outcomes.setdefault(fp.stem, {})[fmt_key] = "error"
                        prod_notes.setdefault(fp.stem, []).append(str(exc))
                        done += 1
                    if progress_cb:
                        progress_cb(done, total_files, f"Lỗi thư mục: {product_rel}/{on}")
                    continue

                for file_path in files_to_sync:
                    label = f"{product_rel}/{on}/{file_path.name}"
                    prod_sizes.setdefault(file_path.stem, {})[fmt_key] = round(
                        file_path.stat().st_size / 1024.0, 2
                    )
                    try:
                        local_md5 = compute_md5(file_path)
                        if file_path.name in existing:
                            file_id, remote_md5 = existing[file_path.name]
                            if remote_md5 and remote_md5 == local_md5:
                                result["skipped_md5"] += 1
                                prod_outcomes.setdefault(file_path.stem, {})[fmt_key] = "skipped_md5"
                                done += 1
                                if progress_cb:
                                    progress_cb(done, total_files, f"Bỏ qua (đã có MD5): {label}")
                                continue
                            mime_type = (
                                "image/webp" if file_path.suffix.lower() == ".webp" else "image/jpeg"
                            )
                            if status_cb:
                                status_cb(f"Đang cập nhật: {label}")
                            media = MediaFileUpload(str(file_path), mimetype=mime_type, resumable=True)
                            self._execute_with_retry(
                                lambda fid=file_id, m=media: service.files()
                                .update(fileId=fid, media_body=m, supportsAllDrives=True)
                                .execute(),
                                f"cập nhật {label} lên Drive",
                            )
                            result["updated_files"] += 1
                            result["uploaded_files"] += 1
                            prod_outcomes.setdefault(file_path.stem, {})[fmt_key] = "updated"
                            prod_notes.setdefault(file_path.stem, []).append(f"updated_{fmt_key}")
                        else:
                            mime_type = (
                                "image/webp" if file_path.suffix.lower() == ".webp" else "image/jpeg"
                            )
                            if status_cb:
                                status_cb(f"Đang upload: {label}")
                            media = MediaFileUpload(str(file_path), mimetype=mime_type, resumable=True)
                            body = {"name": file_path.name, "parents": [remote_out_id]}
                            self._execute_with_retry(
                                lambda b=body, m=media: service.files()
                                .create(body=b, media_body=m, fields="id", supportsAllDrives=True)
                                .execute(),
                                f"upload {label} lên Drive",
                            )
                            result["created_files"] += 1
                            result["uploaded_files"] += 1
                            prod_outcomes.setdefault(file_path.stem, {})[fmt_key] = "created"
                            prod_notes.setdefault(file_path.stem, []).append(f"created_{fmt_key}")
                    except Exception as exc:
                        result["errors"] += 1
                        result["error_details"].append(f"{label}: {exc}")
                        prod_outcomes.setdefault(file_path.stem, {})[fmt_key] = "error"
                        prod_notes.setdefault(file_path.stem, []).append(str(exc))
                        logger.error("Lỗi upload '%s': %s", label, exc)
                    finally:
                        done += 1
                        if progress_cb:
                            progress_cb(done, total_files, label)

            for stem in sorted(prod_outcomes.keys()):
                outcomes = prod_outcomes[stem]
                sizes = prod_sizes.get(stem, {})
                result["file_records"].append(
                    {
                        "product_folder": product_rel,
                        "output_basename": stem,
                        "upload_status": format_upload_status(outcomes),
                        "web_size_kb": sizes.get("webp", ""),
                        "social_size_kb": sizes.get("jpg", ""),
                        "warnings": "",
                        "notes": "; ".join(prod_notes.get(stem, [])),
                    }
                )

        logger.info(
            "Upload-only hoàn tất: folders=%d/%d, created=%d, updated=%d, skipped_md5=%d, errors=%d",
            result["matched_folders"],
            result["total_folders"],
            result["created_files"],
            result["updated_files"],
            result["skipped_md5"],
            result["errors"],
        )
        return result
