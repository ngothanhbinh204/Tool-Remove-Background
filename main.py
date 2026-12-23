"""Entry point CLI & bộ điều phối xử lý hàng loạt ảnh sản phẩm mỹ phẩm/nail.

Cách dùng nhanh:
    python main.py --mode local --input "D:/Data/Products" --dry-run
    python main.py --mode drive --input "https://drive.google.com/drive/folders/..." --size 1200
    python main.py --mode local --input "D:/Data/Products" --no-ai-upscale
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import yaml
from tqdm import tqdm

from drive_handler import (
    GoogleDriveHandler,
    ImageItem,
    LocalScanner,
    ProductBatch,
    format_upload_status,
    image_priority_sort_key,
    resolve_upload_folders,
)
from image_processor import ImagePipeline, normalize_output_format

logger = logging.getLogger(__name__)

REPORT_COLUMNS = [
    "timestamp",
    "product_folder",
    "original_filename",
    "output_basename",
    "original_size",
    "status",
    "bg_removed",
    "placement_mode",
    "upscaled",
    "upscale_factor",
    "web_size_kb",
    "social_size_kb",
    "upload_status",
    "warnings",
    "notes",
]


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Đọc file cấu hình YAML."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data


def _ensure_report_header(report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if not report_path.exists() or report_path.stat().st_size == 0:
        with open(report_path, "w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=REPORT_COLUMNS)
            writer.writeheader()
        return
    with open(report_path, "r", newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        existing_cols = reader.fieldnames or []
        if "upload_status" in existing_cols:
            return
        old_rows = list(reader)
    with open(report_path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        for r in old_rows:
            writer.writerow({col: r.get(col, "") for col in REPORT_COLUMNS})


def _append_report_row(report_path: Path, row: dict[str, Any]) -> None:
    _ensure_report_header(report_path)
    with open(report_path, "a", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=REPORT_COLUMNS)
        writer.writerow({col: row.get(col, "") for col in REPORT_COLUMNS})


def _update_report_upload_statuses(
    report_path: Path,
    updates: dict[tuple[str, str], str],
) -> None:
    """Cập nhật cột `upload_status` cho các dòng vừa upload trong processing_report.csv."""
    if not updates or not report_path.exists():
        return
    _ensure_report_header(report_path)
    with open(report_path, "r", newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    changed = False
    for r in rows:
        key = (r.get("product_folder", ""), r.get("output_basename", ""))
        if key in updates:
            r["upload_status"] = updates[key]
            changed = True
    if not changed:
        return
    with open(report_path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({col: r.get(col, "") for col in REPORT_COLUMNS})


@dataclass
class BatchSummary:
    """Tổng kết toàn bộ phiên chạy batch."""

    total_folders: int = 0
    total_images: int = 0
    success: int = 0
    skipped_resume: int = 0
    skipped_duplicate: int = 0
    skipped_non_images: int = 0
    errors: int = 0
    warnings_count: int = 0
    uploaded_files: int = 0
    upload_error: str = ""
    report_path: str = ""
    rows: list[dict[str, Any]] = field(default_factory=list)
    preview_pairs: list[dict[str, str]] = field(default_factory=list)


class BatchProcessor:
    """Điều phối quét dữ liệu, kiểm tra Resume/MD5, chạy pipeline và xuất CSV."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = copy.deepcopy(config)
        self.input_cfg = self.config.get("input", {})
        self.drive_cfg = self.config.get("drive", {})
        self.exec_cfg = self.config.get("execution", {})
        self.export_cfg = self.config.get("export", {})
        self.pipeline = ImagePipeline(self.config)

    def discover_batches(
        self,
        status_cb: Optional[Callable[[str], None]] = None,
    ) -> list[ProductBatch]:
        """Quét nguồn dữ liệu theo mode 'local' hoặc 'drive'."""
        mode = str(self.input_cfg.get("mode", "local")).lower()
        raw_folder_name = str(self.input_cfg.get("raw_folder_name", "_raw_original"))
        allowed_ext = list(self.input_cfg.get("allowed_extensions", [".jpg", ".jpeg", ".png", ".webp"]))
        dedup_md5 = bool(self.input_cfg.get("deduplicate_md5", True))
        allow_direct_fallback = bool(self.input_cfg.get("allow_direct_folder_fallback", True))
        dry_run = bool(self.exec_cfg.get("dry_run", False))
        dry_run_limit = int(self.exec_cfg.get("dry_run_folder_limit", 1))
        hero_only = bool(self.exec_cfg.get("hero_only", False))

        if mode == "local":
            local_root = self.input_cfg.get("local_root", "")
            if status_cb:
                status_cb(f"Đang quét thư mục Local: {local_root} ...")
            scanner = LocalScanner(
                raw_folder_name=raw_folder_name,
                allowed_extensions=allowed_ext,
                deduplicate_md5=dedup_md5,
                allow_direct_folder_fallback=allow_direct_fallback,
            )
            return scanner.scan(
                local_root=local_root,
                dry_run=dry_run,
                dry_run_limit=dry_run_limit,
                hero_only=hero_only,
            )

        if mode == "drive":
            drive_url = str(self.input_cfg.get("drive_folder_url", "")).strip()
            download_dir = str(self.input_cfg.get("drive_download_dir", "./drive_downloads"))
            configured_scopes = list(
                self.drive_cfg.get("scopes", ["https://www.googleapis.com/auth/drive.readonly"])
            )
            if bool(self.drive_cfg.get("upload_outputs", False)):
                full_drive_scope = "https://www.googleapis.com/auth/drive"
                if full_drive_scope not in configured_scopes:
                    configured_scopes = [full_drive_scope]
            handler = GoogleDriveHandler(
                credentials_file=self.drive_cfg.get("credentials_file", "credentials.json"),
                token_file=self.drive_cfg.get("token_file", "token.json"),
                scopes=configured_scopes,
                max_retries=int(self.drive_cfg.get("max_retries", 3)),
                chunk_size_mb=int(self.drive_cfg.get("chunk_size_mb", 8)),
                raw_folder_name=raw_folder_name,
                allowed_extensions=allowed_ext,
                deduplicate_md5=dedup_md5,
                allow_direct_folder_fallback=allow_direct_fallback,
            )
            return handler.sync_drive_folder(
                url_or_id=drive_url,
                local_workspace=download_dir,
                dry_run=dry_run,
                dry_run_limit=dry_run_limit,
                hero_only=hero_only,
                progress_cb=status_cb,
            )

        raise ValueError(f"Chế độ input.mode không hợp lệ: {mode!r} (chỉ hỗ trợ 'local' hoặc 'drive').")

    def _is_already_exported(self, item: ImageItem) -> tuple[bool, str, Path, Path]:
        basename, web_path, social_path = self.pipeline.get_output_paths(
            product_dir=item.product_dir,
            original_filename=item.original_filename,
        )
        fmt = normalize_output_format(self.export_cfg.get("output_format", "both"))
        need_web = fmt in ("both", "webp")
        need_social = fmt in ("both", "jpg")
        web_ok = (not need_web) or (web_path.exists() and web_path.stat().st_size > 0)
        social_ok = (not need_social) or (social_path.exists() and social_path.stat().st_size > 0)
        return web_ok and social_ok, basename, web_path, social_path

    def run(
        self,
        batches: Optional[list[ProductBatch]] = None,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        status_cb: Optional[Callable[[str], None]] = None,
        stop_check: Optional[Callable[[], bool]] = None,
        use_tqdm: bool = False,
    ) -> BatchSummary:
        """Chạy pipeline trên toàn bộ batch ảnh và xuất `processing_report.csv`."""
        if batches is None:
            batches = self.discover_batches(status_cb=status_cb)

        resume = bool(self.exec_cfg.get("resume", True))
        report_path = Path(str(self.exec_cfg.get("report_path", "processing_report.csv")))
        _ensure_report_header(report_path)

        hero_only = bool(self.exec_cfg.get("hero_only", False))
        all_items: list[tuple[ProductBatch, ImageItem]] = []
        skipped_non_images_total = 0
        for batch in batches:
            skipped_non_images_total += len(batch.skipped_non_images)
            sorted_items = sorted(
                batch.items,
                key=lambda it: image_priority_sort_key(it.original_filename),
            )
            for item in sorted_items:
                if hero_only and "hero" not in item.original_filename.lower():
                    continue
                all_items.append((batch, item))

        summary = BatchSummary(
            total_folders=len(batches),
            total_images=len(all_items),
            skipped_non_images=skipped_non_images_total,
            report_path=str(report_path.resolve()),
        )

        if not all_items:
            if status_cb:
                status_cb("Không tìm thấy file ảnh hợp lệ nào trong các thư mục _raw_original.")
            return summary

        iterator: Any = enumerate(all_items, start=1)
        if use_tqdm:
            iterator = tqdm(iterator, total=len(all_items), desc="Processing images", unit="img")

        for idx, (batch, item) in iterator:
            if stop_check and stop_check():
                if status_cb:
                    status_cb("Đã dừng theo yêu cầu người dùng. Có thể chạy lại với Resume.")
                break

            label = f"[{idx}/{len(all_items)}] {item.product_folder}/{item.original_filename}"
            if progress_cb:
                progress_cb(idx - 1, len(all_items), label)

            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            basename, existing_web, existing_social = self.pipeline.get_output_paths(
                item.product_dir, item.original_filename
            )

            # 1. Bỏ qua ảnh trùng lặp hoàn toàn (MD5) trong cùng thư mục _raw_original
            if item.duplicate_of:
                row = {
                    "timestamp": now_str,
                    "product_folder": item.product_folder,
                    "original_filename": item.original_filename,
                    "output_basename": basename,
                    "original_size": "",
                    "status": "Skipped",
                    "bg_removed": "N/A",
                    "placement_mode": "N/A",
                    "upscaled": "N/A",
                    "upscale_factor": "",
                    "web_size_kb": "",
                    "social_size_kb": "",
                    "warnings": "",
                    "notes": f"duplicate_md5_of:{item.duplicate_of}",
                }
                _append_report_row(report_path, row)
                summary.rows.append(row)
                summary.skipped_duplicate += 1
                if progress_cb:
                    progress_cb(idx, len(all_items), f"Bỏ qua trùng MD5: {label}")
                continue

            # 2. Resume: bỏ qua ảnh đã xuất thành công theo định dạng đang chọn
            if resume:
                already_done, _, web_p, social_p = self._is_already_exported(item)
                if already_done:
                    fmt = normalize_output_format(self.export_cfg.get("output_format", "both"))
                    need_web = fmt in ("both", "webp")
                    need_social = fmt in ("both", "jpg")
                    row = {
                        "timestamp": now_str,
                        "product_folder": item.product_folder,
                        "original_filename": item.original_filename,
                        "output_basename": basename,
                        "original_size": "",
                        "status": "Skipped",
                        "bg_removed": "N/A",
                        "placement_mode": "N/A",
                        "upscaled": "N/A",
                        "upscale_factor": "",
                        "web_size_kb": round(web_p.stat().st_size / 1024.0, 2) if (need_web and web_p.exists()) else "",
                        "social_size_kb": round(social_p.stat().st_size / 1024.0, 2) if (need_social and social_p.exists()) else "",
                        "warnings": "",
                        "notes": "resume_already_exported",
                    }
                    _append_report_row(report_path, row)
                    summary.rows.append(row)
                    summary.skipped_resume += 1
                    if progress_cb:
                        progress_cb(idx, len(all_items), f"Bỏ qua (Resume): {label}")
                    continue

            # 3. Thực thi Image Pipeline
            res = None
            try:
                res = self.pipeline.process_image(
                    source_path=item.source_path,
                    product_dir=item.product_dir,
                    original_filename=item.original_filename,
                    is_hero=("hero" in item.original_filename.lower()),
                )
                row = {
                    "timestamp": now_str,
                    "product_folder": item.product_folder,
                    "original_filename": item.original_filename,
                    "output_basename": res.output_basename,
                    "original_size": res.original_size,
                    "status": res.status,
                    "bg_removed": res.bg_removed,
                    "placement_mode": res.placement_mode,
                    "upscaled": res.upscaled,
                    "upscale_factor": res.upscale_factor,
                    "web_size_kb": res.web_size_kb if res.web_path else "",
                    "social_size_kb": res.social_size_kb if res.social_path else "",
                    "warnings": "; ".join(res.warnings),
                    "notes": "; ".join(res.notes),
                }
                summary.success += 1
                if res.warnings:
                    summary.warnings_count += 1
                preview_out = (
                    res.web_path
                    if (res.web_path and res.web_path.exists())
                    else (res.social_path if (res.social_path and res.social_path.exists()) else None)
                )
                if preview_out is not None:
                    is_web_preview = res.web_path is not None and preview_out == res.web_path
                    summary.preview_pairs.append(
                        {
                            "product_folder": item.product_folder,
                            "original_filename": item.original_filename,
                            "original_path": str(item.source_path),
                            "output_path": str(preview_out),
                            "output_label": (
                                "Kết quả Web (_output_web .webp)"
                                if is_web_preview
                                else "Kết quả Social (_output_social .jpg)"
                            ),
                            "social_path": str(res.social_path) if res.social_path else "",
                            "placement_mode": res.placement_mode,
                            "bg_removed": res.bg_removed,
                            "web_size_kb": str(res.web_size_kb) if res.web_path else "",
                            "social_size_kb": str(res.social_size_kb) if res.social_path else "",
                            "warnings": "; ".join(res.warnings),
                        }
                    )
            except Exception as exc:
                logger.exception("Lỗi xử lý ảnh %s: %s", item.source_path, exc)
                row = {
                    "timestamp": now_str,
                    "product_folder": item.product_folder,
                    "original_filename": item.original_filename,
                    "output_basename": basename,
                    "original_size": "",
                    "status": "Error",
                    "bg_removed": "",
                    "placement_mode": "",
                    "upscaled": "",
                    "upscale_factor": "",
                    "web_size_kb": "",
                    "social_size_kb": "",
                    "warnings": "processing_failed",
                    "notes": str(exc),
                }
                summary.errors += 1
            finally:
                # Giải phóng bộ nhớ RAM ngay sau mỗi ảnh khi chạy hàng loạt 80+ folder
                del res
                gc.collect()

            _append_report_row(report_path, row)
            summary.rows.append(row)
            if progress_cb:
                progress_cb(idx, len(all_items), label)

        # Giải phóng toàn bộ ONNX session khỏi RAM sau khi kết thúc batch (đặc biệt quan trọng trên Streamlit)
        self.pipeline.bg_remover.release_sessions()
        gc.collect()

        # Tùy chọn upload ngược lên Google Drive nếu bật drive.upload_outputs = true
        if (
            str(self.input_cfg.get("mode", "local")).lower() == "drive"
            and bool(self.drive_cfg.get("upload_outputs", False))
        ):
            web_name = str(self.export_cfg.get("web_folder_name", "_output_web"))
            social_name = str(self.export_cfg.get("social_folder_name", "_output_social"))
            _, upload_specs = resolve_upload_folders(
                self.drive_cfg.get("upload_format"), self.export_cfg
            )
            out_folders = [folder_name for _, folder_name in upload_specs]
            status_updates: dict[tuple[str, str], str] = {}
            upload_errors: list[str] = []

            try:
                upload_scopes = list(
                    self.drive_cfg.get("scopes", ["https://www.googleapis.com/auth/drive"])
                )
                if "https://www.googleapis.com/auth/drive" not in upload_scopes:
                    upload_scopes = ["https://www.googleapis.com/auth/drive"]
                uploader = GoogleDriveHandler(
                    credentials_file=self.drive_cfg.get("credentials_file", "credentials.json"),
                    token_file=self.drive_cfg.get("token_file", "token.json"),
                    scopes=upload_scopes,
                    max_retries=int(self.drive_cfg.get("max_retries", 3)),
                )
                for batch in batches:
                    if status_cb:
                        status_cb(f"Đang upload kết quả lên Drive: {batch.product_folder} ...")
                    try:
                        details = uploader.upload_product_outputs(
                            batch,
                            out_folders,
                            progress_cb=status_cb,
                            return_details=True,
                            web_folder_name=web_name,
                            social_folder_name=social_name,
                        )
                        if isinstance(details, dict):
                            summary.uploaded_files += int(details.get("uploaded_files", 0))
                            for stem, outcomes in details.get("file_statuses", {}).items():
                                status_updates[(batch.product_folder, stem)] = format_upload_status(outcomes)
                            if details.get("error_details"):
                                upload_errors.extend(details["error_details"])
                        else:
                            summary.uploaded_files += int(details)
                    except Exception as b_exc:
                        upload_errors.append(f"{batch.product_folder}: {b_exc}")
                        logger.warning("Upload ngược lên Drive thất bại (%s): %s", batch.product_folder, b_exc)
                        for r in summary.rows:
                            if r.get("product_folder") == batch.product_folder and r.get("status") == "Success":
                                status_updates[(batch.product_folder, r.get("output_basename", ""))] = "Upload Error"
            except Exception as exc:
                upload_errors.append(str(exc))
                logger.warning("Upload ngược lên Drive thất bại: %s", exc)

            if upload_errors:
                summary.upload_error = " | ".join(upload_errors[:5])
            if status_updates:
                for r in summary.rows:
                    key = (r.get("product_folder", ""), r.get("output_basename", ""))
                    if key in status_updates:
                        r["upload_status"] = status_updates[key]
                _update_report_upload_statuses(report_path, status_updates)

        return summary


def apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Ghi đè cấu hình từ các tham số dòng lệnh CLI."""
    cfg = copy.deepcopy(config)
    cfg.setdefault("input", {})
    cfg.setdefault("background_removal", {})
    cfg.setdefault("placement", {})
    cfg.setdefault("upscale_sharpen", {})
    cfg.setdefault("export", {})
    cfg.setdefault("execution", {})

    if args.mode:
        cfg["input"]["mode"] = args.mode
    if args.input:
        mode = cfg["input"].get("mode", "local")
        if mode == "drive":
            cfg["input"]["drive_folder_url"] = args.input
        else:
            cfg["input"]["local_root"] = args.input
    if args.size:
        cfg["placement"]["canvas_size"] = int(args.size)
    if args.dry_run:
        cfg["execution"]["dry_run"] = True
    if args.dry_run_limit is not None:
        cfg["execution"]["dry_run_folder_limit"] = int(args.dry_run_limit)
    if args.no_ai_upscale:
        cfg["upscale_sharpen"]["enable_ai_upscale"] = False
    elif args.ai_upscale:
        cfg["upscale_sharpen"]["enable_ai_upscale"] = True
    if args.no_resume or args.force:
        cfg["execution"]["resume"] = False
    if args.model:
        cfg["background_removal"]["primary_model"] = args.model
    if args.hero_model:
        cfg["background_removal"]["hero_model"] = args.hero_model
    if args.no_force_hero_bg:
        cfg["background_removal"]["force_remove_bg_hero"] = False
    if args.no_skip_lifestyle:
        cfg["background_removal"]["skip_lifestyle_and_hard_shadow"] = False
    if args.no_skip_tight_gaps:
        cfg["background_removal"]["auto_skip_tight_gaps_moody_bg"] = False
    if args.format:
        cfg["export"]["output_format"] = normalize_output_format(args.format)
    if args.upload_format:
        cfg.setdefault("drive", {})
        cfg["drive"]["upload_format"] = normalize_output_format(args.upload_format)
    if args.no_hand_protection:
        cfg["background_removal"]["human_hand_protection"] = False
    if args.remove_dark_bg:
        cfg["background_removal"]["keep_dark_background"] = False
    if args.hero_only:
        cfg["execution"]["hero_only"] = True
    if args.edge_smoothness is not None:
        cfg["background_removal"]["edge_smoothness"] = max(0.0, min(2.0, float(args.edge_smoothness)))
    if args.upload_drive:
        cfg.setdefault("drive", {})
        cfg["drive"]["upload_outputs"] = True
        cfg["drive"]["scopes"] = ["https://www.googleapis.com/auth/drive"]
    elif args.no_upload_drive:
        cfg.setdefault("drive", {})
        cfg["drive"]["upload_outputs"] = False
    if args.report:
        cfg["execution"]["report_path"] = args.report

    return cfg


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Batch processing pipeline cho ảnh sản phẩm mỹ phẩm/nail từ Google Drive hoặc Local."
    )
    parser.add_argument("--config", default="config.yaml", help="Đường dẫn file cấu hình YAML.")
    parser.add_argument("--mode", choices=["local", "drive"], help="Nguồn dữ liệu: local hoặc drive.")
    parser.add_argument(
        "--input",
        help="Đường dẫn thư mục Local (mode=local) hoặc URL/ID thư mục Google Drive (mode=drive).",
    )
    parser.add_argument(
        "--size",
        type=int,
        help="Kích thước đầu ra vuông 1:1 (vd: 1080, 1200, 1440).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chế độ chạy thử: chỉ xử lý thư mục sản phẩm đầu tiên.",
    )
    parser.add_argument(
        "--dry-run-limit",
        type=int,
        default=None,
        help="Số thư mục xử lý khi bật --dry-run (mặc định theo config.yaml là 1).",
    )
    parser.add_argument(
        "--no-ai-upscale",
        action="store_true",
        help="Tắt AI Upscale (dùng Lanczos nhanh hơn trên máy không có GPU).",
    )
    parser.add_argument(
        "--ai-upscale",
        action="store_true",
        help="Bắt buộc bật AI Upscale (Real-ESRGAN).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Chạy lại toàn bộ kể cả các ảnh đã xuất trước đó.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bí danh của --no-resume (ghi đè file đầu ra cũ).",
    )
    parser.add_argument(
        "--model",
        help="Ghi đè model tách nền chính (vd: isnet-general-use, birefnet-general-lite, birefnet-general).",
    )
    parser.add_argument(
        "--hero-model",
        help="Ghi đè model tách nền riêng cho ảnh hero (mặc định: birefnet-general-lite).",
    )
    parser.add_argument(
        "--no-force-hero-bg",
        action="store_true",
        help="Tắt ép buộc tách nền cho ảnh hero (cho phép áp dụng Keep Dark BG / Lifestyle Crop).",
    )
    parser.add_argument(
        "--no-skip-lifestyle",
        action="store_true",
        help="Tắt tự động bỏ qua tách nền cho ảnh Lifestyle/Cluttered và bóng đổ đậm.",
    )
    parser.add_argument(
        "--no-skip-tight-gaps",
        action="store_true",
        help="Tắt tự động bỏ qua/hủy tách nền cho ảnh bàn tay nền xám đậm hoặc khe ngón tay hẹp.",
    )
    parser.add_argument(
        "--format",
        choices=["both", "jpg", "webp"],
        default=None,
        help="Định dạng đầu ra: both (JPG + WebP), jpg (chỉ JPG), webp (chỉ WebP).",
    )
    parser.add_argument(
        "--upload-format",
        choices=["both", "jpg", "webp"],
        default=None,
        help="Định dạng khi upload lên Google Drive: both (JPG + WebP), jpg (chỉ JPG), webp (chỉ WebP).",
    )
    parser.add_argument(
        "--no-hand-protection",
        action="store_true",
        help="Tắt chế độ bảo vệ bàn tay/cổ tay (Nhánh B) trên nền xám sáng studio.",
    )
    parser.add_argument(
        "--remove-dark-bg",
        action="store_true",
        help="Tắt Keep Dark Background (buộc chạy tách nền AI cả với ảnh hũ nền đen Nhánh A).",
    )
    parser.add_argument(
        "--hero-only",
        action="store_true",
        help="Hero Only Mode: chỉ quét và xử lý các ảnh chứa từ khóa 'hero'.",
    )
    parser.add_argument(
        "--edge-smoothness",
        type=float,
        default=None,
        help="Độ mịn viền khử răng cưa từ 0.0 đến 2.0 (mặc định theo config.yaml là 1.0).",
    )
    parser.add_argument(
        "--upload-drive",
        action="store_true",
        help="Bắt buộc upload kết quả (_output_web & _output_social) ngược lên Google Drive.",
    )
    parser.add_argument(
        "--no-upload-drive",
        action="store_true",
        help="Tắt upload kết quả ngược lên Google Drive (chỉ lưu local).",
    )
    parser.add_argument(
        "--upload-only",
        action="store_true",
        help="Chỉ upload _output_web và _output_social đã xử lý sẵn ở local lên Google Drive (không chạy AI).",
    )
    parser.add_argument(
        "--local-dir",
        default=None,
        help="Thư mục local chứa ảnh đã xử lý khi dùng --upload-only (mặc định theo config input.drive_download_dir).",
    )
    parser.add_argument(
        "--report",
        help="Đường dẫn file báo cáo CSV đầu ra (mặc định: processing_report.csv).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Hiển thị log chi tiết mức DEBUG.",
    )
    return parser


def run_upload_only(
    config: dict[str, Any],
    local_dir: str | Path,
    drive_url: str,
    dry_run: bool = False,
    dry_run_limit: int = 1,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    status_cb: Optional[Callable[[str], None]] = None,
    use_tqdm: bool = False,
) -> dict[str, Any]:
    """Chạy riêng luồng upload `_output_web` & `_output_social` có sẵn lên Google Drive."""
    drive_cfg = config.get("drive", {})
    export_cfg = config.get("export", {})
    input_cfg = config.get("input", {})
    exec_cfg = config.get("execution", {})

    handler = GoogleDriveHandler(
        credentials_file=drive_cfg.get("credentials_file", "credentials.json"),
        token_file=drive_cfg.get("token_file", "token.json"),
        scopes=["https://www.googleapis.com/auth/drive"],
        max_retries=int(drive_cfg.get("max_retries", 3)),
        chunk_size_mb=int(drive_cfg.get("chunk_size_mb", 8)),
        raw_folder_name=str(input_cfg.get("raw_folder_name", "_raw_original")),
    )
    web_name = str(export_cfg.get("web_folder_name", "_output_web"))
    social_name = str(export_cfg.get("social_folder_name", "_output_social"))
    eff_fmt, upload_specs = resolve_upload_folders(drive_cfg.get("upload_format"), export_cfg)
    out_folders = [folder_name for _, folder_name in upload_specs]

    pbar = None
    last_done = 0

    def _wrapped_progress(done: int, total: int, label: str) -> None:
        nonlocal pbar, last_done
        if use_tqdm:
            if pbar is None and total > 0:
                pbar = tqdm(total=total, desc="Uploading to Drive", unit="file")
            if pbar is not None:
                delta = done - last_done
                if delta > 0:
                    pbar.update(delta)
                last_done = done
                pbar.set_postfix_str(label[-40:])
        if progress_cb:
            progress_cb(done, total, label)

    try:
        res = handler.upload_local_outputs_only(
            local_root=local_dir,
            drive_url_or_id=drive_url,
            output_folder_names=out_folders,
            dry_run=dry_run,
            dry_run_limit=dry_run_limit,
            progress_cb=_wrapped_progress,
            status_cb=status_cb,
            web_folder_name=web_name,
            social_folder_name=social_name,
        )
        res["upload_format"] = eff_fmt
        report_path = Path(str(exec_cfg.get("report_path", "processing_report.csv")))
        if res.get("file_records"):
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            _ensure_report_header(report_path)
            for rec in res["file_records"]:
                _append_report_row(
                    report_path,
                    {
                        "timestamp": now_str,
                        "product_folder": rec.get("product_folder", ""),
                        "original_filename": "",
                        "output_basename": rec.get("output_basename", ""),
                        "original_size": "",
                        "status": "UploadOnly",
                        "bg_removed": "N/A",
                        "placement_mode": "N/A",
                        "upscaled": "N/A",
                        "upscale_factor": "",
                        "web_size_kb": rec.get("web_size_kb", ""),
                        "social_size_kb": rec.get("social_size_kb", ""),
                        "upload_status": rec.get("upload_status", ""),
                        "warnings": rec.get("warnings", ""),
                        "notes": rec.get("notes", ""),
                    },
                )
        res["report_path"] = str(report_path.resolve())
        return res
    finally:
        if pbar is not None:
            pbar.close()


def print_upload_summary(res: dict[str, Any]) -> None:
    print("\n" + "=" * 68)
    print("TỔNG KẾT UPLOAD LÊN GOOGLE DRIVE (UPLOAD-ONLY)")
    print("=" * 68)
    print(f"Định dạng Upload            : {res.get('upload_format', 'both')}")
    print(f"Tổng thư mục sản phẩm local : {res['total_folders']}")
    print(f"Thư mục khớp trên Drive     : {res['matched_folders']}")
    print(f"Tổng file output            : {res['total_files']}")
    print(f"  - Đã upload mới           : {res.get('created_files', 0)}")
    print(f"  - Đã ghi đè (cập nhật)    : {res.get('updated_files', 0)}")
    print(f"  - Bỏ qua (khớp MD5)       : {res['skipped_md5']}")
    print(f"  - Lỗi (Errors)            : {res['errors']}")
    if res.get("warnings"):
        print(f"Cảnh báo ({len(res['warnings'])}):")
        for w in res["warnings"][:10]:
            print(f"  - {w}")
    if res["unmatched_folders"]:
        print(f"Thư mục không thấy trên Drive ({len(res['unmatched_folders'])}): {', '.join(res['unmatched_folders'][:10])}")
    if res["error_details"]:
        print("Chi tiết lỗi:")
        for err in res["error_details"][:10]:
            print(f"  - {err}")
    print("=" * 68)


def print_summary(summary: BatchSummary) -> None:
    print("\n" + "=" * 68)
    print("TỔNG KẾT XỬ LÝ HÀNG LOẠT")
    print("=" * 68)
    print(f"Tổng thư mục sản phẩm đã quét : {summary.total_folders}")
    print(f"Tổng file ảnh hợp lệ          : {summary.total_images}")
    print(f"  - Thành công (Success)      : {summary.success}")
    print(f"  - Bỏ qua (Resume)           : {summary.skipped_resume}")
    print(f"  - Bỏ qua (Trùng MD5)        : {summary.skipped_duplicate}")
    print(f"  - Lỗi (Error)               : {summary.errors}")
    print(f"File không phải ảnh đã bỏ qua : {summary.skipped_non_images}")
    print(f"Ảnh có cảnh báo (Warnings)    : {summary.warnings_count}")
    if summary.uploaded_files:
        print(f"Đã upload ngược lên Drive     : {summary.uploaded_files}")
    if summary.upload_error:
        print(f"Lỗi upload Drive              : {summary.upload_error}")
    print(f"Báo cáo CSV                   : {summary.report_path}")
    print("=" * 68)


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        config = load_config(args.config)
        config = apply_cli_overrides(config, args)

        if args.upload_only:
            local_dir = args.local_dir or str(config.get("input", {}).get("drive_download_dir", "./drive_downloads"))
            drive_url = args.input or str(config.get("input", {}).get("drive_folder_url", "")).strip()
            if not drive_url:
                raise ValueError("Chưa có URL/ID thư mục Google Drive đích (truyền --input hoặc cấu hình input.drive_folder_url).")
            res = run_upload_only(
                config=config,
                local_dir=local_dir,
                drive_url=drive_url,
                dry_run=bool(config.get("execution", {}).get("dry_run", False)),
                dry_run_limit=int(config.get("execution", {}).get("dry_run_folder_limit", 1)),
                status_cb=lambda msg: logger.info("%s", msg),
                use_tqdm=True,
            )
            print_upload_summary(res)
            return 1 if res["errors"] > 0 and res["uploaded_files"] == 0 else 0

        processor = BatchProcessor(config)
        summary = processor.run(
            status_cb=lambda msg: logger.info("%s", msg),
            use_tqdm=True,
        )
        print_summary(summary)
        return 1 if summary.errors > 0 and summary.success == 0 else 0
    except KeyboardInterrupt:
        logger.warning("Đã hủy bởi người dùng (Ctrl+C). Bạn có thể chạy lại để Resume.")
        return 130
    except Exception as exc:
        logger.error("Lỗi nghiêm trọng: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
