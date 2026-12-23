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
    image_priority_sort_key,
)
from image_processor import ImagePipeline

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


def _append_report_row(report_path: Path, row: dict[str, Any]) -> None:
    _ensure_report_header(report_path)
    with open(report_path, "a", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=REPORT_COLUMNS)
        writer.writerow({col: row.get(col, "") for col in REPORT_COLUMNS})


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
            handler = GoogleDriveHandler(
                credentials_file=self.drive_cfg.get("credentials_file", "credentials.json"),
                token_file=self.drive_cfg.get("token_file", "token.json"),
                scopes=list(
                    self.drive_cfg.get("scopes", ["https://www.googleapis.com/auth/drive.readonly"])
                ),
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
        exists = (
            web_path.exists()
            and web_path.stat().st_size > 0
            and social_path.exists()
            and social_path.stat().st_size > 0
        )
        return exists, basename, web_path, social_path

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

            # 2. Resume: bỏ qua ảnh đã xuất thành công cả 2 bản Web & Social
            if resume:
                already_done, _, web_p, social_p = self._is_already_exported(item)
                if already_done:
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
                        "web_size_kb": round(web_p.stat().st_size / 1024.0, 2),
                        "social_size_kb": round(social_p.stat().st_size / 1024.0, 2),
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
                    "web_size_kb": res.web_size_kb,
                    "social_size_kb": res.social_size_kb,
                    "warnings": "; ".join(res.warnings),
                    "notes": "; ".join(res.notes),
                }
                summary.success += 1
                if res.warnings:
                    summary.warnings_count += 1
                if res.web_path and res.web_path.exists():
                    summary.preview_pairs.append(
                        {
                            "product_folder": item.product_folder,
                            "original_filename": item.original_filename,
                            "original_path": str(item.source_path),
                            "output_path": str(res.web_path),
                            "social_path": str(res.social_path) if res.social_path else "",
                            "placement_mode": res.placement_mode,
                            "bg_removed": res.bg_removed,
                            "web_size_kb": str(res.web_size_kb),
                            "social_size_kb": str(res.social_size_kb),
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
            try:
                uploader = GoogleDriveHandler(
                    credentials_file=self.drive_cfg.get("credentials_file", "credentials.json"),
                    token_file=self.drive_cfg.get("token_file", "token.json"),
                    scopes=list(self.drive_cfg.get("scopes", ["https://www.googleapis.com/auth/drive"])),
                    max_retries=int(self.drive_cfg.get("max_retries", 3)),
                )
                out_folders = [
                    str(self.export_cfg.get("web_folder_name", "_output_web")),
                    str(self.export_cfg.get("social_folder_name", "_output_social")),
                ]
                for batch in batches:
                    if status_cb:
                        status_cb(f"Đang upload kết quả lên Drive: {batch.product_folder} ...")
                    summary.uploaded_files += uploader.upload_product_outputs(batch, out_folders)
            except Exception as exc:
                logger.warning("Upload ngược lên Drive thất bại: %s", exc)

        return summary


def apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Ghi đè cấu hình từ các tham số dòng lệnh CLI."""
    cfg = copy.deepcopy(config)
    cfg.setdefault("input", {})
    cfg.setdefault("background_removal", {})
    cfg.setdefault("placement", {})
    cfg.setdefault("upscale_sharpen", {})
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
    if args.no_hand_protection:
        cfg["background_removal"]["human_hand_protection"] = False
    if args.remove_dark_bg:
        cfg["background_removal"]["keep_dark_background"] = False
    if args.hero_only:
        cfg["execution"]["hero_only"] = True
    if args.edge_smoothness is not None:
        cfg["background_removal"]["edge_smoothness"] = max(0.0, min(2.0, float(args.edge_smoothness)))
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
        help="Ghi đè model tách nền chính (vd: birefnet-general, birefnet-general-lite, isnet-general-use).",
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
        "--report",
        help="Đường dẫn file báo cáo CSV đầu ra (mặc định: processing_report.csv).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Hiển thị log chi tiết mức DEBUG.",
    )
    return parser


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
