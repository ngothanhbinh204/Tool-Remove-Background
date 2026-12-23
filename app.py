"""Giao diện Web UI đơn giản bằng Streamlit cho tool xử lý ảnh sản phẩm mỹ phẩm/nail.

Chạy bằng lệnh:
    streamlit run app.py
"""

from __future__ import annotations

import copy
import csv
from pathlib import Path
from typing import Any

import streamlit as st

from main import BatchProcessor, load_config

st.set_page_config(
    page_title="Nail & Cosmetic Studio Image Pipeline",
    page_icon="✨",
    layout="wide",
)

st.title("✨ Nail & Cosmetic Product Image Pipeline")
st.caption(
    "Tự động tách nền chuẩn studio, neo cạnh thông minh, chuẩn hóa 1:1 sRGB "
    "và xuất song song `_output_web/` (.webp) + `_output_social/` (.jpg)."
)


def _read_report_rows(report_path: str | Path) -> list[dict[str, str]]:
    path = Path(report_path)
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


# Nạp cấu hình mặc định
try:
    base_cfg = load_config("config.yaml")
except Exception as exc:
    st.error(f"Không đọc được `config.yaml`: {exc}")
    st.stop()

# Sidebar thiết lập thông số
with st.sidebar:
    st.header("⚙️ Cấu hình Pipeline")

    mode_label = st.radio(
        "Nguồn dữ liệu",
        options=["Thư mục Local (hoặc Drive for Desktop)", "Google Drive URL (API v3)"],
        index=0 if base_cfg.get("input", {}).get("mode", "local") == "local" else 1,
    )
    selected_mode = "local" if mode_label.startswith("Thư mục") else "drive"

    if selected_mode == "local":
        source_input = st.text_input(
            "Đường dẫn thư mục cha",
            value=str(base_cfg.get("input", {}).get("local_root", "./sample_data")),
            placeholder=r"VD: G:\My Drive\Products",
            help="Hỗ trợ cả cấu trúc [Thư mục cha]/[Mã SP]/_raw_original/ lẫn thư mục chứa ảnh trực tiếp [Mã SP]/[ảnh].",
        )
    else:
        source_input = st.text_input(
            "URL hoặc Folder ID Google Drive",
            value=str(base_cfg.get("input", {}).get("drive_folder_url", "")),
            placeholder="https://drive.google.com/drive/folders/...",
        )
        if not Path(base_cfg.get("drive", {}).get("credentials_file", "credentials.json")).exists():
            st.warning(
                "Chưa tìm thấy `credentials.json`. Xem hướng dẫn tạo OAuth2 Client trong `README.md`."
            )

    st.divider()
    st.subheader("🖼️ Tách nền & Bố cục")

    canvas_size = st.selectbox(
        "Kích thước đầu ra (1:1)",
        options=[1080, 1200, 1440],
        index=[1080, 1200, 1440].index(base_cfg.get("placement", {}).get("canvas_size", 1080))
        if base_cfg.get("placement", {}).get("canvas_size", 1080) in [1080, 1200, 1440]
        else 0,
    )

    model_options = ["birefnet-general", "birefnet-general-lite", "isnet-general-use", "u2net"]
    default_model = base_cfg.get("background_removal", {}).get("primary_model", "birefnet-general")
    if default_model not in model_options:
        model_options.insert(0, default_model)
    selected_model = st.selectbox(
        "Model tách nền chính",
        options=model_options,
        index=model_options.index(default_model),
        help="BiRefNet cho độ nét cao nhất; `isnet-general-use` nhẹ và nhanh hơn trên CPU.",
    )

    enable_alpha_matting = st.checkbox(
        "Alpha Matting & Khử viền màu",
        value=bool(base_cfg.get("background_removal", {}).get("alpha_matting", True)),
        help="Bảo vệ chủ thể màu trắng (móng trắng, hũ trắng mờ) và loại bỏ viền đen/xám.",
    )
    enable_hand_protection = st.checkbox(
        "Human/Hand Protection",
        value=bool(base_cfg.get("background_removal", {}).get("human_hand_protection", True)),
        help="Chống xóa bàn tay/cổ tay trên nền xám sáng studio bằng Union Mask (Product + u2net_human_seg) và LAB/HSV Flood-Fill.",
    )
    keep_dark_bg = st.checkbox(
        "Keep Dark Background (Skip BG Removal for Dark/Jar Images)",
        value=bool(base_cfg.get("background_removal", {}).get("keep_dark_background", True)),
        help="Giữ nguyên nền đen và bóng phản chiếu gốc cho ảnh hũ nền tối (Nhánh A), chỉ chuẩn hóa vuông 1:1 sRGB và xuất WebP/JPG.",
    )
    edge_smoothness = st.slider(
        "Edge Smoothness",
        min_value=0.0,
        max_value=2.0,
        value=float(base_cfg.get("background_removal", {}).get("edge_smoothness", 1.0)),
        step=0.1,
        help="Độ mịn viền khử răng cưa (Bilateral + 2x Supersampling AA). 0.0 = tắt, 1.0 = chuẩn.",
    )
    enable_shadow = st.checkbox(
        "Bóng đổ tiếp xúc mềm (Case 2)",
        value=bool(base_cfg.get("placement", {}).get("contact_shadow_enabled", True)),
        help="Chỉ áp dụng cho sản phẩm độc lập không chạm cạnh ảnh.",
    )
    enable_ai_upscale = st.checkbox(
        "AI Upscale (Real-ESRGAN)",
        value=bool(base_cfg.get("upscale_sharpen", {}).get("enable_ai_upscale", True)),
        help="Tắt tùy chọn này nếu máy không có GPU và muốn xử lý nhanh bằng Lanczos.",
    )

    st.divider()
    st.subheader("🚀 Chế độ chạy")
    dry_run = st.checkbox(
        "Dry-run / Test 1 folder đầu tiên",
        value=True,
        help="Nên chạy thử 1 thư mục sản phẩm trước khi chạy hàng loạt 80+ thư mục.",
    )
    hero_only = st.checkbox(
        "Hero Only Mode",
        value=bool(base_cfg.get("execution", {}).get("hero_only", False)),
        help="Chỉ quét và xử lý các ảnh có chứa từ khóa 'hero' trên toàn bộ các thư mục sản phẩm.",
    )
    dry_run_limit = st.number_input(
        "Số folder khi Dry-run",
        min_value=1,
        max_value=10,
        value=int(base_cfg.get("execution", {}).get("dry_run_folder_limit", 1)),
        disabled=not dry_run,
    )
    resume = st.checkbox(
        "Resume (bỏ qua ảnh đã xuất)",
        value=bool(base_cfg.get("execution", {}).get("resume", True)),
    )
    report_path_str = st.text_input(
        "File báo cáo CSV",
        value=str(base_cfg.get("execution", {}).get("report_path", "processing_report.csv")),
    )

# Xây dựng runtime config từ UI
def _build_runtime_config() -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg["input"]["mode"] = selected_mode
    if selected_mode == "local":
        cfg["input"]["local_root"] = source_input.strip()
    else:
        cfg["input"]["drive_folder_url"] = source_input.strip()

    cfg["placement"]["canvas_size"] = int(canvas_size)
    cfg["placement"]["contact_shadow_enabled"] = bool(enable_shadow)

    cfg["background_removal"]["primary_model"] = selected_model
    cfg["background_removal"]["alpha_matting"] = bool(enable_alpha_matting)
    cfg["background_removal"]["edge_decontamination"] = bool(enable_alpha_matting)
    cfg["background_removal"]["human_hand_protection"] = bool(enable_hand_protection)
    cfg["background_removal"]["keep_dark_background"] = bool(keep_dark_bg)
    cfg["background_removal"]["edge_smoothness"] = float(edge_smoothness)

    cfg["upscale_sharpen"]["enable_ai_upscale"] = bool(enable_ai_upscale)

    cfg["execution"]["dry_run"] = bool(dry_run)
    cfg["execution"]["dry_run_folder_limit"] = int(dry_run_limit)
    cfg["execution"]["hero_only"] = bool(hero_only)
    cfg["execution"]["resume"] = bool(resume)
    cfg["execution"]["report_path"] = report_path_str.strip() or "processing_report.csv"
    return cfg


run_col, info_col = st.columns([1, 3])
with run_col:
    start_clicked = st.button("▶️ Bắt đầu xử lý", type="primary", width="stretch")
with info_col:
    st.info(
        f"Chế độ: **{selected_mode.upper()}** | Kích thước: **{canvas_size}×{canvas_size}px** | "
        f"Model: **{selected_model}** | Keep Dark BG: **{'BẬT' if keep_dark_bg else 'TẮT'}** | "
        f"Hero Only: **{'BẬT' if hero_only else 'TẮT'}** | Dry-run: **{'BẬT' if dry_run else 'TẮT'}**"
    )

if start_clicked:
    if not source_input.strip():
        st.error("Vui lòng nhập đường dẫn thư mục Local hoặc URL Google Drive.")
    else:
        cfg = _build_runtime_config()
        progress_bar = st.progress(0, text="Đang khởi tạo pipeline...")
        status_box = st.empty()

        def _on_status(msg: str) -> None:
            status_box.info(msg)

        def _on_progress(done: int, total: int, label: str) -> None:
            ratio = float(done) / float(total) if total > 0 else 0.0
            progress_bar.progress(min(1.0, max(0.0, ratio)), text=f"{done}/{total} — {label}")

        try:
            processor = BatchProcessor(cfg)
            summary = processor.run(
                progress_cb=_on_progress,
                status_cb=_on_status,
            )
            progress_bar.progress(1.0, text="Hoàn tất!")
            if summary.total_folders == 0 or summary.total_images == 0:
                status_box.warning(
                    f"Không tìm thấy ảnh hợp lệ nào trong `{source_input.strip()}`. "
                    "Hãy kiểm tra lại đường dẫn (hỗ trợ `[Thư mục cha]/[Mã SP]/_raw_original/` "
                    "hoặc thư mục chứa trực tiếp ảnh `.jpg`, `.jpeg`, `.png`, `.webp`)."
                )
            else:
                status_box.success("Đã hoàn tất xử lý batch.")
            st.session_state["last_summary"] = summary
        except Exception as exc:
            st.error(f"Lỗi khi chạy pipeline: {exc}")

# Hiển thị tổng kết phiên chạy gần nhất
summary = st.session_state.get("last_summary")
if summary is not None:
    st.subheader("📊 Tổng kết phiên chạy")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Folders", summary.total_folders)
    c2.metric("Success", summary.success)
    c3.metric("Skip Resume", summary.skipped_resume)
    c4.metric("Skip MD5", summary.skipped_duplicate)
    c5.metric("Errors", summary.errors)
    c6.metric("Warnings", summary.warnings_count)

    # Gallery so sánh Trước / Sau
    if summary.preview_pairs:
        st.subheader("🔍 So sánh Trước / Sau (Preview)")
        max_preview = min(12, len(summary.preview_pairs))
        for item in summary.preview_pairs[:max_preview]:
            with st.expander(
                f"{item['product_folder']} / {item['original_filename']}  "
                f"— {item['bg_removed']} | {item['placement_mode']} | Web: {item['web_size_kb']} KB | Social: {item['social_size_kb']} KB",
                expanded=True,
            ):
                col_before, col_after = st.columns(2)
                with col_before:
                    st.caption("Ảnh gốc (_raw_original)")
                    if Path(item["original_path"]).exists():
                        st.image(item["original_path"], width="stretch")
                with col_after:
                    st.caption("Kết quả Web (_output_web .webp)")
                    if Path(item["output_path"]).exists():
                        st.image(item["output_path"], width="stretch")
                if item.get("warnings"):
                    st.warning(f"Cảnh báo: {item['warnings']}")

# Bảng báo cáo CSV
st.divider()
st.subheader("📄 Báo cáo chi tiết (`processing_report.csv`)")
rows = _read_report_rows(report_path_str.strip() or "processing_report.csv")
if rows:
    filter_col1, filter_col2 = st.columns([2, 2])
    with filter_col1:
        status_filter = st.multiselect(
            "Lọc theo trạng thái",
            options=sorted({r.get("status", "") for r in rows if r.get("status")}),
            default=[],
        )
    with filter_col2:
        only_warnings = st.checkbox("Chỉ hiện dòng có cảnh báo (warnings)", value=False)

    filtered = rows
    if status_filter:
        filtered = [r for r in filtered if r.get("status") in status_filter]
    if only_warnings:
        filtered = [r for r in filtered if (r.get("warnings") or "").strip()]

    st.dataframe(filtered, width="stretch", hide_index=True)

    csv_bytes = Path(report_path_str.strip() or "processing_report.csv").read_bytes()
    st.download_button(
        label="⬇️ Tải processing_report.csv",
        data=csv_bytes,
        file_name=Path(report_path_str.strip() or "processing_report.csv").name,
        mime="text/csv",
    )
else:
    st.caption("Chưa có dữ liệu báo cáo. Hãy chạy pipeline để tạo file `processing_report.csv`.")
