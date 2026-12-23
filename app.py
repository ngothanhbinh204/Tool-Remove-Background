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

from drive_handler import token_has_required_scopes
from main import BatchProcessor, load_config, run_upload_only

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
        options=[
            "Thư mục Local (hoặc Drive for Desktop)",
            "Google Drive URL (API v3)",
            "Chỉ Upload kết quả có sẵn lên Google Drive",
        ],
        index=0 if base_cfg.get("input", {}).get("mode", "local") == "local" else 1,
    )
    if mode_label.startswith("Thư mục"):
        selected_mode = "local"
    elif mode_label.startswith("Chỉ Upload"):
        selected_mode = "upload_only"
    else:
        selected_mode = "drive"

    upload_to_drive = bool(base_cfg.get("drive", {}).get("upload_outputs", False))
    upload_only_toggle = False
    upload_format_label_map = {
        "Cả 2 (JPG + WebP)": "both",
        "Chỉ JPG": "jpg",
        "Chỉ WebP": "webp",
    }
    inv_upload_format_map = {v: k for k, v in upload_format_label_map.items()}
    default_up_fmt_key = str(
        base_cfg.get("drive", {}).get("upload_format")
        or base_cfg.get("export", {}).get("output_format", "both")
    ).strip().lower()
    default_up_fmt_label = inv_upload_format_map.get(default_up_fmt_key, "Cả 2 (JPG + WebP)")
    selected_upload_format_label = default_up_fmt_label
    selected_upload_format = upload_format_label_map[default_up_fmt_label]
    upload_local_dir = str(base_cfg.get("input", {}).get("drive_download_dir", "./drive_downloads"))
    if selected_mode == "local":
        source_input = st.text_input(
            "Đường dẫn thư mục cha",
            value=str(base_cfg.get("input", {}).get("local_root", "./sample_data")),
            placeholder=r"VD: G:\My Drive\Products",
            help="Hỗ trợ cả cấu trúc [Thư mục cha]/[Mã SP]/_raw_original/ lẫn thư mục chứa ảnh trực tiếp [Mã SP]/[ảnh].",
        )
    elif selected_mode == "upload_only":
        upload_local_dir = st.text_input(
            "Thư mục local chứa ảnh đã xử lý",
            value=upload_local_dir,
            help="Mặc định là ./drive_downloads (đã chứa các folder kèm _output_web và/hoặc _output_social).",
        )
        source_input = st.text_input(
            "URL hoặc Folder ID Google Drive đích",
            value=str(base_cfg.get("input", {}).get("drive_folder_url", "")),
            placeholder="https://drive.google.com/drive/folders/...",
        )
        upload_to_drive = True
        upload_only_toggle = True
        selected_upload_format_label = st.radio(
            "Định dạng Upload lên Drive",
            options=list(upload_format_label_map.keys()),
            index=list(upload_format_label_map.keys()).index(default_up_fmt_label),
            key="upload_format_radio_only",
        )
        selected_upload_format = upload_format_label_map[selected_upload_format_label]
        creds_path = Path(base_cfg.get("drive", {}).get("credentials_file", "credentials.json"))
        token_path = Path(base_cfg.get("drive", {}).get("token_file", "token.json"))
        if not creds_path.exists():
            st.warning(
                "Chưa tìm thấy `credentials.json`. Xem hướng dẫn tạo OAuth2 Client trong `README.md`."
            )
        elif token_path.exists() and not token_has_required_scopes(
            token_path, ["https://www.googleapis.com/auth/drive"]
        ):
            st.info(
                "`token.json` hiện tại đang ở quyền chỉ đọc (`drive.readonly`). "
                "Khi bấm upload, trình duyệt sẽ tự động mở 1 lần để bạn cấp quyền ghi/upload."
            )
    else:
        source_input = st.text_input(
            "URL hoặc Folder ID Google Drive",
            value=str(base_cfg.get("input", {}).get("drive_folder_url", "")),
            placeholder="https://drive.google.com/drive/folders/...",
        )
        upload_to_drive = st.checkbox(
            "Upload kết quả ngược lên Google Drive",
            value=bool(base_cfg.get("drive", {}).get("upload_outputs", True)),
            help="Tự động tạo thư mục con và upload ảnh đã xử lý lên đúng mã sản phẩm trên Google Drive (chống trùng file bằng MD5 & overwrite).",
        )
        if upload_to_drive:
            selected_upload_format_label = st.radio(
                "Định dạng Upload lên Drive",
                options=list(upload_format_label_map.keys()),
                index=list(upload_format_label_map.keys()).index(default_up_fmt_label),
                key="upload_format_radio_drive",
            )
            selected_upload_format = upload_format_label_map[selected_upload_format_label]
            upload_only_toggle = st.checkbox(
                "Chỉ Upload (Bỏ qua bước xử lý ảnh)",
                value=False,
                help="Chỉ quét thư mục _output_social / _output_web đã xử lý sẵn trên máy và đẩy thẳng lên Google Drive đích.",
            )
            if upload_only_toggle:
                upload_local_dir = st.text_input(
                    "Thư mục local chứa ảnh đã xử lý",
                    value=upload_local_dir,
                    key="upload_local_dir_drive_toggle",
                )
        creds_path = Path(base_cfg.get("drive", {}).get("credentials_file", "credentials.json"))
        token_path = Path(base_cfg.get("drive", {}).get("token_file", "token.json"))
        if not creds_path.exists():
            st.warning(
                "Chưa tìm thấy `credentials.json`. Xem hướng dẫn tạo OAuth2 Client trong `README.md`."
            )
        elif upload_to_drive and token_path.exists() and not token_has_required_scopes(
            token_path, ["https://www.googleapis.com/auth/drive"]
        ):
            st.info(
                "`token.json` hiện tại đang ở quyền chỉ đọc (`drive.readonly`). "
                "Lần chạy tới trình duyệt sẽ tự động mở 1 lần để bạn cấp quyền ghi/upload."
            )

    effective_mode = "upload_only" if (selected_mode == "upload_only" or upload_only_toggle) else selected_mode

    st.divider()
    st.subheader("🖼️ Tách nền & Bố cục")

    canvas_size = st.selectbox(
        "Kích thước đầu ra (1:1)",
        options=[1080, 1200, 1440],
        index=[1080, 1200, 1440].index(base_cfg.get("placement", {}).get("canvas_size", 1080))
        if base_cfg.get("placement", {}).get("canvas_size", 1080) in [1080, 1200, 1440]
        else 0,
    )

    hero_model_options = ["birefnet-general-lite", "birefnet-general", "isnet-general-use"]
    default_hero_model = base_cfg.get("background_removal", {}).get("hero_model", "birefnet-general-lite")
    if default_hero_model not in hero_model_options:
        hero_model_options.insert(0, default_hero_model)
    selected_hero_model = st.selectbox(
        "Model riêng cho ảnh Hero",
        options=hero_model_options,
        index=hero_model_options.index(default_hero_model),
        help="Model ưu tiên chất lượng cao dành riêng cho các ảnh có từ khóa 'hero'. Tự động giải phóng session cũ khi đổi model để tiết kiệm RAM.",
    )

    model_options = ["isnet-general-use", "birefnet-general-lite", "birefnet-general", "u2net"]
    default_model = base_cfg.get("background_removal", {}).get("primary_model", "isnet-general-use")
    if default_model not in model_options:
        model_options.insert(0, default_model)
    selected_model = st.selectbox(
        "Model tách nền chính",
        options=model_options,
        index=model_options.index(default_model),
        help="Model cho các ảnh còn lại. `isnet-general-use` nhẹ và nhanh trên CPU; BiRefNet nét hơn nhưng tốn RAM hơn.",
    )

    force_remove_bg_hero = st.checkbox(
        "Luôn tách nền ảnh Hero",
        value=bool(base_cfg.get("background_removal", {}).get("force_remove_bg_hero", True)),
        help="Riêng ảnh hero luôn được tách sang nền trắng #FFFFFF (trừ khi đã nền trắng tinh), không bị ảnh hưởng bởi Keep Dark Background hay Lifestyle/Hard Shadow.",
    )
    skip_lifestyle_shadow = st.checkbox(
        "Tự bỏ qua tách nền ảnh Lifestyle / Bóng đổ đậm",
        value=bool(base_cfg.get("background_removal", {}).get("skip_lifestyle_and_hard_shadow", True)),
        help="Phát hiện ảnh nền nhiều vật thể/màu sắc/bokeh hoặc bóng đổ đậm để Center-Crop vuông 1:1 thay vì tách nền.",
    )
    auto_skip_tight_moody = st.checkbox(
        "Auto-Skip Tight Gaps / Moody BG (1:1 Crop Only)",
        value=bool(base_cfg.get("background_removal", {}).get("auto_skip_tight_gaps_moody_bg", True)),
        help="Tự động bỏ qua/hủy tách nền và Center-Crop 1:1 cho ảnh bàn tay trên nền xám đậm (65 < V < 155) hoặc có khe ngón tay hẹp tối khó tách.",
    )

    format_label_map = {
        "Cả 2 (JPG + WebP)": "both",
        "Chỉ JPG": "jpg",
        "Chỉ WebP": "webp",
    }
    inv_format_map = {v: k for k, v in format_label_map.items()}
    default_fmt_key = str(base_cfg.get("export", {}).get("output_format", "both")).strip().lower()
    default_fmt_label = inv_format_map.get(default_fmt_key, "Cả 2 (JPG + WebP)")
    selected_format_label = st.radio(
        "Định dạng xuất",
        options=list(format_label_map.keys()),
        index=list(format_label_map.keys()).index(default_fmt_label),
    )
    selected_output_format = format_label_map[selected_format_label]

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
        cfg.setdefault("drive", {})
        cfg["drive"]["upload_outputs"] = bool(upload_to_drive)
        cfg["drive"]["upload_format"] = selected_upload_format
        if upload_to_drive:
            cfg["drive"]["scopes"] = ["https://www.googleapis.com/auth/drive"]

    cfg["placement"]["canvas_size"] = int(canvas_size)
    cfg["placement"]["contact_shadow_enabled"] = bool(enable_shadow)

    cfg["background_removal"]["primary_model"] = selected_model
    cfg["background_removal"]["hero_model"] = selected_hero_model
    cfg["background_removal"]["force_remove_bg_hero"] = bool(force_remove_bg_hero)
    cfg["background_removal"]["skip_lifestyle_and_hard_shadow"] = bool(skip_lifestyle_shadow)
    cfg["background_removal"]["auto_skip_tight_gaps_moody_bg"] = bool(auto_skip_tight_moody)
    cfg["background_removal"]["alpha_matting"] = bool(enable_alpha_matting)
    cfg["background_removal"]["edge_decontamination"] = bool(enable_alpha_matting)
    cfg["background_removal"]["human_hand_protection"] = bool(enable_hand_protection)
    cfg["background_removal"]["keep_dark_background"] = bool(keep_dark_bg)
    cfg["background_removal"]["edge_smoothness"] = float(edge_smoothness)

    cfg.setdefault("export", {})
    cfg["export"]["output_format"] = selected_output_format

    cfg["upscale_sharpen"]["enable_ai_upscale"] = bool(enable_ai_upscale)

    cfg["execution"]["dry_run"] = bool(dry_run)
    cfg["execution"]["dry_run_folder_limit"] = int(dry_run_limit)
    cfg["execution"]["hero_only"] = bool(hero_only)
    cfg["execution"]["resume"] = bool(resume)
    cfg["execution"]["report_path"] = report_path_str.strip() or "processing_report.csv"
    return cfg


run_col, info_col = st.columns([1, 3])
with run_col:
    btn_label = "☁️ Bắt đầu Upload" if effective_mode == "upload_only" else "▶️ Bắt đầu xử lý"
    start_clicked = st.button(btn_label, type="primary", width="stretch")
with info_col:
    if effective_mode == "upload_only":
        st.info(
            f"Chế độ: **UPLOAD-ONLY** (không chạy AI) | Nguồn local: `{upload_local_dir}` | "
            f"Định dạng Upload: **{selected_upload_format_label}** | Dry-run: **{'BẬT' if dry_run else 'TẮT'}**"
        )
    else:
        up_note = f" | Upload Drive: **{selected_upload_format_label}**" if (selected_mode == "drive" and upload_to_drive) else ""
        st.info(
            f"Chế độ: **{selected_mode.upper()}** | Kích thước: **{canvas_size}×{canvas_size}px** | "
            f"Hero Model: **{selected_hero_model}** | Model chính: **{selected_model}** | "
            f"Định dạng: **{selected_format_label}**{up_note} | Keep Dark BG: **{'BẬT' if keep_dark_bg else 'TẮT'}** | "
            f"Hero Only: **{'BẬT' if hero_only else 'TẮT'}** | Dry-run: **{'BẬT' if dry_run else 'TẮT'}**"
        )

if start_clicked:
    if effective_mode == "upload_only":
        if not upload_local_dir.strip() or not source_input.strip():
            st.error("Vui lòng nhập đầy đủ thư mục local đã xử lý và URL Google Drive đích.")
        else:
            progress_bar = st.progress(0, text="Đang kết nối Google Drive...")
            status_box = st.empty()

            def _on_up_status(msg: str) -> None:
                status_box.info(msg)

            def _on_up_progress(done: int, total: int, label: str) -> None:
                ratio = float(done) / float(total) if total > 0 else 0.0
                progress_bar.progress(min(1.0, max(0.0, ratio)), text=f"{done}/{total} — {label}")

            try:
                upload_cfg = copy.deepcopy(base_cfg)
                upload_cfg.setdefault("export", {})
                upload_cfg["export"]["output_format"] = selected_output_format
                upload_cfg.setdefault("drive", {})
                upload_cfg["drive"]["upload_format"] = selected_upload_format
                upload_cfg.setdefault("execution", {})
                upload_cfg["execution"]["report_path"] = report_path_str.strip() or "processing_report.csv"
                up_res = run_upload_only(
                    config=upload_cfg,
                    local_dir=upload_local_dir.strip(),
                    drive_url=source_input.strip(),
                    dry_run=bool(dry_run),
                    dry_run_limit=int(dry_run_limit),
                    progress_cb=_on_up_progress,
                    status_cb=_on_up_status,
                )
                progress_bar.progress(1.0, text="Hoàn tất!")
                if up_res["errors"] > 0 and up_res["uploaded_files"] == 0:
                    status_box.error("Upload thất bại. Vui lòng xem chi tiết lỗi bên dưới.")
                elif up_res["total_files"] == 0:
                    status_box.warning(
                        f"Không tìm thấy file ảnh phù hợp cho định dạng Upload `{selected_upload_format_label}`."
                    )
                else:
                    status_box.success("Đã hoàn tất upload lên Google Drive.")
                st.session_state["last_upload_summary"] = up_res
            except Exception as exc:
                st.error(f"Lỗi khi upload lên Google Drive: {exc}")
    elif not source_input.strip():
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

# Hiển thị tổng kết Upload-Only gần nhất
up_summary = st.session_state.get("last_upload_summary")
if up_summary is not None and effective_mode == "upload_only":
    st.subheader("☁️ Tổng kết Upload lên Google Drive")
    u1, u2, u3, u4, u5, u6, u7 = st.columns(7)
    u1.metric("Folders", up_summary["total_folders"])
    u2.metric("Matched", up_summary["matched_folders"])
    u3.metric("Created", up_summary.get("created_files", up_summary["uploaded_files"]))
    u4.metric("Updated", up_summary.get("updated_files", 0))
    u5.metric("Skip MD5", up_summary["skipped_md5"])
    u6.metric("Unmatched", len(up_summary["unmatched_folders"]))
    u7.metric("Errors", up_summary["errors"])
    if up_summary.get("warnings"):
        st.warning("Cảnh báo:\n" + "\n".join(f"- {w}" for w in up_summary["warnings"][:10]))
    if up_summary["unmatched_folders"]:
        st.warning(
            "Không tìm thấy thư mục tương ứng trên Drive: "
            + ", ".join(up_summary["unmatched_folders"][:15])
        )
    if up_summary["error_details"]:
        st.error("Chi tiết lỗi:\n" + "\n".join(f"- {e}" for e in up_summary["error_details"][:15]))

# Hiển thị tổng kết phiên chạy gần nhất
summary = st.session_state.get("last_summary")
if summary is not None:
    st.subheader("📊 Tổng kết phiên chạy")
    if selected_mode == "drive" or summary.uploaded_files > 0:
        c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
        c7.metric("Uploaded", summary.uploaded_files)
    else:
        c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Folders", summary.total_folders)
    c2.metric("Success", summary.success)
    c3.metric("Skip Resume", summary.skipped_resume)
    c4.metric("Skip MD5", summary.skipped_duplicate)
    c5.metric("Errors", summary.errors)
    c6.metric("Warnings", summary.warnings_count)
    if getattr(summary, "upload_error", ""):
        st.error(f"Lỗi upload Google Drive: {summary.upload_error}")

    # Gallery so sánh Trước / Sau
    if summary.preview_pairs:
        st.subheader("🔍 So sánh Trước / Sau (Preview)")
        max_preview = min(12, len(summary.preview_pairs))
        for item in summary.preview_pairs[:max_preview]:
            size_parts: list[str] = []
            if item.get("web_size_kb"):
                size_parts.append(f"Web: {item['web_size_kb']} KB")
            if item.get("social_size_kb"):
                size_parts.append(f"Social: {item['social_size_kb']} KB")
            size_info = " | ".join(size_parts)
            header_suffix = f" | {size_info}" if size_info else ""
            with st.expander(
                f"{item['product_folder']} / {item['original_filename']}  "
                f"— {item['bg_removed']} | {item['placement_mode']}{header_suffix}",
                expanded=True,
            ):
                col_before, col_after = st.columns(2)
                with col_before:
                    st.caption("Ảnh gốc (_raw_original)")
                    if Path(item["original_path"]).exists():
                        st.image(item["original_path"], width="stretch")
                with col_after:
                    st.caption(item.get("output_label", "Kết quả (_output_web .webp)"))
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
