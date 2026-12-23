"""Pipeline xử lý ảnh sản phẩm mỹ phẩm/nail chuẩn studio.

Gồm 4 bước tuần tự:
1. Kiểm tra nền trắng tinh #FFFFFF (RGB <= 3 ở 4 góc và viền). Nếu không đạt ->
   tách nền bằng BiRefNet / bria-rmbg (fallback isnet-general-use) + Alpha Matting
   + Edge Decontamination để giữ chủ thể màu trắng và khử viền màu.
2. Phân tích bounding box & Smart Placement trên canvas vuông #FFFFFF:
   - Case 1 (chạm cạnh): neo sát cạnh tương ứng để bàn tay/cổ tay không bị lơ lửng.
   - Case 2 (độc lập): tight crop, canh giữa với padding 12% + bóng đổ tiếp xúc mềm.
3. Chuẩn hóa kích thước (>= 1080px), AI Upscale (Real-ESRGAN ONNX/NCNN hoặc fallback
   Lanczos), LANCZOS + Unsharp Mask nhẹ, chuyển profile màu sRGB.
4. Xuất song song `_output_web/*.webp` (Q=88, tối ưu <150KB) và
   `_output_social/*.jpg` (Q=95, subsampling=0), tự động xóa hậu tố `-raw`.
"""

from __future__ import annotations

import gc
import io
import logging
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageFilter, ImageOps

logger = logging.getLogger(__name__)

# Cache profile sRGB chuẩn một lần cho toàn bộ tiến trình
_SRGB_PROFILE_BYTES: Optional[bytes] = None


def get_srgb_icc_bytes() -> bytes:
    """Trả về ICC profile sRGB chuẩn dạng bytes để nhúng vào WebP/JPG."""
    global _SRGB_PROFILE_BYTES
    if _SRGB_PROFILE_BYTES is None:
        profile = ImageCms.createProfile("sRGB")
        _SRGB_PROFILE_BYTES = ImageCms.ImageCmsProfile(profile).tobytes()
    return _SRGB_PROFILE_BYTES


def load_image_srgb(path: Path) -> tuple[Image.Image, tuple[int, int]]:
    """Mở ảnh, xoay đúng EXIF và chuyển đổi profile màu về sRGB."""
    with Image.open(path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        has_alpha = img.mode in ("RGBA", "LA") or (
            img.mode == "P" and "transparency" in img.info
        )
        icc_bytes = img.info.get("icc_profile")
        target_mode = "RGBA" if has_alpha else "RGB"

        if icc_bytes:
            try:
                src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
                dst_profile = ImageCms.createProfile("sRGB")
                if img.mode == "CMYK":
                    converted = ImageCms.profileToProfile(
                        img, src_profile, dst_profile, outputMode="RGB"
                    )
                elif has_alpha:
                    alpha = img.convert("RGBA").getchannel("A")
                    rgb_converted = ImageCms.profileToProfile(
                        img.convert("RGB"), src_profile, dst_profile, outputMode="RGB"
                    )
                    converted = rgb_converted.convert("RGBA")
                    converted.putalpha(alpha)
                else:
                    converted = ImageCms.profileToProfile(
                        img.convert("RGB"), src_profile, dst_profile, outputMode="RGB"
                    )
                img = converted
            except Exception as exc:
                logger.debug("Không thể chuyển đổi ICC profile của %s (%s). Dùng fallback.", path.name, exc)
                img = img.convert(target_mode)
        else:
            img = img.convert(target_mode)

        img.load()
        return img, img.size


def clean_output_basename(filename: str, suffix_pattern: str = "-raw") -> str:
    """Xóa phần mở rộng và hậu tố `-raw` ở cuối tên file (không phân biệt hoa/thường)."""
    stem = Path(filename).stem
    if suffix_pattern:
        stem = re.sub(rf"(?i){re.escape(suffix_pattern)}$", "", stem)
    return stem.strip() or Path(filename).stem


def is_pure_white_background(
    rgb_np: np.ndarray,
    tolerance: int = 3,
    corner_size: int = 12,
    border_width: int = 4,
    min_fraction: float = 0.98,
) -> bool:
    """Kiểm tra ảnh đã có nền trắng tinh #FFFFFF (sai số RGB <= tolerance) ở cả 4 góc và viền."""
    h, w = rgb_np.shape[:2]
    if h < 8 or w < 8:
        return False

    cs = max(2, min(corner_size, h // 4, w // 4))
    bw = max(1, min(border_width, h // 8, w // 8))

    def _white_fraction(patch: np.ndarray) -> float:
        diff = np.abs(patch.astype(np.int16) - 255)
        is_white = np.all(diff <= tolerance, axis=-1)
        return float(np.mean(is_white))

    corners = [
        rgb_np[:cs, :cs],
        rgb_np[:cs, w - cs :],
        rgb_np[h - cs :, :cs],
        rgb_np[h - cs :, w - cs :],
    ]
    if any(_white_fraction(c) < min_fraction for c in corners):
        return False

    border_min = min(min_fraction, 0.95)
    borders = [
        rgb_np[:bw, :],
        rgb_np[h - bw :, :],
        rgb_np[:, :bw],
        rgb_np[:, w - bw :],
    ]
    return all(_white_fraction(b) >= border_min for b in borders)


def extract_white_bg_alpha(rgb_np: np.ndarray, threshold: int = 8) -> np.ndarray:
    """Tạo alpha mask chủ thể cho ảnh đã có nền trắng chuẩn để phân tích bounding box."""
    diff_from_white = np.max(255 - rgb_np.astype(np.int16), axis=-1)
    binary = (diff_from_white > threshold).astype(np.uint8) * 255

    # Loại bỏ chấm nhiễu JPEG nhỏ ở nền trắng
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if num_labels <= 1:
        return cleaned

    min_comp_area = max(12, int(rgb_np.shape[0] * rgb_np.shape[1] * 0.0001))
    filtered = np.zeros_like(cleaned)
    for label_idx in range(1, num_labels):
        if stats[label_idx, cv2.CC_STAT_AREA] >= min_comp_area:
            filtered[labels == label_idx] = 255

    # Nếu tất cả component đều nhỏ hơn ngưỡng thì giữ bản cleaned
    return filtered if np.any(filtered > 0) else cleaned


def normalize_output_format(fmt: Any) -> str:
    """Chuẩn hóa tùy chọn định dạng đầu ra về 'both' | 'jpg' | 'webp'."""
    val = str(fmt or "both").strip().lower()
    if val in ("jpg", "jpeg", "social"):
        return "jpg"
    if val in ("webp", "web"):
        return "webp"
    return "both"


def classify_background_branch(
    rgb_np: np.ndarray,
    cfg: dict[str, Any] | None = None,
) -> tuple[str, list[int], np.ndarray]:
    """Phân loại nền ảnh thông minh thành 5 nhóm:

    1. `pure_white`            : Đã là nền trắng tinh #FFFFFF (RGB tolerance <= 3 ở 4 góc & viền).
    2. `true_dark_bg`          : Nền tối đen thực sự (>= 3/4 góc V<=65, dải viền 5% có
                                 >=70% pixel V<=75 và median V<=60) -> đủ điều kiện Keep Dark BG.
    3. `hard_shadow_bg`        : Nền trung tính/sáng có bóng đổ đậm 2 cực (L>=200 cạnh mảng
                                 bóng ΔL>=45 chiếm >=8% vùng viền) -> Center-Crop 1:1.
    4. `lifestyle_or_cluttered`: Nền nhiều vật thể/màu sắc/bokeh (cụm màu chủ đạo LAB ΔE<=18
                                 < 75% hoặc Canny/Laplacian cao) -> Center-Crop 1:1.
    5. `uniform_solid_bg`      : Nền 1 màu phẳng không phải trắng (xám studio kèm
                                 `qualifying_corners`, hoặc nền màu trơn với `corners=[]`)
                                 -> chạy pipeline tách nền sang #FFFFFF.

    Trả về: (branch_name, qualifying_corner_indices, median_bg_lab)
    """
    cfg = cfg or {}
    # Ngưỡng 1 — pure_white
    if is_pure_white_background(
        rgb_np,
        tolerance=int(cfg.get("white_bg_tolerance", 3)),
        corner_size=int(cfg.get("white_bg_corner_size", 12)),
        border_width=int(cfg.get("white_bg_border_width", 4)),
        min_fraction=float(cfg.get("white_bg_min_fraction", 0.98)),
    ):
        return "pure_white", [], np.array([255.0, 128.0, 128.0], dtype=np.float32)

    # Ngưỡng 2 — true_dark_bg
    dark_min_corners = int(cfg.get("dark_bg_min_corners", 3))
    dark_corner_max_v = float(cfg.get("dark_bg_corner_max_v", 65.0))
    dark_border_ratio = float(cfg.get("dark_bg_border_width_ratio", 0.05))
    dark_border_pixel_max_v = float(cfg.get("dark_bg_border_pixel_max_v", 75.0))
    dark_border_min_frac = float(cfg.get("dark_bg_border_min_fraction", 0.70))
    dark_border_median_max_v = float(cfg.get("dark_bg_border_median_max_v", 60.0))

    # Ngưỡng 3 — hard_shadow_bg
    border_analysis_ratio = float(cfg.get("border_analysis_ratio", 0.12))
    hard_shadow_max_s = float(cfg.get("hard_shadow_max_s", 30.0))
    hard_shadow_min_neutral_ratio = float(cfg.get("hard_shadow_min_neutral_ratio", 0.65))
    hard_shadow_bright_min_l = float(cfg.get("hard_shadow_bright_min_l", 200.0))
    hard_shadow_bright_min_ratio = float(cfg.get("hard_shadow_bright_min_ratio", 0.20))
    hard_shadow_min_delta_l = float(cfg.get("hard_shadow_min_delta_l", 45.0))
    hard_shadow_min_area_ratio = float(cfg.get("hard_shadow_min_area_ratio", 0.08))

    # Ngưỡng 4 — lifestyle_or_cluttered
    cluster_lab_de = float(cfg.get("lifestyle_cluster_lab_de", 18.0))
    min_dom_ratio = float(cfg.get("lifestyle_min_dominant_cluster_ratio", 0.75))
    max_canny_density = float(cfg.get("lifestyle_max_canny_density", 0.05))
    max_laplacian_var = float(cfg.get("lifestyle_max_laplacian_var", 150.0))

    # Ngưỡng 5 — uniform_solid_bg (ưu tiên phát hiện góc xám sáng studio, V >= 155)
    min_v = float(cfg.get("gray_bg_min_v", 155.0))
    max_s = float(cfg.get("gray_bg_max_s", 30.0))
    max_std = float(cfg.get("gray_bg_max_std", 18.0))
    max_de = float(cfg.get("gray_bg_max_de", 25.0))
    min_corners = int(cfg.get("gray_bg_min_corners", 2))

    h, w = rgb_np.shape[:2]
    if h < 16 or w < 16:
        return "uniform_solid_bg", [], np.zeros(3, dtype=np.float32)

    cs = max(12, min(40, h // 20, w // 20))
    corners = [
        rgb_np[:cs, :cs],  # 0: top-left
        rgb_np[:cs, w - cs :],  # 1: top-right
        rgb_np[h - cs :, :cs],  # 2: bottom-left
        rgb_np[h - cs :, w - cs :],  # 3: bottom-right
    ]

    dark_corner_count = 0
    gray_candidates: dict[int, np.ndarray] = {}

    for idx, patch in enumerate(corners):
        hsv_p = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        mean_s = float(np.mean(hsv_p[:, :, 1]))
        mean_v = float(np.mean(hsv_p[:, :, 2]))
        std_rgb = float(np.std(patch))

        if mean_v <= dark_corner_max_v:
            dark_corner_count += 1

        if mean_v >= min_v and mean_s <= max_s and std_rgb <= max_std:
            lab_p = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype(np.float32)
            gray_candidates[idx] = np.median(lab_p.reshape(-1, 3), axis=0)

    # --- NHÁNH 2: true_dark_bg (điều kiện chặt, kiểm tra trước lifestyle/hard_shadow) ---
    if dark_corner_count >= dark_min_corners:
        bw_dark = max(4, int(round(min(h, w) * dark_border_ratio)))
        bw_dark = min(bw_dark, h // 4, w // 4)
        border_v = np.concatenate(
            [
                np.max(rgb_np[:bw_dark, :], axis=-1).ravel(),
                np.max(rgb_np[h - bw_dark :, :], axis=-1).ravel(),
                np.max(rgb_np[bw_dark : h - bw_dark, :bw_dark], axis=-1).ravel(),
                np.max(rgb_np[bw_dark : h - bw_dark, w - bw_dark :], axis=-1).ravel(),
            ]
        )
        dark_border_frac = float(np.mean(border_v <= dark_border_pixel_max_v))
        dark_border_med = float(np.median(border_v))
        if dark_border_frac >= dark_border_min_frac and dark_border_med <= dark_border_median_max_v:
            return "true_dark_bg", [], np.zeros(3, dtype=np.float32)

    # --- PHÂN TÍCH DẢI VIỀN 4 CẠNH (<= 512px để scale-invariant & tiết kiệm RAM) ---
    max_dim = max(h, w)
    if max_dim > 512:
        scale_s = 512.0 / float(max_dim)
        small_rgb = cv2.resize(
            rgb_np,
            (max(16, int(round(w * scale_s))), max(16, int(round(h * scale_s)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small_rgb = rgb_np

    sh, sw = small_rgb.shape[:2]
    bw = max(8, int(round(min(sh, sw) * border_analysis_ratio)))
    bw = min(bw, sh // 3, sw // 3)
    border_mask = np.zeros((sh, sw), dtype=bool)
    border_mask[:bw, :] = True
    border_mask[sh - bw :, :] = True
    border_mask[:, :bw] = True
    border_mask[:, sw - bw :] = True

    skin_mask = detect_skin_mask(small_rgb)
    skin_dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    skin_excl = cv2.dilate(skin_mask.astype(np.uint8) * 255, skin_dil_kernel) > 0
    bg_mask = border_mask & (~skin_excl)
    if int(np.sum(bg_mask)) < 50:
        bg_mask = border_mask

    lab = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    erode_k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edge_eval_mask = cv2.erode(bg_mask.astype(np.uint8) * 255, erode_k5) > 0
    if int(np.sum(edge_eval_mask)) < 50:
        edge_eval_mask = bg_mask

    canny_edges = cv2.Canny(blur, 50, 150) > 0
    canny_density = float(np.mean(canny_edges[edge_eval_mask]))
    lap = cv2.Laplacian(blur, cv2.CV_64F)
    lap_var = float(np.var(lap[edge_eval_mask]))

    bg_lab_pts = lab[bg_mask]
    q = (bg_lab_pts // 16.0).astype(np.int32)
    keys = q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]
    vals, cnts = np.unique(keys, return_counts=True)
    top_key = vals[int(np.argmax(cnts))]
    dominant_center = np.median(bg_lab_pts[keys == top_key], axis=0).astype(np.float32)
    dominant_ratio = float(
        np.mean(np.linalg.norm(bg_lab_pts - dominant_center, axis=1) <= cluster_lab_de)
    )

    bg_count = float(max(1, int(np.sum(bg_mask))))

    # --- NHÁNH 3: hard_shadow_bg (kiểm tra trước lifestyle_or_cluttered) ---
    neutral_mask = bg_mask & (hsv[:, :, 1] <= hard_shadow_max_s)
    neutral_count = int(np.sum(neutral_mask))
    neutral_ratio = float(neutral_count) / bg_count

    if (
        neutral_ratio >= hard_shadow_min_neutral_ratio
        and neutral_count >= 50
        and canny_density < max(max_canny_density * 1.6, 0.08)
    ):
        l_vals = lab[neutral_mask, 0]
        bright_px = l_vals >= hard_shadow_bright_min_l
        if float(np.mean(bright_px)) >= hard_shadow_bright_min_ratio:
            bright_ref_l = float(np.median(l_vals[bright_px]))
            shadow_thresh = bright_ref_l - hard_shadow_min_delta_l
            shadow_px = l_vals <= shadow_thresh
            shadow_area_ratio = float(np.sum(shadow_px)) / bg_count

            if shadow_area_ratio >= hard_shadow_min_area_ratio:
                l_u8 = np.clip(l_vals, 0, 255).astype(np.uint8)
                otsu_t, _ = cv2.threshold(l_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                g0 = l_vals[l_u8 <= otsu_t]
                g1 = l_vals[l_u8 > otsu_t]
                is_bimodal = (
                    g0.size > 0
                    and g1.size > 0
                    and float(np.mean(g1) - np.mean(g0)) >= hard_shadow_min_delta_l * 0.85
                )
                if is_bimodal:
                    bright_map = np.zeros((sh, sw), dtype=np.uint8)
                    shadow_map = np.zeros((sh, sw), dtype=np.uint8)
                    bright_map[neutral_mask] = (bright_px.astype(np.uint8) * 255)
                    shadow_map[neutral_mask] = (shadow_px.astype(np.uint8) * 255)
                    adj_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                    bright_dil = cv2.dilate(bright_map, adj_kernel)
                    if bool(np.any((bright_dil > 0) & (shadow_map > 0))):
                        return "hard_shadow_bg", [], np.zeros(3, dtype=np.float32)

    # --- NHÁNH 4: lifestyle_or_cluttered ---
    if (
        dominant_ratio < min_dom_ratio
        or canny_density > max_canny_density
        or lap_var > max_laplacian_var
    ):
        return "lifestyle_or_cluttered", [], np.zeros(3, dtype=np.float32)

    # --- NHÁNH 4b: moody_closeup_bg (nền trung tính xám đậm 65 < V < 155 + chụp cận bàn tay) ---
    if bool(cfg.get("auto_skip_tight_gaps_moody_bg", True)):
        bg_med_v = float(np.median(hsv[bg_mask, 2]))
        bg_med_s = float(np.median(hsv[bg_mask, 1]))
        skin_area_ratio = float(np.mean(skin_mask))
        fg_est_ratio = float(np.mean(np.linalg.norm(lab - dominant_center, axis=-1) > cluster_lab_de))
        subject_est_ratio = max(skin_area_ratio, fg_est_ratio)
        moody_max_s = float(cfg.get("moody_bg_max_s", 45.0))
        moody_min_subj = float(cfg.get("moody_bg_min_subject_ratio", 0.45))
        moody_min_skin = float(cfg.get("moody_bg_min_skin_ratio", 0.10))
        if (
            dark_corner_max_v < bg_med_v < min_v
            and bg_med_s <= moody_max_s
            and skin_area_ratio >= moody_min_skin
            and subject_est_ratio >= moody_min_subj
        ):
            return "moody_closeup_bg", [], np.zeros(3, dtype=np.float32)

    # --- NHÁNH 5: uniform_solid_bg (ưu tiên phát hiện cụm >= 2 góc xám studio) ---
    if len(gray_candidates) >= min_corners:
        from itertools import combinations

        best_cluster: list[int] = []
        best_score: tuple[int, int, int] = (-1, -1, -1)
        cand_ids = sorted(gray_candidates.keys())

        for size in range(len(cand_ids), min_corners - 1, -1):
            for combo in combinations(cand_ids, size):
                ok = True
                for i in range(size):
                    for j in range(i + 1, size):
                        de = float(
                            np.linalg.norm(gray_candidates[combo[i]] - gray_candidates[combo[j]])
                        )
                        if de > max_de:
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    has_both_top = 1 if (0 in combo and 1 in combo) else 0
                    top_count = (1 if 0 in combo else 0) + (1 if 1 in combo else 0)
                    score = (has_both_top, size, top_count)
                    if score > best_score:
                        best_score = score
                        best_cluster = list(combo)

        if len(best_cluster) >= min_corners:
            median_bg_lab = np.median(
                np.stack([gray_candidates[i] for i in best_cluster], axis=0), axis=0
            ).astype(np.float32)
            return "uniform_solid_bg", best_cluster, median_bg_lab

    return "uniform_solid_bg", [], dominant_center


def fill_small_holes(alpha_u8: np.ndarray, max_hole_area_ratio: float = 0.0005) -> np.ndarray:
    """Chỉ lấp các lỗ nhỏ li ti (< max_hole_area_ratio diện tích ảnh) trong mask.

    Tránh dùng binary_fill_holes toàn cục làm lấp mất các khe nền hẹp giữa các ngón tay.
    """
    from scipy.ndimage import binary_fill_holes

    h, w = alpha_u8.shape[:2]
    fg_bin = alpha_u8 >= 128
    filled = binary_fill_holes(fg_bin)
    all_holes = filled & (~fg_bin)
    if not np.any(all_holes):
        return alpha_u8

    max_hole_px = max(1, int(h * w * max_hole_area_ratio))
    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(
        all_holes.astype(np.uint8), connectivity=8
    )
    out = alpha_u8
    copied = False
    for lbl in range(1, n_cc):
        if int(cc_stats[lbl, cv2.CC_STAT_AREA]) < max_hole_px:
            if not copied:
                out = alpha_u8.copy()
                copied = True
            out[cc_labels == lbl] = 255
    return out


def restore_finger_gap_background(
    rgb_np: np.ndarray,
    alpha_u8: np.ndarray,
    alpha_product_u8: np.ndarray,
    skin_mask: np.ndarray,
    bg_lab: np.ndarray,
    lab_de_tol: float = 18.0,
    prod_alpha_max: float = 0.35,
) -> tuple[np.ndarray, int]:
    """Khôi phục khe nền xám/tối bị kẹt giữa các ngón tay sau khi gộp mask cứu hộ.

    Ép alpha = 0 cho mọi pixel đồng thời thỏa mãn:
    (a) màu gần trùng màu nền chủ đạo ở 4 góc (ΔE <= lab_de_tol trong LAB),
    (b) không thuộc vùng màu da (skin_mask == False),
    (c) model chính (alpha_product) đã đánh dấu là nền (alpha_product < prod_alpha_max).
    """
    h, w = rgb_np.shape[:2]
    if bg_lab is None or float(np.linalg.norm(bg_lab)) < 1e-3:
        cs = max(12, min(40, h // 20, w // 20))
        corner_patches = [
            rgb_np[:cs, :cs],
            rgb_np[:cs, w - cs :],
            rgb_np[h - cs :, :cs],
            rgb_np[h - cs :, w - cs :],
        ]
        lab_pts = np.concatenate(
            [
                cv2.cvtColor(p, cv2.COLOR_RGB2LAB).astype(np.float32).reshape(-1, 3)
                for p in corner_patches
            ],
            axis=0,
        )
        q = (lab_pts // 16.0).astype(np.int32)
        keys = q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]
        vals, cnts = np.unique(keys, return_counts=True)
        top_key = vals[int(np.argmax(cnts))]
        bg_lab_ref = np.median(lab_pts[keys == top_key], axis=0).astype(np.float32)
    else:
        bg_lab_ref = np.asarray(bg_lab, dtype=np.float32).reshape(3)

    lab = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2LAB).astype(np.float32)
    de = np.linalg.norm(lab - bg_lab_ref, axis=-1)
    prod_thresh = int(round(prod_alpha_max * 255.0))
    gap_mask = (
        (alpha_u8 > 0)
        & (de <= float(lab_de_tol))
        & (~skin_mask)
        & (alpha_product_u8 < prod_thresh)
    )
    count = int(np.sum(gap_mask))
    if count == 0:
        return alpha_u8, 0
    out = alpha_u8.copy()
    out[gap_mask] = 0
    return out, count


def has_detached_top_edge_object(
    alpha_np: np.ndarray,
    alpha_threshold: int = 12,
    edge_touch_margin_ratio: float = 0.008,
    min_area_ratio: float = 0.003,
) -> bool:
    """Phát hiện vật thể phụ tách rời chạm mép trên (như chai/lọ nền góc trên ảnh cận cảnh tay)."""
    h, w = alpha_np.shape[:2]
    fg = (alpha_np >= alpha_threshold).astype(np.uint8)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    min_area = max(64, int(h * w * min_area_ratio))
    top_margin = max(2, int(round(h * edge_touch_margin_ratio)))

    sig_top_ys: list[int] = []
    for lbl in range(1, n_cc):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_area:
            sig_top_ys.append(int(stats[lbl, cv2.CC_STAT_TOP]))

    if len(sig_top_ys) < 2:
        return False
    has_top_touch = any(y <= top_margin for y in sig_top_ys)
    has_non_top = any(y > top_margin for y in sig_top_ys)
    return has_top_touch and has_non_top


def detect_tight_finger_gaps(
    rgb_np: np.ndarray,
    alpha_np: np.ndarray,
    cfg: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Phát hiện khe hẹp khó tách nằm sâu bên trong bao lồi (convex hull) của bàn tay.

    Dùng phép đóng hình thái học MORPH_CLOSE (kernel ~3-4% chiều rộng) để tìm các
    vùng khe hẹp kéo dài (`closed_mask - fg_mask`). Trả về (True, detail) nếu có
    >= `tight_gap_min_count` khe hẹp kéo dài VÀ vùng khe có bóng tối đậm (V < 110)
    HOẶC có nhiều mảnh nhiễu nhỏ / viền bán trong suốt lởm chởm.
    """
    cfg = cfg or {}
    h, w = alpha_np.shape[:2]
    max_dim = max(h, w)
    if max_dim > 512:
        scale_s = 512.0 / float(max_dim)
        sw = max(32, int(round(w * scale_s)))
        sh = max(32, int(round(h * scale_s)))
        small_rgb = cv2.resize(rgb_np, (sw, sh), interpolation=cv2.INTER_AREA)
        small_alpha = cv2.resize(alpha_np, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        sh, sw = h, w
        small_rgb = rgb_np
        small_alpha = alpha_np

    if float(np.mean(detect_skin_mask(small_rgb))) < 0.05:
        return False, ""

    fg_mask = (small_alpha >= 128).astype(np.uint8) * 255
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_cnt_area = float(sh * sw) * 0.01
    sig_pts = [cnt for cnt in contours if cv2.contourArea(cnt) >= min_cnt_area]
    if not sig_pts:
        return False, ""

    hull = cv2.convexHull(np.vstack(sig_pts))
    hull_mask = np.zeros((sh, sw), dtype=np.uint8)
    cv2.fillConvexPoly(hull_mask, hull, 255)
    hull_inner = cv2.erode(
        hull_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1
    )

    kernel_ratio = float(cfg.get("tight_gap_kernel_ratio", 0.035))
    k = max(9, int(round(sw * kernel_ratio))) | 1
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, close_kernel)
    gap_mask = ((closed_mask > 0) & (fg_mask == 0) & (hull_inner > 0)).astype(np.uint8)

    if not np.any(gap_mask):
        return False, ""

    min_gap_area = max(16, int(sh * sw * 0.0003))
    min_len_px = max(12, int(round(sw * 0.03)))
    min_gap_count = int(cfg.get("tight_gap_min_count", 2))

    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(gap_mask, connectivity=8)
    elongated_mask = np.zeros((sh, sw), dtype=bool)
    elongated_count = 0

    for lbl in range(1, n_cc):
        area = int(cc_stats[lbl, cv2.CC_STAT_AREA])
        if area < min_gap_area:
            continue
        comp_mask = (cc_labels == lbl).astype(np.uint8)
        pts = cv2.findNonZero(comp_mask)
        if pts is None or len(pts) < 5:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        major = max(float(rw), float(rh))
        minor = max(1.0, min(float(rw), float(rh)))
        aspect = major / minor
        if aspect >= 1.8 or major >= float(min_len_px):
            elongated_mask |= comp_mask > 0
            elongated_count += 1

    if elongated_count < min_gap_count:
        return False, ""

    hsv_small = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2HSV)
    dark_v_thresh = float(cfg.get("tight_gap_dark_v_threshold", 110.0))
    dark_min_frac = float(cfg.get("tight_gap_dark_min_fraction", 0.25))
    semi_min_frac = float(cfg.get("tight_gap_semi_alpha_min_fraction", 0.18))
    min_speck_count = int(cfg.get("tight_gap_min_speck_count", 3))

    dark_frac = float(np.mean(hsv_small[elongated_mask, 2] < dark_v_thresh))

    rim_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    gap_rim = cv2.dilate(elongated_mask.astype(np.uint8) * 255, rim_k) > 0
    rim_alpha = small_alpha[gap_rim]
    semi_frac = float(np.mean((rim_alpha >= 15) & (rim_alpha <= 240))) if rim_alpha.size > 0 else 0.0

    # Đếm mảnh nhiễu nhỏ tách rời nằm bên trong bao lồi bàn tay
    fg_inner = ((small_alpha >= 128) & (hull_inner > 0)).astype(np.uint8)
    n_fg, _, fg_stats, _ = cv2.connectedComponentsWithStats(fg_inner, connectivity=8)
    max_speck_area = max(32, int(sh * sw * 0.002))
    speck_count = sum(
        1
        for i in range(1, n_fg)
        if 16 <= int(fg_stats[i, cv2.CC_STAT_AREA]) < max_speck_area
    )

    has_dark = dark_frac >= dark_min_frac
    has_noisy = semi_frac >= semi_min_frac or speck_count >= min_speck_count
    if has_dark or has_noisy:
        detail = f"gaps={elongated_count},dark={dark_frac:.2f},semi={semi_frac:.2f},specks={speck_count}"
        return True, detail
    return False, ""


def detect_skin_mask(rgb_np: np.ndarray) -> np.ndarray:
    """Phát hiện vùng da tay đa tông màu (da sáng, trung bình, da tối), loại bỏ xám trung tính."""
    ycrcb = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2YCrCb)
    hsv = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2HSV)

    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Dải da sáng & trung bình + mở rộng cho da ngăm/tối ấm
    skin_std = (cr >= 133) & (cr <= 180) & (cb >= 75) & (cb <= 132) & (sat >= 22) & (val >= 35)
    skin_dark = (cr >= 131) & (cr <= 178) & (cb >= 80) & (cb <= 130) & (sat >= 28) & (val >= 25)
    skin = (skin_std | skin_dark).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, kernel)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel)
    return skin > 0


def compute_gray_floodfill_fg_mask(
    rgb_np: np.ndarray,
    qualifying_corners: list[int],
    bg_lab: np.ndarray,
    cfg: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Flood-fill nền xám sáng từ các góc/viền đạt chuẩn trong không gian LAB/HSV.

    Trả về: (fg_mask_u8 [0..255], skin_mask_bool) ở kích thước gốc.
    """
    from scipy.ndimage import binary_fill_holes

    cfg = cfg or {}
    chroma_tol = float(cfg.get("gray_bg_lab_chroma_tol", 7.0))
    l_tol = float(cfg.get("gray_bg_lab_l_tol", 18.0))
    max_s = max(float(cfg.get("gray_bg_max_s", 20.0)), 18.0)

    orig_h, orig_w = rgb_np.shape[:2]
    max_side = 1280
    scale = min(1.0, max_side / float(max(orig_h, orig_w)))
    if scale < 1.0:
        work_w = max(16, int(round(orig_w * scale)))
        work_h = max(16, int(round(orig_h * scale)))
        work_rgb = cv2.resize(rgb_np, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        work_w, work_h = orig_w, orig_h
        work_rgb = rgb_np

    skin_work = detect_skin_mask(work_rgb)
    lab = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2HSV)

    l_dist = np.abs(lab[:, :, 0] - float(bg_lab[0]))
    chroma_dist = np.sqrt(
        (lab[:, :, 1] - float(bg_lab[1])) ** 2 + (lab[:, :, 2] - float(bg_lab[2])) ** 2
    )
    sat = hsv[:, :, 1]

    bg_candidate = (chroma_dist <= chroma_tol) & (l_dist <= l_tol) & (sat <= max_s) & (~skin_work)

    # Tìm các thành phần liên thông của nền xám chạm viền/góc đạt chuẩn
    bg_u8 = bg_candidate.astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(bg_u8, connectivity=4)

    seed_labels: set[int] = set()
    cs = max(8, min(28, work_h // 20, work_w // 20))
    corner_slices = {
        0: (slice(0, cs), slice(0, cs)),
        1: (slice(0, cs), slice(work_w - cs, work_w)),
        2: (slice(work_h - cs, work_h), slice(0, cs)),
        3: (slice(work_h - cs, work_h), slice(work_w - cs, work_w)),
    }
    for c_idx in qualifying_corners:
        ys_sl, xs_sl = corner_slices.get(c_idx, (slice(0, 1), slice(0, 1)))
        vals = np.unique(labels[ys_sl, xs_sl])
        for v in vals:
            if v > 0:
                seed_labels.add(int(v))

    # Fallback thêm từ 4 biên nếu seed rỗng
    if not seed_labels:
        for edge_vals in (
            labels[0, :],
            labels[-1, :],
            labels[:, 0],
            labels[:, -1],
        ):
            for v in np.unique(edge_vals):
                if v > 0:
                    seed_labels.add(int(v))

    bg_connected = np.isin(labels, list(seed_labels)) if seed_labels else np.zeros((work_h, work_w), dtype=bool)
    fg_bool = ~bg_connected

    # Làm sạch đốm nhiễu nhỏ & lấp lỗ rỗng bên trong chủ thể (phản quang trên móng/nắp)
    fg_u8 = fg_bool.astype(np.uint8) * 255
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, k3)
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, k3)

    # Giữ lại thành phần chính + các mảnh có ý nghĩa (loại nhiễu viền nhỏ)
    n_fg, fg_labels, fg_stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    min_fg_area = max(32, int(work_h * work_w * 0.0005))
    cleaned_fg = np.zeros((work_h, work_w), dtype=bool)
    for lbl in range(1, n_fg):
        if fg_stats[lbl, cv2.CC_STAT_AREA] >= min_fg_area:
            cleaned_fg |= fg_labels == lbl

    if np.any(cleaned_fg):
        cleaned_fg = binary_fill_holes(cleaned_fg)

    fg_final_work = cleaned_fg.astype(np.uint8) * 255
    if scale < 1.0:
        fg_out = cv2.resize(fg_final_work, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        skin_out = (
            cv2.resize(skin_work.astype(np.uint8) * 255, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) > 127
        )
    else:
        fg_out = fg_final_work
        skin_out = skin_work

    return fg_out, skin_out


def guided_filter_alpha(
    guide_rgb: np.ndarray,
    src_alpha_u8: np.ndarray,
    radius: int = 6,
    eps: float = 1e-3,
) -> np.ndarray:
    """Guided Filter (OpenCV boxFilter) ép biên mask cứu hộ ôm sát vào mép ngón tay thật."""
    r = max(1, int(radius))
    ksize = (2 * r + 1, 2 * r + 1)

    guide_i = cv2.cvtColor(guide_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) * (1.0 / 255.0)
    p = src_alpha_u8.astype(np.float32) * (1.0 / 255.0)

    mean_i = cv2.boxFilter(guide_i, -1, ksize)
    mean_p = cv2.boxFilter(p, -1, ksize)
    corr_ip = cv2.boxFilter(guide_i * p, -1, ksize)
    del p

    cov_ip = corr_ip - mean_i * mean_p
    del corr_ip

    mean_ii = cv2.boxFilter(guide_i * guide_i, -1, ksize)
    var_i = mean_ii - mean_i * mean_i
    del mean_ii

    a = cov_ip / (var_i + float(eps))
    del cov_ip, var_i
    b = mean_p - a * mean_i
    del mean_i, mean_p

    mean_a = cv2.boxFilter(a, -1, ksize)
    del a
    mean_b = cv2.boxFilter(b, -1, ksize)
    del b

    q = mean_a * guide_i + mean_b
    del mean_a, mean_b, guide_i
    np.clip(q, 0.0, 1.0, out=q)
    out = (q * 255.0).astype(np.uint8)
    del q
    return out


def refine_gray_halo_rim(
    rgb_np: np.ndarray,
    alpha_u8: np.ndarray,
    bg_lab: np.ndarray,
    cfg: dict[str, Any] | None = None,
) -> np.ndarray:
    """Co nhẹ / khử pixel xám bão hòa thấp còn sót trên dải viền ngoài 1px (chống ám viền xám).

    Tuyệt đối không ăn vào lõi chủ thể hay vùng da tay.
    """
    cfg = cfg or {}
    h, w = alpha_u8.shape[:2]
    if h < 8 or w < 8 or not np.any(alpha_u8 > 5):
        return alpha_u8

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    solid = (alpha_u8 >= 245).astype(np.uint8)
    core = cv2.erode(solid, k3, iterations=1)
    rim = (alpha_u8 > 5) & (core == 0)
    del solid, core

    if not np.any(rim):
        return alpha_u8

    ys, xs = np.where(rim)
    y0, y1 = max(0, int(ys.min()) - 2), min(h, int(ys.max()) + 3)
    x0, x1 = max(0, int(xs.min()) - 2), min(w, int(xs.max()) + 3)

    crop_rgb = rgb_np[y0:y1, x0:x1]
    crop_rim = rim[y0:y1, x0:x1]
    del rim

    lab = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
    skin_crop = detect_skin_mask(crop_rgb)

    chroma_dist = np.sqrt(
        (lab[:, :, 1] - float(bg_lab[1])) ** 2 + (lab[:, :, 2] - float(bg_lab[2])) ** 2
    )
    l_dist = np.abs(lab[:, :, 0] - float(bg_lab[0]))
    sat = hsv[:, :, 1]

    chroma_tol = float(cfg.get("gray_bg_lab_chroma_tol", 7.0)) + 5.0
    l_tol = float(cfg.get("gray_bg_lab_l_tol", 18.0)) + 8.0
    max_s = max(24.0, float(cfg.get("gray_bg_max_s", 30.0)))

    is_gray_rim = crop_rim & (sat <= max_s) & (chroma_dist <= chroma_tol) & (l_dist <= l_tol) & (~skin_crop)
    if not np.any(is_gray_rim):
        return alpha_u8

    out = alpha_u8.copy()
    crop_out = out[y0:y1, x0:x1]
    crop_out[is_gray_rim] = 0
    return out


def _build_ort_session_options(providers: list[str]) -> Any:
    """Tạo ONNX Runtime SessionOptions tối ưu RAM khi chạy trên CPU.

    Tắt CPU memory arena & memory pattern để OS thu hồi RAM ngay sau mỗi lần suy luận,
    đồng thời giới hạn số thread để tránh nhân bản buffer khổng lồ trên ảnh lớn.
    """
    import onnxruntime as ort

    opts = ort.SessionOptions()
    if "CUDAExecutionProvider" not in providers:
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.enable_mem_reuse = True
        opts.intra_op_num_threads = min(4, max(1, (os.cpu_count() or 4) // 2))
        opts.inter_op_num_threads = 1
    return opts


def smooth_alpha_mask(
    alpha_u8: np.ndarray,
    smoothness: float = 1.0,
    max_dim_cap: int = 2048,
) -> np.ndarray:
    """Khử răng cưa & làm mượt đường cong Alpha bằng Bilateral Filter + Supersampling giới hạn RAM."""
    s = max(0.0, min(2.0, float(smoothness)))
    if s <= 0.0:
        return alpha_u8

    # Bước 1: Edge-preserving smoothing giữ góc sắc nét, bo tròn đường cong nắp/đáy hũ
    sigma_color = max(8.0, 24.0 * s)
    sigma_space = max(1.0, 2.5 * s)
    alpha_bi = cv2.bilateralFilter(alpha_u8, d=5, sigmaColor=sigma_color, sigmaSpace=sigma_space)

    # Bước 2: Supersampling 2x nhưng chặn trần tối đa tại max_dim_cap (mặc định 2048px)
    h, w = alpha_bi.shape[:2]
    max_dim = max(h, w)
    if max_dim < 16:
        return alpha_bi

    cap = max(512, int(max_dim_cap))
    if max_dim < cap:
        ss_factor = min(2.0, float(cap) / float(max_dim))
        up_w = max(w, int(round(w * ss_factor)))
        up_h = max(h, int(round(h * ss_factor)))
        alpha_up = cv2.resize(alpha_bi, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
    else:
        ss_factor = 1.0
        alpha_up = alpha_bi

    sigma_blur = max(0.4, 0.95 * s)
    ksize = max(3, int(round(sigma_blur * 4.0)) | 1)
    alpha_blur = cv2.GaussianBlur(alpha_up.astype(np.float32), (ksize, ksize), sigmaX=sigma_blur)
    del alpha_up, alpha_bi

    # Chỉnh tương phản mượt kiểu Levels + S-curve nhẹ in-place trên float32 để tiết kiệm RAM
    alpha_blur *= 1.0 / 255.0
    np.clip(alpha_blur, 0.0, 1.0, out=alpha_blur)
    clip_pad = 0.03 * min(1.0, s)
    if clip_pad > 0.0:
        alpha_blur -= clip_pad
        alpha_blur /= max(0.1, 1.0 - 2.0 * clip_pad)
        np.clip(alpha_blur, 0.0, 1.0, out=alpha_blur)
    s_curve = alpha_blur * alpha_blur * (3.0 - 2.0 * alpha_blur)
    alpha_blur *= 0.70
    s_curve *= 0.30
    alpha_blur += s_curve
    del s_curve
    alpha_blur *= 255.0

    if ss_factor > 1.0:
        alpha_down = cv2.resize(alpha_blur, (w, h), interpolation=cv2.INTER_AREA)
        del alpha_blur
    else:
        alpha_down = alpha_blur

    out = np.clip(alpha_down, 0, 255).astype(np.uint8)
    del alpha_down
    return out


def resize_rgba_premultiplied(rgba_img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Resize ảnh RGBA trên không gian Premultiplied Alpha (float32) bằng LANCZOS.

    Triệt tiêu hoàn toàn viền xám/đen và răng cưa khi thu phóng chủ thể.
    """
    rgba = np.array(rgba_img.convert("RGBA"), dtype=np.float32) / 255.0
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3]

    if rgba.shape[1] == target_w and rgba.shape[0] == target_h:
        return rgba_img.convert("RGBA")

    rgb_pm = rgb * alpha[:, :, None]

    resized_channels: list[np.ndarray] = []
    for ch_idx in range(3):
        ch_pil = Image.fromarray(rgb_pm[:, :, ch_idx], mode="F")
        ch_res = ch_pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
        resized_channels.append(np.array(ch_res, dtype=np.float32))

    a_res = np.array(
        Image.fromarray(alpha, mode="F").resize((target_w, target_h), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )
    a_res = np.clip(a_res, 0.0, 1.0)

    rgb_pm_out = np.stack(resized_channels, axis=-1)
    safe_a = np.maximum(a_res[:, :, None], 1e-4)
    rgb_out = np.where(a_res[:, :, None] > 1e-4, np.clip(rgb_pm_out / safe_a, 0.0, 1.0), 0.0)

    out_rgba = np.empty((target_h, target_w, 4), dtype=np.uint8)
    out_rgba[:, :, :3] = np.clip(np.round(rgb_out * 255.0), 0, 255).astype(np.uint8)
    out_rgba[:, :, 3] = np.clip(np.round(a_res * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(out_rgba, mode="RGBA")


def apply_interior_unsharp_mask(
    rgba_img: Image.Image,
    radius: float = 1.0,
    percent: int = 65,
    threshold: int = 3,
    erode_px: int = 3,
) -> Image.Image:
    """Chỉ áp dụng Unsharp Mask vào lõi chủ thể (co mask vào erode_px pixel).

    Giữ chữ in trên bao bì sắc nét nhưng tuyệt đối không làm răng cưa/gắt viền ngoài.
    """
    rgba = rgba_img.convert("RGBA")
    rgb_pil = rgba.convert("RGB")
    alpha_pil = rgba.getchannel("A")
    alpha_np = np.array(alpha_pil)

    sharpened_np = np.array(
        rgb_pil.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold)),
        dtype=np.float32,
    )
    orig_np = np.array(rgb_pil, dtype=np.float32)

    ep = max(1, int(erode_px))
    interior_bin = (alpha_np >= 245).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ep + 1, 2 * ep + 1))
    eroded = cv2.erode(interior_bin, kernel, iterations=1).astype(np.float32)
    blend = cv2.GaussianBlur(eroded, (3, 3), sigmaX=0.8)[:, :, None]

    out_rgb = np.clip(sharpened_np * blend + orig_np * (1.0 - blend), 0, 255).astype(np.uint8)
    out_rgba = Image.fromarray(out_rgb, mode="RGB").convert("RGBA")
    out_rgba.putalpha(alpha_pil)
    return out_rgba


@dataclass
class SubjectAnalysis:
    """Kết quả phân tích bounding box và trạng thái chạm cạnh của chủ thể."""

    orig_w: int
    orig_h: int
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1) exclusive x1, y1
    touch_left: bool
    touch_right: bool
    touch_top: bool
    touch_bottom: bool
    area_ratio: float
    bbox_area_ratio: float

    @property
    def is_edge_touching(self) -> bool:
        return self.touch_left or self.touch_right or self.touch_top or self.touch_bottom

    @property
    def touched_edges(self) -> list[str]:
        edges: list[str] = []
        if self.touch_top:
            edges.append("top")
        if self.touch_bottom:
            edges.append("bottom")
        if self.touch_left:
            edges.append("left")
        if self.touch_right:
            edges.append("right")
        return edges


@dataclass
class PlacementPlan:
    """Kế hoạch đặt chủ thể lên canvas vuông 1:1."""

    mode: str  # "anchored (bottom,right)" hoặc "centered_padded"
    crop_bbox: tuple[int, int, int, int]
    scale: float
    new_w: int
    new_h: int
    paste_x: int
    paste_y: int
    add_shadow: bool


@dataclass
class ProcessResult:
    """Kết quả xử lý một ảnh để ghi báo cáo CSV & hiển thị UI."""

    status: str  # "Success" | "Skipped" | "Error"
    output_basename: str
    original_size: str
    bg_removed: str
    placement_mode: str
    upscaled: str
    upscale_factor: float
    web_path: Optional[Path] = None
    social_path: Optional[Path] = None
    web_size_kb: float = 0.0
    social_size_kb: float = 0.0
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def analyze_subject_bounds(
    alpha_np: np.ndarray,
    orig_w: int,
    orig_h: int,
    alpha_threshold_bbox: int = 12,
    edge_touch_margin_ratio: float = 0.008,
    edge_touch_min_span_ratio: float = 0.03,
) -> Optional[SubjectAnalysis]:
    """Phân tích bounding box sạch nhiễu và kiểm tra chủ thể chạm 4 mép ảnh gốc."""
    mask = alpha_np >= alpha_threshold_bbox
    if not np.any(mask):
        return None

    # Loại bỏ đốm alpha rác rất nhỏ
    mask_u8 = mask.astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    min_area = max(16, int(orig_w * orig_h * 0.0002))
    if num_labels > 1:
        clean_mask = np.zeros_like(mask)
        for idx in range(1, num_labels):
            if stats[idx, cv2.CC_STAT_AREA] >= min_area:
                clean_mask |= labels == idx
        if np.any(clean_mask):
            mask = clean_mask

    ys, xs = np.where(mask)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1

    margin_x = max(4, int(round(orig_w * edge_touch_margin_ratio)))
    margin_y = max(4, int(round(orig_h * edge_touch_margin_ratio)))
    min_span_x = max(6, int(round(orig_w * edge_touch_min_span_ratio)))
    min_span_y = max(6, int(round(orig_h * edge_touch_min_span_ratio)))

    touch_left = int(np.sum(np.any(mask[:, :margin_x], axis=1))) >= min_span_y
    touch_right = int(np.sum(np.any(mask[:, orig_w - margin_x :], axis=1))) >= min_span_y
    touch_top = int(np.sum(np.any(mask[:margin_y, :], axis=0))) >= min_span_x
    touch_bottom = int(np.sum(np.any(mask[orig_h - margin_y :, :], axis=0))) >= min_span_x

    area_ratio = float(np.sum(mask)) / float(orig_w * orig_h)
    bbox_area_ratio = float((x1 - x0) * (y1 - y0)) / float(orig_w * orig_h)

    return SubjectAnalysis(
        orig_w=orig_w,
        orig_h=orig_h,
        bbox=(x0, y0, x1, y1),
        touch_left=touch_left,
        touch_right=touch_right,
        touch_top=touch_top,
        touch_bottom=touch_bottom,
        area_ratio=area_ratio,
        bbox_area_ratio=bbox_area_ratio,
    )


def compute_smart_placement(
    analysis: SubjectAnalysis,
    target_size: int,
    padding_ratio: float = 0.12,
    contact_shadow_enabled: bool = True,
) -> PlacementPlan:
    """Tính toán tọa độ neo cạnh (Case 1) hoặc canh giữa + padding 12% (Case 2)."""
    x0, y0, x1, y1 = analysis.bbox
    subj_w = max(1, x1 - x0)
    subj_h = max(1, y1 - y0)

    if analysis.is_edge_touching:
        pad_l = 0.0 if analysis.touch_left else padding_ratio
        pad_r = 0.0 if analysis.touch_right else padding_ratio
        pad_t = 0.0 if analysis.touch_top else padding_ratio
        pad_b = 0.0 if analysis.touch_bottom else padding_ratio

        avail_w = target_size * max(0.1, 1.0 - pad_l - pad_r)
        avail_h = target_size * max(0.1, 1.0 - pad_t - pad_b)
        scale = min(avail_w / subj_w, avail_h / subj_h)

        new_w = max(1, int(round(subj_w * scale)))
        new_h = max(1, int(round(subj_h * scale)))
        new_w = min(target_size, new_w)
        new_h = min(target_size, new_h)

        # Căn ngang
        if analysis.touch_left and not analysis.touch_right:
            paste_x = 0
        elif analysis.touch_right and not analysis.touch_left:
            paste_x = target_size - new_w
        else:
            paste_x = int(round((target_size - new_w) / 2.0))

        # Căn dọc
        if analysis.touch_top and not analysis.touch_bottom:
            paste_y = 0
        elif analysis.touch_bottom and not analysis.touch_top:
            paste_y = target_size - new_h
        else:
            paste_y = int(round((target_size - new_h) / 2.0))

        edges_str = ",".join(analysis.touched_edges)
        return PlacementPlan(
            mode=f"anchored ({edges_str})",
            crop_bbox=(x0, y0, x1, y1),
            scale=scale,
            new_w=new_w,
            new_h=new_h,
            paste_x=max(0, min(target_size - new_w, paste_x)),
            paste_y=max(0, min(target_size - new_h, paste_y)),
            add_shadow=False,
        )

    # Case 2: Sản phẩm độc lập không chạm cạnh -> tight crop, canh giữa, padding 12%
    avail = target_size * max(0.1, 1.0 - 2.0 * padding_ratio)
    scale = min(avail / subj_w, avail / subj_h)
    new_w = max(1, min(target_size, int(round(subj_w * scale))))
    new_h = max(1, min(target_size, int(round(subj_h * scale))))
    paste_x = int(round((target_size - new_w) / 2.0))
    paste_y = int(round((target_size - new_h) / 2.0))

    return PlacementPlan(
        mode="centered_padded",
        crop_bbox=(x0, y0, x1, y1),
        scale=scale,
        new_w=new_w,
        new_h=new_h,
        paste_x=paste_x,
        paste_y=paste_y,
        add_shadow=contact_shadow_enabled,
    )


def render_contact_shadow(
    canvas_size: int,
    subject_rgba: Image.Image,
    paste_x: int,
    paste_y: int,
    opacity: float = 0.16,
    blur_ratio: float = 0.025,
    height_ratio: float = 0.038,
) -> Image.Image:
    """Tạo lớp bóng đổ tiếp xúc (soft contact shadow) 2 tầng ngay dưới đáy sản phẩm."""
    shadow_layer = np.zeros((canvas_size, canvas_size, 4), dtype=np.uint8)
    alpha = np.array(subject_rgba.getchannel("A"))
    subj_h, subj_w = alpha.shape[:2]
    if subj_h < 4 or subj_w < 4:
        return Image.fromarray(shadow_layer, mode="RGBA")

    # Phân tích 8% phần đáy chủ thể để tìm bề rộng chân đế thực tế
    band_h = max(3, int(round(subj_h * 0.08)))
    bottom_band = alpha[subj_h - band_h :, :] >= 32
    xs = np.where(np.any(bottom_band, axis=0))[0]
    if xs.size >= 3:
        base_left = int(xs.min())
        base_right = int(xs.max())
    else:
        base_left = int(subj_w * 0.15)
        base_right = int(subj_w * 0.85)

    base_width = max(12, base_right - base_left)
    center_x = paste_x + (base_left + base_right) // 2
    base_y = min(canvas_size - 4, paste_y + subj_h - max(1, int(subj_h * 0.008)))

    shadow_h = max(8, int(round(canvas_size * height_ratio)))
    blur_sigma = max(2.0, canvas_size * blur_ratio)

    # Tầng 1: Bóng ambient rộng và rất mềm
    ambient_mask = np.zeros((canvas_size, canvas_size), dtype=np.float32)
    cv2.ellipse(
        ambient_mask,
        center=(center_x, min(canvas_size - 2, base_y + shadow_h // 6)),
        axes=(max(6, int(base_width * 0.52)), max(3, int(shadow_h * 0.48))),
        angle=0,
        startAngle=0,
        endAngle=360,
        color=float(opacity * 0.55),
        thickness=-1,
    )
    ksize_a = int(round(blur_sigma * 2.8)) | 1
    ambient_mask = cv2.GaussianBlur(ambient_mask, (ksize_a, ksize_a), sigmaX=blur_sigma * 1.15)

    # Tầng 2: Lõi bóng tiếp xúc gọn sát đáy để neo sản phẩm chắc chắn
    core_mask = np.zeros((canvas_size, canvas_size), dtype=np.float32)
    cv2.ellipse(
        core_mask,
        center=(center_x, min(canvas_size - 2, base_y + max(1, shadow_h // 12))),
        axes=(max(4, int(base_width * 0.41)), max(2, int(shadow_h * 0.22))),
        angle=0,
        startAngle=0,
        endAngle=360,
        color=float(opacity * 0.90),
        thickness=-1,
    )
    ksize_c = max(3, int(round(blur_sigma * 1.2)) | 1)
    core_mask = cv2.GaussianBlur(core_mask, (ksize_c, ksize_c), sigmaX=max(1.0, blur_sigma * 0.45))

    # Gộp 2 tầng bóng màu xám trung tính hơi mát
    combined_alpha = np.clip(1.0 - (1.0 - ambient_mask) * (1.0 - core_mask), 0.0, 0.45)
    shadow_layer[:, :, 0] = 35
    shadow_layer[:, :, 1] = 35
    shadow_layer[:, :, 2] = 40
    shadow_layer[:, :, 3] = np.clip(combined_alpha * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(shadow_layer, mode="RGBA")


def decontaminate_edges(rgba_img: Image.Image) -> tuple[Image.Image, str]:
    """Khử viền màu (edge decontamination) chỉ trên vùng biên bán trong suốt.

    Giữ nguyên 100% pixel lõi đục (alpha >= 0.98) để không làm biến đổi màu
    của chủ thể màu trắng (móng trắng, hũ trắng mờ).
    """
    rgba = np.array(rgba_img.convert("RGBA"))
    h, w = rgba.shape[:2]
    alpha_u8 = rgba[:, :, 3]
    edge_band = (alpha_u8 > 5) & (alpha_u8 < 250)
    if not np.any(edge_band):
        return rgba_img.convert("RGBA"), "none"

    ys, xs = np.where(alpha_u8 > 2)
    pad = 16
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)

    crop_rgb = rgba[y0:y1, x0:x1, :3]
    crop_alpha = alpha_u8[y0:y1, x0:x1]
    crop_edge = (crop_alpha > 5) & (crop_alpha < 250)
    if not np.any(crop_edge):
        return rgba_img.convert("RGBA"), "none"

    ch, cw = crop_rgb.shape[:2]
    method_used = "pymatting_ml"

    # Thử dùng PyMatting estimate_foreground_ml (thu nhỏ nếu quá lớn để chạy nhanh trên CPU)
    try:
        from pymatting.foreground import estimate_foreground_ml

        max_side = 1280
        scale = min(1.0, max_side / float(max(ch, cw)))
        if scale < 1.0:
            small_w = max(8, int(round(cw * scale)))
            small_h = max(8, int(round(ch * scale)))
            work_rgb = cv2.resize(crop_rgb, (small_w, small_h), interpolation=cv2.INTER_AREA)
            work_alpha = cv2.resize(crop_alpha, (small_w, small_h), interpolation=cv2.INTER_AREA)
        else:
            work_rgb = crop_rgb
            work_alpha = crop_alpha

        fg_est = estimate_foreground_ml(
            work_rgb.astype(np.float64) / 255.0,
            work_alpha.astype(np.float64) / 255.0,
            n_big_iterations=1,
            n_small_iterations=4,
        )
        fg_u8 = np.clip(fg_est * 255.0, 0, 255).astype(np.uint8)
        if scale < 1.0:
            fg_u8 = cv2.resize(fg_u8, (cw, ch), interpolation=cv2.INTER_LINEAR)
    except Exception as exc:
        logger.debug("PyMatting decontamination fallback sang OpenCV bleed (%s).", exc)
        method_used = "opencv_bleed"
        solid_mask = (crop_alpha >= 230).astype(np.uint8)
        if not np.any(solid_mask):
            return rgba_img.convert("RGBA"), "skipped"
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_u8 = crop_rgb.copy()
        cur_mask = solid_mask.copy()
        for _ in range(4):
            dilated_mask = cv2.dilate(cur_mask, kernel)
            ring = (dilated_mask > 0) & (cur_mask == 0)
            if not np.any(ring):
                break
            blurred = cv2.blur(fg_u8.astype(np.float32) * cur_mask[:, :, None], (7, 7))
            weight = cv2.blur(cur_mask.astype(np.float32), (7, 7))[:, :, None]
            valid = ring & (weight[:, :, 0] > 1e-4)
            fg_u8[valid] = np.clip(blurred[valid] / weight[valid], 0, 255).astype(np.uint8)
            cur_mask = dilated_mask

    # Chỉ hòa trộn màu khử viền trên dải biên bán trong suốt
    blend_weight = np.clip((250.0 - crop_alpha.astype(np.float32)) / 245.0, 0.0, 1.0)
    out_crop = crop_rgb.astype(np.float32).copy()
    w3 = blend_weight[:, :, None]
    mask_f = crop_edge[:, :, None]
    out_crop = np.where(
        mask_f,
        crop_rgb.astype(np.float32) * (1.0 - w3) + fg_u8.astype(np.float32) * w3,
        out_crop,
    )
    rgba[y0:y1, x0:x1, :3] = np.clip(out_crop, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA"), method_used


class BackgroundRemover:
    """Wrapper rembg hỗ trợ ưu tiên BiRefNet / bria-rmbg, tự động fallback và bảo vệ bàn tay."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.primary_model: str = str(cfg.get("primary_model", "isnet-general-use"))
        self.hero_model: str = str(cfg.get("hero_model", "birefnet-general-lite"))
        self.fallback_models: list[str] = list(
            cfg.get("fallback_models", ["birefnet-general-lite", "isnet-general-use", "u2net"])
        )
        self.alpha_matting: bool = bool(cfg.get("alpha_matting", True))
        self.fg_threshold: int = int(cfg.get("alpha_matting_foreground_threshold", 240))
        self.bg_threshold: int = int(cfg.get("alpha_matting_background_threshold", 15))
        self.erode_size: int = int(cfg.get("alpha_matting_erode_size", 8))
        self.edge_decontamination: bool = bool(cfg.get("edge_decontamination", True))

        # Cấu hình bảo vệ bàn tay (Nhánh B)
        self.human_hand_protection: bool = bool(cfg.get("human_hand_protection", True))
        self.human_seg_model: str = str(cfg.get("human_seg_model", "u2net_human_seg"))
        self.branch_b_min_area_ratio: float = float(cfg.get("branch_b_min_area_ratio", 0.12))

        self._session: Any = None
        self._active_model: Optional[str] = None
        self._failed_models: set[str] = set()
        self._human_session: Any = None
        self._human_model_unavailable: bool = False

    def _get_providers(self) -> list[str]:
        try:
            import onnxruntime as ort

            available = ort.get_available_providers()
            if "CUDAExecutionProvider" in available:
                return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        except Exception:
            pass
        return ["CPUExecutionProvider"]

    def release_sessions(self) -> None:
        """Giải phóng hoàn toàn các ONNX session để trả lại RAM cho hệ điều hành."""
        self._session = None
        self._active_model = None
        self._human_session = None
        gc.collect()

    def _ensure_session(self, model_override: Optional[str] = None) -> tuple[Any, str]:
        from rembg import new_session

        requested = model_override or self.primary_model
        candidates = [requested] + [
            m for m in self.fallback_models if m != requested
        ]
        available_candidates = [m for m in candidates if m not in self._failed_models]
        if not available_candidates:
            raise RuntimeError(
                f"Không thể nạp bất kỳ model tách nền nào cho '{requested}'."
            )

        desired = available_candidates[0]
        if self._session is not None and self._active_model == desired:
            return self._session, self._active_model

        if self._session is not None and self._active_model != desired:
            logger.info(
                "Chuyển model tách nền '%s' -> '%s': giải phóng session cũ để tiết kiệm RAM...",
                self._active_model,
                desired,
            )
            self.release_sessions()

        providers = self._get_providers()
        sess_opts = _build_ort_session_options(providers)
        errors: list[str] = []

        for model_name in available_candidates:
            try:
                logger.info("Đang nạp model tách nền '%s' (providers=%s)...", model_name, providers)
                session = new_session(model_name, sess_opts=sess_opts, providers=providers)
                self._session = session
                self._active_model = model_name
                return session, model_name
            except Exception as exc:
                self._failed_models.add(model_name)
                msg = f"{model_name}: {exc}"
                errors.append(msg)
                logger.warning("Không thể nạp model '%s' (%s). Thử model dự phòng...", model_name, exc)

        raise RuntimeError(
            "Không thể nạp bất kỳ model tách nền nào. Chi tiết: " + " | ".join(errors)
        )

    def _ensure_human_session(self) -> Any:
        if self._human_session is not None:
            return self._human_session
        if self._human_model_unavailable:
            return None

        from rembg import new_session

        try:
            providers = self._get_providers()
            sess_opts = _build_ort_session_options(providers)
            logger.info("Đang nạp model bảo vệ bàn tay '%s'...", self.human_seg_model)
            self._human_session = new_session(
                self.human_seg_model, sess_opts=sess_opts, providers=providers
            )
            return self._human_session
        except Exception as exc:
            self._human_model_unavailable = True
            logger.warning(
                "Không thể nạp model '%s' (%s). Sẽ dựa vào Flood-fill nền xám + skin tone.",
                self.human_seg_model,
                exc,
            )
            return None

    @staticmethod
    def _is_oom_error(exc: Exception) -> bool:
        msg = f"{type(exc).__name__}: {exc}".lower()
        return any(
            tok in msg
            for tok in ("memoryerror", "bad allocation", "outofmemory", "insufficient memory", "unable to allocate")
        )

    def _run_product_mask(
        self,
        rgb: Image.Image,
        model_override: Optional[str] = None,
    ) -> tuple[np.ndarray, str, list[str]]:
        from rembg import remove as rembg_remove

        target_model = model_override or self.primary_model
        notes: list[str] = []
        tried_oom: set[str] = set()

        while True:
            session, model_name = self._ensure_session(model_override=target_model)
            if model_name != target_model:
                tag = f"oom_fallback:{model_name}" if tried_oom else f"fallback_model:{model_name}"
                if tag not in notes:
                    notes.append(tag)

            try:
                out_rgba = rembg_remove(
                    rgb,
                    session=session,
                    alpha_matting=self.alpha_matting,
                    alpha_matting_foreground_threshold=self.fg_threshold,
                    alpha_matting_background_threshold=self.bg_threshold,
                    alpha_matting_erode_size=self.erode_size,
                    post_process_mask=True,
                )
                return np.array(out_rgba.convert("RGBA").getchannel("A"), dtype=np.uint8), model_name, notes
            except Exception as exc:
                gc.collect()
                if self.alpha_matting:
                    logger.warning("Alpha matting lỗi (%s), thử lại không dùng alpha_matting.", exc)
                    if "alpha_matting_fallback" not in notes:
                        notes.append("alpha_matting_fallback")
                    try:
                        out_rgba = rembg_remove(
                            rgb,
                            session=session,
                            alpha_matting=False,
                            post_process_mask=True,
                        )
                        return np.array(out_rgba.convert("RGBA").getchannel("A"), dtype=np.uint8), model_name, notes
                    except Exception as exc2:
                        exc = exc2
                        gc.collect()

                # Nếu vẫn lỗi tràn RAM -> giải phóng model nặng và thử model nhẹ hơn trong fallback_models
                if self._is_oom_error(exc) and model_name not in tried_oom:
                    tried_oom.add(model_name)
                    self._failed_models.add(model_name)
                    self._session = None
                    self._active_model = None
                    gc.collect()
                    logger.warning(
                        "Tràn RAM khi chạy model '%s' (%s). Đang chuyển sang model dự phòng nhẹ hơn...",
                        model_name,
                        exc,
                    )
                    continue
                raise

    def remove(
        self,
        pil_rgb: Image.Image,
        model_override: Optional[str] = None,
    ) -> tuple[Image.Image, str, list[str]]:
        """Tách nền ảnh RGB (Nhánh A - nền tối/phức tạp)."""
        rgb = pil_rgb.convert("RGB")
        alpha_np, model_name, notes = self._run_product_mask(rgb, model_override=model_override)
        out_rgba = rgb.convert("RGBA")
        out_rgba.putalpha(Image.fromarray(alpha_np, mode="L"))
        if self.edge_decontamination:
            out_rgba, dec_method = decontaminate_edges(out_rgba)
            notes.append(f"decontam:{dec_method}")
        return out_rgba, model_name, notes

    def remove_with_branch(
        self,
        pil_rgb: Image.Image,
        branch: str,
        qualifying_corners: list[int],
        bg_lab: np.ndarray,
        model_override: Optional[str] = None,
    ) -> tuple[Image.Image, str, list[str], list[str]]:
        """Tách nền phân nhánh với cơ chế Conditional Hand Rescue (chống phình viền xám):

        - `true_dark_bg` (khi không bật Keep Dark BG hoặc Hero ép tách nền): chạy model sản phẩm.
        - `uniform_solid_bg` (có >=2 góc xám studio) / `light_gray_studio` (+ human_hand_protection):
          1. Chạy model chỉ định (`alpha_product`) và đo độ phủ trên vùng da tay (`detect_skin_mask()`).
          2. Nếu `alpha_product` đã phủ >= 75% vùng da tay -> DÙNG THẲNG `alpha_product`,
             KHÔNG gộp thêm `u2net_human_seg` hay `flood-fill` để giữ biên ngón tay sắc nét tối đa.
          3. Chỉ khi phủ < 75% -> kích hoạt cứu hộ với mask đã co (`cv2.erode` 2px),
             KHÔNG dilate `skin_protected` ra ngoài, lọc Guided Filter + khử viền xám 1px.
        - `other_complex` / `lifestyle_or_cluttered` / `hard_shadow_bg` / nền màu trơn (+ human_hand_protection):
          LUÔN tách nền sang #FFFFFF; chỉ chạy gộp `u2net_human_seg` (đã erode 2px)
          khi vùng da >= 5% diện tích ảnh VÀ model chính phủ < 75% vùng da.
        """
        from rembg import remove as rembg_remove

        if branch == "true_dark_bg" or not self.human_hand_protection:
            out_rgba, model_name, notes = self.remove(pil_rgb, model_override=model_override)
            notes.insert(0, f"branch:{branch}")
            return out_rgba, model_name, notes, []

        skin_cov_thresh = float(self.cfg.get("hand_rescue_skin_coverage_threshold", 0.75))
        rescue_erode_px = max(1, int(self.cfg.get("hand_rescue_erode_px", 2)))
        gf_radius = max(2, int(self.cfg.get("hand_rescue_guided_filter_radius", 6)))
        max_hole_ratio = float(self.cfg.get("max_fill_hole_area_ratio", 0.0005))
        gap_lab_de = float(self.cfg.get("finger_gap_bg_lab_de", 18.0))
        gap_prod_max = float(self.cfg.get("finger_gap_product_alpha_max", 0.35))
        erode_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * rescue_erode_px + 1, 2 * rescue_erode_px + 1)
        )

        def _run_human_eroded(rgb_in: Image.Image, target_w: int, target_h: int) -> tuple[Optional[np.ndarray], str]:
            human_session = self._ensure_human_session()
            if human_session is None:
                return None, "human_seg_unavailable"
            human_rgba = None
            human_rgb = rgb_in
            alpha_human = None
            try:
                max_human_dim = 1024
                if max(target_w, target_h) > max_human_dim:
                    hs = max_human_dim / float(max(target_w, target_h))
                    human_rgb = rgb_in.resize(
                        (max(16, int(round(target_w * hs))), max(16, int(round(target_h * hs)))),
                        Image.Resampling.LANCZOS,
                    )
                human_rgba = rembg_remove(
                    human_rgb,
                    session=human_session,
                    alpha_matting=False,
                    post_process_mask=True,
                )
                alpha_human = np.array(human_rgba.convert("RGBA").getchannel("A"), dtype=np.uint8)
                if alpha_human.shape != (target_h, target_w):
                    alpha_human = cv2.resize(
                        alpha_human, (target_w, target_h), interpolation=cv2.INTER_LINEAR
                    )
                # Co nhẹ 2px trước khi gộp để KHÔNG bao giờ phình ra nền xám
                alpha_human = cv2.erode(alpha_human, erode_kernel, iterations=1)
                return alpha_human, f"union_with:{self.human_seg_model}_erode{rescue_erode_px}"
            except Exception as exc:
                logger.warning("Chạy %s lỗi (%s).", self.human_seg_model, exc)
                return None, "human_seg_failed"
            finally:
                if human_rgb is not rgb_in:
                    del human_rgb
                del human_rgba
                gc.collect()

        rgb = pil_rgb.convert("RGB")
        rgb_np = np.array(rgb)
        h, w = rgb_np.shape[:2]

        # 1. Chạy model chính (hoặc hero_model) trước tiên
        alpha_product, model_name, prod_notes = self._run_product_mask(
            rgb, model_override=model_override
        )
        gc.collect()

        # Đo độ phủ của alpha_product lên vùng da tay
        skin_mask = detect_skin_mask(rgb_np)
        skin_pixels = int(np.sum(skin_mask))
        skin_ratio = skin_pixels / float(max(1, h * w))
        skin_coverage = (
            float(np.mean(alpha_product[skin_mask] >= 128)) if skin_pixels > 0 else 1.0
        )

        # --- NHÁNH C: không phải studio xám (other_complex / lifestyle / hard_shadow / nền màu trơn) ---
        is_gray_studio = (
            branch == "light_gray_studio"
            or (branch == "uniform_solid_bg" and len(qualifying_corners) >= 2)
        )
        if not is_gray_studio:
            other_skin_min = float(self.cfg.get("other_complex_skin_min_ratio", 0.05))
            notes_c: list[str] = list(prod_notes)

            if skin_ratio < other_skin_min or skin_coverage >= skin_cov_thresh:
                notes_c.insert(
                    0,
                    f"branch:C_other_complex (skin={skin_ratio * 100:.1f}%,cov={skin_coverage * 100:.1f}%)",
                )
                if skin_ratio >= other_skin_min:
                    notes_c.append(f"hand_ok_skip_rescue (skin_cov={skin_coverage * 100:.1f}%)")
                del skin_mask, rgb_np
                out_rgba = rgb.convert("RGBA")
                out_rgba.putalpha(Image.fromarray(alpha_product, mode="L"))
                del alpha_product
                if self.edge_decontamination:
                    out_rgba, dec_method = decontaminate_edges(out_rgba)
                    notes_c.append(f"decontam:{dec_method}")
                return out_rgba, model_name, notes_c, []

            notes_c.insert(
                0,
                f"branch:C_other_complex_skin_rescue (skin={skin_ratio * 100:.1f}%,cov={skin_coverage * 100:.1f}%)",
            )
            alpha_human, h_note = _run_human_eroded(rgb, w, h)
            notes_c.append(h_note)
            label_used = model_name
            if alpha_human is not None:
                alpha_guided = guided_filter_alpha(rgb_np, alpha_human, radius=gf_radius, eps=1e-3)
                del alpha_human
                alpha_union = np.maximum(alpha_product, alpha_guided)
                del alpha_guided
                label_used = f"{model_name}+{self.human_seg_model}"
            else:
                alpha_union = alpha_product.copy()

            alpha_union = fill_small_holes(alpha_union, max_hole_area_ratio=max_hole_ratio)
            alpha_union, gap_cut = restore_finger_gap_background(
                rgb_np=rgb_np,
                alpha_u8=alpha_union,
                alpha_product_u8=alpha_product,
                skin_mask=skin_mask,
                bg_lab=bg_lab,
                lab_de_tol=gap_lab_de,
                prod_alpha_max=gap_prod_max,
            )
            if gap_cut > 0:
                notes_c.append(f"finger_gap_restored:{gap_cut}")
            del skin_mask, rgb_np, alpha_product

            out_rgba = rgb.convert("RGBA")
            out_rgba.putalpha(Image.fromarray(alpha_union, mode="L"))
            del alpha_union
            gc.collect()
            if self.edge_decontamination:
                out_rgba, dec_method = decontaminate_edges(out_rgba)
                notes_c.append(f"decontam:{dec_method}")
            return out_rgba, label_used, notes_c, []

        # --- NHÁNH 2: light_gray_studio ---
        notes: list[str] = ["branch:B_light_gray_studio"]
        warnings: list[str] = []
        notes.extend(prod_notes)

        # Conditional Rescue: nếu model chính đã giữ >= 75% da tay -> DÙNG THẲNG alpha_product!
        if skin_pixels == 0 or skin_coverage >= skin_cov_thresh:
            notes.append(f"hand_ok_skip_rescue (skin_cov={skin_coverage * 100:.1f}%)")
            alpha_final = refine_gray_halo_rim(rgb_np, alpha_product, bg_lab, self.cfg)
            if alpha_final is not alpha_product:
                notes.append("gray_halo_rim_refined")
            del skin_mask, rgb_np, alpha_product

            out_rgba = rgb.convert("RGBA")
            out_rgba.putalpha(Image.fromarray(alpha_final, mode="L"))
            del alpha_final
            gc.collect()
            if self.edge_decontamination:
                out_rgba, dec_method = decontaminate_edges(out_rgba)
                notes.append(f"decontam:{dec_method}")
            return out_rgba, model_name, notes, warnings

        # Kích hoạt cứu hộ (alpha_product phủ < 75% da tay -> nghi xóa mất tay như ca móng trắng)
        notes.append(f"hand_rescue_triggered (skin_cov={skin_coverage * 100:.1f}%)")

        # 2. Chạy u2net_human_seg & co nhẹ 2px trước khi gộp
        alpha_human, h_note = _run_human_eroded(rgb, w, h)
        notes.append(h_note)

        rescue_mask = np.zeros((h, w), dtype=np.uint8)
        if alpha_human is not None:
            rescue_mask = np.maximum(rescue_mask, alpha_human)
            del alpha_human

        # 3. Flood-fill nền xám sáng & co nhẹ 2px (KHÔNG dilate skin_protected ra ngoài nền)
        flood_fg_u8, _ = compute_gray_floodfill_fg_mask(
            rgb_np=rgb_np,
            qualifying_corners=qualifying_corners,
            bg_lab=bg_lab,
            cfg=self.cfg,
        )
        flood_eroded = cv2.erode(flood_fg_u8, erode_kernel, iterations=1)
        del flood_fg_u8
        flood_bool = flood_eroded >= 128

        # Chỉ dùng skin_protected (không dilate) để bảo vệ bên trong biên đã erode
        skin_protected = (flood_bool & skin_mask).astype(np.uint8) * 255
        if np.any(skin_protected > 0):
            rescue_mask = np.maximum(rescue_mask, skin_protected)
            notes.append("skin_tone_protected_no_dilate")
        del skin_protected

        # Bổ sung thành phần lớn chứa da từ flood-fill đã erode
        n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(
            flood_bool.astype(np.uint8), connectivity=8
        )
        min_comp_area = int(h * w * 0.015)
        extra_hand_mask = np.zeros((h, w), dtype=bool)
        for lbl in range(1, n_cc):
            if cc_stats[lbl, cv2.CC_STAT_AREA] >= min_comp_area:
                comp = cc_labels == lbl
                if float(np.mean(skin_mask[comp])) >= 0.08:
                    extra_hand_mask |= comp
        if np.any(extra_hand_mask):
            rescue_mask = np.maximum(rescue_mask, extra_hand_mask.astype(np.uint8) * 255)
            notes.append("floodfill_hand_union_eroded")
        del cc_labels, cc_stats, extra_hand_mask, flood_bool

        # Lọc Guided Filter chỉ trên mask cứu hộ để ép biên ôm sát mép ngón tay thật
        if np.any(rescue_mask > 0):
            rescue_guided = guided_filter_alpha(rgb_np, rescue_mask, radius=gf_radius, eps=1e-3)
            del rescue_mask
            alpha_union = np.maximum(alpha_product, rescue_guided)
            del rescue_guided
            notes.append(f"guided_filter:r{gf_radius}")
        else:
            del rescue_mask
            alpha_union = alpha_product.copy()

        # Chỉ lấp lỗ nhỏ li ti (< 0.05% diện tích ảnh), tránh lấp khe giữa các ngón tay
        alpha_union = fill_small_holes(alpha_union, max_hole_area_ratio=max_hole_ratio)

        # 4. Sanity Check: phát hiện xóa nhầm bàn tay (diện tích < 12% hoặc vỡ mảnh rời rạc)
        fg_bin = alpha_union >= 128
        area_ratio = float(np.mean(fg_bin))
        n_fg, _, fg_stats, _ = cv2.connectedComponentsWithStats(fg_bin.astype(np.uint8), connectivity=8)
        del fg_bin
        sig_threshold = max(64, int(h * w * 0.002))
        sig_areas = [
            int(fg_stats[i, cv2.CC_STAT_AREA])
            for i in range(1, n_fg)
            if fg_stats[i, cv2.CC_STAT_AREA] >= sig_threshold
        ]
        del fg_stats
        total_fg_area = sum(sig_areas) or 1
        largest_ratio = (max(sig_areas) / float(total_fg_area)) if sig_areas else 0.0

        is_fragmented = (len(sig_areas) >= 4 and largest_ratio < 0.65) or (
            len(sig_areas) >= 2 and largest_ratio < 0.50 and area_ratio < 0.16
        )
        if area_ratio < self.branch_b_min_area_ratio or is_fragmented:
            flood_guided = guided_filter_alpha(rgb_np, flood_eroded, radius=gf_radius, eps=1e-3)
            alpha_final = np.maximum(flood_guided, alpha_product)
            del flood_guided
            label_used = f"{model_name}+gray_floodfill_fallback"
            reason = f"area={area_ratio * 100:.1f}%"
            if is_fragmented:
                reason += f",fragments={len(sig_areas)}"
            warnings.append(f"branch_b_sanity_fallback_floodfill ({reason})")
            notes.append("fallback:gray_floodfill")
        else:
            alpha_final = alpha_union
            label_used = (
                f"{model_name}+{self.human_seg_model}"
                if h_note.startswith("union_with:")
                else f"{model_name}+floodfill_skin"
            )
        del flood_eroded

        # Khôi phục khe nền xám/tối bị tràn giữa các ngón tay
        alpha_final, gap_cut = restore_finger_gap_background(
            rgb_np=rgb_np,
            alpha_u8=alpha_final,
            alpha_product_u8=alpha_product,
            skin_mask=skin_mask,
            bg_lab=bg_lab,
            lab_de_tol=gap_lab_de,
            prod_alpha_max=gap_prod_max,
        )
        if gap_cut > 0:
            notes.append(f"finger_gap_restored:{gap_cut}")
        del skin_mask, alpha_product

        # Khử viền xám bão hòa thấp còn sót trên dải biên ngoài 1px
        alpha_final = refine_gray_halo_rim(rgb_np, alpha_final, bg_lab, self.cfg)
        notes.append("gray_halo_rim_refined")
        del rgb_np, alpha_union

        out_rgba = rgb.convert("RGBA")
        out_rgba.putalpha(Image.fromarray(alpha_final, mode="L"))
        del alpha_final
        gc.collect()
        if self.edge_decontamination:
            out_rgba, dec_method = decontaminate_edges(out_rgba)
            notes.append(f"decontam:{dec_method}")

        return out_rgba, label_used, notes, warnings


class Upscaler:
    """AI Upscale (Real-ESRGAN ONNX / NCNN) với cơ chế fallback LANCZOS an toàn."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.enabled: bool = bool(cfg.get("enable_ai_upscale", True))
        self.backend: str = str(cfg.get("upscale_backend", "onnx")).lower()
        self.onnx_model_name: str = str(cfg.get("onnx_model_name", "RealESRGAN_x4plus"))
        self.onnx_model_path: str = str(cfg.get("onnx_model_path", "") or "").strip()
        self.onnx_model_dir: Path = Path(cfg.get("onnx_model_dir", "./models"))
        self.onnx_model_url: str = str(cfg.get("onnx_model_url", "") or "").strip()
        self.tile_size: int = max(64, int(cfg.get("onnx_tile_size", 256)))
        self.tile_pad: int = max(8, int(cfg.get("onnx_tile_pad", 16)))
        self.ncnn_binary: str = str(cfg.get("ncnn_binary_path", "realesrgan-ncnn-vulkan"))
        self.min_trigger_ratio: float = float(cfg.get("upscale_min_trigger_ratio", 1.05))

        self._ort_session: Any = None
        self._onnx_unavailable: bool = False
        self._onnx_fail_reason: str = ""

    def _resolve_onnx_model(self) -> Optional[Path]:
        if self.onnx_model_path:
            p = Path(self.onnx_model_path)
            if p.exists():
                return p
            self._onnx_fail_reason = f"Không tìm thấy onnx_model_path: {p}"
            return None

        self.onnx_model_dir.mkdir(parents=True, exist_ok=True)
        local_model = self.onnx_model_dir / f"{self.onnx_model_name}.onnx"
        if local_model.exists() and local_model.stat().st_size > 1024 * 1024:
            return local_model

        if not self.onnx_model_url:
            self._onnx_fail_reason = "Chưa cấu hình onnx_model_url hoặc file model local."
            return None

        try:
            import requests

            logger.info("Đang tải Real-ESRGAN ONNX model từ %s ...", self.onnx_model_url)
            with requests.get(self.onnx_model_url, stream=True, timeout=30) as resp:
                resp.raise_for_status()
                tmp_path = local_model.with_suffix(".onnx.part")
                with open(tmp_path, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)
                os.replace(tmp_path, local_model)
            return local_model
        except Exception as exc:
            self._onnx_fail_reason = f"Không tải được ONNX model ({exc})"
            logger.warning("%s. Sẽ fallback sang LANCZOS.", self._onnx_fail_reason)
            return None

    def _get_onnx_session(self) -> Any:
        if self._ort_session is not None:
            return self._ort_session
        if self._onnx_unavailable:
            return None

        model_path = self._resolve_onnx_model()
        if model_path is None:
            self._onnx_unavailable = True
            return None

        try:
            import onnxruntime as ort

            available = ort.get_available_providers()
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in available
                else ["CPUExecutionProvider"]
            )
            sess_opts = _build_ort_session_options(providers)
            self._ort_session = ort.InferenceSession(
                str(model_path), sess_options=sess_opts, providers=providers
            )
            logger.info("Đã nạp Real-ESRGAN ONNX (%s) trên %s.", model_path.name, providers)
            return self._ort_session
        except Exception as exc:
            self._onnx_unavailable = True
            self._onnx_fail_reason = str(exc)
            logger.warning("Không khởi tạo được ONNX Upscaler (%s). Fallback sang LANCZOS.", exc)
            return None

    def _run_onnx_tiled(self, rgb_np: np.ndarray, scale: int = 4) -> np.ndarray:
        """Chạy Real-ESRGAN ONNX theo từng tile để tránh tràn RAM/VRAM."""
        session = self._get_onnx_session()
        if session is None:
            raise RuntimeError(self._onnx_fail_reason or "ONNX session unavailable")

        input_name = session.get_inputs()[0].name
        h, w = rgb_np.shape[:2]
        out_h, out_w = h * scale, w * scale
        output = np.zeros((out_h, out_w, 3), dtype=np.float32)

        tile = self.tile_size
        pad = self.tile_pad

        for y in range(0, h, tile):
            for x in range(0, w, tile):
                y_end = min(y + tile, h)
                x_end = min(x + tile, w)

                in_y0 = max(0, y - pad)
                in_x0 = max(0, x - pad)
                in_y1 = min(h, y_end + pad)
                in_x1 = min(w, x_end + pad)

                patch = rgb_np[in_y0:in_y1, in_x0:in_x1].astype(np.float32) / 255.0
                inp = np.transpose(patch, (2, 0, 1))[np.newaxis, ...]
                pred = session.run(None, {input_name: inp})[0]
                pred_img = np.transpose(pred[0], (1, 2, 0))

                out_y0 = (y - in_y0) * scale
                out_x0 = (x - in_x0) * scale
                out_y1 = out_y0 + (y_end - y) * scale
                out_x1 = out_x0 + (x_end - x) * scale

                output[y * scale : y_end * scale, x * scale : x_end * scale] = pred_img[
                    out_y0:out_y1, out_x0:out_x1
                ]

        return np.clip(output * 255.0, 0, 255).astype(np.uint8)

    def _run_ncnn(self, rgb_pil: Image.Image) -> Image.Image:
        binary = shutil.which(self.ncnn_binary) or (
            self.ncnn_binary if Path(self.ncnn_binary).exists() else None
        )
        if not binary:
            raise FileNotFoundError(f"Không tìm thấy binary ncnn: {self.ncnn_binary}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            in_path = Path(tmp_dir) / "in.png"
            out_path = Path(tmp_dir) / "out.png"
            rgb_pil.save(in_path, format="PNG")
            cmd = [binary, "-i", str(in_path), "-o", str(out_path), "-s", "4"]
            subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=180)
            with Image.open(out_path) as up_img:
                return up_img.convert("RGB").copy()

    def resize_subject(
        self,
        subject_rgba: Image.Image,
        target_w: int,
        target_h: int,
        scale_ratio: float,
    ) -> tuple[Image.Image, str, list[str]]:
        """Phóng to bằng Real-ESRGAN nếu cần, hoặc resize chuẩn Premultiplied Alpha LANCZOS."""
        notes: list[str] = []
        if scale_ratio <= self.min_trigger_ratio:
            resized = resize_rgba_premultiplied(subject_rgba, target_w, target_h)
            return resized, "No", notes

        if not self.enabled or self.backend == "lanczos":
            resized = resize_rgba_premultiplied(subject_rgba, target_w, target_h)
            return resized, "Yes (Lanczos)", notes

        rgb = subject_rgba.convert("RGB")
        alpha = subject_rgba.getchannel("A")

        try:
            if self.backend == "onnx":
                up_rgb_np = self._run_onnx_tiled(np.array(rgb), scale=4)
                up_rgb = Image.fromarray(up_rgb_np, mode="RGB")
                method_label = "Yes (Real-ESRGAN ONNX)"
            elif self.backend == "ncnn":
                up_rgb = self._run_ncnn(rgb)
                method_label = "Yes (Real-ESRGAN NCNN)"
            else:
                raise ValueError(f"upscale_backend không hỗ trợ: {self.backend}")

            # Ghép alpha phóng tương ứng rồi thu nhỏ lại trên không gian Premultiplied Alpha
            alpha_up = alpha.resize(up_rgb.size, Image.Resampling.BICUBIC)
            rgba_up = up_rgb.convert("RGBA")
            rgba_up.putalpha(alpha_up)
            rgba_final = resize_rgba_premultiplied(rgba_up, target_w, target_h)
            return rgba_final, method_label, notes
        except Exception as exc:
            logger.warning("AI Upscale thất bại (%s). Fallback sang LANCZOS.", exc)
            notes.append("upscale_fallback_lanczos")
            resized = resize_rgba_premultiplied(subject_rgba, target_w, target_h)
            return resized, "Yes (Lanczos fallback)", notes


def format_dark_bg_square(
    rgb_img: Image.Image,
    target_size: int,
    upscaler: Upscaler,
    up_cfg: dict[str, Any],
) -> tuple[Image.Image, str, float, str, list[str]]:
    """Chuẩn hóa ảnh nền tối (Nhánh A) về vuông 1:1 sRGB KHÔNG chạy tách nền AI.

    Giữ nguyên nền đen gốc và bóng phản chiếu gốc. Nếu ảnh chưa vuông, pad
    đối xứng bằng màu viền kéo dài kèm làm mịn nhẹ chỉ trên phần viền pad để
    nền chuyển tiếp liền mạch mà không cắt vào sản phẩm.
    """
    notes: list[str] = []
    rgb = rgb_img.convert("RGB")
    orig_w, orig_h = rgb.size
    side = max(orig_w, orig_h)

    if orig_w == orig_h:
        square_rgb = rgb
        placement_mode = "keep_dark_bg (1:1)"
    else:
        pad_l = (side - orig_w) // 2
        pad_r = side - orig_w - pad_l
        pad_t = (side - orig_h) // 2
        pad_b = side - orig_h - pad_t
        arr = np.array(rgb)
        padded = cv2.copyMakeBorder(
            arr,
            top=pad_t,
            bottom=pad_b,
            left=pad_l,
            right=pad_r,
            borderType=cv2.BORDER_REPLICATE,
        )
        # Làm mịn nhẹ CHỈ trên phần dải viền vừa pad để nối gradient tối liền mạch
        blurred = cv2.GaussianBlur(padded, (21, 21), sigmaX=6.0)
        mask_orig = np.zeros((side, side), dtype=np.uint8)
        mask_orig[pad_t : pad_t + orig_h, pad_l : pad_l + orig_w] = 1
        padded[mask_orig == 0] = blurred[mask_orig == 0]
        square_rgb = Image.fromarray(padded, mode="RGB")
        placement_mode = "keep_dark_bg (padded 1:1)"

    scale = target_size / float(max(1, side))
    if scale > upscaler.min_trigger_ratio:
        if upscaler.enabled and upscaler.backend != "lanczos":
            rgba_in = square_rgb.convert("RGBA")
            resized_rgba, upscaled_label, up_notes = upscaler.resize_subject(
                subject_rgba=rgba_in,
                target_w=target_size,
                target_h=target_size,
                scale_ratio=scale,
            )
            notes.extend(up_notes)
            out_rgb = resized_rgba.convert("RGB")
        else:
            out_rgb = square_rgb.resize((target_size, target_size), Image.Resampling.LANCZOS)
            upscaled_label = "Yes (Lanczos)"
    else:
        if square_rgb.size != (target_size, target_size):
            out_rgb = square_rgb.resize((target_size, target_size), Image.Resampling.LANCZOS)
        else:
            out_rgb = square_rgb
        upscaled_label = "No"

    # Làm nét nhẹ giữ chữ in sắc nét trên bao bì hũ
    if bool(up_cfg.get("unsharp_mask_enabled", True)):
        radius = float(up_cfg.get("unsharp_radius", 1.0))
        percent = int(up_cfg.get("unsharp_percent", 65))
        threshold = int(up_cfg.get("unsharp_threshold", 3))
        out_rgb = out_rgb.filter(
            ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold)
        )

    return out_rgb, placement_mode, scale, upscaled_label, notes


def format_center_crop_square(
    rgb_img: Image.Image,
    target_size: int,
    upscaler: Upscaler,
    up_cfg: dict[str, Any],
) -> tuple[Image.Image, str, float, str, list[str]]:
    """Center-Crop ảnh về tỉ lệ vuông 1:1 (không chèn viền trắng), resize >= target_size & sRGB."""
    notes: list[str] = []
    rgb = rgb_img.convert("RGB")
    orig_w, orig_h = rgb.size
    side = min(orig_w, orig_h)

    if orig_w == orig_h:
        square_rgb = rgb
    else:
        left = (orig_w - side) // 2
        top = (orig_h - side) // 2
        square_rgb = rgb.crop((left, top, left + side, top + side))

    scale = target_size / float(max(1, side))
    if scale > upscaler.min_trigger_ratio:
        if upscaler.enabled and upscaler.backend != "lanczos":
            rgba_in = square_rgb.convert("RGBA")
            resized_rgba, upscaled_label, up_notes = upscaler.resize_subject(
                subject_rgba=rgba_in,
                target_w=target_size,
                target_h=target_size,
                scale_ratio=scale,
            )
            notes.extend(up_notes)
            out_rgb = resized_rgba.convert("RGB")
        else:
            out_rgb = square_rgb.resize((target_size, target_size), Image.Resampling.LANCZOS)
            upscaled_label = "Yes (Lanczos)"
    else:
        if square_rgb.size != (target_size, target_size):
            out_rgb = square_rgb.resize((target_size, target_size), Image.Resampling.LANCZOS)
        else:
            out_rgb = square_rgb
        upscaled_label = "No"

    if bool(up_cfg.get("unsharp_mask_enabled", True)):
        radius = float(up_cfg.get("unsharp_radius", 1.0))
        percent = int(up_cfg.get("unsharp_percent", 65))
        threshold = int(up_cfg.get("unsharp_threshold", 3))
        out_rgb = out_rgb.filter(
            ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold)
        )

    return out_rgb, "center_crop_1:1", scale, upscaled_label, notes


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Ghi file an toàn qua file tạm rồi replace để tránh file lỗi khi bị ngắt giữa chừng."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(data)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def export_dual_outputs(
    canvas_rgb: Image.Image,
    product_dir: Path,
    output_basename: str,
    export_cfg: dict[str, Any],
) -> tuple[Optional[Path], Optional[Path], float, float, list[str]]:
    """Xuất bản Web (.webp) và/hoặc Social (.jpg) theo `export.output_format` kèm ICC profile sRGB."""
    notes: list[str] = []
    srgb_icc = get_srgb_icc_bytes()
    output_format = normalize_output_format(export_cfg.get("output_format", "both"))

    web_path: Optional[Path] = None
    social_path: Optional[Path] = None
    web_size_kb = 0.0
    social_size_kb = 0.0

    # 1. Xuất WebP (ưu tiên Q=88, tự hạ nhẹ nếu vượt web_max_kb=150KB)
    if output_format in ("both", "webp"):
        web_dir = product_dir / export_cfg.get("web_folder_name", "_output_web")
        web_path = web_dir / f"{output_basename}.webp"
        web_quality = int(export_cfg.get("web_quality", 88))
        web_max_kb = float(export_cfg.get("web_max_kb", 150))
        web_min_quality = int(export_cfg.get("web_min_quality", 72))

        chosen_q = web_quality
        web_bytes = b""
        while True:
            buf = io.BytesIO()
            canvas_rgb.save(
                buf,
                format="WEBP",
                quality=chosen_q,
                method=6,
                icc_profile=srgb_icc,
            )
            web_bytes = buf.getvalue()
            size_kb = len(web_bytes) / 1024.0
            if web_max_kb <= 0 or size_kb <= web_max_kb or chosen_q <= web_min_quality:
                break
            chosen_q = max(web_min_quality, chosen_q - 4)

        if chosen_q != web_quality:
            notes.append(f"webp_quality_adjusted:{chosen_q}")

        _atomic_write_bytes(web_path, web_bytes)
        web_size_kb = round(len(web_bytes) / 1024.0, 2)

    # 2. Xuất JPG chất lượng cao (Q=95, subsampling=0)
    if output_format in ("both", "jpg"):
        social_dir = product_dir / export_cfg.get("social_folder_name", "_output_social")
        social_path = social_dir / f"{output_basename}.jpg"
        social_buf = io.BytesIO()
        canvas_rgb.save(
            social_buf,
            format="JPEG",
            quality=int(export_cfg.get("social_quality", 95)),
            subsampling=int(export_cfg.get("social_subsampling", 0)),
            optimize=True,
            icc_profile=srgb_icc,
        )
        social_bytes = social_buf.getvalue()
        _atomic_write_bytes(social_path, social_bytes)
        social_size_kb = round(len(social_bytes) / 1024.0, 2)

    return web_path, social_path, web_size_kb, social_size_kb, notes


class ImagePipeline:
    """Điều phối toàn bộ quy trình xử lý 1 ảnh sản phẩm từ đầu vào đến xuất 2 bản."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.bg_cfg = config.get("background_removal", {})
        self.place_cfg = config.get("placement", {})
        self.up_cfg = config.get("upscale_sharpen", {})
        self.export_cfg = config.get("export", {})
        self.exec_cfg = config.get("execution", {})

        self.bg_remover = BackgroundRemover(self.bg_cfg)
        self.upscaler = Upscaler(self.up_cfg)

    def get_output_paths(self, product_dir: Path, original_filename: str) -> tuple[str, Path, Path]:
        basename = clean_output_basename(
            original_filename,
            suffix_pattern=str(self.export_cfg.get("strip_suffix_pattern", "-raw")),
        )
        web_path = product_dir / self.export_cfg.get("web_folder_name", "_output_web") / f"{basename}.webp"
        social_path = (
            product_dir / self.export_cfg.get("social_folder_name", "_output_social") / f"{basename}.jpg"
        )
        return basename, web_path, social_path

    def process_image(
        self,
        source_path: Path,
        product_dir: Path,
        original_filename: str,
        is_hero: Optional[bool] = None,
    ) -> ProcessResult:
        """Xử lý trọn gói một ảnh sản phẩm."""
        if is_hero is None:
            is_hero = "hero" in original_filename.lower()

        basename = clean_output_basename(
            original_filename,
            suffix_pattern=str(self.export_cfg.get("strip_suffix_pattern", "-raw")),
        )
        warnings: list[str] = []
        notes: list[str] = []

        pil_img, (orig_w, orig_h) = load_image_srgb(source_path)
        orig_size_str = f"{orig_w}x{orig_h}"

        # Pre-downscale ảnh quá lớn (> max_processing_dim, mặc định 1800px) trước khi phân loại nền,
        # tách nền & Alpha Matting để giảm >60% RAM trong khi vẫn sắc nét hơn output 1080-1440px.
        work_w, work_h = orig_w, orig_h
        max_proc_dim = int(
            self.bg_cfg.get(
                "max_processing_dim",
                self.bg_cfg.get("max_working_dimension", 1800),
            )
        )
        if max_proc_dim > 0 and max(orig_w, orig_h) > max_proc_dim:
            scale_down = max_proc_dim / float(max(orig_w, orig_h))
            work_w = max(1, int(round(orig_w * scale_down)))
            work_h = max(1, int(round(orig_h * scale_down)))
            pil_img = pil_img.resize((work_w, work_h), Image.Resampling.LANCZOS)
            notes.append(f"pre_downscale:{work_w}x{work_h}")

        # Nếu ảnh gốc đã có alpha thực sự (PNG tách nền sẵn)
        if pil_img.mode == "RGBA":
            alpha_arr = np.array(pil_img.getchannel("A"))
            has_real_transparency = bool(np.mean(alpha_arr < 245) > 0.02)
            del alpha_arr
        else:
            has_real_transparency = False

        rgb_img = pil_img.convert("RGB")
        rgb_np = np.array(rgb_img)
        force_remove_bg_hero = bool(self.bg_cfg.get("force_remove_bg_hero", True))
        hero_force = bool(is_hero and force_remove_bg_hero)
        target_size = int(self.place_cfg.get("canvas_size", 1080))

        # --- BƯỚC 1: KIỂM TRA NỀN TRẮNG, PHÂN LOẠI 5 NHÁNH & TÁCH NỀN ---
        if has_real_transparency:
            subject_rgba_full = pil_img.copy()
            bg_removed_label = "No (Has Alpha)"
        elif is_pure_white_background(
            rgb_np,
            tolerance=int(self.bg_cfg.get("white_bg_tolerance", 3)),
            corner_size=int(self.bg_cfg.get("white_bg_corner_size", 12)),
            border_width=int(self.bg_cfg.get("white_bg_border_width", 4)),
            min_fraction=float(self.bg_cfg.get("white_bg_min_fraction", 0.98)),
        ):
            # Giữ nguyên pixel chủ thể trên nền #FFFFFF, chỉ tạo mask để canh bố cục
            alpha_mask = extract_white_bg_alpha(
                rgb_np, threshold=int(self.bg_cfg.get("white_bg_subject_threshold", 8))
            )
            subject_rgba_full = rgb_img.convert("RGBA")
            subject_rgba_full.putalpha(Image.fromarray(alpha_mask, mode="L"))
            bg_removed_label = "No (Pure White)"
        else:
            branch, qualifying_corners, bg_lab = classify_background_branch(rgb_np, self.bg_cfg)
            keep_dark_bg = bool(self.bg_cfg.get("keep_dark_background", True))
            skip_lifestyle_shadow = bool(self.bg_cfg.get("skip_lifestyle_and_hard_shadow", True))
            auto_skip_tight_moody = bool(self.bg_cfg.get("auto_skip_tight_gaps_moody_bg", True))

            if not hero_force:
                if branch == "true_dark_bg" and keep_dark_bg:
                    canvas_rgb, place_mode, scale_val, upscaled_label, dark_notes = format_dark_bg_square(
                        rgb_img=rgb_img,
                        target_size=target_size,
                        upscaler=self.upscaler,
                        up_cfg=self.up_cfg,
                    )
                    web_path, social_path, web_kb, social_kb, export_notes = export_dual_outputs(
                        canvas_rgb=canvas_rgb,
                        product_dir=product_dir,
                        output_basename=basename,
                        export_cfg=self.export_cfg,
                    )
                    notes.append("branch:A_keep_dark_bg")
                    notes.extend(dark_notes)
                    notes.extend(export_notes)
                    return ProcessResult(
                        status="Success",
                        output_basename=basename,
                        original_size=orig_size_str,
                        bg_removed="Kept Dark BG (Format Only)",
                        placement_mode=place_mode,
                        upscaled=upscaled_label,
                        upscale_factor=round(scale_val, 3),
                        web_path=web_path,
                        social_path=social_path,
                        web_size_kb=web_kb,
                        social_size_kb=social_kb,
                        warnings=warnings,
                        notes=notes,
                    )

                if branch in ("lifestyle_or_cluttered", "hard_shadow_bg") and skip_lifestyle_shadow:
                    canvas_rgb, place_mode, scale_val, upscaled_label, crop_notes = format_center_crop_square(
                        rgb_img=rgb_img,
                        target_size=target_size,
                        upscaler=self.upscaler,
                        up_cfg=self.up_cfg,
                    )
                    web_path, social_path, web_kb, social_kb, export_notes = export_dual_outputs(
                        canvas_rgb=canvas_rgb,
                        product_dir=product_dir,
                        output_basename=basename,
                        export_cfg=self.export_cfg,
                    )
                    bg_label = (
                        "Skipped BG (Lifestyle/Cluttered - 1:1 Crop)"
                        if branch == "lifestyle_or_cluttered"
                        else "Skipped BG (Hard Shadow - 1:1 Crop)"
                    )
                    notes.append(f"branch:{branch}_center_crop")
                    notes.extend(crop_notes)
                    notes.extend(export_notes)
                    return ProcessResult(
                        status="Success",
                        output_basename=basename,
                        original_size=orig_size_str,
                        bg_removed=bg_label,
                        placement_mode=place_mode,
                        upscaled=upscaled_label,
                        upscale_factor=round(scale_val, 3),
                        web_path=web_path,
                        social_path=social_path,
                        web_size_kb=web_kb,
                        social_size_kb=social_kb,
                        warnings=warnings,
                        notes=notes,
                    )

                if branch == "moody_closeup_bg" and auto_skip_tight_moody:
                    canvas_rgb, place_mode, scale_val, upscaled_label, crop_notes = format_center_crop_square(
                        rgb_img=rgb_img,
                        target_size=target_size,
                        upscaler=self.upscaler,
                        up_cfg=self.up_cfg,
                    )
                    web_path, social_path, web_kb, social_kb, export_notes = export_dual_outputs(
                        canvas_rgb=canvas_rgb,
                        product_dir=product_dir,
                        output_basename=basename,
                        export_cfg=self.export_cfg,
                    )
                    notes.append("branch:moody_closeup_bg_center_crop")
                    notes.extend(crop_notes)
                    notes.extend(export_notes)
                    return ProcessResult(
                        status="Success",
                        output_basename=basename,
                        original_size=orig_size_str,
                        bg_removed="Skipped BG (Lifestyle/Moody BG - 1:1 Crop)",
                        placement_mode=place_mode,
                        upscaled=upscaled_label,
                        upscale_factor=round(scale_val, 3),
                        web_path=web_path,
                        social_path=social_path,
                        web_size_kb=web_kb,
                        social_size_kb=social_kb,
                        warnings=warnings,
                        notes=notes,
                    )

            selected_model = self.bg_remover.hero_model if is_hero else self.bg_remover.primary_model
            if hero_force and branch in (
                "true_dark_bg",
                "lifestyle_or_cluttered",
                "hard_shadow_bg",
                "moody_closeup_bg",
            ):
                notes.append(f"hero_force_remove_bg (override:{branch})")

            subject_rgba_full, model_used, bg_notes, bg_warnings = self.bg_remover.remove_with_branch(
                pil_rgb=rgb_img,
                branch=branch,
                qualifying_corners=qualifying_corners,
                bg_lab=bg_lab,
                model_override=selected_model,
            )
            bg_removed_label = f"Yes ({model_used})"
            notes.extend(bg_notes)
            warnings.extend(bg_warnings)

        # --- BƯỚC 2: PHÂN TÍCH BOUNDING BOX & SMART PLACEMENT ---
        alpha_np = np.array(subject_rgba_full.getchannel("A"))
        analysis = analyze_subject_bounds(
            alpha_np=alpha_np,
            orig_w=work_w,
            orig_h=work_h,
            alpha_threshold_bbox=int(self.bg_cfg.get("alpha_threshold_bbox", 12)),
            edge_touch_margin_ratio=float(self.place_cfg.get("edge_touch_margin_ratio", 0.008)),
            edge_touch_min_span_ratio=float(self.place_cfg.get("edge_touch_min_span_ratio", 0.03)),
        )

        if analysis is None:
            warnings.append("empty_subject_mask_fallback_original")
            analysis = SubjectAnalysis(
                orig_w=work_w,
                orig_h=work_h,
                bbox=(0, 0, work_w, work_h),
                touch_left=False,
                touch_right=False,
                touch_top=False,
                touch_bottom=False,
                area_ratio=1.0,
                bbox_area_ratio=1.0,
            )
            subject_rgba_full = rgb_img.convert("RGBA")

        min_area_warn = float(self.exec_cfg.get("min_subject_area_warning_ratio", 0.02))
        max_area_warn = float(self.exec_cfg.get("max_subject_area_warning_ratio", 0.96))
        if analysis.area_ratio < min_area_warn:
            warnings.append(f"subject_too_small ({analysis.area_ratio * 100:.1f}%)")
        elif analysis.area_ratio > max_area_warn and not bg_removed_label.startswith("No"):
            warnings.append(f"subject_nearly_full_frame ({analysis.area_ratio * 100:.1f}%)")

        # Post-Segmentation Fallback: tự hủy tách nền & Center-Crop 1:1 cho ảnh thường
        # nếu mask chạm >= 3 cạnh hoặc có vật thể phụ tách rời chạm mép trên.
        if (
            bg_removed_label.startswith("Yes")
            and not hero_force
            and bool(self.bg_cfg.get("fallback_on_heavily_cropped", True))
        ):
            is_heavily_cropped = len(analysis.touched_edges) >= 3
            detached_top = has_detached_top_edge_object(
                alpha_np=alpha_np,
                alpha_threshold=int(self.bg_cfg.get("alpha_threshold_bbox", 12)),
                edge_touch_margin_ratio=float(self.place_cfg.get("edge_touch_margin_ratio", 0.008)),
            )
            if is_heavily_cropped or detached_top:
                if is_heavily_cropped:
                    warnings.append(f"heavily_cropped_edges ({','.join(analysis.touched_edges)})")
                if detached_top:
                    warnings.append("detached_top_edge_object")
                notes.append("post_seg_fallback:kept_original_1:1_crop")
                canvas_rgb, place_mode, scale_val, upscaled_label, crop_notes = format_center_crop_square(
                    rgb_img=rgb_img,
                    target_size=target_size,
                    upscaler=self.upscaler,
                    up_cfg=self.up_cfg,
                )
                web_path, social_path, web_kb, social_kb, export_notes = export_dual_outputs(
                    canvas_rgb=canvas_rgb,
                    product_dir=product_dir,
                    output_basename=basename,
                    export_cfg=self.export_cfg,
                )
                notes.extend(crop_notes)
                notes.extend(export_notes)
                del pil_img, rgb_img, rgb_np, alpha_np, subject_rgba_full, canvas_rgb
                return ProcessResult(
                    status="Success",
                    output_basename=basename,
                    original_size=orig_size_str,
                    bg_removed="Fallback (Kept Original - Heavily Cropped)",
                    placement_mode=place_mode,
                    upscaled=upscaled_label,
                    upscale_factor=round(scale_val, 3),
                    web_path=web_path,
                    social_path=social_path,
                    web_size_kb=web_kb,
                    social_size_kb=social_kb,
                    warnings=warnings,
                    notes=notes,
                )

        # Post-Segmentation Fallback 2: khe hẹp khó tách giữa các ngón tay (Tight Finger Gaps)
        if (
            bg_removed_label.startswith("Yes")
            and not hero_force
            and bool(self.bg_cfg.get("auto_skip_tight_gaps_moody_bg", True))
        ):
            has_tight_gaps, gap_detail = detect_tight_finger_gaps(
                rgb_np=rgb_np, alpha_np=alpha_np, cfg=self.bg_cfg
            )
            if has_tight_gaps:
                warnings.append(f"tight_finger_gaps ({gap_detail})")
                notes.append("post_seg_fallback:tight_finger_gaps_1:1_crop")
                canvas_rgb, place_mode, scale_val, upscaled_label, crop_notes = format_center_crop_square(
                    rgb_img=rgb_img,
                    target_size=target_size,
                    upscaler=self.upscaler,
                    up_cfg=self.up_cfg,
                )
                web_path, social_path, web_kb, social_kb, export_notes = export_dual_outputs(
                    canvas_rgb=canvas_rgb,
                    product_dir=product_dir,
                    output_basename=basename,
                    export_cfg=self.export_cfg,
                )
                notes.extend(crop_notes)
                notes.extend(export_notes)
                del pil_img, rgb_img, rgb_np, alpha_np, subject_rgba_full, canvas_rgb
                return ProcessResult(
                    status="Success",
                    output_basename=basename,
                    original_size=orig_size_str,
                    bg_removed="Fallback (Kept Original - Tight Finger Gaps)",
                    placement_mode=place_mode,
                    upscaled=upscaled_label,
                    upscale_factor=round(scale_val, 3),
                    web_path=web_path,
                    social_path=social_path,
                    web_size_kb=web_kb,
                    social_size_kb=social_kb,
                    warnings=warnings,
                    notes=notes,
                )

        plan = compute_smart_placement(
            analysis=analysis,
            target_size=target_size,
            padding_ratio=float(self.place_cfg.get("padding_ratio", 0.12)),
            contact_shadow_enabled=bool(self.place_cfg.get("contact_shadow_enabled", True)),
        )

        high_up_warn = float(self.exec_cfg.get("high_upscale_warning_factor", 2.5))
        if plan.scale >= high_up_warn:
            warnings.append(f"high_upscale ({plan.scale:.2f}x)")

        if len(analysis.touched_edges) >= 3:
            warnings.append(f"heavily_cropped_edges ({','.join(analysis.touched_edges)})")

        # Cắt sát chủ thể theo bbox
        cropped_rgba = subject_rgba_full.crop(plan.crop_bbox)

        # Khử răng cưa & làm mượt đường cong Alpha (Bilateral + Supersampling giới hạn trần 2048px)
        edge_smoothness = float(self.bg_cfg.get("edge_smoothness", 1.0))
        alpha_ss_cap = int(self.bg_cfg.get("alpha_supersample_max_dim", 2048))
        if edge_smoothness > 0.0 and bg_removed_label != "No (Pure White)":
            alpha_raw = np.array(cropped_rgba.getchannel("A"), dtype=np.uint8)
            alpha_smooth = smooth_alpha_mask(
                alpha_raw, smoothness=edge_smoothness, max_dim_cap=alpha_ss_cap
            )
            cropped_rgba = cropped_rgba.copy()
            cropped_rgba.putalpha(Image.fromarray(alpha_smooth, mode="L"))
            del alpha_raw, alpha_smooth

        # --- BƯỚC 3: RESIZE / AI UPSCALE (PREMULTIPLIED ALPHA) & INTERIOR UNSHARP MASK ---
        resized_rgba, upscaled_label, up_notes = self.upscaler.resize_subject(
            subject_rgba=cropped_rgba,
            target_w=plan.new_w,
            target_h=plan.new_h,
            scale_ratio=plan.scale,
        )
        notes.extend(up_notes)

        # Với ảnh gốc nền trắng tinh: giữ nguyên RGB gốc của chủ thể, chỉ để phần nền
        # trắng tinh bên ngoài alpha mask trong suốt để bóng đổ tiếp xúc hiện mượt.
        if bg_removed_label == "No (Pure White)":
            orig_crop_rgb = rgb_img.crop(plan.crop_bbox)
            if (
                plan.scale > self.upscaler.min_trigger_ratio
                and self.upscaler.enabled
                and self.upscaler.backend != "lanczos"
            ):
                rgb_part = resized_rgba.convert("RGB")
            else:
                rgb_part = orig_crop_rgb.resize((plan.new_w, plan.new_h), Image.Resampling.LANCZOS)

            if plan.add_shadow:
                alpha_part = resized_rgba.getchannel("A")
            else:
                alpha_part = Image.new("L", (plan.new_w, plan.new_h), 255)
            composite_subject = rgb_part.convert("RGBA")
            composite_subject.putalpha(alpha_part)
            shadow_source_rgba = resized_rgba
        else:
            composite_subject = resized_rgba
            shadow_source_rgba = resized_rgba

        # Cô lập Unsharp Mask vào lõi chủ thể (co mask vào 2–3px) để KHÔNG làm răng cưa viền ngoài
        if bool(self.up_cfg.get("unsharp_mask_enabled", True)):
            radius = float(self.up_cfg.get("unsharp_radius", 1.0))
            percent = int(self.up_cfg.get("unsharp_percent", 65))
            threshold = int(self.up_cfg.get("unsharp_threshold", 3))
            erode_px = int(self.bg_cfg.get("unsharp_edge_erode_px", 3))
            composite_subject = apply_interior_unsharp_mask(
                composite_subject,
                radius=radius,
                percent=percent,
                threshold=threshold,
                erode_px=erode_px,
            )

        # Ghép lên canvas vuông #FFFFFF
        bg_rgb = tuple(int(c) for c in self.place_cfg.get("background_color", [255, 255, 255])[:3])
        canvas = Image.new("RGBA", (target_size, target_size), (*bg_rgb, 255))

        if plan.add_shadow:
            shadow_layer = render_contact_shadow(
                canvas_size=target_size,
                subject_rgba=shadow_source_rgba,
                paste_x=plan.paste_x,
                paste_y=plan.paste_y,
                opacity=float(self.place_cfg.get("contact_shadow_opacity", 0.16)),
                blur_ratio=float(self.place_cfg.get("contact_shadow_blur_ratio", 0.025)),
                height_ratio=float(self.place_cfg.get("contact_shadow_height_ratio", 0.038)),
            )
            canvas = Image.alpha_composite(canvas, shadow_layer)

        canvas.alpha_composite(composite_subject, dest=(plan.paste_x, plan.paste_y))
        canvas_rgb = canvas.convert("RGB")

        # --- BƯỚC 4: XUẤT SONG SONG WEB (.WEBP) & SOCIAL (.JPG) ---
        web_path, social_path, web_kb, social_kb, export_notes = export_dual_outputs(
            canvas_rgb=canvas_rgb,
            product_dir=product_dir,
            output_basename=basename,
            export_cfg=self.export_cfg,
        )
        notes.extend(export_notes)

        # Giải phóng sớm các mảng numpy/ảnh lớn trước khi trả về kết quả
        del (
            pil_img,
            rgb_img,
            rgb_np,
            alpha_np,
            subject_rgba_full,
            cropped_rgba,
            resized_rgba,
            composite_subject,
            shadow_source_rgba,
            canvas,
            canvas_rgb,
        )

        return ProcessResult(
            status="Success",
            output_basename=basename,
            original_size=orig_size_str,
            bg_removed=bg_removed_label,
            placement_mode=plan.mode,
            upscaled=upscaled_label,
            upscale_factor=round(plan.scale, 3),
            web_path=web_path,
            social_path=social_path,
            web_size_kb=web_kb,
            social_size_kb=social_kb,
            warnings=warnings,
            notes=notes,
        )
