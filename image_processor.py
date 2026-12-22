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
    """Wrapper rembg hỗ trợ ưu tiên BiRefNet / bria-rmbg và tự động fallback."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.primary_model: str = cfg.get("primary_model", "birefnet-general")
        self.fallback_models: list[str] = list(
            cfg.get("fallback_models", ["birefnet-general-lite", "isnet-general-use", "u2net"])
        )
        self.alpha_matting: bool = bool(cfg.get("alpha_matting", True))
        self.fg_threshold: int = int(cfg.get("alpha_matting_foreground_threshold", 240))
        self.bg_threshold: int = int(cfg.get("alpha_matting_background_threshold", 15))
        self.erode_size: int = int(cfg.get("alpha_matting_erode_size", 8))
        self.edge_decontamination: bool = bool(cfg.get("edge_decontamination", True))

        self._session: Any = None
        self._active_model: Optional[str] = None
        self._failed_models: set[str] = set()

    def _get_providers(self) -> list[str]:
        try:
            import onnxruntime as ort

            available = ort.get_available_providers()
            if "CUDAExecutionProvider" in available:
                return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        except Exception:
            pass
        return ["CPUExecutionProvider"]

    def _ensure_session(self) -> tuple[Any, str]:
        if self._session is not None and self._active_model is not None:
            return self._session, self._active_model

        from rembg import new_session

        candidates = [self.primary_model] + [
            m for m in self.fallback_models if m != self.primary_model
        ]
        providers = self._get_providers()
        errors: list[str] = []

        for model_name in candidates:
            if model_name in self._failed_models:
                continue
            try:
                logger.info("Đang nạp model tách nền '%s' (providers=%s)...", model_name, providers)
                session = new_session(model_name, providers=providers)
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

    def remove(self, pil_rgb: Image.Image) -> tuple[Image.Image, str, list[str]]:
        """Tách nền ảnh RGB và trả về (RGBA, tên_model_đã_dùng, danh_sách_ghi_chú)."""
        from rembg import remove as rembg_remove

        notes: list[str] = []
        session, model_name = self._ensure_session()
        if model_name != self.primary_model:
            notes.append(f"fallback_model:{model_name}")

        rgb = pil_rgb.convert("RGB")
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
        except Exception as exc:
            if self.alpha_matting:
                logger.warning("Alpha matting lỗi (%s), thử lại không dùng alpha_matting.", exc)
                notes.append("alpha_matting_fallback")
                out_rgba = rembg_remove(
                    rgb,
                    session=session,
                    alpha_matting=False,
                    post_process_mask=True,
                )
            else:
                raise

        out_rgba = out_rgba.convert("RGBA")
        if self.edge_decontamination:
            out_rgba, dec_method = decontaminate_edges(out_rgba)
            notes.append(f"decontam:{dec_method}")

        return out_rgba, model_name, notes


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
            self._ort_session = ort.InferenceSession(str(model_path), providers=providers)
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
        """Phóng to bằng Real-ESRGAN nếu cần, hoặc thu nhỏ bằng LANCZOS."""
        notes: list[str] = []
        if scale_ratio <= self.min_trigger_ratio:
            resized = subject_rgba.resize((target_w, target_h), Image.Resampling.LANCZOS)
            return resized, "No", notes

        if not self.enabled or self.backend == "lanczos":
            resized = subject_rgba.resize((target_w, target_h), Image.Resampling.LANCZOS)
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

            rgb_final = up_rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)
            alpha_final = alpha.resize((target_w, target_h), Image.Resampling.LANCZOS)
            rgba_final = rgb_final.convert("RGBA")
            rgba_final.putalpha(alpha_final)
            return rgba_final, method_label, notes
        except Exception as exc:
            logger.warning("AI Upscale thất bại (%s). Fallback sang LANCZOS.", exc)
            notes.append("upscale_fallback_lanczos")
            resized = subject_rgba.resize((target_w, target_h), Image.Resampling.LANCZOS)
            return resized, "Yes (Lanczos fallback)", notes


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
) -> tuple[Path, Path, float, float, list[str]]:
    """Xuất song song bản Web (.webp) và bản Social (.jpg) kèm ICC profile sRGB."""
    notes: list[str] = []
    srgb_icc = get_srgb_icc_bytes()

    web_dir = product_dir / export_cfg.get("web_folder_name", "_output_web")
    social_dir = product_dir / export_cfg.get("social_folder_name", "_output_social")
    web_path = web_dir / f"{output_basename}.webp"
    social_path = social_dir / f"{output_basename}.jpg"

    # 1. Xuất WebP (ưu tiên Q=88, tự hạ nhẹ nếu vượt web_max_kb=150KB)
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

    def process_image(self, source_path: Path, product_dir: Path, original_filename: str) -> ProcessResult:
        """Xử lý trọn gói một ảnh sản phẩm."""
        basename = clean_output_basename(
            original_filename,
            suffix_pattern=str(self.export_cfg.get("strip_suffix_pattern", "-raw")),
        )
        warnings: list[str] = []
        notes: list[str] = []

        pil_img, (orig_w, orig_h) = load_image_srgb(source_path)
        orig_size_str = f"{orig_w}x{orig_h}"

        # Nếu ảnh gốc đã có alpha thực sự (PNG tách nền sẵn)
        if pil_img.mode == "RGBA":
            alpha_arr = np.array(pil_img.getchannel("A"))
            has_real_transparency = bool(np.mean(alpha_arr < 245) > 0.02)
        else:
            has_real_transparency = False

        rgb_img = pil_img.convert("RGB")
        rgb_np = np.array(rgb_img)

        # --- BƯỚC 1: KIỂM TRA NỀN TRẮNG & TÁCH NỀN ---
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
            subject_rgba_full, model_used, bg_notes = self.bg_remover.remove(rgb_img)
            bg_removed_label = f"Yes ({model_used})"
            notes.extend(bg_notes)

        # --- BƯỚC 2: PHÂN TÍCH BOUNDING BOX & SMART PLACEMENT ---
        alpha_np = np.array(subject_rgba_full.getchannel("A"))
        analysis = analyze_subject_bounds(
            alpha_np=alpha_np,
            orig_w=orig_w,
            orig_h=orig_h,
            alpha_threshold_bbox=int(self.bg_cfg.get("alpha_threshold_bbox", 12)),
            edge_touch_margin_ratio=float(self.place_cfg.get("edge_touch_margin_ratio", 0.008)),
            edge_touch_min_span_ratio=float(self.place_cfg.get("edge_touch_min_span_ratio", 0.03)),
        )

        if analysis is None:
            warnings.append("empty_subject_mask_fallback_original")
            analysis = SubjectAnalysis(
                orig_w=orig_w,
                orig_h=orig_h,
                bbox=(0, 0, orig_w, orig_h),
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

        target_size = int(self.place_cfg.get("canvas_size", 1080))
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

        # --- BƯỚC 3: RESIZE / AI UPSCALE & UNSHARP MASK ---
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

        # Unsharp Mask nhẹ chỉ trên RGB của chủ thể để giữ nền trắng tinh #FFFFFF
        if bool(self.up_cfg.get("unsharp_mask_enabled", True)):
            radius = float(self.up_cfg.get("unsharp_radius", 1.0))
            percent = int(self.up_cfg.get("unsharp_percent", 65))
            threshold = int(self.up_cfg.get("unsharp_threshold", 3))
            alpha_keep = composite_subject.getchannel("A")
            sharpened_rgb = composite_subject.convert("RGB").filter(
                ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold)
            )
            composite_subject = sharpened_rgb.convert("RGBA")
            composite_subject.putalpha(alpha_keep)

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
