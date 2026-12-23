r"""Kiểm thử đơn vị & kiểm thử tích hợp trên cấu trúc thư mục giả lập.

Chạy bằng:
    .venv\Scripts\python.exe tests/test_simulation.py
"""

from __future__ import annotations

import csv
import shutil
import sys
import unittest
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from drive_handler import (
    DRIVE_FOLDER_MIME,
    GoogleDriveHandler,
    LocalScanner,
    ProductBatch,
    compute_md5,
    deduplicate_folder_images,
    extract_drive_folder_id,
    format_upload_status,
    image_priority_sort_key,
    is_supported_image,
    resolve_upload_folders,
    token_has_required_scopes,
)
from image_processor import (
    BackgroundRemover,
    apply_interior_unsharp_mask,
    classify_background_branch,
    clean_output_basename,
    detect_tight_finger_gaps,
    fill_small_holes,
    guided_filter_alpha,
    has_detached_top_edge_object,
    is_pure_white_background,
    refine_gray_halo_rim,
    resize_rgba_premultiplied,
    restore_finger_gap_background,
    smooth_alpha_mask,
)
from main import BatchProcessor, load_config


class _MockDriveRequest:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def execute(self) -> dict[str, Any]:
        return self._payload


class _MockDriveFiles:
    def __init__(self, tree: dict[str, list[dict[str, Any]]]) -> None:
        self._tree = tree

    def list(self, q: str, pageToken: str | None = None, **kwargs: Any) -> _MockDriveRequest:
        parent_id = q.split("'")[1]
        children = self._tree.get(parent_id, [])
        if len(children) > 2 and pageToken is None:
            return _MockDriveRequest({"files": children[:2], "nextPageToken": "page2"})
        if pageToken == "page2":
            return _MockDriveRequest({"files": children[2:]})
        return _MockDriveRequest({"files": children})


class _MockDriveService:
    def __init__(self, tree: dict[str, list[dict[str, Any]]]) -> None:
        self._files = _MockDriveFiles(tree)

    def files(self) -> _MockDriveFiles:
        return self._files


def _draw_jar_on_gray_bg(path: Path, size: tuple[int, int] = (1400, 1200)) -> None:
    """Tạo ảnh giả lập hũ mỹ phẩm màu trắng mờ có nắp & nhãn chữ trên nền xám studio."""
    w, h = size
    # Nền xám sáng gradient studio đồng nhất (giống ảnh thật Branch B)
    y_grad = np.linspace(222, 232, h, dtype=np.uint8)[:, None]
    bg = np.repeat(np.repeat(y_grad, w, axis=1)[:, :, None], 3, axis=2)
    img = Image.fromarray(bg, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Bóng nền nhẹ trên bàn chụp
    draw.ellipse([w * 0.30, h * 0.72, w * 0.70, h * 0.80], fill=(140, 140, 145))
    # Thân hũ trắng kem
    draw.rounded_rectangle(
        [w * 0.33, h * 0.34, w * 0.67, h * 0.75],
        radius=36,
        fill=(242, 238, 232),
        outline=(175, 168, 160),
        width=4,
    )
    # Nắp hũ hồng đất
    draw.rounded_rectangle(
        [w * 0.34, h * 0.21, w * 0.66, h * 0.36],
        radius=20,
        fill=(182, 118, 112),
        outline=(120, 72, 68),
        width=3,
    )
    # Nhãn chữ sắc nét
    draw.rectangle([w * 0.38, h * 0.45, w * 0.62, h * 0.65], fill=(252, 250, 247), outline=(190, 180, 175), width=2)
    draw.text((int(w * 0.43), int(h * 0.50)), "A2101", fill=(45, 35, 35))
    draw.text((int(w * 0.41), int(h * 0.56)), "PAPER TRAIL", fill=(70, 50, 50))
    img.save(path, format="JPEG", quality=92)


def _draw_hand_touching_edges(path: Path, size: tuple[int, int] = (1200, 1200)) -> None:
    """Tạo ảnh RGBA bàn tay/cổ tay chạm mép dưới và mép phải để test Case 1 (neo cạnh)."""
    w, h = size
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Cánh tay & bàn tay màu da chạm sát cạnh dưới & cạnh phải
    draw.polygon(
        [
            (int(w * 0.45), int(h * 0.42)),
            (int(w * 0.72), int(h * 0.34)),
            (w, int(h * 0.52)),
            (w, h),
            (int(w * 0.54), h),
            (int(w * 0.40), int(h * 0.66)),
        ],
        fill=(224, 182, 152, 255),
    )
    # Các ngón tay sơn móng trắng/hồng
    fingers = [
        (int(w * 0.35), int(h * 0.28), int(w * 0.48), int(h * 0.56)),
        (int(w * 0.47), int(h * 0.20), int(w * 0.59), int(h * 0.50)),
        (int(w * 0.59), int(h * 0.24), int(w * 0.71), int(h * 0.52)),
    ]
    for fx0, fy0, fx1, fy1 in fingers:
        draw.rounded_rectangle([fx0, fy0, fx1, fy1], radius=38, fill=(224, 182, 152, 255))
        draw.ellipse(
            [fx0 + 18, fy0 + 8, fx1 - 18, fy0 + 78],
            fill=(248, 226, 228, 255),
            outline=(210, 160, 165, 255),
            width=2,
        )

    img.save(path, format="PNG")


def _draw_small_bottle_pure_white(path: Path, size: tuple[int, int] = (480, 480)) -> None:
    """Tạo ảnh chai sơn móng nhỏ (480px) đã ở sẵn trên nền trắng tinh #FFFFFF."""
    w, h = size
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Thân chai hồng
    draw.rounded_rectangle([165, 200, 315, 390], radius=24, fill=(214, 102, 128), outline=(160, 60, 86), width=3)
    # Cổ & nắp chai đen
    draw.rectangle([212, 100, 268, 204], fill=(28, 28, 32))
    # Nhãn trắng
    draw.rectangle([188, 255, 292, 330], fill=(250, 250, 250))
    draw.text((206, 282), "NAIL", fill=(30, 30, 30))
    img.save(path, format="WEBP", quality=92)


class TestUnitHelpers(unittest.TestCase):
    def test_extract_drive_folder_id(self) -> None:
        self.assertEqual(
            extract_drive_folder_id("https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUv"),
            "1AbCdEfGhIjKlMnOpQrStUv",
        )
        self.assertEqual(
            extract_drive_folder_id(
                "https://drive.google.com/drive/u/0/folders/1AbCdEfGhIjKlMnOpQrStUv?usp=sharing"
            ),
            "1AbCdEfGhIjKlMnOpQrStUv",
        )
        self.assertEqual(
            extract_drive_folder_id("https://drive.google.com/open?id=1AbCdEfGhIjKlMnOpQrStUv"),
            "1AbCdEfGhIjKlMnOpQrStUv",
        )
        self.assertEqual(extract_drive_folder_id("1AbCdEfGhIjKlMnOpQrStUv"), "1AbCdEfGhIjKlMnOpQrStUv")
        with self.assertRaises(ValueError):
            extract_drive_folder_id("https://example.com/not-drive")

    def test_clean_output_basename(self) -> None:
        self.assertEqual(clean_output_basename("a2101-01-hero-raw.jpg"), "a2101-01-hero")
        self.assertEqual(clean_output_basename("a2101-02-detail-RAW.PNG"), "a2101-02-detail")
        self.assertEqual(clean_output_basename("a2101-03-pack.webp"), "a2101-03-pack")

    def test_is_supported_image(self) -> None:
        exts = {".jpg", ".jpeg", ".png", ".webp"}
        self.assertTrue(is_supported_image("hero.jpg", exts))
        self.assertTrue(is_supported_image("hero.WEBP", exts))
        self.assertFalse(is_supported_image("expected_files.txt", exts))
        self.assertFalse(is_supported_image(".DS_Store", exts))
        self.assertFalse(is_supported_image("~$temp.png", exts))

    def test_is_pure_white_background(self) -> None:
        white = np.full((200, 200, 3), 255, dtype=np.uint8)
        white[60:140, 60:140] = [200, 50, 80]
        self.assertTrue(is_pure_white_background(white, tolerance=3))

        near_white_ok = np.full((200, 200, 3), 253, dtype=np.uint8)
        near_white_ok[60:140, 60:140] = [100, 100, 100]
        self.assertTrue(is_pure_white_background(near_white_ok, tolerance=3))

        off_white = np.full((200, 200, 3), 248, dtype=np.uint8)
        self.assertFalse(is_pure_white_background(off_white, tolerance=3))

        gray_bg = np.full((200, 200, 3), 180, dtype=np.uint8)
        self.assertFalse(is_pure_white_background(gray_bg, tolerance=3))

    def test_drive_handler_pagination_and_discovery(self) -> None:
        tree = {
            "ROOTFOLDERID123": [
                {"id": "PROD1ID123456", "name": "a2101-paper-trail", "mimeType": DRIVE_FOLDER_MIME},
                {"id": "PROD2ID123456", "name": "b3205-velvet-rose", "mimeType": DRIVE_FOLDER_MIME},
                {"id": "PROD3ID123456", "name": "c4100-ivory-cloud", "mimeType": DRIVE_FOLDER_MIME},
            ],
            "PROD1ID123456": [
                {"id": "RAW1ID1234567", "name": "_raw_original", "mimeType": DRIVE_FOLDER_MIME}
            ],
            "PROD2ID123456": [
                {"id": "RAW2ID1234567", "name": "_raw_original", "mimeType": DRIVE_FOLDER_MIME}
            ],
            "PROD3ID123456": [
                {"id": "RAW3ID1234567", "name": "_raw_original", "mimeType": DRIVE_FOLDER_MIME}
            ],
        }
        handler = GoogleDriveHandler(service=_MockDriveService(tree))
        # Verify pagination pulled all 3 children
        children = handler.list_children("ROOTFOLDERID123")
        self.assertEqual(len(children), 3)

        # Verify dry_run stops discovery after 1 folder
        discovered: list[dict[str, Any]] = []
        handler._discover_raw_folders("ROOTFOLDERID123", [], discovered, max_batches=1)
        self.assertEqual(len(discovered), 1)
        self.assertEqual(discovered[0]["product_folder"], "a2101-paper-trail")

    def test_dedup_prefers_clean_name_over_copy_suffix(self) -> None:
        ws = PROJECT_ROOT / "test_workspace_dedup"
        if ws.exists():
            shutil.rmtree(ws)
        ws.mkdir(parents=True, exist_ok=True)
        try:
            clean = ws / "a2101-02-swatch-raw.png"
            copy_f = ws / "a2101-02-swatch-raw(1).png"
            _draw_small_bottle_pure_white(clean, (100, 100))
            shutil.copy2(clean, copy_f)

            items = deduplicate_folder_images(
                entries=[
                    {"path": copy_f, "name": copy_f.name, "md5": None},
                    {"path": clean, "name": clean.name, "md5": None},
                ],
                product_folder="a2101-paper-trail",
                product_dir=ws,
                enable_md5=True,
            )
            by_name = {i.original_filename: i for i in items}
            self.assertIsNone(by_name["a2101-02-swatch-raw.png"].duplicate_of)
            self.assertEqual(
                by_name["a2101-02-swatch-raw(1).png"].duplicate_of,
                "a2101-02-swatch-raw.png",
            )
        finally:
            shutil.rmtree(ws, ignore_errors=True)

    def test_local_scanner_direct_folder_fallback(self) -> None:
        ws = PROJECT_ROOT / "test_workspace_flat"
        if ws.exists():
            shutil.rmtree(ws)
        p1 = ws / "a2101-paper-trail"
        p1.mkdir(parents=True, exist_ok=True)
        try:
            _draw_small_bottle_pure_white(p1 / "a2101-01-hero-raw.webp", (100, 100))
            scanner = LocalScanner(allow_direct_folder_fallback=True)

            # Quét trực tiếp thư mục sản phẩm không có _raw_original
            batches_direct = scanner.scan(p1)
            self.assertEqual(len(batches_direct), 1)
            self.assertEqual(batches_direct[0].product_folder, "a2101-paper-trail")
            self.assertEqual(batches_direct[0].product_dir, p1.resolve())
            self.assertEqual(len(batches_direct[0].items), 1)

            # Quét thư mục cha chứa thư mục sản phẩm phẳng
            batches_parent = scanner.scan(ws)
            self.assertEqual(len(batches_parent), 1)
            self.assertEqual(batches_parent[0].product_folder, "a2101-paper-trail")
            self.assertEqual(batches_parent[0].product_dir, p1.resolve())
        finally:
            shutil.rmtree(ws, ignore_errors=True)

    def test_classify_background_branch(self) -> None:
        # 0. Nhánh 1 — pure_white: nền trắng tinh #FFFFFF
        white = np.full((300, 300, 3), 255, dtype=np.uint8)
        white[80:220, 80:220] = [180, 120, 110]
        branch_w, corners_w, _ = classify_background_branch(white)
        self.assertEqual(branch_w, "pure_white")
        self.assertEqual(corners_w, [])

        # 1. Nhánh 2 — true_dark_bg: nền đen thực sự (V ~ 10–40) ở >=3/4 góc & viền
        dark = np.full((300, 300, 3), 12, dtype=np.uint8)
        dark[80:220, 80:220] = [210, 210, 210]
        branch_d, corners_d, _ = classify_background_branch(dark)
        self.assertEqual(branch_d, "true_dark_bg")
        self.assertEqual(corners_d, [])

        # Ảnh đen có 1 góc sáng nhẹ nhưng 3/4 góc & >70% viền vẫn tối -> true_dark_bg
        dark3 = np.full((300, 300, 3), 30, dtype=np.uint8)
        dark3[-40:, -40:] = [180, 150, 130]
        branch_d3, _, _ = classify_background_branch(dark3)
        self.assertEqual(branch_d3, "true_dark_bg")

        # 2. Nhánh 3 — hard_shadow_bg: nền sáng trung tính L>=200 cạnh mảng bóng đổ ΔL>=45 (>=8% viền)
        shadow = np.full((300, 300, 3), 228, dtype=np.uint8)
        # Bóng đổ chéo đậm ở vùng viền trái & dưới
        shadow[:, :40] = 150
        shadow[260:, :160] = 150
        shadow[90:210, 90:210] = [200, 90, 90]
        branch_sh, corners_sh, _ = classify_background_branch(shadow)
        self.assertEqual(branch_sh, "hard_shadow_bg")
        self.assertEqual(corners_sh, [])

        # 3. Nhánh 4 — lifestyle_or_cluttered:
        # 3a. Nhiều mảng màu/vật thể (cụm màu chủ đạo < 75%)
        multi = np.full((300, 300, 3), [220, 200, 180], dtype=np.uint8)
        multi[:150, :150] = [140, 190, 120]
        multi[150:, 150:] = [110, 140, 210]
        multi[150:, :150] = [210, 130, 160]
        branch_mc, corners_mc, _ = classify_background_branch(multi)
        self.assertEqual(branch_mc, "lifestyle_or_cluttered")
        self.assertEqual(corners_mc, [])

        # 3b. Kết cấu / mật độ cạnh cao (dù cùng tông màu)
        rng = np.random.default_rng(42)
        noisy_bg = np.clip(
            200 + rng.normal(0, 25, size=(300, 300, 1)), 0, 255
        ).astype(np.uint8)
        noisy_rgb = np.repeat(noisy_bg, 3, axis=2)
        branch_edge, _, _ = classify_background_branch(noisy_rgb)
        self.assertEqual(branch_edge, "lifestyle_or_cluttered")

        # 4. Nhánh 5 — uniform_solid_bg:
        # 4/4 góc nền xám sáng studio
        gray4 = np.full((300, 300, 3), 230, dtype=np.uint8)
        branch, corners, _ = classify_background_branch(gray4)
        self.assertEqual(branch, "uniform_solid_bg")
        self.assertEqual(len(corners), 4)

        # 3/4 góc xám sáng, 1 góc dưới phải là cổ tay (giống a2101-03-spec-raw.jpg)
        gray3 = np.full((300, 300, 3), 230, dtype=np.uint8)
        gray3[-60:, -60:] = [166, 130, 108]
        branch3, corners3, _ = classify_background_branch(gray3)
        self.assertEqual(branch3, "uniform_solid_bg")
        self.assertEqual(corners3, [0, 1, 2])

        # Nền xám trung bình (V ~ 155–165) có bàn tay chạm đáy che 2 góc dưới -> ưu tiên 2 góc trên
        # KHÔNG được phân loại nhầm thành lifestyle_or_cluttered hay hard_shadow_bg
        med_gray = np.full((300, 300, 3), 160, dtype=np.uint8)
        med_gray[220:, :] = [195, 145, 115]
        branch_mg, corners_mg, _ = classify_background_branch(med_gray)
        self.assertEqual(branch_mg, "uniform_solid_bg")
        self.assertEqual(corners_mg, [0, 1])

        # Ảnh nền xám có badge đỏ nhỏ ở góc TL (kiểu dv030v2-04-application-raw.webp)
        badge_gray = np.full((300, 300, 3), 224, dtype=np.uint8)
        badge_gray[:35, :35] = [210, 35, 35]
        branch_bg, corners_bg, _ = classify_background_branch(badge_gray)
        self.assertEqual(branch_bg, "uniform_solid_bg")
        self.assertGreaterEqual(len(corners_bg), 2)

        # Nền màu trơn (hồng pastel) -> uniform_solid_bg nhưng corners=[]
        pink_bg = np.full((300, 300, 3), [230, 150, 170], dtype=np.uint8)
        branch_p, corners_p, _ = classify_background_branch(pink_bg)
        self.assertEqual(branch_p, "uniform_solid_bg")
        self.assertEqual(corners_p, [])

    def test_smooth_alpha_mask_and_premultiplied_resize(self) -> None:
        # Tạo vòng tròn nhị phân có bậc thang răng cưa
        alpha = np.zeros((200, 200), dtype=np.uint8)
        yy, xx = np.ogrid[:200, :200]
        alpha[(xx - 100) ** 2 + (yy - 100) ** 2 <= 60**2] = 255

        smoothed = smooth_alpha_mask(alpha, smoothness=1.0)
        self.assertEqual(smoothed.shape, alpha.shape)
        self.assertEqual(int(smoothed[100, 100]), 255)
        self.assertEqual(int(smoothed[5, 5]), 0)
        # Có vùng chuyển tiếp bán trong suốt khử răng cưa
        self.assertGreater(int(np.sum((smoothed > 10) & (smoothed < 245))), 50)

        # Kiểm tra Premultiplied Alpha không kéo viền đen vào biên chủ thể trắng
        rgba_arr = np.zeros((100, 100, 4), dtype=np.uint8)
        rgba_arr[20:80, 20:80, :3] = 255
        rgba_arr[20:80, 20:80, 3] = 255
        resized = resize_rgba_premultiplied(Image.fromarray(rgba_arr, mode="RGBA"), 50, 50)
        res_np = np.array(resized)
        edge_pixels = res_np[:, :, 3]
        semi = (edge_pixels > 20) & (edge_pixels < 235)
        if np.any(semi):
            # RGB tại biên bán trong suốt phải giữ gần 255, không bị tối sẫm bởi nền đen RGB=0
            self.assertGreater(float(np.mean(res_np[semi, :3])), 235.0)

    def test_interior_unsharp_mask_preserves_rim(self) -> None:
        arr = np.full((120, 120, 4), 0, dtype=np.uint8)
        arr[20:100, 20:100, 3] = 255
        arr[20:100, 20:100, :3] = 180
        # Tạo sọc tương phản cao ngay trên viền ngoài cùng (20..22) VÀ ở lõi giữa (58..62)
        arr[20:100, 20:22, :3] = 40
        arr[50:70, 58:62, :3] = 40

        orig_img = Image.fromarray(arr, mode="RGBA")
        sharp_img = apply_interior_unsharp_mask(orig_img, radius=1.2, percent=120, threshold=2, erode_px=3)
        sharp_arr = np.array(sharp_img)

        # Viền ngoài (cột 20..21) phải giữ nguyên không bị làm gắt/răng cưa
        self.assertTrue(np.array_equal(sharp_arr[20:100, 20:22, :3], arr[20:100, 20:22, :3]))
        # Lõi bên trong (cột 57..63) phải có thay đổi do Unsharp Mask
        self.assertFalse(np.array_equal(sharp_arr[55:65, 57:63, :3], arr[55:65, 57:63, :3]))

    def test_priority_sorting_and_hero_only(self) -> None:
        ws = PROJECT_ROOT / "test_workspace_prio"
        if ws.exists():
            shutil.rmtree(ws)
        raw = ws / "a2101-paper-trail" / "_raw_original"
        raw.mkdir(parents=True, exist_ok=True)
        try:
            for name in [
                "a2101-02-swatch-raw.png",
                "a2101-04-application-raw.jpg",
                "a2101-03-spec-raw.jpg",
                "a2101-01-hero-raw.jpg",
            ]:
                _draw_small_bottle_pure_white(raw / name, (80, 80))

            scanner = LocalScanner()
            all_batches = scanner.scan(ws)
            names = [it.original_filename for it in all_batches[0].items]
            self.assertEqual(
                names,
                [
                    "a2101-01-hero-raw.jpg",
                    "a2101-03-spec-raw.jpg",
                    "a2101-04-application-raw.jpg",
                    "a2101-02-swatch-raw.png",
                ],
            )
            self.assertEqual(image_priority_sort_key("a2101-01-hero-raw.jpg")[0], 0)

            hero_batches = scanner.scan(ws, hero_only=True)
            hero_names = [it.original_filename for it in hero_batches[0].items]
            self.assertEqual(hero_names, ["a2101-01-hero-raw.jpg"])
        finally:
            shutil.rmtree(ws, ignore_errors=True)

    def test_keep_dark_background_format_only(self) -> None:
        from image_processor import ImagePipeline

        ws = PROJECT_ROOT / "test_workspace_dark"
        if ws.exists():
            shutil.rmtree(ws)
        ws.mkdir(parents=True, exist_ok=True)
        try:
            # Ảnh hũ nền đen chữ nhật (không vuông) để kiểm tra cả pad 1:1 lẫn giữ nền đen
            dark_path = ws / "a2101-02-swatch-raw.png"
            img = Image.new("RGB", (1400, 1000), (8, 8, 10))
            draw = ImageDraw.Draw(img)
            draw.rounded_rectangle([500, 260, 900, 760], radius=30, fill=(210, 130, 125))
            img.save(dark_path, format="PNG")

            cfg = load_config(PROJECT_ROOT / "config.yaml")
            cfg["background_removal"]["keep_dark_background"] = True
            cfg["upscale_sharpen"]["enable_ai_upscale"] = False
            pipe = ImagePipeline(cfg)

            res = pipe.process_image(dark_path, ws, dark_path.name)
            self.assertEqual(res.status, "Success")
            self.assertEqual(res.bg_removed, "Kept Dark BG (Format Only)")
            self.assertEqual(res.placement_mode, "keep_dark_bg (padded 1:1)")
            self.assertTrue(res.web_path and res.web_path.exists())
            self.assertTrue(res.social_path and res.social_path.exists())

            with Image.open(res.web_path) as wi:
                self.assertEqual(wi.size, (1080, 1080))
                arr = np.array(wi.convert("RGB"))
                # Góc ảnh phải giữ nguyên nền đen, KHÔNG chuyển thành #FFFFFF
                self.assertLess(float(np.mean(arr[:20, :20])), 25.0)
                self.assertLess(float(np.mean(arr[-20:, -20:])), 25.0)

            # Ảnh nền màu bão hòa (uniform_solid_bg, corners=[]) KHÔNG ĐƯỢC bỏ qua tách nền dù keep_dark_background=True
            pink_path = ws / "pink-bg-raw.png"
            pink = Image.new("RGB", (400, 400), (230, 150, 170))
            ImageDraw.Draw(pink).rectangle([120, 120, 280, 280], fill=(255, 255, 255))
            pink.save(pink_path, format="PNG")
            called = {"flag": False}

            def _mock_remove_with_branch(
                pil_rgb: Image.Image,
                branch: str,
                qualifying_corners: list[int],
                bg_lab: np.ndarray,
                model_override: str | None = None,
            ):
                called["flag"] = True
                self.assertEqual(branch, "uniform_solid_bg")
                rgba = pil_rgb.convert("RGBA")
                a = np.zeros((pil_rgb.height, pil_rgb.width), dtype=np.uint8)
                a[120:280, 120:280] = 255
                rgba.putalpha(Image.fromarray(a, mode="L"))
                return rgba, "mock_model", ["branch:C_other_complex"], []

            pipe.bg_remover.remove_with_branch = _mock_remove_with_branch  # type: ignore[method-assign]
            res_pink = pipe.process_image(pink_path, ws, pink_path.name)
            self.assertTrue(called["flag"], "Nhánh uniform_solid_bg phải chạy tách nền, không được skip!")
            self.assertNotEqual(res_pink.bg_removed, "Kept Dark BG (Format Only)")
        finally:
            shutil.rmtree(ws, ignore_errors=True)

    def test_conditional_hand_rescue_and_guided_filter(self) -> None:
        # 1. Guided Filter giữ đúng shape & ép mượt biên mask
        guide = np.full((120, 120, 3), 225, dtype=np.uint8)
        guide[30:90, 30:90] = [210, 160, 130]
        rough_alpha = np.zeros((120, 120), dtype=np.uint8)
        rough_alpha[28:92, 28:92] = 255
        gf_out = guided_filter_alpha(guide, rough_alpha, radius=4, eps=1e-3)
        self.assertEqual(gf_out.shape, rough_alpha.shape)
        self.assertGreater(int(gf_out[60, 60]), 240)
        self.assertLess(int(gf_out[5, 5]), 15)

        # 2. refine_gray_halo_rim khử pixel viền xám bão hòa thấp, giữ nguyên lõi da
        bg_lab = np.array([228.0, 128.0, 128.0], dtype=np.float32)
        test_rgb = np.full((120, 120, 3), 225, dtype=np.uint8)
        test_rgb[32:88, 32:88] = [205, 155, 125]
        alpha_halo = np.zeros((120, 120), dtype=np.uint8)
        alpha_halo[30:90, 30:90] = 255  # 2px viền xám ở ngoài da
        refined = refine_gray_halo_rim(test_rgb, alpha_halo, bg_lab, {})
        self.assertEqual(int(refined[30, 60]), 0, "Viền xám ngoài cùng phải bị cắt sạch")
        self.assertEqual(int(refined[60, 60]), 255, "Lõi da phải được giữ nguyên")

        # 3. Conditional Rescue:
        # Case A — model chính giữ >= 75% da -> KHÔNG gọi u2net_human_seg
        cfg = load_config(PROJECT_ROOT / "config.yaml")["background_removal"]
        cfg["edge_decontamination"] = False
        rem = BackgroundRemover(cfg)
        hand_img = Image.fromarray(test_rgb, mode="RGB")
        human_called = {"count": 0}

        def _fake_ensure_human() -> Any:
            human_called["count"] += 1
            return None

        good_mask = np.zeros((120, 120), dtype=np.uint8)
        good_mask[32:88, 32:88] = 255
        rem._ensure_human_session = _fake_ensure_human  # type: ignore[method-assign]
        rem._run_product_mask = lambda rgb, model_override=None: (good_mask.copy(), "mock_prod", [])  # type: ignore[method-assign]
        _, label_ok, notes_ok, _ = rem.remove_with_branch(hand_img, "uniform_solid_bg", [0, 1, 2, 3], bg_lab)
        self.assertEqual(label_ok, "mock_prod")
        self.assertEqual(human_called["count"], 0)
        self.assertTrue(any("hand_ok_skip_rescue" in n for n in notes_ok))

        # Case B — model chính xóa mất tay (< 75% da) -> KÍCH HOẠT cứu hộ đã co 2px
        bad_mask = np.zeros((120, 120), dtype=np.uint8)
        bad_mask[32:40, 50:70] = 255
        rem._run_product_mask = lambda rgb, model_override=None: (bad_mask.copy(), "mock_prod", [])  # type: ignore[method-assign]
        out_res, _, notes_res, _ = rem.remove_with_branch(hand_img, "uniform_solid_bg", [0, 1, 2, 3], bg_lab)
        self.assertGreaterEqual(human_called["count"], 1)
        self.assertTrue(any("hand_rescue_triggered" in n for n in notes_res))
        self.assertTrue(any("skin_tone_protected_no_dilate" in n for n in notes_res))
        out_a = np.array(out_res.getchannel("A"))
        self.assertGreater(int(out_a[60, 60]), 180, "Vùng giữa bàn tay phải được cứu hộ!")

    def test_lifestyle_and_hard_shadow_center_crop(self) -> None:
        from image_processor import ImagePipeline

        ws = PROJECT_ROOT / "test_workspace_crop"
        if ws.exists():
            shutil.rmtree(ws)
        ws.mkdir(parents=True, exist_ok=True)
        try:
            cfg = load_config(PROJECT_ROOT / "config.yaml")
            cfg["upscale_sharpen"]["enable_ai_upscale"] = False
            cfg["background_removal"]["skip_lifestyle_and_hard_shadow"] = True
            pipe = ImagePipeline(cfg)

            bg_called = {"count": 0}

            def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
                bg_called["count"] += 1
                raise AssertionError("Không được gọi tách nền AI cho ảnh lifestyle/hard_shadow!")

            pipe.bg_remover.remove_with_branch = _fail_if_called  # type: ignore[method-assign]

            # 1. Ảnh chữ nhật (1200x800) nền nhiều mảng màu (lifestyle_or_cluttered)
            life_arr = np.full((800, 1200, 3), [220, 200, 180], dtype=np.uint8)
            life_arr[:400, :600] = [120, 185, 110]
            life_arr[400:, 600:] = [100, 140, 210]
            life_arr[400:, :600] = [210, 125, 155]
            life_path = ws / "dc01-09-lifestyle-raw.jpg"
            Image.fromarray(life_arr, mode="RGB").save(life_path, format="JPEG")

            res_life = pipe.process_image(life_path, ws, life_path.name)
            self.assertEqual(res_life.status, "Success")
            self.assertEqual(res_life.bg_removed, "Skipped BG (Lifestyle/Cluttered - 1:1 Crop)")
            self.assertEqual(res_life.placement_mode, "center_crop_1:1")
            with Image.open(res_life.web_path) as wi:
                self.assertEqual(wi.size, (1080, 1080))
                arr = np.array(wi.convert("RGB"))
                # Center-crop không được chèn viền trắng #FFFFFF ở góc
                self.assertLess(float(np.mean(arr[:15, :15])), 230.0)

            # 2. Ảnh chữ nhật (1200x800) nền sáng có bóng đổ đậm (hard_shadow_bg)
            sh_arr = np.full((800, 1200, 3), 228, dtype=np.uint8)
            sh_arr[:, :150] = 150
            sh_arr[680:, :650] = 150
            sh_path = ws / "dc01-10-application-raw.jpg"
            Image.fromarray(sh_arr, mode="RGB").save(sh_path, format="JPEG")

            res_sh = pipe.process_image(sh_path, ws, sh_path.name)
            self.assertEqual(res_sh.status, "Success")
            self.assertEqual(res_sh.bg_removed, "Skipped BG (Hard Shadow - 1:1 Crop)")
            self.assertEqual(res_sh.placement_mode, "center_crop_1:1")
            with Image.open(res_sh.web_path) as wi:
                self.assertEqual(wi.size, (1080, 1080))
                arr = np.array(wi.convert("RGB"))
                self.assertLess(float(np.mean(arr[:15, :15])), 240.0)

            self.assertEqual(bg_called["count"], 0)
        finally:
            shutil.rmtree(ws, ignore_errors=True)

    def test_hero_model_switching_and_force_remove_bg(self) -> None:
        from unittest.mock import patch
        from image_processor import ImagePipeline

        ws = PROJECT_ROOT / "test_workspace_hero"
        if ws.exists():
            shutil.rmtree(ws)
        ws.mkdir(parents=True, exist_ok=True)
        try:
            cfg = load_config(PROJECT_ROOT / "config.yaml")
            cfg["background_removal"]["hero_model"] = "birefnet-general-lite"
            cfg["background_removal"]["primary_model"] = "isnet-general-use"
            cfg["background_removal"]["force_remove_bg_hero"] = True
            cfg["background_removal"]["keep_dark_background"] = True
            cfg["upscale_sharpen"]["enable_ai_upscale"] = False
            pipe = ImagePipeline(cfg)

            # 1. Xác minh release_sessions() được gọi khi chuyển giữa hero_model & primary_model
            loaded_models: list[str] = []
            released_count = {"n": 0}
            orig_release = pipe.bg_remover.release_sessions

            def _tracked_release() -> None:
                released_count["n"] += 1
                orig_release()

            pipe.bg_remover.release_sessions = _tracked_release  # type: ignore[method-assign]

            def _fake_new_session(model_name: str, **kwargs: Any) -> Any:
                loaded_models.append(model_name)
                return object()

            with patch("rembg.new_session", side_effect=_fake_new_session):
                _, m1 = pipe.bg_remover._ensure_session("birefnet-general-lite")
                _, m2 = pipe.bg_remover._ensure_session("birefnet-general-lite")
                _, m3 = pipe.bg_remover._ensure_session("isnet-general-use")

            self.assertEqual(m1, "birefnet-general-lite")
            self.assertEqual(m2, "birefnet-general-lite")
            self.assertEqual(m3, "isnet-general-use")
            self.assertEqual(loaded_models, ["birefnet-general-lite", "isnet-general-use"])
            self.assertEqual(released_count["n"], 1)

            # 2. Force Remove BG for Hero trên ảnh nền đen, non-hero nền đen vẫn Keep Dark BG, hero trắng giữ Pure White
            used_overrides: list[tuple[str, str | None]] = []

            def _mock_rm(
                pil_rgb: Image.Image,
                branch: str,
                qualifying_corners: list[int],
                bg_lab: np.ndarray,
                model_override: str | None = None,
            ):
                used_overrides.append((branch, model_override))
                rgba = pil_rgb.convert("RGBA")
                a = np.zeros((pil_rgb.height, pil_rgb.width), dtype=np.uint8)
                a[120:280, 120:280] = 255
                rgba.putalpha(Image.fromarray(a, mode="L"))
                return rgba, model_override or "default", [f"branch:{branch}"], []

            pipe.bg_remover.remove_with_branch = _mock_rm  # type: ignore[method-assign]

            hero_dark = ws / "dc01-01-hero-raw.webp"
            jar_dark = ws / "dc01-02-swatch-raw.webp"
            hero_white = ws / "dc02-01-hero-raw.png"

            img_dark = Image.new("RGB", (400, 400), (10, 10, 12))
            ImageDraw.Draw(img_dark).rectangle([120, 120, 280, 280], fill=(220, 120, 140))
            img_dark.save(hero_dark, format="WEBP")
            img_dark.save(jar_dark, format="WEBP")
            _draw_small_bottle_pure_white(hero_white, (400, 400))

            res_hero_dark = pipe.process_image(hero_dark, ws, hero_dark.name)
            res_jar_dark = pipe.process_image(jar_dark, ws, jar_dark.name)
            res_hero_white = pipe.process_image(hero_white, ws, hero_white.name)

            self.assertEqual(res_hero_dark.bg_removed, "Yes (birefnet-general-lite)")
            self.assertTrue(any("hero_force_remove_bg" in n for n in res_hero_dark.notes))
            self.assertEqual(res_jar_dark.bg_removed, "Kept Dark BG (Format Only)")
            self.assertEqual(res_hero_white.bg_removed, "No (Pure White)")
            self.assertEqual(used_overrides, [("true_dark_bg", "birefnet-general-lite")])
        finally:
            shutil.rmtree(ws, ignore_errors=True)

    def test_post_segmentation_fallback_heavily_cropped(self) -> None:
        from image_processor import ImagePipeline

        ws = PROJECT_ROOT / "test_workspace_post_fb"
        if ws.exists():
            shutil.rmtree(ws)
        ws.mkdir(parents=True, exist_ok=True)
        try:
            cfg = load_config(PROJECT_ROOT / "config.yaml")
            cfg["upscale_sharpen"]["enable_ai_upscale"] = False
            cfg["background_removal"]["fallback_on_heavily_cropped"] = True
            cfg["background_removal"]["force_remove_bg_hero"] = True
            pipe = ImagePipeline(cfg)

            # Ảnh nền xám studio (1200x900) để đi qua bước tách nền
            img_arr = np.full((900, 1200, 3), 220, dtype=np.uint8)
            img_arr[180:720, 260:940] = [180, 115, 100]
            normal_path = ws / "dc01-05-closeup-raw.jpg"
            detached_path = ws / "dc01-06-detached-raw.jpg"
            hero_path = ws / "dc01-01-hero-raw.jpg"
            Image.fromarray(img_arr, mode="RGB").save(normal_path, format="JPEG")
            Image.fromarray(img_arr, mode="RGB").save(detached_path, format="JPEG")
            Image.fromarray(img_arr, mode="RGB").save(hero_path, format="JPEG")

            def _make_mock(mask_fn: Any) -> Any:
                def _mock_rm(
                    pil_rgb: Image.Image,
                    branch: str,
                    qualifying_corners: list[int],
                    bg_lab: np.ndarray,
                    model_override: str | None = None,
                ):
                    rgba = pil_rgb.convert("RGBA")
                    a = mask_fn(pil_rgb.height, pil_rgb.width)
                    rgba.putalpha(Image.fromarray(a, mode="L"))
                    return rgba, "mock_seg", [f"branch:{branch}"], []

                return _mock_rm

            # Case 1: Ảnh thường mask chạm 4 cạnh -> tự hủy tách nền & Center-Crop 1:1
            def _mask_all_edges(h: int, w: int) -> np.ndarray:
                a = np.zeros((h, w), dtype=np.uint8)
                a[:, 250:950] = 255
                a[250:650, :] = 255
                return a

            pipe.bg_remover.remove_with_branch = _make_mock(_mask_all_edges)  # type: ignore[method-assign]
            res1 = pipe.process_image(normal_path, ws, normal_path.name)
            self.assertEqual(res1.bg_removed, "Fallback (Kept Original - Heavily Cropped)")
            self.assertEqual(res1.placement_mode, "center_crop_1:1")
            self.assertTrue(any("heavily_cropped_edges" in w for w in res1.warnings))
            with Image.open(res1.web_path) as wi:
                self.assertEqual(wi.size, (1080, 1080))
                arr = np.array(wi.convert("RGB"))
                # Giữ màu nền xám gốc (~220), không bị chuyển thành nền trắng #FFFFFF (255)
                self.assertLess(float(np.mean(arr[:20, :20])), 235.0)

            # Case 2: Ảnh thường có vật thể phụ tách rời chạm mép trên (dù chỉ chạm 2 cạnh: top + bottom)
            def _mask_detached_top(h: int, w: int) -> np.ndarray:
                a = np.zeros((h, w), dtype=np.uint8)
                a[0:140, 420:620] = 255  # vật thể phụ chạm mép trên
                a[380:h, 400:780] = 255  # bàn tay chạm mép dưới
                return a

            self.assertTrue(has_detached_top_edge_object(_mask_detached_top(900, 1200)))
            pipe.bg_remover.remove_with_branch = _make_mock(_mask_detached_top)  # type: ignore[method-assign]
            res2 = pipe.process_image(detached_path, ws, detached_path.name)
            self.assertEqual(res2.bg_removed, "Fallback (Kept Original - Heavily Cropped)")
            self.assertEqual(res2.placement_mode, "center_crop_1:1")
            self.assertTrue(any("detached_top_edge_object" in w for w in res2.warnings))

            # Case 3: Ảnh hero khi bật force_remove_bg_hero=True -> KHÔNG fallback dù chạm >= 3 cạnh
            pipe.bg_remover.remove_with_branch = _make_mock(_mask_all_edges)  # type: ignore[method-assign]
            res_hero = pipe.process_image(hero_path, ws, hero_path.name)
            self.assertTrue(res_hero.bg_removed.startswith("Yes ("))
            self.assertNotEqual(res_hero.bg_removed, "Fallback (Kept Original - Heavily Cropped)")
        finally:
            shutil.rmtree(ws, ignore_errors=True)

    def test_finger_gap_preservation_and_small_hole_fill(self) -> None:
        # 1. fill_small_holes: lấp lỗ li ti (< 0.05%) nhưng giữ nguyên khe lớn (> 0.05%)
        alpha_holes = np.full((200, 200), 255, dtype=np.uint8)  # 40,000 px -> ngưỡng 0.05% = 20 px
        alpha_holes[30:33, 30:33] = 0  # 9 px (< 20) -> phải được lấp
        alpha_holes[80:120, 90:105] = 0  # 600 px (> 20) -> phải giữ nguyên trong suốt
        filled_out = fill_small_holes(alpha_holes, max_hole_area_ratio=0.0005)
        self.assertEqual(int(filled_out[31, 31]), 255, "Lỗ nhỏ li ti phải được lấp")
        self.assertEqual(int(filled_out[100, 98]), 0, "Khe lớn giữa ngón tay không được bị lấp")

        # 2. Khôi phục khe xám giữa 2 ngón tay khi u2net_human_seg tràn lấp khe
        h, w = 240, 240
        rgb_np = np.full((h, w, 3), 220, dtype=np.uint8)  # nền xám studio
        # Ngón tay trái & phải màu da + móng trắng ở đỉnh
        rgb_np[50:220, 55:105] = [195, 145, 118]
        rgb_np[50:220, 135:185] = [195, 145, 118]
        rgb_np[35:60, 62:98] = [245, 244, 242]  # móng trắng trái
        rgb_np[35:60, 142:178] = [245, 244, 242]  # móng trắng phải

        # Model chính xóa mất phần lớn da tay (chỉ giữ móng trắng), đánh dấu khe giữa là nền (0)
        prod_mask = np.zeros((h, w), dtype=np.uint8)
        prod_mask[35:60, 62:98] = 255
        prod_mask[35:60, 142:178] = 255

        # u2net_human_seg mock bị tràn ngang qua khe xám giữa 2 ngón tay (x=105..135)
        human_mask = np.zeros((h, w), dtype=np.uint8)
        human_mask[48:222, 53:187] = 255

        cfg = load_config(PROJECT_ROOT / "config.yaml")["background_removal"]
        cfg["edge_decontamination"] = False
        rem = BackgroundRemover(cfg)
        bg_lab = cv2.cvtColor(np.full((1, 1, 3), 220, dtype=np.uint8), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)

        rem._run_product_mask = lambda rgb, model_override=None: (prod_mask.copy(), "mock_prod", [])  # type: ignore[method-assign]
        rem._ensure_human_session = lambda: object()  # type: ignore[method-assign]

        from unittest.mock import patch

        with patch("rembg.remove", return_value=Image.fromarray(human_mask, mode="L").convert("RGBA")):
            out_rgba, _, notes, _ = rem.remove_with_branch(
                Image.fromarray(rgb_np, mode="RGB"),
                "uniform_solid_bg",
                [0, 1, 2, 3],
                bg_lab,
            )

        out_a = np.array(out_rgba.getchannel("A"))
        self.assertTrue(any("finger_gap_restored:" in n for n in notes))
        self.assertEqual(int(out_a[130, 120]), 0, "Khe nền xám giữa 2 ngón tay phải được cắt sạch về 0")
        self.assertGreater(int(out_a[130, 80]), 180, "Ngón tay trái phải được giữ lại")
        self.assertGreater(int(out_a[130, 160]), 180, "Ngón tay phải phải được giữ lại")
        self.assertEqual(int(out_a[45, 80]), 255, "Móng trắng trái phải được giữ nguyên")

    def test_moody_bg_closeup_center_crop(self) -> None:
        from image_processor import ImagePipeline

        ws = PROJECT_ROOT / "test_workspace_moody"
        if ws.exists():
            shutil.rmtree(ws)
        ws.mkdir(parents=True, exist_ok=True)
        try:
            cfg = load_config(PROJECT_ROOT / "config.yaml")
            cfg["upscale_sharpen"]["enable_ai_upscale"] = False
            cfg["background_removal"]["auto_skip_tight_gaps_moody_bg"] = True
            cfg["background_removal"]["force_remove_bg_hero"] = True
            pipe = ImagePipeline(cfg)

            # Ảnh bàn tay chụp cận (skin >= 45%) trên nền xám nâu đậm (V ~ 100, S ~ 28)
            moody = np.full((600, 600, 3), [102, 92, 86], dtype=np.uint8)
            moody[120:540, 120:480] = [195, 145, 118]
            branch_m, _, _ = classify_background_branch(moody, cfg["background_removal"])
            self.assertEqual(branch_m, "moody_closeup_bg")

            # Nền xám sáng studio (V >= 155) vẫn vào uniform_solid_bg
            bright_studio = np.full((600, 600, 3), 210, dtype=np.uint8)
            bright_studio[200:540, 180:420] = [195, 145, 118]
            branch_b, corners_b, _ = classify_background_branch(bright_studio, cfg["background_removal"])
            self.assertEqual(branch_b, "uniform_solid_bg")
            self.assertGreaterEqual(len(corners_b), 2)

            moody_path = ws / "dc01-02-swatch-raw.png"
            hero_path = ws / "dc01-01-hero-raw.png"
            Image.fromarray(moody, mode="RGB").save(moody_path, format="PNG")
            Image.fromarray(moody, mode="RGB").save(hero_path, format="PNG")

            called = {"count": 0}

            def _mock_rm(
                pil_rgb: Image.Image,
                branch: str,
                qualifying_corners: list[int],
                bg_lab: np.ndarray,
                model_override: str | None = None,
            ):
                called["count"] += 1
                rgba = pil_rgb.convert("RGBA")
                a = np.zeros((pil_rgb.height, pil_rgb.width), dtype=np.uint8)
                a[120:540, 120:480] = 255
                rgba.putalpha(Image.fromarray(a, mode="L"))
                return rgba, "mock_seg", [f"branch:{branch}"], []

            pipe.bg_remover.remove_with_branch = _mock_rm  # type: ignore[method-assign]

            res_normal = pipe.process_image(moody_path, ws, moody_path.name)
            self.assertEqual(res_normal.bg_removed, "Skipped BG (Lifestyle/Moody BG - 1:1 Crop)")
            self.assertEqual(res_normal.placement_mode, "center_crop_1:1")
            self.assertEqual(called["count"], 0)

            res_hero = pipe.process_image(hero_path, ws, hero_path.name)
            self.assertTrue(res_hero.bg_removed.startswith("Yes ("))
            self.assertEqual(called["count"], 1)
        finally:
            shutil.rmtree(ws, ignore_errors=True)

    def test_post_segmentation_fallback_tight_finger_gaps(self) -> None:
        from image_processor import ImagePipeline

        ws = PROJECT_ROOT / "test_workspace_gaps"
        if ws.exists():
            shutil.rmtree(ws)
        ws.mkdir(parents=True, exist_ok=True)
        try:
            cfg = load_config(PROJECT_ROOT / "config.yaml")
            cfg["upscale_sharpen"]["enable_ai_upscale"] = False
            cfg["background_removal"]["auto_skip_tight_gaps_moody_bg"] = True
            cfg["background_removal"]["force_remove_bg_hero"] = True
            cfg["background_removal"]["fallback_on_heavily_cropped"] = True
            pipe = ImagePipeline(cfg)

            def _build_hand_with_gaps(gap_val: int) -> tuple[np.ndarray, np.ndarray]:
                h, w = 400, 400
                rgb = np.full((h, w, 3), 225, dtype=np.uint8)
                alpha = np.zeros((h, w), dtype=np.uint8)
                # Lòng bàn tay + 3 ngón tay sát nhau tạo 2 khe hẹp ~8px bên trong convex hull
                for (x0, x1) in [(110, 165), (173, 228), (236, 291)]:
                    rgb[80:290, x0:x1] = [195, 145, 118]
                    alpha[80:290, x0:x1] = 255
                rgb[270:360, 110:291] = [195, 145, 118]
                alpha[270:360, 110:291] = 255
                # Tô màu khe hẹp giữa các ngón tay
                rgb[85:270, 165:173] = gap_val
                rgb[85:270, 228:236] = gap_val
                return rgb, alpha

            # Case A: khe tối đậm (V=60 < 110) -> phát hiện tight gaps & hủy tách nền
            dark_rgb, dark_alpha = _build_hand_with_gaps(60)
            flagged_dark, detail_dark = detect_tight_finger_gaps(dark_rgb, dark_alpha, cfg["background_removal"])
            self.assertTrue(flagged_dark, f"Phải phát hiện khe tối hẹp: {detail_dark}")

            # Case B: khe sáng (V=225) & biên sạch -> KHÔNG hủy nhầm
            clean_rgb, clean_alpha = _build_hand_with_gaps(225)
            flagged_clean, detail_clean = detect_tight_finger_gaps(clean_rgb, clean_alpha, cfg["background_removal"])
            self.assertFalse(flagged_clean, f"Không được hủy nhầm ảnh studio khe sáng sạch: {detail_clean}")

            # Pipeline integration: ảnh thường -> fallback; ảnh hero -> vẫn tách nền
            p_normal = ws / "dc01-04-hand-raw.png"
            p_hero = ws / "dc01-01-hero-raw.png"
            Image.fromarray(dark_rgb, mode="RGB").save(p_normal, format="PNG")
            Image.fromarray(dark_rgb, mode="RGB").save(p_hero, format="PNG")

            def _mock_rm(
                pil_rgb: Image.Image,
                branch: str,
                qualifying_corners: list[int],
                bg_lab: np.ndarray,
                model_override: str | None = None,
            ):
                rgba = pil_rgb.convert("RGBA")
                rgba.putalpha(Image.fromarray(dark_alpha.copy(), mode="L"))
                return rgba, "mock_seg", [f"branch:{branch}"], []

            pipe.bg_remover.remove_with_branch = _mock_rm  # type: ignore[method-assign]
            res_normal = pipe.process_image(p_normal, ws, p_normal.name)
            self.assertEqual(res_normal.bg_removed, "Fallback (Kept Original - Tight Finger Gaps)")
            self.assertEqual(res_normal.placement_mode, "center_crop_1:1")
            self.assertTrue(any("tight_finger_gaps" in w for w in res_normal.warnings))

            res_hero = pipe.process_image(p_hero, ws, p_hero.name)
            self.assertTrue(res_hero.bg_removed.startswith("Yes ("))
        finally:
            shutil.rmtree(ws, ignore_errors=True)

    def test_output_format_modes_and_resume(self) -> None:
        ws = PROJECT_ROOT / "test_workspace_fmt"
        if ws.exists():
            shutil.rmtree(ws)
        ws.mkdir(parents=True, exist_ok=True)
        try:
            def _make_fmt_cfg(sub_name: str, fmt: str) -> tuple[Path, dict[str, Any]]:
                root = ws / sub_name
                raw = root / "p01-test" / "_raw_original"
                raw.mkdir(parents=True, exist_ok=True)
                _draw_small_bottle_pure_white(raw / "p01-01-hero-raw.png", (500, 500))
                cfg = load_config(PROJECT_ROOT / "config.yaml")
                cfg["input"]["mode"] = "local"
                cfg["input"]["local_root"] = str(root)
                cfg["background_removal"]["primary_model"] = "isnet-general-use"
                cfg["background_removal"]["hero_model"] = "isnet-general-use"
                cfg["upscale_sharpen"]["enable_ai_upscale"] = False
                cfg["export"]["output_format"] = fmt
                cfg["execution"]["dry_run"] = False
                cfg["execution"]["resume"] = True
                cfg["execution"]["report_path"] = str(ws / f"report_{sub_name}.csv")
                return root / "p01-test", cfg

            # 1. Chỉ JPG
            p_jpg, cfg_jpg = _make_fmt_cfg("only_jpg", "jpg")
            s1 = BatchProcessor(cfg_jpg).run()
            self.assertEqual(s1.success, 1)
            self.assertTrue((p_jpg / "_output_social" / "p01-01-hero.jpg").exists())
            self.assertFalse((p_jpg / "_output_web").exists(), "output_format='jpg' không được tạo _output_web!")
            self.assertEqual(s1.rows[0]["web_size_kb"], "")
            self.assertGreater(float(s1.rows[0]["social_size_kb"]), 0.0)
            self.assertEqual(len(s1.preview_pairs), 1)
            self.assertTrue(s1.preview_pairs[0]["output_path"].endswith(".jpg"))
            # Resume khi chỉ JPG -> bỏ qua đúng ảnh đã có .jpg
            s1b = BatchProcessor(cfg_jpg).run()
            self.assertEqual(s1b.skipped_resume, 1)
            self.assertEqual(s1b.success, 0)

            # 2. Chỉ WebP
            p_webp, cfg_webp = _make_fmt_cfg("only_webp", "webp")
            s2 = BatchProcessor(cfg_webp).run()
            self.assertEqual(s2.success, 1)
            self.assertTrue((p_webp / "_output_web" / "p01-01-hero.webp").exists())
            self.assertFalse((p_webp / "_output_social").exists(), "output_format='webp' không được tạo _output_social!")
            self.assertEqual(s2.rows[0]["social_size_kb"], "")
            self.assertGreater(float(s2.rows[0]["web_size_kb"]), 0.0)
            s2b = BatchProcessor(cfg_webp).run()
            self.assertEqual(s2b.skipped_resume, 1)
            self.assertEqual(s2b.success, 0)

            # 3. Cả 2 (both): xóa 1 file -> Resume phải chạy lại để bù file thiếu
            p_both, cfg_both = _make_fmt_cfg("both", "both")
            s3 = BatchProcessor(cfg_both).run()
            self.assertEqual(s3.success, 1)
            self.assertTrue((p_both / "_output_web" / "p01-01-hero.webp").exists())
            self.assertTrue((p_both / "_output_social" / "p01-01-hero.jpg").exists())
            (p_both / "_output_web" / "p01-01-hero.webp").unlink()
            s3b = BatchProcessor(cfg_both).run()
            self.assertEqual(s3b.skipped_resume, 0)
            self.assertEqual(s3b.success, 1)
            self.assertTrue((p_both / "_output_web" / "p01-01-hero.webp").exists())
        finally:
            shutil.rmtree(ws, ignore_errors=True)


    def test_drive_token_scope_upgrade_detection(self) -> None:
        import json

        ws = PROJECT_ROOT / "test_workspace_scope"
        ws.mkdir(parents=True, exist_ok=True)
        try:
            tok = ws / "token.json"
            tok.write_text(
                json.dumps({"scopes": ["https://www.googleapis.com/auth/drive.readonly"]}),
                encoding="utf-8",
            )
            self.assertTrue(
                token_has_required_scopes(tok, ["https://www.googleapis.com/auth/drive.readonly"])
            )
            self.assertFalse(
                token_has_required_scopes(tok, ["https://www.googleapis.com/auth/drive"])
            )
            tok.write_text(
                json.dumps({"scopes": ["https://www.googleapis.com/auth/drive"]}),
                encoding="utf-8",
            )
            self.assertTrue(
                token_has_required_scopes(tok, ["https://www.googleapis.com/auth/drive"])
            )
            self.assertTrue(
                token_has_required_scopes(tok, ["https://www.googleapis.com/auth/drive.readonly"])
            )
        finally:
            shutil.rmtree(ws, ignore_errors=True)

    def test_drive_upload_skips_matching_md5_and_uploads_new(self) -> None:
        ws = PROJECT_ROOT / "test_workspace_upload"
        if ws.exists():
            shutil.rmtree(ws)
        web_dir = ws / "_output_web"
        web_dir.mkdir(parents=True, exist_ok=True)
        try:
            f_same = web_dir / "same.webp"
            f_new = web_dir / "new.webp"
            f_same.write_bytes(b"identical-webp-data")
            f_new.write_bytes(b"brand-new-webp-data")
            same_md5 = compute_md5(f_same)

            created_files: list[str] = []

            class _UploadFilesMock:
                def __init__(self, can_add: bool) -> None:
                    self.can_add = can_add

                def get(self, fileId: str, **kwargs: Any) -> _MockDriveRequest:
                    return _MockDriveRequest(
                        {"name": "prod", "capabilities": {"canAddChildren": self.can_add}}
                    )

                def list(self, q: str, **kwargs: Any) -> _MockDriveRequest:
                    parent = q.split("'")[1]
                    if parent == "PROD_ID":
                        return _MockDriveRequest(
                            {"files": [{"id": "OUT_WEB_ID", "name": "_output_web", "mimeType": DRIVE_FOLDER_MIME}]}
                        )
                    if parent == "OUT_WEB_ID":
                        return _MockDriveRequest(
                            {
                                "files": [
                                    {
                                        "id": "EXISTING_SAME",
                                        "name": "same.webp",
                                        "mimeType": "image/webp",
                                        "md5Checksum": same_md5,
                                    }
                                ]
                            }
                        )
                    return _MockDriveRequest({"files": []})

                def create(self, body: dict[str, Any], **kwargs: Any) -> _MockDriveRequest:
                    created_files.append(str(body.get("name")))
                    return _MockDriveRequest({"id": "NEW_ID"})

                def update(self, fileId: str, **kwargs: Any) -> _MockDriveRequest:
                    return _MockDriveRequest({"id": fileId})

            class _UploadServiceMock:
                def __init__(self, can_add: bool) -> None:
                    self._files = _UploadFilesMock(can_add)

                def files(self) -> _UploadFilesMock:
                    return self._files

            batch = ProductBatch(
                product_folder="a2101-paper-trail",
                product_dir=ws,
                raw_dir=ws / "_raw_original",
                remote_product_folder_id="PROD_ID",
            )

            # Read-only folder must raise PermissionError
            ro_handler = GoogleDriveHandler(service=_UploadServiceMock(can_add=False))
            with self.assertRaises(PermissionError):
                ro_handler.upload_product_outputs(batch, ["_output_web"])

            # Writable folder skips matching MD5 and uploads only new.webp
            rw_handler = GoogleDriveHandler(service=_UploadServiceMock(can_add=True))
            uploaded = rw_handler.upload_product_outputs(batch, ["_output_web"])
            self.assertEqual(uploaded, 1)
            self.assertEqual(created_files, ["new.webp"])
        finally:
            shutil.rmtree(ws, ignore_errors=True)

    def test_upload_local_outputs_only(self) -> None:
        ws = PROJECT_ROOT / "test_workspace_upload_only"
        if ws.exists():
            shutil.rmtree(ws)
        p1_web = ws / "a2101-paper-trail" / "_output_web"
        p2_web = ws / "b9999-missing" / "_output_web"
        p1_web.mkdir(parents=True, exist_ok=True)
        p2_web.mkdir(parents=True, exist_ok=True)
        try:
            f_same = p1_web / "same.webp"
            f_new = p1_web / "new.webp"
            f_missing = p2_web / "m.webp"
            f_same.write_bytes(b"same-bytes")
            f_new.write_bytes(b"new-bytes")
            f_missing.write_bytes(b"missing-bytes")
            same_md5 = compute_md5(f_same)

            created: list[str] = []

            class _UOFilesMock:
                def get(self, fileId: str, **kwargs: Any) -> _MockDriveRequest:
                    return _MockDriveRequest({"name": fileId, "capabilities": {"canAddChildren": True}})

                def list(self, q: str, **kwargs: Any) -> _MockDriveRequest:
                    parent = q.split("'")[1]
                    if parent == "ROOTFOLDERID123":
                        return _MockDriveRequest(
                            {"files": [{"id": "REMOTE_A2101", "name": "a2101-paper-trail", "mimeType": DRIVE_FOLDER_MIME}]}
                        )
                    if parent == "REMOTE_A2101":
                        return _MockDriveRequest(
                            {"files": [{"id": "REMOTE_OUT_WEB", "name": "_output_web", "mimeType": DRIVE_FOLDER_MIME}]}
                        )
                    if parent == "REMOTE_OUT_WEB":
                        return _MockDriveRequest(
                            {"files": [{"id": "SAME_ID", "name": "same.webp", "mimeType": "image/webp", "md5Checksum": same_md5}]}
                        )
                    return _MockDriveRequest({"files": []})

                def create(self, body: dict[str, Any], **kwargs: Any) -> _MockDriveRequest:
                    created.append(str(body.get("name")))
                    return _MockDriveRequest({"id": "NEW_ID"})

                def update(self, fileId: str, **kwargs: Any) -> _MockDriveRequest:
                    return _MockDriveRequest({"id": fileId})

            class _UOServiceMock:
                def __init__(self) -> None:
                    self._files = _UOFilesMock()

                def files(self) -> _UOFilesMock:
                    return self._files

            handler = GoogleDriveHandler(service=_UOServiceMock())
            # Dry-run processes only the 1st folder (a2101-paper-trail)
            res_dry = handler.upload_local_outputs_only(
                local_root=ws,
                drive_url_or_id="https://drive.google.com/drive/folders/ROOTFOLDERID123",
                dry_run=True,
                dry_run_limit=1,
            )
            self.assertEqual(res_dry["total_folders"], 1)
            self.assertEqual(res_dry["matched_folders"], 1)
            self.assertEqual(res_dry["uploaded_files"], 1)
            self.assertEqual(res_dry["skipped_md5"], 1)
            self.assertEqual(created, ["new.webp"])

            # Full run sees both folders, skips a2101/same, uploads a2101/new, marks b9999 unmatched
            created.clear()
            res_full = handler.upload_local_outputs_only(
                local_root=ws,
                drive_url_or_id="ROOTFOLDERID123",
                dry_run=False,
            )
            self.assertEqual(res_full["total_folders"], 2)
            self.assertEqual(res_full["matched_folders"], 1)
            self.assertEqual(res_full["unmatched_folders"], ["b9999-missing"])
            self.assertEqual(res_full["errors"], 0)
        finally:
            shutil.rmtree(ws, ignore_errors=True)

    def test_upload_format_smart_sync_and_csv_report(self) -> None:
        from unittest.mock import patch
        from main import run_upload_only

        ws = PROJECT_ROOT / "test_workspace_upfmt"
        if ws.exists():
            shutil.rmtree(ws)
        p1 = ws / "a2101-paper-trail"
        p1_social = p1 / "_output_social"
        p1_web = p1 / "_output_web"
        p1_social.mkdir(parents=True, exist_ok=True)
        p1_web.mkdir(parents=True, exist_ok=True)
        try:
            # 3 file cho cả JPG và WebP:
            # - same: trùng tên & khớp MD5 -> Skip
            # - changed: trùng tên & khác MD5 -> files().update() (KHÔNG create trùng)
            # - fresh: chưa có -> files().create()
            for d, ext in [(p1_social, ".jpg"), (p1_web, ".webp")]:
                (d / f"same{ext}").write_bytes(b"same-content")
                (d / f"changed{ext}").write_bytes(b"new-remade-content")
                (d / f"fresh{ext}").write_bytes(b"brand-new-content")
            same_md5 = compute_md5(p1_social / "same.jpg")

            # Test helper format_upload_status
            self.assertEqual(format_upload_status({"jpg": "created"}), "Uploaded: JPG")
            self.assertEqual(format_upload_status({"webp": "updated"}), "Uploaded: WebP")
            self.assertEqual(format_upload_status({"jpg": "created", "webp": "updated"}), "Uploaded: Both")
            self.assertEqual(format_upload_status({"jpg": "skipped_md5", "webp": "skipped_md5"}), "Skipped (Same MD5)")
            self.assertEqual(format_upload_status({"jpg": "created", "webp": "error"}), "Upload Error")

            def _run_mocked_format(fmt: str, root_dir: Path, has_web: bool = True, has_social: bool = True) -> dict[str, Any]:
                events: dict[str, list[str]] = {"created_folders": [], "created_files": [], "updated_ids": []}
                tree: dict[str, list[dict[str, Any]]] = {
                    "ROOTFOLDERID123": [{"id": "REMOTE_P1", "name": "a2101-paper-trail", "mimeType": DRIVE_FOLDER_MIME}],
                    "REMOTE_P1": [],
                }
                if has_social:
                    tree["REMOTE_P1"].append({"id": "R_SOC", "name": "_output_social", "mimeType": DRIVE_FOLDER_MIME})
                    tree["R_SOC"] = [
                        {"id": "SOC_SAME", "name": "same.jpg", "mimeType": "image/jpeg", "md5Checksum": same_md5},
                        {"id": "SOC_CHG", "name": "changed.jpg", "mimeType": "image/jpeg", "md5Checksum": "0000oldmd5"},
                    ]
                if has_web:
                    tree["REMOTE_P1"].append({"id": "R_WEB", "name": "_output_web", "mimeType": DRIVE_FOLDER_MIME})
                    tree["R_WEB"] = [
                        {"id": "WEB_SAME", "name": "same.webp", "mimeType": "image/webp", "md5Checksum": same_md5},
                        {"id": "WEB_CHG", "name": "changed.webp", "mimeType": "image/webp", "md5Checksum": "0000oldmd5"},
                    ]

                class _SmartFilesMock:
                    def get(self, fileId: str, **kwargs: Any) -> _MockDriveRequest:
                        return _MockDriveRequest({"name": fileId, "capabilities": {"canAddChildren": True}})

                    def list(self, q: str, **kwargs: Any) -> _MockDriveRequest:
                        parent = q.split("'")[1]
                        return _MockDriveRequest({"files": list(tree.get(parent, []))})

                    def create(self, body: dict[str, Any], **kwargs: Any) -> _MockDriveRequest:
                        name = str(body.get("name"))
                        if body.get("mimeType") == DRIVE_FOLDER_MIME:
                            events["created_folders"].append(name)
                            fid = f"NEW_DIR_{name}"
                            tree[fid] = []
                            return _MockDriveRequest({"id": fid})
                        events["created_files"].append(name)
                        return _MockDriveRequest({"id": f"NEW_{name}"})

                    def update(self, fileId: str, **kwargs: Any) -> _MockDriveRequest:
                        events["updated_ids"].append(fileId)
                        return _MockDriveRequest({"id": fileId})

                class _SmartServiceMock:
                    def __init__(self) -> None:
                        self._f = _SmartFilesMock()

                    def files(self) -> _SmartFilesMock:
                        return self._f

                report_p = ws / f"report_{fmt}_{int(has_web)}_{int(has_social)}.csv"
                cfg = load_config(PROJECT_ROOT / "config.yaml")
                cfg["drive"]["upload_format"] = fmt
                cfg["execution"]["report_path"] = str(report_p)

                with patch.object(GoogleDriveHandler, "authenticate", return_value=_SmartServiceMock()):
                    res = run_upload_only(
                        config=cfg,
                        local_dir=root_dir,
                        drive_url="https://drive.google.com/drive/folders/ROOTFOLDERID123",
                    )
                res["events"] = events
                res["report_file"] = report_p
                return res

            # 1. upload_format = "jpg": chỉ _output_social, ghi đè SOC_CHG, tạo fresh.jpg, bỏ qua same.jpg
            r_jpg = _run_mocked_format("jpg", ws)
            self.assertEqual(r_jpg["errors"], 0)
            self.assertEqual(r_jpg["events"]["created_files"], ["fresh.jpg"])
            self.assertEqual(r_jpg["events"]["updated_ids"], ["SOC_CHG"])
            self.assertEqual(r_jpg["skipped_md5"], 1)
            with open(r_jpg["report_file"], "r", encoding="utf-8-sig", newline="") as fh:
                rows_jpg = {r["output_basename"]: r["upload_status"] for r in csv.DictReader(fh)}
            self.assertEqual(rows_jpg["fresh"], "Uploaded: JPG")
            self.assertEqual(rows_jpg["changed"], "Uploaded: JPG")
            self.assertEqual(rows_jpg["same"], "Skipped (Same MD5)")

            # 2. upload_format = "webp": chỉ _output_web, ghi đè WEB_CHG, tạo fresh.webp, bỏ qua same.webp
            r_webp = _run_mocked_format("webp", ws)
            self.assertEqual(r_webp["errors"], 0)
            self.assertEqual(r_webp["events"]["created_files"], ["fresh.webp"])
            self.assertEqual(r_webp["events"]["updated_ids"], ["WEB_CHG"])
            self.assertEqual(r_webp["skipped_md5"], 1)
            with open(r_webp["report_file"], "r", encoding="utf-8-sig", newline="") as fh:
                rows_webp = {r["output_basename"]: r["upload_status"] for r in csv.DictReader(fh)}
            self.assertEqual(rows_webp["fresh"], "Uploaded: WebP")
            self.assertEqual(rows_webp["changed"], "Uploaded: WebP")
            self.assertEqual(rows_webp["same"], "Skipped (Same MD5)")

            # 3. upload_format = "both": cả 2 thư mục, không tạo trùng file changed
            r_both = _run_mocked_format("both", ws)
            self.assertEqual(r_both["errors"], 0)
            self.assertEqual(sorted(r_both["events"]["created_files"]), ["fresh.jpg", "fresh.webp"])
            self.assertEqual(sorted(r_both["events"]["updated_ids"]), ["SOC_CHG", "WEB_CHG"])
            self.assertEqual(r_both["skipped_md5"], 2)
            with open(r_both["report_file"], "r", encoding="utf-8-sig", newline="") as fh:
                rows_both = {r["output_basename"]: r["upload_status"] for r in csv.DictReader(fh)}
            self.assertEqual(rows_both["fresh"], "Uploaded: Both")
            self.assertEqual(rows_both["changed"], "Uploaded: Both")
            self.assertEqual(rows_both["same"], "Skipped (Same MD5)")

            # 4. Lệch định dạng an toàn: local chỉ có _output_social, chọn upload_format="webp"
            jpg_only_root = ws / "jpg_only_local"
            (jpg_only_root / "a2101-paper-trail" / "_output_social").mkdir(parents=True, exist_ok=True)
            (jpg_only_root / "a2101-paper-trail" / "_output_social" / "only.jpg").write_bytes(b"jpg-bytes")
            r_mismatch = _run_mocked_format("webp", jpg_only_root, has_web=False, has_social=True)
            self.assertEqual(r_mismatch["errors"], 0)
            self.assertEqual(r_mismatch["total_files"], 0)
            self.assertTrue(len(r_mismatch["warnings"]) >= 1)
            self.assertEqual(r_mismatch["events"]["created_folders"], [])
        finally:
            shutil.rmtree(ws, ignore_errors=True)


class TestEndToEndSimulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ws = PROJECT_ROOT / "test_workspace"
        if cls.ws.exists():
            shutil.rmtree(cls.ws)

        cls.mock_root = cls.ws / "mock_drive"
        cls.report_path = cls.ws / "processing_report.csv"

        # Product 1: a2101-paper-trail
        p1_raw = cls.mock_root / "a2101-paper-trail" / "_raw_original"
        p1_raw.mkdir(parents=True, exist_ok=True)
        hero_path = p1_raw / "a2101-01-hero-raw.jpg"
        _draw_jar_on_gray_bg(hero_path, (1400, 1200))
        # File trùng lặp hoàn toàn MD5 (đặt tên sắp xếp sau file gốc)
        shutil.copy2(hero_path, p1_raw / "a2101-01-hero-zdup-raw.jpg")
        # Ảnh chạm cạnh dưới & phải
        _draw_hand_touching_edges(p1_raw / "a2101-02-hand-swatch-raw.png", (1200, 1200))
        # Ảnh nhỏ đã có nền trắng tinh #FFFFFF
        _draw_small_bottle_pure_white(p1_raw / "a2101-03-small-whitebg-raw.webp", (480, 480))
        # File text phải được bỏ qua
        (p1_raw / "expected_files.txt").write_text("a2101-01-hero-raw.jpg\n", encoding="utf-8")

        # Product 2: b3205-velvet-rose
        p2_raw = cls.mock_root / "b3205-velvet-rose" / "_raw_original"
        p2_raw.mkdir(parents=True, exist_ok=True)
        _draw_jar_on_gray_bg(p2_raw / "b3205-01-jar-raw.jpg", (1500, 1500))

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.ws.exists():
            shutil.rmtree(cls.ws, ignore_errors=True)

    def _make_cfg(self, dry_run: bool, resume: bool = True) -> dict[str, Any]:
        cfg = load_config(PROJECT_ROOT / "config.yaml")
        cfg["input"]["mode"] = "local"
        cfg["input"]["local_root"] = str(self.mock_root)
        # Dùng model nhẹ isnet-general-use cho bài test nhanh trên CPU
        cfg["background_removal"]["primary_model"] = "isnet-general-use"
        cfg["background_removal"]["hero_model"] = "isnet-general-use"
        cfg["upscale_sharpen"]["enable_ai_upscale"] = False
        cfg["execution"]["dry_run"] = dry_run
        cfg["execution"]["dry_run_folder_limit"] = 1
        cfg["execution"]["resume"] = resume
        cfg["execution"]["report_path"] = str(self.report_path)
        return cfg

    def test_dry_run_and_resume_pipeline(self) -> None:
        # Verify scanner ignores expected_files.txt and finds 2 folders
        scanner = LocalScanner()
        all_batches = scanner.scan(self.mock_root, dry_run=False)
        self.assertEqual(len(all_batches), 2)
        self.assertEqual(all_batches[0].skipped_non_images, ["expected_files.txt"])

        # Pass 1: Dry-run (only first folder a2101-paper-trail)
        processor1 = BatchProcessor(self._make_cfg(dry_run=True, resume=True))
        summary1 = processor1.run()
        self.assertEqual(summary1.total_folders, 1)
        self.assertEqual(summary1.errors, 0)
        self.assertEqual(summary1.skipped_duplicate, 1)
        self.assertEqual(summary1.success, 3)

        p1_dir = self.mock_root / "a2101-paper-trail"
        p1_web = p1_dir / "_output_web"
        p1_social = p1_dir / "_output_social"
        p2_web = self.mock_root / "b3205-velvet-rose" / "_output_web"
        self.assertTrue(p1_web.exists())
        self.assertTrue(p1_social.exists())
        self.assertFalse(p2_web.exists(), "Dry-run không được xử lý folder thứ 2!")

        # Check naming (-raw stripped) and image specs
        for base in ["a2101-01-hero", "a2101-02-hand-swatch", "a2101-03-small-whitebg"]:
            wp = p1_web / f"{base}.webp"
            jp = p1_social / f"{base}.jpg"
            self.assertTrue(wp.exists(), f"Thiếu {wp}")
            self.assertTrue(jp.exists(), f"Thiếu {jp}")
            self.assertLess(wp.stat().st_size, 150 * 1024, f"WebP > 150KB: {wp}")

            with Image.open(wp) as wi:
                self.assertEqual(wi.size, (1080, 1080))
                self.assertIn("icc_profile", wi.info)
            with Image.open(jp) as ji:
                self.assertEqual(ji.size, (1080, 1080))
                self.assertIn("icc_profile", ji.info)

        # Verify pure white background image skipped BG removal and upscaled
        rows_pass1 = {r["output_basename"]: r for r in summary1.rows}
        self.assertEqual(rows_pass1["a2101-03-small-whitebg"]["bg_removed"], "No (Pure White)")
        self.assertTrue(rows_pass1["a2101-03-small-whitebg"]["upscaled"].startswith("Yes"))
        self.assertTrue(rows_pass1["a2101-01-hero"]["bg_removed"].startswith("Yes (isnet-general-use"))
        self.assertEqual(rows_pass1["a2101-01-hero"]["placement_mode"], "centered_padded")
        self.assertEqual(rows_pass1["a2101-02-hand-swatch"]["placement_mode"], "anchored (bottom,right)")

        # Verify JPG chroma subsampling=0 (4:4:4)
        from PIL import JpegImagePlugin

        with Image.open(p1_social / "a2101-01-hero.jpg") as ji:
            self.assertEqual(JpegImagePlugin.get_sampling(ji), 0)

        # Verify anchored hand image touches BOTH bottom and right edges
        with Image.open(p1_web / "a2101-02-hand-swatch.webp") as hand_img:
            hand_arr = np.array(hand_img.convert("RGB"))
            bottom_non_white = np.mean(np.any(hand_arr[-4:, :] < 245, axis=-1))
            right_non_white = np.mean(np.any(hand_arr[:, -4:] < 245, axis=-1))
            self.assertTrue(
                bottom_non_white > 0.10 and right_non_white > 0.10,
                f"Ảnh chạm cạnh chưa neo sát cả đáy & phải (bottom={bottom_non_white:.3f}, right={right_non_white:.3f})",
            )

        # Verify standalone hero has pure white corners
        with Image.open(p1_web / "a2101-01-hero.webp") as hero_img:
            hero_arr = np.array(hero_img.convert("RGB"))
            for corner in [
                hero_arr[:15, :15],
                hero_arr[:15, -15:],
                hero_arr[-15:, :15],
                hero_arr[-15:, -15:],
            ]:
                self.assertGreaterEqual(float(np.mean(corner)), 252.0)

        # Pass 2: Full run with Resume -> skips p1 already exported, processes p2
        processor2 = BatchProcessor(self._make_cfg(dry_run=False, resume=True))
        summary2 = processor2.run()
        self.assertEqual(summary2.total_folders, 2)
        self.assertEqual(summary2.errors, 0)
        self.assertEqual(summary2.skipped_resume, 3)
        self.assertEqual(summary2.skipped_duplicate, 1)
        self.assertEqual(summary2.success, 1)
        self.assertTrue((p2_web / "b3205-01-jar.webp").exists())

        # Verify processing_report.csv format & contents
        self.assertTrue(self.report_path.exists())
        with open(self.report_path, "r", encoding="utf-8-sig", newline="") as fh:
            csv_rows = list(csv.DictReader(fh))
        statuses = {r["status"] for r in csv_rows}
        self.assertIn("Success", statuses)
        self.assertIn("Skipped", statuses)
        self.assertTrue(any("duplicate_md5_of" in r["notes"] for r in csv_rows))
        self.assertTrue(any("resume_already_exported" in r["notes"] for r in csv_rows))


if __name__ == "__main__":
    unittest.main(verbosity=2)
