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

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from drive_handler import (
    DRIVE_FOLDER_MIME,
    GoogleDriveHandler,
    LocalScanner,
    deduplicate_folder_images,
    extract_drive_folder_id,
    image_priority_sort_key,
    is_supported_image,
)
from image_processor import (
    BackgroundRemover,
    apply_interior_unsharp_mask,
    classify_background_branch,
    clean_output_basename,
    guided_filter_alpha,
    is_pure_white_background,
    refine_gray_halo_rim,
    resize_rgba_premultiplied,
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
        # 1. Nhánh 1 — true_dark_bg: nền đen thực sự (V ~ 10–40) ở >=3/4 góc & viền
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

        # 2. Nhánh 2 — light_gray_studio:
        # 4/4 góc nền xám sáng studio
        gray4 = np.full((300, 300, 3), 230, dtype=np.uint8)
        branch, corners, _ = classify_background_branch(gray4)
        self.assertEqual(branch, "light_gray_studio")
        self.assertEqual(len(corners), 4)

        # 3/4 góc xám sáng, 1 góc dưới phải là cổ tay (giống a2101-03-spec-raw.jpg)
        gray3 = np.full((300, 300, 3), 230, dtype=np.uint8)
        gray3[-60:, -60:] = [166, 130, 108]
        branch3, corners3, _ = classify_background_branch(gray3)
        self.assertEqual(branch3, "light_gray_studio")
        self.assertEqual(corners3, [0, 1, 2])

        # Nền xám trung bình (V ~ 155–165) có bàn tay chạm đáy che 2 góc dưới -> ưu tiên 2 góc trên
        med_gray = np.full((300, 300, 3), 160, dtype=np.uint8)
        med_gray[220:, :] = [195, 145, 115]
        branch_mg, corners_mg, _ = classify_background_branch(med_gray)
        self.assertEqual(branch_mg, "light_gray_studio")
        self.assertEqual(corners_mg, [0, 1])

        # Ảnh nền xám có badge đỏ ở góc TL (kiểu dv030v2-04-application-raw.webp)
        badge_gray = np.full((300, 300, 3), 224, dtype=np.uint8)
        badge_gray[:35, :35] = [210, 35, 35]
        branch_bg, corners_bg, _ = classify_background_branch(badge_gray)
        self.assertEqual(branch_bg, "light_gray_studio")
        self.assertGreaterEqual(len(corners_bg), 2)

        # 3. Nhánh 3 — other_complex: nền màu bão hòa cao KHÔNG được vào true_dark_bg
        pink_bg = np.full((300, 300, 3), [230, 150, 170], dtype=np.uint8)
        branch_p, corners_p, _ = classify_background_branch(pink_bg)
        self.assertEqual(branch_p, "other_complex")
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

            # Ảnh nền màu bão hòa (other_complex) KHÔNG ĐƯỢC bỏ qua tách nền dù keep_dark_background=True
            pink_path = ws / "pink-bg-raw.png"
            pink = Image.new("RGB", (400, 400), (230, 150, 170))
            ImageDraw.Draw(pink).rectangle([120, 120, 280, 280], fill=(255, 255, 255))
            pink.save(pink_path, format="PNG")
            called = {"flag": False}

            def _mock_remove_with_branch(pil_rgb: Image.Image, branch: str, qualifying_corners: list[int], bg_lab: np.ndarray):
                called["flag"] = True
                self.assertEqual(branch, "other_complex")
                rgba = pil_rgb.convert("RGBA")
                a = np.zeros((pil_rgb.height, pil_rgb.width), dtype=np.uint8)
                a[120:280, 120:280] = 255
                rgba.putalpha(Image.fromarray(a, mode="L"))
                return rgba, "mock_model", ["branch:C_other_complex"], []

            pipe.bg_remover.remove_with_branch = _mock_remove_with_branch  # type: ignore[method-assign]
            res_pink = pipe.process_image(pink_path, ws, pink_path.name)
            self.assertTrue(called["flag"], "Nhánh other_complex phải chạy tách nền, không được skip!")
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
        rem._run_product_mask = lambda rgb: (good_mask.copy(), "mock_prod", [])  # type: ignore[method-assign]
        _, label_ok, notes_ok, _ = rem.remove_with_branch(hand_img, "light_gray_studio", [0, 1, 2, 3], bg_lab)
        self.assertEqual(label_ok, "mock_prod")
        self.assertEqual(human_called["count"], 0)
        self.assertTrue(any("hand_ok_skip_rescue" in n for n in notes_ok))

        # Case B — model chính xóa mất tay (< 75% da) -> KÍCH HOẠT cứu hộ đã co 2px
        bad_mask = np.zeros((120, 120), dtype=np.uint8)
        bad_mask[32:40, 50:70] = 255
        rem._run_product_mask = lambda rgb: (bad_mask.copy(), "mock_prod", [])  # type: ignore[method-assign]
        out_res, _, notes_res, _ = rem.remove_with_branch(hand_img, "light_gray_studio", [0, 1, 2, 3], bg_lab)
        self.assertGreaterEqual(human_called["count"], 1)
        self.assertTrue(any("hand_rescue_triggered" in n for n in notes_res))
        self.assertTrue(any("skin_tone_protected_no_dilate" in n for n in notes_res))
        out_a = np.array(out_res.getchannel("A"))
        self.assertGreater(int(out_a[60, 60]), 180, "Vùng giữa bàn tay phải được cứu hộ!")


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
