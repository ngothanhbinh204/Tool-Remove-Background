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
    is_supported_image,
)
from image_processor import (
    clean_output_basename,
    is_pure_white_background,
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
    # Nền xám gradient studio
    y_grad = np.linspace(185, 220, h, dtype=np.uint8)[:, None]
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
        self.assertEqual(rows_pass1["a2101-01-hero"]["bg_removed"], "Yes (isnet-general-use)")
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
