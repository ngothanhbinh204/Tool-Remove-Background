# Nail & Cosmetic Product Image Pipeline

Bộ công cụ Python tự động xử lý hàng loạt ảnh sản phẩm mỹ phẩm/nail từ **Google Drive** (qua Google Drive API v3 OAuth2) hoặc **thư mục Local** (Google Drive for Desktop).

## 1. Cấu trúc project

```text
tool-remake-image/
├── main.py                  # CLI & Bộ điều phối batch processing + Resume + CSV report
├── app.py                   # Giao diện Web UI đơn giản bằng Streamlit
├── drive_handler.py         # Quét Local đệ quy & kết nối Google Drive API v3 (OAuth2)
├── image_processor.py       # Pipeline CV: kiểm tra nền trắng, BiRefNet, alpha matting, smart placement, upscale, export
├── config.yaml              # Toàn bộ cấu hình model, padding, kích thước, chất lượng xuất file
├── requirements.txt         # Danh sách thư viện Python
├── tests/
│   └── test_simulation.py   # Kiểm thử đơn vị & giả lập end-to-end
└── README.md                # Tài liệu hướng dẫn cài đặt & vận hành
```

Cấu trúc dữ liệu đầu vào và đầu ra:

```text
[Thư mục cha]/
├── a2101-paper-trail/
│   ├── _raw_original/
│   │   ├── a2101-01-hero-raw.jpg
│   │   ├── a2101-02-hand-swatch-raw.png
│   │   └── expected_files.txt        # Tự động bỏ qua
│   ├── _output_web/                  # Tự động tạo (không ghi đè file gốc)
│   │   ├── a2101-01-hero.webp        # 1080x1080px, Q=88 (tự tối ưu <= 150KB), sRGB
│   │   └── a2101-02-hand-swatch.webp
│   └── _output_social/               # Tự động tạo
│       ├── a2101-01-hero.jpg         # 1080x1080px, Q=95, subsampling=0, sRGB
│       └── a2101-02-hand-swatch.jpg
└── b3205-velvet-rose/
    └── _raw_original/
        └── ...
```

---

## 2. Cài đặt môi trường Python (từng bước)

Yêu cầu: **Python 3.10 – 3.13 (64-bit)**.

### Trên Windows (PowerShell)

```powershell
# 1. Di chuyển vào thư mục dự án
cd d:\Tools\tool-remake-image

# 2. Tạo môi trường ảo (virtual environment)
python -m venv .venv

# 3. Kích hoạt môi trường ảo
.\.venv\Scripts\Activate.ps1

# 4. Nâng cấp pip và cài toàn bộ thư viện
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Trên macOS / Linux

```bash
cd tool-remake-image
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Tùy chọn tăng tốc GPU NVIDIA (nếu có CUDA)

```powershell
pip uninstall -y onnxruntime
pip install onnxruntime-gpu>=1.19.0
```

> **Lưu ý:** Khi chạy lần đầu, `rembg` sẽ tự động tải file model ONNX (`birefnet-general` ~970MB hoặc `isnet-general-use` ~170MB) về thư mục cache `~/.rembg/models/` (trên Windows: `C:\Users\<tên-user>\.rembg\models\`). Nếu máy không có GPU và muốn chạy nhanh, hãy dùng `--no-ai-upscale` và có thể chọn `--model isnet-general-use` hoặc `birefnet-general-lite`.

---

## 3. Hướng dẫn lấy file `credentials.json` cho Google Drive API v3

Cách này giúp bạn quét và tải trực tiếp 80+ thư mục sản phẩm từ Google Drive mà **không bị giới hạn quota/chặn tải như `gdown`**.

1. **Truy cập Google Cloud Console:**
   - Mở https://console.cloud.google.com/ và đăng nhập tài khoản Google có quyền xem thư mục Drive chứa ảnh.
2. **Tạo Project mới:**
   - Nhấn menu chọn project ở góc trên bên trái → **New Project** → đặt tên (ví dụ: `Nail-Image-Pipeline`) → nhấn **Create**.
3. **Bật Google Drive API:**
   - Vào **APIs & Services** → **Library** → tìm **`Google Drive API`** → nhấn **Enable**.
4. **Cấu hình OAuth Consent Screen:**
   - Vào **APIs & Services** → **OAuth consent screen** (hoặc **Google Auth Platform**).
   - Chọn **External** → điền:
     - *App name*: `Nail Image Pipeline`
     - *User support email*: email của bạn
     - *Developer contact email*: email của bạn
   - Nhấn **Save and Continue** qua các bước Scopes (không cần thêm scope nhạy cảm ở bước này, hoặc thêm `.../auth/drive.readonly`).
   - Tại mục **Test users** (hoặc **Audience → Test users**) → nhấn **Add Users** → thêm đúng email Google của bạn → **Save**.
5. **Tạo OAuth Client ID (Desktop App):**
   - Vào **APIs & Services** → **Credentials** → **+ Create Credentials** → **OAuth client ID**.
   - *Application type*: chọn **Desktop app**.
   - *Name*: `Local Python Client` → nhấn **Create**.
6. **Tải và đặt file `credentials.json`:**
   - Nhấn nút **Download JSON** ở hộp thoại hiện ra.
   - Đổi tên file tải về thành **`credentials.json`** và đặt ngay trong thư mục gốc `d:\Tools\tool-remake-image\` (cùng cấp với `main.py`).
7. **Đăng nhập lần đầu:**
   - Khi chạy `--mode drive` lần đầu tiên, trình duyệt sẽ tự động mở để bạn chọn tài khoản Google và bấm **Allow**.
   - Sau khi xác thực thành công, tool tự lưu file **`token.json`** để các lần chạy sau không cần đăng nhập lại.
   - **Bảo mật:** Không chia sẻ hoặc commit `credentials.json` và `token.json` lên Git (đã được thêm sẵn trong `.gitignore`).

> **Nếu muốn upload ngược `_output_web/` và `_output_social/` lên Google Drive:**
> Đổi `drive.scopes` trong `config.yaml` thành `["https://www.googleapis.com/auth/drive"]`, bật `drive.upload_outputs: true`, và xóa `token.json` cũ để xác thực lại quyền ghi.

---

## 4. Cách sử dụng

### Cách A: Giao diện Web UI (Streamlit) — Khuyên dùng

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Trình duyệt sẽ mở giao diện trực quan với các tính năng:
- Chọn nguồn dữ liệu (**Local** hoặc **Google Drive URL**).
- Chỉnh kích thước đầu ra (`1080`, `1200`, `1440`), model tách nền (`birefnet-general`, `birefnet-general-lite`, `isnet-general-use`).
- Bật/tắt nhanh **Alpha Matting & Khử viền**, **Soft Contact Shadow**, **AI Upscale**, **Resume**, và **Dry-run / Test 1 folder**.
- Xem trực tiếp ảnh **Trước / Sau (Before/After)** và lọc/tải file `processing_report.csv`.

### Cách B: Dòng lệnh (CLI)

**1. Chạy thử 1 thư mục sản phẩm đầu tiên (Dry-run) từ máy Local:**
```powershell
python main.py --mode local --input "G:\My Drive\Products" --dry-run
```

**2. Chạy hàng loạt toàn bộ thư mục Local (kích thước 1200x1200, tắt AI upscale nếu chỉ có CPU):**
```powershell
python main.py --mode local --input "G:\My Drive\Products" --size 1200 --no-ai-upscale
```

**3. Quét & xử lý trực tiếp từ URL thư mục cha trên Google Drive:**
```powershell
python main.py --mode drive --input "https://drive.google.com/drive/folders/YOUR_FOLDER_ID" --dry-run
```

**4. Chạy lại toàn bộ (bỏ qua Resume):**
```powershell
python main.py --mode local --input "G:\My Drive\Products" --force
```

**5. Đổi model tách nền nhanh hơn trên CPU:**
```powershell
python main.py --mode local --input "G:\My Drive\Products" --model isnet-general-use --no-ai-upscale
```

---

## 5. Giải thích `processing_report.csv`

File báo cáo được xuất với chuẩn `UTF-8 BOM` để mở trực tiếp bằng Excel không lỗi tiếng Việt:

| Cột | Ý nghĩa |
| :--- | :--- |
| `timestamp` | Thời điểm xử lý |
| `product_folder` | Tên thư mục mã sản phẩm (vd: `a2101-paper-trail`) |
| `original_filename` | Tên file gốc trong `_raw_original/` |
| `output_basename` | Tên file sau khi xóa hậu tố `-raw` |
| `original_size` | Kích thước gốc (`WxH`) |
| `status` | `Success` / `Skipped` / `Error` |
| `bg_removed` | `No (Pure White)`, `No (Has Alpha)`, hoặc `Yes (<model>)` |
| `placement_mode` | `centered_padded` (Case 2) hoặc `anchored (bottom,right)` (Case 1) |
| `upscaled` | Có chạy upscale hay không (`No`, `Yes (Real-ESRGAN ONNX)`, `Yes (Lanczos)`) |
| `upscale_factor` | Hệ số phóng đại/thu nhỏ |
| `web_size_kb` | Dung lượng file `_output_web/*.webp` (KB) |
| `social_size_kb` | Dung lượng file `_output_social/*.jpg` (KB) |
| `warnings` | Cảnh báo chủ thể quá nhỏ, phóng to > 2.5x, chạm >= 3 cạnh, v.v. |
| `notes` | Ghi chú kỹ thuật (trùng MD5, resume, fallback model, chất lượng WebP đã hạ...) |

---

## 6. Chạy kiểm thử giả lập (Self-Test)

```powershell
python tests/test_simulation.py
```

Bộ test sẽ tự tạo thư mục giả lập (`a2101-paper-trail`, `b3205-velvet-rose`) gồm hũ mỹ phẩm nền xám, file trùng MD5, bàn tay chạm cạnh nền tối, chai sơn nhỏ nền trắng tinh `#FFFFFF` và `expected_files.txt`; sau đó kiểm tra toàn bộ dry-run, tách nền thực tế, smart placement, upscale, xuất WebP/JPG sRGB, resume và báo cáo CSV.
