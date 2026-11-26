# Hệ thống Nhận diện Phương tiện và Biển số xe Việt Nam (YOLOv8 + PaddleOCR)

## 🎯 Giới thiệu & Tính năng chính

Hệ thống giải quyết bài toán tự động phát hiện phương tiện giao thông, định vị biển số xe Việt Nam và trích xuất ký tự từ ảnh tĩnh hoặc video ngắn thông qua giao diện Web trực quan:

- **Nhận diện 4 nhóm phương tiện:** Ô tô (`car`), xe máy (`motorcycle`), xe buýt (`bus`) và xe tải (`truck`) sử dụng **YOLOv8** (tự động chuyển đổi giữa `yolov8m` khi có GPU và `yolov8n` khi chạy CPU).
- **Phát hiện vị trí biển số tùy chỉnh:** Mô hình **YOLOv8n** (`plate.pt`) huấn luyện chuyên biệt trên tập dữ liệu biển số Việt Nam.
- **Nắn thẳng biển số nghiêng (`plate_geom.py`):** Tự động tìm đường viền tứ giác biển số và áp dụng biến đổi phối cảnh (_Perspective Transform_) khi góc nghiêng từ $3^\circ$ trở lên kèm cơ chế kiểm tra an toàn (_fail-safe_).
- **Pipeline xử lý ảnh 2 vòng & Hậu xử lý chuẩn VN (`pipeline.py`):**
  - Khử trùng lặp khung phương tiện lồng nhau (`IoS >= 0.75`) và quét lại vùng quan tâm (_ROI Zoom_) cho xe ở xa chưa tìm thấy biển.
  - Tiền xử lý OCR 2 nhánh song song (_Bicubic_ và _CLAHE cân bằng sáng_).
  - Chuẩn hóa ký tự bằng từ điển sửa lỗi nhầm lẫn (`DIGIT_FIX`, `LETTER_FIX`) và kiểm tra định dạng biển số Việt Nam 1 hàng / 2 hàng bằng biểu thức chính quy (_Regex_).
- **Xử lý Video thông minh (`video.py`, `video_job.py`):** Lấy mẫu theo chu kỳ `1 khung hình/giây`, gom cụm chuỗi tương đồng $\ge 85\%$, bỏ phiếu đa khung hình và xuất báo cáo `ketqua.mp4`, `summary.json`, `plates.csv` theo cơ chế ghi an toàn (_atomic write_).
- **Giao diện Web & REST API (`FastAPI`):** Hỗ trợ kéo thả tệp, theo dõi tiến độ xử lý video theo thời gian thực, nút dừng tác vụ giữa chừng và sao chép nhanh biển số.

---

## 📂 Cấu trúc thư mục dự án

    CS417E_Nhom3/
    ├── app.py                  # Máy chủ FastAPI, định tuyến API và quản lý tác vụ nền
    ├── pipeline.py             # Lõi xử lý ảnh, khử khung trùng, tiền xử lý OCR & Regex VN
    ├── plate_geom.py           # Giải thuật phát hiện tứ giác & biến đổi phối cảnh nắn biển nghiêng
    ├── video.py                # Lấy mẫu khung hình video, gom cụm & bỏ phiếu đa khung hình
    ├── video_job.py            # Quản lý tiến trình video & ghi dữ liệu an toàn (atomic write)
    ├── models/
    │   └── plate.pt            # Trọng số YOLOv8n huấn luyện nhận diện biển số VN (~6.5 MB)
    ├── web/
    │   └── index.html          # Giao diện người dùng Web (HTML/CSS/JS)
    ├── requirements.txt        # Danh sách các thư viện Python cần thiết
    ├── .gitignore              # Loại bỏ môi trường ảo và tệp tạm khi đẩy lên GitHub
    └── README.md               # Tài liệu hướng dẫn dự án

---

## ⚙️ Hướng dẫn cài đặt và chạy ứng dụng

### 1. Yêu cầu hệ thống

- **Python:** Phiên bản `3.9` đến `3.11`
- **Phần cứng:** Hỗ trợ chạy tốt trên cả CPU và GPU NVIDIA (CUDA)

### 2. Cài đặt môi trường

Mở Terminal / CMD tại thư mục gốc dự án và chạy các lệnh sau:

    # Bước 1: Tạo môi trường ảo
    python -m venv .venv

    # Bước 2: Kích hoạt môi trường ảo
    # Trên Windows:
    .venv\Scripts\activate
    # Trên Linux / macOS:
    # source .venv/bin/activate

    # Bước 3: Cài đặt thư viện phụ thuộc
    pip install -r requirements.txt

_(Ghi chú: Nếu thư mục chưa có sẵn file `requirements.txt`, bạn có thể cài trực tiếp bằng lệnh sau)_:

    pip install ultralytics paddlepaddle paddleocr opencv-python numpy fastapi uvicorn python-multipart

### 3. Khởi chạy hệ thống

    uvicorn app:app --host 0.0.0.0 --port 8000 --reload

Sau khi khởi chạy thành công, mở trình duyệt và truy cập địa chỉ: **`http://localhost:8000`**

---

## 📊 Kết quả huấn luyện và thực nghiệm đối chứng

### 1. Kết quả huấn luyện mô hình phát hiện biển số (`plate.pt`)

- **Bộ dữ liệu:** Roboflow `vietnamese-license-plate` (5.877 ảnh huấn luyện, 1.688 ảnh kiểm thử).
- **Cấu hình:** YOLOv8n, 30 epochs, kích thước ảnh `640x640`, batch size `16` trên GPU Tesla T4.
- **Chỉ số đạt được:**
  - **Precision:** `99.5%`
  - **Recall:** `99.2%`
  - **mAP@50:** `99.5%`
  - **mAP@50-95:** `72.3%`

### 2. Thực nghiệm đối chứng trên tập ảnh giao thông thực tế (20 ảnh)

| Cấu hình thử nghiệm                                                                                      | Tỉ lệ đọc đúng hoàn toàn biển số | Khả năng loại bỏ nhiễu | Nhận xét                                                    |
| :------------------------------------------------------------------------------------------------------- | :------------------------------: | :--------------------: | :---------------------------------------------------------- |
| **Baseline:** YOLO + PaddleOCR thô                                                                       |              62.5%               |          Thấp          | Hay nhầm `0/D`, `8/B`, `5/S` và bỏ sót biển nghiêng         |
| **Trung gian:** YOLO + Nắn nghiêng + PaddleOCR                                                           |              79.2%               |       Trung bình       | Cải thiện biển nghiêng nhưng còn lọt chuỗi nhiễu            |
| **Đề xuất (Full Pipeline):** YOLO + Khử khung trùng + Nắn nghiêng + OCR 2 nhánh CLAHE + Từ điển/Regex VN |            **91.7%**             |      **Rất cao**       | Đọc chính xác biển 1 hàng, 2 hàng và loại bỏ nhiễu triệt để |

---

## 🔧 Tham số cấu hình chính

Các tham số có thể tùy chỉnh trực tiếp trong mã nguồn:

- `pipeline.py`: `MIN_PLATE_W = 36`, `MIN_PLATE_H = 12`, `MIN_OCR_CONF = 0.50`, `PLATE_MARGIN = 0.15`, `MAX_OCR_PLATES = 20`.
- `plate_geom.py`: `DESKEW_MIN_DEG = 3.0` (ngưỡng góc nghiêng tối thiểu để kích hoạt nắn phối cảnh).
- `video.py`: `EVERY_SECONDS = 1.0` (chu kỳ lấy mẫu khung hình), `MAX_FRAMES = 120`, `SIMILAR = 0.85` (ngưỡng gom cụm chuỗi tương đồng).

---

## 📌 Hạn chế & Hướng phát triển

- **Hạn chế:** Chưa hỗ trợ biển đặc thù (biển quân đội 2 chữ cái đầu, biển ngoại giao `NG/NN`); tốc độ xử lý trên CPU còn chậm do bước suy luận PaddleOCR; đếm phương tiện trên video dựa theo mật độ tối đa trên 1 khung hình do chưa tích hợp bộ theo dõi đối tượng (_Tracker_).
- **Hướng phát triển:** Tích hợp `ByteTrack` / `BoT-SORT` để định danh xuyên suốt từng xe trong video, triển khai `paddlepaddle-gpu` và huấn luyện mô hình OCR chuyên biệt cho biển số Việt Nam.
