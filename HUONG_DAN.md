# Nhận thức môi trường 4D cho xe tự hành – gói demo

Pipeline PySpark hợp nhất LiDAR, radar, camera và HD Map của bộ dữ liệu nuScenes, rồi nhận ra loại vật thể.
Báo cáo và slide nằm trong thư mục `tai_lieu`.

## Cần có trước

| | Phiên bản | Lệnh cài trên Windows (chạy trong PowerShell) |
| --- | --- | --- |
| Java | 17 hoặc 21 | `winget install EclipseAdoptium.Temurin.17.JDK` |
| Python | 3.12 hoặc 3.13 | `winget install Python.Python.3.13` |

Máy nên có 8 GB RAM trở lên và khoảng 6 GB ổ đĩa trống. Không cần GPU. Chỉ cần mạng ở bước cài đặt.

## Chạy demo trên Windows

1. Giải nén vào đường dẫn **ngắn, không dấu, không khoảng trắng**, ví dụ `C:\nuscenes4d`.
2. Nháy đúp `1_cai_dat.bat`. File này tạo môi trường `.venv`, cài thư viện và kiểm tra máy.
3. Nháy đúp `2_chay_demo.bat`. Chạy xong, kết quả tự mở trong trình duyệt (`ket_qua\00_demo.html`).

Trên máy i3-10100F, RAM 16 GB, bước cài đặt mất khoảng 4 phút và demo khoảng 1,5 phút. Nên chạy thử một lần trước buổi trình bày, vì lần đầu thường chậm hơn. Nếu máy không chạy được, mở sẵn kết quả mẫu trong thư mục `ket_qua_mau` bằng trình duyệt. Muốn trình bày từng ô, nháy đúp `mo_jupyter.bat` rồi mở `00_demo.ipynb`.

Demo tính lại từ đầu trên 150 cảnh validation: độ phủ của cảm biến, đồ thị làn đường, bộ theo dõi vật thể và điểm phân loại. Macro-F1 phải ra khoảng **0,888** như trong báo cáo.

Lớp "xe con" trong báo cáo là lớp `car` của nuScenes, gồm cả xe van và SUV.

## Chạy pipeline từ dữ liệu gốc (10 cảnh)

Nháy đúp `3_chay_pipeline_10_canh.bat`. File này chạy lần lượt các notebook Silver, Gold, khảo sát, học máy và radar trên dữ liệu gốc của 10 cảnh, mất khoảng 15 phút (bước Silver dưới 3 phút).
Điểm học máy trên 10 cảnh không có ý nghĩa, bước này chỉ để xem quy trình.

Các bảng kết quả được giữ lại trong `lake/silver_10`, `lake/gold_10`, ... nên lần sau chạy rất nhanh. Muốn chạy lại từ đầu thì xóa các thư mục đó, nhưng **giữ lại file `lake/silver_10/_scenes.csv`**.

## Linux và macOS

```
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python kiem_tra.py
.venv/bin/python run_notebook.py 00_demo.ipynb --out ket_qua/00_demo.ipynb
```

Phần này chưa được chạy thử. Gói mới được kiểm tra trên Windows 10.

## Trong gói có gì

| Đường dẫn | Nội dung |
| --- | --- |
| `00_demo.ipynb` | Demo chính |
| `01_bronze` đến `13_spark_boosting` (`.ipynb`) | Toàn bộ notebook, còn nguyên kết quả chạy trên 850 cảnh |
| `nuscenes_*.py` | Hàm dùng chung: cấu hình, giải mã, đặc trưng, học máy, bộ theo dõi |
| `cnn_train.py` | Học mạng ResNet-18, cần GPU NVIDIA và PyTorch |
| `lake/` | Các bảng Parquet đã xử lý của đủ 850 cảnh, mô hình đã học và các bảng kết quả |
| `lake/bronze`, `data/nuscenes/` | Dữ liệu gốc và chỉ mục của 10 cảnh |
| `jars/`, `winfs/` | GraphFrames và phần thay thế `winutils.exe` để Spark chạy được trên Windows |
| `ket_qua_mau/` | Kết quả chạy thử gói này, dạng HTML, mở bằng trình duyệt là xem được |
| `tai_lieu/` | Báo cáo và slide |

## Notebook nào chạy lại được với gói này

| Notebook | Với gói này |
| --- | --- |
| `02_silver`, `03_gold`, `03b_eda`, `04_ml`, `05_radar` | Chạy được với `N_SCENES = 10` |
| `04_ml`, `07_mlp`, `10_upgrade`, `11_ablation`, `12_tracking`, `13_spark_boosting` | Đủ dữ liệu để học lại trên 850 cảnh, mất từ chục phút tới vài giờ |
| `01_bronze`, `06_benchmark`, `09_features_plus` | Cần bộ nuScenes đầy đủ. Ở đây để đọc mã và xem kết quả đã chạy |

Phần đã chạy xong sẽ được bỏ qua nếu kết quả có sẵn trong `lake/`. Muốn học lại thật, hãy xóa thư mục kết quả của notebook đó trước.

Không kèm trong gói: dữ liệu gốc đủ 850 cảnh (48,7 GB nén) và bảng điểm LiDAR, radar đã giải mã của 850 cảnh (21 GB). Muốn có đủ, hãy đăng ký tại https://www.nuscenes.org, tải về, đặt biến môi trường `NUSCENES_ROOT` rồi chạy từ `01_bronze`. Hai file `download_nuscenes.ps1` và `extract_nuscenes.ps1` hỗ trợ việc này.

## Lỗi thường gặp

- **Hết RAM hoặc máy chậm:** mở PowerShell trong thư mục gói, chạy `$env:NUSCENES_CORES=2; $env:NUSCENES_MEMORY="2g"; .\2_chay_demo.bat`. Riêng `13_spark_boosting` cần đủ 4 luồng vì dùng 4 worker cùng lúc, đặt ít hơn thì notebook này sẽ đứng chờ.
- **`Python worker failed to connect back`:** thường do ổ đĩa chậm ở lần chạy đầu hoặc phần mềm diệt virus. Chạy lại lần nữa.
- **Ổ chứa gói sắp đầy:** đặt `NUSCENES_TMP` sang ổ khác để Spark ghi file tạm ở đó.
- **Sai phiên bản Java:** nếu máy có nhiều bản Java, đặt `JAVA_HOME` trỏ tới Java 17.

## Giấy phép dữ liệu

Dữ liệu trong `data/` và các bảng trong `lake/` lấy từ bộ **nuScenes** của Motional, theo giấy phép CC BY-NC-SA 4.0 và điều khoản riêng (`data/nuscenes/LICENSE`).
Chỉ dùng cho mục đích phi thương mại. Khi chia sẻ lại phải ghi nguồn và giữ cùng giấy phép. Các bảng trong `lake/` đã được đề tài giải mã, gộp và tính thêm đặc trưng. Motional không tham gia và không bảo trợ đề tài này.
