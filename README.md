# Nhận thức môi trường 4D cho xe tự hành từ LiDAR 3D+t, Camera, Radar và Đồ thị HD Map

Đồ án môn Công nghệ phân tích dữ liệu lớn. Pipeline **PySpark** xử lý trọn 850 cảnh của bộ dữ liệu nuScenes trên một máy cá nhân (1,19 tỷ điểm LiDAR, 96 triệu điểm radar), rồi nhận ra 10 loại vật thể từ bốn nguồn cảm biến.

[Báo cáo (PDF)](tai_lieu/Bao_cao.pdf) · [Slide (PDF)](tai_lieu/Slide.pdf) · [Hướng dẫn chi tiết](HUONG_DAN.md)

## Kết quả chính trên 150 cảnh validation

| Mô hình | Macro-F1 |
| --- | --- |
| Random Forest, chỉ LiDAR | 0,501 |
| Random Forest, đủ bốn nguồn | 0,613 |
| Gradient boosting | 0,717 |
| + LiDAR chi tiết | 0,733 |
| + CNN (ResNet-18) | 0,837 |
| **+ Lịch sử vật thể qua thời gian** | **0,890** |
| Tự theo dõi vật thể, không dùng mã trong nhãn | 0,888 |

Vị trí hộp 3D lấy từ nhãn có sẵn, nên đây là bài toán phân loại vật thể đã được định vị, không phải phát hiện vật thể. Lớp "xe con" là lớp `car` của nuScenes, gồm cả xe van và SUV.

![Macro-F1 thay đổi khi bỏ từng nguồn khỏi mô hình](lake/ablation/fig_ablation.png)

## Chạy demo (Windows)

Cần Java 17 và Python 3.12 hoặc 3.13. Không cần GPU.

1. Tải `nuScenes4D_demo.zip` (1,7 GB) ở mục **Releases**. File này đã gồm mã nguồn, dữ liệu và mô hình.
2. Giải nén vào đường dẫn ngắn, không dấu, ví dụ `C:\nuscenes4d`.
3. Chạy `1_cai_dat.bat`, rồi `2_chay_demo.bat`.

Nếu đã clone repo, hãy chép hai thư mục `lake` và `data` trong file zip vào thư mục repo. Repo không chứa dữ liệu lớn.

Muốn xem kết quả mà không cần cài gì: tải các file HTML trong [`ket_qua_mau`](ket_qua_mau) rồi mở bằng trình duyệt.

## Cấu trúc

| File | Nội dung |
| --- | --- |
| `00_demo.ipynb` | Demo chính |
| `01_bronze` → `03_gold` | Ba tầng dữ liệu: giải mã, chung hệ tọa độ, đặc trưng |
| `03b_eda`, `05_radar`, `06_benchmark` | Khảo sát dữ liệu, kiểm chứng radar, đo hiệu năng Spark |
| `04_ml`, `07_mlp` | Hồi quy softmax, Random Forest, MLP trong Spark ML |
| `09_features_plus`, `cnn_train.py`, `10_upgrade` | Đặc trưng chi tiết, ResNet-18, gradient boosting |
| `11_ablation`, `12_tracking`, `13_spark_boosting` | Bỏ từng nguồn, tự theo dõi vật thể, boosting phân tán |
| `nuscenes_*.py` | Hàm dùng chung |
| `lake/` | Bảng số và hình kết quả. Dữ liệu Parquet nằm trong Releases |

## Dữ liệu và giấy phép

Dữ liệu gốc: [nuScenes](https://www.nuscenes.org) của Motional (Caesar et al., CVPR 2020), giấy phép CC BY-NC-SA 4.0 và [điều khoản riêng](data/nuscenes/LICENSE). Chỉ dùng cho mục đích phi thương mại, phải ghi nguồn và giữ cùng giấy phép khi chia sẻ lại. Motional không tham gia và không bảo trợ đề tài này.
