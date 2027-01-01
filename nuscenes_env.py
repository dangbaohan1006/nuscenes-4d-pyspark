"""Cấu hình dùng chung cho các notebook của đề tài: đường dẫn và SparkSession.

Không cần sửa gì nếu giữ nguyên cấu trúc thư mục của gói. Muốn đổi chỗ thì đặt biến môi trường:
    NUSCENES_ROOT    thư mục dữ liệu gốc nuScenes         (mặc định: data/nuscenes)
    NUSCENES_LAKE    thư mục các bảng Parquet             (mặc định: lake)
    NUSCENES_TMP     file tạm của Spark, nên để trên SSD  (mặc định: tmp)
    NUSCENES_CORES, NUSCENES_MEMORY    số luồng và RAM cho Spark, ví dụ 2 và 2g nếu máy yếu
"""
import os
import subprocess
import sys

PROJECT = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
ROOT = os.environ.get("NUSCENES_ROOT", PROJECT + "/data/nuscenes").replace("\\", "/")
LAKE = os.environ.get("NUSCENES_LAKE", PROJECT + "/lake").replace("\\", "/")
TMP = os.environ.get("NUSCENES_TMP", PROJECT + "/tmp").replace("\\", "/")
CITIES = ["boston-seaport", "singapore-onenorth", "singapore-queenstown", "singapore-hollandvillage"]
WINDOWS = os.name == "nt"

# Worker của Spark phải dùng đúng Python của .venv và tìm thấy các module trong thư mục dự án.
os.environ["PYSPARK_PYTHON"] = os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [PROJECT, os.environ.get("PYTHONPATH")]))
os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")          # khỏi phụ thuộc mạng và tên máy


def warm_up():
    """Nạp sẵn thư viện của worker vào bộ nhớ đệm của Windows.

    Spark chỉ chờ khoảng 10 giây cho mỗi tiến trình Python khởi động và không cho chỉnh thời gian này.
    Lần đầu đọc thư viện từ ổ HDD có thể lâu hơn thế, nên ta đọc trước một lượt.
    """
    subprocess.run([sys.executable, "-c", "import pyspark.worker, numpy, pandas, pyarrow, PIL.Image, shapely"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)


def get_spark(app="nuscenes-4d", cores=4, memory="6g", shuffle=64):
    """Tạo SparkSession. Giảm cores hoặc memory nếu máy thiếu RAM."""
    from pyspark.sql import SparkSession

    cores = int(os.environ.get("NUSCENES_CORES", cores))
    memory = os.environ.get("NUSCENES_MEMORY", memory)
    os.makedirs(TMP, exist_ok=True)
    warm_up()
    b = (SparkSession.builder.appName(app)
         .master(f"local[{cores},8]")                       # số 8: thử lại mỗi task tối đa 8 lần, mặc định là không thử lại
         .config("spark.driver.memory", memory)
         .config("spark.local.dir", os.path.normpath(TMP))
         .config("spark.sql.shuffle.partitions", str(shuffle))
         .config("spark.sql.execution.arrow.pyspark.enabled", "true")
         .config("spark.sql.session.timeZone", "UTC")
         .config("spark.ui.showConsoleProgress", "false")
         .config("spark.driver.extraClassPath", os.pathsep.join([f"{PROJECT}/winfs/winfs.jar", f"{PROJECT}/jars/*"])))
    if WINDOWS:                                             # thay cho winutils.exe, xem winfs/src/winfs/WinLocalFileSystem.java
        b = b.config("spark.hadoop.fs.file.impl", "winfs.WinLocalFileSystem")
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark
