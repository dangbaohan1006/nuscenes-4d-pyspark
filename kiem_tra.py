"""Kiểm tra máy đã sẵn sàng chạy demo chưa: Java, Python, đường dẫn, dữ liệu và một phép tính Spark nhỏ."""
import os
import re
import shutil
import subprocess
import sys

import nuscenes_env as env

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def stop(text):
    sys.exit("[LỖI] " + text)


java = os.path.join(os.environ["JAVA_HOME"], "bin", "java") if os.environ.get("JAVA_HOME") else shutil.which("java")
if not java:
    stop("chưa có Java. Cài Java 17 rồi mở lại cửa sổ: winget install EclipseAdoptium.Temurin.17.JDK")
text = subprocess.run([java, "-version"], capture_output=True, text=True).stderr
found = re.search(r'version "(\d+)', text)
if not found or int(found[1]) not in (17, 21):
    stop(f"Spark 4 cần Java 17 hoặc 21, máy đang dùng: {text.splitlines()[0] if text else 'không rõ'}")
print("Java", found[1], "| Python", sys.version.split()[0], "| thư mục", env.PROJECT)
if not env.PROJECT.isascii() or " " in env.PROJECT:
    print("[CHÚ Ý] đường dẫn có dấu tiếng Việt hoặc khoảng trắng. Nếu Spark báo lỗi, hãy chuyển gói tới nơi như C:\\nuscenes4d.")
for p in ("gold/object_features", "silver/objects", "upgrade_khung/features", "tracking/model_clean.json", "bronze/file_index"):
    if not os.path.exists(f"{env.LAKE}/{p}"):
        stop(f"thiếu {env.LAKE}/{p}. Hãy giải nén lại toàn bộ file zip.")


def double(batches):
    for b in batches:
        yield b * 2


if __name__ == "__main__":
    spark = env.get_spark("kiem-tra", cores=2, memory="1g", shuffle=4)
    path = f"{env.TMP}/kiem_tra"
    spark.range(1000).mapInPandas(double, "id long").write.mode("overwrite").parquet(path)
    assert spark.read.parquet(path).groupBy().sum("id").first()[0] == 999_000
    print("Spark", spark.version, "ghi, đọc và chạy Python trong worker: đạt")
    print("Số hộp 3D trong tầng Gold:", f"{spark.read.parquet(env.LAKE + '/gold/object_features').count():,}".replace(",", "."))
    spark.stop()
    shutil.rmtree(path, ignore_errors=True)
    print("SẴN SÀNG. Chạy tiếp 2_chay_demo.bat")
