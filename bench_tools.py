"""Công cụ đo hiệu năng trên Windows: xóa bộ nhớ đệm của từng file, đọc số liệu của Spark, đo mức bận của máy."""
import ctypes
import glob
import json
import os
import shutil
import time
import urllib.request

_k = ctypes.WinDLL("kernel32", use_last_error=True)
_k.CreateFileW.restype = ctypes.c_void_p
_k.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
_k.CloseHandle.argtypes = [ctypes.c_void_p]


def files_of(path):
    """Mọi file Parquet của một bảng."""
    return sorted(glob.glob(f"{path}/**/*.parquet", recursive=True))


def forget(files):
    """Bỏ các file khỏi bộ nhớ đệm của Windows để lần đọc sau phải đọc từ ổ đĩa.

    Mở file với cờ FILE_FLAG_NO_BUFFERING làm Windows bỏ phần đã đệm của file đó. Không cần quyền quản trị.
    """
    for f in files:
        h = _k.CreateFileW(f, 0x80000000, 7, None, 3, 0x20000000, None)
        if h in (None, ctypes.c_void_p(-1).value):
            raise ctypes.WinError(ctypes.get_last_error())
        _k.CloseHandle(h)


def preload(files):
    """Ngược lại với forget: đọc trước để file nằm sẵn trong bộ nhớ đệm."""
    for f in files:
        with open(f, "rb", 0) as h:
            while h.read(1 << 22):
                pass


def cpu_busy(seconds=5):
    """Tỷ lệ % CPU đang bận của cả máy."""
    def snap():
        t = [ctypes.c_ulonglong() for _ in range(3)]
        _k.GetSystemTimes(*map(ctypes.byref, t))
        return [x.value for x in t]                     # nhàn rỗi, nhân (gồm cả nhàn rỗi), người dùng

    a = snap()
    time.sleep(seconds)
    idle, kernel, user = [y - x for x, y in zip(a, snap())]
    return 100 * (1 - idle / (kernel + user))


def spark_totals(spark):
    """Tổng số byte Spark đã đọc, đã shuffle và đã tràn ra đĩa từ lúc khởi động, lấy từ Spark UI."""
    time.sleep(1)                                       # chờ UI nhận đủ sự kiện
    sc = spark.sparkContext
    base = f"http://localhost:{sc.uiWebUrl.rsplit(':', 1)[1]}/api/v1/applications/{sc.applicationId}"
    get = lambda p: json.load(urllib.request.urlopen(f"{base}/{p}", timeout=30))
    ex = get("executors")
    return {"doc_gb": sum(e["totalInputBytes"] for e in ex) / 1e9, "shuffle_gb": sum(e["totalShuffleWrite"] for e in ex) / 1e9,
            "tran_gb": sum(s["diskBytesSpilled"] for s in get("stages")) / 1e9}


def copy_missing(pairs):
    """Chép những file chưa có hoặc bị cụt. Ghi ra tên tạm trước nên bị ngắt giữa chừng vẫn an toàn."""
    n = 0
    for src, dst in pairs:
        if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src):
            shutil.copyfile(src, dst + ".tmp")
            os.replace(dst + ".tmp", dst)
            n += 1
    return n
