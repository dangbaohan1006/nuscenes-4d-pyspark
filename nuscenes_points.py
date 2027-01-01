"""Giải mã point cloud và hình học dùng chung cho các notebook. Chỉ cần NumPy và pandas, không cần Spark."""
import numpy as np
import pandas as pd

# File radar .pcd: phần đầu dạng chữ, sau đó là các bản ghi nhị phân 43 byte theo đúng thứ tự này.
RADAR = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("dyn_prop", "i1"), ("id", "<i2"), ("rcs", "<f4"),
                  ("vx", "<f4"), ("vy", "<f4"), ("vx_comp", "<f4"), ("vy_comp", "<f4"), ("is_quality_valid", "i1"),
                  ("ambig_state", "i1"), ("x_rms", "i1"), ("y_rms", "i1"), ("invalid_state", "i1"), ("pdh0", "i1"),
                  ("vx_rms", "i1"), ("vy_rms", "i1")])


def parse_radar(raw):
    """Giải mã nội dung một file radar, trả về mảng có tên trường. Báo lỗi nếu file bị cụt."""
    start = raw.index(b"DATA binary\n") + 12
    n = int(raw[:start].split(b"POINTS ")[1].split(b"\n")[0])
    return np.frombuffer(raw, RADAR, count=n, offset=start)


def read_lidar(path):
    """Đọc một file LiDAR: mỗi điểm gồm x, y, z, cường độ, số thứ tự tia (ring)."""
    return np.fromfile(path, "<f4").reshape(-1, 5)


def rot(q):
    """Ma trận xoay 3x3 từ quaternion (w, x, y, z)."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def to_global(xyz, r):
    """Đổi điểm từ hệ cảm biến sang hệ xe, rồi sang hệ bản đồ. r là một dòng của file_index."""
    ego = xyz @ rot(r.sensor_q).T + np.asarray(r.sensor_t)
    return ego @ rot(r.ego_q).T + np.asarray(r.ego_t)


def make_boxes(objects):
    """Gom các hộp 3D theo khung hình: {sample_token: (mã hộp, tâm, ma trận xoay, nửa kích thước)}."""
    out = {}
    for token, g in objects.groupby("sample_token"):
        center = g[["x", "y", "z"]].to_numpy("f8")
        r = np.stack([rot(q) for q in g["rotation"]])
        half = g[["length", "width", "height"]].to_numpy("f8") / 2     # trục x của hộp dọc theo chiều dài
        out[token] = (g["annotation_token"].to_numpy(), center, r, half)
    return out


def points_in_boxes(p, boxes):
    """Đếm điểm trong từng hộp. p cần các cột sample_token, x, y, z (tọa độ bản đồ).

    Trả về annotation_token, n. Có thể gọi trên từng lô điểm rồi cộng dồn n theo hộp.
    """
    rows = []
    for token, g in p.groupby("sample_token", sort=False):
        if token not in boxes:
            continue
        xyz = g[["x", "y", "z"]].to_numpy("f8")
        for name, c, r, half in zip(*boxes[token]):
            d = xyz - c
            near = np.flatnonzero((d * d).sum(axis=1) <= half @ half + 1e-6)   # lọc nhanh bằng hình cầu bao hộp
            n = int((np.abs(d[near] @ r) <= half).all(axis=1).sum())
            if n:
                rows.append((name, n))
    return pd.DataFrame(rows, columns=["annotation_token", "n"])
