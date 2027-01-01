"""Phần nâng cấp: cắt vùng ảnh cho CNN, đặc trưng LiDAR chi tiết hơn. Chạy trong worker của Spark, không cần Spark."""
import io

import numpy as np
import pandas as pd

import nuscenes_features as nf

CROP = 96                         # cỡ mỗi ảnh cắt (pixel)
WINDOWS = (3.0, 10.0)             # bề rộng khung cắt (mét): khung nhỏ cho người, xe hai bánh; khung lớn cho xe tải, xe buýt
CENTER = 1.0                      # tâm khung cao 1 m so với mặt đất tại chỗ vật đứng
BLANK = (124, 116, 104)           # màu tô phần khung nằm ngoài ảnh


def cut(im, u, v, side):
    """Cắt ô vuông cạnh `side` pixel quanh (u, v). Phần nằm ngoài ảnh được tô màu trung tính, không kéo giãn."""
    from PIL import Image

    out = Image.new("RGB", (CROP, CROP), BLANK)
    x0, y0, k = u - side / 2, v - side / 2, CROP / side
    a, b, c, d = max(0.0, x0), max(0.0, y0), min(float(im.size[0]), x0 + side), min(float(im.size[1]), y0 + side)
    p, q = round((a - x0) * k), round((b - y0) * k)
    w, h = round((c - x0) * k) - p, round((d - y0) * k) - q
    if c > a and d > b and w > 0 and h > 0:
        out.paste(im.resize((w, h), Image.BILINEAR, box=(a, b, c, d), reducing_gap=2.0), (p, q))
    return out


def crop_jpegs(batch, boxes, root):
    """Hai khung vuông cố định theo mét quanh mỗi vật thể, xếp chồng dọc thành một ảnh JPEG.

    Khung chỉ phụ thuộc vị trí chân vật và khoảng cách, KHÔNG phụ thuộc kích thước hộp trong nhãn."""
    from PIL import Image

    rows = []
    for r in batch.itertuples():
        b = boxes.get(r.sample_token)
        if b is None:
            continue
        idx, rect, visible = nf.project_boxes(b, r)                    # chỉ dùng để biết vật nằm ở camera nào
        if not len(idx):
            continue
        foot = b["c"][idx].astype("f8").copy()
        foot[:, 2] += CENTER - b["half"][idx, 2]                       # từ tâm hộp xuống mặt đất, rồi lên một độ cao cố định
        p = (foot - np.asarray(r.ego_t)) @ nf.rot(r.ego_q)
        p = (p - np.asarray(r.sensor_t)) @ nf.rot(r.sensor_q)
        cam = np.stack([np.asarray(row) for row in r.camera_intrinsic])
        z = np.maximum(p[:, 2], 1.0)
        uv = (p @ cam.T)[:, :2] / z[:, None]
        with Image.open(f"{root}/{r.filename}") as im:
            im = im.convert("RGB")
        for k, q, vis, (u, v), depth in zip(idx, rect, visible, uv, z):
            both = Image.new("RGB", (CROP, CROP * len(WINDOWS)))
            for i, m in enumerate(WINDOWS):
                both.paste(cut(im, u, v, cam[0, 0] * m / depth), (0, CROP * i))
            f = io.BytesIO()
            both.save(f, "JPEG", quality=85)
            rows.append((b["id"][k], float((q[2] - q[0]) * (q[3] - q[1])), float(vis), f.getvalue()))
    return pd.DataFrame(rows, columns=["annotation_token", "area", "visible", "jpeg"])


# ---------------------------------------------------------------- LiDAR chi tiết

Z_EDGES = [0.3, 0.6, 1.0, 1.5, 2.0, 2.5, 3.2]          # mét so với mặt đường, chia chiều cao thành 8 lát
ANGLES = np.arange(8) * np.pi / 8
DIRS = np.stack([np.cos(ANGLES), np.sin(ANGLES)])        # 8 hướng để đo bề dài và bề rộng của cụm điểm
SUMS = ["n", "sx", "sy", "sz", "sxx", "syy", "szz", "sxy", "sxz", "syz", "bright"] + [f"h{i}" for i in range(8)]
LOW, HIGH = [f"lo{i}" for i in range(8)], [f"hi{i}" for i in range(8)] + ["i_max"]
PART = ["annotation_token", "rings"] + SUMS + LOW + HIGH


def lidar_detail(p, boxes):
    """Các đại lượng cộng dồn được (tổng, nhỏ nhất, lớn nhất, OR bit), nên một khung bị cắt thành nhiều lô vẫn đúng."""
    rows = []
    for token, g in p.groupby("sample_token", sort=False):
        if token not in boxes:
            continue
        b = boxes[token]
        xyz, inten, ring = g[["x", "y", "z"]].to_numpy("f8"), g["intensity"].to_numpy("f8"), g["ring"].to_numpy("i8")
        for k in range(len(b["id"])):
            d, half = xyz - b["c"][k], b["half"][k]
            near = np.flatnonzero((d * d).sum(axis=1) <= half @ half + 1e-6)
            near = near[(np.abs(d[near] @ b["r"][k]) <= half).all(axis=1)]
            if len(near):
                q, z, i = d[near], xyz[near, 2], inten[near]
                x, y, c = q[:, 0], q[:, 1], q[:, 2]
                side = q[:, :2] @ DIRS
                rows.append((b["id"][k], int(np.bitwise_or.reduce(np.left_shift(1, ring[near]))), len(near), x.sum(), y.sum(), c.sum(), (x * x).sum(),
                             (y * y).sum(), (c * c).sum(), (x * y).sum(), (x * c).sum(), (y * c).sum(), int((i > 50).sum()),
                             *np.bincount(np.searchsorted(Z_EDGES, z, side="right"), minlength=8), *side.min(axis=0), *side.max(axis=0), i.max()))
    return pd.DataFrame(rows, columns=PART)


DETAIL = ([f"z_share_{i}" for i in range(8)] + ["linear", "planar", "scatter", "ring_count", "ext_long", "ext_cross", "ext_short", "ext_ratio", "bright_share", "intensity_max"])


def lidar_finish(s):
    """Từ các tổng suy ra đặc trưng: phân bố chiều cao, hình dạng 3D (trị riêng), bề dài và bề rộng."""
    n = s["n"].to_numpy("f8")
    m = s[["sx", "sy", "sz"]].to_numpy("f8") / n[:, None]
    c = np.zeros((len(s), 3, 3))
    for a, b, k in ((0, 0, "sxx"), (1, 1, "syy"), (2, 2, "szz"), (0, 1, "sxy"), (0, 2, "sxz"), (1, 2, "syz")):
        c[:, a, b] = c[:, b, a] = s[k].to_numpy("f8") / n - m[:, a] * m[:, b]
    e = np.sqrt(np.maximum(np.linalg.eigvalsh(c), 0))[:, ::-1] if len(s) else np.zeros((0, 3))
    top = np.maximum(e[:, 0], 1e-6)
    ext = s[[f"hi{i}" for i in range(8)]].to_numpy("f8") - s[LOW].to_numpy("f8")
    far = ext.argmax(axis=1) if len(s) else np.zeros(0, int)
    long, cross = ext.max(axis=1, initial=0), ext[np.arange(len(s)), (far + 4) % 8]
    out = {f"z_share_{i}": s[f"h{i}"].to_numpy("f8") / n for i in range(8)}
    out |= {"linear": (e[:, 0] - e[:, 1]) / top, "planar": (e[:, 1] - e[:, 2]) / top, "scatter": e[:, 2] / top,
            "ring_count": np.array([float(int(v).bit_count()) for v in s["rings"]], dtype="f8"), "ext_long": long, "ext_cross": cross,
            "ext_short": ext.min(axis=1, initial=np.inf) if len(s) else np.zeros(0), "ext_ratio": cross / np.maximum(long, 0.05),
            "bright_share": s["bright"].to_numpy("f8") / n, "intensity_max": s["i_max"].to_numpy("f8")}
    return pd.DataFrame({"annotation_token": s["annotation_token"].to_numpy(), **out})[["annotation_token"] + DETAIL]
