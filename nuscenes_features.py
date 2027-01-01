"""Tính đặc trưng cho từng hộp 3D từ LiDAR, radar, ảnh và HD Map. Chạy trong worker của Spark, không cần Spark."""
import numpy as np
import pandas as pd

from nuscenes_points import rot


def group_boxes(objects):
    """Gom hộp 3D theo khung hình: {sample_token: dict các mảng}."""
    out = {}
    for token, g in objects.groupby("sample_token"):
        out[token] = {
            "id": g["annotation_token"].to_numpy(), "ts": int(g["ts"].iloc[0]),
            "c": g[["x", "y", "z"]].to_numpy("f8"), "r": np.stack([rot(q) for q in g["rotation"]]),
            "half": g[["length", "width", "height"]].to_numpy("f8") / 2,
            "v": g[["vx", "vy"]].fillna(0).to_numpy("f8"),
        }
    return out


# ---------------------------------------------------------------- LiDAR

LIDAR_SUMS = ["n", "sx", "sy", "sxx", "syy", "sxy", "si", "sii"]
LIDAR_PART = ["annotation_token"] + LIDAR_SUMS + ["z_min", "z_max"]


def lidar_in_boxes(p, boxes):
    """Các tổng có thể cộng dồn cho mỗi hộp, nên một khung hình bị cắt thành nhiều lô vẫn cho kết quả đúng."""
    rows = []
    for token, g in p.groupby("sample_token", sort=False):
        if token not in boxes:
            continue
        b = boxes[token]
        xyz, inten = g[["x", "y", "z"]].to_numpy("f8"), g["intensity"].to_numpy("f8")
        for k in range(len(b["id"])):
            d, half = xyz - b["c"][k], b["half"][k]
            near = np.flatnonzero((d * d).sum(axis=1) <= half @ half + 1e-6)
            near = near[(np.abs(d[near] @ b["r"][k]) <= half).all(axis=1)]
            if len(near):
                x, y, i = d[near, 0], d[near, 1], inten[near]
                rows.append((b["id"][k], len(near), x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum(),
                             i.sum(), (i * i).sum(), xyz[near, 2].min(), xyz[near, 2].max()))
    return pd.DataFrame(rows, columns=LIDAR_PART)


# ---------------------------------------------------------------- Radar

RADAR_PART = ["annotation_token", "n_key", "n_all", "n_moving", "s_rcs", "rcs_max", "s_speed", "speed_max"]
MARGIN = 0.3          # mét, nới hộp một chút vì radar định vị kém chính xác hơn LiDAR


def radar_in_boxes(p, boxes):
    """Gộp các lượt radar trong 0,5 giây trước keyframe. Hộp được dời theo vận tốc về đúng lúc radar đo.

    Chỉ xét mặt phẳng ngang vì radar này không đo được độ cao.
    """
    rows = []
    for token, g in p.groupby("sample_token", sort=False):
        if token not in boxes:
            continue
        b = boxes[token]
        xy, dt = g[["x", "y"]].to_numpy("f8"), (g["ts"].to_numpy() - b["ts"]) / 1e6
        rcs, v = g["rcs"].to_numpy("f8"), np.abs(g["v_radial"].to_numpy("f8"))
        key, moving = g["is_key_frame"].to_numpy(), np.isin(g["dyn_prop"].to_numpy(), (0, 2, 6))
        for k in range(len(b["id"])):
            d = xy - b["c"][k, :2] - dt[:, None] * b["v"][k]
            m = (np.abs(d @ b["r"][k][:2, :2]) <= b["half"][k, :2] + MARGIN).all(axis=1)
            if m.any():
                rows.append((b["id"][k], int(key[m].sum()), int(m.sum()), int(moving[m].sum()),
                             rcs[m].sum(), rcs[m].max(), v[m].sum(), v[m].max()))
    return pd.DataFrame(rows, columns=RADAR_PART)


VELOCITY_HITS = ["annotation_token", "sample_data_token", "px", "py", "v_radial"]


def radar_velocity_hits(p, boxes):
    """Các điểm radar ở keyframe nằm trong hộp, không nới hộp. Dùng để so vận tốc radar với vận tốc của vật thể."""
    rows = []
    for token, g in p.groupby("sample_token", sort=False):
        if token not in boxes:
            continue
        b = boxes[token]
        xy = g[["x", "y"]].to_numpy("f8")
        sd, v = g["sample_data_token"].to_numpy(), g["v_radial"].to_numpy("f8")
        for k in range(len(b["id"])):
            for i in np.flatnonzero((np.abs((xy - b["c"][k, :2]) @ b["r"][k][:2, :2]) <= b["half"][k, :2]).all(axis=1)):
                rows.append((b["id"][k], sd[i], xy[i, 0], xy[i, 1], v[i]))
    return pd.DataFrame(rows, columns=VELOCITY_HITS)


def empty_boxes(objects, rng, shift=8.0, clear=4.0):
    """Hộp đối chứng: dời mỗi hộp `shift` mét theo hướng ngẫu nhiên, chỉ giữ hộp cách mọi vật thể hơn `clear` mét."""
    angle = rng.uniform(0, 2 * np.pi, len(objects))
    fake = objects.assign(x=objects["x"] + shift * np.cos(angle), y=objects["y"] + shift * np.sin(angle))
    old, new = objects[["x", "y"]].to_numpy("f8"), fake[["x", "y"]].to_numpy("f8")
    keep = np.zeros(len(objects), bool)
    for i in objects.groupby("sample_token").indices.values():
        d = new[i][:, None] - old[i][None]
        keep[i] = np.hypot(d[..., 0], d[..., 1]).min(axis=1) > clear
    return fake[keep]


# ---------------------------------------------------------------- Camera

CORNERS = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], dtype="f8")
IMAGE_SIZE = (1600, 900)
CAMERA_FEATURES = ["cam_brightness", "cam_contrast", "cam_saturation", "cam_edges",
                   "cam_red", "cam_orange", "cam_yellow", "cam_green", "cam_blue", "cam_purple"]


def project_boxes(b, r):
    """Chiếu các hộp của một khung hình lên một camera. Trả về chỉ số hộp, khung chữ nhật và tỷ lệ phần nằm trong ảnh."""
    corners = b["c"][:, None] + (CORNERS * b["half"][:, None]) @ b["r"].transpose(0, 2, 1)
    p = (corners - np.asarray(r.ego_t)) @ rot(r.ego_q)
    p = (p - np.asarray(r.sensor_t)) @ rot(r.sensor_q)                   # hệ camera: z hướng ra trước
    ok = np.flatnonzero((p[..., 2] > 0.5).all(axis=1))
    q = p[ok] @ np.stack([np.asarray(row) for row in r.camera_intrinsic]).T
    uv = q[..., :2] / q[..., 2:]
    lo, hi = uv.min(axis=1), uv.max(axis=1)
    clo, chi = np.clip(lo, 0, IMAGE_SIZE), np.clip(hi, 0, IMAGE_SIZE)
    area = np.prod(np.maximum(chi - clo, 0), axis=1)
    keep = ((chi - clo) >= 8).all(axis=1)
    return ok[keep], np.concatenate([clo, chi], axis=1)[keep], (area / np.prod(hi - lo, axis=1))[keep]


def crop_features(im, box):
    """Màu và kết cấu của vùng ảnh. Vùng được đưa về 32x32 nên kích thước vật thể không lọt vào đặc trưng."""
    a = np.asarray(im.crop(box).resize((32, 32)).convert("HSV"), dtype="f4")
    h, s, v = a[..., 0] * (360 / 255), a[..., 1] / 255, a[..., 2]
    edges = (np.abs(np.diff(v, axis=0)).mean() + np.abs(np.diff(v, axis=1)).mean()) / 2
    hue = np.histogram(h, bins=[0, 15, 45, 75, 165, 260, 330, 360.1], weights=s)[0] / s.size
    hue[0] += hue[6]                                                    # màu đỏ nằm ở cả hai đầu vòng màu
    return [v.mean(), v.std(), s.mean(), edges, *hue[:6]]


# ---------------------------------------------------------------- HD Map


def centerline(segments, step=1.0):
    """Lấy mẫu tim làn mỗi `step` mét. Mỗi đoạn gồm 3 cung: trái (L), thẳng (S) hoặc phải (R). Trả về x, y, hướng."""
    out = []
    for s in segments:
        x, y, a = s["start_pose"]
        for kind, length in zip(s["shape"], s["segment_length"]):
            n = max(1, int(np.ceil(length / step)))
            d = np.arange(n) * (length / n)
            curve = {"L": 1.0, "S": 0.0, "R": -1.0}[kind] / s["radius"]
            t = np.append(d, length)
            if curve:
                px = x + (np.sin(a + curve * t) - np.sin(a)) / curve
                py = y - (np.cos(a + curve * t) - np.cos(a)) / curve
            else:
                px, py = x + t * np.cos(a), y + t * np.sin(a)
            pa = a + curve * t
            out.append(np.stack([px[:-1], py[:-1], pa[:-1]], axis=1))
            x, y, a = px[-1], py[-1], pa[-1]
        out.append(np.array([[x, y, a]]))
    return np.concatenate(out)


class MapIndex:
    """Tra cứu bản đồ của một khu vực: điểm nằm trong lớp nào, làn nào, cách tim làn bao xa."""

    LAYERS = ["drivable_area", "ped_crossing", "walkway", "carpark_area"]

    def __init__(self, data):
        import shapely

        self.shapely = shapely
        self.layers = {k: shapely.STRtree(shapely.from_wkb(v)) for k, v in data["layers"].items()}
        self.lane_ids, self.lane_kind = data["lane_ids"], data["lane_kind"]
        self.lanes = shapely.STRtree(shapely.from_wkb(data["lanes"]))
        self.path = data["path"]                                        # x, y, hướng, số thứ tự làn
        self.path_tree = shapely.STRtree(shapely.points(self.path[:, :2]))

    def lookup(self, x, y, yaw):
        """Trả về DataFrame cùng số dòng với đầu vào."""
        pts, n = self.shapely.points(x, y), len(x)
        out = {f"on_{k}": np.zeros(n, bool) for k in self.LAYERS}
        for k, tree in self.layers.items():
            out[f"on_{k}"][np.unique(tree.query(pts, "within")[0])] = True

        i, j = self.path_tree.query_nearest(pts, max_distance=50, all_matches=False)
        near = np.full(n, -1)
        near[i] = j
        has = near >= 0
        p = self.path[near]
        out["dist_center"] = np.where(has, np.hypot(x - p[:, 0], y - p[:, 1]), np.nan)

        # Trong giao lộ nhiều làn chồng lên nhau: chọn làn chứa vật thể có hướng gần với hướng của nó nhất.
        lane, heading = np.full(n, -1), np.full(n, np.nan)
        qi, qj = self.lanes.query(pts, "within")
        if len(qi):
            angle = np.array([self._heading(x[a], y[a], b) for a, b in zip(qi, qj)])
            diff = np.abs((yaw[qi] - angle + np.pi) % (2 * np.pi) - np.pi)
            order = np.lexsort((diff, qi))
            first = order[np.unique(qi[order], return_index=True)[1]]
            lane[qi[first]], heading[qi[first]] = qj[first], diff[first]
        out["lane_id"] = np.where(lane >= 0, self.lane_ids[lane], None)
        out["lane_kind"] = np.where(lane >= 0, self.lane_kind[lane], None)
        out["heading_diff"] = heading
        return pd.DataFrame(out)

    def _heading(self, x, y, lane):
        if not hasattr(self, "_rows"):
            order = np.argsort(self.path[:, 3], kind="stable")
            cut = np.searchsorted(self.path[order, 3], np.arange(len(self.lane_ids) + 1))
            self._rows = [self.path[order[a:b]] for a, b in zip(cut[:-1], cut[1:])]
        p = self._rows[lane]
        return p[np.argmin((p[:, 0] - x) ** 2 + (p[:, 1] - y) ** 2), 2] if len(p) else np.nan


def build_map_data(location, nodes, polygons, lanes, layers, paths):
    """Chuẩn bị dữ liệu bản đồ của một khu vực dưới dạng gọn để broadcast. Đầu vào là các bảng Bronze (pandas)."""
    import shapely

    pick = lambda df: df[df["location"] == location]
    xy = {t: (a, b) for t, a, b in pick(nodes)[["token", "x", "y"]].itertuples(index=False)}
    poly = {}
    for r in pick(polygons).itertuples():
        if r.token is not None and len(r.exterior) >= 3:
            g = shapely.Polygon([xy[t] for t in r.exterior], [[xy[t] for t in h] for h in r.holes if len(h) >= 3])
            poly[r.token] = g if g.is_valid else shapely.make_valid(g)

    lanes = pick(lanes).reset_index(drop=True)
    index = {t: i for i, t in enumerate(lanes["token"])}
    path = []
    for lane, g in pick(paths).sort_values("seq").groupby("lane_token"):
        if lane in index:
            c = centerline(g.to_dict("records"))
            path.append(np.column_stack([c, np.full(len(c), index[lane])]))
    layer = pick(layers)
    return {
        "lane_ids": lanes["token"].to_numpy(object), "lane_kind": lanes["kind"].to_numpy(object),
        "lanes": shapely.to_wkb(np.array([poly[t] for t in lanes["polygon_token"]], dtype=object)),
        "path": np.concatenate(path),
        "layers": {k: shapely.to_wkb(np.array(
            [poly[t] for row in layer.loc[layer["layer"] == k, "geometry_tokens"] for t in row if t in poly], dtype=object))
            for k in MapIndex.LAYERS},
    }
