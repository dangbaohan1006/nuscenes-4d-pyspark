"""Bộ theo dõi vật thể: lọc Kalman vận tốc không đổi + ghép cặp tối ưu (Hungarian). Mỗi cảnh là một nhóm của Spark.

Đầu vào chỉ gồm vị trí, thời gian và xác suất lớp do CNN đoán từ ảnh. KHÔNG dùng mã vật thể, lớp, kích thước hay vận tốc trong nhãn."""
from collections import namedtuple

import numpy as np
import pandas as pd

K = 10
P = [f"cnn_{i}" for i in range(K)]
# r: sai số vị trí (m); q: mức đổi vận tốc, tính theo tốc độ thường gặp; look: trọng số hình ảnh; new: chi phí mở vật mới; keep: số giây giữ một vật đã mất dấu
Config = namedtuple("Config", "r q look new keep")
UNKNOWN = 0.7                     # độ giống nhau giả định khi một trong hai khung không có ảnh


def track(ts, xy, p, pace, cfg):
    """Gán số thứ tự vật thể cho từng hộp, lần lượt từng khung, chỉ dùng khung hiện tại và quá khứ.

    pace: tốc độ thường gặp (m/s) của 10 lớp, dùng làm độ bất định khi chưa biết vận tốc của vật."""
    from scipy.optimize import linear_sum_assignment

    seen = np.isfinite(p).all(axis=1)
    p = np.where(seen[:, None], p, 1 / K)
    out = np.full(len(ts), -1)
    ids, count = np.zeros(0, int), 0
    pos, vel, last, look, hits = np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), np.zeros((0, K)), np.zeros(0)
    a = b = c = np.zeros(0)                                              # hiệp phương sai: vị trí, vị trí x vận tốc, vận tốc
    for now in np.unique(ts):
        i = np.flatnonzero(ts == now)
        t = now / 1e6
        ok = t - last <= cfg.keep
        ids, pos, vel, last, look, hits, a, b, c = (v[ok] for v in (ids, pos, vel, last, look, hits, a, b, c))
        n = len(ids)
        row = col = np.zeros(0, int)
        if n:
            dt = t - last
            mean = np.where(hits[:, None] > 0, look / np.maximum(hits, 1)[:, None], 1 / K)
            q2 = (cfg.q * (mean @ pace)) ** 2
            where = pos + vel * dt[:, None]
            a1, b1, c1 = a + 2 * dt * b + dt ** 2 * c + q2 * dt ** 3 / 3, b + dt * c + q2 * dt ** 2 / 2, c + q2 * dt
            s = a1 + cfg.r ** 2
            d2 = ((where[:, None] - xy[i][None]) ** 2).sum(axis=2)
            same = np.where((hits[:, None] > 0) & seen[i][None], np.sqrt(mean) @ np.sqrt(p[i]).T, UNKNOWN)
            cost = d2 / (2 * s[:, None]) + np.log(s)[:, None] - cfg.look * np.log(np.maximum(same, 1e-6))
            row, col = linear_sum_assignment(np.minimum(cost, cfg.new))
            good = cost[row, col] < cfg.new
            row, col = row[good], col[good]
            k, z = i[col], s[row]
            g, h = a1[row] / z, b1[row] / z
            e = xy[k] - where[row]
            pos, vel, a, b, c, last, look, hits = (v.copy() for v in (pos, vel, a, b, c, last, look, hits))
            pos[row], vel[row] = where[row] + g[:, None] * e, vel[row] + h[:, None] * e
            a[row], b[row], c[row] = (1 - g) * a1[row], (1 - g) * b1[row], c1[row] - h * b1[row]
            last[row] = t
            look[row] += p[k] * seen[k][:, None]
            hits[row] += seen[k]
            out[k] = ids[row]
        k = np.delete(i, col)
        m = len(k)
        out[k] = np.arange(count, count + m)
        ids, count = np.r_[ids, out[k]], count + m
        pos, vel, last = np.r_[pos, xy[k]], np.r_[vel, np.zeros((m, 2))], np.r_[last, np.full(m, t)]
        look, hits = np.r_[look, p[k] * seen[k][:, None]], np.r_[hits, seen[k].astype(float)]
        a, b, c = np.r_[a, np.full(m, cfg.r ** 2)], np.r_[b, np.zeros(m)], np.r_[c, (p[k] @ pace) ** 2]
    return out


def nearest(ts, xy, limit=2.0):
    """Mốc so sánh đơn giản: nối với hộp gần nhất của khung liền trước, trong bán kính `limit` mét."""
    from scipy.optimize import linear_sum_assignment

    out, count, old = np.full(len(ts), -1), 0, np.zeros(0, int)
    for now in np.unique(ts):
        i = np.flatnonzero(ts == now)
        col = np.zeros(0, int)
        if len(old):
            d = np.hypot(*(xy[old][:, None] - xy[i][None]).transpose(2, 0, 1))
            row, col = linear_sum_assignment(np.minimum(d, limit))
            good = d[row, col] < limit
            row, col = row[good], col[good]
            out[i[col]] = out[old[row]]
        k = np.delete(i, col)
        out[k] = np.arange(count, count + len(k))
        count, old = count + len(k), i
    return out


def quality(ts, real, got):
    """Chấm bộ theo dõi trong một cảnh bằng mã vật thể của nhãn. Trả về các số đếm cộng dồn được giữa các cảnh."""
    from scipy.optimize import linear_sum_assignment

    r, g = np.unique(real, return_inverse=True)[1], np.unique(got, return_inverse=True)[1]
    m = np.zeros((r.max() + 1, g.max() + 1))
    np.add.at(m, (r, g), 1)
    row, col = linear_sum_assignment(-m)
    both = m / (m.sum(1)[:, None] + m.sum(0)[None] - m)
    o = np.lexsort((ts, r))
    follow = r[o][1:] == r[o][:-1]
    return {"boxes": len(r), "objects": m.shape[0], "tracks": m.shape[1], "links": int(follow.sum()), "switches": int((follow & (g[o][1:] != g[o][:-1])).sum()),
            "idtp": m[row, col].sum(), "assoc": (m * both).sum(), "pure": m.max(axis=0).sum()}


def summary(q):
    """IDF1, AssA (của HOTA), độ thuần và số lần đổi mã. Không có hộp thừa hay thiếu, nên IDF1 = IDTP / số hộp."""
    return pd.Series({"IDF1": q["idtp"] / q["boxes"], "AssA": q["assoc"] / q["boxes"], "độ thuần": q["pure"] / q["boxes"], "đổi mã": q["switches"],
                      "nối đúng": 1 - q["switches"] / q["links"], "vật thật": q["objects"], "vật theo dõi": q["tracks"]})
