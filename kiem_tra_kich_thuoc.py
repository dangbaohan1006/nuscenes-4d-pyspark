"""Kích thước hộp trong nhãn có lọt vào mô hình qua vùng cắt ảnh không? Học nhanh trên 140 cảnh, chấm trên 150 cảnh validation."""
import time, numpy as np, pandas as pd, pyarrow.dataset as ds, xgboost as xgb
from nuscenes_ml import CLASSES, EVERYTHING, K, macro, f1_scores
import nuscenes_upgrade as nu
L = "lake"; rd = lambda p, c: ds.dataset(p, format="parquet", partitioning="hive").to_table(columns=c).to_pandas()
raw = [c for c in EVERYTHING if not c.startswith("log_")] + ["n_lidar", "n_radar"]
g = rd(f"{L}/gold/object_features", ["annotation_token", "scene", "split", "label", "usable"] + raw); g = g[g.usable].copy()
g["log_n_lidar"], g["log_n_radar"], g["dist_center"] = np.log1p(g.n_lidar), np.log1p(g.n_radar), g.dist_center.fillna(50.0)
tr = np.random.default_rng(0).permutation(np.unique(g.scene[g.split == "train"]))[:140]; g = g[(g.split == "val") | g.scene.isin(tr)]
CNN = [f"cnn_{i}" for i in range(K)]
f = pd.read_parquet(f"{L}/upgrade_khung/features", columns=["annotation_token"] + nu.DETAIL + CNN)
d = g.merge(f, on="annotation_token").merge(rd(f"{L}/silver/objects", ["annotation_token", "length", "width", "height"]), on="annotation_token")
d["px_h"], d["px_w"] = np.log(d.height / d.dist.clip(1)), np.log(np.sqrt(d.length * d.width) / d.dist.clip(1));      # gần đúng cỡ hộp trên ảnh
y = d.label.map({c: i for i, c in enumerate(CLASSES)}).to_numpy(int); t = (d.split == "train").to_numpy(); w = (t.sum() / np.bincount(y[t], minlength=K)) ** .75
B = EVERYTHING + nu.DETAIL
for name, c in (("LiDAR+radar+màu+bản đồ", B), ("  + cỡ hộp trên ảnh (gần đúng)", B + ["px_h", "px_w"]), ("  + kích thước hộp 3D", B + ["length", "width", "height"]), ("  + CNN", B + CNN), ("chỉ khoảng cách + cỡ hộp trên ảnh", ["dist", "px_h", "px_w"])):
    s = time.time(); X = d[c].astype("f4").fillna(0).to_numpy()
    b = xgb.train({"objective": "multi:softprob", "num_class": K, "eta": .3, "max_depth": 8, "min_child_weight": 5, "subsample": .7, "colsample_bytree": .8, "tree_method": "hist", "nthread": 4, "seed": 1}, xgb.QuantileDMatrix(X[t], y[t], weight=w[y[t]]), 25)
    h = b.inplace_predict(X[~t]).argmax(1); m = np.zeros((K, K)); np.add.at(m, (y[~t], h), 1); print(f"{name:34s} macro-F1 {macro(m):.3f}  ({time.time() - s:.0f} giây)", flush=True)
