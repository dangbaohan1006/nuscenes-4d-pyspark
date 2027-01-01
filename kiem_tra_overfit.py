"""Kiểm tra mô hình nâng cấp có overfitting hay rò rỉ dữ liệu không."""
import sys, time
import numpy as np, pandas as pd, pyarrow.dataset as ds, xgboost as xgb
from nuscenes_ml import CLASSES, VI, EVERYTHING, K, macro, f1_scores
import nuscenes_upgrade as nu
L = "lake"; rd = lambda p, c: ds.dataset(p, format="parquet", partitioning="hive").to_table(columns=c).to_pandas()
raw = [c for c in EVERYTHING if not c.startswith("log_")] + ["n_lidar", "n_radar"]
g = rd(f"{L}/gold/object_features", ["annotation_token", "scene", "split", "label", "usable"] + raw); g = g[g.usable].copy()
g["log_n_lidar"], g["log_n_radar"], g["dist_center"] = np.log1p(g.n_lidar), np.log1p(g.n_radar), g.dist_center.fillna(50.0)
f = pd.read_parquet(f"{L}/upgrade_khung/features"); T = [c for c in f.columns if c.startswith("t_")]; CNN = [f"cnn_{i}" for i in range(K)]
d = g.merge(f, on="annotation_token"); ALL = EVERYTHING + nu.DETAIL + CNN + T
d["y"] = d.label.map({c: i for i, c in enumerate(CLASSES)}).astype(int); X = d[ALL].astype("f4").fillna(0).to_numpy(); Y = d.y.to_numpy()
tr = (d.split == "train").to_numpy()
def cm(y, h): m = np.zeros((K, K)); np.add.at(m, (y, h), 1); return m
b = xgb.Booster(model_file=f"{L}/upgrade_khung/model_3.json"); b.set_param({"nthread": 4})
P = b.inplace_predict(X); h = P.argmax(1)
v = pd.read_parquet(f"{L}/upgrade_khung/pred.parquet", columns=["annotation_token", "h4"]).set_index("annotation_token").h4
print("dự đoán tính lại khớp file đã lưu:", (v.loc[d.annotation_token[~tr]].to_numpy() == h[~tr]).mean().round(5))
print(f"F1 train {macro(cm(Y[tr], h[tr])):.3f} | F1 validation {macro(cm(Y[~tr], h[~tr])):.3f}  (mô hình cuối, học trên đủ train)")
c = d[CNN].to_numpy().argmax(1); has = d[CNN].to_numpy().sum(1) > .5
print(f"CNN một mình: train ngoài phần học {macro(cm(Y[tr & has], c[tr & has])):.3f} | validation {macro(cm(Y[~tr & has], c[~tr & has])):.3f}")
# F1 tính lại theo cách khác, nhãn lấy thẳng từ silver
s = rd(f"{L}/silver/objects", ["annotation_token", "label", "is_night", "is_rain", "location", "num_lidar_pts", "visibility", "dist", "instance_token"]).set_index("annotation_token")
q = d.loc[~tr, ["annotation_token", "scene"]].join(s, on="annotation_token"); q["h"] = np.array(CLASSES)[h[~tr]]
r = []
for k in CLASSES:
    a, e, o = (q.label == k), (q.h == k), None; r.append(2 * (a & e).sum() / (a.sum() + e.sum()))
print("F1 tính lại từ nhãn gốc:", round(float(np.mean(r)), 4)); print("đoán đúng theo vật thể (đa số khung):", round(float((q.assign(ok=q.h == q.label).groupby("instance_token").ok.mean() > .5).mean()), 3), "| số vật thể", q.instance_token.nunique())
F = lambda m: macro(cm(Y[~tr][m], h[~tr][m])); A = lambda m: (Y[~tr][m] == h[~tr][m]).mean()
for name, m in {"Boston": q.location.str.startswith("boston"), "Singapore": ~q.location.str.startswith("boston"), "ngày": ~q.is_night, "đêm": q.is_night, "khô": ~q.is_rain, "mưa": q.is_rain, "dưới 5 điểm LiDAR": q.num_lidar_pts < 5, "từ 5 điểm": q.num_lidar_pts >= 5, "dưới 30 m": q.dist < 30, "từ 50 m": q.dist >= 50}.items():
    m = m.to_numpy(bool); print(f"  {name:18s} {m.sum():7,d} hộp  macro-F1 {F(m):.3f}  accuracy {A(m):.3f}")
for vis, m in q.groupby("visibility").groups.items():
    m = q.index.isin(m); print(f"  độ nhìn thấy {vis}: {m.sum():,} hộp, macro-F1 {F(m):.3f}")
acc = q.assign(ok=q.h == q.label).groupby("scene").ok.mean(); print("accuracy theo cảnh:", acc.quantile([0, .05, .25, .5, .75, 1]).round(3).to_dict())
# xáo nhãn theo vật thể rồi học lại: nếu quy trình có rò rỉ, F1 vẫn cao
rng = np.random.default_rng(0); inst = d.instance_token.to_numpy(); u = pd.Series(Y).groupby(inst).first()
idx = np.flatnonzero(tr); keep = idx[np.isin(d.scene.to_numpy()[idx], rng.permutation(np.unique(d.scene[tr]))[:140])]
uu = pd.unique(inst[keep]); fake = pd.Series(rng.permutation(u.loc[uu].to_numpy()), index=uu)
for name, y in (("nhãn thật", Y[keep]), ("nhãn xáo trộn", fake.loc[inst[keep]].to_numpy())):
    t = time.time(); n = np.bincount(y, minlength=K); w = (len(y) / n) ** .75
    z = xgb.train({"objective": "multi:softprob", "num_class": K, "eta": .3, "max_depth": 8, "min_child_weight": 5, "subsample": .7, "colsample_bytree": .6, "tree_method": "hist", "nthread": 4}, xgb.QuantileDMatrix(X[keep], y, weight=w[y]), 25)
    e = z.inplace_predict(X[~tr]).argmax(1); print(f"học 140 cảnh, {name}: F1 validation {macro(cm(Y[~tr], e)):.3f} ({time.time() - t:.0f} giây)")
q.assign(p=P[~tr].max(1)).to_parquet("lake/upgrade_khung/kiem_tra.parquet")
