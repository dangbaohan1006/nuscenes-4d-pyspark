"""Dữ liệu và thước đo dùng chung cho các notebook học máy. Định nghĩa giống hệt 04_ml.ipynb để so sánh công bằng."""
import numpy as np
from pyspark.sql import functions as F

import nuscenes_features as nf

SETS = {
    "L": ["dist", "log_n_lidar", "lidar_height", "lidar_top", "lidar_major", "lidar_minor", "lidar_intensity", "lidar_intensity_std"],
    "R": ["log_n_radar", "radar_rcs", "radar_rcs_max", "radar_speed", "radar_speed_max", "radar_moving_ratio"],
    "C": ["cam_visible"] + nf.CAMERA_FEATURES,
    "M": [f"on_{k}" for k in nf.MapIndex.LAYERS] + ["on_lane", "on_connector", "dist_center"],
}
CONFIGS = {"L": "L", "L+R": "LR", "L+R+C": "LRC", "L+R+C+M": "LRCM"}
CONFIGS = {name: [f for s in sets for f in SETS[s]] for name, sets in CONFIGS.items()}
CLASSES = ["car", "truck", "bus", "trailer", "construction_vehicle", "pedestrian", "motorcycle", "bicycle", "traffic_cone", "barrier"]
VI = {"car": "xe con", "truck": "xe tải", "bus": "xe buýt", "trailer": "rơ moóc", "construction_vehicle": "xe công trình", "pedestrian": "người đi bộ",
      "motorcycle": "xe máy", "bicycle": "xe đạp", "traffic_cone": "cọc tiêu", "barrier": "rào chắn"}
K = len(CLASSES)
EVERYTHING = CONFIGS["L+R+C+M"]


def load(spark, gold):
    """Bảng đặc trưng đã lọc, mọi đặc trưng là số thực, y là số thứ tự lớp."""
    index = F.create_map(*[x for i, c in enumerate(CLASSES) for x in (F.lit(c), F.lit(float(i)))])
    return (spark.read.parquet(f"{gold}/object_features").filter("usable")
            .withColumns({"log_n_lidar": F.log1p("n_lidar"), "log_n_radar": F.log1p("n_radar"),
                          "dist_center": F.coalesce("dist_center", F.lit(50.0)), "y": index[F.col("label")]})
            .withColumns({c: F.coalesce(F.col(c).cast("double"), F.lit(0.0)) for c in EVERYTHING})
            .select("annotation_token", "scene", "split", "label", "y", *EVERYTHING))


def confusion_by_scene(pred):
    """{cảnh: ma trận nhầm lẫn K x K}, hàng là lớp thật, cột là lớp dự đoán."""
    out = {}
    for r in pred.groupBy("scene", "y", "prediction").count().collect():
        out.setdefault(r.scene, np.zeros((K, K)))[int(r.y), int(r.prediction)] = r["count"]
    return out


def f1_scores(m):
    """F1 từng lớp. Lớp không có mẫu thật nào thì để trống."""
    tp, real, said = np.diagonal(m, axis1=-2, axis2=-1), m.sum(-1), m.sum(-2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(real > 0, 2 * tp / (real + said), np.nan)


def macro(m):
    return np.nanmean(f1_scores(m), axis=-1)


def accuracy(m):
    return np.trace(m) / m.sum()
