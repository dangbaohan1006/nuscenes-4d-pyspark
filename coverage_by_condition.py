"""So sánh độ phủ cảm biến giữa mưa và khô, đêm và ngày (câu hỏi nghiên cứu 1).

So tỷ lệ thô dễ sai: cảnh mưa có thể chứa nhiều xe ở xa hơn cảnh khô. Script này so các phương tiện
CÙNG LỚP và CÙNG KHOẢNG CÁCH (chuẩn hóa trực tiếp), trong cùng một khu vực. Khoảng tin cậy 95% lấy bằng
bootstrap theo cảnh, vì các hộp trong một cảnh không độc lập với nhau.

Chạy:  .venv\\Scripts\\python.exe -X utf8 coverage_by_condition.py
"""
import numpy as np
import pandas as pd
from pyspark.sql import functions as F

from nuscenes_env import LAKE, get_spark

VEHICLES = ["car", "truck", "bus", "trailer", "construction_vehicle"]
PAIRS = [("Boston: mưa so với khô", "boston-seaport", "is_rain", None),
         ("Holland Village: đêm so với ngày (không mưa)", "singapore-hollandvillage", "is_night", "is_rain"),
         ("Queenstown: đêm so với ngày (không mưa)", "singapore-queenstown", "is_night", "is_rain")]


def matrix(df, column, scenes, strata):
    return (df.pivot_table(index="scene", columns="stratum", values=column, aggfunc="sum", fill_value=0)
            .reindex(index=scenes, columns=strata, fill_value=0).to_numpy(float))


def gap(n, k, a, b):
    """Chênh lệch tỷ lệ (điểm phần trăm) giữa hai nhóm cảnh a và b, cùng trọng số cho mọi lớp và khoảng cách."""
    na, nb, ka, kb = n[a].sum(0), n[b].sum(0), k[a].sum(0), k[b].sum(0)
    both = (na > 0) & (nb > 0)
    w = (na + nb)[both]
    return 100 * np.average(ka[both] / na[both] - kb[both] / nb[both], weights=w)


def main():
    spark = get_spark("coverage_by_condition")
    counts = (spark.read.parquet(f"{LAKE}/gold/object_features").filter(F.col("label").isin(VEHICLES))
              .withColumn("near", F.least((F.col("dist") / 10).cast("int"), F.lit(7)))
              .groupBy("location", "scene", "is_rain", "is_night", F.concat_ws("_", "label", "near").alias("stratum"))
              .agg(F.count("*").alias("boxes"), F.sum(F.expr("int(n_lidar > 0)")).alias("lidar"),
                   F.sum(F.expr("int(n_radar > 0)")).alias("radar")).toPandas())
    spark.stop()

    rng, rows = np.random.default_rng(0), []
    for name, location, flag, exclude in PAIRS:
        d = counts[(counts.location == location) & (True if exclude is None else ~counts[exclude])]
        scenes, strata = sorted(d.scene.unique()), sorted(d.stratum.unique())
        on = d.groupby("scene")[flag].first().reindex(scenes).to_numpy(bool)
        a, b, n = np.where(on)[0], np.where(~on)[0], matrix(d, "boxes", scenes, strata)
        for sensor in ("lidar", "radar"):
            k = matrix(d, sensor, scenes, strata)
            boot = [gap(n, k, rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(1000)]
            low, high = np.percentile(boot, [2.5, 97.5])
            rows.append({"so sánh": name, "số cảnh": f"{len(a)} / {len(b)}", "cảm biến": sensor,
                         "chênh lệch thô": 100 * (k[a].sum() / n[a].sum() - k[b].sum() / n[b].sum()),
                         "cùng lớp và khoảng cách": gap(n, k, a, b), "95% từ": low, "đến": high})
    print(pd.DataFrame(rows).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
