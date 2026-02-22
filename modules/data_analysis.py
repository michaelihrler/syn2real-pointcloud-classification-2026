# %%
# Jupyter Notebook: Point Cloud Analysis – Diameter, Depth und Point Count

import os
import numpy as np
import open3d as o3d
import pandas as pd
from modules.config import DATA_DIR, REPORT_DIR

# --- Helper ---
# --- Helper ---
def analyze_ply(ply_path):
    """Berechnet realistischen max. Durchmesser basierend auf Bounding Box."""
    pcd = o3d.io.read_point_cloud(ply_path)
    points = np.asarray(pcd.points)
    if len(points) == 0:
        return None

    # Bounding Box im Objektkoordinatensystem
    bbox = pcd.get_axis_aligned_bounding_box()
    extents = bbox.get_extent()

    max_diameter = np.max(extents)

    # Depth im Kamerakoordinatssystem
    depth_values = points[:, 2]

    analysis = {
        "num_points": len(points),
        "max_diameter": max_diameter,
        "depth_min": depth_values.min(),
        "depth_max": depth_values.max(),
        "depth_mean": depth_values.mean(),
        "depth_median": np.median(depth_values),
        "depth_std": depth_values.std()
    }
    return analysis


# --- Analyse ---
records = []
classes = sorted(os.listdir(os.path.join(DATA_DIR, "real")))
for cls in classes:
    if not os.path.isdir(os.path.join(DATA_DIR, "real", cls)):
        continue

    # Reihenfolge: real, dann synthetic für dieselbe Klasse
    for dataset_type in ["syntheticblabla"]:
        data_dir = os.path.join(DATA_DIR, dataset_type)
        cls_path = os.path.join(data_dir, cls)
        if not os.path.exists(cls_path):
            continue
        ply_files = [f for f in os.listdir(cls_path) if f.endswith(".ply")]

        for ply_file in ply_files:
            ply_path = os.path.join(cls_path, ply_file)
            stats = analyze_ply(ply_path)
            if stats is None:
                continue
            stats.update({
                "dataset": dataset_type,
                "class": cls,
                "filename": ply_file
            })
            records.append(stats)

# --- DataFrame ---
df = pd.DataFrame(records)

# --- Statistik pro Klasse und Dataset ---
summary_records = []
for (dataset, cls), grp in df.groupby(["dataset", "class"]):
    summary_records.append({
        "dataset": dataset,
        "class": cls,
        "num_samples": len(grp),
        "points_mean": grp["num_points"].mean(),
        "points_median": grp["num_points"].median(),
        "points_min": grp["num_points"].min(),
        "points_max": grp["num_points"].max(),
        "points_std": grp["num_points"].std(),
        "diameter_min": grp["max_diameter"].min(),
        "diameter_max": grp["max_diameter"].max(),
        "diameter_median": grp["max_diameter"].median(),
        "diameter_mean": grp["max_diameter"].mean(),
        "depth_min": grp["depth_min"].min(),
        "depth_max": grp["depth_max"].max(),
        "depth_mean": grp["depth_mean"].mean(),
        "depth_median": grp["depth_median"].median(),
        "depth_std": grp["depth_std"].mean()
    })

summary_df = pd.DataFrame(summary_records).round(2)

# --- Export als Markdown ---
out_path = os.path.join(REPORT_DIR, "pcd_stats.md")
summary_df.to_markdown(out_path, index=False)
print(f"✅ Ergebnisse gespeichert in: {out_path}")