"""Write frontend/data/stations.json: the latest complete feature row of each station.

Run from the repo root (needs data/processed/features.parquet):
    python frontend/export_snapshot.py
"""

import json

import pandas as pd
import yaml

with open("configs/pipeline_config.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

features = cfg["features"]
names = {s["id"]: s["name"] for s in cfg["openaq"]["stations"]}
rows = pd.read_parquet("data/processed/features.parquet").dropna(subset=features)
latest = rows.sort_values("timestamp").groupby("station_id").tail(1)

stations = [
    {
        "station_id": int(row["station_id"]),
        "name": names[int(row["station_id"])],
        "timestamp": row["timestamp"].strftime("%Y-%m-%dT%H:%M:%SZ"),
        "features": {name: round(float(row[name]), 4) for name in features},
    }
    for _, row in latest.iterrows()
    if int(row["station_id"]) in names
]
stations.sort(key=lambda s: (s["timestamp"], s["name"]), reverse=True)

with open("frontend/data/stations.json", "w", encoding="utf-8", newline="\n") as f:
    json.dump(stations, f, indent=1)
print(f"{len(stations)} stations, newest reading {stations[0]['timestamp']}")
