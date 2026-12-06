"""Ground-truth tracking (Module 10.5), step 1: find the predictions whose windows have ended.

For every prediction in data/predictions/predictions.csv from the last `monitoring.window_days`
days (7), check whether what PM2.5 actually did in its 3 forecast windows is known yet.
A prediction is scorable only when all 3 windows have ended AND enough readings exist
(labels.min_readings_per_window). Others are "pending", never guessed.

Actual PM2.5 = data/interim/merged.parquet, written by the hourly ingestion DAG.

Run from the repo root:
    python -m src.monitoring.ground_truth
    python -m src.monitoring.ground_truth --now 2026-11-16T00:00:00Z    # as of a past time
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data.ingest_weather import load_config
from src.features.risk_labeling import MERGED_PATH, add_window_labels, load_thresholds


def find_scorable(preds, merged, cfg, now):
    """Split the last window_days of predictions into (scored, pending).

    A prediction is scorable once all 3 of its windows have ended and enough readings exist,
    which is the case when risk_labeling.py can give the actual category of every window.
    `scored` has the actual categories in columns `<label>_actual`; `pending` has none.

    preds:  predictions.csv (station_id, timestamp, model_version, risk_* class codes)
    merged: actual hourly data with station_id, timestamp (UTC) and pm25
    now:    the moment to score as of (UTC)
    """
    entity = cfg["feast"]["entity"]
    label_cols = [w["label"] for w in cfg["labels"]["windows"]]
    start = now - pd.Timedelta(days=cfg["monitoring"]["window_days"])

    preds = preds.copy()
    preds["timestamp"] = pd.to_datetime(preds["timestamp"], utc=True)
    preds = preds[(preds["timestamp"] > start) & (preds["timestamp"] <= now)]

    # The actual category of each window, from the real PM2.5 (missing = <NA> = not scorable yet)
    actual = add_window_labels(merged[[entity, "timestamp", cfg["labels"]["source_column"]]],
                               load_thresholds(), cfg["labels"])
    actual = actual[[entity, "timestamp"] + label_cols].rename(columns={c: f"{c}_actual" for c in label_cols})

    joined = preds.merge(actual, on=[entity, "timestamp"], how="left")
    scorable = joined[[f"{c}_actual" for c in label_cols]].notna().all(axis=1)
    return joined[scorable], joined[~scorable]


def parse_now(text):
    """--now as a UTC Timestamp (default: the current time)."""
    now = pd.Timestamp(text) if text else pd.Timestamp(datetime.now(timezone.utc))
    return now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--now", help="as of this UTC time, e.g. 2026-11-16T00:00:00Z (demo; default: now)")
    now = parse_now(parser.parse_args().now)

    cfg = load_config()
    pred_path = Path(cfg["paths"]["predictions"])
    if not pred_path.exists():
        print(f"No predictions yet ({pred_path} does not exist). Nothing to check.")
        return
    if not Path(MERGED_PATH).exists():
        raise SystemExit(f"{MERGED_PATH} is missing: run the ingestion DAG (merge step) first")

    scored, pending = find_scorable(pd.read_csv(pred_path), pd.read_parquet(MERGED_PATH), cfg, now)
    print(f"Last {cfg['monitoring']['window_days']} days up to {now:%Y-%m-%d %H:%M} UTC: "
          f"{len(scored)} predictions have ended windows, {len(pending)} are still pending")


if __name__ == "__main__":
    main()
