"""Data drift check (Module 10.3).

Compares the features of the last `monitoring.window_days` days (7) with the training data,
using Evidently's data drift report. Prints a summary and, as the LAST line, True or False.
The retraining DAG keeps that last line (see pipelines/airflow/dags/retraining_dag.py).

- Reference = the training rows, cut exactly as in training (src.models.train.time_split).
- Current   = the newest `window_days` days in features.parquet (counted back from its
  newest row, so a quiet ingestion does not make the window empty).
- Calendar features (monitoring.drift_exclude_features) are not checked.
- Drift = at least `monitoring.drift_share_threshold` of the checked features drifted.
- The HTML report is saved to `monitoring.drift_report` (git-ignored).

A drift result is not an error: the exit code is 0 for both True and False.

Run from the repo root:
    python -m src.monitoring.drift_check
    python -m src.monitoring.drift_check --simulate     # demo: shifts the current window
"""

import argparse
from pathlib import Path

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

from src.data.ingest_weather import load_config
from src.models.train import load_model_params, time_split

# --simulate: pollution x3 and drier air, so a demo shows drift whatever the real data does
SIMULATED_SCALE = {"pm1": 3.0, "pm25": 3.0, "particle_count_03": 3.0,
                   "pm25_lag_1h": 3.0, "pm25_lag_3h": 3.0, "pm25_lag_24h": 3.0,
                   "pm25_roll_mean_3h": 3.0, "pm25_roll_mean_24h": 3.0}
SIMULATED_RH_DROP = 30.0


def checked_features(cfg):
    """The features that are compared (all model features except the calendar ones)."""
    skip = set(cfg["monitoring"]["drift_exclude_features"])
    return [name for name in cfg["features"] if name not in skip]


def split_windows(df, cfg, split):
    """(reference, current): training rows, and the newest window_days days."""
    reference, _ = time_split(df, split["test_days"], split["gap_days"])
    newest = df["timestamp"].max()
    current = df[df["timestamp"] > newest - pd.Timedelta(days=cfg["monitoring"]["window_days"])]
    return reference, current


def simulate_drift(current):
    """Return a copy of the current window with a clearly different pollution level."""
    current = current.copy()
    for name, factor in SIMULATED_SCALE.items():
        if name in current:
            current[name] = current[name] * factor
    for name in ("station_rh", "relative_humidity_2m"):
        if name in current:
            current[name] = (current[name] - SIMULATED_RH_DROP).clip(lower=0)
    return current


def check_drift(reference, current, features, share_threshold, report_path=None):
    """Run Evidently. Returns (drift_found, details). Saves the HTML report if a path is given."""
    report = Report(metrics=[DataDriftPreset(columns=features, drift_share=share_threshold)])
    report.run(reference_data=reference[features], current_data=current[features])
    metrics = {m["metric"]: m["result"] for m in report.as_dict()["metrics"]}
    result = {**metrics["DatasetDriftMetric"], **metrics["DataDriftTable"]}

    if report_path:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        report.save_html(str(report_path))

    drifted = sorted(name for name, col in result["drift_by_columns"].items() if col["drift_detected"])
    details = {
        "drift": bool(result["dataset_drift"]),
        "share": float(result["share_of_drifted_columns"]),
        "drifted": drifted,
        "checked": len(features),
        "reference_rows": len(reference),
        "current_rows": len(current),
    }
    return details["drift"], details


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--simulate", action="store_true",
                        help="demo: shift the current window so that drift is found")
    args = parser.parse_args()

    cfg = load_config()
    features = checked_features(cfg)
    df = pd.read_parquet(cfg["paths"]["features"], columns=["timestamp"] + cfg["features"])
    reference, current = split_windows(df, cfg, load_model_params()["split"])
    if current.empty or reference.empty:
        raise SystemExit("drift check needs training rows and recent rows in the features file")
    if args.simulate:
        current = simulate_drift(current)

    drift, d = check_drift(reference, current, features, cfg["monitoring"]["drift_share_threshold"],
                           cfg["monitoring"]["drift_report"])
    print(f"Reference: {d['reference_rows']} training rows "
          f"({reference['timestamp'].min():%Y-%m-%d} to {reference['timestamp'].max():%Y-%m-%d})")
    print(f"Current:   {d['current_rows']} rows "
          f"({current['timestamp'].min():%Y-%m-%d} to {current['timestamp'].max():%Y-%m-%d})"
          + ("  [SIMULATED]" if args.simulate else ""))
    print(f"Drifted features: {len(d['drifted'])} of {d['checked']} "
          f"({d['share']:.0%}; drift at {cfg['monitoring']['drift_share_threshold']:.0%} or more)")
    print("  " + (", ".join(d["drifted"]) or "none"))
    print(f"Report: {cfg['monitoring']['drift_report']}")
    print(drift)  # LAST line: True or False, read by the retraining DAG


if __name__ == "__main__":
    main()
