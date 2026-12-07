"""Ground-truth tracking (Module 10.5): how good were our past predictions?

For every prediction in data/predictions/predictions.csv from the last `monitoring.window_days`
days (7), find what PM2.5 actually did in the 3 forecast windows, turn it into the actual risk
category with src/features/risk_labeling.py (the same code that made the training labels), and
compare. Writes one row to data/monitoring/performance.csv and one run to the MLflow
experiment "monitoring". The retraining DAG reads `avg_macro_f1` from the last row.

- Actual PM2.5 = data/interim/merged.parquet, written by the hourly ingestion DAG.
- A prediction is scored only when all 3 windows have ended AND enough readings exist
  (labels.min_readings_per_window). Others are counted as "pending", never guessed.
- No predictions, or none scorable yet: nothing is written and the exit code is 0.
- MLflow is best effort: if it cannot be reached, the CSV row is still written.

Run from the repo root:
    python -m src.monitoring.ground_truth
    python -m src.monitoring.ground_truth --now 2026-11-16T00:00:00Z    # score as of a past time
"""

import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.ingest_weather import load_config
from src.features.risk_labeling import MERGED_PATH, add_window_labels, load_thresholds
from src.models.train import compute_metrics, load_mlflow_env

log = logging.getLogger(__name__)


def csv_columns(label_cols):
    """Columns of performance.csv, in order."""
    return (
        ["computed_at", "window_start", "window_end", "n_scored", "n_pending", "model_versions"]
        + [f"macro_f1_{label}" for label in label_cols]
        + [f"accuracy_{label}" for label in label_cols]
        + ["avg_macro_f1", "avg_accuracy"]
    )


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


def score_predictions(preds, merged, cfg, now):
    """Compare past predictions with what happened. Returns a result dict, or None if nothing is scorable."""
    label_cols = [w["label"] for w in cfg["labels"]["windows"]]
    start = now - pd.Timedelta(days=cfg["monitoring"]["window_days"])

    scored, pending = find_scorable(preds, merged, cfg, now)
    if scored.empty:
        return None

    y_true = scored[[f"{c}_actual" for c in label_cols]].to_numpy(dtype=int)
    y_pred = scored[label_cols].to_numpy(dtype=int)
    metrics = compute_metrics(y_true, y_pred, label_cols)
    metrics["avg_accuracy"] = float(np.mean([metrics[f"accuracy_{c}"] for c in label_cols]))

    return {
        "computed_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window_start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window_end": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_scored": len(scored),
        "n_pending": len(pending),
        "model_versions": ",".join(sorted(scored["model_version"].astype(str).unique())),
        **{k: float(v) for k, v in metrics.items()},
    }


def append_row(row, path, label_cols):
    """Append one row to performance.csv (writes the header if the file is new)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row])[csv_columns(label_cols)].to_csv(path, mode="a", header=not path.exists(), index=False)


def log_to_mlflow(row, cfg, label_cols):
    """One run in the "monitoring" experiment: the numbers as metrics, the window as params."""
    import mlflow

    load_mlflow_env()
    mlflow.set_experiment(cfg["mlflow"]["monitoring_experiment_name"])
    with mlflow.start_run(run_name=f"live-{row['computed_at']}"):
        mlflow.log_params({
            "window_start": row["window_start"], "window_end": row["window_end"],
            "model_versions": row["model_versions"],
        })
        mlflow.log_metrics({
            "n_scored": row["n_scored"], "n_pending": row["n_pending"],
            "avg_macro_f1": row["avg_macro_f1"], "avg_accuracy": row["avg_accuracy"],
            **{f"macro_f1_{c}": row[f"macro_f1_{c}"] for c in label_cols},
            **{f"accuracy_{c}": row[f"accuracy_{c}"] for c in label_cols},
        })


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--now", help="score as of this UTC time, e.g. 2026-11-16T00:00:00Z (demo; default: now)")
    args = parser.parse_args()
    now = pd.Timestamp(args.now) if args.now else pd.Timestamp(datetime.now(timezone.utc))
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")

    cfg = load_config()
    label_cols = [w["label"] for w in cfg["labels"]["windows"]]
    pred_path, perf_path = Path(cfg["paths"]["predictions"]), cfg["paths"]["performance"]

    if not pred_path.exists():
        print(f"No predictions yet ({pred_path} does not exist). Nothing to score.")
        return
    if not Path(MERGED_PATH).exists():
        raise SystemExit(f"{MERGED_PATH} is missing: run the ingestion DAG (merge step) first")

    row = score_predictions(pd.read_csv(pred_path), pd.read_parquet(MERGED_PATH), cfg, now)
    if row is None:
        print(f"No prediction from the last {cfg['monitoring']['window_days']} days can be scored yet "
              "(its 15-hour windows have not ended, or readings are missing). Nothing written.")
        return

    append_row(row, perf_path, label_cols)
    print(f"Scored {row['n_scored']} predictions ({row['n_pending']} still pending), "
          f"model version(s) {row['model_versions']}, window {row['window_start']} to {row['window_end']}")
    for label in label_cols:
        print(f"  {label}: macro-F1 {row[f'macro_f1_{label}']:.3f}, accuracy {row[f'accuracy_{label}']:.3f}")
    print(f"avg macro-F1 {row['avg_macro_f1']:.3f}, avg accuracy {row['avg_accuracy']:.3f} -> {perf_path}")

    try:
        log_to_mlflow(row, cfg, label_cols)
        print(f"Logged to the MLflow experiment '{cfg['mlflow']['monitoring_experiment_name']}'")
    except Exception as error:  # best effort: the CSV row (what the DAG reads) is already saved
        log.warning("MLflow logging failed (%s); the performance.csv row was written", type(error).__name__)


if __name__ == "__main__":
    main()
