"""Train the models (Module 5.1: Logistic Regression baseline).

One model = MultiOutputClassifier with 3 outputs (risk_0_5h, risk_5_10h, risk_10_15h),
each with 4 classes (0 Safe, 1 Caution, 2 Unhealthy, 3 Hazardous).

Steps:
    1. Training data from the Feast offline store (station_id, timestamp, 23 features, 3 labels).
    2. Split by time (configs/model_params.yaml): test = last 14 days, 1-day gap before it.
    3. Train the baseline: MultiOutputClassifier(Pipeline([StandardScaler(), LogisticRegression()])).
    4. Metrics on the test set: macro-F1 and accuracy per window + average macro-F1.

Before running:
    dvc pull                                            # or: dvc repro
    feast -c src/feature_store/feature_repo apply       # needs PYTHONPATH = repo root

Run from the repo root:
    python -m src.models.train
"""

import logging
from pathlib import Path

import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.ingest_weather import load_config
from src.feature_store.offline_store import get_training_data

log = logging.getLogger(__name__)

MODEL_PARAMS_PATH = Path("configs/model_params.yaml")


def load_model_params(path=MODEL_PARAMS_PATH):
    with open(path, encoding="utf-8-sig") as f:
        return yaml.safe_load(f)


def time_split(df, test_days, gap_days):
    """Split by time: test = the last test_days, train = everything before the gap.

    Rows inside the gap are dropped, so training labels (which look 15 hours ahead)
    never overlap with the test period.
    """
    test_start = df["timestamp"].max() - pd.Timedelta(days=test_days)
    train_end = test_start - pd.Timedelta(days=gap_days)
    train = df[df["timestamp"] < train_end].reset_index(drop=True)
    test = df[df["timestamp"] >= test_start].reset_index(drop=True)
    return train, test


def build_baseline(params):
    """MultiOutputClassifier(Pipeline([StandardScaler(), LogisticRegression()]))."""
    lr = LogisticRegression(**params["logistic_regression"], random_state=params["random_state"])
    return MultiOutputClassifier(Pipeline([("scaler", StandardScaler()), ("model", lr)]))


def compute_metrics(y_true, y_pred, label_cols):
    """macro-F1 and accuracy per window, and the main score avg_macro_f1."""
    metrics = {}
    for i, label in enumerate(label_cols):
        metrics[f"macro_f1_{label}"] = f1_score(y_true[:, i], y_pred[:, i], average="macro", zero_division=0)
        metrics[f"accuracy_{label}"] = accuracy_score(y_true[:, i], y_pred[:, i])
    metrics["avg_macro_f1"] = sum(metrics[f"macro_f1_{label}"] for label in label_cols) / len(label_cols)
    return metrics


def train_and_evaluate(model, train, test, cfg):
    """Fit on train, return the test-set metrics."""
    feature_cols = cfg["features"]
    label_cols = [w["label"] for w in cfg["labels"]["windows"]]
    # Labels are stored as nullable Int64; sklearn needs plain int
    model.fit(train[feature_cols], train[label_cols].astype(int))
    y_pred = model.predict(test[feature_cols])
    return compute_metrics(test[label_cols].to_numpy(dtype=int), y_pred, label_cols)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    params = load_model_params()

    df = get_training_data(cfg)
    train, test = time_split(df, params["split"]["test_days"], params["split"]["gap_days"])
    log.info("Train: %d rows (until %s), test: %d rows (from %s)",
             len(train), train["timestamp"].max(), len(test), test["timestamp"].min())

    metrics = train_and_evaluate(build_baseline(params), train, test, cfg)
    for name, value in metrics.items():
        log.info("%s = %.4f", name, value)


if __name__ == "__main__":
    main()
