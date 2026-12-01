"""Train the models (Module 5.1: Logistic Regression baseline, 5.2: XGBoost main model).

One model = MultiOutputClassifier with 3 outputs (risk_0_5h, risk_5_10h, risk_10_15h),
each with 4 classes (0 Safe, 1 Caution, 2 Unhealthy, 3 Hazardous).

Steps:
    1. Training data from the Feast offline store (station_id, timestamp, 23 features, 3 labels).
    2. Split by time (configs/model_params.yaml): test = last 14 days, 1-day gap before it.
    3. Train the baseline: MultiOutputClassifier(Pipeline([StandardScaler(), LogisticRegression()])).
    4. Train the main model: MultiOutputClassifier(XGBClassifier()) with the defaults from
       configs/model_params.yaml. Tuning over the small grid lives in src/models/tune.py.
    5. Metrics on the test set: macro-F1 and accuracy per window + average macro-F1.
    6. Log params, metrics and the model to DagsHub MLflow (experiment from pipeline_config.yaml).
       Registering the model and @champion happen only in evaluate.py (Module 5.3).

MLflow credentials come from env vars MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME,
MLFLOW_TRACKING_PASSWORD (or the local .env file).

Before running:
    dvc pull                                            # or: dvc repro
    feast -c src/feature_store/feature_repo apply       # needs PYTHONPATH = repo root

Run from the repo root:
    python -m src.models.train
"""

import logging
import os
import subprocess
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display in CI / Airflow / Kubeflow pods

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data.ingest_weather import load_config
from src.feature_store.offline_store import get_training_data

log = logging.getLogger(__name__)

MODEL_PARAMS_PATH = Path("configs/model_params.yaml")
MLFLOW_ENV_VARS = ["MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"]
DVC_LOCK_PATH = Path("dvc.lock")


def load_model_params(path=MODEL_PARAMS_PATH):
    with open(path, encoding="utf-8-sig") as f:
        return yaml.safe_load(f)


def load_mlflow_env(path=Path(".env")):
    """Copy the MLFLOW_* values from .env into the environment, unless already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name, _, value = line.partition("=")
        if name in MLFLOW_ENV_VARS and not os.environ.get(name):
            os.environ[name] = value.strip().strip("\"'")


def git_commit():
    """Current git commit hash, or None if git is unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
        )
        return result.stdout.strip() or None
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None


def dvc_hash(output_path, lock_path=DVC_LOCK_PATH):
    """md5 hash of a dvc.yaml stage output, read from dvc.lock. None if not tracked yet."""
    if not lock_path.exists():
        return None
    with open(lock_path, encoding="utf-8-sig") as f:
        lock = yaml.safe_load(f) or {}
    for stage in lock.get("stages", {}).values():
        for out in stage.get("outs", []):
            if out.get("path") == str(output_path):
                return out.get("md5")
    return None


def feast_repo_commit(repo_path):
    """Latest git commit that touched the Feast feature repo, or None."""
    try:
        result = subprocess.run(
            ["git", "log", "-1", "--format=%H", "--", str(repo_path)],
            capture_output=True, text=True, check=True,
        )
        return result.stdout.strip() or None
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None


def log_feature_importance(model, feature_names):
    """Log a feature-importance bar chart, averaged over the per-window estimators.

    Skipped when no per-window estimator exposes feature_importances_ (the
    Logistic Regression baseline doesn't; XGBoost does).
    """
    importances = [est.feature_importances_ for est in model.estimators_
                    if hasattr(est, "feature_importances_")]
    if not importances:
        return
    avg_importance = np.mean(importances, axis=0)
    order = np.argsort(avg_importance)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([feature_names[i] for i in order], avg_importance[order])
    ax.set_xlabel("Average feature importance (across the 3 windows)")
    ax.set_title("Feature importance")
    fig.tight_layout()
    mlflow.log_figure(fig, "feature_importance.png")
    plt.close(fig)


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


def xgboost_params(params, overrides=None):
    """XGBoost defaults from model_params.yaml, with the tuning values on top."""
    return {**params["xgboost"], **(overrides or {}), "random_state": params["random_state"]}


def build_main(params, overrides=None):
    """MultiOutputClassifier(XGBClassifier()) — one XGBoost per window.

    XGBClassifier encodes the 4 class codes itself, so a window that is missing a
    class in the training slice still trains.
    """
    return MultiOutputClassifier(XGBClassifier(**xgboost_params(params, overrides)))


def logged_params(model_type, model_params, params):
    """Model parameters plus the split settings, as logged to MLflow."""
    return {
        "model_type": model_type,
        "test_days": params["split"]["test_days"],
        "gap_days": params["split"]["gap_days"],
        **model_params,
    }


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


def train_and_log(run_name, model, model_params, train, test, cfg):
    """Train and evaluate in one MLflow run; log params, metrics and the model.

    Also logs the git commit, DVC data hash, Feast repo commit, training
    duration and a feature-importance plot (when the model has one) on every
    run, so any run can be promoted (src/models/evaluate.py) and still be
    fully traceable.

    Returns (run_id, metrics).
    """
    with mlflow.start_run(run_name=run_name) as run:
        start = time.time()
        metrics = train_and_evaluate(model, train, test, cfg)
        duration_seconds = time.time() - start

        mlflow.log_params(model_params)
        mlflow.log_params({
            "train_rows": len(train),
            "test_rows": len(test),
            "train_end": train["timestamp"].max(),
            "test_start": test["timestamp"].min(),
            "git_commit": git_commit() or "unknown",
            "dvc_hash": dvc_hash(cfg["paths"]["features"]) or "unknown",
            "feast_repo_commit": feast_repo_commit(cfg["feast"]["repo_path"]) or "unknown",
        })
        mlflow.log_metrics(metrics)
        mlflow.log_metric("training_duration_seconds", duration_seconds)

        X_example = test[cfg["features"]].head(5)
        mlflow.sklearn.log_model(model, "model",
                                 signature=infer_signature(X_example, model.predict(X_example)))
        log_feature_importance(model, cfg["features"])
    return run.info.run_id, metrics


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    params = load_model_params()
    load_mlflow_env()
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    df = get_training_data(cfg)
    train, test = time_split(df, params["split"]["test_days"], params["split"]["gap_days"])
    log.info("Train: %d rows (until %s), test: %d rows (from %s)",
             len(train), train["timestamp"].max(), len(test), test["timestamp"].min())

    for label in [w["label"] for w in cfg["labels"]["windows"]]:
        counts = train[label].value_counts().sort_index().to_dict()
        log.info("Train class balance %s: %s", label, counts)

    baseline_params = logged_params(
        "logistic_regression",
        {"random_state": params["random_state"], **params["logistic_regression"]},
        params,
    )
    main_params = logged_params("xgboost", xgboost_params(params), params)

    runs = [
        ("baseline_logistic_regression", build_baseline(params), baseline_params),
        ("xgboost", build_main(params), main_params),
    ]
    for run_name, model, model_params in runs:
        run_id, metrics = train_and_log(run_name, model, model_params, train, test, cfg)
        log.info("%s -> run %s", run_name, run_id)
        for name, value in metrics.items():
            log.info("  %s = %.4f", name, value)


if __name__ == "__main__":
    main()
