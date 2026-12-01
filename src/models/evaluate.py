"""Evaluate a candidate run: per-window metrics, average macro-F1, confusion matrices (Module 5.3).

Independently re-verifies a candidate's test-set performance -- per-window
macro-F1/accuracy, the average macro-F1 and confusion matrices -- by reloading
its logged model and rebuilding the same deterministic time-based test split
used to train it (configs/model_params.yaml). This does not just trust the
numbers train.py / tune.py already logged for the run.

The quality gate lives ONLY in passes_quality_gate() below: promote only if
avg_macro_f1 >= configs/model_params.yaml quality_gate.min_avg_macro_f1 AND the
candidate is at least as good as the current @champion (if one exists).
governance/model_comparison.py (Module 11.4) reuses this same function.
"""

import logging

import matplotlib

matplotlib.use("Agg")  # no display in CI / Airflow / Kubeflow pods

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import confusion_matrix

from src.feature_store.offline_store import get_training_data
from src.models.train import compute_metrics, time_split

log = logging.getLogger(__name__)

CLASS_NAMES = ["Safe", "Caution", "Unhealthy", "Hazardous"]
CLASS_CODES = list(range(len(CLASS_NAMES)))
METRIC_MATCH_TOLERANCE = 1e-6


def recompute_candidate(run_id, cfg, params):
    """Reload the candidate's fitted model and recompute it on its own test split.

    Returns (metrics, confusion_matrices), independent of whatever train.py /
    tune.py logged for this run_id.
    """
    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")

    df = get_training_data(cfg)
    _, test = time_split(df, params["split"]["test_days"], params["split"]["gap_days"])
    feature_cols = cfg["features"]
    label_cols = [w["label"] for w in cfg["labels"]["windows"]]

    y_true = test[label_cols].to_numpy(dtype=int)
    y_pred = model.predict(test[feature_cols])

    metrics = compute_metrics(y_true, y_pred, label_cols)
    matrices = {
        label: confusion_matrix(y_true[:, i], y_pred[:, i], labels=CLASS_CODES)
        for i, label in enumerate(label_cols)
    }
    return metrics, matrices


def warn_if_metrics_disagree(run_id, recomputed_avg_macro_f1):
    """Flag it if the recomputed avg_macro_f1 does not match what the run already logged.

    Same model, same deterministic split -> they should always match; a mismatch
    would mean the run_id's logged metrics can't be trusted.
    """
    logged = MlflowClient().get_run(run_id).data.metrics.get("avg_macro_f1")
    if logged is not None and abs(logged - recomputed_avg_macro_f1) > METRIC_MATCH_TOLERANCE:
        log.warning(
            "Run %s: recomputed avg_macro_f1 (%.4f) != logged value (%.4f)",
            run_id, recomputed_avg_macro_f1, logged,
        )


def current_champion_score(name, alias):
    """avg_macro_f1 of the current @champion, or None if there isn't one yet."""
    try:
        version = MlflowClient().get_model_version_by_alias(name, alias)
    except MlflowException:
        return None
    return MlflowClient().get_run(version.run_id).data.metrics.get("avg_macro_f1")


def passes_quality_gate(candidate_avg_macro_f1, champion_avg_macro_f1, min_avg_macro_f1):
    """The ONLY place the promotion rule lives.

    True if the candidate clears the minimum average macro-F1 AND is at least
    as good as the current champion (no champion yet -> that half always passes).
    """
    meets_minimum = candidate_avg_macro_f1 >= min_avg_macro_f1
    beats_champion = champion_avg_macro_f1 is None or candidate_avg_macro_f1 >= champion_avg_macro_f1
    return meets_minimum and beats_champion


def log_confusion_matrices(matrices):
    """Log each window's confusion matrix as a small heatmap artifact."""
    for label, matrix in matrices.items():
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
        ax.set_yticks(range(len(CLASS_NAMES)))
        ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(label)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, matrix[i, j], ha="center", va="center")
        fig.tight_layout()
        mlflow.log_figure(fig, f"confusion_matrix_{label}.png")
        plt.close(fig)
