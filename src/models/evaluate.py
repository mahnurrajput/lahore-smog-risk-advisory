"""Evaluate a candidate run, apply the quality gate, and promote it (Module 5.3).

Independently re-verifies a candidate's test-set performance -- per-window
macro-F1/accuracy, the average macro-F1 and confusion matrices -- by reloading
its logged model and rebuilding the same deterministic time-based test split
used to train it (configs/model_params.yaml). This does not just trust the
numbers train.py / tune.py already logged for the run.

The quality gate lives ONLY in passes_quality_gate() below: promote only if
avg_macro_f1 >= configs/model_params.yaml quality_gate.min_avg_macro_f1 AND the
candidate is at least as good as the current @champion (if one exists).
governance/model_comparison.py (Module 11.4) reuses this same function.

Registering the model and moving the `champion` alias happen only here --
train.py and tune.py never touch the registry. Promotion uses an MLflow alias,
never a "stage" (see Section 12 of the project plan).

Git commit, DVC hash, Feast repo commit, training duration and the
feature-importance plot are already logged for every run by train.py's
train_and_log(); this module reads them back for the model-selection record
instead of logging them again.

Usage (run_id comes from the log lines printed by train.py / tune.py):
    python -m src.models.evaluate <run_id>
"""

import argparse
import logging

import matplotlib

matplotlib.use("Agg")  # no display in CI / Airflow / Kubeflow pods

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import confusion_matrix

from src.data.ingest_weather import load_config
from src.feature_store.offline_store import get_training_data
from src.models.train import compute_metrics, load_mlflow_env, load_model_params, time_split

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


def register_and_promote(run_id, name, alias):
    """Register the run's model and move the alias to it. Returns the new version."""
    model_version = mlflow.register_model(f"runs:/{run_id}/model", name)
    MlflowClient().set_registered_model_alias(name, alias, model_version.version)
    return model_version.version


def evaluate_run(run_id, cfg=None, params=None):
    """Evaluate one candidate run and promote it if it passes the quality gate.

    Returns (passed, metrics, promoted_version_or_None).
    """
    cfg = cfg or load_config()
    params = params or load_model_params()
    name = cfg["mlflow"]["registered_model_name"]
    alias = cfg["mlflow"]["champion_alias"]

    metrics, matrices = recompute_candidate(run_id, cfg, params)
    warn_if_metrics_disagree(run_id, metrics["avg_macro_f1"])

    champion_score = current_champion_score(name, alias)
    passed = passes_quality_gate(
        metrics["avg_macro_f1"], champion_score, params["quality_gate"]["min_avg_macro_f1"],
    )

    with mlflow.start_run(run_id=run_id):
        log_confusion_matrices(matrices)
        mlflow.log_metric("quality_gate_passed", int(passed))
        if champion_score is not None:
            mlflow.log_metric("champion_avg_macro_f1_at_evaluation", champion_score)

    version = None
    if passed:
        version = register_and_promote(run_id, name, alias)
        log.info("PROMOTED run %s to %s@%s (version %s)", run_id, name, alias, version)
    else:
        log.info(
            "Gate FAILED for run %s: avg_macro_f1=%.4f, champion=%s, min=%.4f",
            run_id, metrics["avg_macro_f1"], champion_score, params["quality_gate"]["min_avg_macro_f1"],
        )
    return passed, metrics, version


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", help="MLflow run id of the candidate model (printed by train.py / tune.py)")
    args = parser.parse_args()

    load_mlflow_env()
    cfg = load_config()
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    passed, metrics, version = evaluate_run(args.run_id, cfg)

    log.info("avg_macro_f1 = %.4f", metrics["avg_macro_f1"])
    for label in [w["label"] for w in cfg["labels"]["windows"]]:
        log.info(
            "  %s: macro_f1=%.4f accuracy=%.4f",
            label, metrics[f"macro_f1_{label}"], metrics[f"accuracy_{label}"],
        )
    log.info("Quality gate %s", "PASSED -> promoted to version " + version if passed else "FAILED -> champion unchanged")


if __name__ == "__main__":
    main()
