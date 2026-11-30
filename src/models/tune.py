"""Tune XGBoost over the small grid (Module 5.2).

A simple loop — no GridSearchCV, no Optuna. The grid comes from
configs/model_params.yaml (xgboost_tuning_grid) and its values override the
xgboost defaults in the same file.

Every combination is one MLflow run in the same experiment as train.py, with its
params, test-set metrics and the fitted model. The best run is only reported here;
registering a model and moving @champion happen in evaluate.py (Module 5.3).

Data, time split and metrics are reused from src/models/train.py, so the tuning
runs are directly comparable with the baseline.

Before running:
    dvc repro                                           # writes data/processed/features.parquet
    feast -c src/feature_store/feature_repo apply       # needs PYTHONPATH = repo root

Run from the repo root:
    python -m src.models.tune
"""

import itertools
import logging

import mlflow

from src.data.ingest_weather import load_config
from src.feature_store.offline_store import get_training_data
from src.models.train import (
    build_main,
    load_mlflow_env,
    load_model_params,
    logged_params,
    time_split,
    train_and_log,
    xgboost_params,
)

log = logging.getLogger(__name__)


def grid_combinations(grid):
    """Every combination of the grid values, as a list of override dicts."""
    names = sorted(grid)
    return [dict(zip(names, values)) for values in itertools.product(*(grid[name] for name in names))]


def run_name_for(overrides):
    return "xgboost_tuning_" + "_".join(f"{name}={value}" for name, value in overrides.items())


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

    combinations = grid_combinations(params["xgboost_tuning_grid"])
    log.info("Tuning %d combinations", len(combinations))

    results = []
    for number, overrides in enumerate(combinations, start=1):
        run_name = run_name_for(overrides)
        log.info("[%d/%d] %s", number, len(combinations), run_name)
        run_id, metrics = train_and_log(
            run_name,
            build_main(params, overrides),
            logged_params("xgboost_tuning", xgboost_params(params, overrides), params),
            train, test, cfg,
        )
        log.info("  avg_macro_f1 = %.4f (run %s)", metrics["avg_macro_f1"], run_id)
        results.append({"run_name": run_name, "run_id": run_id, **overrides, **metrics})

    results.sort(key=lambda result: result["avg_macro_f1"], reverse=True)
    log.info("Results, best first:")
    for result in results:
        log.info("  %.4f  %s  (run %s)", result["avg_macro_f1"], result["run_name"], result["run_id"])

    best = results[0]
    log.info("Best: %s with avg_macro_f1 = %.4f (run %s)",
             best["run_name"], best["avg_macro_f1"], best["run_id"])


if __name__ == "__main__":
    main()
