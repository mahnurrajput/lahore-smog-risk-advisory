"""Train component (Module 7.2).

Trains the Logistic Regression baseline, the XGBoost main model and every XGBoost
tuning combination (configs/model_params.yaml), all logged to DagsHub MLflow with
the same functions as src/models/train.py and src/models/tune.py.
run_tuning_grid=False skips the tuning grid (quick run: baseline + XGBoost only,
~15 min instead of ~75 min for the whole pipeline).

The pod has no .git folder, so train.py logs the git_commit param as "unknown".
The pipeline's git_commit and dvc_hash parameters are therefore also set as MLflow
tags on every run, which ties each run to the exact code + data version.

Output: the run_id with the best avg_macro_f1 (the candidate for evaluate).
Nothing is registered here: that happens only in evaluate.
"""

from kfp import dsl
from kfp.dsl import Dataset, Input

from pipelines.kubeflow.components import ML_IMAGE


@dsl.component(base_image=ML_IMAGE, install_kfp_package=False)
def train(
    git_commit: str,
    dvc_hash: str,
    train_data: Input[Dataset],
    test_data: Input[Dataset],
    run_tuning_grid: bool = True,
) -> str:
    import logging
    import os

    import mlflow
    import pandas as pd

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("train")
    os.chdir("/app")

    from src.data.ingest_weather import load_config
    from src.models.train import (
        build_baseline,
        build_main,
        load_model_params,
        logged_params,
        train_and_log,
        xgboost_params,
    )
    from src.models.tune import grid_combinations, run_name_for

    cfg = load_config()
    params = load_model_params()
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    train_df = pd.read_parquet(train_data.path)
    test_df = pd.read_parquet(test_data.path)

    candidates = [
        ("baseline_logistic_regression", build_baseline(params),
         logged_params("logistic_regression",
                       {"random_state": params["random_state"], **params["logistic_regression"]}, params)),
        ("xgboost", build_main(params), logged_params("xgboost", xgboost_params(params), params)),
    ]
    grid = grid_combinations(params["xgboost_tuning_grid"]) if run_tuning_grid else []
    for overrides in grid:
        candidates.append((run_name_for(overrides), build_main(params, overrides),
                           logged_params("xgboost_tuning", xgboost_params(params, overrides), params)))

    tags = {"pipeline_git_commit": git_commit, "pipeline_dvc_hash": dvc_hash, "trained_by": "kubeflow"}
    best_run_id, best_score = None, -1.0
    for number, (run_name, model, model_params) in enumerate(candidates, start=1):
        run_id, metrics = train_and_log(run_name, model, model_params, train_df, test_df, cfg)
        for name, value in tags.items():
            mlflow.MlflowClient().set_tag(run_id, name, value)
        log.info("[%d/%d] %s: avg_macro_f1 = %.4f (run %s)",
                 number, len(candidates), run_name, metrics["avg_macro_f1"], run_id)
        if metrics["avg_macro_f1"] > best_score:
            best_run_id, best_score = run_id, metrics["avg_macro_f1"]

    log.info("Best candidate: run %s with avg_macro_f1 = %.4f", best_run_id, best_score)
    return best_run_id
