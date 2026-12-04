"""Evaluate component (Module 7.2).

Runs src.models.evaluate.evaluate_run on the best candidate from train. That is the
only place the quality gate lives: avg_macro_f1 >= the minimum in
configs/model_params.yaml AND at least as good as the current @champion.
  - passes: the model is registered and @champion moves to it
  - fails:  nothing is registered, the old champion stays (the pipeline still succeeds)

evaluate_run reloads the data through Feast, so the features.parquet from preprocess
is put back at its usual path first.

Output: True if the candidate was promoted.
"""

from kfp import dsl
from kfp.dsl import Dataset, Input

from pipelines.kubeflow.components import ML_IMAGE


@dsl.component(base_image=ML_IMAGE, install_kfp_package=False)
def evaluate(run_id: str, features: Input[Dataset]) -> bool:
    import logging
    import os
    import shutil
    import subprocess

    import mlflow

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("evaluate")
    os.chdir("/app")

    from src.data.ingest_weather import load_config
    from src.models.evaluate import evaluate_run

    cfg = load_config()
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    os.makedirs(os.path.dirname(cfg["paths"]["features"]), exist_ok=True)
    shutil.copy(features.path, cfg["paths"]["features"])
    subprocess.run(
        ["feast", "-c", cfg["feast"]["repo_path"], "apply"],
        check=True, env={**os.environ, "PYTHONPATH": "/app"},
    )

    passed, metrics, version = evaluate_run(run_id, cfg)
    if passed:
        log.info("PROMOTED run %s (avg_macro_f1 %.4f) -> version %s is now @%s",
                 run_id, metrics["avg_macro_f1"], version, cfg["mlflow"]["champion_alias"])
    else:
        log.info("Gate FAILED for run %s (avg_macro_f1 %.4f): champion unchanged",
                 run_id, metrics["avg_macro_f1"])
    return bool(passed)  # the gate compares numpy floats -> numpy.bool_, KFP wants a plain bool
