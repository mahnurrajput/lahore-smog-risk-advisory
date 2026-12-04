"""Kubeflow training pipeline (Module 7.2): preprocess -> train -> evaluate.

Two parameters tie every run to an exact code + data version (filled in by
run_pipeline.py, Module 7.1):
    git_commit = Git commit the pipeline was started from
    dvc_hash   = md5 of data/processed/features.parquet in dvc.lock
A third, optional parameter run_tuning_grid (default True) can be set to False for a
quick run that trains only the baseline + XGBoost (no tuning grid).

All three steps run in the lahore-smog-ml image (docker/Dockerfile.ml) and get the
DagsHub login from the dagshub-credentials Secret. Caching is off, so every run really
pulls the data and retrains.

Compile to YAML (run from the repo root):
    python -m pipelines.kubeflow.pipeline_definition
-> pipelines/kubeflow/compiled_pipeline.yaml, which run_pipeline.py submits to KFP.
"""

from pathlib import Path

from kfp import compiler, dsl, kubernetes

from pipelines.kubeflow.components import SECRET_ENV_VARS, SECRET_NAME
from pipelines.kubeflow.components.evaluate import evaluate
from pipelines.kubeflow.components.preprocess import preprocess
from pipelines.kubeflow.components.train import train

PIPELINE_PACKAGE = Path("pipelines/kubeflow/compiled_pipeline.yaml")


def with_secret_no_cache(task):
    """DagsHub login as env vars from the Secret, and no caching."""
    kubernetes.use_secret_as_env(
        task, secret_name=SECRET_NAME, secret_key_to_env={name: name for name in SECRET_ENV_VARS},
    )
    task.set_caching_options(False)
    return task


@dsl.pipeline(
    name="lahore-smog-risk-training",
    description="dvc pull + Feast offline + time split -> train (MLflow) -> quality gate + @champion",
)
def training_pipeline(git_commit: str = "unknown", dvc_hash: str = "unknown", run_tuning_grid: bool = True):
    prep = with_secret_no_cache(preprocess(dvc_hash=dvc_hash))
    prep.set_display_name("preprocess")

    trained = with_secret_no_cache(train(
        git_commit=git_commit,
        dvc_hash=dvc_hash,
        train_data=prep.outputs["train_data"],
        test_data=prep.outputs["test_data"],
        run_tuning_grid=run_tuning_grid,
    ))
    trained.set_display_name("train")

    evaluated = with_secret_no_cache(evaluate(run_id=trained.output, features=prep.outputs["features"]))
    evaluated.set_display_name("evaluate")


def main():
    compiler.Compiler().compile(training_pipeline, str(PIPELINE_PACKAGE))
    print(f"Compiled {PIPELINE_PACKAGE}")


if __name__ == "__main__":
    main()
