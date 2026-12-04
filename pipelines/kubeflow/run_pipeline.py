"""Submit the Kubeflow pipeline to KFP (Module 7.1; called by the retraining DAG, 7.3).

Submits pipelines/kubeflow/compiled_pipeline.yaml (built by pipeline_definition.py, 7.2)
with two parameters, so every training run is tied to an exact code + data version:
    git_commit = current Git commit
    dvc_hash   = md5 of data/processed/features.parquet from dvc.lock

KFP runs on Minikube. Make the KFP UI/API reachable first, e.g.:
    kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8888:80
From inside the Airflow container use http://host.docker.internal:8888.

Run from the repo root:
    python -m pipelines.kubeflow.run_pipeline                       # host from KFP_HOST
    python -m pipelines.kubeflow.run_pipeline --host http://localhost:8888
"""

import argparse
import logging
import os
from pathlib import Path

import kfp

from src.data.ingest_weather import load_config
from src.models.train import dvc_hash, git_commit

log = logging.getLogger(__name__)

PIPELINE_PACKAGE = Path("pipelines/kubeflow/compiled_pipeline.yaml")
DEFAULT_HOST = "http://localhost:8888"


def pipeline_arguments(cfg=None):
    """The pipeline parameters: current git commit and DVC hash of features.parquet."""
    cfg = cfg or load_config()
    return {
        "git_commit": git_commit() or "unknown",
        "dvc_hash": dvc_hash(cfg["paths"]["features"]) or "unknown",
    }


def submit(host, arguments, package=PIPELINE_PACKAGE):
    """Submit one run of the compiled pipeline; returns the KFP run id."""
    if not Path(package).exists():
        raise FileNotFoundError(f"{package} not found: compile it with pipeline_definition.py first")
    client = kfp.Client(host=host)
    run = client.create_run_from_pipeline_package(
        str(package),
        arguments=arguments,
        run_name=f"retrain-{arguments['git_commit'][:7]}",
        experiment_name=load_config()["mlflow"]["experiment_name"],
    )
    return run.run_id


def main():
    parser = argparse.ArgumentParser(description="Submit the training pipeline to Kubeflow Pipelines")
    parser.add_argument("--host", default=os.environ.get("KFP_HOST", DEFAULT_HOST),
                        help="KFP endpoint (default: env KFP_HOST or %(default)s)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    arguments = pipeline_arguments()
    log.info("Submitting %s to %s with %s", PIPELINE_PACKAGE, args.host, arguments)
    run_id = submit(args.host, arguments)
    log.info("Submitted KFP run %s", run_id)


if __name__ == "__main__":
    main()
