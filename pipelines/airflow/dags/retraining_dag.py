"""Daily retraining DAG (Module 7.3).

ground_truth -> drift_check -> decide -> validate_data -> version_data -> trigger_kfp

- ground_truth: compare past predictions with what actually happened (Module 10.5);
  writes live accuracy and macro-F1 to data/monitoring/performance.csv
- drift_check: Evidently, last 7 days of features vs the training data (Module 10.3);
  the last line it prints (True or False) is kept in XCom
- decide: ShortCircuitOperator. Retraining goes on only if there is drift, OR the latest
  live macro-F1 is below the quality gate minimum, OR it is the weekly retrain day,
  OR the DAG was started by hand. Otherwise every later task is skipped.
- validate_data: schema and quality checks on the merged data (src.data.validate, without
  the freshness filter, because training uses the history). A failed check stops the run,
  so nothing is versioned or trained
- version_data: dvc add data/raw -> dvc repro -> dvc push (DagsHub) -> dvc push -r s3
- trigger_kfp: run_pipeline.py submits the Kubeflow training pipeline with the Git commit
  and DVC data hash (KFP_HOST, default: the host's port-forward on 8888)

Every task runs our code with the project venv (/opt/project-venv), never with
Airflow's own Python environment. The project folder is mounted at PROJECT_DIR.
A failed task is retried twice, five minutes apart.
"""

import csv
import logging
import os
from datetime import datetime, timedelta

import yaml
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import ShortCircuitOperator

PROJECT_DIR = os.environ.get("PROJECT_DIR", "/opt/airflow/project")
PYTHON = "/opt/project-venv/bin/python"
VENV_BIN = "/opt/project-venv/bin"
# from inside the container, "localhost" would be the container itself
KFP_HOST = os.environ.get("KFP_HOST", "http://host.docker.internal:8888")

# The venv goes first on PATH so that the `python` in dvc.yaml is the project's Python
VERSION_DATA = (
    f"cd {PROJECT_DIR} && export PATH={VENV_BIN}:$PATH"
    " && dvc add data/raw && dvc repro && dvc push && dvc push -r s3"
)


RETRIES = {"retries": 2, "retry_delay": timedelta(minutes=5)}


def run_module(module):
    """Bash command that runs `python -m <module>` from the project folder."""
    return f"cd {PROJECT_DIR} && {PYTHON} -m {module}"


def load_yaml(path):
    """Read a YAML file from the project folder."""
    with open(os.path.join(PROJECT_DIR, path), encoding="utf-8-sig") as f:
        return yaml.safe_load(f)


def latest_macro_f1(path):
    """avg_macro_f1 of the last row of performance.csv, or None if there is none yet."""
    if not os.path.exists(path):
        return None
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or not rows[-1]["avg_macro_f1"]:
        return None
    return float(rows[-1]["avg_macro_f1"])


def should_retrain(dag_run, data_interval_end, ti):
    """True if any retraining reason applies (the reasons are logged)."""
    cfg = load_yaml("configs/pipeline_config.yaml")
    minimum = load_yaml("configs/model_params.yaml")["quality_gate"]["min_avg_macro_f1"]
    score = latest_macro_f1(os.path.join(PROJECT_DIR, cfg["paths"]["performance"]))

    checks = {
        "drift": str(ti.xcom_pull(task_ids="drift_check")).strip() == "True",
        "low accuracy": score is not None and score < minimum,
        # a scheduled @daily run starts at data_interval_end (UTC)
        "weekly": data_interval_end.strftime("%A") == cfg["monitoring"]["weekly_retrain_day"],
        "manual": dag_run.run_type == "manual",
    }
    reasons = [name for name, applies in checks.items() if applies]
    logging.info("Live macro-F1: %s (minimum %s). Retraining reasons: %s",
                 score, minimum, reasons or "none")
    return bool(reasons)


with DAG(
    dag_id="retraining_dag",
    description="Daily: ground truth -> drift check -> decide -> validate -> version data -> train",
    schedule="@daily",
    start_date=datetime(2026, 11, 1),
    catchup=False,
    max_active_runs=1,
    default_args=RETRIES,
    tags=["lahore-smog-risk", "retraining"],
) as dag:
    ground_truth = BashOperator(
        task_id="ground_truth",
        bash_command=run_module("src.monitoring.ground_truth"),
    )
    drift_check = BashOperator(
        task_id="drift_check",
        bash_command=run_module("src.monitoring.drift_check"),
    )

    decide = ShortCircuitOperator(
        task_id="decide",
        python_callable=should_retrain,
    )

    validate_data = BashOperator(
        task_id="validate_data",
        bash_command=f"{run_module('src.data.validate')} --no-freshness",
    )
    version_data = BashOperator(
        task_id="version_data",
        bash_command=VERSION_DATA,
    )
    trigger_kfp = BashOperator(
        task_id="trigger_kfp",
        bash_command=f"{run_module('pipelines.kubeflow.run_pipeline')} --host {KFP_HOST}",
    )

    ground_truth >> drift_check >> decide >> validate_data >> version_data >> trigger_kfp
