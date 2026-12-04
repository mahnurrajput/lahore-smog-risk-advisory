"""Daily retraining DAG (Module 7.3).

ground_truth -> drift_check -> decide

- ground_truth: compare past predictions with what actually happened (Module 10.5);
  writes live accuracy and macro-F1 to data/monitoring/performance.csv
- drift_check: Evidently, last 7 days of features vs the training data (Module 10.3);
  the last line it prints (True or False) is kept in XCom
- decide: ShortCircuitOperator. Retraining goes on only if there is drift, OR the latest
  live macro-F1 is below the quality gate minimum, OR it is the weekly retrain day,
  OR the DAG was started by hand. Otherwise every later task is skipped.

Every task runs our code with the project venv (/opt/project-venv), never with
Airflow's own Python environment. The project folder is mounted at PROJECT_DIR.
"""

import csv
import logging
import os
from datetime import datetime

import yaml
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import ShortCircuitOperator

PROJECT_DIR = os.environ.get("PROJECT_DIR", "/opt/airflow/project")
PYTHON = "/opt/project-venv/bin/python"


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
    description="Daily: ground truth -> drift check -> decide",
    schedule="@daily",
    start_date=datetime(2026, 11, 1),
    catchup=False,
    max_active_runs=1,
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

    ground_truth >> drift_check >> decide
