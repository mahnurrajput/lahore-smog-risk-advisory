"""Daily retraining DAG (Module 7.3).

ground_truth -> drift_check

- ground_truth: compare past predictions with what actually happened (Module 10.5);
  writes live accuracy and macro-F1 to data/monitoring/performance.csv
- drift_check: Evidently, last 7 days of features vs the training data (Module 10.3);
  the last line it prints (True or False) is kept in XCom

Every task runs our code with the project venv (/opt/project-venv), never with
Airflow's own Python environment. The project folder is mounted at PROJECT_DIR.
"""

import os
from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT_DIR = os.environ.get("PROJECT_DIR", "/opt/airflow/project")
PYTHON = "/opt/project-venv/bin/python"


def run_module(module):
    """Bash command that runs `python -m <module>` from the project folder."""
    return f"cd {PROJECT_DIR} && {PYTHON} -m {module}"


with DAG(
    dag_id="retraining_dag",
    description="Daily: ground truth -> drift check",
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

    ground_truth >> drift_check
