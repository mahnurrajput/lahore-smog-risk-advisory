"""Hourly ingestion DAG (Module 7.1).

fetch_openaq -> fetch_weather -> merge -> validate -> build_features -> materialize -> batch_predict

- fetch_openaq / fetch_weather: pull the last hours from OpenAQ and Open-Meteo and save
  them to data/raw/ (the ingestion scripts save raw data themselves). Retried on failure.
- merge: station + weather rows -> data/interim/merged.parquet
- validate: pandera schema, ranges, freshness. If validation fails, the run stops here
  (ShortCircuitOperator: every later task is skipped).
- build_features: rebuild data/processed/features.parquet (offline store)
- materialize: newest features -> Feast online store
- batch_predict: online features -> @champion model -> data/predictions/predictions.csv

Every task runs our code with the project venv (/opt/project-venv), never with
Airflow's own Python environment. The project folder is mounted at PROJECT_DIR.
"""

import os
import subprocess
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import ShortCircuitOperator

PROJECT_DIR = os.environ.get("PROJECT_DIR", "/opt/airflow/project")
PYTHON = "/opt/project-venv/bin/python"
FEAST = "/opt/project-venv/bin/feast"


def run_module(module):
    """Bash command that runs `python -m <module>` from the project folder."""
    return f"cd {PROJECT_DIR} && {PYTHON} -m {module}"


def validation_passed():
    """Run src.data.validate; True (continue) only if it exits with code 0."""
    result = subprocess.run([PYTHON, "-m", "src.data.validate"], cwd=PROJECT_DIR)
    return result.returncode == 0


FETCH_RETRIES = {"retries": 3, "retry_delay": timedelta(minutes=5)}

with DAG(
    dag_id="ingestion_dag",
    description="Hourly: fetch -> validate -> features -> materialize -> batch predict",
    schedule="@hourly",
    start_date=datetime(2026, 11, 1),
    catchup=False,
    max_active_runs=1,
    tags=["lahore-smog-risk", "ingestion"],
) as dag:
    fetch_openaq = BashOperator(
        task_id="fetch_openaq",
        bash_command=run_module("src.data.ingest_openaq"),
        **FETCH_RETRIES,
    )
    fetch_weather = BashOperator(
        task_id="fetch_weather",
        bash_command=run_module("src.data.ingest_weather"),
        **FETCH_RETRIES,
    )
    merge = BashOperator(
        task_id="merge",
        bash_command=run_module("src.data.merge_data"),
    )
    validate = ShortCircuitOperator(
        task_id="validate",
        python_callable=validation_passed,
    )
    build_features = BashOperator(
        task_id="build_features",
        bash_command=run_module("src.features.preprocessing"),
    )
    materialize = BashOperator(
        task_id="materialize",
        # feast apply registers the feature view (a fresh container has no registry yet)
        bash_command=(
            f"cd {PROJECT_DIR} && PYTHONPATH={PROJECT_DIR} {FEAST} -c src/feature_store/feature_repo apply"
            f" && {PYTHON} -m src.feature_store.materialize"
        ),
    )
    batch_predict = BashOperator(
        task_id="batch_predict",
        bash_command=run_module("src.serving.batch_predict"),
    )

    fetch_openaq >> fetch_weather >> merge >> validate >> build_features >> materialize >> batch_predict
