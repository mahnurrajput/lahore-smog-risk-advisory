"""Hourly ingestion DAG (Module 7.1).

fetch_openaq -> fetch_weather -> merge

- fetch_openaq / fetch_weather: pull the last hours from OpenAQ and Open-Meteo and save
  them to data/raw/ (the ingestion scripts save raw data themselves). Retried on failure.
- merge: station + weather rows -> data/interim/merged.parquet

Every task runs our code with the project venv (/opt/project-venv), never with
Airflow's own Python environment. The project folder is mounted at PROJECT_DIR.
"""

import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT_DIR = os.environ.get("PROJECT_DIR", "/opt/airflow/project")
PYTHON = "/opt/project-venv/bin/python"


def run_module(module):
    """Bash command that runs `python -m <module>` from the project folder."""
    return f"cd {PROJECT_DIR} && {PYTHON} -m {module}"


FETCH_RETRIES = {"retries": 3, "retry_delay": timedelta(minutes=5)}

with DAG(
    dag_id="ingestion_dag",
    description="Hourly: fetch -> merge",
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

    fetch_openaq >> fetch_weather >> merge
