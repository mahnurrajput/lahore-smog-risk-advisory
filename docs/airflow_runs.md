# Airflow: manual, scheduled and triggered runs (Module 7.3)

| Type | What starts it | What runs |
|---|---|---|
| Scheduled | Airflow, every hour | `ingestion_dag` |
| Scheduled | Airflow, every day | `retraining_dag` (retrains only if `decide` passes) |
| Manual | A person, from the UI or command line | Either DAG |
| Triggered | The `trigger_kfp` task of `retraining_dag` | Kubeflow training pipeline |

Start Airflow with `docker compose up --build` (UI: http://localhost:8080).

## Scheduled runs

`ingestion_dag` runs hourly: fetch, merge, validate, build features, materialize and
batch predict. If validation fails, the later tasks are skipped.

`retraining_dag` runs daily:
`ground_truth -> drift_check -> decide -> validate_data -> version_data -> trigger_kfp`

`validate_data` runs the same checks as the hourly ingestion (without the freshness filter). If it fails,
nothing is versioned or trained. Every task in this DAG is retried twice, five minutes apart.

`decide` lets the run continue if at least one of these is true:

| Reason | Rule |
|---|---|
| drift | `drift_check` printed `True` as its last line |
| low accuracy | latest `avg_macro_f1` in `data/monitoring/performance.csv` is below `quality_gate.min_avg_macro_f1` (`configs/model_params.yaml`) |
| weekly | the run starts on `monitoring.weekly_retrain_day` (`configs/pipeline_config.yaml`), in UTC |
| manual | the run was started by hand |

Otherwise `version_data` and `trigger_kfp` are skipped. The `decide` log shows the
live macro-F1 and the reasons. A missing `performance.csv` does not count as low accuracy.

## Manual runs

In the UI, open `retraining_dag` and press **Trigger DAG**, or run:

```bash
docker compose exec airflow airflow dags trigger retraining_dag
```

A manual run always passes `decide`. `ground_truth` and `drift_check` run first and
must succeed. A paused DAG must be unpaused before the run starts.

## Triggered training run

1. `version_data`: `dvc add data/raw`, `dvc repro`, `dvc push`, `dvc push -r s3`.
2. `trigger_kfp`: `python -m pipelines.kubeflow.run_pipeline`, which passes the Git
   commit and DVC data hash to Kubeflow.

The task only submits the run. A green `trigger_kfp` does not mean training succeeded:
check the run in the Kubeflow UI. A new model becomes `@champion` only if it passes the
quality gate (`src/models/evaluate.py`). Deploying it stays manual.

## Before a retraining run

- `src/monitoring/ground_truth.py` (10.5) and `src/monitoring/drift_check.py` (10.3) exist.
- The DVC remotes work from the container: DagsHub login in `.dvc/config.local`, and
  the `s3` remote (9.4) with AWS credentials.
- Kubeflow is running and port-forwarded (see `kubeflow_setup.md`):
  `kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8888:80`.
  Set `KFP_HOST` if it is not at `http://host.docker.internal:8888`.

## Known limits

- The Kubeflow image contains `dvc.lock`. If `version_data` changes the data, the image
  must be rebuilt and reloaded, or `preprocess` rejects the run.
- The DAG does not commit the new `data/raw.dvc` and `dvc.lock` to Git. Commit them by
  hand so the data version can be recovered later.
