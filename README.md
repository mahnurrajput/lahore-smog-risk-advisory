# Lahore Smog Risk Index & Safe-Activity Advisory System

An end-to-end MLOps system that addresses smog in Lahore. For each air-quality monitoring station in the city, it forecasts smog risk over the next 15 hours, divided into three 5-hour windows. Each window is classified as Safe, Caution, Unhealthy or Hazardous, and the API returns a plain-language advisory rather than a raw concentration value.

> "3–7 PM: Unhealthy — limit outdoor activity. 8 PM–5 AM: Hazardous — stay indoors. This is not medical advice."

The system is an air-quality information tool, not a medical device. Its advisories are not medical advice.

## Architecture

```
OpenAQ + Open-Meteo → validation → feature store (Feast) → training + quality gate (MLflow) → serving API → monitoring + retraining
```

| Layer | Implementation |
|---|---|
| Data | Hourly PM1, PM2.5, particle count, temperature and humidity from 18 Lahore stations ([OpenAQ](https://openaq.org)), combined with city weather from [Open-Meteo](https://open-meteo.com) (CC BY 4.0) |
| Model | A scikit-learn `MultiOutputClassifier` with 3 outputs (one per window) and 4 classes each. A Logistic Regression baseline is compared against XGBoost, and a model is promoted only if it passes a quality gate |
| Orchestration | Apache Airflow for hourly ingestion and the daily retraining decision; Kubeflow Pipelines on Minikube for training and evaluation |
| Serving | Flask with gunicorn in Docker on AWS ECS Fargate, plus a BentoML service |
| Observability | Prometheus and Grafana for API metrics, Evidently for drift detection, CloudWatch for logs |
| Delivery | GitHub Actions for CI/CD, Trivy for security scanning |
| Versioning | Git, DVC (DagsHub and S3 remotes), MLflow tracking and model registry on DagsHub |

## Project status

| Component | Status |
|---|---|
| Repository, configuration, DagsHub and MLflow setup | Complete |
| Data ingestion (OpenAQ, Open-Meteo) | Complete |
| Data validation | Complete |
| Labelling and feature engineering | Complete |
| Feature store, training, evaluation | Complete |
| Serving, orchestration, CI/CD, monitoring | Complete |

## Getting started

Requires Python 3.11. On Windows, use WSL2 or Docker for Airflow and gunicorn.

```bash
python -m venv .venv
source .venv/bin/activate          # PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env               # PowerShell: Copy-Item .env.example .env
```

Set the values in `.env`. This file is excluded from version control and must never be committed. Where each secret is stored: `docs/secrets.md`.

| Variable | Purpose |
|---|---|
| `OPENAQ_API_KEY` | OpenAQ API access |
| `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | DagsHub MLflow tracking (the token is also used for DVC) |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION` | AWS access |
| `APP_ENV` | Runtime environment: `dev` or `prod` |

## Usage

Run from the repository root with the virtual environment active.

```bash
python -m src.data.ingest_openaq --backfill     # station data from OpenAQ
python -m src.data.ingest_weather --backfill    # weather data from Open-Meteo
python -m src.data.merge_data                   # writes data/interim/merged.parquet
python -m src.data.validate                     # validates the merged dataset
python -m pytest tests/                         # runs the test suite
```

## API

Start the Flask API from the repository root. It loads the `@champion` model at start-up, so the `MLFLOW_*` values must be set in `.env`.

```bash
python -m src.serving.app          # http://localhost:5000
```

Save this request as `request.json`. All 23 features are required and times are in UTC.

```json
{
  "station_id": 4527035,
  "timestamp": "2026-11-12T09:00:00Z",
  "features": {
    "pm1": 120.3, "pm25": 182.4, "particle_count_03": 5400,
    "station_temp": 17.2, "station_rh": 78.0,
    "temperature_2m": 16.8, "relative_humidity_2m": 80.0, "dew_point_2m": 13.1,
    "precipitation": 0.0, "wind_speed_10m": 4.1, "wind_dir_sin": -0.77, "wind_dir_cos": 0.64,
    "surface_pressure": 993.2, "cloud_cover": 20, "boundary_layer_height": 310,
    "pm25_lag_1h": 175.0, "pm25_lag_3h": 160.2, "pm25_lag_24h": 140.8,
    "pm25_roll_mean_3h": 170.1, "pm25_roll_mean_24h": 150.3,
    "hour_of_day": 9, "day_of_week": 3, "month": 11
  }
}
```

Call the endpoints:

```bash
curl http://localhost:5000/health
curl http://localhost:5000/model-info
curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" -d @request.json
```

In PowerShell, use `curl.exe` instead of `curl`, and quote the file name: `-d "@request.json"`.

Example responses (the values are illustrative):

`GET /health`

```json
{"status": "ok"}
```

`GET /model-info`

```json
{"model_name": "lahore-smog-risk", "model_version": "3", "run_id": "...", "metrics": {"avg_macro_f1": 0.62}}
```

`POST /predict`

```json
{
  "station_id": 4527035,
  "model_version": "3",
  "forecasts": [
    {"window": "0-5h",   "start": "2026-11-12T10:00:00Z", "end": "2026-11-12T14:00:00Z", "risk_category": "Unhealthy", "confidence": 0.71},
    {"window": "5-10h",  "start": "2026-11-12T15:00:00Z", "end": "2026-11-12T19:00:00Z", "risk_category": "Hazardous", "confidence": 0.64},
    {"window": "10-15h", "start": "2026-11-12T20:00:00Z", "end": "2026-11-13T00:00:00Z", "risk_category": "Hazardous", "confidence": 0.58}
  ],
  "advisory": "3–7 PM: Unhealthy — limit outdoor activity. 8 PM–5 AM: Hazardous — stay indoors. This is not medical advice."
}
```

Errors always have the body `{"error": "<message>"}`. Invalid input (bad JSON, missing or extra fields, wrong types, out-of-range values) returns `400`, for example `{"error": "missing fields in features: pm1"}`. An unexpected server error returns `500`.

## Run with Docker

The API runs with gunicorn in Docker (`docker/Dockerfile.api`). Docker Compose also starts Prometheus and Grafana. Install Docker with Compose, then from the repository root:

```bash
cp .env.example .env                  # then fill in the MLFLOW_* values
docker compose up --build api prometheus grafana
curl http://localhost:5000/health     # PowerShell: curl.exe
docker compose down
```

| Service | Address |
|---|---|
| API | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (first login `admin` / `admin`) |

- The API needs an approved `@champion` model. Without one, the `api` container stops at start-up; see `docker compose logs api`.
- Prometheus scrapes the API's `/metrics` endpoint every 15 s; check http://localhost:9090/targets (see Metrics below).
- `APP_ENV` is `dev` in Docker Compose (debug logging) and `prod` by default in the image. Request payloads are never logged.

## Metrics (Prometheus)

`GET /metrics` returns Prometheus metrics for the Flask API. Every metric has a `model_version` label.

| Metric | Type | Counts |
|---|---|---|
| `requests_total` | Counter | All requests, by `method`, `path` and `status` |
| `errors_total` | Counter | Server failures (HTTP 5xx), by `path` |
| `invalid_requests_total` | Counter | Requests refused as invalid input (HTTP 400) |
| `request_latency_seconds` | Histogram | Time to answer a request, by `path` |

```bash
curl http://localhost:5000/metrics                                                    # PowerShell: curl.exe
curl "http://localhost:9090/api/v1/query?query=sum(requests_total)by(model_version)"  # through Prometheus
```

- `path` is the matched route (`/predict`), or `unmatched` for unknown URLs. Input values never appear in labels.
- Scrapes of `/metrics` are not counted as API traffic.
- The image runs one gunicorn worker, so the default registry is correct. With more workers, use `prometheus_client` multiprocess mode.
- Evidence: `docs/evidence/10.1_metrics.txt`.

## Data versioning (DVC)

Data is versioned with DVC. Git stores only small pointer files (`data/raw.dvc`, `dvc.lock`); the data itself lives in two remotes: `origin` (DagsHub, default) and `s3` (AWS S3).

`data/raw` is tracked with `dvc add`. `dvc.yaml` has one stage, `prepare`, which turns `data/raw` into `data/processed/features.parquet`.

Set the DagsHub credentials once (stored in `.dvc/config.local`, which is never committed):

```bash
dvc remote modify --local origin auth basic
dvc remote modify --local origin user <dagshub-username>
dvc remote modify --local origin password <dagshub-token>
```

Get the data for the current commit:

```bash
git pull
dvc pull                 # downloads data/raw (and outputs) from DagsHub
dvc repro                # rebuilds data/processed/features.parquet if inputs changed
```

Reproduce an older code + data version:

```bash
git checkout <commit-or-tag>
dvc checkout             # or: dvc pull  (if the data is not in your local cache)
dvc repro
```

After changing the raw data:

```bash
dvc add data/raw
dvc repro
git add data/raw.dvc dvc.lock data/.gitignore data/processed/.gitignore
git commit -m "chore(data): update raw data version"
dvc push                 # DagsHub
dvc push -r s3           # S3 (once the s3 remote exists)
```

## Reproducibility demo

Every Git commit pins one exact data version: `data/raw.dvc` stores the MD5 hash of `data/raw`, and DVC uses that hash to fetch the matching files from the remote. Checking out an old commit and running `dvc checkout` / `dvc pull` gives back the code **and** the data exactly as they were.

The demo uses a Git tag that names a known code + data pair:

| Tag | Commit | `data/raw` hash (from `data/raw.dvc`) | Contents |
|---|---|---|---|
| `repro-demo-v1` | `b4ee567` | `d67547b3b2cb879f7ae6204eaf3d3178.dir` | 1,225 files, 12.76 MB: OpenAQ + Open-Meteo backfill from 2025-01-01 |

Before you start, set the DagsHub credentials (see [Data versioning](#data-versioning-dvc)) and commit or stash your local changes. `dvc checkout` replaces the current contents of `data/raw`.

**1. Recover the tagged version:**

```bash
git fetch --tags
git checkout repro-demo-v1          # code as it was at the tag (detached HEAD)
dvc pull data/raw.dvc               # data as it was at the tag
```

**2. Check that the data matches the pinned version:**

```bash
dvc status data/raw.dvc             # expected: "Data and pipelines are up to date."
cat data/raw.dvc                    # md5 must be d67547b3b2cb879f7ae6204eaf3d3178.dir
```

PowerShell: `Get-Content data/raw.dvc`. Count the files with `find data/raw -type f | wc -l` (PowerShell: `(Get-ChildItem data/raw -Recurse -File).Count`). The result should be 1225.

**3. See that the tagged data differs from the current version** (once `data/raw` has been updated after the tag):

```bash
git diff repro-demo-v1 main -- data/raw.dvc    # shows the old and new data hashes
```

**4. Return to the latest version:**

```bash
git checkout main
dvc checkout data/raw.dvc           # or dvc pull if the newer data is not in your cache
```

When the `prepare` stage exists, `dvc repro` after step 1 rebuilds `data/processed/features.parquet` from the recovered data. MLflow runs record the Git commit and the DVC hash, so any logged model can be traced back to the same pair.

Save a screenshot of steps 1 and 2 to `docs/evidence/2.3_reproducibility_demo.png`.

## Resolving .dvc merge conflicts

**Why conflicts happen:** `data/raw.dvc` holds a single hash for the whole `data/raw` folder. If two branches both run `dvc add data/raw`, each commits a different hash on the same line. Git then reports a conflict when the branches are merged, even if each branch only added different files:

```
outs:
<<<<<<< HEAD
- md5: 0ab852370bf0346dccd5fbff86074a3a.dir
  size: 12757686
=======
- md5: 05e4e53c3113f6bc019f87269165dbc1.dir
  size: 12757685
>>>>>>> demo/teammate-b
```

Do **not** fix this by hand-editing the hash. Neither hash describes the combined data.

### Option 1: DVC merge driver (normal case)

The repository's `.gitattributes` sends `*.dvc` files to DVC's merge driver. The driver combines the file lists of both versions into one new hash. Each team member runs this once per clone, because Git config is not committed:

```bash
git config merge.dvc.name "DVC merge driver"
git config merge.dvc.driver "dvc git-hook merge-driver --ancestor %O --our %A --their %B"
```

After that, merge as usual and then sync the workspace:

```bash
git merge <branch>        # data/raw.dvc is merged automatically
dvc pull                  # or dvc checkout, if both versions are in your local cache
dvc push                  # upload the merged data version
```

The driver needs both versions in the local DVC cache. If it reports missing files, run `dvc pull` on each branch first (or `dvc fetch --all-branches`) and merge again.

### Option 2: Manual resolution (when the driver cannot merge)

The driver stops if both branches **changed or deleted the same file**. In that case:

1. Keep one side's `.dvc` file:
   ```bash
   git checkout --ours data/raw.dvc      # or --theirs
   dvc checkout data/raw.dvc
   ```
2. Copy the needed files from the other branch into `data/raw`. Alternatively, re-run ingestion so the folder holds the correct combined data.
3. Re-track the folder and finish the merge:
   ```bash
   dvc add data/raw
   git add data/raw.dvc
   git commit
   dvc push
   ```

The same steps apply to `dvc.lock`. After resolving it, run `dvc repro` so the lock file matches the merged inputs.

### Demo

[`docs/evidence/2.4_dvc_merge_conflict_demo.txt`](docs/evidence/2.4_dvc_merge_conflict_demo.txt) shows the full simulation:

- Two local branches each add a different file to `data/raw`.
- A plain Git merge conflicts on `data/raw.dvc`.
- With the merge driver enabled, the same merge succeeds. The result has 1,227 files, containing both teammates' files.

The demo branches were local only and were deleted afterwards. Nothing from them was pushed.

## Teardown and cleanup (AWS)

Do this when the project ends so nothing keeps costing money. Names are in `docs/aws_deployment.md` and `docs/s3_storage.md`.
Run in order; every command uses region `ap-southeast-2`. Check the result in the console afterwards.

```bash
export AWS_REGION=ap-southeast-2

# 1. ECS: stop the task, then delete the service and cluster
aws ecs update-service --cluster lahore-smog-cluster --service lahore-smog-api --desired-count 0
aws ecs delete-service --cluster lahore-smog-cluster --service lahore-smog-api --force
aws ecs delete-cluster --cluster lahore-smog-cluster

# 2. Task definitions: deregister every revision
for arn in $(aws ecs list-task-definitions --family-prefix lahore-smog-api --query 'taskDefinitionArns[]' --output text); do
  aws ecs deregister-task-definition --task-definition "$arn" > /dev/null
done

# 3. Container images, logs and the secret
aws ecr delete-repository --repository-name lahore-smog-api --force
aws logs delete-log-group --log-group-name /ecs/lahore-smog-api
aws secretsmanager delete-secret --secret-id lahore-smog/dagshub --force-delete-without-recovery

# 4. Network: the security group (after the task is gone)
aws ec2 delete-security-group --group-name lahore-smog-api-sg

# 5. S3: empty and delete the DVC bucket (the data is still in DagsHub)
aws s3 rb s3://lahore-smog-dvc-456 --force
dvc remote remove s3
```

Then, by hand:

1. **IAM:** delete the access keys of user `smog-deployer`, then the user and its policy.
2. **GitHub:** delete the repository secrets `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and `AWS_REGION` (Settings > Secrets and variables > Actions).
3. **DagsHub:** revoke the access token if it was shared (Settings > Tokens).
4. **Laptop:** `minikube delete`, and remove `.env` and `.dvc/config.local` if the machine is shared.
5. **Billing:** after 24 hours, open Billing and Cost Explorer and check that no ECS, ECR, S3 or Secrets Manager charge is still running. Keep the budget alert until then.

Secret names and where they are stored: `docs/secrets.md`.

## Contributing

- `main` must always be deployable (a green CI run on it deploys to ECS). Develop on `feature/<name>` branches and merge through pull requests.
- Ask another contributor to review each pull request, and merge only when CI is green. GitHub does not enforce this yet.
- Keep commits small and focused, using conventional prefixes: `feat:`, `fix:`, `test:`, `docs:`, `chore:`.

## Contributors

Mahnoor, Fatima and Faryal.

## Data licensing and attribution

Air-quality data is provided by OpenAQ. Weather data is provided by Open-Meteo under the CC BY 4.0 licence. Punjab EPA and PAQI figures are used only for manual cross-checks of the results. Full licence notes, project risks and limitations (including that this is **not medical advice**): [`docs/risk_assessment.md`](docs/risk_assessment.md).
