# Lahore Smog Risk Index & Safe-Activity Advisory System: Project Report

Team: Mahnoor, Fatima and Faryal. MLOps course project, December 2026.
A LaTeX version of this report with the same content is in `docs/report/submission/` (PDF: `report.pdf`).

## 1. Introduction

For each of 18 monitoring stations in Lahore, the system predicts the PM2.5 risk for the next 15 hours in three 5-hour windows (0 to 5 h, 5 to 10 h, 10 to 15 h). Each window is one of four classes: **Safe, Caution, Unhealthy, Hazardous**. The API returns the three categories and an advisory, for example "3-7 PM: Unhealthy - limit outdoor activity", always followed by "This is not medical advice."

The project is not about the best possible accuracy. It is about building the whole life cycle correctly:

- hourly ingestion of real station and weather data, with validation;
- a feature store (Feast), versioned data (DVC) and tracked experiments (MLflow on DagsHub);
- training on Kubeflow, with a quality gate that decides whether a model may become the `@champion`;
- a Flask API on AWS ECS Fargate and on Kubernetes, with Prometheus, Grafana, CloudWatch and drift detection;
- a daily retraining decision, CI/CD with security scans, and a documented rollback.

The report states clearly which results come from live operation and which are backtests or replays.

## 2. System architecture

![Architecture and deployment](docs/architecture_diagram.png)

Numbered flows in the figure:

1. **Hourly ingestion.** The Airflow `ingestion_dag` fetches OpenAQ and Open-Meteo data, merges it by UTC hour and validates it. A station with no recent reading is skipped.
2. **Features.** Feature engineering builds the 23 past-only features and the three labels and writes `features.parquet`, the Feast offline store. `materialize` copies the newest row of each station to the online store.
3. **Models.** A Kubeflow run reads the offline store, trains the Logistic Regression baseline and XGBoost, and logs them to MLflow on DagsHub. Only a model that passes the quality gate gets the `@champion` alias; `batch_predict` and the API load that alias.
4. **Daily decision.** The `retraining_dag` scores past predictions, runs the drift check and decides. If needed it versions the data (DVC) and starts a Kubeflow run.
5. **Delivery.** A push runs CI and the Trivy scans. The Deploy workflow builds the image, pushes it to ECR and deploys it to ECS through the GitHub Environment `production`. No required reviewer is configured yet, so a green CI run on `main` deploys automatically.
6. **Run on AWS.** ECS Fargate pulls the image from ECR. The DagsHub token comes from Secrets Manager.
7. **Use.** A client sends `POST /predict` to the public IP of the ECS task and receives the three categories and the advisory text.
8. **Observe.** The container logs go to CloudWatch. Locally, Prometheus and Grafana watch the same API contract. The raw data is mirrored to DagsHub and S3 with DVC.

| Layer | What it does | Implementation |
|---|---|---|
| Data ingestion | Hourly station readings and weather | OpenAQ API v3 (18 stations), Open-Meteo (Lahore), merged by UTC hour; pandera validation; raw files versioned with DVC (DagsHub and S3 remotes) |
| Features | Feature engineering and storage | 23 past-only features, 3 window labels from 5-hour PM2.5 averages; Feast offline store (parquet) and online store (SQLite) |
| Training | Train, evaluate, promote | Kubeflow Pipelines on Minikube; Logistic Regression baseline and XGBoost in a `MultiOutputClassifier`; MLflow tracking and registry on DagsHub |
| Serving | Predictions | Flask with gunicorn in Docker on ECS Fargate; Kubernetes on Minikube (3 replicas); BentoML service; hourly `batch_predict` |
| Monitoring | Health, drift, accuracy | Prometheus and Grafana (alert), CloudWatch Logs, Evidently drift check, ground-truth tracking |
| Delivery | CI/CD and security | GitHub Actions: lint, tests, Docker build, Trivy scans, automatic deploy to ECS |

The workflow below shows how a change moves through the system. A code push is checked and deployed; a new model comes from the daily retraining decision, not from a push.

![Workflow: push, CI, train, gate, deploy, monitor, retrain](docs/workflow_diagram.png)

**Design decisions.** No leakage (features use the present and past, labels the future, the test set is the last period). A model is promoted by moving the `champion` alias, and a rollback moves it back. Rollbacks are started by hand, and a new model reaches the running API only after a restart. Secrets stay outside Git, and a test fails the build if one is committed. Every training run records the Git commit and the DVC data hash.

## 3. Data, labels and features

| Source | Use | Licence and terms |
|---|---|---|
| OpenAQ API v3 | PM1, PM2.5, particle count, temperature and humidity from 18 allowlisted stations | OpenAQ passes on provider data; each provider sets its own licence. Free API key, 60 requests per minute and 2,000 per hour. Used for non-commercial coursework and credited as the source |
| Open-Meteo | 9 weather variables for one point in Lahore (31.5204, 74.3587) | **CC BY 4.0, free for non-commercial use. Weather data by [Open-Meteo.com](https://open-meteo.com/).** |
| Punjab EPA, PAQI | Manual cross-checks only | No code and no stored data |
| US EPA 2024 PM2.5 breakpoints | Class boundaries (`configs/risk_thresholds.yaml`) | Our own grouping into 4 classes |

- The feature table has 151,122 hourly rows from 27 May 2025 to 6 December 2026. Weather data starts in January 2025. All timestamps are stored in UTC and converted to Pakistan time only when the advisory text is written.
- **Labels:** the category of the average PM2.5 over 5 future hours, for three windows, using US EPA 2024 breakpoints grouped into four classes: Safe up to 35.4, Caution 35.5 to 55.4, Unhealthy 55.5 to 125.4, Hazardous 125.5 and above (ug/m3). A window needs at least 3 of 5 readings. These are 24-hour breakpoints applied to 5-hour averages, which is an approximation.
- **Features (23):** recent history (lags and rolling means of PM2.5), calendar (hour, day of week, month), sine and cosine of wind direction, and station and weather variables observed at time t.
- PM10 and modelled gases are not used: only 1 of 22 stations reports PM10.

**Station availability.** On 7 December 2026 only 9 of the 18 stations had recent data. Eight stopped reporting between 19 and 26 November (the OpenAQ API itself shows the same last reading), and most of the others stopped on 5 December. The pipeline's freshness rule (skip a station with no reading for 7 days) handled this as designed. For one station, Kahna Hospital, OpenAQ shows readings to 5 December while our stored data stops on 30 November; we did not find the cause.

## 4. Implementation, step by step

### Step 1: Repository, CI and branch rules
The repository has a fixed structure (`src/`, `configs/`, `tests/`, `dags/`, `docs/`). GitHub Actions runs `ruff` and `pytest` and builds the Docker image on every push and pull request. The team merges through pull requests with CI checks; branch protection is not enabled on `main`, so this is a working rule that GitHub does not enforce.

A failed CI gate happened during the project: lint errors failed the run and the Docker build was skipped (`docs/evidence/8.1_ci_fail.txt`).

![CI passing on a pull request](docs/evidence/8.1_ci_pass.png)

### Step 2: Data versioning with DVC
Raw data is tracked with DVC and stored on two remotes (DagsHub and S3), so a code version and the matching data version can always be restored. The reproducibility demo checks out an old commit, pulls its data and shows the same data hash.

![DVC reproducibility demo](docs/evidence/2.3_reproducibility_demo.png)

### Step 3: Hourly ingestion
The Airflow `ingestion_dag` runs every hour: `fetch_openaq`, `fetch_weather`, `merge`, then `validate` (pandera checks ranges and freshness; a failed validation skips the later tasks), then `build_features`, `materialize` and `batch_predict`. On the full merged history the checks passed, after dropping 1,993 of 182,449 rows with missing values (`docs/evidence/10.0_data_validation.txt`).

![The ingestion DAG in Airflow](docs/evidence/7.1_ingestion_dag.png)

### Step 4: Labels, features and the feature store
Risk labelling turns future 5-hour averages into the four classes. The first labelling run turned 176,967 merged rows into 161,104 labelled rows, and every class has at least 5% of the rows in every window. Feature engineering uses only the past. Feast serves the same features offline (for training) and online (for prediction), and tests check the columns, the number of rows, missing values and that retrieved values match the input.

![Class balance of the labels](docs/evidence/3.1_class_balance.png)

![Feast offline retrieval tests passing](docs/evidence/4.2_offline_retrieval.png)

### Step 5: Training, tuning and tracking
Two models are trained: a Logistic Regression baseline and XGBoost, tuned over a small grid (learning rate, depth, number of trees). Every run is logged to MLflow on DagsHub with its metrics, the Git commit and the DVC data hash. The best tuned XGBoost (learning rate 0.1, depth 3, 300 trees) scored 0.449 average macro-F1 and became the first champion.

![MLflow experiment on DagsHub](docs/evidence/5.2_tuning_runs.png)

### Step 6: The Kubeflow pipeline
Training runs as a Kubeflow pipeline on Minikube with three steps: preprocess, train and evaluate (which registers a passing model). The pipeline does not build a container: the serving image is built by the Deploy workflow and loads `@champion` at start-up. The Airflow `retraining_dag` can start it.

![Kubeflow pipeline run](docs/evidence/7.2_kubeflow_pipeline.png)

![A Kubeflow run started by Airflow](docs/evidence/7.3_kfp_triggered_by_airflow.png)

### Step 7: The API
The Flask API loads the `@champion` model once at start-up and serves `GET /health`, `GET /model-info`, `GET /metrics` and `POST /predict`. Invalid input returns 400. A BentoML service offers the same contract. Docker Compose starts the API together with Prometheus and Grafana.

![The API answering requests](docs/evidence/8.2_flask_api.png)

![Docker Compose: API, Grafana and Prometheus running](docs/evidence/8.3_local_run.png)

![The BentoML service](docs/evidence/8.4_bentoml.png)

### Step 8: Deployment to AWS
The image is stored in ECR and run on ECS Fargate in `ap-southeast-2` (0.25 vCPU, 1 GiB, a public IP, one security group that allows only the API port). The DagsHub login is kept in AWS Secrets Manager and the GitHub secrets hold the AWS keys. A budget of 5 USD per month guards the cost. There is no authentication and no HTTPS because this is a demonstration endpoint. After CI passes on `main`, the Deploy workflow builds the image, pushes it to ECR and updates the service through the GitHub Environment `production`. A required reviewer has not been added to that environment yet.

![The ECR repository with the pushed image](docs/evidence/9.1_ecr.png)

![GitHub Actions secrets (names only)](docs/evidence/9.1_github_secrets.png)

![AWS monthly budget of 5 USD](docs/evidence/9.1_budget.png)

![S3 bucket used as the second DVC remote (Sydney region)](docs/evidence/9.4_s3_bucket.png)

![The DVC data in the S3 bucket, stored by hash under dvc/files/md5.](docs/evidence/9.4_s3_dvc_files.png)

![A Deploy workflow run](docs/evidence/8.5_deploy_run.png)

![ECS replaced the old task with a new one after the deployment](docs/evidence/8.5_ecs_new_task.png)

The live endpoint was tested on 6 December 2026:

```
GET  /health      -> {"status":"ok"}                                        HTTP 200
GET  /model-info  -> {"model_name":"lahore-smog-risk","model_version":"1",
                      "metrics":{"avg_macro_f1":0.4493...}}                 HTTP 200
POST /predict     -> {"advisory":"3 PM-5 AM: Hazardous - stay indoors.
                      This is not medical advice.","forecasts":[...]}       HTTP 200
POST /predict {"station_id":1}
                  -> {"error":"missing fields in body: features, timestamp"} HTTP 400
```

### Step 9: Kubernetes
The same image runs on Minikube with readiness and liveness probes and a Kubernetes Secret. It was scaled to 3 replicas, and a deleted pod was replaced automatically.

![Three replicas of the API on Kubernetes](docs/evidence/9.3_k8s_pods.png)

### Step 10: Monitoring
The API exposes request, error, latency and invalid-request counters with a `model_version` label. Prometheus scrapes them every 15 seconds and Grafana shows them. A Grafana alert fires when the error rate is above 5% for 5 minutes. The API logs go to CloudWatch. The drift check compares the last 7 days with the training data using Evidently.

![Grafana dashboard for the API](docs/evidence/10.2_grafana_dashboard.png)

![The Grafana alert firing during the demonstration](docs/evidence/10.2_grafana_alert.png)

![CloudWatch log group /ecs/lahore-smog-api](docs/evidence/10.4_cloudwatch_logs.png)

![ECS CPU and memory metrics in CloudWatch (account number hidden). CPU peaks at the deployments, when a new task starts; memory stays near 23 percent.](docs/evidence/10.4_ecs_cpu_memory.png)

On real data the drift check returned **True**: 19 of 20 features had drifted between the training data (141,720 rows, 27 May 2025 to 31 October 2026) and one week in November (2,322 rows). The change of season explains most of this.

### Step 11: Ground truth and daily retraining
`ground_truth` compares past predictions with the PM2.5 that actually followed, once the 15-hour windows have ended, and writes `performance.csv` and an MLflow run in the `monitoring` experiment. The daily `retraining_dag` runs ground truth, the drift check and a `decide` step, then validates the data, versions it and triggers Kubeflow. A failed validation stops the run, and failed tasks are retried twice. The run continues only if there is drift, the live macro-F1 is below the gate, it is the weekly day, or someone started it by hand.

![The retraining DAG (screenshot taken before validate_data was added)](docs/evidence/7.3_retraining_dag.png)

![Airflow runs of the retraining DAG: ground_truth, drift_check and decide succeeded](docs/evidence/10.5_airflow_retraining_runs.png)

![The ground-truth run logged in the MLflow experiment monitoring](docs/evidence/10.5_dagshub_replay_run.png)

### Step 12: Security and governance
Trivy scans the Docker image and `requirements.txt` in CI and fails the build on HIGH or CRITICAL findings that have a fix. 56 older findings are accepted, each group with a written reason in `.trivyignore`; a new finding still fails the build. A test fails the build if a credential-shaped value or a tracked `.env` appears in Git. Details of the gate, the comparison and the rollback are in section 7.

![The Security workflow (Trivy) passing](docs/evidence/11.1_trivy_ci_green.png)

![CI, Security and Deploy runs on the main branch](docs/evidence/11_main_ci_green.png)

## 5. Model choice and results

Exactly two models, both wrapped in scikit-learn's `MultiOutputClassifier` (3 outputs, 4 classes each), so there is one model file, one registry entry and one gate:

- **Baseline:** `StandardScaler` plus `LogisticRegression`, a simple sanity check.
- **Main:** `XGBClassifier`, tuned over a small grid. It handles non-linear interactions between pollutant, weather and lag features.

**Metric.** Each window's classes are imbalanced, so plain accuracy would reward always predicting the majority class. Macro-F1 gives every class equal weight. The three windows are averaged into one number, `avg_macro_f1`, the single pass/fail score.

**Split.** The test set is the last 14 days of data, with a 1-day gap before it. This is a forecasting problem, so training on future rows and testing on the past would leak information. The gap keeps the 15-hour label lookahead strictly on one side.

**No separate validation set.** The data is split into train and test only, so the tuning grid is compared on the test period and the reported score of the chosen model is somewhat optimistic. A third, validation split is the right next step.

**Quality gate.** A candidate is registered and receives the `champion` alias only if (1) its average macro-F1 is at least 0.35 (lowered from 0.50 because the best candidates scored about 0.45) and (2) it is at least as good as the current champion. A model that fails is never registered.

| Model | Test data | avg macro-F1 | Notes |
|---|---|---|---|
| Logistic Regression baseline | last 14 days at the time (to mid-November) | 0.364 | |
| XGBoost, default settings | same | 0.435 | |
| **XGBoost, best tuned (champion v1)** | same | **0.449** | per window 0.546, 0.402, 0.400; accuracy 0.877, 0.828, 0.818 |
| XGBoost retrained later | same period (mid-November) | 0.428 | **Rejected by the gate** (below 0.449); nothing registered |
| XGBoost retrained to 5 December (v2) | 22 Nov to 5 Dec | 0.526 | see section 7 |
| Champion v1 on that same split | 22 Nov to 5 Dec | 0.535 | v1 is slightly better than v2 |

The score depends on the test period, so each row says which data it was measured on. XGBoost beat the baseline in every comparison, which supports the choice of the main model. Accuracy is high (0.8 to 0.9) mostly because the majority class dominates, so macro-F1 is the number to read.

## 6. Monitoring evidence

| Evidence | Sample | Result | Kind |
|---|---|---|---|
| `10.5_ground_truth.txt` | 2,322 predictions, 8-15 Nov | F1 0.442, acc. 0.805 | **Backtest** from stored features, not live |
| `10.5_replay_run.txt` | 748 predictions, 30 Nov-5 Dec | F1 0.648, acc. 0.978 | **Replay**: the real `batch_predict` code run hour by hour afterwards; real data, but not live. About 97% of the actual windows were Hazardous, so accuracy is mostly the majority class |
| DagsHub monitoring run | 9 predictions | F1 0.824 | From `batch_predict`, but tiny; the value is not meaningful |

A multi-day live run was not possible at the end of the project because most stations had stopped reporting on 5 December, so the replay is the main evidence that scoring works on a real sample.

## 7. Governance, rollback and security

- **Gates.** A failed CI run blocks the deploy, and a model that fails the quality gate is never registered. Rolling out a model or rolling back is manual. Human approval is not yet enforced: `main` has no branch protection and the `production` environment has no required reviewer.
- **Candidate against champion.** `governance/model_comparison.py` scores both models on the same test split and reports WOULD PASS or WOULD FAIL.
- **Tests and lint.** 138 tests pass (2 skip where `git` is not installed) and `ruff` is clean.

**A failed gate (real registry, 7 December 2026).** A newly trained XGBoost candidate scored 0.428 against the champion's 0.449. The gate rejected it, nothing was registered and the champion stayed:

```
window           cand F1  champ F1
risk_0_5h         0.5135    0.5456
risk_5_10h        0.3819    0.4019
risk_10_15h       0.3892    0.4004
average F1        0.4282    0.4493
Verdict: WOULD FAIL the gate -> champion stays
INFO Quality gate FAILED -> champion unchanged
Registry after the run: aliases {'champion': '1'}, versions ['1'].
```

**A rollback (real registry, 7 December 2026).** Retraining on data up to 7 December produced v2, and `evaluate.py` promoted it because it compares with v1's *logged* score (0.4493), which was measured on an older split. Scored on the same new split, v1 reached 0.5347 and v2 0.5264, so v2 was the worse model. The comparison script showed this, and `governance/rollback.py` moved the alias back:

```
$ python -m governance.rollback --dry-run
INFO DRY RUN: would move lahore-smog-risk@champion from version 2 to version 1
$ python -m governance.rollback
INFO ROLLED BACK lahore-smog-risk@champion: version 2 -> version 1
registry now: aliases {'champion': '1'};  v1 tags {'rolled_back_from': '2'}
```

The running services load `@champion` at start-up, so ECS and Kubernetes need a restart to use the restored model.

**Known weakness of the gate.** Because the gate compares with the champion's logged score, a champion measured on an easier or older period can block a better model, or let a worse one through, as happened with v2. The fix is to recompute the champion on the current split inside the gate, which the comparison script already does; building it into `evaluate.py` is the next improvement.

## 8. Automated and manual steps

| Step | Automatic or manual |
|---|---|
| Hourly ingestion, validation, features, batch prediction | Automatic (Airflow) |
| Daily ground truth, drift check, retrain decision | Automatic (Airflow) |
| Training, evaluation, quality gate, promotion to `@champion` | Automatic, only if the gate passes |
| CI checks and Trivy scans on every push and pull request | Automatic |
| Merging to `main` | Manual (pull request) |
| Deploying to ECS after CI passes on `main` | Automatic |
| Rolling out a new model to the running API, rollback | Manual |
| Stopping the ECS task and AWS teardown at the end | Manual |

## 9. Limitations

1. **Not medical advice.** The advisory is a rough guide from a student project and knows nothing about the person reading it.
2. **Low-cost sensors read high in humid air**, so foggy winter days can look worse than they are. We do not correct for this.
3. **Station placement bias.** The stations are concentrated in some neighbourhoods; areas without a station may differ from the prediction.
4. **24-hour breakpoints on 5-hour averages** is an approximation: a short spike can be labelled Unhealthy when the 24-hour figure would be lower.
5. **Modest accuracy.** Average macro-F1 is about 0.45 to 0.53 depending on the test period, and the gate minimum was lowered from 0.50 to 0.35. Safe is the smallest class (about 18% of the rows), and longer horizons are less reliable.
6. **Short history.** Station data starts in May 2025, so there is one full smog season plus the start of the next.
7. **Weather is observed, not forecast**, and comes from a single point for the whole city.
8. **Station outages.** Half of the stations have been offline for weeks and most others stopped on 5 December, which limits predictions and live evidence.
9. **Public demo API** with no login and no HTTPS, and an IP that changes whenever the task restarts.
10. **Known defects.** `/predict` returns 500 instead of 400 for a timestamp near the year 2262; the quality gate compares with a logged champion score (section 7); and the drift check returns True because of the season, so the daily DAG would decide to retrain on most days in smog season.

## 10. Ethics and licensing

- The system handles only environmental data: no personal data is collected, stored or shown, and the API does not log request values.
- Predictions can be wrong in both directions. We state the model's weakness, show the model version in every response, and add the disclaimer to every advisory.
- Open-Meteo is credited under CC BY 4.0. OpenAQ is credited as the data source; its providers' licences apply and should be checked again before any commercial use.
- Punjab EPA and PAQI figures were used only by hand, never copied into the repository or the training data.

## 11. Hugging Face

We do not use Hugging Face. The assignment asks for it only where appropriate, for example text problems. Ours is a tabular classification problem on sensor and weather data, so there is no pre-trained language or vision model to reuse, and adding one would add a tool without a benefit. This is a deliberate decision, in line with the project rule to build the simplest thing that meets the requirements.

## 12. Team and responsibilities

The work was divided into modules in the project plan. Each member was responsible for the modules below.

| Member | Modules |
|---|---|
| **Mahnoor** | 1.3 validation, 2.2 DVC, 3.1 risk labelling, 4.2 Feast offline store, 5.2 XGBoost and tuning, 6.1 data tests, 7.2 Kubeflow pipeline, 8.2 Flask API, 8.4 BentoML, 9.2 ECS Fargate, 10.1 Prometheus, 10.4 CloudWatch, 11.4 governance and rollback |
| **Fatima** | 1.1 OpenAQ ingestion, 3.2 feature engineering, 4.3 online store and batch prediction, 5.1 baseline model, 6.3 API tests, 7.1 Airflow and ingestion DAG, 8.3 Docker and Compose, 8.5 CD workflow, 9.3 Kubernetes, 10.3 drift check, 10.5 ground truth, 11.1 Trivy |
| **Faryal** | 1.2 weather ingestion, 2.1 repository setup, 3.3 advisory text, 4.1 Feast repo, 5.3 evaluation and registry, 6.2 model tests, 7.3 retraining DAG, 8.1 CI, 9.1 AWS setup, 9.4 S3, 10.2 Grafana, 11.2 secrets, 11.3 risk and ethics |

### Contribution statement: Faryal

My work covered these parts of the project:

- **Data and features:** weather ingestion from Open-Meteo, the advisory text that turns the predicted categories into plain language, the Feast feature repository, and the feature store documentation and tests.
- **Models:** evaluation and the model registry, including the quality gate that decides whether a model becomes the champion, and the model tests.
- **Automation:** the daily retraining DAG in Airflow and the CI workflow in GitHub Actions.
- **Cloud and operations:** the AWS setup (access policy and budget), the S3 storage for data versions, the Grafana dashboard and alert, secrets management, and the risk and ethics assessment.

## 13. Reproduction

`README.md` has the setup, the environment variable names, the commands and the AWS teardown steps. `docker compose up --build` starts the API, Prometheus, Grafana and Airflow. The screenshots and logs used in this report are in `docs/evidence/`, and the design documents are in `docs/` (model selection, governance, risk assessment, secrets, AWS deployment, Kubernetes, BentoML).
