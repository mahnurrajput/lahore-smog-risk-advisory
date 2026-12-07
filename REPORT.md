# Lahore Smog Risk Index & Safe-Activity Advisory System: Project Report

> **DRAFT for review (owner: Mahnoor, input from all).** Numbers come from the repository, the MLflow runs on DagsHub and the files in `docs/evidence/`.
> Items marked **[TO CONFIRM]** need a decision or a fact only the team has. The contribution statements in section 14 must be written by each person.

## 1. Summary

The system predicts, for each Lahore air-quality station, the PM2.5 risk category for the next 15 hours, in three 5-hour windows (0 to 5 h, 5 to 10 h, 10 to 15 h). Each window gets one of four classes: **Safe, Caution, Unhealthy, Hazardous**. The API turns this into a plain-language advisory, for example "3-7 PM: Unhealthy - limit outdoor activity", always followed by "This is not medical advice."

The goal of the project is not top accuracy. It is a pipeline that is automated, tested, deployed and monitored:

- Hourly ingestion of real station and weather data, with validation.
- A feature store (Feast), versioned data (DVC) and tracked experiments (MLflow on DagsHub).
- Training on Kubeflow, with a quality gate that decides whether a model may become the `@champion`.
- A Flask API on AWS ECS Fargate (and on Kubernetes), with Prometheus, Grafana, CloudWatch and drift detection.
- A daily retraining decision, CI/CD with security scans, and a documented rollback.

The model is modest (average macro-F1 about 0.45 on its original test split, see section 6). The report says clearly which results come from real, live operation and which are replays or backtests.

## 2. Architecture

![Architecture of the system](docs/architecture_diagram.png)

| Layer | What it does | Implementation |
|---|---|---|
| Data ingestion | Hourly station readings and weather | OpenAQ API v3 (18 stations), Open-Meteo (Lahore); merged by UTC hour; validated with pandera; raw files versioned with DVC (DagsHub and S3 remotes) |
| Features | Feature engineering and storage | 23 past-only features and 3 window labels (5-hour PM2.5 averages); Feast offline store (parquet) and online store (SQLite) |
| Training | Train, evaluate, promote | Kubeflow Pipelines on Minikube; Logistic Regression baseline and XGBoost in a `MultiOutputClassifier`; MLflow tracking and model registry on DagsHub |
| Serving | Predictions | Flask with gunicorn in Docker on ECS Fargate; Kubernetes on Minikube (3 replicas); a BentoML service; an hourly `batch_predict` job |
| Monitoring | Health, drift and accuracy | Prometheus and Grafana (alert), CloudWatch Logs, Evidently drift check, ground-truth tracking |
| Delivery | CI/CD and security | GitHub Actions: lint, tests, Docker build, Trivy scans, deploy to ECS after manual approval |

Two Airflow DAGs drive the automation: `ingestion_dag` (hourly: fetch, merge, validate, build features, materialize, batch predict) and `retraining_dag` (daily: ground truth, drift check, decide, version data, trigger the Kubeflow run). A short description of each step is in `docs/airflow_runs.md`.

## 3. Data

| Source | Use | Licence and terms |
|---|---|---|
| OpenAQ API v3 | PM1, PM2.5, particle count, temperature and humidity from 18 allowlisted stations | OpenAQ passes on provider data, and each provider sets its own licence. Free API key. Rate limit 60 requests/min, 2,000/hour **[TO CONFIRM the licences of the 18 stations]** |
| Open-Meteo | 9 weather variables for one point in Lahore (31.5204, 74.3587) | **CC BY 4.0, free for non-commercial use. Weather data by [Open-Meteo.com](https://open-meteo.com/).** This project is non-commercial coursework |
| Punjab EPA, PAQI | Manual cross-checks only | No code and no stored data |
| US EPA 2024 PM2.5 breakpoints | Class boundaries in `configs/risk_thresholds.yaml` | Our own grouping into 4 classes |

Facts about the data (as of 7 December 2026):

- Station data starts in May 2025 and weather in January 2025. After merging there are about 182,000 hourly station rows, and the feature table has about 151,000 rows with 23 features.
- All timestamps are stored in UTC and converted to Pakistan time only when the advisory text is written.
- PM10 and modelled gases are not used. Only 1 of the 22 stations reports PM10 (`docs/openaq_station_audit.md`).

**Station availability.** On 7 December only 9 of the 18 stations had recent data (`docs/station_status_2026-12-07.md`). Eight stations stopped reporting between 19 and 26 November (the OpenAQ API itself shows the same last reading). Most of the others stopped on 5 December. The pipeline's freshness rule (skip a station with no reading for 7 days) handled this as designed. One station (Kahna Hospital) is unexplained: OpenAQ shows readings to 5 December, but our data stops on 30 November **[TO CONFIRM: ingestion gap?]**.

## 4. Features and labels

- **Labels:** the category of the average PM2.5 over 5 future hours, for three windows, using US EPA 2024 breakpoints grouped into four classes (Safe up to 35.4, Caution 35.5 to 55.4, Unhealthy 55.5 to 125.4, Hazardous 125.5 and above). A window needs at least 3 of 5 readings. These are 24-hour breakpoints applied to 5-hour averages, which is an approximation.
- **Features (23):** recent history (lags and rolling means of PM2.5), calendar (hour, day of week, month), sine and cosine of wind direction, station and weather variables observed at time t.
- **No leakage:** features use only the present and the past; labels use the future. This is enforced by design and tested.

## 5. Model choice

Exactly two models, both wrapped in scikit-learn's `MultiOutputClassifier` (3 outputs, 4 classes each), so there is one model file, one registry entry and one gate:

- **Baseline:** `StandardScaler` plus `LogisticRegression`, a simple sanity check.
- **Main:** `XGBClassifier`, tuned over a small grid (`tune.py`). It handles non-linear interactions between pollutant, weather and lag features.

**Metric.** Each window's classes are imbalanced (Lahore is rarely "Safe"), so plain accuracy would reward always predicting the majority class. Macro-F1 gives every class equal weight. The three windows are averaged into one `avg_macro_f1`, the single pass/fail score.

**Split.** The test set is the last 14 days of data, with a 1-day gap before it. This is a forecasting problem, so training on future rows and testing on the past would leak information. The gap keeps the 15-hour label lookahead strictly on one side. The full reasoning is in `docs/model_selection.md`.

**Quality gate.** A candidate is registered and receives the `champion` alias only if (1) its average macro-F1 is at least `quality_gate.min_avg_macro_f1` (0.35, lowered from 0.50 because the best candidates scored about 0.45) and (2) it is at least as good as the current champion. A model that fails is never registered.

## 6. Results

The model's score depends on the test period, so each row says which data it was measured on.

| Model and run | Test data | avg macro-F1 | Notes |
|---|---|---|---|
| **Champion v1** (registered earlier) | last 14 days of the data at the time (to mid-November) | **0.449** | Per window 0.546, 0.402, 0.400; accuracy 0.877, 0.828, 0.818 |
| Retrain, data to mid-November: baseline | same period | 0.364 | |
| Retrain, data to mid-November: XGBoost | same period | 0.428 | **Rejected by the gate** (below the champion 0.449); nothing registered |
| Retrain, data to 5 Dec: baseline | 22 Nov to 5 Dec, 2,295 rows | 0.457 | |
| Retrain, data to 5 Dec: XGBoost (v2) | same | 0.526 | See section 6.1 |
| Champion v1 recomputed on the same split | same | 0.535 | v1 is slightly better than v2 on identical data |

XGBoost beat the baseline in every comparison, which supports the choice of the main model. The accuracy figures are high (0.8 to 0.9) mostly because the majority class dominates, so macro-F1 is the number to read.

### 6.1 A weakness we found in the gate

`evaluate.py` compares a new model with the champion's **logged** score, which may have been measured on an older test period. On 7 December this promoted v2 (0.526 against v1's logged 0.449) although, on the same new split, v1 scores 0.535. The comparison script `governance/model_comparison.py` scores both on the same split and showed the difference, so we rolled `@champion` back to v1 (section 9). The suggested fix is to recompute the champion on the current split inside the gate. This is not implemented **[TO CONFIRM with the team]**.

## 7. Deployment

- **ECS Fargate:** the Flask API in Docker, in `ap-southeast-2` (Sydney), smallest task size (0.25 vCPU, 1 GiB), a public IP, a security group that allows only the API port, and the DagsHub login in AWS Secrets Manager. There is no authentication and no HTTPS, because it is a demo endpoint (`docs/aws_deployment.md`).
- **Kubernetes (Minikube):** the same image with readiness and liveness probes and a Kubernetes Secret, scaled to 3 replicas, with a pod deleted to show it is replaced (`docs/kubernetes.md`).
- **BentoML:** a second serving path with the same API contract (`docs/bentoml.md`).
- **API contract:** `GET /health`, `GET /model-info` (includes the model version), `GET /metrics` and `POST /predict`. The `@champion` model is loaded once at start-up, never per request. Invalid input returns 400.
- **CI/CD:** CI (ruff, pytest, Docker build) on every push and pull request. After CI passes on `main`, the Deploy workflow builds and pushes the image to ECR, then waits for approval in the GitHub Environment `production` before updating ECS. A new model reaches the running API only after a restart.

## 8. Monitoring and retraining

| Signal | Tool | What happens |
|---|---|---|
| Requests, errors, latency, invalid requests (with `model_version`) | Prometheus and Grafana | Alert when the error rate is above 5% for 5 minutes. The alert was shown firing during the demo |
| API logs | CloudWatch Logs `/ecs/lahore-smog-api` | `docs/alert_investigation.md` explains how an alert is investigated |
| Data drift | Evidently, last 7 days against the training data | Returns True or False. It returned **True** on real data (19 of 20 features drifted, and 20 of 20 on 7 December), which is mostly seasonal |
| Prediction quality | `ground_truth` | Compares past predictions with the PM2.5 that actually followed, and writes `performance.csv` and an MLflow run in the `monitoring` experiment |

**The retraining decision.** The daily `retraining_dag` runs ground truth, drift check and a `decide` step, which lets the run continue if one of these holds: drift, live macro-F1 below the gate, it is the weekly day, or someone started it by hand. In the Airflow run of 7 December the `decide` log read: `Live macro-F1: 0.8235 (minimum 0.35). Retraining reasons: ['drift', 'manual']`. The later tasks (`version_data`, `trigger_kfp`) failed in that local run because the container had no AWS credentials and Kubeflow was not running; they are not part of the 10.5 evidence.

**How real is the monitoring evidence?** We label each source honestly:

| Evidence | Sample | Result | Kind |
|---|---|---|---|
| `10.5_ground_truth.txt` | 2,322 predictions, 8 to 15 Nov | macro-F1 0.442, accuracy 0.805 | **Backtest** from stored features (not live) |
| `10.5_replay_run.txt` | 748 predictions, 30 Nov to 5 Dec | macro-F1 0.648, accuracy 0.978 | **Replay:** the real `batch_predict` code run hour by hour afterwards; real data, not live. About 97% of the actual windows were "Hazardous", so the accuracy is mostly the majority class |
| `10.5_dagshub_monitoring_run.txt` | 9 predictions | macro-F1 0.824 | Produced by `batch_predict`, but tiny and retrospective; the F1 is not meaningful |

A live, hourly run over several days has not been completed. Most stations stopped reporting on 5 December (section 3), so a live run would currently add predictions only for the one station that still reports **[TO CONFIRM: add live numbers if the hourly DAG has run by the deadline]**.

## 9. Governance, security and secrets

- **Approval gates:** pull requests need one approval and green CI; ECS deploys need approval in `production`; rolling out a model or rolling back is manual (`docs/governance.md`).
- **Candidate against champion:** `governance/model_comparison.py` scores both on the same test split and reports `WOULD PASS` or `WOULD FAIL`.
- **Failed gate (shown):** a real candidate scored 0.428 against the champion's 0.449, the gate rejected it, nothing was registered (`docs/evidence/11.4_failed_gate.txt`). The plan also describes a run with the gate set to 0.99; a unit test covers that variant.
- **Rollback (shown):** `governance/rollback.py` moved `@champion` from v2 back to v1 and tagged v1 `rolled_back_from=2` (`docs/evidence/11.4_rollback.txt`). The API must be restarted afterwards to load the old model.
- **Security scans:** Trivy scans the Docker image and `requirements.txt` in CI and fails the build on HIGH or CRITICAL findings that have a fix. 56 older findings are accepted, each group with a written reason, in `.trivyignore`; a new finding still fails the build. Most come from pinned packages (MLflow 2.x, BentoML, Feast) whose fixes are major upgrades.
- **Secrets:** only names are in Git. Values live in `.env`, GitHub Secrets, AWS Secrets Manager or a Kubernetes Secret (`docs/secrets.md`). A test fails the build if a credential-shaped value or a tracked `.env` appears.
- **Tests and lint:** 138 tests pass (2 skip where `git` is missing), and `ruff` is clean.

## 10. Automated and manual steps

| Step | Automatic or manual |
|---|---|
| Hourly ingestion, validation, features, batch prediction | Automatic (Airflow) |
| Daily ground truth, drift check, retrain decision | Automatic (Airflow) |
| Training, evaluation, quality gate, promotion to `@champion` | Automatic, only if the gate passes |
| CI checks and Trivy scans on every push and pull request | Automatic |
| Merging to `main` | Manual (pull request with approval) |
| Deploying to ECS | Manual approval |
| Rolling out a new model to the running API, rollback | Manual |
| Stopping the ECS task and AWS teardown at the end | Manual (steps in `README.md`) |

## 11. Limitations

1. **Not medical advice.** The advisory is a rough guide from a student project and knows nothing about the person reading it.
2. **Low-cost sensors read high in humid air**, so foggy winter days can look worse than they are. We do not correct for this.
3. **Station placement bias.** The stations are concentrated in some neighbourhoods. Areas without a station may differ from the prediction.
4. **24-hour breakpoints on 5-hour averages** is an approximation: a short spike can be labelled "Unhealthy" when the 24-hour figure would be lower.
5. **Modest accuracy.** Average macro-F1 is about 0.45 to 0.53, depending on the test period, and the gate minimum was lowered from 0.50 to 0.35. The "Safe" class has few examples. Longer horizons are less reliable.
6. **Short history.** Station data starts in May 2025, so there is one full smog season (winter 2025-26) plus the start of the next.
7. **Weather is observed, not forecast**, and comes from a single point for the whole city.
8. **Station outages.** Half of the stations have been offline for weeks and most others stopped on 5 December, which limits both predictions and live evidence.
9. **Public demo API** with no login and no HTTPS, and an IP that changes whenever the task restarts.
10. **Known defects:** `/predict` returns 500 instead of 400 for a timestamp near the year 2262; the quality gate compares with a stale champion score (section 6.1); the drift check returns True because of season, so the daily DAG would retrain every day in smog season **[TO CONFIRM: tune the drift threshold or the schedule]**.

The full risk table is in `docs/risk_assessment.md`.

## 12. Ethics and licensing

- The system handles only environmental data: no personal data is collected, stored or shown, and the API does not log request values.
- Predictions can be wrong in both directions. We state the model's weakness, show the model version in every response, and add the disclaimer to every advisory.
- Open-Meteo is credited under CC BY 4.0 (section 3). OpenAQ is credited as the data source, and its providers' licences should be checked again before any commercial use.
- Punjab EPA and PAQI figures were used only by hand, never copied into the repository or the training data.

## 13. Hugging Face

We do not use Hugging Face. The assignment asks for it only where appropriate, for example text problems. Ours is a tabular classification problem on sensor and weather data, so there is no pre-trained language or vision model to reuse, and adding one would add a tool without a benefit. This is a deliberate decision, in line with the project rule to build the simplest thing that meets the requirements.

## 14. Team and contributions

Modules as assigned in the project plan (`docs/plan.md`), 41 sub-modules in total:

| Person | Modules |
|---|---|
| **Mahnoor** | 1.3 validation, 2.2 DVC, 3.1 risk labelling, 4.2 Feast offline store, 5.2 XGBoost and tuning, 6.1 data tests, 7.2 Kubeflow pipeline, 8.2 Flask API, 8.4 BentoML, 9.2 ECS Fargate, 10.1 Prometheus, 10.4 CloudWatch, 11.4 governance and rollback |
| **Fatima** | 1.1 OpenAQ ingestion, 2.3 and 2.4 DVC demos, 3.2 feature engineering, 4.3 online store and batch prediction, 5.1 baseline model, 6.3 API tests, 7.1 Airflow and ingestion DAG, 8.3 Docker and Compose, 8.5 CD workflow, 9.3 Kubernetes, 10.3 drift check, 10.5 ground truth, 11.1 Trivy |
| **Faryal** | 1.2 weather ingestion, 2.1 repository setup, 3.3 advisory text, 4.1 Feast repo, 4.4 Feast docs and tests, 5.3 evaluation and registry, 6.2 model tests, 7.3 retraining DAG, 8.1 CI, 9.1 AWS setup, 9.4 S3, 10.2 Grafana, 11.2 secrets, 11.3 risk and ethics |

**[TO CONFIRM before submission]** The plan assigns modules, but the Git history is the record of who did what. Several modules assigned above were implemented and committed from one account in the final days (for example 9.3, 10.1, 10.3, 10.5, 11.1, 11.4, and some evidence for 10.4). Each person's statement below must describe the work they actually did. `git shortlog -sn --no-merges` shows the commits per author.

**Individual contribution statements** (each person writes their own):

- **Mahnoor:** *(to be written by Mahnoor)*
- **Fatima:** *(to be written by Fatima)*
- **Faryal:** *(to be written by Faryal)*

## 15. How to reproduce and where the evidence is

- **Run it:** `README.md` has the setup, the environment variable names, the commands and the AWS teardown steps. `docker compose up --build` starts the API, Prometheus, Grafana and Airflow (Airflow on port 8080 may clash with another service on Windows).
- **Reproduce a data and code version:** `README.md` (DVC and the reproducibility demo).
- **Evidence:** `docs/evidence/` holds the screenshots and logs. Key files: CI pass (`8.1_ci_pass.png`), KFP run (`7.2_kubeflow_pipeline.png`), MLflow tuning runs (`5.2_tuning_runs.png`), Grafana alert (`10.2_grafana_alert.png`), the AWS endpoint (`9.2_ecs_api_responses.txt`), Kubernetes pod replacement (`9.3_k8s_scale_and_replace.txt`), failed gate and rollback (`11.4_*`), Trivy (`11.1_*`), ground truth (`10.5_*`), CloudWatch (`10.4_*`).
- **Still missing from the evidence folder** **[TO CONFIRM]:** a CI **failure** screenshot, an S3 (9.4) evidence file, a screenshot of the `decide` task log, and live ground-truth numbers from a multi-day hourly run.
