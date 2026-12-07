# Risk assessment, licensing and limitations (Module 11.3)

This system predicts the PM2.5 risk category for the next 15 hours at Lahore stations and writes a short advisory.
It is a student project. It is **not** an official air-quality service and **not** medical advice.

## 1. Project risks and mitigations

Likelihood and impact: L = low, M = medium, H = high.

| # | Risk | Likelihood | Impact | Mitigation | Where |
|---|---|---|---|---|---|
| 1 | **A wrong advisory.** The model says "Safe" when the air is bad (or the reverse) and a person acts on it | H | H | The model is weak (average macro-F1 about 0.45) and we say so. Every answer carries the model version and the disclaimer "This is not medical advice." Four coarse classes, not a precise number. Ground truth is compared with predictions every day (10.5) | `docs/model_selection.md`, Module 10.5 (ground-truth tracking) |
| 2 | **Biased or wrong sensor readings.** Low-cost sensors read high in humid air; some stations fail or go stale | H | M | Range checks (PM >= 0, PM2.5 <= 1000, humidity 0-100) and a freshness filter that skips a station with no reading for 7 days. Humidity is a model feature so the model can learn the bias | `src/data/validate.py`, `configs/pipeline_config.yaml` |
| 3 | **Data drift.** Smog season changes the data and the model gets worse | H | M | Evidently drift check (last 7 days against training data), 7-day accuracy in the `monitoring` experiment, and a daily retraining decision (drift, low accuracy, weekly or manual) | `docs/drift.md`, `docs/airflow_runs.md` |
| 4 | **A bad model is promoted** and starts serving | M | H | Quality gate: average macro-F1 >= the configured minimum **and** at least as good as `@champion`. A failed gate never registers a model. Rollback to the previous version is planned in 11.4 | `docs/model_selection.md` |
| 5 | **Data source outage or limits.** OpenAQ rate limits (60/min, 2,000/hour) or an Open-Meteo outage | M | M | Hourly ingestion DAG with retries; validation short-circuits the run instead of writing bad data; stored raw files per date in DVC | `docs/airflow_runs.md` |
| 6 | **Credential leak** (OpenAQ key, DagsHub token, AWS keys) | M | H | Secrets only in `.env`, GitHub Secrets, Secrets Manager or a K8s Secret. A test fails the build if a credential is committed. Least-privilege IAM user. Trivy secret scan | `docs/secrets.md` |
| 7 | **Public API with no login.** Anyone with the IP can call `/predict`, and a flood costs money | M | M | The API only returns predictions and changes nothing. All inputs are validated (400 on invalid). No personal data is received or logged. The ECS task can be stopped when not in use, and a budget alert exists | `docs/aws_deployment.md` |
| 8 | **Vulnerable dependencies.** The pinned packages have known CVEs | H | M | Trivy scans the image and `requirements.txt` in CI and fails on any new HIGH/CRITICAL finding. The accepted old ones are listed with a reason in `.trivyignore` and reviewed at each dependency change | `.trivyignore`, `docs/evidence/11.1_trivy_scan.txt` |
| 9 | **Cloud cost overrun** | M | M | $5 budget alert, smallest Fargate size, stop the task when not testing, teardown steps at the end of the project | `README.md` (Teardown) |

## 2. Data licensing and attribution

(added in the next commit)

## 3. Limitations

(added in the next commit)
