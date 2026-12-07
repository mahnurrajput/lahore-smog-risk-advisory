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

| Source | What we use it for | Licence / terms | What we do |
|---|---|---|---|
| **OpenAQ** (API v3) | Station PM1, PM2.5, particle count, temperature and humidity for 18 Lahore stations | OpenAQ passes on data from its providers, and each provider sets its own licence. Access needs a free API key | Credit OpenAQ in the README and REPORT.md. Respect the rate limit (60 requests/min, 2,000/hour). Keep the key in `.env` only. Do not redistribute the raw data outside the project |
| **Open-Meteo** | Weather features for one point in Lahore (31.5204, 74.3587) | **CC BY 4.0**. The free API is for **non-commercial** use | Credit Open-Meteo in the README and REPORT.md. This project is non-commercial (coursework). Commercial use would need a paid plan |
| **Punjab EPA** | Manual sanity check of our numbers | Public figures, no code or data download | Looked at by hand only. Nothing from Punjab EPA is stored in the repository, the data or the model |
| **PAQI** | Manual sanity check of our numbers | Same as Punjab EPA | Manual use only. No code, no stored data |
| **US EPA 2024 PM2.5 breakpoints** | Class boundaries in `configs/risk_thresholds.yaml` | US government publication | The boundaries are our own grouping of the EPA categories into 4 classes |

Rules for the team:

- Do not add a new data source without team agreement and a licence check (plan Section 1.5).
- Do not copy Punjab EPA or PAQI numbers into the repository or into training data.
- Station data is environmental data. No personal data is collected, stored or shown.
- If the project is ever used commercially, the Open-Meteo terms and each OpenAQ provider's licence must be checked again.

## 3. Limitations

Read these before trusting an advisory.

1. **Not medical advice.** The advisory is a rough guide from a student project. It does not know your health, your age or how long you will be outside. Follow official guidance and a doctor's advice.
2. **Low-cost sensors read high in humid air.** The stations are low-cost optical sensors. In humid air, particles take up water and the sensor reports more PM2.5 than is really there. Winter fog days can look worse than they are. We do not correct for this. Humidity is only a feature the model can learn from.
3. **Station placement bias.** The 18 stations are mostly in some neighbourhoods (for example DHA, Gulberg, Model Town) and not spread evenly over Lahore. Areas without a station, and the area near a very busy road or a brick kiln, may be very different from what we predict. A station with no recent reading is skipped, so coverage changes from hour to hour.
4. **24-hour breakpoints on 5-hour averages.** The EPA breakpoints in `configs/risk_thresholds.yaml` are designed for 24-hour averages. We apply them to 5-hour averages, which is an approximation. A 5-hour spike can be labelled "Unhealthy" when the 24-hour figure would still be lower. Labels use PM2.5 only.
5. **Modest accuracy.** The best model reaches an average macro-F1 of about 0.45, so the quality gate was lowered from 0.50 to 0.35 (`docs/model_selection.md`). Lahore is rarely in the "Safe" class, so that class has few examples and is predicted poorly. Further ahead (10 to 15 hours) the forecast is less reliable.
6. **Short history.** Station data starts in May 2025 (weather in January 2025) and the data used here ends in mid-November 2026. That is one full smog season (winter 2025-26) plus the start of the next one, so a very unusual season is not well represented.
7. **Weather is observed, not forecast.** The model uses the weather at the time of the request, not a weather forecast, and one weather point for the whole city.
8. **No login, public demo.** The demo API on AWS has no authentication and no HTTPS, and its IP changes whenever the task restarts. It is not a production service.
9. **Known gaps in the code.** The `/predict` endpoint returns an error 500 instead of 400 for a timestamp near the year 2262.

