# How an alert is investigated and how it leads to retraining (Module 10.4)

## Where the signals come from

| Signal | Where to look | What it tells you |
|---|---|---|
| Error-rate alert (more than 5% server errors for 5 minutes) | Grafana, Alerting > Alert rules > **Smog API** (`docs/grafana.md`) | The API is failing |
| Dashboard panels: latency, invalid requests, CPU, memory | Grafana, dashboard **Lahore Smog API** | Slow, misused or overloaded API |
| API logs | CloudWatch log group `/ecs/lahore-smog-api` (AWS), or `docker compose logs api` (local) | What happened to each request |
| Drift | `drift_check` task of `retraining_dag`, report `data/monitoring/drift_report.html` (`docs/drift.md`) | The input data no longer looks like the training data |
| Live accuracy | `data/monitoring/performance.csv` and the MLflow experiment `monitoring` | The predictions are no longer correct |

Prometheus and Grafana scrape the **local Docker Compose** API. The API on ECS has no Prometheus. On AWS
the signal is the CloudWatch log, and there is no CloudWatch alarm.

## Investigating an alert

1. **Read the alert.** Which alert is it, since when, and how far above the limit?
2. **Check the dashboard.**
   - Errors up and latency up: the API is struggling (CPU, memory).
   - Errors up, latency normal: a specific request fails.
   - Only the invalid-requests (400) panel is up: a caller sends wrong requests. This is not an API fault and does not count in the error alert.
3. **Read the logs.** In CloudWatch open the newest log stream of `/ecs/lahore-smog-api`, or use the filter bar with
   `status=500`. Each request line has the method, path, status, model version and latency. The API never logs
   request values, so a failing input has to be reproduced by hand. An unexpected error line shows the error type
   and code location only.
4. **Find the cause.**

| What the logs and dashboard show | Likely cause | What to do |
|---|---|---|
| The task stops and starts again, or no request lines at all | The container fails at start-up (no `@champion` model, secret not readable, image cannot be pulled) | Read the task's **Stopped reason** in ECS and the first log lines. Fix the cause, then run the Deploy workflow with `latest` |
| 500 after a new deploy | The new image or model is wrong | Roll back (below) |
| 500 on `/predict` only for some inputs | A bug for unusual input, for example a timestamp near the limit of pandas | Fix the code, add a test, deploy |
| Many 400, no 500 | A client sends invalid requests | Check what the client sends. No change to the API is needed |
| High latency or CPU, no errors | Too much traffic for 0.25 vCPU | Raise the task size or the number of tasks |

## Rollback

- **Code or image:** run the Deploy workflow by hand (Actions > Deploy > Run workflow) with `image_tag` set to an
  earlier commit hash.
- **Model:** the API loads `@champion` at start-up. Move the alias back to the previous version in MLflow
  (`governance/rollback.py`, Module 11.4), then run the Deploy workflow with `latest` so the service restarts and loads it.

## When it leads to retraining

Errors in the API are fixed by changing code. They do **not** start a retraining. Retraining is for a model that has
become wrong, and `retraining_dag` decides every day. `decide` continues if at least one of these is true:

| Reason | Signal |
|---|---|
| drift | `drift_check` says `True` (at least 50% of the features changed) |
| low accuracy | the latest `avg_macro_f1` in `performance.csv` is below the quality gate |
| weekly | the run starts on the configured weekday |
| manual | a person started the run |

The chain after that is `version_data` > `trigger_kfp` > Kubeflow training. A new model becomes `@champion` only if it
passes the quality gate. **Deploying it is manual:** run the Deploy workflow with `latest`.

If an alert is about the **quality** of the predictions (for example more Hazardous forecasts than the sensors show), check
the drift report and the live accuracy first. If either is bad, start `retraining_dag` by hand (**Trigger DAG**).

## Limits

- The error-rate alert has no contact point, so it shows only in the Grafana page.
- Nothing watches the ECS API automatically. Someone has to look at the logs.
- Logs are kept for 7 days.
