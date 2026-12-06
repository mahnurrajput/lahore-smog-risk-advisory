# Grafana dashboard and alert (Module 10.2)

Grafana reads everything from files in Git, so a fresh `docker compose up` gives the same
dashboard and alert with no clicking.

| File | What it does |
|---|---|
| `monitoring/grafana-dashboard.json` | The dashboard "Lahore Smog API" |
| `monitoring/grafana/provisioning/datasources/prometheus.yml` | Prometheus data source (`http://prometheus:9090`) |
| `monitoring/grafana/provisioning/dashboards/dashboards.yml` | Tells Grafana to load the dashboard file |
| `monitoring/grafana/provisioning/alerting/error-rate.yml` | The alert rule |
| `docker-compose.yml` | Mounts these files into the `grafana` container |

## Run it

```bash
docker compose up -d --build api prometheus grafana
```

Open http://localhost:3000 (first login `admin` / `admin`) → Dashboards → **Lahore Smog API**.
Alert rules are under Alerting → Alert rules → folder **Smog API**.

## Dashboard panels

| Panel | Query (short) |
|---|---|
| Model version in service | `count by (model_version) (requests_total)` |
| Error rate (5xx, 5 min) | `sum(rate(errors_total[5m])) / sum(rate(requests_total[5m]))`; turns red above 5% |
| Requests per second, by status | `sum by (status) (rate(requests_total[1m]))` |
| Server errors (5xx) per second | `sum by (path) (rate(errors_total[1m]))` |
| Latency p50 / p95 / p99 | `histogram_quantile(...)` on `request_latency_seconds_bucket` |
| Invalid requests per second (400) | `sum by (model_version) (rate(invalid_requests_total[1m]))` |
| CPU (cores used) | `rate(process_cpu_seconds_total{job="smog-api"}[1m])` |
| Memory (resident) | `process_resident_memory_bytes{job="smog-api"}` |

The metrics come from Module 10.1 (`src/monitoring/metrics.py`). CPU and memory are the API
process's own `process_*` metrics, not the whole machine or container.

## Alert: API error rate above 5%

- Query: `sum(rate(errors_total[5m])) / sum(rate(requests_total[5m]))`, checked every minute.
- Condition: greater than `0.05`, and it must stay true for **5 minutes** (state goes
  Normal → Pending → Firing).
- Only server errors (HTTP 5xx) count. Invalid input (HTTP 400) is the caller's mistake and has
  its own panel.
- With no traffic, or no error yet, the query returns nothing and the alert stays Normal.
- No contact point is set up, so the alert shows in the Grafana UI only. A real deployment would
  add email or Slack under Alerting → Contact points.

## Making the alert fire (demo)

Normal requests never fail, so a failing request has to be sent. A timestamp near the end of
what pandas can store makes `/predict` return 500, because adding the 15-hour forecast window
overflows:

```bash
# valid body, but "timestamp": "2262-04-11T20:00:00Z"  ->  HTTP 500
```

Send a mix of normal and failing requests for 6 to 8 minutes. The error-rate panel passes 5%,
the alert goes Pending, then Firing after 5 minutes.

## Notes

- Dashboard and rules are provisioned read-only (`disableDeletion: true`). To change them, edit
  the files and run `docker compose up -d grafana`.
- The first-login `admin` / `admin` password is for local use only.
- The Grafana log shows `xychart is already registered` and a missing `provisioning/plugins`
  folder at start-up. Both are harmless.
