# Station status, 2026-12-07

Why only 9 of the 18 allowlisted stations produced live predictions on 2026-12-07.
Method: last PM2.5 reading per station in our merged data (pulled 2026-12-07), compared with `datetimeLast` that the OpenAQ API
(`/v3/locations/<id>`) reports for the same station. Checked at about 17:00 UTC.

Result: **the gaps come from OpenAQ, not from our pipeline** (one exception, see below). `batch_predict` skips a station whose newest
reading is older than `openaq.freshness_threshold_days` (7), as designed.

| Group | Stations | Last reading (UTC) | Age on 7 Dec |
|---|---|---|---|
| Offline since 19 to 26 Nov | Gajju Matta (Kahna), Forman Christian College | 19 Nov | 18 days |
| | Cantonment, College Road | 22 Nov | 15 days |
| | Samanabad | 24 Nov | 13 days |
| | Ravi Road, Shalimar Town | 25 Nov | 12 days |
| | Gulberg III | 26 Nov | 11 days |
| Stopped on 4 to 5 Dec | Civil Secretariat, HBFC Society (DHA Phase 5), IEEE (Punjab University), Model Town, Pak Arab | 5 Dec 13:00 to 14:00 | about 2 days |
| | Learning Alliance DHA, Sandha Road | 5 Dec 08:00 to 13:00 | about 2 days |
| | Foot and Mouth Disease Centre | 4 Dec 01:00 to 02:00 | 3 days |
| Still reporting | Barki, Lahore | 7 Dec 16:00 | live |
| **Possible gap in our data** | Kahna Hospital | OpenAQ: 5 Dec 14:00. Ours: **30 Nov 06:00** | not explained yet |

## What it means

- Eight stations have been offline for 11 to 18 days. The seven that stopped on 4 to 5 Dec at the same hour look like a network-wide outage.
  Only Barki reports now. If they stay offline, the 7-day rule skips them from about 12 Dec.
- `predictions.csv` only gets new rows for stations with fresh features, so live evidence for 10.5 grows slowly. The first scoring run had 9 predictions.
- Dead stations should be reviewed for the allowlist (`configs/pipeline_config.yaml`) and `docs/openaq_station_audit.md`, which listed them as LIVE on 2026-11-09.
- Kahna Hospital: OpenAQ shows readings after 30 Nov that we do not have. To check: fetch its hourly data for 30 Nov to 5 Dec directly and compare with `data/raw/openaq`.

Related: Module 10.5 (`docs/evidence/10.5_dagshub_monitoring_run.txt`), risk 2 and 5 in `docs/risk_assessment.md`.
