# Feature Store (Feast)

Owner of this document: **Faryal** (Module 4.4). Feast repo: Faryal (4.1), offline store: Mahnoor (4.2),
online store and batch prediction: Fatima (4.3).

The feature list is stored once in `configs/pipeline_config.yaml` (`features:`). The Feast definitions in
`src/feature_store/feature_repo/features.py` must match it exactly (checked by `tests/test_feature_store.py`).

## 1. How it fits together

```
raw OpenAQ + Open-Meteo  --dvc repro (src.features.preprocessing)-->  data/processed/features.parquet
                                                                          |  (offline store, FileSource)
                                   +--------------------------------------+---------------------------+
                                   | training: src.feature_store.offline_store.get_training_data      |
                                   | serving:  materialize.py -> SQLite online store -> batch_predict |
                                   +-------------------------------------------------------------------+
```

- **Entity:** `station_id` (INT64, the OpenAQ station ID). One row = one station at one UTC hour.
- **Feature view:** `smog_features`, one view with all 23 features.
- **Source:** `data/processed/features.parquet` (a Feast `FileSource`, timestamp column `timestamp`, UTC).
  The file also holds the 3 label columns. They are **not** part of the feature view, so Feast never serves
  labels to the online store. The offline training query adds them separately.
- **Registry:** `data/registry.db`. **Online store:** `data/online_store.db` (SQLite). Both are local files
  (paths in `feature_store.yaml` are relative to the feature repo folder).

Set up and run (from the repo root):

```
python -m src.features.preprocessing                       # or: dvc repro
PYTHONPATH=. feast -c src/feature_store/feature_repo apply # register the feature view
python -m src.feature_store.materialize                    # offline -> online store
python -m src.feature_store.offline_store                  # training data (features + labels)
```

## 2. Features

| Group | Feature | Type | Source | Logic |
|---|---|---|---|---|
| Station pollutants | `pm1` | Float64 | OpenAQ | Hourly PM1 (ug/m3) from the station |
| | `pm25` | Float64 | OpenAQ | Hourly PM2.5 (ug/m3) from the station |
| | `particle_count_03` | Float64 | OpenAQ (`um003`) | Hourly particle count from the station |
| Station weather | `station_temp` | Float64 | OpenAQ | Hourly temperature at the station |
| | `station_rh` | Float64 | OpenAQ | Hourly relative humidity at the station |
| City weather | `temperature_2m` | Float64 | Open-Meteo | Observed value at hour t, one point for Lahore |
| | `relative_humidity_2m` | Float64 | Open-Meteo | same |
| | `dew_point_2m` | Float64 | Open-Meteo | same |
| | `precipitation` | Float64 | Open-Meteo | same |
| | `wind_speed_10m` | Float64 | Open-Meteo | same |
| | `wind_dir_sin` | Float64 | Open-Meteo | `sin(wind_direction_10m in radians)` |
| | `wind_dir_cos` | Float64 | Open-Meteo | `cos(wind_direction_10m in radians)` |
| | `surface_pressure` | Float64 | Open-Meteo | Observed value at hour t |
| | `cloud_cover` | Float64 | Open-Meteo | same |
| | `boundary_layer_height` | Float64 | Open-Meteo | same (low value = smog trapped near the ground) |
| Recent history | `pm25_lag_1h` | Float64 | computed | station `pm25` 1 hour earlier (`shift(1)` on the hourly grid) |
| | `pm25_lag_3h` | Float64 | computed | `pm25` 3 hours earlier |
| | `pm25_lag_24h` | Float64 | computed | `pm25` 24 hours earlier |
| | `pm25_roll_mean_3h` | Float64 | computed | mean of hours t-2..t, needs at least 2 readings |
| | `pm25_roll_mean_24h` | Float64 | computed | mean of hours t-23..t, needs at least 13 readings |
| Calendar | `hour_of_day` | Int64 | computed | 0-23, from the UTC timestamp |
| | `day_of_week` | Int64 | computed | 0 = Monday, from the UTC timestamp |
| | `month` | Int64 | computed | 1-12, from the UTC timestamp |

All computed features use the present and the past only (positive shifts). A feature never looks into the
future (no-leakage rule). Weather features are observed weather, not forecasts. All timestamps are UTC.

Rows with any missing feature are dropped by `src.features.preprocessing`, so the offline store has no nulls.

## 3. Freshness

| Layer | Rule |
|---|---|
| Feature view `ttl` | 24 hours. Feast does not return a feature value older than 24 hours before the request time. |
| Hourly ingestion | `materialize_incremental` loads only rows that are new since the last run. |
| Station freshness | A station with no reading in the last **7 days** (`openaq.freshness_threshold_days`) is skipped for that run and a warning is logged (`filter_fresh_stations`). It stays on the allowlist. |
| Label delay | `features.parquet` only holds rows that already have labels, so its newest row is about 15 hours old. Predictions use that newest row. |

## 4. Training-serving consistency

Training reads the offline store; serving reads the online store. Both come from the same
`features.parquet`, so the values must be identical. `tests/test_feature_store.py` checks this
(training-serving skew test): for every station, the online features equal the newest offline row.

## 5. Production choice

Local files are enough for this course project (no cost, easy to delete). For production we would use:

- **Offline store:** S3 + Parquet queried with Athena, or a data warehouse (BigQuery, Redshift).
- **Online store:** **Redis** (lowest latency) or **DynamoDB** (managed, no servers on AWS).
- **Registry:** a shared registry in S3 or SQL, so every service sees the same definitions.

SQLite is a single local file and cannot be shared by several API replicas, which is why it is not used in production.
