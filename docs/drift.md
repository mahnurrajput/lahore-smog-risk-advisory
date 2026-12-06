# Drift check (Module 10.3)

`src/monitoring/drift_check.py` asks one question: do the features of the last 7 days look
different from the data the model was trained on? The retraining DAG runs it every day
(`drift_check` task) and keeps the last printed line, `True` or `False`.

```bash
python -m src.monitoring.drift_check              # real check
python -m src.monitoring.drift_check --simulate   # demo: forces a clear shift
```

## How it decides

| Part | Rule |
|---|---|
| Reference | The training rows, cut exactly as in training (`time_split`: everything before the test period and the 1-day gap) |
| Current | The newest `monitoring.window_days` (7) days in `data/processed/features.parquet`, counted back from its newest row |
| Features checked | The 23 model features minus the calendar ones (`hour_of_day`, `day_of_week`, `month`): a 7-day window always differs on those, so they would give a false alarm |
| Test | Evidently `DataDriftPreset`, default test per feature |
| Drift | At least `monitoring.drift_share_threshold` (50%) of the checked features drifted |
| Output | Summary lines, then `True` / `False` as the last line; HTML report at `data/monitoring/drift_report.html` (about 3 MB, git-ignored, overwritten each run) |

Drift is a result, not an error: the exit code is 0 for both answers. A missing features file
or an empty window stops the task with an error instead.

All settings are in `configs/pipeline_config.yaml` under `monitoring:`.

## What the real data shows

On 2026-12-06 the reference was 141,720 training rows (2025-05-27 to 2026-10-31) and the current
window was 2,322 rows (2026-11-08 to 2026-11-15): **19 of 20 features drifted, so `True`**
(evidence: `evidence/10.3_drift_check.txt`).

This is mostly the season. The training data is mostly warm and monsoon months, and November is the
start of the smog season, with colder, drier, stiller air and more pollution. The check is correct, but
it means that all through the smog season it will likely say `True` every day, so the DAG will
retrain daily. If that is too often, raise `drift_share_threshold` or train with a full year of
data (which will include a smog season).

## Simulated drift scenario

If the demo data shows no real drift (for example in summer), `--simulate` shifts the current
window so the check is forced to find drift:

- PM1, PM2.5, particle count and the PM2.5 history features are multiplied by 3;
- humidity (`station_rh`, `relative_humidity_2m`) is lowered by 30 points (not below 0).

Only the copy in memory changes. `features.parquet` and the real model are not touched, and the
summary prints `[SIMULATED]` so the result cannot be mistaken for real data.

To show the whole chain in the demo:

1. Run `python -m src.monitoring.drift_check --simulate` and open `data/monitoring/drift_report.html`
   (drifted features are highlighted and the PM2.5 distributions are clearly apart).
2. In Airflow, run `retraining_dag`. The `decide` task logs its reasons; with drift (or a manual
   run) it continues to `version_data` and `trigger_kfp`.

The DAG itself always runs the real check. `--simulate` is for showing the check by hand.

## Tests

`tests/test_drift.py` uses small made-up data: no change gives `False`, a shift gives `True` and
names the feature, one drifted feature out of three stays below the 50% limit, calendar
features are skipped, the windows follow the training split, and `--simulate` changes only
pollution and humidity.
