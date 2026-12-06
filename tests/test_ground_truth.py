"""Tests for src.monitoring.ground_truth (Module 10.5), on small made-up data."""

import pandas as pd

from src.data.ingest_weather import load_config
from src.monitoring import ground_truth

CFG = load_config()
LABELS = [w["label"] for w in CFG["labels"]["windows"]]
START = pd.Timestamp("2026-11-01", tz="UTC")


def merged(pm25_for_hour, hours=72, station=1):
    """Hourly actual data for one station, from START."""
    times = pd.date_range(START, periods=hours, freq="h")
    return pd.DataFrame({"station_id": station, "timestamp": times,
                         "pm25": [pm25_for_hour(i) for i in range(hours)]})


def predictions(code, hours, station=1, version="3"):
    times = [START + pd.Timedelta(hours=h) for h in hours]
    df = pd.DataFrame({"station_id": station, "timestamp": times, "model_version": version})
    for label in LABELS:
        df[label] = code
    return df


NOW = START + pd.Timedelta(hours=71)


def test_perfect_forecast_scores_one():
    actual = merged(lambda i: 20.0)                     # always Safe (0)
    row = ground_truth.score_predictions(predictions(0, [0, 1, 2]), actual, CFG, NOW)
    assert row["n_scored"] == 3
    assert row["n_pending"] == 0
    assert row["avg_accuracy"] == 1.0
    assert row["model_versions"] == "3"


def test_wrong_forecast_scores_zero():
    actual = merged(lambda i: 20.0)                     # Safe, but we said Hazardous (3)
    row = ground_truth.score_predictions(predictions(3, [0, 1, 2]), actual, CFG, NOW)
    assert row["avg_accuracy"] == 0.0
    assert row["avg_macro_f1"] == 0.0


def test_prediction_with_unfinished_windows_is_pending_not_scored():
    actual = merged(lambda i: 20.0)                     # data ends at hour 71
    row = ground_truth.score_predictions(predictions(0, [0, 60]), actual, CFG, NOW)
    # hour 60 needs readings up to hour 75, which do not exist yet
    assert row["n_scored"] == 1
    assert row["n_pending"] == 1


def test_only_the_last_window_days_are_scored():
    actual = merged(lambda i: 20.0, hours=24 * 20)
    preds = predictions(0, [0, 24 * 13])                # day 0 and day 13
    now = START + pd.Timedelta(days=19)
    row = ground_truth.score_predictions(preds, actual, CFG, now)
    assert row["n_scored"] == 1                         # day 0 is older than 7 days


def test_nothing_scorable_returns_none():
    actual = merged(lambda i: 20.0)
    assert ground_truth.score_predictions(predictions(0, [70]), actual, CFG, NOW) is None
    assert ground_truth.score_predictions(predictions(0, []), actual, CFG, NOW) is None


def test_mixed_result_gives_partial_accuracy():
    # PM2.5 steps from Safe to Hazardous half way through the data
    actual = merged(lambda i: 20.0 if i < 36 else 200.0)
    preds = pd.concat([predictions(0, [0, 1]), predictions(3, [2, 3])], ignore_index=True)
    row = ground_truth.score_predictions(preds, actual, CFG, NOW)
    assert row["n_scored"] == 4
    assert 0.0 < row["avg_accuracy"] <= 1.0


def test_append_row_writes_header_once(tmp_path):
    actual = merged(lambda i: 20.0)
    row = ground_truth.score_predictions(predictions(0, [0, 1]), actual, CFG, NOW)
    path = tmp_path / "monitoring" / "performance.csv"
    ground_truth.append_row(row, path, LABELS)
    ground_truth.append_row(row, path, LABELS)

    saved = pd.read_csv(path)
    assert list(saved.columns) == ground_truth.csv_columns(LABELS)
    assert len(saved) == 2
    assert saved["avg_macro_f1"].iloc[-1] == row["avg_macro_f1"]   # the column the DAG reads
