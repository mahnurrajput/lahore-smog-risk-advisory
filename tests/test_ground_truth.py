"""Tests for src.monitoring.ground_truth (Module 10.5): finding the predictions whose windows have ended."""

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


def test_ended_prediction_is_scored_and_unfinished_one_is_pending():
    actual = merged(lambda i: 20.0)                     # data ends at hour 71
    scored, pending = ground_truth.find_scorable(predictions(0, [0, 60]), actual, CFG, NOW)
    # hour 60 needs readings up to hour 75, which do not exist yet
    assert len(scored) == 1
    assert len(pending) == 1
    assert scored["risk_0_5h_actual"].iloc[0] == 0      # Safe, from the real PM2.5


def test_only_the_last_window_days_are_looked_at():
    actual = merged(lambda i: 20.0, hours=24 * 20)
    preds = predictions(0, [0, 24 * 13])                # day 0 and day 13
    now = START + pd.Timedelta(days=19)
    scored, pending = ground_truth.find_scorable(preds, actual, CFG, now)
    assert len(scored) == 1                             # day 0 is older than 7 days
    assert pending.empty


def test_nothing_in_the_window_gives_empty_results():
    actual = merged(lambda i: 20.0)
    scored, pending = ground_truth.find_scorable(predictions(0, []), actual, CFG, NOW)
    assert scored.empty and pending.empty
