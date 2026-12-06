"""Tests for src.monitoring.drift_check (Module 10.3), on small made-up data."""

import numpy as np
import pandas as pd

from src.data.ingest_weather import load_config
from src.monitoring import drift_check

FEATURES = ["pm25", "station_rh", "wind_speed_10m"]


def frame(rng, n, shift=0.0):
    return pd.DataFrame({
        "pm25": rng.normal(100 + shift * 100, 20, n),
        "station_rh": rng.normal(50, 10, n),
        "wind_speed_10m": rng.normal(5, 1, n),
    })


def test_same_data_is_not_drift():
    rng = np.random.default_rng(0)
    drift, details = drift_check.check_drift(frame(rng, 2000), frame(rng, 300), FEATURES, 0.5)
    assert drift is False
    assert details["drifted"] == []
    assert details["checked"] == 3


def test_shifted_data_is_drift_and_names_the_feature(tmp_path):
    rng = np.random.default_rng(0)
    current = frame(rng, 300)
    current["pm25"] += 150
    current["station_rh"] -= 30
    report = tmp_path / "out" / "drift.html"

    drift, details = drift_check.check_drift(frame(rng, 2000), current, FEATURES, 0.5, report)

    assert drift is True
    assert {"pm25", "station_rh"} <= set(details["drifted"])
    assert report.stat().st_size > 0  # the HTML report was saved (folder created)


def test_one_drifted_feature_is_below_the_share_threshold():
    rng = np.random.default_rng(0)
    current = frame(rng, 300)
    current["pm25"] += 150          # 1 of 3 features = 33%, below 50%
    drift, details = drift_check.check_drift(frame(rng, 2000), current, FEATURES, 0.5)
    assert details["drifted"] == ["pm25"]
    assert drift is False


def test_calendar_features_are_not_checked():
    cfg = load_config()
    checked = drift_check.checked_features(cfg)
    assert not {"hour_of_day", "day_of_week", "month"} & set(checked)
    assert len(checked) == len(cfg["features"]) - 3


def test_windows_follow_the_training_split():
    cfg = load_config()
    times = pd.date_range("2026-01-01", "2026-03-31 23:00", freq="h", tz="UTC")
    df = pd.DataFrame({"timestamp": times})
    split = {"test_days": 14, "gap_days": 1}

    reference, current = drift_check.split_windows(df, cfg, split)

    newest = times.max()
    assert current["timestamp"].min() > newest - pd.Timedelta(days=cfg["monitoring"]["window_days"])
    assert current["timestamp"].max() == newest
    # training rows stop before the test period and the gap, so they never reach the current window
    assert reference["timestamp"].max() < newest - pd.Timedelta(days=14 + 1) + pd.Timedelta(hours=1)
    assert reference["timestamp"].max() < current["timestamp"].min()


def test_simulate_drift_changes_pollution_and_humidity_only():
    current = pd.DataFrame({"pm25": [10.0], "station_rh": [50.0], "wind_speed_10m": [5.0]})
    simulated = drift_check.simulate_drift(current)
    assert simulated["pm25"][0] == 30.0
    assert simulated["station_rh"][0] == 20.0
    assert simulated["wind_speed_10m"][0] == 5.0
    assert current["pm25"][0] == 10.0   # the input is not changed
