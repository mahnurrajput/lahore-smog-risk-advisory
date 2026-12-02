"""Tests for labels (Module 3.1) and feature engineering (Module 3.2, tested in 6.1).

Uses small made-up data and the real config files. Run from the repo root:
    python -m pytest tests/test_features.py
"""

import math

import pandas as pd
import pytest

from src.data.ingest_weather import load_config
from src.features.preprocessing import (
    add_calendar_and_wind,
    add_pm25_history,
    build_features,
    build_hourly_grid,
    drop_missing_features,
)
from src.features.risk_labeling import (
    add_window_labels,
    drop_unlabeled,
    load_label_config,
    load_thresholds,
    pm25_to_category,
)

CLASSES = load_thresholds()
LABEL_CFG = load_label_config()
START = pd.Timestamp("2025-01-01 00:00", tz="UTC")


def make_station(station_id, values, skip_hours=()):
    """Hourly rows for one station from START. Hours in skip_hours are left out (missing)."""
    rows = [
        {"station_id": station_id, "timestamp": START + pd.Timedelta(hours=h), "pm25": v}
        for h, v in enumerate(values)
        if h not in skip_hours
    ]
    return pd.DataFrame(rows)


def label_at(df, column, hour=0):
    return df.loc[df["timestamp"] == START + pd.Timedelta(hours=hour), column].iloc[0]


@pytest.mark.parametrize(
    "value, expected",
    [
        (0, 0),
        (35.4, 0),
        (35.49, 0),  # truncated to 35.4
        (35.5, 1),
        (55.4, 1),
        (55.5, 2),
        (125.4, 2),
        (125.5, 3),
        (900, 3),
    ],
)
def test_boundary_values(value, expected):
    assert pm25_to_category(value, CLASSES) == expected


@pytest.mark.parametrize("value", [None, math.nan, -1])
def test_missing_or_negative_returns_none(value):
    assert pm25_to_category(value, CLASSES) is None


def test_window_label_uses_future_average():
    # hours 0-5 = 20 (Safe), hours 6-15 = 200 (Hazardous)
    df = make_station(1, [20] * 6 + [200] * 10)
    out = add_window_labels(df, CLASSES, LABEL_CFG)
    assert label_at(out, "risk_0_5h") == 0
    assert label_at(out, "risk_5_10h") == 3
    assert label_at(out, "risk_10_15h") == 3


def test_missing_hours_min_3_readings():
    values = [100] * 16  # Unhealthy
    # hours 1, 2 missing -> window t+1..t+5 has 3 readings -> labelled
    out = add_window_labels(make_station(1, values, skip_hours={1, 2}), CLASSES, LABEL_CFG)
    assert label_at(out, "risk_0_5h") == 2
    # hours 1, 2, 3 missing -> only 2 readings -> empty label
    out = add_window_labels(make_station(1, values, skip_hours={1, 2, 3}), CLASSES, LABEL_CFG)
    assert pd.isna(label_at(out, "risk_0_5h"))


def test_last_15_hours_dropped():
    df = pd.concat([make_station(1, [50] * 40), make_station(2, [150] * 40)])
    out = drop_unlabeled(add_window_labels(df, CLASSES, LABEL_CFG), LABEL_CFG)
    for station_id in (1, 2):
        station = out[out["station_id"] == station_id]
        assert len(station) == 25
        assert station["timestamp"].max() == START + pd.Timedelta(hours=24)
    # stations do not leak into each other's labels
    assert (out.loc[out["station_id"] == 1, "risk_10_15h"] == 1).all()
    assert (out.loc[out["station_id"] == 2, "risk_10_15h"] == 3).all()


# ===========================================================================
# Feature engineering (src/features/preprocessing.py) — Module 6.1
# ===========================================================================
NAN = float("nan")

# Features that preprocessing.py computes itself (the rest come from ingestion).
COMPUTED_FEATURES = [
    "pm25_lag_1h", "pm25_lag_3h", "pm25_lag_24h",
    "pm25_roll_mean_3h", "pm25_roll_mean_24h",
    "hour_of_day", "day_of_week", "month",
    "wind_dir_sin", "wind_dir_cos",
]


def at_hour(df, hour):
    """The single row for START + `hour` hours."""
    return df.loc[df["timestamp"] == START + pd.Timedelta(hours=hour)].iloc[0]


# ---- hourly grid -----------------------------------------------------------
def test_grid_turns_a_missing_hour_into_an_empty_row():
    out = build_hourly_grid(make_station(1, [10.0] * 5, skip_hours={2}))
    assert len(out) == 5  # hour 2 is back, as an empty row
    assert pd.isna(at_hour(out, 2)["pm25"])
    assert at_hour(out, 2)["station_id"] == 1  # the key is still filled in


def test_grid_keeps_the_last_reading_of_a_duplicated_hour():
    df = pd.concat([make_station(1, [10.0, 10.0]), make_station(1, [99.0, 99.0])])
    out = build_hourly_grid(df)
    assert len(out) == 2
    assert (out["pm25"] == 99.0).all()


def test_grid_runs_from_each_station_first_to_its_own_last_hour():
    out = build_hourly_grid(pd.concat([make_station(1, [10.0] * 3), make_station(2, [20.0] * 5)]))
    assert len(out[out["station_id"] == 1]) == 3
    assert len(out[out["station_id"] == 2]) == 5


# ---- lag features ----------------------------------------------------------
def test_lags_read_exactly_1_3_and_24_hours_back():
    # pm25 at hour h is h, so a lag of N hours must read h - N
    out = add_pm25_history(build_hourly_grid(make_station(1, [float(h) for h in range(30)])))
    row = at_hour(out, 25)
    assert row["pm25"] == 25
    assert row["pm25_lag_1h"] == 24
    assert row["pm25_lag_3h"] == 22
    assert row["pm25_lag_24h"] == 1


def test_lags_are_empty_before_there_is_enough_history():
    out = add_pm25_history(build_hourly_grid(make_station(1, [float(h) for h in range(5)])))
    assert pd.isna(at_hour(out, 0)["pm25_lag_1h"])
    assert pd.isna(at_hour(out, 4)["pm25_lag_24h"])
    assert at_hour(out, 1)["pm25_lag_1h"] == 0


def test_a_missing_hour_leaves_the_lag_empty_instead_of_shifting_rows():
    # Without the hourly grid, hour 2's "1 hour ago" would wrongly be hour 0.
    out = add_pm25_history(build_hourly_grid(make_station(1, [10.0, 20.0, 30.0, 40.0], skip_hours={1})))
    assert pd.isna(at_hour(out, 2)["pm25_lag_1h"])
    assert at_hour(out, 3)["pm25_lag_1h"] == 30.0


def test_lags_do_not_cross_stations():
    df = pd.concat([make_station(1, [10.0] * 3), make_station(2, [20.0] * 3)])
    out = add_pm25_history(build_hourly_grid(df))
    station_2 = out[out["station_id"] == 2].sort_values("timestamp")
    assert pd.isna(station_2.iloc[0]["pm25_lag_1h"])  # not station 1's last value
    assert station_2.iloc[1]["pm25_lag_1h"] == 20.0


# ---- rolling means ---------------------------------------------------------
def test_rolling_mean_covers_t_minus_2_to_t_inclusive():
    out = add_pm25_history(build_hourly_grid(make_station(1, [10.0, 20.0, 30.0, 40.0, 50.0])))
    assert at_hour(out, 2)["pm25_roll_mean_3h"] == 20.0  # (10 + 20 + 30) / 3
    assert at_hour(out, 3)["pm25_roll_mean_3h"] == 30.0  # (20 + 30 + 40) / 3


def test_rolling_mean_needs_more_than_half_of_its_hours():
    out = add_pm25_history(build_hourly_grid(make_station(1, [10.0, 20.0, 30.0])))
    assert pd.isna(at_hour(out, 0)["pm25_roll_mean_3h"])  # 1 of 3 readings
    assert at_hour(out, 1)["pm25_roll_mean_3h"] == 15.0   # 2 of 3 readings

    out = add_pm25_history(build_hourly_grid(make_station(1, [10.0] * 20)))
    assert pd.isna(at_hour(out, 11)["pm25_roll_mean_24h"])  # 12 of 24 readings
    assert at_hour(out, 12)["pm25_roll_mean_24h"] == 10.0   # 13 of 24 readings


# ---- calendar and wind -----------------------------------------------------
def test_calendar_features_come_from_the_utc_timestamp():
    df = pd.DataFrame({
        "station_id": [1],
        "timestamp": [pd.Timestamp("2025-03-05 09:00", tz="UTC")],  # a Wednesday
        "pm25": [10.0],
    })
    out = add_calendar_and_wind(df)
    assert out.loc[0, "hour_of_day"] == 9
    assert out.loc[0, "day_of_week"] == 2  # Monday = 0
    assert out.loc[0, "month"] == 3


@pytest.mark.parametrize("degrees, expected_sin, expected_cos", [
    (0, 0.0, 1.0),
    (90, 1.0, 0.0),
    (180, 0.0, -1.0),
    (270, -1.0, 0.0),
])
def test_wind_direction_becomes_sin_and_cos(degrees, expected_sin, expected_cos):
    df = pd.DataFrame({"station_id": [1], "timestamp": [START], "wind_direction_10m": [float(degrees)]})
    out = add_calendar_and_wind(df)
    assert out.loc[0, "wind_dir_sin"] == pytest.approx(expected_sin, abs=1e-9)
    assert out.loc[0, "wind_dir_cos"] == pytest.approx(expected_cos, abs=1e-9)
    assert "wind_direction_10m" not in out.columns


def test_wind_at_1_and_359_degrees_is_close():
    df = pd.DataFrame({
        "station_id": [1, 1],
        "timestamp": [START, START + pd.Timedelta(hours=1)],
        "wind_direction_10m": [1.0, 359.0],
    })
    out = add_calendar_and_wind(df)
    distance = math.hypot(
        out.loc[0, "wind_dir_sin"] - out.loc[1, "wind_dir_sin"],
        out.loc[0, "wind_dir_cos"] - out.loc[1, "wind_dir_cos"],
    )
    assert distance < 0.05


def test_wind_already_converted_by_ingestion_is_left_alone():
    df = pd.DataFrame({
        "station_id": [1], "timestamp": [START],
        "wind_dir_sin": [0.5], "wind_dir_cos": [-0.5],
    })
    out = add_calendar_and_wind(df)
    assert out.loc[0, "wind_dir_sin"] == 0.5
    assert out.loc[0, "wind_dir_cos"] == -0.5


# ---- the no-leakage rule ---------------------------------------------------
def test_features_never_use_a_future_value():
    """A spike at hour 25 must not change any feature at an earlier hour."""
    calm_values = [10.0] * 30
    spiked_values = [10.0] * 30
    spiked_values[25] = 900.0

    calm = build_features(make_station(1, calm_values)).sort_values("timestamp")
    spiked = build_features(make_station(1, spiked_values)).sort_values("timestamp")

    cutoff = START + pd.Timedelta(hours=25)
    pd.testing.assert_frame_equal(
        calm[calm["timestamp"] < cutoff].reset_index(drop=True),
        spiked[spiked["timestamp"] < cutoff].reset_index(drop=True),
    )
    # ...but the hour after the spike does see it
    assert at_hour(spiked, 26)["pm25_lag_1h"] == 900.0


# ---- dropping rows and the config contract ---------------------------------
def test_rows_with_any_missing_feature_are_dropped():
    df = pd.DataFrame({"pm25": [1.0, 2.0, NAN], "station_temp": [1.0, NAN, 3.0]})
    out = drop_missing_features(df, ["pm25", "station_temp"])
    assert len(out) == 1
    assert out.loc[0, "pm25"] == 1.0  # index was reset


def test_every_computed_feature_is_in_the_config_and_in_the_output():
    cfg = load_config()
    df = make_station(1, [10.0] * 30)
    df["wind_direction_10m"] = 45.0
    out = build_features(df)
    for column in COMPUTED_FEATURES:
        assert column in cfg["features"], f"{column} missing from pipeline_config.yaml"
        assert column in out.columns, f"{column} not produced by build_features"
