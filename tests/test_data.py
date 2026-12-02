"""Tests for src/data/validate.py and the weather/station merge (Modules 1.3 and 1.2).

Run from the repo root: python -m pytest tests/test_data.py
"""

import logging

import pandas as pd
import pytest

from src.data.ingest_weather import merge_weather_with_stations
from src.data.validate import (
    drop_bad_rows,
    filter_fresh_stations,
    load_config,
    raw_columns,
    validate,
)

NOW = pd.Timestamp("2026-11-16 12:00", tz="UTC")
NAN = float("nan")


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def make_df(cfg, station_id=4527035, hours=3, end=NOW):
    """A small valid frame: one station, `hours` hourly rows ending at `end`."""
    df = pd.DataFrame({
        "station_id": station_id,
        "timestamp": pd.date_range(end=end, periods=hours, freq="h"),
    })
    for col in raw_columns(cfg):
        df[col] = 10.0
    df["station_rh"] = 50.0
    df["relative_humidity_2m"] = 50.0
    df["wind_dir_sin"] = 0.5
    df["wind_dir_cos"] = 0.5
    df["surface_pressure"] = 990.0
    df["cloud_cover"] = 20.0
    return df


# ---- schema ----------------------------------------------------------------
def test_valid_frame_passes(cfg):
    clean, passed = validate(make_df(cfg), cfg, now=NOW)
    assert passed and len(clean) == 3


def test_missing_column_fails(cfg):
    _, passed = validate(make_df(cfg).drop(columns=["pm25"]), cfg, now=NOW)
    assert not passed


def test_unknown_station_fails(cfg):
    _, passed = validate(make_df(cfg, station_id=1894641), cfg, now=NOW)  # Clarity, excluded
    assert not passed


def test_wrong_type_fails(cfg):
    df = make_df(cfg)
    df["pm25"] = "high"
    _, passed = validate(df, cfg, now=NOW)
    assert not passed


# ---- ranges ----------------------------------------------------------------
@pytest.mark.parametrize("col,value", [
    ("pm25", -1), ("pm1", -5), ("pm25", 1001),
    ("station_rh", 101), ("relative_humidity_2m", -1),
    ("wind_speed_10m", -2), ("wind_dir_sin", 1.5),
])
def test_out_of_range_fails(cfg, col, value):
    df = make_df(cfg)
    df.loc[0, col] = value
    _, passed = validate(df, cfg, now=NOW)
    assert not passed


# ---- dropping bad rows -----------------------------------------------------
def test_drops_row_when_pm1_and_pm25_both_missing(cfg, caplog):
    df = make_df(cfg)
    df.loc[0, ["pm1", "pm25"]] = NAN
    with caplog.at_level(logging.WARNING):
        clean, passed = validate(df, cfg, now=NOW)
    assert passed and len(clean) == 2
    assert "Dropped 1 rows" in caplog.text


def test_keeps_row_when_only_one_pm_missing(cfg):
    df = make_df(cfg)
    df.loc[0, "pm1"] = NAN
    assert len(drop_bad_rows(df)) == 3


def test_drops_row_when_all_three_dispersion_missing(cfg):
    df = make_df(cfg)
    df.loc[1, ["boundary_layer_height", "wind_speed_10m", "relative_humidity_2m"]] = NAN
    assert len(drop_bad_rows(df)) == 2


def test_keeps_row_when_only_one_dispersion_missing(cfg):
    df = make_df(cfg)
    df.loc[1, "boundary_layer_height"] = NAN
    assert len(drop_bad_rows(df)) == 3


# ---- freshness -------------------------------------------------------------
def test_stale_station_is_skipped_with_warning(cfg, caplog):
    fresh = make_df(cfg, station_id=4527035)
    stale = make_df(cfg, station_id=4535267, end=NOW - pd.Timedelta(days=8))
    with caplog.at_level(logging.WARNING):
        out = filter_fresh_stations(pd.concat([fresh, stale]), cfg, now=NOW)
    assert set(out["station_id"]) == {4527035}
    assert "Skipping station 4535267" in caplog.text


def test_station_inside_7_days_is_kept(cfg):
    df = make_df(cfg, end=NOW - pd.Timedelta(days=6))
    assert len(filter_fresh_stations(df, cfg, now=NOW)) == 3


def test_station_with_no_pm_for_over_7_days_is_skipped(cfg):
    # Rows keep arriving but pm1/pm25 are empty (Barki case): after dropping, nothing recent is left.
    old = make_df(cfg, station_id=4515157, end=NOW - pd.Timedelta(days=20))
    recent = make_df(cfg, station_id=4515157, end=NOW)
    recent[["pm1", "pm25"]] = NAN
    clean, passed = validate(pd.concat([old, recent]), cfg, now=NOW)
    assert passed and clean.empty


def test_freshness_can_be_turned_off_for_history(cfg):
    df = make_df(cfg, end=NOW - pd.Timedelta(days=100))
    clean, passed = validate(df, cfg, now=NOW, apply_freshness=False)
    assert passed and len(clean) == 3


# ===========================================================================
# Merging weather onto station rows by UTC hour — Module 6.1
# ===========================================================================
HOURS = pd.date_range("2026-11-16 00:00", periods=3, freq="h", tz="UTC")


def write_partition(root, date, name, df):
    path = root / f"date={date}" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def write_sources(tmp_path, stations, weather):
    """Save one station partition and one weather partition; return the two directories."""
    openaq_dir = tmp_path / "openaq"
    weather_dir = tmp_path / "weather"
    write_partition(openaq_dir, "2026-11-16", "openaq.parquet", stations)
    write_partition(weather_dir, "2026-11-16", "weather.parquet", weather)
    return weather_dir, openaq_dir


def station_rows(timestamps, pm25, station_id=4527035):
    return pd.DataFrame({
        "station_id": station_id,
        "timestamp": timestamps,
        "pm25": pm25,
    })


def weather_rows(timestamps, temperature):
    return pd.DataFrame({"timestamp": timestamps, "temperature_2m": temperature})


def test_weather_lands_on_the_matching_utc_hour(tmp_path):
    weather_dir, openaq_dir = write_sources(
        tmp_path,
        station_rows(HOURS, [100.0, 110.0, 120.0]),
        weather_rows(HOURS, [16.0, 17.0, 18.0]),
    )
    merged = merge_weather_with_stations(weather_dir, openaq_dir).sort_values("timestamp")

    assert len(merged) == 3  # one row per station-hour, nothing duplicated
    assert list(merged["temperature_2m"]) == [16.0, 17.0, 18.0]
    assert list(merged["pm25"]) == [100.0, 110.0, 120.0]


def test_station_hour_without_weather_keeps_the_row_and_leaves_weather_empty(tmp_path):
    weather_dir, openaq_dir = write_sources(
        tmp_path,
        station_rows(HOURS, [100.0, 110.0, 120.0]),
        weather_rows(HOURS[:2], [16.0, 17.0]),  # the last hour has no weather yet
    )
    merged = merge_weather_with_stations(weather_dir, openaq_dir).sort_values("timestamp")

    assert len(merged) == 3
    assert pd.isna(merged.iloc[2]["temperature_2m"])


def test_duplicated_station_hour_is_deduplicated_keeping_the_last(tmp_path):
    stations = pd.concat([
        station_rows(HOURS, [100.0, 110.0, 120.0]),
        station_rows(HOURS[:1], [999.0]),  # the same hour pulled again
    ])
    weather_dir, openaq_dir = write_sources(tmp_path, stations, weather_rows(HOURS, [16.0, 17.0, 18.0]))
    merged = merge_weather_with_stations(weather_dir, openaq_dir).sort_values("timestamp")

    assert len(merged) == 3
    assert merged.iloc[0]["pm25"] == 999.0


def test_merged_types_are_utc_timestamps_and_numbers(tmp_path):
    weather_dir, openaq_dir = write_sources(
        tmp_path,
        station_rows(HOURS, [100.0, 110.0, 120.0]),
        weather_rows(HOURS, [16.0, 17.0, 18.0]),
    )
    merged = merge_weather_with_stations(weather_dir, openaq_dir)

    assert str(merged["timestamp"].dt.tz) == "UTC"
    assert pd.api.types.is_numeric_dtype(merged["pm25"])
    assert pd.api.types.is_numeric_dtype(merged["temperature_2m"])
    assert pd.api.types.is_integer_dtype(merged["station_id"])


def test_no_weather_or_no_station_data_returns_an_empty_frame(tmp_path, caplog):
    empty_weather = tmp_path / "weather"
    empty_weather.mkdir()
    openaq_dir = tmp_path / "openaq"
    write_partition(openaq_dir, "2026-11-16", "openaq.parquet", station_rows(HOURS, [1.0, 2.0, 3.0]))

    with caplog.at_level(logging.WARNING):
        assert merge_weather_with_stations(empty_weather, openaq_dir).empty
    assert "No weather data found" in caplog.text
