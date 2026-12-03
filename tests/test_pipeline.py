"""End-to-end integration test (Module 6.3): features -> model -> advisory.

Made-up merged station + weather rows go through the real code:
    build_features (3.2) + window labels (3.1) -> baseline model (5.1, trained on
    tests/fixtures/sample_data.csv) -> 3 window predictions -> build_advisory (3.3).
No MLflow, Feast or network needed (runs in CI).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.advisory.advisory_mapper import build_advisory, load_thresholds as load_advisory_config
from src.data.ingest_weather import load_config
from src.features.preprocessing import build_features, drop_missing_features
from src.features.risk_labeling import add_window_labels, drop_unlabeled, load_thresholds
from src.models.train import build_baseline, load_model_params

CFG = load_config()
FEATURES = CFG["features"]
WINDOWS = CFG["labels"]["windows"]
LABELS = [w["label"] for w in WINDOWS]
CLASS_NAMES = {c["code"]: c["name"] for c in load_thresholds()}
SAMPLE_DATA_PATH = Path("tests/fixtures/sample_data.csv")


@pytest.fixture(scope="module")
def merged_rows():
    """One station, 4 days of hourly merged rows; PM2.5 swings through all 4 classes."""
    timestamps = pd.date_range("2026-11-10", periods=96, freq="h", tz="UTC")
    hours = np.arange(len(timestamps))
    pm25 = 130 + 120 * np.sin(2 * np.pi * hours / 24)  # 10 .. 250
    return pd.DataFrame({
        "station_id": 4527035,
        "timestamp": timestamps,
        "pm1": pm25 * 0.7,
        "pm25": pm25,
        "particle_count_03": pm25 * 30,
        "station_temp": 17.0,
        "station_rh": 70.0,
        "temperature_2m": 16.5,
        "relative_humidity_2m": 72.0,
        "dew_point_2m": 11.0,
        "precipitation": 0.0,
        "wind_speed_10m": 4.0,
        "wind_direction_10m": 300.0,  # converted to wind_dir_sin / wind_dir_cos
        "surface_pressure": 995.0,
        "cloud_cover": 20.0,
        "boundary_layer_height": 300.0,
    })


@pytest.fixture(scope="module")
def feature_rows(merged_rows):
    """Same steps as src.features.preprocessing.main (without reading files)."""
    df = build_features(merged_rows)
    df = add_window_labels(df, load_thresholds(), CFG["labels"])
    df = drop_unlabeled(df, CFG["labels"])
    return drop_missing_features(df, FEATURES)


@pytest.fixture(scope="module")
def model():
    """Baseline model trained on the shared labelled sample."""
    df = pd.read_csv(SAMPLE_DATA_PATH)
    m = build_baseline(load_model_params())
    m.fit(df[FEATURES], df[LABELS].astype(int))
    return m


def forecasts_for_row(model, row):
    """3 forecasts for one feature row, in the API contract shape (Section 5)."""
    X = row[FEATURES].to_frame().T.astype(float)
    codes = model.predict(X)[0]
    probas = model.predict_proba(X)
    t = row["timestamp"]
    return [
        {
            "window": w["name"],
            "start": t + pd.Timedelta(hours=w["start_hour"]),
            "end": t + pd.Timedelta(hours=w["end_hour"]),
            "risk_category": CLASS_NAMES[int(codes[i])],
            "confidence": float(probas[i][0].max()),
        }
        for i, w in enumerate(WINDOWS)
    ]


def test_features_have_all_model_inputs(feature_rows):
    assert len(feature_rows) > 0
    assert feature_rows[FEATURES].notna().all().all()
    assert set(feature_rows[LABELS].stack().unique()) <= set(CLASS_NAMES)


def test_model_predicts_3_windows_with_valid_classes(model, feature_rows):
    X = feature_rows[FEATURES].astype(float)
    y_pred = model.predict(X)
    probas = model.predict_proba(X)

    assert y_pred.shape == (len(feature_rows), len(WINDOWS))
    assert set(np.unique(y_pred)) <= set(CLASS_NAMES)
    assert len(probas) == len(WINDOWS)
    for p in probas:
        assert np.allclose(p.sum(axis=1), 1.0)


def test_end_to_end_advisory(model, feature_rows):
    # Row at 09:00 UTC -> first window starts 10:00 UTC = 3 PM Pakistan time
    row = feature_rows[feature_rows["timestamp"].dt.hour == 9].iloc[0]
    forecasts = forecasts_for_row(model, row)
    advisory = build_advisory(forecasts)

    assert [f["window"] for f in forecasts] == ["0-5h", "5-10h", "10-15h"]
    assert all(0 < f["confidence"] <= 1 for f in forecasts)
    assert advisory.startswith("3 PM–")
    assert advisory.endswith(load_advisory_config()["disclaimer"])
    for f in forecasts:
        assert f["risk_category"] in advisory

    # Neighbouring windows with the same category are joined into one sentence
    categories = [f["risk_category"] for f in forecasts]
    groups = 1 + sum(a != b for a, b in zip(categories, categories[1:]))
    assert advisory.count("—") == groups
