"""Tests for the Feast feature store.

Offline retrieval (Module 4.2): uses a tiny temporary Feast repo, so no real data
or registry is needed (runs in CI).
"""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from feast import FeatureStore, FeatureView, FileSource
from feast.types import Int64

from src.data.ingest_weather import load_config
from src.data.validate import filter_fresh_stations
from src.feature_store.feature_repo.entities import station
from src.feature_store.feature_repo.feature_views import smog_features_view
from src.feature_store.feature_repo.features import ALL_FEATURES
from src.feature_store.offline_store import FEATURE_VIEW, get_training_data

CFG = load_config()
LABELS = [w["label"] for w in CFG["labels"]["windows"]]
INT_FEATURES = {f.name for f in ALL_FEATURES if f.dtype == Int64}

FEATURE_STORE_YAML = """project: test_smog
provider: local
registry: registry.db
online_store:
  type: sqlite
  path: online_store.db
offline_store:
  type: file
entity_key_serialization_version: 2
"""


@pytest.fixture(scope="module")
def tiny_repo(tmp_path_factory):
    """2 stations x 6 hours of made-up features + labels, registered in a temp Feast repo."""
    repo = tmp_path_factory.mktemp("feast_repo")
    rng = np.random.default_rng(0)

    timestamps = pd.date_range("2025-01-01", periods=6, freq="h", tz="UTC")
    df = pd.DataFrame([(s, t) for s in (1, 2) for t in timestamps], columns=["station_id", "timestamp"])
    for name in CFG["features"]:
        if name in INT_FEATURES:
            df[name] = rng.integers(0, 24, len(df))
        else:
            df[name] = rng.uniform(0, 100, len(df)).round(1)
    for label in LABELS:
        df[label] = rng.integers(0, 4, len(df))

    parquet = repo / "features.parquet"
    df.to_parquet(parquet, index=False)
    (repo / "feature_store.yaml").write_text(FEATURE_STORE_YAML)

    view = FeatureView(
        name=FEATURE_VIEW,
        entities=[station],
        schema=ALL_FEATURES,
        source=FileSource(path=str(parquet), timestamp_field="timestamp"),
        ttl=timedelta(hours=24),
    )
    FeatureStore(repo_path=str(repo)).apply([station, view])

    cfg = {
        **CFG,
        "paths": {**CFG["paths"], "features": str(parquet)},
        "feast": {**CFG["feast"], "repo_path": str(repo)},
    }
    return cfg, df


def test_offline_retrieval_columns(tiny_repo):
    cfg, _ = tiny_repo
    out = get_training_data(cfg)
    assert list(out.columns) == ["station_id", "timestamp"] + CFG["features"] + LABELS


def test_offline_retrieval_rows_and_no_missing(tiny_repo):
    cfg, df = tiny_repo
    out = get_training_data(cfg)
    assert len(out) == len(df)
    assert out.isna().sum().sum() == 0


def test_offline_retrieval_values_match_input(tiny_repo):
    cfg, df = tiny_repo
    out = get_training_data(cfg)
    expected = df.sort_values(["station_id", "timestamp"]).reset_index(drop=True)[out.columns]
    pd.testing.assert_frame_equal(out, expected, check_dtype=False)


# ---------------------------------------------------------------------------
# Online store + batch prediction (Module 4.3)
# ---------------------------------------------------------------------------

from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.multioutput import MultiOutputClassifier  # noqa: E402

from src.feature_store.materialize import materialize  # noqa: E402
from src.serving import batch_predict  # noqa: E402


@pytest.fixture(scope="module")
def online_cfg(tiny_repo, tmp_path_factory):
    """tiny_repo materialized into its online store; stations 1 and 2 on the allowlist."""
    cfg, df = tiny_repo
    cfg = {
        **cfg,
        "openaq": {**cfg["openaq"], "stations": [{"id": 1, "name": "one"}, {"id": 2, "name": "two"}]},
        "paths": {**cfg["paths"], "predictions": str(tmp_path_factory.mktemp("pred") / "predictions.csv")},
    }
    materialize(cfg, end_date=df["timestamp"].max() + pd.Timedelta(hours=1))
    return cfg, df


def test_online_store_has_newest_row_per_station(online_cfg):
    cfg, df = online_cfg
    out = batch_predict.get_online_features(cfg)
    newest = df.sort_values("timestamp").groupby("station_id").tail(1)
    expected = newest.sort_values("station_id").reset_index(drop=True)[out.columns]
    pd.testing.assert_frame_equal(out.sort_values("station_id").reset_index(drop=True),
                                  expected, check_dtype=False)


def test_batch_predict_appends_rows_once(online_cfg):
    cfg, df = online_cfg
    model = MultiOutputClassifier(DummyClassifier(strategy="most_frequent"))
    model.fit(df[CFG["features"]], df[LABELS])
    now = df["timestamp"].max() + pd.Timedelta(hours=1)

    first = batch_predict.run(model, "7", cfg, now=now)
    second = batch_predict.run(model, "7", cfg, now=now)  # same hour: nothing new

    saved = pd.read_csv(cfg["paths"]["predictions"])
    assert len(first) == 2 and len(second) == 0 and len(saved) == 2
    assert list(saved.columns) == (
        ["station_id", "timestamp", "predicted_at", "model_version"]
        + [c for label in LABELS for c in (label, f"{label}_confidence")]
    )
    assert saved[LABELS].isin([0, 1, 2, 3]).all().all()
    assert saved[[f"{label}_confidence" for label in LABELS]].le(1).all().all()
    assert (saved["model_version"] == 7).all()


# ---------------------------------------------------------------------------
# Feature definitions, entity keys, timestamps, freshness, nulls (Module 4.4)
# ---------------------------------------------------------------------------

def test_feature_definitions_match_config():
    """Feast feature names = the 23 features in pipeline_config.yaml, same order, no duplicates."""
    names = [f.name for f in ALL_FEATURES]
    assert names == CFG["features"]
    assert len(names) == 23 == len(set(names))
    assert not set(names) & set(LABELS)  # labels are never served as features


def test_feature_types():
    """Calendar features are integers, every other feature is a float."""
    calendar = {"hour_of_day", "day_of_week", "month"}
    assert INT_FEATURES == calendar
    assert all(f.dtype != Int64 for f in ALL_FEATURES if f.name not in calendar)


def test_entity_key_is_station_id():
    assert station.name == CFG["feast"]["entity"] == "station_id"
    assert [e for e in smog_features_view.entities] == ["station_id"]
    assert smog_features_view.batch_source.timestamp_field == "timestamp"


def test_offline_entity_keys_unique(tiny_repo):
    """One row per (station_id, timestamp): no duplicate entity keys."""
    cfg, _ = tiny_repo
    out = get_training_data(cfg)
    assert not out.duplicated(["station_id", "timestamp"]).any()
    assert set(out["station_id"]) == {1, 2}


def test_offline_timestamps_are_utc_and_hourly(tiny_repo):
    cfg, _ = tiny_repo
    out = get_training_data(cfg)
    assert str(out["timestamp"].dt.tz) == "UTC"
    assert (out["timestamp"].dt.minute == 0).all()
    for _, group in out.groupby("station_id"):
        assert group["timestamp"].is_monotonic_increasing
        assert (group["timestamp"].diff().dropna() == pd.Timedelta(hours=1)).all()


def test_online_features_have_no_nulls_and_all_columns(online_cfg):
    cfg, _ = online_cfg
    out = batch_predict.get_online_features(cfg)
    assert list(out.columns) == ["station_id", "timestamp"] + CFG["features"]
    assert out.notna().all().all()
    assert str(out["timestamp"].dt.tz) == "UTC"


def test_feature_view_ttl_is_24_hours():
    assert smog_features_view.ttl == timedelta(hours=24)


def test_freshness_filter_skips_stale_station():
    """A station with no reading in the last 7 days is skipped; a fresh one is kept."""
    now = datetime(2026, 11, 20, 12, tzinfo=timezone.utc)
    cfg = {"openaq": {"freshness_threshold_days": 7,
                      "stations": [{"id": 1, "name": "fresh"}, {"id": 2, "name": "stale"},
                                   {"id": 3, "name": "never"}]}}
    df = pd.DataFrame({"station_id": [1, 2],
                       "timestamp": pd.to_datetime(["2026-11-20 06:00", "2026-11-10 06:00"], utc=True)})
    out = filter_fresh_stations(df, cfg, now)
    assert out["station_id"].tolist() == [1]


def test_batch_predict_skips_stale_online_features(online_cfg):
    """Newest online features older than 7 days -> the station is not predicted."""
    cfg, df = online_cfg
    model = MultiOutputClassifier(DummyClassifier(strategy="most_frequent"))
    model.fit(df[CFG["features"]], df[LABELS])
    later = df["timestamp"].max() + pd.Timedelta(days=30)
    cfg = {**cfg, "paths": {**cfg["paths"], "predictions": cfg["paths"]["predictions"] + ".stale.csv"}}
    assert batch_predict.run(model, "7", cfg, now=later).empty


# ---------------------------------------------------------------------------
# Training-serving skew (Module 4.4)
# ---------------------------------------------------------------------------

def _newest_offline_row_per_station(cfg):
    offline = get_training_data(cfg)
    newest = offline.sort_values("timestamp").groupby("station_id").tail(1)
    return newest.sort_values("station_id").reset_index(drop=True)


def test_training_serving_skew(online_cfg):
    """The online store returns exactly the newest offline row of each station (same timestamp and values)."""
    cfg, _ = online_cfg
    offline = _newest_offline_row_per_station(cfg)
    online = batch_predict.get_online_features(cfg).sort_values("station_id").reset_index(drop=True)

    columns = ["station_id", "timestamp"] + CFG["features"]
    pd.testing.assert_frame_equal(online[columns], offline[columns], check_dtype=False)


def test_skew_check_detects_a_difference(online_cfg):
    """Sanity check of the skew test itself: a changed value must make the comparison fail."""
    cfg, _ = online_cfg
    offline = _newest_offline_row_per_station(cfg)
    online = batch_predict.get_online_features(cfg).sort_values("station_id").reset_index(drop=True)
    online.loc[0, "pm25"] += 1.0

    columns = ["station_id", "timestamp"] + CFG["features"]
    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(online[columns], offline[columns], check_dtype=False)
