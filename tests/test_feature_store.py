"""Tests for the Feast feature store.

Offline retrieval (Module 4.2): uses a tiny temporary Feast repo, so no real data
or registry is needed (runs in CI).
"""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from feast import FeatureStore, FeatureView, FileSource
from feast.types import Int64

from src.data.ingest_weather import load_config
from src.feature_store.feature_repo.entities import station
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
