"""Load the latest features into the Feast online store (Module 4.3).

Offline store (data/processed/features.parquet) -> online store (SQLite).
The online store keeps only the newest row per station; batch_predict.py reads it.

- First run: loads from the oldest row in the offline store, so every station
  gets its newest row, however old the data is.
- Later runs (hourly, from Airflow): materialize_incremental loads only what is
  new since the last run.

Note: features.parquet only has rows that already have labels, so its newest rows
are about 15 hours old (the labels need 15 future hours).

Before running:
    python -m src.features.preprocessing                # or: dvc repro
    feast -c src/feature_store/feature_repo apply       # registers the feature view

Run from the repo root:
    python -m src.feature_store.materialize
"""

import logging
from datetime import datetime, timezone

import pandas as pd
from feast import FeatureStore

from src.data.ingest_weather import load_config
from src.feature_store.offline_store import FEATURE_VIEW

log = logging.getLogger(__name__)


def materialize(cfg=None, end_date=None):
    """Load features up to end_date (default: now, UTC) into the online store."""
    cfg = cfg or load_config()
    end_date = pd.Timestamp(end_date or datetime.now(timezone.utc)).to_pydatetime()  # Feast needs datetime
    store = FeatureStore(repo_path=cfg["feast"]["repo_path"])

    if not store.get_feature_view(FEATURE_VIEW).materialization_intervals:
        start_date = pd.read_parquet(cfg["paths"]["features"], columns=["timestamp"])["timestamp"].min()
        log.info("First run: materializing %s to %s", start_date, end_date)
        store.materialize(start_date=start_date.to_pydatetime(), end_date=end_date,
                          feature_views=[FEATURE_VIEW])
    else:
        log.info("Materializing new rows up to %s", end_date)
        store.materialize_incremental(end_date=end_date, feature_views=[FEATURE_VIEW])
    return store


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    materialize()


if __name__ == "__main__":
    main()
