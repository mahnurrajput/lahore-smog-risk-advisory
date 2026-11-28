"""Training data from the Feast offline store (Module 4.2).

Entity df = station_id, timestamp and the 3 labels, read from features.parquet.
The 23 features are read through the Feast offline store and joined onto it.
Labels are not in the feature view, so they travel in the entity df.

Why not get_historical_features(): Feast 0.40's file offline store joins every
entity row with every feature row of the same station before filtering by time
(~8k x 8k rows x 18 stations = 1.3 billion rows, ~10 GB). For training, the entity
timestamps ARE the feature rows' timestamps, so the point-in-time result is an
exact (station_id, timestamp) match. pull_all_from_table_or_query reads the same
registered source and gives the same result in seconds.
get_historical_features() is still fine for small entity dfs.

Before running:
    python -m src.features.preprocessing                # writes data/processed/features.parquet
    feast -c src/feature_store/feature_repo apply       # registers the feature view

Run from the repo root:
    python -m src.feature_store.offline_store
"""

import pandas as pd
from feast import FeatureStore
from feast.infra.offline_stores.dask import DaskOfflineStore

from src.data.ingest_weather import load_config

FEATURE_VIEW = "smog_features"


def get_training_data(cfg=None):
    """Return station_id, timestamp, the 23 features and the 3 labels from Feast."""
    cfg = cfg or load_config()
    entity = cfg["feast"]["entity"]
    label_cols = [w["label"] for w in cfg["labels"]["windows"]]

    entity_df = pd.read_parquet(cfg["paths"]["features"], columns=[entity, "timestamp"] + label_cols)

    store = FeatureStore(repo_path=cfg["feast"]["repo_path"])
    source = store.get_feature_view(FEATURE_VIEW).batch_source
    features = DaskOfflineStore.pull_all_from_table_or_query(
        config=store.config,
        data_source=source,
        join_key_columns=[entity],
        feature_name_columns=cfg["features"],
        timestamp_field=source.timestamp_field,
        start_date=entity_df["timestamp"].min(),
        end_date=entity_df["timestamp"].max() + pd.Timedelta(hours=1),  # end is exclusive
    ).to_df()

    # Point-in-time join = exact match here (entity timestamps are the feature timestamps)
    df = entity_df.merge(features, on=[entity, "timestamp"], how="inner", validate="one_to_one")
    df = df.sort_values([entity, "timestamp"]).reset_index(drop=True)
    return df[[entity, "timestamp"] + cfg["features"] + label_cols]


def main():
    df = get_training_data()
    print(df.shape)
    print(df.isna().sum().sum(), "missing values")
    print(df.head(3).T)


if __name__ == "__main__":
    main()
