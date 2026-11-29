"""Hourly batch prediction (Module 4.3).

Feast online store -> @champion model -> append to data/predictions/predictions.csv.

For every allowlisted station: read its newest features from the online store,
predict the 3 windows and append one row:
    station_id, timestamp (feature hour t, UTC), predicted_at (UTC), model_version,
    risk_0_5h, risk_0_5h_confidence, risk_5_10h, ..., risk_10_15h_confidence
Risk values are class codes (0 Safe, 1 Caution, 2 Unhealthy, 3 Hazardous).
confidence = the highest class probability from predict_proba.

Stations are skipped (with a warning) if they have no features in the online store
or their newest features are older than openaq.freshness_threshold_days.
A (station_id, timestamp) that is already in predictions.csv is not predicted again.

Before running: python -m src.feature_store.materialize
Run from the repo root:
    python -m src.serving.batch_predict
"""

import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from feast import FeatureStore

from src.data.ingest_weather import load_config
from src.data.validate import filter_fresh_stations
from src.feature_store.offline_store import FEATURE_VIEW
from src.serving.model_loader import load_champion

log = logging.getLogger(__name__)


def get_online_features(cfg):
    """Return station_id, timestamp and the features of every allowlisted station.

    Stations without features in the online store are left out (with a warning).
    """
    entity = cfg["feast"]["entity"]
    store = FeatureStore(repo_path=cfg["feast"]["repo_path"])
    response = store.get_online_features(
        features=[f"{FEATURE_VIEW}:{name}" for name in cfg["features"]],
        entity_rows=[{entity: s["id"]} for s in cfg["openaq"]["stations"]],
    )
    df = response.to_df(include_event_timestamps=True)

    # Every feature comes with its own "<name>__ts" (epoch seconds); they are equal (one feature view)
    df["timestamp"] = pd.to_datetime(df[f"{cfg['features'][0]}__ts"], unit="s", utc=True)
    df = df[[entity, "timestamp"] + cfg["features"]]

    missing = df[df.isna().any(axis=1)][entity].tolist()
    if missing:
        log.warning("No features in the online store for stations %s, skipping them", missing)
    return df.dropna().reset_index(drop=True)


def predict(model, model_version, features, cfg, now):
    """Return one prediction row per station (columns as in the module docstring)."""
    entity = cfg["feast"]["entity"]
    X = features[cfg["features"]]
    labels = model.predict(X)               # shape (n, 3)
    probas = model.predict_proba(X)         # list of 3 arrays, each (n, 4)

    out = features[[entity, "timestamp"]].copy()
    out["predicted_at"] = now
    out["model_version"] = str(model_version)
    for i, window in enumerate(cfg["labels"]["windows"]):
        out[window["label"]] = labels[:, i].astype(int)
        out[f"{window['label']}_confidence"] = probas[i].max(axis=1).round(4)
    return out


def drop_already_predicted(features, path, entity):
    """Leave out (station_id, timestamp) pairs that are already in predictions.csv."""
    if not Path(path).exists():
        return features
    done = pd.read_csv(path, usecols=[entity, "timestamp"])
    done["timestamp"] = pd.to_datetime(done["timestamp"], utc=True)
    keys = features.merge(done, on=[entity, "timestamp"], how="left", indicator=True)["_merge"]
    return features[(keys == "left_only").to_numpy()].reset_index(drop=True)


def append_predictions(preds, path):
    """Append rows to predictions.csv (writes the header if the file is new)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(path, mode="a", header=not path.exists(), index=False)


def run(model, model_version, cfg=None, now=None):
    """Read online features, predict, append to predictions.csv. Returns the new rows."""
    cfg = cfg or load_config()
    now = now or datetime.now(timezone.utc)
    path = cfg["paths"]["predictions"]

    features = get_online_features(cfg)
    features = filter_fresh_stations(features, cfg, now)
    features = drop_already_predicted(features, path, cfg["feast"]["entity"])
    if features.empty:
        log.info("Nothing new to predict")
        return features

    preds = predict(model, model_version, features, cfg, now)
    append_predictions(preds, path)
    log.info("Appended %d predictions (model version %s) to %s", len(preds), model_version, path)
    return preds


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    model, model_version = load_champion()
    run(model, model_version.version)


if __name__ == "__main__":
    main()
