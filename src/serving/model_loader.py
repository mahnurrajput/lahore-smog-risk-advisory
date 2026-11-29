"""Load the approved model (@champion) from DagsHub MLflow.

Used by batch_predict.py and the Flask/BentoML APIs. Load once at start-up,
not on every request.

Credentials come from env vars only: MLFLOW_TRACKING_URI,
MLFLOW_TRACKING_USERNAME, MLFLOW_TRACKING_PASSWORD (mlflow reads them itself).
"""

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from src.data.ingest_weather import load_config


def load_champion(cfg=None):
    """Return (model, model_version) for models:/<registered name>@champion.

    model is the sklearn MultiOutputClassifier (has predict and predict_proba).
    model_version is the MLflow ModelVersion (.version, .run_id).
    The model is loaded by its version number, so model and version always match.
    """
    cfg = cfg or load_config()
    name = cfg["mlflow"]["registered_model_name"]
    alias = cfg["mlflow"]["champion_alias"]

    model_version = MlflowClient().get_model_version_by_alias(name, alias)
    model = mlflow.sklearn.load_model(f"models:/{name}/{model_version.version}")
    return model, model_version
