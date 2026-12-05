"""Flask REST API (Module 8.2). The contract is in Section 5 of the project plan.

The @champion model is loaded once at start-up, never per request.

Run from the repo root:
    python -m src.serving.app                          # local, http://localhost:5000
    gunicorn "src.serving.app:create_app()"            # in Docker (Module 8.3)
"""

import pandas as pd
from flask import Flask, jsonify, request
from mlflow import MlflowClient

from src.advisory.advisory_mapper import build_advisory, load_thresholds
from src.data.ingest_weather import load_config
from src.models.train import load_mlflow_env
from src.serving.model_loader import load_champion


def load_model():
    """Return (model, info). info is the body of GET /model-info."""
    load_mlflow_env()
    cfg = load_config()
    model, version = load_champion(cfg)
    metrics = MlflowClient().get_run(version.run_id).data.metrics
    info = {
        "model_name": cfg["mlflow"]["registered_model_name"],
        "model_version": str(version.version),
        "run_id": version.run_id,
        "metrics": {"avg_macro_f1": metrics.get("avg_macro_f1")},
    }
    return model, info


def utc_text(timestamp):
    """2026-11-12T10:00:00Z"""
    return timestamp.strftime("%Y-%m-%dT%H:%M:%SZ")


def predict_response(model, model_version, body, cfg, thresholds):
    """Build the 200 body of POST /predict from a request body."""
    t = pd.Timestamp(body["timestamp"]).tz_convert("UTC")
    X = pd.DataFrame([body["features"]])[cfg["features"]].astype(float)  # training column order
    codes = model.predict(X)[0]             # 3 class codes
    probas = model.predict_proba(X)         # list of 3 arrays, each (1, 4)
    names = {c["code"]: c["name"] for c in thresholds["classes"]}

    forecasts = [
        {
            "window": window["name"],
            "start": utc_text(t + pd.Timedelta(hours=window["start_hour"])),
            "end": utc_text(t + pd.Timedelta(hours=window["end_hour"])),
            "risk_category": names[int(codes[i])],
            "confidence": round(float(probas[i][0].max()), 2),
        }
        for i, window in enumerate(cfg["labels"]["windows"])
    ]
    return {
        "station_id": body["station_id"],
        "model_version": model_version,
        "forecasts": forecasts,
        "advisory": build_advisory(forecasts, thresholds),
    }


def create_app(model=None, info=None):
    """Build the app. Tests pass their own model and info, so MLflow is not needed."""
    if model is None:
        model, info = load_model()

    cfg = load_config()
    thresholds = load_thresholds()
    app = Flask(__name__)

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/model-info")
    def model_info():
        return jsonify(info)

    @app.post("/predict")
    def predict():
        body = request.get_json()
        return jsonify(predict_response(model, info["model_version"], body, cfg, thresholds))

    return app


if __name__ == "__main__":
    create_app().run(port=5000)
