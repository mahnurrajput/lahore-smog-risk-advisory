"""Flask REST API (Module 8.2). The contract is in Section 5 of the project plan.

The @champion model is loaded once at start-up, never per request.

Run from the repo root:
    python -m src.serving.app                          # local, http://localhost:5000
    gunicorn "src.serving.app:create_app()"            # in Docker (Module 8.3)
"""

import logging
import math
import os
import time
import traceback

import pandas as pd
from flask import Flask, g, jsonify, request
from mlflow import MlflowClient
from werkzeug.exceptions import HTTPException

from src.advisory.advisory_mapper import build_advisory, load_thresholds
from src.data.ingest_weather import load_config
from src.data.validate import RANGES
from src.models.train import load_mlflow_env
from src.monitoring import metrics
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


# The same limits as data validation, plus the features that are not in the raw data
PM25_HISTORY = ["pm25_lag_1h", "pm25_lag_3h", "pm25_lag_24h", "pm25_roll_mean_3h", "pm25_roll_mean_24h"]
FEATURE_RANGES = {
    **RANGES,
    **{name: RANGES["pm25"] for name in PM25_HISTORY},
    "hour_of_day": (0, 23),
    "day_of_week": (0, 6),
    "month": (1, 12),
}


# APP_ENV: "dev" (Docker Compose) logs more detail; "prod" (default, ECS) logs less
LOG_LEVELS = {"dev": logging.DEBUG, "prod": logging.INFO}


def app_env():
    """"dev" or "prod", from the APP_ENV env var. Empty means prod."""
    env = os.environ.get("APP_ENV") or "prod"
    if env not in LOG_LEVELS:
        raise ValueError("APP_ENV must be dev or prod")
    return env


class InvalidInput(ValueError):
    """The request is wrong (HTTP 400). The message is returned to the caller."""


def check_fields(data, expected, where):
    """data must be a JSON object with exactly the expected fields."""
    if not isinstance(data, dict):
        raise InvalidInput(f"{where} must be a JSON object")
    missing = sorted(set(expected) - set(data))
    extra = sorted(set(data) - set(expected))
    if missing:
        raise InvalidInput(f"missing fields in {where}: {', '.join(missing)}")
    if extra:
        raise InvalidInput(f"unknown fields in {where}: {', '.join(extra)}")


def validate_request(body, cfg):
    """Raise InvalidInput if the body does not follow the API contract."""
    check_fields(body, ["station_id", "timestamp", "features"], "body")
    check_fields(body["features"], cfg["features"], "features")

    if type(body["station_id"]) is not int:  # "type is", so that true/false is refused
        raise InvalidInput("station_id must be an integer")

    try:
        timestamp = pd.Timestamp(body["timestamp"]) if isinstance(body["timestamp"], str) else None
    except ValueError:
        timestamp = None
    if timestamp is None or pd.isna(timestamp) or timestamp.tzinfo is None:
        raise InvalidInput("timestamp must be a UTC time such as 2026-11-12T09:00:00Z")

    for name, value in body["features"].items():
        if type(value) not in (int, float) or not math.isfinite(value):
            raise InvalidInput(f"{name} must be a number")
        low, high = FEATURE_RANGES.get(name, (None, None))
        if (low is not None and value < low) or (high is not None and value > high):
            raise InvalidInput(f"{name} is out of range")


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
    env = app_env()
    app.logger.setLevel(LOG_LEVELS[env])
    app.logger.info("APP_ENV=%s model_version=%s", env, info["model_version"])

    @app.before_request
    def start_timer():
        g.start = time.perf_counter()

    @app.after_request
    def log_request(response):
        if request.path != "/metrics":  # Prometheus scrapes are not API traffic
            route = request.url_rule.rule if request.url_rule else "unmatched"
            metrics.record_request(request.method, route, response.status_code,
                                   time.perf_counter() - g.start, info["model_version"])
        # Never log the body, features or any other input value
        app.logger.info(
            "request method=%s path=%s status=%d model_version=%s latency_ms=%.1f",
            request.method, request.path, response.status_code, info["model_version"],
            (time.perf_counter() - g.start) * 1000,
        )
        return response

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/metrics")
    def prometheus_metrics():
        body, content_type = metrics.render()
        return body, 200, {"Content-Type": content_type}

    @app.get("/model-info")
    def model_info():
        return jsonify(info)

    @app.post("/predict")
    def predict():
        body = request.get_json(silent=True)  # None if it is not valid JSON
        if body is None:
            raise InvalidInput("body must be valid JSON sent as application/json")
        validate_request(body, cfg)
        return jsonify(predict_response(model, info["model_version"], body, cfg, thresholds))

    @app.errorhandler(InvalidInput)
    def invalid_input(error):
        metrics.record_invalid(info["model_version"])
        return jsonify({"error": str(error)}), 400

    @app.errorhandler(HTTPException)
    def http_error(error):  # 404, 405, ...
        return jsonify({"error": error.description}), error.code

    @app.errorhandler(Exception)
    def unexpected_error(error):
        # Type and code location only: an error message can contain input values
        app.logger.error("Unexpected error %s\n%s", type(error).__name__,
                         "".join(traceback.format_tb(error.__traceback__)))
        return jsonify({"error": "internal server error"}), 500

    return app


if __name__ == "__main__":
    create_app().run(port=5000)
