"""Flask REST API (Module 8.2). The contract is in Section 5 of the project plan.

The @champion model is loaded once at start-up, never per request.

Run from the repo root:
    python -m src.serving.app                          # local, http://localhost:5000
    gunicorn "src.serving.app:create_app()"            # in Docker (Module 8.3)
"""

from flask import Flask, jsonify
from mlflow import MlflowClient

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


def create_app(model=None, info=None):
    """Build the app. Tests pass their own model and info, so MLflow is not needed."""
    if model is None:
        model, info = load_model()

    app = Flask(__name__)

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/model-info")
    def model_info():
        return jsonify(info)

    return app


if __name__ == "__main__":
    create_app().run(port=5000)
