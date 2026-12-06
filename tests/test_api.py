"""Tests for the serving APIs: src.serving.app and src.serving.bentoml_service."""

import logging

import numpy as np
import pytest
from starlette.testclient import TestClient

from src.data.ingest_weather import load_config
from src.serving import app as app_module
from src.serving import bentoml_service

INFO = {"model_version": "3"}


@pytest.mark.parametrize("value, level", [("dev", logging.DEBUG), ("prod", logging.INFO), ("", logging.INFO)])
def test_app_env_sets_log_level(monkeypatch, value, level):
    monkeypatch.setenv("APP_ENV", value)
    app = app_module.create_app(object(), INFO)  # stand-in model: never called here
    assert app.logger.level == level


def test_unknown_app_env_is_rejected(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    with pytest.raises(ValueError, match="APP_ENV"):
        app_module.create_app(object(), INFO)


class FakeModel:
    """Always predicts Unhealthy (code 2) with probability 0.7."""

    def predict(self, X):
        return np.array([[2, 2, 2]])

    def predict_proba(self, X):
        return [np.array([[0.1, 0.1, 0.7, 0.1]])] * 3


def test_bentoml_predict_matches_flask():
    features = {name: 1.0 for name in load_config()["features"]}
    features["surface_pressure"] = 993.0
    body = {"station_id": 4527035, "timestamp": "2026-11-12T09:00:00Z", "features": features}
    asgi_app = bentoml_service.create_asgi_app()
    bentoml_service.set_model(asgi_app, FakeModel(), INFO)

    response = TestClient(asgi_app).post("/predict", json=body)
    flask_response = app_module.create_app(FakeModel(), INFO).test_client().post("/predict", json=body)

    assert response.status_code == 200
    assert response.json() == flask_response.get_json()
    assert response.json()["model_version"] == "3"
    assert [f["risk_category"] for f in response.json()["forecasts"]] == ["Unhealthy"] * 3
