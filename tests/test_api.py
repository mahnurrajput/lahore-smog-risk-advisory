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


# --- Prometheus metrics (Module 10.1) ---

def sample(name, **labels):
    """Current value of one metric series, 0 if it does not exist yet."""
    from prometheus_client import REGISTRY
    return REGISTRY.get_sample_value(name, labels) or 0


def test_metrics_endpoint_counts_requests_and_invalid_input():
    client = app_module.create_app(FakeModel(), {"model_version": "m1"}).test_client()
    ok = {"method": "GET", "path": "/health", "status": "200", "model_version": "m1"}
    before = sample("requests_total", **ok)
    before_400 = sample("requests_total", method="POST", path="/predict", status="400", model_version="m1")
    before_invalid = sample("invalid_requests_total", model_version="m1")

    client.get("/health")
    client.post("/predict", json={"station_id": 1})          # missing fields -> 400

    assert sample("requests_total", **ok) == before + 1
    assert sample("requests_total", method="POST", path="/predict", status="400", model_version="m1") == before_400 + 1
    assert sample("invalid_requests_total", model_version="m1") == before_invalid + 1
    assert sample("request_latency_seconds_count", path="/health", model_version="m1") >= 1

    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.content_type.startswith("text/plain")
    assert b'invalid_requests_total{model_version="m1"}' in response.data


def test_server_error_is_counted_and_unknown_paths_share_one_label():
    class BrokenModel(FakeModel):
        def predict(self, X):
            raise RuntimeError("boom")

    client = app_module.create_app(BrokenModel(), {"model_version": "m2"}).test_client()
    features = {name: 1.0 for name in load_config()["features"]}
    features["surface_pressure"] = 993.0
    body = {"station_id": 1, "timestamp": "2026-11-12T09:00:00Z", "features": features}
    before = sample("errors_total", path="/predict", model_version="m2")

    assert client.post("/predict", json=body).status_code == 500
    client.get("/no-such-page-123")

    assert sample("errors_total", path="/predict", model_version="m2") == before + 1
    assert sample("requests_total", method="GET", path="unmatched", status="404", model_version="m2") >= 1
    assert b"no-such-page-123" not in client.get("/metrics").data  # no unbounded labels


def test_metrics_scrapes_are_not_counted():
    client = app_module.create_app(FakeModel(), {"model_version": "m3"}).test_client()
    client.get("/metrics")
    assert sample("requests_total", method="GET", path="/metrics", status="200", model_version="m3") == 0
