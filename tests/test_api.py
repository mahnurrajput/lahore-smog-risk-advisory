"""Tests for src.serving.app."""

import logging

import pytest

from src.serving import app as app_module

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
