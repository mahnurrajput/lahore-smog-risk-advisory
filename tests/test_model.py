"""Tests for model training (Module 5.1) and predictions (Module 6.2). No MLflow needed."""

import numpy as np
import pandas as pd

from src.data.ingest_weather import load_config
from src.models.train import build_baseline, compute_metrics, load_model_params, time_split

LABELS = ["risk_0_5h", "risk_5_10h", "risk_10_15h"]


def hourly_df(days):
    timestamps = pd.date_range("2025-01-01", periods=days * 24, freq="h", tz="UTC")
    return pd.DataFrame({"station_id": 1, "timestamp": timestamps})


def test_time_split_test_is_last_days_and_gap_is_left_out():
    df = hourly_df(30)
    train, test = time_split(df, test_days=14, gap_days=1)

    end = df["timestamp"].max()
    assert test["timestamp"].min() == end - pd.Timedelta(days=14)
    assert test["timestamp"].min() - train["timestamp"].max() > pd.Timedelta(days=1)
    assert len(train) + len(test) == len(df) - 24  # the 24 gap hours are dropped


def test_time_split_train_is_before_test():
    train, test = time_split(hourly_df(30), test_days=14, gap_days=1)
    assert train["timestamp"].max() < test["timestamp"].min()


def test_compute_metrics_perfect_and_keys():
    y = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 0], [3, 0, 1]])
    metrics = compute_metrics(y, y, LABELS)

    assert set(metrics) == (
        {f"macro_f1_{label}" for label in LABELS}
        | {f"accuracy_{label}" for label in LABELS}
        | {"avg_macro_f1"}
    )
    assert all(value == 1.0 for value in metrics.values())


def test_compute_metrics_avg_is_mean_of_windows():
    y_true = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]])
    y_pred = np.array([[0, 0, 3], [1, 0, 3], [2, 0, 3], [3, 0, 3]])
    metrics = compute_metrics(y_true, y_pred, LABELS)

    windows = [metrics[f"macro_f1_{label}"] for label in LABELS]
    assert metrics["macro_f1_risk_0_5h"] == 1.0
    assert np.isclose(metrics["avg_macro_f1"], np.mean(windows))


def test_predict_output_shape_and_valid_categories():
    cfg = load_config()
    params = load_model_params()
    feature_cols = cfg["features"]
    label_cols = [w["label"] for w in cfg["labels"]["windows"]]

    n_rows = 20
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.rand(n_rows, len(feature_cols)), columns=feature_cols)
    y = pd.DataFrame({label: np.tile([0, 1, 2, 3], n_rows // 4) for label in label_cols})

    model = build_baseline(params)
    model.fit(X, y)
    y_pred = model.predict(X)

    assert y_pred.shape == (n_rows, len(label_cols))
    assert set(np.unique(y_pred)).issubset({0, 1, 2, 3})
