"""Tests for model training (Module 5.1). No MLflow or real data needed."""

import numpy as np
import pandas as pd

from src.models.train import compute_metrics, time_split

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
