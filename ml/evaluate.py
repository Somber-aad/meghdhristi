"""Regression evaluation — plain MAE/RMSE plus a naive-persistence
comparison, so results are reported honestly (a model that can't beat
"tomorrow = today" isn't demonstrating skill) rather than in isolation.
"""
import numpy as np


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype="float64")
    y_pred = np.asarray(y_pred, dtype="float64")
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")

    errors = y_pred - y_true
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "n": int(y_true.size)}


def naive_persistence_metrics(last_known_values, y_true) -> dict:
    """Metrics for the naive forecast: predict t as equal to t-1 (i.e.
    using the `lag_1` feature directly as the prediction). Always
    computed alongside the trained model's metrics for context.
    """
    return regression_metrics(y_true, last_known_values)
