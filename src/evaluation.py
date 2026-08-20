"""
Evaluation metrics used consistently across all models
(baselines, Prophet, XGBoost) for fair comparison.
"""

import numpy as np


def mae(y_true, y_pred):
    """Mean Absolute Error."""
    return np.mean(np.abs(y_true - y_pred))


def rmse(y_true, y_pred):
    """Root Mean Squared Error."""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mape(y_true, y_pred):
    """Mean Absolute Percentage Error (%)."""
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


def evaluate_all(y_true, y_pred, label="XGBoost"):
    """Print MAE, RMSE, and MAPE together for a given model's predictions."""
    print(f"{label} MAE: {mae(y_true, y_pred)}")
    print(f"{label} RMSE: {rmse(y_true, y_pred)}")
    print(f"{label} MAPE: {mape(y_true, y_pred)}")



