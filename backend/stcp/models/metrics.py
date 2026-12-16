"""Evaluation metrics (computed only on observed targets)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE, RMSE (mph) and MAPE (%). Rows with NaN in either array are rejected."""
    if np.isnan(y_true).any() or np.isnan(y_pred).any():
        raise ValueError("regression_metrics expects NaN-free arrays")
    err = y_pred - y_true
    return {
        "n": int(y_true.size),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mape_pct": float(100 * np.mean(np.abs(err) / np.abs(y_true))),
    }


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> dict:
    labels = list(range(n_classes))
    return {
        "n": int(y_true.size),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro")),
        "per_class_f1": [float(v) for v in f1_score(y_true, y_pred, labels=labels, average=None)],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
