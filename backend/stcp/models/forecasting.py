"""Speed forecasting: baselines and a global HistGradientBoosting model across sensors."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from stcp.features.build import FEATURE_NAMES

SPEED_NOW = FEATURE_NAMES.index("speed_now")
HIST_TARGET = FEATURE_NAMES.index("hist_avg_target")


def last_value_baseline(X: np.ndarray) -> np.ndarray:
    """Persistence: predict the most recent (causally filled) speed."""
    return X[:, SPEED_NOW]


def historical_average_baseline(X: np.ndarray) -> np.ndarray:
    """TRAIN mean speed for the target's (day_of_week, 5-min slot) and sensor."""
    return X[:, HIST_TARGET]


def train_forecaster(
    X: np.ndarray, y: np.ndarray, max_iter: int, learning_rate: float, seed: int
) -> HistGradientBoostingRegressor:
    """Fit one global regressor (NaN-tolerant) on TRAIN samples."""
    model = HistGradientBoostingRegressor(
        max_iter=max_iter,
        learning_rate=learning_rate,
        early_stopping=False,
        categorical_features=[FEATURE_NAMES.index("day_of_week")],
        random_state=seed,
    )
    return model.fit(X, y)


def residual_interval(
    y_true: np.ndarray, y_pred: np.ndarray, lower: float = 10, upper: float = 90
) -> tuple[float, float]:
    """Empirical residual quantiles (fit on VALIDATION) for a simple prediction interval."""
    resid = y_true - y_pred
    return float(np.percentile(resid, lower)), float(np.percentile(resid, upper))
