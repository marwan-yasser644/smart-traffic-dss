"""Traffic-state classifier: predicts the class ``horizon`` steps ahead."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from stcp.features.build import FEATURE_NAMES
from stcp.models.thresholds import StateThresholds

CLASSIFIER_FEATURES = (*FEATURE_NAMES, "speed_ratio_now", "free_flow_speed")
# Candidates compared on the VALIDATION partition (macro-F1); test is never used to choose.
CLASS_WEIGHT_CANDIDATES: dict[str, str | None] = {"unweighted": None, "balanced": "balanced"}


def classifier_matrix(X: np.ndarray, cols: np.ndarray, th: StateThresholds) -> np.ndarray:
    """Forecast features plus current speed / free-flow ratio and the sensor's FFS."""
    ffs = th.free_flow_speed[cols]
    ratio = X[:, FEATURE_NAMES.index("speed_now")] / ffs
    return np.column_stack([X, ratio, ffs]).astype(np.float32)


def persistence_classes(X: np.ndarray, cols: np.ndarray, th: StateThresholds) -> np.ndarray:
    """Baseline: the class of the current (filled) speed persists."""
    return th.classify(X[:, FEATURE_NAMES.index("speed_now")], cols)


def train_classifier(
    X: np.ndarray,
    y: np.ndarray,
    n_estimators: int,
    max_depth: int,
    min_samples_leaf: int,
    n_jobs: int,
    seed: int,
    class_weight: str | None = "balanced",
) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        n_jobs=n_jobs,
        random_state=seed,
    )
    return model.fit(X, y)
