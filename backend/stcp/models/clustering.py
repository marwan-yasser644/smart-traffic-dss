"""K-Means on per-sensor average daily speed profiles (TRAIN only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def hourly_profiles(clean: np.ndarray, index: pd.DatetimeIndex, rows: slice) -> np.ndarray:
    """(n_sensors, 24) mean speed by timestamp hour over ``rows`` (TRAIN)."""
    frame = pd.DataFrame(clean[rows])
    return frame.groupby(index[rows].hour).mean().to_numpy().T


def select_k(
    profiles: np.ndarray, k_values: range, seed: int
) -> tuple[int, dict[int, float], dict[int, KMeans]]:
    """Fit K-Means for each k; return the k with the highest silhouette score."""
    scores: dict[int, float] = {}
    models: dict[int, KMeans] = {}
    for k in k_values:
        if k >= len(profiles):
            continue
        model = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(profiles)
        scores[k] = float(silhouette_score(profiles, model.labels_))
        models[k] = model
    if not scores:
        raise ValueError("Not enough profiles for the requested k range")
    best = max(scores, key=scores.get)
    return best, scores, models


def describe_clusters(profiles: np.ndarray, labels: np.ndarray) -> list[dict]:
    """Size, mean speed and lowest-speed timestamp hour of each cluster's mean profile."""
    out = []
    for c in sorted(set(labels.tolist())):
        mean_profile = profiles[labels == c].mean(axis=0)
        out.append(
            {
                "cluster": int(c),
                "n_sensors": int((labels == c).sum()),
                "mean_speed_mph": float(mean_profile.mean()),
                "min_hour": int(mean_profile.argmin()),
                "min_hour_speed_mph": float(mean_profile.min()),
                "max_minus_min_mph": float(mean_profile.max() - mean_profile.min()),
                "hourly_profile_mph": [float(v) for v in mean_profile],
            }
        )
    return out
