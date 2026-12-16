"""Sensor correlation on the masked view (pairwise-complete observations).

Two variants:

* **Ordinary**: Pearson correlation of speeds. Inflated by the shared daily/weekly cycle.
* **Deseasonalized**: Pearson correlation of residuals after subtracting each sensor's
  mean for the same (timestamp weekday, timestamp hour). The profile uses the full period,
  so these residuals are descriptive only and must never be reused as model features.

Correlation does not imply physical proximity or causation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


def pairwise_correlation(masked: pd.DataFrame, min_overlap: int) -> pd.DataFrame:
    """Pearson correlation using pairwise-complete rows; NaN if overlap < ``min_overlap``."""
    return masked.corr(method="pearson", min_periods=min_overlap)


def deseasonalize(masked: pd.DataFrame) -> pd.DataFrame:
    """Subtract each sensor's (weekday, hour) mean. NaNs stay NaN; nothing is filled."""
    idx = masked.index
    profile = masked.groupby([idx.day_of_week, idx.hour]).transform("mean")
    return masked - profile


def upper_triangle(corr: pd.DataFrame) -> np.ndarray:
    """Off-diagonal upper-triangle values (may contain NaN for insufficient overlap)."""
    values = corr.to_numpy()
    return values[np.triu_indices_from(values, k=1)]


def cluster_order(corr: pd.DataFrame) -> list[str]:
    """Sensor order from average-linkage clustering on distance 1 - r (NaN treated as r=0).

    Used only to arrange heatmap rows/columns; it is not a clustering result.
    """
    r = corr.fillna(0.0).to_numpy(copy=True)
    np.fill_diagonal(r, 1.0)
    dist = np.clip(1.0 - r, 0.0, 2.0)
    dist = (dist + dist.T) / 2.0
    np.fill_diagonal(dist, 0.0)
    order = leaves_list(linkage(squareform(dist, checks=False), method="average"))
    return [str(corr.columns[i]) for i in order]
