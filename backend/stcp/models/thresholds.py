"""Traffic-state labels from per-sensor free-flow speed fitted on TRAIN data.

Rule: free-flow speed (FFS) of a sensor = the configured percentile (default 85th) of its
TRAIN clean speeds. A reading v is
    Free Flow         if v >= free_flow_min_ratio * FFS   (default 0.75)
    Moderate Traffic  if v >= moderate_min_ratio * FFS    (default 0.50)
    Heavy Congestion  otherwise.
Per-sensor FFS avoids labelling inherently slower road segments as permanently congested.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CLASS_NAMES = ("Free Flow", "Moderate Traffic", "Heavy Congestion")


@dataclass(frozen=True)
class StateThresholds:
    free_flow_speed: np.ndarray  # (S,)
    free_flow_min_ratio: float
    moderate_min_ratio: float

    @property
    def free_min(self) -> np.ndarray:
        return self.free_flow_speed * self.free_flow_min_ratio

    @property
    def moderate_min(self) -> np.ndarray:
        return self.free_flow_speed * self.moderate_min_ratio

    def classify(self, speeds: np.ndarray, cols: np.ndarray | None = None) -> np.ndarray:
        """Class codes 0/1/2 (float, NaN where speed is NaN). ``cols`` selects sensors."""
        free_min = self.free_min if cols is None else self.free_min[cols]
        mod_min = self.moderate_min if cols is None else self.moderate_min[cols]
        out = np.where(speeds >= free_min, 0.0, np.where(speeds >= mod_min, 1.0, 2.0))
        return np.where(np.isnan(speeds), np.nan, out)


def fit_thresholds(
    train_clean: np.ndarray, percentile: float, free_ratio: float, moderate_ratio: float
) -> StateThresholds:
    """Fit per-sensor free-flow speeds on TRAIN clean speeds (NaN ignored)."""
    if not 0 < moderate_ratio < free_ratio < 1:
        raise ValueError("Need 0 < moderate_ratio < free_ratio < 1")
    ffs = np.nanpercentile(train_clean, percentile, axis=0)
    return StateThresholds(ffs.astype(np.float32), free_ratio, moderate_ratio)
