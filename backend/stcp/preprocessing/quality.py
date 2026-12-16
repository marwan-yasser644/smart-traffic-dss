"""Data-quality masks and sensor selection (all thresholds applied to TRAIN statistics)."""

from __future__ import annotations

import numpy as np


def flat_run_mask(values: np.ndarray, min_steps: int, cap: float) -> np.ndarray:
    """True where a reading belongs to a run of >= ``min_steps`` identical non-NaN values.

    Runs exactly at ``cap`` are excluded (saturation at the speed ceiling is plausible).
    ``values`` is a (time, sensor) array with missing readings already NaN.
    """
    out = np.zeros(values.shape, dtype=bool)
    for j in range(values.shape[1]):
        col = values[:, j]
        same = np.concatenate([[False], col[1:] == col[:-1]])  # NaN != NaN -> breaks runs
        run_id = np.cumsum(~same)
        counts = np.bincount(run_id)
        long_run = counts[run_id] >= min_steps
        out[:, j] = long_run & ~np.isnan(col) & (col != cap)
    return out


def missing_rate_pct(values: np.ndarray, row_mask: np.ndarray | None = None) -> np.ndarray:
    """Per-sensor percentage of NaN readings, optionally restricted to rows in ``row_mask``."""
    sub = values if row_mask is None else values[row_mask]
    if sub.shape[0] == 0:
        return np.full(values.shape[1], np.nan)
    return 100.0 * np.isnan(sub).mean(axis=0)


def excluded_sensors(missing_pct: np.ndarray, max_pct: float) -> np.ndarray:
    """Boolean per sensor: True where the missing rate exceeds the absolute threshold."""
    return missing_pct > max_pct
