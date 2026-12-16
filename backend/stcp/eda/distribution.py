"""Speed distribution statistics (NaN-aware; NaN means masked/missing)."""

from __future__ import annotations

import numpy as np
import pandas as pd

PERCENTILES = (1, 5, 25, 50, 75, 95, 99)


def summary_stats(values: np.ndarray | pd.DataFrame | pd.Series) -> dict[str, float | int]:
    """Count, mean, std, min/max and percentiles of all non-NaN values."""
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {"count": 0}
    stats: dict[str, float | int] = {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }
    for p, v in zip(PERCENTILES, np.percentile(arr, PERCENTILES), strict=True):
        stats[f"p{p}"] = float(v)
    stats["median"] = stats["p50"]
    return stats


def per_sensor_stats(masked: pd.DataFrame, cap: float | None = None) -> pd.DataFrame:
    """Per-sensor mean, median, std, quartiles, IQR, valid count, and share at ``cap``."""
    q = masked.quantile([0.25, 0.5, 0.75])
    out = pd.DataFrame(
        {
            "mean": masked.mean(),
            "median": q.loc[0.5],
            "std": masked.std(ddof=1),
            "q25": q.loc[0.25],
            "q75": q.loc[0.75],
            "valid_count": masked.count(),
        }
    )
    out["iqr"] = out["q75"] - out["q25"]
    if cap is not None:
        out["pct_at_cap"] = 100.0 * (masked == cap).sum() / out["valid_count"].replace(0, np.nan)
    out.index.name = "sensor_id"
    return out


def histogram(values: np.ndarray | pd.DataFrame, bins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Histogram counts of non-NaN values over fixed ``bins`` edges."""
    arr = np.asarray(values, dtype=float).ravel()
    return np.histogram(arr[~np.isnan(arr)], bins=bins)
