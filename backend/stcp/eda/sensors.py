"""Sensor-level comparison: robust outlier flags and rule-based representative sensors."""

from __future__ import annotations

import numpy as np
import pandas as pd

MAD_TO_SIGMA = 1.4826  # scales MAD to the standard deviation under normality


def robust_z(series: pd.Series) -> pd.Series:
    """(x - median) / (1.4826 * MAD). NaN when MAD is zero."""
    median = series.median()
    mad = (series - median).abs().median()
    if not np.isfinite(mad) or mad == 0:
        return pd.Series(np.nan, index=series.index)
    return (series - median) / (MAD_TO_SIGMA * mad)


def flag_unusual(metrics: pd.DataFrame, threshold: float = 3.0) -> pd.DataFrame:
    """Rows (sensors) where |robust z| exceeds ``threshold`` for any metric column.

    Returns one row per (sensor, metric) flag with the value and its robust z-score.
    A statistical outlier is not necessarily a faulty sensor.
    """
    records = []
    for col in metrics.columns:
        z = robust_z(metrics[col])
        for sensor in z.index[z.abs() > threshold]:
            records.append(
                {
                    "sensor_id": str(sensor),
                    "metric": col,
                    "value": float(metrics.at[sensor, col]),
                    "robust_z": float(z[sensor]),
                }
            )
    return pd.DataFrame(records, columns=["sensor_id", "metric", "value", "robust_z"])


def representative_sensors(stats: pd.DataFrame, zero_pct: pd.Series) -> dict[str, str]:
    """Pick sensors by fixed, documented rules (no hand-picking).

    * ``median_mean``: sensor whose mean speed is closest to the median of sensor means.
    * ``highest_std``: largest speed standard deviation.
    * ``lowest_mean``: lowest mean speed.
    * ``highest_zero_pct``: highest raw zero percentage.
    """
    means = stats["mean"].dropna()
    return {
        "median_mean": str((means - means.median()).abs().idxmin()),
        "highest_std": str(stats["std"].idxmax()),
        "lowest_mean": str(means.idxmin()),
        "highest_zero_pct": str(zero_pct.idxmax()),
    }
