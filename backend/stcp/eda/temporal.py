"""Temporal profiles keyed on *timestamp* hour/weekday.

The timestamps carry no timezone and do not follow Los Angeles DST (docs/dataset.md),
so "hour" here means the hour of the stored timestamp, not local wall-clock time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WEEKDAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def network_mean(masked: pd.DataFrame) -> pd.Series:
    """Mean speed across sensors with a valid reading at each timestamp.

    Outage rows (no valid sensor) yield NaN and drop out of every downstream aggregate.
    """
    return masked.mean(axis=1, skipna=True).rename("network_mean")


def _profile(series: pd.Series, key: pd.Index) -> pd.DataFrame:
    g = series.groupby(key)
    return pd.DataFrame(
        {
            "mean": g.mean(),
            "median": g.median(),
            "q25": g.quantile(0.25),
            "q75": g.quantile(0.75),
            "n_timestamps": g.count(),
        }
    )


def hourly_profile(series: pd.Series) -> pd.DataFrame:
    """Aggregate a time series by timestamp hour (0-23)."""
    out = _profile(series, pd.Index(series.index.hour, name="hour"))
    return out.reindex(range(24))


def weekday_profile(series: pd.Series) -> pd.DataFrame:
    """Aggregate by timestamp weekday (0=Mon), with the number of distinct dates per weekday."""
    key = pd.Index(series.index.day_of_week, name="weekday")
    out = _profile(series, key)
    valid = series.dropna()
    out["n_days"] = (
        pd.Series(valid.index.normalize(), index=valid.index)
        .groupby(valid.index.day_of_week)
        .nunique()
    )
    out = out.reindex(range(7))
    out.insert(0, "name", list(WEEKDAY_NAMES))
    return out


def weekday_hour_matrix(series: pd.Series) -> pd.DataFrame:
    """7 x 24 matrix of mean values (rows weekday 0=Mon, columns timestamp hour)."""
    idx = series.index
    m = series.groupby([idx.day_of_week, idx.hour]).mean().unstack()
    return m.reindex(index=range(7), columns=range(24))


def below_threshold_share_matrix(masked: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """7 x 24 share (%) of valid readings strictly below ``threshold``."""
    valid = masked.notna().sum(axis=1)
    below = (masked < threshold).sum(axis=1)
    idx = masked.index
    keys = [idx.day_of_week, idx.hour]
    share = 100.0 * below.groupby(keys).sum() / valid.groupby(keys).sum().replace(0, np.nan)
    return share.unstack().reindex(index=range(7), columns=range(24))


def low_speed_hours(profile: pd.DataFrame, percentile: float = 25.0) -> list[int]:
    """Hours whose mean is at or below the given percentile of the 24 hourly means."""
    means = profile["mean"].dropna()
    if means.empty:
        return []
    cutoff = np.percentile(means, percentile)
    return [int(h) for h in means.index[means <= cutoff]]


def daily_mean(series: pd.Series) -> pd.Series:
    """Mean per calendar date of the timestamps."""
    return series.groupby(series.index.normalize()).mean()
