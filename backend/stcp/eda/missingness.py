"""Raw zero-reading analysis. Operates on the RAW view (zeros included)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def zero_share_per_timestamp(raw: pd.DataFrame, sentinel: float = 0.0) -> pd.Series:
    """Fraction (0-1) of sensors reading ``sentinel`` at each timestamp."""
    return (raw == sentinel).mean(axis=1).rename("zero_share")


def true_runs(mask: pd.Series) -> pd.DataFrame:
    """Contiguous runs of True in a boolean Series: start, end, n_steps."""
    values = mask.to_numpy(dtype=bool)
    if not values.any():
        return pd.DataFrame(columns=["start", "end", "n_steps"])
    padded = np.concatenate([[False], values, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    starts, ends = edges[::2], edges[1::2]  # end is exclusive
    return pd.DataFrame(
        {
            "start": mask.index[starts],
            "end": mask.index[ends - 1],
            "n_steps": ends - starts,
        }
    )


def zero_run_lengths(raw: pd.DataFrame, sentinel: float = 0.0) -> np.ndarray:
    """Lengths (in steps) of every contiguous zero run, across all sensors."""
    z = (raw == sentinel).to_numpy()
    padded = np.vstack([np.zeros((1, z.shape[1]), bool), z, np.zeros((1, z.shape[1]), bool)])
    diff = np.diff(padded.astype(np.int8), axis=0)
    # For each column, starts (+1) and ends (-1) alternate; pair them in column order.
    starts = np.argwhere(diff.T == 1)
    ends = np.argwhere(diff.T == -1)
    return (ends[:, 1] - starts[:, 1]).astype(int)


def zero_pct_per_sensor(
    raw: pd.DataFrame, sentinel: float = 0.0, exclude: pd.Series | None = None
) -> pd.Series:
    """Per-sensor zero %; rows where ``exclude`` is True are left out of the denominator."""
    frame = raw if exclude is None else raw.loc[~exclude.to_numpy()]
    return (100.0 * (frame == sentinel).mean()).rename("zero_pct")


def zero_pct_by(raw: pd.DataFrame, key: pd.Index, sentinel: float = 0.0) -> pd.Series:
    """Zero % of all readings grouped by a per-row key (e.g. hour or month)."""
    return 100.0 * zero_share_per_timestamp(raw, sentinel).groupby(key).mean()


def repeated_value_runs(raw: pd.DataFrame, min_steps: int, sentinel: float = 0.0) -> pd.DataFrame:
    """Runs of >= ``min_steps`` identical consecutive non-sentinel readings per sensor.

    Long flat runs can indicate stuck sensors or values filled upstream. Returns one row per
    run: sensor_id, start, end, n_steps, value.
    """
    records = []
    for sensor in raw.columns:
        s = raw[sensor]
        new_run = s.ne(s.shift()).to_numpy()
        run_id = np.cumsum(new_run)
        values = s.to_numpy()
        counts = np.bincount(run_id)
        for rid in np.flatnonzero(counts >= min_steps):
            positions = np.flatnonzero(run_id == rid)
            value = values[positions[0]]
            if value == sentinel or np.isnan(value):
                continue
            records.append(
                {
                    "sensor_id": str(sensor),
                    "start": s.index[positions[0]],
                    "end": s.index[positions[-1]],
                    "n_steps": int(positions.size),
                    "value": float(value),
                }
            )
    return pd.DataFrame(records, columns=["sensor_id", "start", "end", "n_steps", "value"])
