"""Leakage-free feature extraction by index arithmetic (no shifted copies in memory).

For a sample at row ``t`` (sensor ``s``) and horizon ``h`` steps, every feature uses only
readings at rows <= t, plus calendar values and a TRAIN-only historical profile looked up at
the target time t + h (calendar information is known in advance).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

LAGS = (1, 3, 6, 12)  # 5, 15, 30, 60 minutes
ROLL_WINDOW = 12  # 1 hour
ROLL_MIN_PERIODS = 6
SLOTS_PER_DAY = 288

FEATURE_NAMES = (
    "speed_now",
    *(f"lag_{k * 5}min" for k in LAGS),
    "roll_mean_1h",
    "roll_std_1h",
    "tod_sin",
    "tod_cos",
    "day_of_week",
    "is_weekend",
    "hist_avg_now",
    "hist_avg_target",
    "sensor_train_mean",
)


def calendar(ts: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """(day_of_week 0=Mon, 5-minute slot of day) for timestamps."""
    return ts.day_of_week.to_numpy(), (ts.hour * 12 + ts.minute // 5).to_numpy()


def rolling_stats(filled: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trailing 1-hour mean and std (window ends at t; NaN-aware)."""
    frame = pd.DataFrame(filled)
    roll = frame.rolling(ROLL_WINDOW, min_periods=ROLL_MIN_PERIODS)
    return (
        roll.mean().to_numpy(dtype=np.float32),
        roll.std().to_numpy(dtype=np.float32),
    )


def fit_slot_profile(clean: np.ndarray, index: pd.DatetimeIndex, rows: slice) -> np.ndarray:
    """Mean speed per (day_of_week, 5-min slot, sensor) from ``rows`` (TRAIN) only.

    Returns array (7, 288, n_sensors); bins without data fall back to the sensor's mean.
    """
    dow, slot = calendar(index[rows])
    frame = pd.DataFrame(clean[rows])
    prof = frame.groupby([dow, slot]).mean()
    full = pd.MultiIndex.from_product([range(7), range(SLOTS_PER_DAY)])
    prof = prof.reindex(full).to_numpy(dtype=np.float32).reshape(7, SLOTS_PER_DAY, -1)
    sensor_mean = np.nanmean(clean[rows], axis=0).astype(np.float32)
    return np.where(np.isnan(prof), sensor_mean[None, None, :], prof)


@dataclass
class FeatureSource:
    """Arrays needed to compute features for any (row, sensor, horizon)."""

    index: pd.DatetimeIndex
    filled: np.ndarray
    roll_mean: np.ndarray
    roll_std: np.ndarray
    profile: np.ndarray  # (7, 288, S) TRAIN-only
    sensor_train_mean: np.ndarray  # (S,)
    step: pd.Timedelta = pd.Timedelta(minutes=5)

    @classmethod
    def build(cls, index, filled, clean, train_rows: slice) -> FeatureSource:
        rm, rs = rolling_stats(filled)
        return cls(
            index=index,
            filled=filled,
            roll_mean=rm,
            roll_std=rs,
            profile=fit_slot_profile(clean, index, train_rows),
            sensor_train_mean=np.nanmean(clean[train_rows], axis=0).astype(np.float32),
        )

    def hist_at(self, ts: pd.DatetimeIndex, cols: np.ndarray) -> np.ndarray:
        dow, slot = calendar(ts)
        return self.profile[dow, slot, cols]

    def matrix(self, rows: np.ndarray, cols: np.ndarray, horizon: int) -> np.ndarray:
        """Feature matrix (n, len(FEATURE_NAMES)) for sample rows/cols and horizon (steps)."""
        f = self.filled

        def lag(k: int) -> np.ndarray:
            r = rows - k
            out = f[np.clip(r, 0, None), cols]
            return np.where(r >= 0, out, np.nan)

        ts_now = self.index[rows]
        ts_target = ts_now + horizon * self.step
        minutes = (ts_now.hour * 60 + ts_now.minute).to_numpy()
        angle = 2 * np.pi * minutes / 1440.0
        dow = ts_now.day_of_week.to_numpy()
        columns = [
            f[rows, cols],
            *(lag(k) for k in LAGS),
            self.roll_mean[rows, cols],
            self.roll_std[rows, cols],
            np.sin(angle),
            np.cos(angle),
            dow,
            (dow >= 5).astype(np.float32),
            self.hist_at(ts_now, cols),
            self.hist_at(ts_target, cols),
            self.sensor_train_mean[cols],
        ]
        return np.column_stack(columns).astype(np.float32)


def sample_rows(start: int, stop: int, horizon: int, n_rows_total: int) -> tuple[int, int]:
    """Row range [start, end) for samples whose target t + h stays inside [start, stop)."""
    end = min(stop, n_rows_total) - horizon
    return start, max(start, end)


def valid_pairs(
    target: np.ndarray, start: int, end: int, horizon: int, sensor_ok: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(rows, cols) in [start, end) with an observed target at t + h on usable sensors."""
    block = target[start + horizon : end + horizon]
    ok = ~np.isnan(block) & sensor_ok[None, :]
    r, c = np.nonzero(ok)
    return r + start, c
