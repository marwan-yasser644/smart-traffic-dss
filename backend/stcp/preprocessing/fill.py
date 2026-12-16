"""Causal short-gap filling and selection of the fill limit on TRAIN data.

Forward fill (last observation carried forward) is used instead of two-sided interpolation:
interpolation would use the value *after* a gap, leaking future information into features.
"""

from __future__ import annotations

import numpy as np


def causal_fill(values: np.ndarray, limit: int) -> np.ndarray:
    """Forward-fill NaN gaps of up to ``limit`` steps per column; longer gaps stay NaN.

    Only the first ``limit`` missing steps of a gap are filled, from the last observed value.
    Never fills backwards.
    """
    out = values.copy()
    n = values.shape[0]
    valid = ~np.isnan(values)
    idx = np.where(valid, np.arange(n)[:, None], -1)
    last = np.maximum.accumulate(idx, axis=0)  # row of the last observation at or before t
    age = np.arange(n)[:, None] - last
    fill = ~valid & (last >= 0) & (age <= limit)
    cols = np.broadcast_to(np.arange(values.shape[1]), values.shape)
    out[fill] = values[last[fill], cols[fill]]
    return out


def simulate_fill_error(
    values: np.ndarray, gap: int, n_samples: int, rng: np.random.Generator
) -> tuple[float, int]:
    """MAE of forward fill over artificial gaps of length ``gap`` placed on observed data.

    Samples positions where the anchor (t-1) and all ``gap`` following readings are observed,
    hides the gap, and compares the carried-forward anchor with the true values.

    Returns:
        (mae, n_evaluated_gaps). ``mae`` is NaN when no valid position exists.
    """
    n_rows, n_cols = values.shape
    if n_rows <= gap + 1:
        return float("nan"), 0
    t = rng.integers(1, n_rows - gap, size=n_samples)
    s = rng.integers(0, n_cols, size=n_samples)
    window = values[t[:, None] - 1 + np.arange(gap + 1), s[:, None]]  # anchor + gap
    ok = ~np.isnan(window).any(axis=1)
    if not ok.any():
        return float("nan"), 0
    w = window[ok]
    err = np.abs(w[:, 1:] - w[:, :1]).mean()
    return float(err), int(ok.sum())


def choose_fill_limit(
    train_values: np.ndarray,
    candidates: list[int],
    tolerance: float,
    n_samples: int,
    seed: int,
) -> tuple[int, dict[int, dict[str, float]]]:
    """Largest candidate limit whose simulated TRAIN fill MAE is <= ``tolerance`` (else 0)."""
    rng = np.random.default_rng(seed)
    table: dict[int, dict[str, float]] = {}
    chosen = 0
    for gap in sorted(candidates):
        mae, n = simulate_fill_error(train_values, gap, n_samples, rng)
        table[gap] = {"mae_mph": mae, "n_gaps": n}
        if n and mae <= tolerance:
            chosen = gap
    return chosen, table
