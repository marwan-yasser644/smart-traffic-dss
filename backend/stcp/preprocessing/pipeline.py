"""End-to-end preprocessing: raw frame -> clean (masked) and causally filled arrays.

Order:
1. Zeros -> NaN (masked view from stcp.eda.views).
2. Network-outage rows flagged (all sensors zero); they are NaN after step 1, never dropped.
3. Flat runs (>= N identical non-zero readings below the TRAIN maximum) flagged and masked.
4. Sensor quality: missing rate on TRAIN non-outage rows; sensors above an absolute threshold
   are flagged as excluded from model fitting and evaluation.
5. Fill limit chosen on TRAIN by simulation, then causal forward fill on the whole series.

``clean`` holds only observed, trusted readings and is used for targets and evaluation.
``filled`` is used for model inputs only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from stcp.config import PreprocessingConfig
from stcp.eda.views import Partitions, masked_view, outage_mask
from stcp.preprocessing.fill import causal_fill, choose_fill_limit
from stcp.preprocessing.quality import excluded_sensors, flat_run_mask, missing_rate_pct


@dataclass
class PreprocessResult:
    index: pd.DatetimeIndex
    sensors: list[str]
    clean: np.ndarray  # float32 (time, sensor), NaN = missing/suspect
    filled: np.ndarray  # float32, causal short-gap fill of ``clean``
    outage: np.ndarray  # bool (time,)
    flat: np.ndarray  # bool (time, sensor)
    excluded: np.ndarray  # bool (sensor,)
    stats: dict = field(default_factory=dict)

    def to_frames(self) -> dict[str, pd.DataFrame]:
        cols = pd.Index(self.sensors, name="sensor_id")
        return {
            "clean": pd.DataFrame(self.clean, index=self.index, columns=cols),
            "filled": pd.DataFrame(self.filled, index=self.index, columns=cols),
        }


def preprocess(
    raw: pd.DataFrame,
    parts: Partitions,
    cfg: PreprocessingConfig,
    sentinel: float,
    seed: int,
) -> PreprocessResult:
    """Run the preprocessing steps; every threshold is derived from the TRAIN partition."""
    train = parts.slice("train")
    outage = outage_mask(raw, sentinel).to_numpy()
    masked = masked_view(raw, sentinel).to_numpy(dtype=np.float32)

    cap = float(np.nanmax(masked[train]))  # TRAIN maximum (speed ceiling)
    flat = flat_run_mask(masked, cfg.flat_run_min_steps, cap)
    clean = masked.copy()
    clean[flat] = np.nan

    train_rows = np.zeros(len(raw), dtype=bool)
    train_rows[train] = True
    miss = missing_rate_pct(clean, train_rows & ~outage)
    excluded = excluded_sensors(miss, cfg.max_missing_rate_pct)

    limit, sim_table = choose_fill_limit(
        clean[train],
        cfg.fill_limit_candidates,
        cfg.fill_tolerance_mph,
        cfg.fill_simulation_samples,
        seed,
    )
    filled = causal_fill(clean, limit) if limit else clean.copy()

    sensors = [str(c) for c in raw.columns]
    stats = {
        "train_cap_mph": cap,
        "outage_rows_total": int(outage.sum()),
        "outage_rows_train": int(outage[train].sum()),
        "flat_readings_masked_total": int(flat.sum()),
        "flat_readings_masked_train": int(flat[train].sum()),
        "sensors_with_flat_runs": int(flat.any(axis=0).sum()),
        "missing_rate_rule": f"exclude sensor if TRAIN missing rate on non-outage rows "
        f"> {cfg.max_missing_rate_pct}% (zeros and flat runs counted as missing)",
        "train_missing_rate_pct": {
            "min": float(miss.min()),
            "median": float(np.median(miss)),
            "max": float(miss.max()),
        },
        "excluded_sensors": [s for s, e in zip(sensors, excluded, strict=True) if e],
        "fill_method": "causal forward fill (last observation carried forward)",
        "fill_limit_steps": limit,
        "fill_limit_simulation_train": sim_table,
        "fill_tolerance_mph": cfg.fill_tolerance_mph,
        "clean_missing_pct": float(100 * np.isnan(clean).mean()),
        "filled_missing_pct": float(100 * np.isnan(filled).mean()),
    }
    return PreprocessResult(
        raw.index, sensors, clean, filled.astype(np.float32), outage, flat, excluded, stats
    )
