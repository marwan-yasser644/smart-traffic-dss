"""Shared fixtures: small synthetic HDF5 files mirroring the METR-LA fixed-format layout."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

SENSORS = ["773869", "767541", "767542"]
START = pd.Timestamp("2012-03-01 00:00:00")


def default_values(n_rows: int = 6, n_cols: int = 3) -> np.ndarray:
    rng = np.random.default_rng(0)
    values = rng.uniform(20.0, 69.0, size=(n_rows, n_cols))
    values[1, 0] = 0.0  # an isolated raw zero
    return values


def default_timestamps(n_rows: int = 6) -> np.ndarray:
    return pd.date_range(START, periods=n_rows, freq="5min").as_unit("ns").asi8


def write_fixed_frame(
    path: Path,
    sensors: list[str] | None = None,
    timestamps: np.ndarray | None = None,
    values: np.ndarray | None = None,
    items: list[str] | None = None,
    pandas_type: str = "frame",
    skip: tuple[str, ...] = (),
) -> Path:
    """Write an HDF5 file with the same structure as METR-LA (no PyTables needed)."""
    sensors = SENSORS if sensors is None else sensors
    timestamps = default_timestamps() if timestamps is None else timestamps
    values = default_values(len(timestamps), len(sensors)) if values is None else values
    items = sensors if items is None else items
    with h5py.File(path, "w") as f:
        g = f.create_group("df")
        g.attrs["pandas_type"] = np.bytes_(pandas_type)
        g.attrs["nblocks"] = np.int64(1)
        datasets = {
            "axis0": np.array(sensors, dtype="S6"),
            "axis1": np.asarray(timestamps),
            "block0_items": np.array(items, dtype="S6"),
            "block0_values": np.asarray(values),
        }
        for key, data in datasets.items():
            if key not in skip:
                g.create_dataset(key, data=data)
        if "axis1" not in skip:
            # Mimic the real file: a pickled 'freq' attribute the loader must never read.
            g["axis1"].attrs["freq"] = np.bytes_(b"ccopy_reg\n_reconstructor\n(cos\nsystem\n")
    return path


@pytest.fixture
def h5_factory(tmp_path: Path) -> Callable[..., Path]:
    counter = iter(range(1000))

    def make(**kwargs) -> Path:
        return write_fixed_frame(tmp_path / f"synthetic_{next(counter)}.h5", **kwargs)

    return make
