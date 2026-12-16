"""Data views used throughout EDA.

* **Raw view**: the loader output, zeros included.
* **Masked view**: a separate copy where the zero sentinel is treated as missing (NaN).
  This encodes an *assumption* (zero = no reading), documented in docs/dataset.md.
* **Outage rows**: timestamps where every sensor reads the sentinel. In the masked view
  they become all-NaN rows; they are counted and reported, never deleted.
* **Partitions**: chronological train/validation/test slices from the configured split.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


def masked_view(raw: pd.DataFrame, sentinel: float = 0.0) -> pd.DataFrame:
    """Return a new frame with ``sentinel`` readings replaced by NaN; ``raw`` is untouched."""
    return raw.where(raw != sentinel)


def outage_mask(raw: pd.DataFrame, sentinel: float = 0.0) -> pd.Series:
    """Boolean Series: True where every sensor reads ``sentinel`` at that timestamp."""
    return (raw == sentinel).all(axis=1).rename("network_outage")


@dataclass(frozen=True)
class Partitions:
    """Chronological partition boundaries as row positions and timestamps."""

    train_end: int  # exclusive row position
    validation_end: int  # exclusive row position
    n_rows: int
    index: pd.DatetimeIndex

    def slice(self, name: str) -> slice:
        bounds = {
            "train": slice(0, self.train_end),
            "validation": slice(self.train_end, self.validation_end),
            "test": slice(self.validation_end, self.n_rows),
        }
        if name not in bounds:
            raise ValueError(f"Unknown partition {name!r}; expected train/validation/test")
        return bounds[name]

    def take(self, frame: pd.DataFrame | pd.Series, name: str) -> pd.DataFrame | pd.Series:
        """Return the rows of ``frame`` that fall in partition ``name``."""
        return frame.iloc[self.slice(name)]

    def describe(self) -> dict[str, dict[str, object]]:
        out = {}
        for name in ("train", "validation", "test"):
            s = self.slice(name)
            idx = self.index[s]
            out[name] = {
                "rows": int(len(idx)),
                "start": str(idx[0]) if len(idx) else None,
                "end": str(idx[-1]) if len(idx) else None,
            }
        return out


def chronological_partitions(
    index: pd.DatetimeIndex, train: float, validation: float
) -> Partitions:
    """Split a time-ordered index into contiguous train/validation/test blocks.

    No shuffling. Row counts are floored, so the test block receives any remainder.

    Raises:
        ValueError: If the index is not monotonically increasing or fractions are invalid.
    """
    if not index.is_monotonic_increasing:
        raise ValueError("Index must be monotonically increasing for a chronological split")
    if not (0 < train < 1 and 0 <= validation < 1 and train + validation < 1):
        raise ValueError("Need 0 < train < 1, 0 <= validation < 1, train + validation < 1")
    n = len(index)
    train_end = int(n * train)
    validation_end = int(n * (train + validation))
    return Partitions(train_end, validation_end, n, index)
