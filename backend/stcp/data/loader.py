"""Safe h5py-based reader for the METR-LA pandas "fixed" HDF5 layout.

The file was written by pandas 0.15.2 (``DataFrame.to_hdf``, fixed format) and has
this verified structure::

    /df                  group, attrs pandas_type='frame', nblocks=1
    /df/axis0            (n_sensors,)  bytes   sensor IDs (columns)
    /df/axis1            (n_steps,)    int64   timestamps, ns since epoch (index)
    /df/block0_items     (n_sensors,)  bytes   sensor IDs of the single value block
    /df/block0_values    (n_steps, n_sensors) float  speeds

Design notes:
    * PyTables is not required; only h5py and pandas are used.
    * The ``freq`` attribute on ``axis1`` is a Python 2 pickle. It is never read,
      because unpickling untrusted data can execute arbitrary code.
    * Values are returned exactly as stored: zeros stay zeros. Interpreting zero as
      "missing" is a separate, explicit data-quality policy (see docs/dataset.md).
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

GROUP_KEY = "df"
COLUMNS_KEY = "axis0"
INDEX_KEY = "axis1"
ITEMS_KEY = "block0_items"
VALUES_KEY = "block0_values"
REQUIRED_DATASETS = (COLUMNS_KEY, INDEX_KEY, ITEMS_KEY, VALUES_KEY)

INDEX_NAME = "timestamp"
COLUMNS_NAME = "sensor_id"


class DatasetFormatError(ValueError):
    """Raised when an HDF5 file does not match the expected METR-LA layout."""


def _attr_str(attrs: h5py.AttributeManager, name: str) -> str | None:
    value = attrs.get(name)
    if value is None:
        return None
    if isinstance(value, bytes | np.bytes_):
        return value.decode("ascii", errors="replace")
    return str(value)


def _decode_ids(raw: np.ndarray, key: str) -> list[str]:
    if raw.ndim != 1:
        raise DatasetFormatError(f"/{GROUP_KEY}/{key} must be 1-D, got shape {raw.shape}")
    if raw.dtype.kind not in ("S", "U", "O"):
        raise DatasetFormatError(f"/{GROUP_KEY}/{key} must hold strings, got dtype {raw.dtype}")
    try:
        return [v.decode("ascii") if isinstance(v, bytes) else str(v) for v in raw]
    except UnicodeDecodeError as exc:
        raise DatasetFormatError(f"/{GROUP_KEY}/{key} contains non-ASCII sensor IDs") from exc


def _validate_group(group: h5py.Group) -> None:
    missing = [k for k in REQUIRED_DATASETS if not isinstance(group.get(k), h5py.Dataset)]
    if missing:
        raise DatasetFormatError(f"Missing datasets under /{GROUP_KEY}: {', '.join(missing)}")
    pandas_type = _attr_str(group.attrs, "pandas_type")
    if pandas_type != "frame":
        raise DatasetFormatError(f"Unsupported pandas_type {pandas_type!r}; expected 'frame'")
    nblocks = group.attrs.get("nblocks")
    if nblocks is not None and int(nblocks) != 1:
        raise DatasetFormatError(f"Unsupported block count {int(nblocks)}; expected 1")


def load_metr_la(path: str | Path) -> pd.DataFrame:
    """Load the raw METR-LA speed matrix without altering any values.

    Args:
        path: Path to ``metr-la.h5``. The file is opened read-only.

    Returns:
        DataFrame indexed by a naive ``DatetimeIndex`` named ``timestamp`` with one
        float column per sensor ID (``str``). Zero readings are preserved.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        DatasetFormatError: If the file is not HDF5 or does not match the layout.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if not h5py.is_hdf5(path):
        raise DatasetFormatError(f"Not a valid HDF5 file: {path}")

    with h5py.File(path, "r") as f:
        group = f.get(GROUP_KEY)
        if not isinstance(group, h5py.Group):
            raise DatasetFormatError(f"Missing group /{GROUP_KEY} in {path.name}")
        _validate_group(group)

        columns = _decode_ids(group[COLUMNS_KEY][()], COLUMNS_KEY)
        items = _decode_ids(group[ITEMS_KEY][()], ITEMS_KEY)
        if columns != items:
            raise DatasetFormatError(
                f"/{GROUP_KEY}/{ITEMS_KEY} does not match /{GROUP_KEY}/{COLUMNS_KEY}"
            )

        index_ds = group[INDEX_KEY]
        if index_ds.ndim != 1 or index_ds.dtype != np.int64:
            raise DatasetFormatError(
                f"/{GROUP_KEY}/{INDEX_KEY} must be 1-D int64 nanoseconds, "
                f"got shape {index_ds.shape} dtype {index_ds.dtype}"
            )

        values_ds = group[VALUES_KEY]
        expected = (index_ds.shape[0], len(columns))
        if values_ds.shape != expected:
            raise DatasetFormatError(
                f"/{GROUP_KEY}/{VALUES_KEY} shape {values_ds.shape} does not match "
                f"axes (timestamps, sensors) = {expected}"
            )
        if values_ds.dtype.kind != "f":
            raise DatasetFormatError(
                f"/{GROUP_KEY}/{VALUES_KEY} must be floating point, got {values_ds.dtype}"
            )

        # Only raw arrays are read; attributes on axis1 (incl. pickled 'freq') are untouched.
        timestamps = index_ds[()]
        values = values_ds[()]

    index = pd.DatetimeIndex(pd.to_datetime(timestamps, unit="ns"), name=INDEX_NAME)
    return pd.DataFrame(
        values, index=index, columns=pd.Index(columns, name=COLUMNS_NAME), copy=False
    )
