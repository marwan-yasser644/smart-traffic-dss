"""Loader and validation for the official METR-LA sensor locations file.

Source: ``graph_sensor_locations.csv`` from the DCRNN repository (see
``data/raw/manifest.json`` → ``sensor_locations``). Coordinates come only from this file;
nothing is inferred or guessed. The file is read-only and never modified.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ("sensor_id", "latitude", "longitude")
# Plausibility box for Los Angeles County (generous margins). A coordinate outside it means
# the file is not the expected METR-LA file.
LA_LAT = (33.0, 35.0)
LA_LON = (-119.5, -117.0)


class LocationsError(ValueError):
    """The locations file is missing columns, inconsistent with the dataset, or implausible."""


def load_sensor_locations(path: str | Path, expected_ids: Sequence[str]) -> pd.DataFrame:
    """Load and validate sensor coordinates.

    Args:
        path: CSV with at least ``sensor_id``, ``latitude``, ``longitude``.
        expected_ids: Sensor ids of the speed dataset; the file must contain exactly these.

    Returns:
        DataFrame indexed by ``sensor_id`` (str) in ``expected_ids`` order, with float
        ``latitude`` and ``longitude`` columns.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        LocationsError: On any validation failure.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Sensor locations file not found: {path}")
    try:
        df = pd.read_csv(path, dtype={"sensor_id": str})
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise LocationsError(f"Cannot parse {path.name}: {exc}") from exc

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise LocationsError(f"Missing columns: {', '.join(missing)}")
    df = df[list(REQUIRED_COLUMNS)].copy()
    df["sensor_id"] = df["sensor_id"].str.strip()
    for col in ("latitude", "longitude"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[["latitude", "longitude"]].isna().any().any():
        raise LocationsError("Non-numeric or missing coordinates")

    dups = sorted(df.loc[df["sensor_id"].duplicated(), "sensor_id"].unique())
    if dups:
        raise LocationsError(f"Duplicate sensor ids: {dups[:5]}")
    expected = [str(s) for s in expected_ids]
    extra = sorted(set(df["sensor_id"]) - set(expected))
    absent = sorted(set(expected) - set(df["sensor_id"]))
    if extra or absent:
        raise LocationsError(
            f"Sensor ids do not match the dataset: {len(absent)} missing "
            f"(e.g. {absent[:3]}), {len(extra)} unexpected (e.g. {extra[:3]})"
        )

    lat_ok = df["latitude"].between(-90, 90) & df["longitude"].between(-180, 180)
    if not lat_ok.all():
        raise LocationsError("Coordinates outside valid latitude/longitude ranges")
    in_la = df["latitude"].between(*LA_LAT) & df["longitude"].between(*LA_LON)
    if not in_la.all():
        bad = df.loc[~in_la, "sensor_id"].tolist()
        raise LocationsError(f"Coordinates outside the Los Angeles area for sensors {bad[:5]}")

    return df.set_index("sensor_id").loc[expected]
