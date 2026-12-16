"""Read-only integrity and quality report for a raw traffic speed matrix.

The validator never fills, interpolates, drops, or masks data. Zero counts are
reported as *raw zero readings*; treating them as missing is a later, explicit
policy decision and is not applied here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
import pandas as pd

# A value is flagged as a possible hard cap when it is the maximum and at least this
# share of non-zero readings sit exactly on it (and at least CAP_MIN_COUNT readings).
CAP_SHARE_THRESHOLD = 0.001
CAP_MIN_COUNT = 2


class Severity(StrEnum):
    CRITICAL = "critical"
    WARNING = "warning"


@dataclass(frozen=True)
class Issue:
    severity: Severity
    code: str
    message: str


@dataclass
class ValidationReport:
    """Measured properties of a raw speed matrix plus any detected issues."""

    n_rows: int
    n_columns: int
    dtypes: list[str]
    start: pd.Timestamp | None
    end: pd.Timestamp | None
    step_counts: dict[pd.Timedelta, int]
    n_gaps: int
    nan_count: int
    inf_count: int
    negative_count: int
    duplicate_timestamps: int
    is_monotonic: bool
    duplicate_sensor_ids: list[str]
    raw_zero_count: int
    raw_zero_pct: float
    all_zero_rows: int
    zero_pct_per_sensor: pd.Series
    zero_pct_per_month: pd.Series
    nonzero_min: float | None
    nonzero_max: float | None
    nonzero_mean: float | None
    nonzero_median: float | None
    count_at_max: int
    possible_cap: float | None
    issues: list[Issue] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """True when no critical integrity issue was found."""
        return not any(i.severity is Severity.CRITICAL for i in self.issues)


def validate_speed_frame(
    df: pd.DataFrame,
    expected_interval: pd.Timedelta | str = "5min",
    zero_sentinel: float = 0.0,
) -> ValidationReport:
    """Validate a raw speed DataFrame (timestamps x sensors) without modifying it.

    Args:
        df: Raw frame as returned by :func:`stcp.data.loader.load_metr_la`.
        expected_interval: Expected spacing between consecutive timestamps.
        zero_sentinel: Value counted as a raw zero reading.

    Returns:
        A :class:`ValidationReport`. Check ``report.passed`` for critical failures.
    """
    expected_interval = pd.Timedelta(expected_interval)
    issues: list[Issue] = []

    def add(severity: Severity, code: str, message: str) -> None:
        issues.append(Issue(severity, code, message))

    n_rows, n_cols = df.shape
    dtypes = sorted({str(t) for t in df.dtypes})
    if n_rows == 0 or n_cols == 0:
        add(Severity.CRITICAL, "empty", f"Frame is empty (shape {df.shape})")
    non_numeric = [str(c) for c, t in df.dtypes.items() if not pd.api.types.is_float_dtype(t)]
    if non_numeric:
        add(Severity.CRITICAL, "non_float", f"{len(non_numeric)} non-float columns")
        values = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    else:
        values = df.to_numpy(dtype=float, copy=False)

    # Index checks.
    index = df.index
    if not isinstance(index, pd.DatetimeIndex):
        add(Severity.CRITICAL, "index_type", f"Index is {type(index).__name__}, not datetime")
        index = pd.DatetimeIndex(index)
    duplicate_ts = int(index.duplicated().sum())
    is_monotonic = bool(index.is_monotonic_increasing)
    if duplicate_ts:
        add(Severity.CRITICAL, "duplicate_timestamps", f"{duplicate_ts} duplicate timestamps")
    if not is_monotonic:
        add(Severity.CRITICAL, "non_monotonic", "Timestamps are not monotonically increasing")

    deltas = (
        pd.Series(np.diff(index.as_unit("ns").asi8)).map(pd.Timedelta)
        if n_rows > 1
        else pd.Series()
    )
    step_counts = {k: int(v) for k, v in deltas.value_counts().items()}
    n_gaps = int((deltas > expected_interval).sum())
    if n_gaps:
        add(Severity.WARNING, "timestamp_gaps", f"{n_gaps} gaps larger than {expected_interval}")
    irregular = int(((deltas > pd.Timedelta(0)) & (deltas < expected_interval)).sum())
    if irregular:
        add(Severity.WARNING, "irregular_steps", f"{irregular} steps shorter than expected")

    # Column checks.
    dup_ids = sorted({str(c) for c in df.columns[df.columns.duplicated()]})
    if dup_ids:
        add(Severity.CRITICAL, "duplicate_sensor_ids", f"Duplicate sensor IDs: {dup_ids}")

    # Value checks.
    nan_mask = np.isnan(values)
    inf_mask = np.isinf(values)
    finite = ~nan_mask & ~inf_mask
    nan_count = int(nan_mask.sum())
    inf_count = int(inf_mask.sum())
    negative_count = int((values[finite] < 0).sum())
    if nan_count:
        add(Severity.WARNING, "nan_values", f"{nan_count} NaN values (raw file uses 0 sentinel)")
    if inf_count:
        add(Severity.CRITICAL, "inf_values", f"{inf_count} infinite values")
    if negative_count:
        add(Severity.CRITICAL, "negative_values", f"{negative_count} negative speeds")

    zero_mask = values == zero_sentinel
    raw_zero_count = int(zero_mask.sum())
    raw_zero_pct = 100.0 * raw_zero_count / values.size if values.size else 0.0
    all_zero_rows = int(zero_mask.all(axis=1).sum()) if n_cols else 0
    if all_zero_rows:
        add(Severity.WARNING, "all_zero_rows", f"{all_zero_rows} timestamps with every sensor 0")
    zero_pct_per_sensor = pd.Series(
        100.0 * zero_mask.mean(axis=0) if n_rows else np.zeros(n_cols),
        index=df.columns.astype(str),
        name="raw_zero_pct",
    )
    zero_pct_per_month = (
        pd.Series(zero_mask.mean(axis=1), index=index).groupby(index.to_period("M")).mean() * 100
        if n_rows and n_cols
        else pd.Series(dtype=float)
    ).rename("raw_zero_pct")

    nonzero = values[finite & ~zero_mask]
    if nonzero.size:
        nz_max = float(nonzero.max())
        count_at_max = int((nonzero == nz_max).sum())
        is_cap = (
            count_at_max >= CAP_MIN_COUNT and count_at_max / nonzero.size >= CAP_SHARE_THRESHOLD
        )
        possible_cap = nz_max if is_cap else None
        stats = (float(nonzero.min()), nz_max, float(nonzero.mean()), float(np.median(nonzero)))
    else:
        count_at_max, possible_cap, stats = 0, None, (None, None, None, None)
    if possible_cap is not None:
        add(
            Severity.WARNING,
            "possible_hard_cap",
            f"{count_at_max} readings exactly at maximum {possible_cap:g}; none above",
        )

    return ValidationReport(
        n_rows=n_rows,
        n_columns=n_cols,
        dtypes=dtypes,
        start=index.min() if n_rows else None,
        end=index.max() if n_rows else None,
        step_counts=step_counts,
        n_gaps=n_gaps,
        nan_count=nan_count,
        inf_count=inf_count,
        negative_count=negative_count,
        duplicate_timestamps=duplicate_ts,
        is_monotonic=is_monotonic,
        duplicate_sensor_ids=dup_ids,
        raw_zero_count=raw_zero_count,
        raw_zero_pct=raw_zero_pct,
        all_zero_rows=all_zero_rows,
        zero_pct_per_sensor=zero_pct_per_sensor,
        zero_pct_per_month=zero_pct_per_month,
        nonzero_min=stats[0],
        nonzero_max=stats[1],
        nonzero_mean=stats[2],
        nonzero_median=stats[3],
        count_at_max=count_at_max,
        possible_cap=possible_cap,
        issues=issues,
    )


def format_report(
    report: ValidationReport, top_sensors: int = 5, include_result: bool = True
) -> str:
    """Render a human-readable text report.

    Set ``include_result=False`` when the caller combines this report with other checks
    and prints its own overall result line.
    """
    r = report
    ps = r.zero_pct_per_sensor
    lines = [
        f"Shape:                 {r.n_rows} rows x {r.n_columns} sensors",
        f"Dtypes:                {', '.join(r.dtypes)}",
        f"Start / end:           {r.start} / {r.end}",
        "Step counts:           "
        + (", ".join(f"{k}: {v}" for k, v in r.step_counts.items()) or "n/a"),
        f"Gaps:                  {r.n_gaps}",
        f"Monotonic / dup ts:    {r.is_monotonic} / {r.duplicate_timestamps}",
        f"Duplicate sensor IDs:  {len(r.duplicate_sensor_ids)}",
        f"NaN / inf / negative:  {r.nan_count} / {r.inf_count} / {r.negative_count}",
        f"Raw zeros:             {r.raw_zero_count} ({r.raw_zero_pct:.4f}%)  [not masked]",
        f"All-zero timestamps:   {r.all_zero_rows}",
    ]
    if len(ps):
        worst = ps.sort_values(ascending=False).head(top_sensors)
        lines += [
            f"Per-sensor zero %:     min {ps.min():.2f}, median {ps.median():.2f}, "
            f"max {ps.max():.2f}",
            "Highest zero %:        " + ", ".join(f"{s}={v:.2f}" for s, v in worst.items()),
        ]
    if len(r.zero_pct_per_month):
        lines.append(
            "Zero % by month:       "
            + ", ".join(f"{p}={v:.2f}" for p, v in r.zero_pct_per_month.items())
        )
    if r.nonzero_min is not None:
        lines.append(
            f"Non-zero range:        min {r.nonzero_min:.3f}, max {r.nonzero_max:.3f}, "
            f"mean {r.nonzero_mean:.3f}, median {r.nonzero_median:.3f}"
        )
        lines.append(f"Readings at max:       {r.count_at_max}")
    lines.append("")
    lines.append("Issues:" if r.issues else "Issues:                none")
    lines += [f"  [{i.severity.upper()}] {i.code}: {i.message}" for i in r.issues]
    if include_result:
        lines.append("")
        lines.append(f"RESULT: {'PASS' if r.passed else 'FAIL'} (critical integrity checks)")
    return "\n".join(lines)
