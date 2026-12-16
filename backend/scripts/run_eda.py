"""Run the METR-LA exploratory data analysis and write figures + summary.json.

Reads the raw dataset read-only through the project loader. Writes only to
``reports/figures/eda/`` and ``reports/eda/summary.json``.

Usage (from anywhere, with the project venv active):
    python backend/scripts/run_eda.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from stcp.config import REPO_ROOT, get_settings
from stcp.data.loader import load_metr_la
from stcp.data.validation import validate_speed_frame
from stcp.eda import correlation, distribution, missingness, plots, sensors, temporal, views
from stcp.logging_utils import configure_logging, get_logger

# Analysis parameters (recorded in summary.json).
HIST_BIN_EDGES = np.arange(0.0, 72.0, 1.0)  # 1 mph bins; [0, 1) holds the raw zeros
MIN_PAIR_OVERLAP = 2016  # one week of 5-minute steps
ROBUST_Z_THRESHOLD = 3.0
LOW_SPEED_PERCENTILE = 25.0
FLAT_RUN_MIN_STEPS = 12  # one hour of identical non-zero readings
HOLIDAYS = {"2012-05-28": "Memorial Day (US)"}

logger = get_logger(__name__)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _git_state() -> dict[str, object]:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _jsonable(obj: object) -> object:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating | float):
        return None if np.isnan(obj) else round(float(obj), 4)
    if isinstance(obj, pd.Timestamp | pd.Period):
        return str(obj)
    return obj


def _profile_records(profile: pd.DataFrame) -> list[dict]:
    return [{"key": int(k), **row} for k, row in profile.to_dict(orient="index").items()]


def _sensor_summary(series: pd.Series) -> dict[str, float]:
    return {
        "min": series.min(),
        "median": series.median(),
        "max": series.max(),
        "argmax": str(series.idxmax()),
    }


def main() -> int:
    # Captured before any output is written, so generated files cannot mark the run dirty.
    source_git = _git_state()
    settings = get_settings()
    configure_logging(settings.logging.level)
    raw_path = settings.paths.raw_data / settings.dataset.raw_filename
    manifest_path = settings.paths.raw_data / "manifest.json"
    fig_dir = settings.paths.reports / "figures" / "eda"
    summary_path = settings.paths.reports / "eda" / "summary.json"
    sentinel = settings.dataset.missing_value_sentinel

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sha = _sha256(raw_path)
    if sha != manifest["file"]["sha256"]:
        logger.error("Dataset checksum does not match manifest; aborting EDA.")
        return 1

    logger.info("Loading %s", raw_path)
    raw = load_metr_la(raw_path)
    report = validate_speed_frame(raw, f"{settings.dataset.sampling_interval_minutes}min", sentinel)
    if not report.passed:
        logger.error("Dataset failed critical validation; aborting EDA.")
        return 1

    masked = views.masked_view(raw, sentinel)
    outage = views.outage_mask(raw, sentinel)
    parts = views.chronological_partitions(
        raw.index, settings.split.train, settings.split.validation
    )
    explore_threshold = settings.classification.moderate_min_speed

    # A. Distribution
    raw_counts, edges = distribution.histogram(raw, HIST_BIN_EDGES)
    masked_counts, _ = distribution.histogram(masked, HIST_BIN_EDGES)
    sensor_stats = distribution.per_sensor_stats(masked, cap=report.nonzero_max)
    box = masked.quantile([0.05, 0.95]).T.set_axis(["p5", "p95"], axis=1)
    box = box.join(sensor_stats[["q25", "median", "q75"]]).sort_values("median")

    # B/C. Temporal
    net = temporal.network_mean(masked)
    hourly = temporal.hourly_profile(net)
    weekday_net = net[net.index.day_of_week < 5]
    hourly_weekdays = temporal.hourly_profile(weekday_net)
    weekday = temporal.weekday_profile(net)
    wh_mean = temporal.weekday_hour_matrix(net)
    wh_share = temporal.below_threshold_share_matrix(masked, explore_threshold)
    daily = temporal.daily_mean(net)
    mondays = daily[daily.index.day_of_week == 0]

    # E. Missingness (raw view)
    zero_share = missingness.zero_share_per_timestamp(raw, sentinel)
    zero_all = missingness.zero_pct_per_sensor(raw, sentinel)
    zero_excl = missingness.zero_pct_per_sensor(raw, sentinel, exclude=outage)
    outage_blocks = missingness.true_runs(outage)
    run_lengths = missingness.zero_run_lengths(raw, sentinel)
    flat_runs = missingness.repeated_value_runs(raw, FLAT_RUN_MIN_STEPS, sentinel)
    zero_by_hour = missingness.zero_pct_by(raw, pd.Index(raw.index.hour, name="hour"), sentinel)
    zero_by_month = missingness.zero_pct_by(raw, raw.index.to_period("M"), sentinel)

    # D. Sensors
    metrics = sensor_stats[["mean", "std"]].join(zero_excl.rename("zero_pct_excl_outages"))
    flags = sensors.flag_unusual(metrics, ROBUST_Z_THRESHOLD)
    reps = sensors.representative_sensors(sensor_stats, zero_all)

    # F. Correlation (masked view, outage rows are all-NaN and drop out pairwise)
    corr = correlation.pairwise_correlation(masked, MIN_PAIR_OVERLAP)
    corr_ds = correlation.pairwise_correlation(correlation.deseasonalize(masked), MIN_PAIR_OVERLAP)
    tri, tri_ds = correlation.upper_triangle(corr), correlation.upper_triangle(corr_ds)
    order = correlation.cluster_order(corr)

    # Training partition only: inputs for later modelling decisions.
    train_raw = parts.take(raw, "train")
    train_masked = parts.take(masked, "train")
    train_outage = parts.take(outage, "train")
    train_zero_excl = missingness.zero_pct_per_sensor(train_raw, sentinel, exclude=train_outage)
    train_stats = distribution.per_sensor_stats(train_masked)
    train_flags = sensors.flag_unusual(
        train_stats[["mean", "std"]].join(train_zero_excl.rename("zero_pct_excl_outages")),
        ROBUST_Z_THRESHOLD,
    )

    # Figures
    first_monday = raw.index[(raw.index.day_of_week == 0) & (raw.index.hour == 0)][0].normalize()
    week = raw.loc[first_monday : first_monday + pd.Timedelta(days=7) - pd.Timedelta("1ns")]
    flagged_ids = sorted(set(flags["sensor_id"]))
    figures = [
        plots.speed_distribution(
            edges, raw_counts, masked_counts, fig_dir / "01_speed_distribution.png"
        ),
        plots.sensor_boxplots(box, fig_dir / "02_sensor_boxplots.png"),
        plots.hourly_profile(hourly, fig_dir / "03_hourly_profile.png"),
        plots.weekday_profile(weekday, fig_dir / "04_weekday_profile.png"),
        plots.hourly_by_weekday(wh_mean, fig_dir / "05_hourly_by_weekday.png"),
        plots.weekday_hour_heatmap(
            wh_mean,
            "Mean network speed (masked view)",
            "Mean speed (mph)",
            fig_dir / "06_heatmap_mean_speed.png",
            reverse=True,
        ),
        plots.weekday_hour_heatmap(
            wh_share,
            f"Share of readings below {explore_threshold:g} mph (masked view)",
            f"Readings < {explore_threshold:g} mph (%)",
            fig_dir / "07_heatmap_below_threshold.png",
        ),
        plots.sensor_mean_vs_std(sensor_stats, flagged_ids, fig_dir / "08_sensor_mean_vs_std.png"),
        plots.representative_week(week, reps, fig_dir / "09_representative_sensors.png"),
        plots.zero_pct_per_sensor(zero_all, zero_excl, fig_dir / "10_zero_pct_per_sensor.png"),
        plots.outage_calendar(zero_share, fig_dir / "11_zero_share_calendar.png"),
        plots.zero_by_month_and_hour(
            zero_by_month, zero_by_hour, fig_dir / "12_zero_by_month_hour.png"
        ),
        plots.zero_run_lengths(run_lengths, fig_dir / "13_zero_run_lengths.png"),
        plots.correlation_heatmaps(corr, corr_ds, order, fig_dir / "14_correlation_heatmaps.png"),
        plots.correlation_histogram(tri, tri_ds, fig_dir / "15_correlation_histogram.png"),
    ]

    expected = manifest["measured"]
    consistency = {
        "raw_zero_pct": {
            "measured": round(report.raw_zero_pct, 4),
            "expected": expected["raw_zero_pct"],
        },
        "all_zero_timestamps": {
            "measured": report.all_zero_rows,
            "expected": expected["all_zero_timestamps"],
        },
        "nonzero_max": {"measured": report.nonzero_max, "expected": expected["nonzero_max"]},
        "outage_mask_rows": {
            "measured": int(outage.sum()),
            "expected": expected["all_zero_timestamps"],
        },
    }
    for item in consistency.values():
        item["match"] = item["measured"] == item["expected"]

    summary = {
        "provenance": {
            "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "source_git": source_git,
            "dataset_file": settings.dataset.raw_filename,
            "dataset_sha256": sha,
        },
        "parameters": {
            "zero_sentinel": sentinel,
            "zero_policy": "Masked view treats sentinel readings as missing (assumption).",
            "histogram_bin_width_mph": 1.0,
            "min_pair_overlap_steps": MIN_PAIR_OVERLAP,
            "robust_z_threshold": ROBUST_Z_THRESHOLD,
            "low_speed_percentile": LOW_SPEED_PERCENTILE,
            "flat_run_min_steps": FLAT_RUN_MIN_STEPS,
            "exploratory_speed_threshold_mph": explore_threshold,
            "exploratory_threshold_source": "config classification.moderate_min_speed "
            "(provisional; not derived from data)",
            "split": settings.split.model_dump(),
        },
        "consistency_checks": consistency,
        "partitions": parts.describe(),
        "full_dataset_descriptive": {
            "shape": list(raw.shape),
            "start": report.start,
            "end": report.end,
            "distribution": {
                "raw_all_readings": distribution.summary_stats(raw),
                "masked_nonzero": distribution.summary_stats(masked),
                "readings_at_cap": report.count_at_max,
                "cap_value": report.nonzero_max,
                "per_sensor_mean": _sensor_summary(sensor_stats["mean"]),
                "per_sensor_std": _sensor_summary(sensor_stats["std"]),
                "per_sensor_pct_at_cap": _sensor_summary(sensor_stats["pct_at_cap"]),
            },
            "temporal": {
                "hourly_profile": _profile_records(hourly),
                "hourly_profile_weekdays_only": _profile_records(hourly_weekdays),
                "low_speed_hours_all_days": temporal.low_speed_hours(hourly, LOW_SPEED_PERCENTILE),
                "low_speed_hours_weekdays": temporal.low_speed_hours(
                    hourly_weekdays, LOW_SPEED_PERCENTILE
                ),
                "min_mean_hour_weekdays": int(hourly_weekdays["mean"].idxmin()),
                "max_mean_hour_weekdays": int(hourly_weekdays["mean"].idxmax()),
                "weekday_profile": [
                    {
                        "weekday": r["name"],
                        "mean": r["mean"],
                        "median": r["median"],
                        "n_days": r["n_days"],
                        "n_timestamps": r["n_timestamps"],
                    }
                    for r in weekday.to_dict(orient="records")
                ],
                "weekday_hour_mean_min": {
                    "value": float(np.nanmin(wh_mean.to_numpy())),
                    "weekday": plots.WEEKDAYS[int(wh_mean.min(axis=1).idxmin())],
                    "hour": int(wh_mean.min(axis=0).idxmin()),
                },
                "below_threshold_share_max": {
                    "value_pct": float(np.nanmax(wh_share.to_numpy())),
                    "weekday": plots.WEEKDAYS[int(wh_share.max(axis=1).idxmax())],
                    "hour": int(wh_share.max(axis=0).idxmax()),
                },
                "holidays": {
                    d: {
                        "name": n,
                        "daily_mean": daily.get(pd.Timestamp(d)),
                        "median_of_other_mondays": mondays.drop(
                            pd.Timestamp(d), errors="ignore"
                        ).median(),
                    }
                    for d, n in HOLIDAYS.items()
                },
            },
            "missingness_raw_view": {
                "raw_zero_count": report.raw_zero_count,
                "raw_zero_pct": report.raw_zero_pct,
                "all_zero_timestamps": int(outage.sum()),
                "outage_blocks": {
                    "count": len(outage_blocks),
                    "longest_steps": int(outage_blocks["n_steps"].max()),
                    "top5": [
                        {"start": r.start, "end": r.end, "n_steps": int(r.n_steps)}
                        for r in outage_blocks.nlargest(5, "n_steps").itertuples()
                    ],
                },
                "zero_pct_per_sensor_all": _sensor_summary(zero_all),
                "zero_pct_per_sensor_excl_outages": _sensor_summary(zero_excl),
                "sensors_zero_pct_excl_outages_over_10": int((zero_excl > 10).sum()),
                "zero_pct_by_month": {str(k): v for k, v in zero_by_month.items()},
                "zero_pct_by_hour": {int(k): v for k, v in zero_by_hour.items()},
                "zero_runs": {
                    "count": int(run_lengths.size),
                    "median_steps": float(np.median(run_lengths)),
                    "share_le_1_hour_pct": 100.0 * float((run_lengths <= 12).mean()),
                    "share_ge_1_day_pct": 100.0 * float((run_lengths >= 288).mean()),
                    "max_steps": int(run_lengths.max()),
                },
                "flat_nonzero_runs": {
                    "count": len(flat_runs),
                    "sensors_affected": int(flat_runs["sensor_id"].nunique()),
                    "runs_at_cap": int((flat_runs["value"] == report.nonzero_max).sum()),
                    "runs_below_cap": int((flat_runs["value"] != report.nonzero_max).sum()),
                    "sensors_with_runs_below_cap": sorted(
                        flat_runs.loc[flat_runs["value"] != report.nonzero_max, "sensor_id"]
                        .unique()
                        .tolist()
                    ),
                    "total_steps": int(flat_runs["n_steps"].sum()),
                    "longest_steps": int(flat_runs["n_steps"].max()) if len(flat_runs) else 0,
                    "top5": [
                        {
                            "sensor_id": r.sensor_id,
                            "start": r.start,
                            "end": r.end,
                            "n_steps": int(r.n_steps),
                            "value": r.value,
                        }
                        for r in flat_runs.nlargest(5, "n_steps").itertuples()
                    ],
                },
                "per_partition": {
                    name: {
                        "raw_zero_pct": 100.0
                        * float((parts.take(raw, name) == sentinel).to_numpy().mean()),
                        "all_zero_timestamps": int(parts.take(outage, name).sum()),
                    }
                    for name in ("train", "validation", "test")
                },
            },
            "sensors": {
                "representative": reps,
                "unusual_flags": flags.to_dict(orient="records"),
            },
            "correlation": {
                "method": "Pearson, pairwise-complete on masked view",
                "pairs_total": int(tri.size),
                "ordinary": {
                    "pairs_insufficient_overlap": int(np.isnan(tri).sum()),
                    **distribution.summary_stats(tri),
                },
                "deseasonalized": {
                    "pairs_insufficient_overlap": int(np.isnan(tri_ds).sum()),
                    **distribution.summary_stats(tri_ds),
                },
            },
        },
        "training_partition_only": {
            "note": "Use only these values for modelling decisions in later phases.",
            "masked_nonzero_distribution": distribution.summary_stats(train_masked),
            "zero_pct_per_sensor_excl_outages": _sensor_summary(train_zero_excl),
            "unusual_flags": train_flags.to_dict(orient="records"),
        },
        "figures": [str(p.relative_to(REPO_ROOT).as_posix()) for p in figures],
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(_jsonable(summary), indent=2), encoding="utf-8")
    logger.info("Wrote %d figures to %s", len(figures), fig_dir)
    logger.info("Wrote %s", summary_path)

    if not all(item["match"] for item in consistency.values()):
        logger.error("Consistency checks failed: %s", consistency)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
