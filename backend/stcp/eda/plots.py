"""Static EDA figures (matplotlib, non-interactive Agg backend).

Plot functions only render values computed elsewhere; they perform no analysis.
Colors follow a validated categorical palette (blue, orange, aqua, yellow, magenta, green,
violet); weekend series additionally use dashed lines as secondary encoding.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7")
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e4e3df"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)
DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#184f95", "#6da7ec", "#f0efec", "#ec8a89", "#b3302f"]
)
TIME_NOTE = (
    "Timestamps have no timezone and do not follow LA daylight saving; hours are timestamp hours."
)
HOUR_LABEL = "Timestamp hour (timezone unknown)"
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "font.size": 10,
        "savefig.dpi": 130,
        "savefig.bbox": "tight",
    }
)


def _save(fig: plt.Figure, path: Path, note: str | None = None) -> Path:
    if note:
        # Anchored below every axes artist (incl. legends placed under the plot).
        fig.canvas.draw()
        bottom = min(
            ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted()).y0
            for ax in fig.axes
        )
        fig.text(0.01, bottom - 0.02, note, fontsize=8, color=INK_2, ha="left", va="top")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def speed_distribution(
    edges: np.ndarray, raw_counts: np.ndarray, masked_counts: np.ndarray, path: Path
) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = np.diff(edges)
    ax.bar(
        edges[:-1],
        raw_counts,
        width=width,
        align="edge",
        color=SERIES[1],
        alpha=0.55,
        label="Raw view (zeros included)",
        linewidth=0,
    )
    ax.bar(
        edges[:-1],
        masked_counts,
        width=width,
        align="edge",
        color=SERIES[0],
        alpha=0.85,
        label="Masked view (zeros as missing)",
        linewidth=0,
    )
    ax.set_yscale("log")
    ax.set_xlabel("Speed (mph)")
    ax.set_ylabel("Readings (log scale)")
    ax.set_title("Speed distribution: raw vs. masked view")
    ax.legend(loc="upper left")
    return _save(
        fig, path, "Bin at 0 mph exists only in the raw view. Values are capped at 70 mph."
    )


def sensor_boxplots(box_stats: pd.DataFrame, path: Path) -> Path:
    """``box_stats`` columns: p5, q25, median, q75, p95; rows sorted for display."""
    fig, ax = plt.subplots(figsize=(12, 4.5))
    stats = [
        {"med": r.median, "q1": r.q25, "q3": r.q75, "whislo": r.p5, "whishi": r.p95, "label": ""}
        for r in box_stats.itertuples()
    ]
    ax.bxp(
        stats,
        showfliers=False,
        widths=0.7,
        patch_artist=True,
        boxprops={"facecolor": "#86b6ef", "edgecolor": SERIES[0], "linewidth": 0.6},
        medianprops={"color": INK, "linewidth": 1},
        whiskerprops={"color": MUTED, "linewidth": 0.6},
        capprops={"linewidth": 0},
    )
    ax.set_xticks([])
    ax.set_xlabel(f"{len(box_stats)} sensors, sorted by median speed")
    ax.set_ylabel("Speed (mph)")
    ax.set_title("Per-sensor speed distribution (masked view)")
    ax.grid(axis="x", visible=False)
    return _save(
        fig, path, "Box = interquartile range, line = median, whiskers = 5th-95th percentile."
    )


def hourly_profile(profile: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    hours = profile.index.to_numpy()
    ax.fill_between(
        hours,
        profile["q25"],
        profile["q75"],
        color=SERIES[0],
        alpha=0.18,
        linewidth=0,
        label="Interquartile range",
    )
    ax.plot(hours, profile["mean"], color=SERIES[0], label="Mean")
    ax.plot(hours, profile["median"], color=SERIES[0], linestyle="--", label="Median")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel(HOUR_LABEL)
    ax.set_ylabel("Network mean speed (mph)")
    ax.set_title("Network mean speed by timestamp hour (masked view)")
    ax.legend(loc="lower left")
    return _save(fig, path, TIME_NOTE)


def weekday_profile(profile: pd.DataFrame, path: Path) -> Path:
    """Dot plot (not bars): the axis is zoomed, so bar lengths would exaggerate differences."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(7)
    ax.vlines(
        x,
        profile["q25"],
        profile["q75"],
        color=SERIES[0],
        alpha=0.35,
        linewidth=6,
        label="Interquartile range of timestamps",
    )
    ax.scatter(
        x,
        profile["mean"],
        s=60,
        color=SERIES[0],
        edgecolor=SURFACE,
        linewidth=1.5,
        zorder=3,
        label="Mean",
    )
    for xi, (mean, top, days) in enumerate(
        zip(profile["mean"], profile["q75"], profile["n_days"], strict=True)
    ):
        ax.text(
            xi,
            top + 0.3,
            f"{mean:.1f}\nn={int(days)} days",
            ha="center",
            va="bottom",
            fontsize=8,
            color=INK_2,
        )
    ax.set_xticks(x, WEEKDAYS)
    ax.set_xlim(-0.5, 6.5)
    ax.set_ylim(top=profile["q75"].max() + 2)
    ax.set_xlabel("Timestamp weekday (timezone unknown)")
    ax.set_ylabel("Network mean speed (mph)")
    ax.set_title("Network mean speed by timestamp weekday (masked view)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left")
    return _save(fig, path, "Y-axis does not start at zero. " + TIME_NOTE)


def hourly_by_weekday(matrix: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    for d in range(7):
        ax.plot(
            matrix.columns,
            matrix.loc[d],
            color=SERIES[d],
            label=WEEKDAYS[d],
            linestyle="--" if d >= 5 else "-",
        )
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel(HOUR_LABEL)
    ax.set_ylabel("Network mean speed (mph)")
    ax.set_title("Hourly profile per timestamp weekday (masked view)")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    return _save(fig, path, "Weekend days dashed. " + TIME_NOTE)


def weekday_hour_heatmap(
    matrix: pd.DataFrame, title: str, cbar_label: str, path: Path, reverse: bool = False
) -> Path:
    fig, ax = plt.subplots(figsize=(11, 3.8))
    cmap = SEQUENTIAL.reversed() if reverse else SEQUENTIAL
    im = ax.imshow(matrix.to_numpy(), aspect="auto", cmap=cmap)
    ax.set_yticks(range(7), WEEKDAYS)
    ax.set_xticks(range(24))
    ax.set_xlabel(HOUR_LABEL)
    ax.set_ylabel("Timestamp weekday")
    ax.set_title(title)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label=cbar_label, pad=0.01)
    return _save(fig, path, TIME_NOTE)


def sensor_mean_vs_std(stats: pd.DataFrame, flagged: Sequence[str], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    is_flag = stats.index.isin(list(flagged))
    ax.scatter(
        stats.loc[~is_flag, "mean"],
        stats.loc[~is_flag, "std"],
        s=22,
        color=SERIES[0],
        edgecolor=SURFACE,
        linewidth=0.8,
        label="Sensor",
    )
    ax.scatter(
        stats.loc[is_flag, "mean"],
        stats.loc[is_flag, "std"],
        s=30,
        marker="D",
        color=SERIES[1],
        edgecolor=SURFACE,
        linewidth=0.8,
        label="Flagged (|robust z| > 3 on any metric)",
    )
    ax.set_xlabel("Mean speed (mph)")
    ax.set_ylabel("Speed standard deviation (mph)")
    ax.set_title("Sensor mean vs. variability (masked view)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.12), ncol=2)
    return _save(fig, path, "Flags are statistical outliers, not confirmed sensor faults.")


def representative_week(raw: pd.DataFrame, sensors: Mapping[str, str], path: Path) -> Path:
    fig, axes = plt.subplots(len(sensors), 1, figsize=(11, 2.0 * len(sensors)), sharex=True)
    for ax, (color, (rule, sid)) in zip(
        axes, zip(SERIES, sensors.items(), strict=False), strict=True
    ):
        s = raw[sid]
        ax.plot(s.index, s.where(s != 0), color=color, linewidth=1.2)
        zeros = s.index[s == 0]
        ax.scatter(zeros, np.zeros(len(zeros)), s=6, marker="|", color=INK_2)
        ax.set_ylim(-3, 75)
        ax.set_ylabel("mph")
        ax.set_title(f"Sensor {sid}: {rule.replace('_', ' ')}", fontsize=10, loc="left")
    axes[-1].set_xlabel("Timestamp (timezone unknown)")
    fig.suptitle("Representative sensors, first full week (raw view)", fontweight="bold")
    return _save(fig, path, "Line = non-zero readings; ticks at 0 = raw zero readings (gaps).")


def zero_pct_per_sensor(all_rows: pd.Series, excl_outages: pd.Series, path: Path) -> Path:
    order = all_rows.sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(order))
    ax.bar(x, all_rows[order], color=SERIES[1], width=0.85, linewidth=0, label="All timestamps")
    ax.bar(
        x,
        excl_outages[order],
        color=SERIES[0],
        width=0.85,
        linewidth=0,
        label="Excluding network-outage timestamps",
    )
    ax.set_xticks([])
    ax.set_xlabel(f"{len(order)} sensors, sorted by raw zero %")
    ax.set_ylabel("Raw zero readings (%)")
    ax.set_title("Raw zero readings per sensor (raw view)")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    return _save(fig, path)


def outage_calendar(zero_share: pd.Series, path: Path) -> Path:
    grid = (
        zero_share.groupby([zero_share.index.normalize(), zero_share.index.hour]).mean().unstack()
        * 100
    )
    fig, ax = plt.subplots(figsize=(12, 4.2))
    im = ax.imshow(
        grid.T.to_numpy(), aspect="auto", cmap=SEQUENTIAL, vmin=0, vmax=100, interpolation="nearest"
    )
    dates = grid.index
    ticks = [i for i, d in enumerate(dates) if d.day == 1 or d.day == 15]
    ax.set_xticks(ticks, [dates[i].strftime("%b %d") for i in ticks])
    ax.set_yticks(range(0, 24, 4))
    ax.set_ylabel(HOUR_LABEL)
    ax.set_xlabel("Date")
    ax.set_title("Share of sensors reading zero, per date and timestamp hour (raw view)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Sensors at zero (%)", pad=0.01)
    return _save(fig, path, "Dark vertical blocks = network-wide outages (all sensors zero).")


def zero_by_month_and_hour(by_month: pd.Series, by_hour: pd.Series, path: Path) -> Path:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 2]})
    a1.bar([str(p) for p in by_month.index], by_month.to_numpy(), color=SERIES[0], width=0.6)
    for i, v in enumerate(by_month.to_numpy()):
        a1.text(i, v + 0.2, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK_2)
    a1.set_ylabel("Raw zero readings (%)")
    a1.set_title("By month")
    a1.grid(axis="x", visible=False)
    a2.bar(by_hour.index, by_hour.to_numpy(), color=SERIES[0], width=0.7)
    a2.set_xticks(range(0, 24, 2))
    a2.set_xlabel(HOUR_LABEL)
    a2.set_title("By timestamp hour")
    a2.grid(axis="x", visible=False)
    fig.suptitle("Raw zero readings over time (raw view)", fontweight="bold")
    return _save(fig, path, TIME_NOTE)


def zero_run_lengths(lengths: np.ndarray, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.logspace(0, np.log10(max(lengths.max(), 2)) + 0.05, 40)
    ax.hist(lengths, bins=bins, color=SERIES[0], edgecolor=SURFACE, linewidth=0.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    for steps, label in ((12, "1 h"), (288, "1 day")):
        ax.axvline(steps, color=MUTED, linewidth=1, linestyle=":")
        ax.text(steps, ax.get_ylim()[1] * 0.6, f" {label}", color=INK_2, fontsize=8)
    ax.set_xlabel("Zero-run length (5-minute steps, log scale)")
    ax.set_ylabel("Number of runs (log scale)")
    ax.set_title("Length of consecutive zero readings, all sensors (raw view)")
    return _save(fig, path)


def correlation_heatmaps(
    corr: pd.DataFrame, corr_ds: pd.DataFrame, order: Sequence[str], path: Path
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, mat, title in (
        (axes[0], corr, "Ordinary correlation"),
        (axes[1], corr_ds, "Deseasonalized correlation"),
    ):
        im = ax.imshow(
            mat.loc[order, order].to_numpy(),
            cmap=DIVERGING,
            vmin=-1,
            vmax=1,
            interpolation="nearest",
        )
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"{len(order)} sensors (same order in both panels)")
        ax.grid(False)
    fig.colorbar(im, ax=axes, label="Pearson r", shrink=0.8, pad=0.01)
    fig.suptitle("Sensor-to-sensor correlation (masked view)", fontweight="bold")
    return _save(
        fig,
        path,
        "Order from clustering the ordinary correlation (display only). "
        "Correlation does not imply physical proximity or causation.",
    )


def correlation_histogram(values: np.ndarray, values_ds: np.ndarray, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(-1, 1, 81)
    for arr, color, label in (
        (values, SERIES[0], "Ordinary"),
        (values_ds, SERIES[1], "Deseasonalized"),
    ):
        ax.hist(arr[~np.isnan(arr)], bins=bins, color=color, alpha=0.6, label=label, linewidth=0)
    ax.set_xlabel("Pearson r between sensor pairs")
    ax.set_ylabel("Sensor pairs")
    ax.set_title("Distribution of pairwise sensor correlations (masked view)")
    ax.legend(loc="upper left")
    return _save(fig, path, "Correlation does not imply physical proximity or causation.")
