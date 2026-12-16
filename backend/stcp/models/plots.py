"""Curated model figures (Agg backend, same styling as the EDA figures)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from stcp.eda.plots import HOUR_LABEL, INK_2, SEQUENTIAL, SERIES, SURFACE, TIME_NOTE, _save, plt


def confusion_matrix_figure(
    cm: list[list[int]], names: tuple[str, ...], title: str, path: Path
) -> Path:
    m = np.asarray(cm, dtype=float)
    row_pct = 100 * m / m.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    im = ax.imshow(row_pct, cmap=SEQUENTIAL, vmin=0, vmax=100)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(
                j,
                i,
                f"{row_pct[i, j]:.1f}%\n({int(m[i, j]):,})",
                ha="center",
                va="center",
                fontsize=9,
                color=SURFACE if row_pct[i, j] > 55 else "#0b0b0b",
            )
    ax.set_xticks(range(len(names)), names, rotation=15)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(title)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Share of actual class (%)", pad=0.02)
    return _save(fig, path, "Test partition. Row percentages; counts in brackets.")


def cluster_profiles_figure(clusters: list[dict], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for c in clusters:
        ax.plot(
            range(24),
            c["hourly_profile_mph"],
            color=SERIES[c["cluster"] % len(SERIES)],
            label=f"Cluster {c['cluster']} (n={c['n_sensors']})",
        )
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel(HOUR_LABEL)
    ax.set_ylabel("Mean speed (mph)")
    ax.set_title("K-Means cluster mean daily profiles (train partition)")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    return _save(fig, path, TIME_NOTE)


def forecast_error_figure(results: dict[str, dict[str, dict]], path: Path) -> Path:
    """Grouped dots: MAE per horizon for model and baselines."""
    horizons = list(results)
    methods = [
        ("model", "Gradient boosting"),
        ("last_value", "Last value"),
        ("historical_average", "Historical average"),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(horizons))
    for i, (key, label) in enumerate(methods):
        vals = [results[h][key]["mae"] for h in horizons]
        ax.plot(
            x,
            vals,
            marker="o",
            markersize=8,
            color=SERIES[i],
            label=label,
            linestyle="-" if key == "model" else "--",
        )
        # Labels on alternating sides so close values (e.g. both baselines) do not collide.
        side = {
            "model": (0.06, "left"),
            "last_value": (-0.06, "right"),
            "historical_average": (0.06, "left"),
        }[key]
        dy = {"model": 0.0, "last_value": 0.0, "historical_average": 0.12}[key]
        for xi, v in zip(x, vals, strict=True):
            ax.text(
                xi + side[0], v + dy, f"{v:.2f}", fontsize=8, color=INK_2, va="center", ha=side[1]
            )
    ax.set_xticks(x, [f"{h} min" for h in horizons])
    ax.set_xlabel("Forecast horizon")
    ax.set_ylabel("MAE on test (mph)")
    ax.set_title("Forecast error by horizon (test partition)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left")
    return _save(fig, path, "Same test rows for all methods at each horizon.")


def forecast_example_figure(day: pd.DataFrame, sensor: str, path: Path) -> Path:
    d = day[day["sensor_id"] == sensor].set_index("target_timestamp")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(d.index, d["actual"], color="#0b0b0b", linewidth=1.5, label="Actual")
    for i, h in enumerate((15, 60)):
        ax.plot(
            d.index,
            d[f"pred_{h}"],
            color=SERIES[i],
            linewidth=1.5,
            linestyle="-" if h == 15 else "--",
            label=f"Forecast {h} min ahead",
        )
    ax.set_ylabel("Speed (mph)")
    ax.set_xlabel("Target timestamp (timezone unknown)")
    ax.set_title(f"Sensor {sensor}: actual vs. forecast (test day)")
    ax.legend(loc="lower left")
    return _save(fig, path, "Gaps = missing or suspect actual readings. " + TIME_NOTE)
