"""Read-only artifact store for the API. Loaded once at startup; never trains.

Demo time ("replay cursor"): the API replays ``reports/models/demo/test_day.csv``. At cursor
time T, the "current" speed is the actual reading at T, and the h-minute forecast is the
model prediction for target T + h (made from data at or before T). Actual readings after T
are never returned, so a replay looks like live operation without leaking the future.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from stcp.config import DecisionConfig
from stcp.data.locations import LocationsError, load_sensor_locations
from stcp.decision.engine import Forecast, Recommendation, SensorState, classify, evaluate
from stcp.models.thresholds import CLASS_NAMES
from stcp.provenance import sha256_file

HORIZONS = (15, 30, 60)
STEP_MINUTES = 5
MODEL_FILES = {
    "forecast_15min": "forecast_15min.joblib",
    "forecast_30min": "forecast_30min.joblib",
    "forecast_60min": "forecast_60min.joblib",
    "classifier_15min": "classifier_15min.joblib",
    "kmeans_profiles": "kmeans_profiles.joblib",
}


class DemoTimeError(ValueError):
    """Requested demo time is malformed or outside the replay range."""


class UnknownSensorError(KeyError):
    """Requested sensor id does not exist."""


def _num(x: float) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 3)


def _read_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_locations(
    path: Path | None, expected_sha: str | None, ids: list[str]
) -> tuple[dict[str, tuple[float, float]] | None, str]:
    """Official coordinates, or None with a reason. Never guesses; never raises."""
    if path is None:
        return None, "not configured"
    if not path.is_file():
        return None, f"file not found: {path.name} (run backend/scripts/fetch_sensor_locations.py)"
    if expected_sha and sha256_file(path) != expected_sha:
        return None, "checksum does not match data/raw/manifest.json; coordinates not used"
    try:
        df = load_sensor_locations(path, ids)
    except LocationsError as exc:
        return None, f"validation failed: {exc}"
    coords = {s: (float(r.latitude), float(r.longitude)) for s, r in df.iterrows()}
    return coords, "ok (official DCRNN graph_sensor_locations.csv, SHA-256 verified)"


@dataclass
class DemoStore:
    sensors: list[dict]
    sensor_index: dict[str, int]
    clusters: dict
    metrics: dict
    eda_summary: dict | None
    times: pd.DatetimeIndex
    actual: np.ndarray  # (T, S)
    preds: dict[int, np.ndarray]  # horizon_min -> (T, S), indexed by TARGET time
    intervals: dict[int, tuple[float, float]]
    models_available: dict[str, bool]
    decision_cfg: DecisionConfig
    default_time: str
    locations: dict[str, tuple[float, float]] | None = None
    locations_status: str = "not configured"

    @classmethod
    def load(
        cls,
        reports_dir: Path,
        models_dir: Path,
        decision_cfg: DecisionConfig,
        default_time: str,
        locations_path: Path | None = None,
        locations_sha256: str | None = None,
    ) -> DemoStore:
        demo = reports_dir / "models" / "demo"
        sensors = _read_json(demo / "sensors.json")
        ids = [s["sensor_id"] for s in sensors]
        day = pd.read_csv(
            demo / "test_day.csv", dtype={"sensor_id": str}, parse_dates=["target_timestamp"]
        )

        def wide(col: str) -> np.ndarray:
            pivot = day.pivot(index="target_timestamp", columns="sensor_id", values=col)
            return pivot.reindex(columns=ids).to_numpy(dtype=float)

        times = pd.DatetimeIndex(sorted(day["target_timestamp"].unique()))
        metrics = _read_json(reports_dir / "models" / "metrics.json")
        intervals = {
            h: tuple(metrics["forecasting"][str(h)]["interval_p10_p90_residual_mph"])
            for h in HORIZONS
        }
        models_available = {}
        for name, fname in MODEL_FILES.items():
            path = models_dir / fname
            try:
                joblib.load(path)  # verify the artifact is loadable; predictions are precomputed
                models_available[name] = True
            except (OSError, EOFError, ValueError):
                models_available[name] = False
        eda_path = reports_dir / "eda" / "summary.json"
        store = cls(
            sensors=sensors,
            sensor_index={s: j for j, s in enumerate(ids)},
            clusters=_read_json(demo / "clusters.json"),
            metrics=metrics,
            eda_summary=_read_json(eda_path) if eda_path.is_file() else None,
            times=times,
            actual=wide("actual"),
            preds={h: wide(f"pred_{h}") for h in HORIZONS},
            intervals=intervals,
            models_available=models_available,
            decision_cfg=decision_cfg,
            default_time=default_time,
        )
        store.resolve_time(default_time)  # fail fast on a bad configured default
        store.locations, store.locations_status = _load_locations(
            locations_path, locations_sha256, ids
        )
        return store

    # --- time cursor -------------------------------------------------------------------
    @property
    def max_lead(self) -> int:
        return max(HORIZONS) // STEP_MINUTES

    @property
    def time_range(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        return self.times[0], self.times[len(self.times) - 1 - self.max_lead]

    def resolve_time(self, at: str | None) -> int:
        """Row index for a demo time (default from config). Must be on the 5-min grid."""
        text = at or self.default_time
        try:
            ts = pd.Timestamp(text)
        except (ValueError, TypeError) as exc:
            raise DemoTimeError(f"Invalid demo time {text!r}") from exc
        lo, hi = self.time_range
        if not lo <= ts <= hi:
            raise DemoTimeError(f"Demo time {ts} outside replay range {lo} .. {hi}")
        pos = self.times.get_indexer([ts])[0]
        if pos < 0:
            raise DemoTimeError(f"Demo time {ts} is not on the {STEP_MINUTES}-minute grid")
        return int(pos)

    # --- per-sensor views ----------------------------------------------------------------
    def sensor_pos(self, sensor_id: str) -> int:
        if sensor_id not in self.sensor_index:
            raise UnknownSensorError(sensor_id)
        return self.sensor_index[sensor_id]

    def state(self, j: int, i: int) -> SensorState:
        meta = self.sensors[j]
        forecasts = []
        for h in HORIZONS:
            k = i + h // STEP_MINUTES
            v = self.preds[h][k, j]
            lo, hi = self.intervals[h]
            forecasts.append(Forecast(h, float(v), float(v + lo), float(v + hi)))
        cur = self.actual[i, j]
        return SensorState(
            sensor_id=meta["sensor_id"],
            timestamp=str(self.times[i]),
            current_speed=None if math.isnan(cur) else float(cur),
            forecasts=tuple(forecasts),
            free_flow_speed=meta["free_flow_speed_mph"],
            free_min=meta["free_flow_min_mph"],
            moderate_min=meta["moderate_min_mph"],
            excluded=meta["excluded_low_quality"],
            cluster=meta["cluster"],
        )

    def class_name(self, j: int, speed: float | None) -> str | None:
        m = self.sensors[j]
        c = classify(speed, m["free_flow_min_mph"], m["moderate_min_mph"])
        return None if c is None else CLASS_NAMES[c]

    def summary(self, j: int, i: int) -> dict:
        m = self.sensors[j]
        cur = _num(self.actual[i, j])
        return {
            "sensor_id": m["sensor_id"],
            "cluster": m["cluster"],
            "excluded_low_quality": m["excluded_low_quality"],
            "current_speed_mph": cur,
            "current_class": self.class_name(j, cur),
            "free_flow_speed_mph": _num(m["free_flow_speed_mph"]),
            "latitude": self.locations[m["sensor_id"]][0] if self.locations else None,
            "longitude": self.locations[m["sensor_id"]][1] if self.locations else None,
        }

    def forecasts(self, j: int, i: int) -> list[dict]:
        out = []
        for f in self.state(j, i).forecasts:
            out.append(
                {
                    "horizon_min": f.horizon_min,
                    "target_timestamp": str(self.times[i] + pd.Timedelta(minutes=f.horizon_min)),
                    "speed_mph": _num(f.speed),
                    "interval_low_mph": _num(f.low),
                    "interval_high_mph": _num(f.high),
                    "forecast_class": self.class_name(j, None if math.isnan(f.speed) else f.speed),
                }
            )
        return out

    def series(self, j: int, i: int) -> list[dict]:
        """Day series up to the cursor: actuals until T, forecasts until T + h."""
        rows = []
        for k, ts in enumerate(self.times):
            if k > i + self.max_lead:
                break
            point = {
                "timestamp": str(ts),
                "actual_mph": _num(self.actual[k, j]) if k <= i else None,
            }
            for h in HORIZONS:
                ok = k <= i + h // STEP_MINUTES
                point[f"pred_{h}_mph"] = _num(self.preds[h][k, j]) if ok else None
            rows.append(point)
        return rows

    def recommendation(self, j: int, i: int) -> Recommendation:
        return evaluate(self.state(j, i), self.decision_cfg)
