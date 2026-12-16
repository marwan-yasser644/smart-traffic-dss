"""Rule-based, explainable decision support for human traffic operators.

Deterministic: the same inputs always produce the same output. Every recommendation lists
the rules that fired and the exact values behind them. Recommendations are advisory text
only; the system does not control traffic signals or any infrastructure.

Class thresholds are per sensor and derived from TRAIN data (free-flow speed = 85th
percentile of TRAIN speeds; see docs/models.md). Rule windows come from config.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from stcp.config import DecisionConfig
from stcp.models.thresholds import CLASS_NAMES

SEVERITIES = ("info", "low", "medium", "high", "critical")
FREE, MODERATE, HEAVY = 0, 1, 2


@dataclass(frozen=True)
class Forecast:
    horizon_min: int
    speed: float
    low: float
    high: float


@dataclass(frozen=True)
class SensorState:
    sensor_id: str
    timestamp: str
    current_speed: float | None
    forecasts: tuple[Forecast, ...]
    free_flow_speed: float
    free_min: float  # speed >= free_min -> Free Flow
    moderate_min: float  # speed >= moderate_min -> Moderate Traffic, else Heavy
    excluded: bool = False
    cluster: int | None = None


@dataclass(frozen=True)
class Recommendation:
    sensor_id: str
    timestamp: str
    severity: str
    confidence: str  # "normal" | "low"
    recommendation: str
    reasons: list[str] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)
    current_class: str | None = None


def _ok(x: float | None) -> bool:
    return x is not None and not math.isnan(x)


def classify(speed: float | None, free_min: float, moderate_min: float) -> int | None:
    """0 Free Flow, 1 Moderate Traffic, 2 Heavy Congestion; None when speed is missing."""
    if not _ok(speed):
        return None
    if speed >= free_min:
        return FREE
    return MODERATE if speed >= moderate_min else HEAVY


def _raise(level: str, at_least: str) -> str:
    return max(level, at_least, key=SEVERITIES.index)


def evaluate(state: SensorState, cfg: DecisionConfig) -> Recommendation:
    """Apply the rules to one sensor and return an explained recommendation."""
    s = state
    rules: list[str] = []
    reasons: list[str] = []
    low_conf = False
    thr = (
        f"thresholds: Free Flow >= {s.free_min:.1f} mph, Moderate >= {s.moderate_min:.1f} mph "
        f"(train-derived free-flow speed {s.free_flow_speed:.1f} mph)"
    )

    if s.excluded:
        rules.append("DQ_EXCLUDED")
        reasons.append("Sensor is flagged low quality (train missing rate above the limit).")
        low_conf = True

    now = classify(s.current_speed, s.free_min, s.moderate_min)
    forecasts = [f for f in sorted(s.forecasts, key=lambda f: f.horizon_min) if _ok(f.speed)]
    if now is None:
        rules.append("DQ_NO_CURRENT")
        reasons.append("No valid current reading (missing or suspect).")
        low_conf = True
    if not forecasts:
        rules.append("DQ_NO_FORECAST")
        reasons.append("No forecast available.")
        low_conf = True

    if now is None and not forecasts:
        return Recommendation(
            s.sensor_id,
            s.timestamp,
            "info",
            "low",
            "No current reading or forecast. Check the sensor data feed.",
            reasons,
            rules,
            None,
        )

    severity = "low"
    if now is not None:
        reasons.append(f"Current speed {s.current_speed:.1f} mph = {CLASS_NAMES[now]}; {thr}.")
        if now == HEAVY:
            rules.append("NOW_HEAVY")
            severity = "high"
        elif now == MODERATE:
            rules.append("NOW_MODERATE")
            severity = "medium"

    def fc_class(f: Forecast) -> int:
        return classify(f.speed, s.free_min, s.moderate_min)

    base = now if now is not None else None
    # Worst forecast class within the window, reported at the earliest horizon reaching it.
    worse = [
        f
        for f in forecasts
        if f.horizon_min <= cfg.worsening_window_min and base is not None and fc_class(f) > base
    ]
    worsen = None
    if worse:
        worst = max(fc_class(f) for f in worse)
        worsen = next(f for f in worse if fc_class(f) == worst)
    if worsen is not None:
        c = fc_class(worsen)
        rules.append("WORSENING")
        reasons.append(
            f"Forecast {worsen.speed:.1f} mph in {worsen.horizon_min} min = {CLASS_NAMES[c]} "
            f"(worse than now; rule window {cfg.worsening_window_min} min)."
        )
        severity = _raise(severity, "high" if c == HEAVY else "medium")

    recover = None
    if base is not None and base > FREE:
        recover = next(
            (
                f
                for f in forecasts
                if f.horizon_min <= cfg.recovery_window_min and fc_class(f) < base
            ),
            None,
        )
        if recover is not None:
            rules.append("RECOVERY")
            reasons.append(
                f"Forecast {recover.speed:.1f} mph in {recover.horizon_min} min = "
                f"{CLASS_NAMES[fc_class(recover)]} (better than now; rule window "
                f"{cfg.recovery_window_min} min)."
            )
        elif base == HEAVY and worsen is None:
            rules.append("SUSTAINED_HEAVY")
            reasons.append(f"No forecast up to {cfg.recovery_window_min} min shows recovery.")
            severity = "critical"

    if now is None and forecasts:
        c = fc_class(forecasts[0])
        reasons.append(
            f"Forecast {forecasts[0].speed:.1f} mph in {forecasts[0].horizon_min} min = "
            f"{CLASS_NAMES[c]}; {thr}."
        )
        severity = {FREE: "low", MODERATE: "medium", HEAVY: "high"}[c]

    for f in forecasts:
        lo_c = classify(f.low, s.free_min, s.moderate_min)
        hi_c = classify(f.high, s.free_min, s.moderate_min)
        if lo_c is not None and hi_c is not None and lo_c - hi_c >= cfg.low_confidence_class_span:
            rules.append("WIDE_INTERVAL")
            reasons.append(
                f"80% interval at {f.horizon_min} min ({f.low:.1f}-{f.high:.1f} mph) spans "
                f"{CLASS_NAMES[hi_c]} to {CLASS_NAMES[lo_c]}."
            )
            low_conf = True
            break

    if "SUSTAINED_HEAVY" in rules:
        text = (
            f"Sustained heavy congestion; no recovery forecast within "
            f"{cfg.recovery_window_min} min. Operator review recommended."
        )
    elif worsen is not None:
        text = (
            f"Congestion expected to worsen to {CLASS_NAMES[fc_class(worsen)]} within "
            f"{worsen.horizon_min} min. Monitor closely."
        )
    elif recover is not None:
        text = (
            f"{CLASS_NAMES[base]} now; recovery to {CLASS_NAMES[fc_class(recover)]} "
            f"expected within {recover.horizon_min} min."
        )
    elif now == MODERATE:
        text = "Moderate traffic; no change forecast. Continue monitoring."
    elif now is None:
        text = "No current reading; assessment based on forecast only. Verify sensor feed."
    else:
        text = "Free flow; no action needed."
    if low_conf:
        text += " (Low confidence.)"

    return Recommendation(
        s.sensor_id,
        s.timestamp,
        severity,
        "low" if low_conf else "normal",
        text,
        reasons,
        rules,
        None if now is None else CLASS_NAMES[now],
    )
