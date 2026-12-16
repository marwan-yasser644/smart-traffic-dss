import math

import pytest

from stcp.config import DecisionConfig
from stcp.decision.engine import SEVERITIES, Forecast, SensorState, classify, evaluate

CFG = DecisionConfig(worsening_window_min=30, recovery_window_min=60, low_confidence_class_span=2)
NAN = math.nan


def state(current, f15=None, f30=None, f60=None, width=2.0, excluded=False):
    """Sensor with FFS 60: Free >= 45, Moderate >= 30, Heavy < 30."""
    fc = tuple(
        Forecast(h, v, v - width, v + width)
        for h, v in ((15, f15), (30, f30), (60, f60))
        if v is not None
    )
    return SensorState("s1", "2012-06-11 08:00:00", current, fc, 60.0, 45.0, 30.0, excluded)


def test_classify_boundaries_and_nan():
    assert classify(45.0, 45.0, 30.0) == 0
    assert classify(44.9, 45.0, 30.0) == 1
    assert classify(30.0, 45.0, 30.0) == 1
    assert classify(29.9, 45.0, 30.0) == 2
    assert classify(NAN, 45.0, 30.0) is None
    assert classify(None, 45.0, 30.0) is None


def test_free_flow_stable():
    r = evaluate(state(60, 58, 57, 56), CFG)
    assert r.severity == "low" and r.confidence == "normal"
    assert r.rules == []
    assert r.recommendation.startswith("Free flow")
    assert r.current_class == "Free Flow"


def test_worsening_to_heavy_within_window():
    r = evaluate(state(50, 40, 25, 20), CFG)
    assert "WORSENING" in r.rules
    assert r.severity == "high"
    # Worst class within 30 min is Heavy (25 mph at 30 min), not the earlier Moderate at 15.
    assert "worsen to Heavy Congestion within 30 min" in r.recommendation
    assert any("Forecast 25.0 mph in 30 min" in x for x in r.reasons)


def test_worsening_only_to_moderate_is_medium():
    r = evaluate(state(50, 40, 40, 40), CFG)
    assert r.severity == "medium" and "WORSENING" in r.rules


def test_worsening_outside_window_ignored():
    r = evaluate(state(50, 50, 50, 20), CFG)  # only the 60-min forecast is worse
    assert "WORSENING" not in r.rules and r.severity == "low"


def test_recovery_from_heavy():
    r = evaluate(state(20, 25, 35, 50), CFG)
    assert "NOW_HEAVY" in r.rules and "RECOVERY" in r.rules
    assert r.severity == "high"
    assert "recovery to Moderate Traffic expected within 30 min" in r.recommendation


def test_sustained_heavy_is_critical():
    r = evaluate(state(20, 22, 21, 25), CFG)
    assert "SUSTAINED_HEAVY" in r.rules and r.severity == "critical"
    assert "Operator review recommended" in r.recommendation


def test_moderate_stable():
    r = evaluate(state(40, 40, 41, 42), CFG)
    assert r.severity == "medium" and r.rules == ["NOW_MODERATE"]
    assert "no change forecast" in r.recommendation


def test_wide_interval_lowers_confidence():
    r = evaluate(state(60, 40, 40, 40, width=12.0), CFG)  # 28..52 spans Heavy..Free
    assert "WIDE_INTERVAL" in r.rules and r.confidence == "low"
    assert r.recommendation.endswith("(Low confidence.)")


def test_excluded_sensor_is_low_confidence_but_still_assessed():
    r = evaluate(state(20, 22, 21, 25, excluded=True), CFG)
    assert r.rules[0] == "DQ_EXCLUDED" and r.confidence == "low"
    assert r.severity == "critical"


def test_missing_current_uses_forecast():
    r = evaluate(state(NAN, 25, 30, 40), CFG)
    assert "DQ_NO_CURRENT" in r.rules and r.confidence == "low"
    assert r.severity == "high"  # first forecast is Heavy
    assert r.current_class is None


def test_no_data_at_all_is_info():
    r = evaluate(state(None), CFG)
    assert r.severity == "info" and r.confidence == "low"
    assert set(r.rules) == {"DQ_NO_CURRENT", "DQ_NO_FORECAST"}


def test_nan_forecasts_are_ignored():
    r = evaluate(state(60, NAN, NAN, NAN), CFG)
    assert "DQ_NO_FORECAST" in r.rules and r.severity == "low"


def test_deterministic():
    s = state(50, 40, 25, 20)
    assert evaluate(s, CFG) == evaluate(s, CFG)


@pytest.mark.parametrize("current", [10, 35, 60, NAN])
def test_severity_always_valid(current):
    assert evaluate(state(current, 30, 30, 30), CFG).severity in SEVERITIES
