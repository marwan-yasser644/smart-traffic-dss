"""Synthetic tests for preprocessing, features, thresholds, baselines and models."""

import numpy as np
import pandas as pd
import pytest

from stcp.config import PreprocessingConfig
from stcp.eda.views import chronological_partitions
from stcp.features.build import (
    FEATURE_NAMES,
    FeatureSource,
    fit_slot_profile,
    sample_rows,
    valid_pairs,
)
from stcp.models import clustering, forecasting
from stcp.models.metrics import classification_metrics, regression_metrics
from stcp.models.thresholds import fit_thresholds
from stcp.preprocessing.fill import causal_fill, choose_fill_limit
from stcp.preprocessing.pipeline import preprocess
from stcp.preprocessing.quality import excluded_sensors, flat_run_mask, missing_rate_pct

NAN = np.nan


def _index(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2012-03-05", periods=n, freq="5min")


# --- quality ---------------------------------------------------------------------------


def test_flat_run_mask_excludes_cap_nan_and_short_runs():
    col_flat = [50, 50, 50, 50, 10]  # 4 identical -> flagged with min_steps=3
    col_cap = [70, 70, 70, 70, 10]  # at the cap -> not flagged
    col_nan = [NAN, NAN, NAN, NAN, 10]  # missing -> not flagged
    col_short = [1, 1, 2, 2, 3]  # runs of 2 -> not flagged
    values = np.column_stack([col_flat, col_cap, col_nan, col_short]).astype(float)
    mask = flat_run_mask(values, min_steps=3, cap=70.0)
    assert mask[:, 0].tolist() == [True, True, True, True, False]
    assert not mask[:, 1:].any()


def test_missing_rate_and_absolute_threshold():
    values = np.array([[NAN, 1.0], [2.0, 1.0], [NAN, NAN], [4.0, 1.0]])
    rows = np.array([True, True, False, True])  # third row is an outage, excluded
    pct = missing_rate_pct(values, rows)
    assert pct.tolist() == pytest.approx([100 / 3, 0.0])
    assert excluded_sensors(pct, 10.0).tolist() == [True, False]


# --- fill --------------------------------------------------------------------------------


def test_causal_fill_respects_limit_and_never_fills_backward():
    col = np.array([NAN, 5.0, NAN, NAN, NAN, 9.0])[:, None]
    out = causal_fill(col, limit=2)[:, 0]
    assert np.isnan(out[0])  # no value before -> stays NaN (no backward fill)
    assert out[1:4].tolist() == [5.0, 5.0, 5.0]  # 2-step limit
    assert np.isnan(out[4])  # beyond limit
    assert out[5] == 9.0


def test_causal_fill_does_not_use_future_values():
    base = np.array([1.0, NAN, NAN, 4.0])[:, None]
    other = base.copy()
    other[3] = 100.0  # change the value after the gap
    assert np.array_equal(causal_fill(base, 3)[:3], causal_fill(other, 3)[:3])


def test_choose_fill_limit_picks_largest_within_tolerance():
    steady = np.full((500, 3), 60.0)
    limit, table = choose_fill_limit(steady, [1, 2, 6], tolerance=0.5, n_samples=200, seed=0)
    assert limit == 6 and table[6]["mae_mph"] == 0.0
    ramp = np.tile(np.arange(500.0)[:, None], (1, 3))  # +1 mph per step
    limit, table = choose_fill_limit(ramp, [1, 2, 6], tolerance=1.0, n_samples=200, seed=0)
    assert limit == 1  # error 1.0 at gap 1, 1.5 at gap 2
    assert table[2]["mae_mph"] == pytest.approx(1.5)


def test_preprocess_derives_rules_from_train_only():
    n = 100
    raw = pd.DataFrame(np.full((n, 2), 60.0), index=_index(n), columns=["a", "b"])
    raw.iloc[::2, 0] += 1.0  # avoid flat runs on sensor a
    raw.iloc[::2, 1] += 1.0
    raw.iloc[90:, 1] = 0.0  # missing only in the TEST partition
    raw.iloc[85, :] = 0.0  # one outage row
    parts = chronological_partitions(raw.index, 0.7, 0.1)
    cfg = PreprocessingConfig(max_missing_rate_pct=5.0, fill_simulation_samples=200)
    res = preprocess(raw, parts, cfg, sentinel=0.0, seed=0)
    assert not res.excluded.any()  # test-period missingness must not drive exclusion
    assert res.outage[85] and res.outage.sum() == 1
    assert np.isnan(res.clean[90:, 1]).all()


# --- features ------------------------------------------------------------------------


def _source(values: np.ndarray, train_rows: int) -> FeatureSource:
    idx = _index(len(values))
    return FeatureSource.build(idx, values.astype(np.float32), values, slice(0, train_rows))


def test_features_do_not_change_when_future_values_change():
    rng = np.random.default_rng(0)
    values = rng.uniform(20, 70, (400, 3))
    t = 200
    rows = np.arange(150, t + 1).repeat(3)
    cols = np.tile(np.arange(3), t - 150 + 1)
    before = _source(values, 300).matrix(rows, cols, horizon=6)
    altered = values.copy()
    altered[t + 1 :] = 0.0  # destroy every value after t
    after = _source(altered, 300).matrix(rows, cols, horizon=6)
    # The TRAIN profile depends on rows < 300, so exclude its two columns from the check.
    keep = [i for i, n in enumerate(FEATURE_NAMES) if not n.startswith(("hist_", "sensor_"))]
    np.testing.assert_array_equal(before[:, keep], after[:, keep])


def test_lag_features_point_to_past_rows():
    values = np.arange(100.0)[:, None]
    m = _source(values, 80).matrix(np.array([50]), np.array([0]), horizon=3)[0]
    names = dict(zip(FEATURE_NAMES, m, strict=True))
    assert names["speed_now"] == 50
    assert names["lag_5min"] == 49
    assert names["lag_15min"] == 47
    assert names["lag_60min"] == 38
    assert names["roll_mean_1h"] == pytest.approx(np.mean(np.arange(39, 51)))


def test_lag_before_series_start_is_nan():
    m = _source(np.arange(50.0)[:, None], 40).matrix(np.array([2]), np.array([0]), 3)[0]
    assert np.isnan(m[FEATURE_NAMES.index("lag_60min")])


def test_slot_profile_uses_train_rows_only():
    n = 288 * 14  # two weeks
    values = np.full((n, 1), 50.0)
    values[288 * 7 :] = 10.0  # second week differs and is outside TRAIN
    prof = fit_slot_profile(values, _index(n), slice(0, 288 * 7))
    assert np.allclose(prof, 50.0)


def test_sample_rows_keep_target_inside_partition():
    idx = _index(1000)
    parts = chronological_partitions(idx, 0.7, 0.1)
    for name in ("train", "validation", "test"):
        sl = parts.slice(name)
        start, end = sample_rows(sl.start, sl.stop, 12, len(idx))
        assert start == sl.start
        assert end + 12 <= sl.stop  # last target row stays inside the partition


def test_valid_pairs_require_observed_target_and_usable_sensor():
    target = np.array([[1.0, 1.0], [NAN, 1.0], [1.0, 1.0], [1.0, 1.0]])
    rows, cols = valid_pairs(target, 0, 3, 1, np.array([True, False]))
    assert cols.tolist() == [0, 0]
    assert rows.tolist() == [1, 2]  # row 0 -> target row 1 is NaN


# --- thresholds & classification -------------------------------------------------------


def test_thresholds_fit_on_train_and_classify():
    train = np.array([[60.0, 40.0]] * 99 + [[80.0, 40.0]])
    th = fit_thresholds(train, 50, free_ratio=0.75, moderate_ratio=0.5)
    assert th.free_flow_speed.tolist() == [60.0, 40.0]
    speeds = np.array([[45.0, 20.0], [44.9, 19.9], [NAN, 30.0]])
    classes = th.classify(speeds)
    assert classes[0].tolist() == [0.0, 1.0]  # 45 = 0.75*60 -> Free; 20 = 0.5*40 -> Moderate
    assert classes[1].tolist() == [1.0, 2.0]
    assert np.isnan(classes[2, 0]) and classes[2, 1] == 0.0


def test_thresholds_reject_bad_ratios():
    with pytest.raises(ValueError):
        fit_thresholds(np.ones((3, 1)), 85, free_ratio=0.5, moderate_ratio=0.6)


def test_classification_metrics():
    m = classification_metrics(np.array([0, 1, 2, 2]), np.array([0, 1, 1, 2]), 3)
    assert m["accuracy"] == 0.75
    assert m["confusion_matrix"] == [[1, 0, 0], [0, 1, 0], [0, 1, 1]]


# --- forecasting ------------------------------------------------------------------------


def test_baselines_read_expected_feature_columns():
    values = np.arange(288 * 8.0)[:, None] % 288  # profile value == slot index
    src = _source(values, 288 * 7)
    X = src.matrix(np.array([288 * 7 + 10]), np.array([0]), horizon=6)
    assert forecasting.last_value_baseline(X)[0] == 10  # value at t
    assert forecasting.historical_average_baseline(X)[0] == 16  # slot of t + 6


def test_regression_metrics_and_nan_rejection():
    m = regression_metrics(np.array([10.0, 20.0]), np.array([12.0, 18.0]))
    assert m["mae"] == 2.0 and m["rmse"] == 2.0 and m["mape_pct"] == pytest.approx(15.0)
    with pytest.raises(ValueError):
        regression_metrics(np.array([NAN]), np.array([1.0]))


def test_forecaster_learns_simple_signal():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (500, len(FEATURE_NAMES))).astype(np.float32)
    X[:, FEATURE_NAMES.index("day_of_week")] = rng.integers(0, 7, 500)
    y = 50 + 10 * X[:, 0]
    model = forecasting.train_forecaster(X, y, max_iter=50, learning_rate=0.2, seed=0)
    assert np.mean(np.abs(model.predict(X) - y)) < 1.0


def test_residual_interval():
    lo, hi = forecasting.residual_interval(np.arange(101.0), np.zeros(101))
    assert (lo, hi) == (10.0, 90.0)


# --- clustering -------------------------------------------------------------------------


def test_select_k_recovers_three_groups():
    rng = np.random.default_rng(0)
    centers = np.array([[60.0] * 24, [40.0] * 24, [20.0] * 24])
    profiles = np.vstack([c + rng.normal(0, 0.5, (10, 24)) for c in centers])
    k, scores, _ = clustering.select_k(profiles, range(2, 6), seed=0)
    assert k == 3
    assert scores[3] == max(scores.values())
