"""Synthetic known-answer tests for stcp.eda calculations."""

import numpy as np
import pandas as pd
import pytest

from stcp.eda import correlation, distribution, missingness, sensors, temporal, views


def _frame(values, start="2012-03-05 00:00", freq="5min", columns=None) -> pd.DataFrame:
    values = np.asarray(values, dtype=float)
    columns = columns or [f"s{i}" for i in range(values.shape[1])]
    idx = pd.date_range(start, periods=len(values), freq=freq, name="timestamp")
    return pd.DataFrame(values, index=idx, columns=columns)


# --- views -----------------------------------------------------------------


def test_masked_view_is_a_copy_and_masks_only_sentinel():
    raw = _frame([[0.0, 50.0], [60.0, 0.0]])
    before = raw.copy()
    masked = views.masked_view(raw)
    assert masked.isna().to_numpy().tolist() == [[True, False], [False, True]]
    pd.testing.assert_frame_equal(raw, before)  # raw view untouched


def test_outage_mask_marks_only_all_zero_rows():
    raw = _frame([[0, 0], [0, 10], [0, 0]])
    assert views.outage_mask(raw).tolist() == [True, False, True]


def test_outage_rows_are_kept_not_dropped():
    raw = _frame([[0, 0], [10, 20]])
    masked = views.masked_view(raw)
    assert len(masked) == 2
    assert masked.iloc[0].isna().all()


def test_chronological_partitions_are_contiguous_and_ordered():
    idx = pd.date_range("2012-03-01", periods=100, freq="5min")
    parts = views.chronological_partitions(idx, 0.7, 0.1)
    assert (parts.train_end, parts.validation_end) == (70, 80)
    d = parts.describe()
    assert d["train"]["rows"] + d["validation"]["rows"] + d["test"]["rows"] == 100
    assert d["train"]["end"] < d["validation"]["start"] < d["test"]["start"]
    s = pd.Series(range(100), index=idx)
    assert parts.take(s, "test").iloc[0] == 80


def test_partitions_reject_unsorted_index_and_bad_fractions():
    idx = pd.DatetimeIndex(["2012-03-01 00:05", "2012-03-01 00:00"])
    with pytest.raises(ValueError, match="monotonic"):
        views.chronological_partitions(idx, 0.7, 0.1)
    with pytest.raises(ValueError):
        views.chronological_partitions(pd.date_range("2012", periods=3), 0.9, 0.2)
    with pytest.raises(ValueError, match="Unknown partition"):
        views.chronological_partitions(pd.date_range("2012", periods=3), 0.5, 0.2).slice("x")


# --- distribution ------------------------------------------------------------


def test_summary_stats_ignore_nan():
    s = distribution.summary_stats(np.array([1.0, 2.0, 3.0, np.nan]))
    assert s["count"] == 3
    assert s["mean"] == 2.0
    assert s["median"] == 2.0
    assert s["std"] == pytest.approx(1.0)


def test_summary_stats_empty():
    assert distribution.summary_stats(np.array([np.nan])) == {"count": 0}


def test_per_sensor_stats_and_cap_share():
    masked = _frame([[70.0, 10.0], [70.0, 20.0], [50.0, np.nan], [np.nan, 30.0]])
    stats = distribution.per_sensor_stats(masked, cap=70.0)
    assert stats.loc["s0", "valid_count"] == 3
    assert stats.loc["s0", "pct_at_cap"] == pytest.approx(200 / 3)
    assert stats.loc["s1", "mean"] == 20.0
    assert stats.loc["s1", "iqr"] == pytest.approx(10.0)


def test_histogram_excludes_nan():
    counts, _ = distribution.histogram(np.array([0.5, 1.5, np.nan]), np.array([0.0, 1.0, 2.0]))
    assert counts.tolist() == [1, 1]


# --- temporal ----------------------------------------------------------------


def _daily_sine(days=14) -> pd.Series:
    idx = pd.date_range("2012-03-05", periods=days * 288, freq="5min")
    hours = idx.hour + idx.minute / 60
    # Minimum at hour 8: 60 - 10*cos(2*pi*(h-8)/24)
    return pd.Series(60 - 10 * np.cos(2 * np.pi * (hours - 8) / 24), index=idx)


def test_network_mean_skips_nan_and_outages_become_nan():
    masked = _frame([[np.nan, np.nan], [10.0, np.nan], [10.0, 30.0]])
    assert temporal.network_mean(masked).tolist()[1:] == [10.0, 20.0]
    assert np.isnan(temporal.network_mean(masked).iloc[0])


def test_hourly_profile_finds_known_minimum():
    profile = temporal.hourly_profile(_daily_sine())
    assert len(profile) == 24
    assert int(profile["mean"].idxmin()) == 8
    assert int(profile["mean"].idxmax()) == 20
    assert set(temporal.low_speed_hours(profile, 25)) <= {5, 6, 7, 8, 9, 10, 11}


def test_weekday_profile_counts_days():
    profile = temporal.weekday_profile(_daily_sine(days=14))
    assert profile["n_days"].tolist() == [2] * 7
    assert profile["name"].tolist()[0] == "Mon"


def test_weekday_hour_matrix_shape_and_values():
    series = pd.Series(1.0, index=pd.date_range("2012-03-05", periods=7 * 24, freq="h"))
    series[series.index.day_of_week == 6] = 3.0
    m = temporal.weekday_hour_matrix(series)
    assert m.shape == (7, 24)
    assert (m.loc[6] == 3.0).all() and (m.loc[0] == 1.0).all()


def test_below_threshold_share_uses_valid_readings_only():
    masked = _frame([[10.0, 50.0, np.nan]], start="2012-03-05 08:00")
    share = temporal.below_threshold_share_matrix(masked, 30.0)
    assert share.loc[0, 8] == 50.0
    assert np.isnan(share.loc[0, 9])


# --- missingness ---------------------------------------------------------------


def test_true_runs():
    mask = pd.Series([False, True, True, False, True], index=pd.RangeIndex(5))
    runs = missingness.true_runs(mask)
    assert runs["n_steps"].tolist() == [2, 1]
    assert runs["start"].tolist() == [1, 4]
    assert missingness.true_runs(pd.Series([False, False])).empty


def test_zero_run_lengths_per_column():
    raw = _frame([[0, 1], [0, 0], [5, 0], [0, 0]])
    assert sorted(missingness.zero_run_lengths(raw).tolist()) == [1, 2, 3]


def test_zero_pct_per_sensor_excluding_outages():
    raw = _frame([[0, 0], [0, 10], [20, 10], [20, 10]])
    outage = views.outage_mask(raw)
    assert missingness.zero_pct_per_sensor(raw).tolist() == [50.0, 25.0]
    excl = missingness.zero_pct_per_sensor(raw, exclude=outage)
    assert excl.tolist() == pytest.approx([100 / 3, 0.0])


def test_zero_pct_by_key():
    raw = _frame([[0, 10], [0, 0]], start="2012-03-05 07:55")
    by_hour = missingness.zero_pct_by(raw, pd.Index(raw.index.hour))
    assert by_hour.to_dict() == {7: 50.0, 8: 100.0}


# --- sensors -------------------------------------------------------------------


def test_robust_z_and_flags():
    metrics = pd.DataFrame(
        {"mean": [50, 51, 49, 50, 52, 48, 10]}, index=[f"s{i}" for i in range(7)]
    )
    flags = sensors.flag_unusual(metrics, 3.0)
    assert flags["sensor_id"].tolist() == ["s6"]
    assert flags.iloc[0]["robust_z"] < -3


def test_robust_z_zero_mad_is_nan():
    assert sensors.robust_z(pd.Series([1.0, 1.0, 1.0])).isna().all()


def test_representative_sensors_rules():
    stats = pd.DataFrame(
        {"mean": [40.0, 50.0, 60.0], "std": [5.0, 9.0, 1.0]}, index=["a", "b", "c"]
    )
    zero = pd.Series([1.0, 2.0, 30.0], index=["a", "b", "c"])
    reps = sensors.representative_sensors(stats, zero)
    assert reps == {
        "median_mean": "b",
        "highest_std": "b",
        "lowest_mean": "a",
        "highest_zero_pct": "c",
    }


# --- correlation ---------------------------------------------------------------


def test_pairwise_correlation_respects_min_overlap():
    rng = np.random.default_rng(1)
    base = rng.normal(size=50)
    masked = _frame(np.column_stack([base, 2 * base + 1, base]))
    masked.iloc[5:, 2] = np.nan  # only 5 overlapping rows for s2
    corr = correlation.pairwise_correlation(masked, min_overlap=10)
    assert corr.loc["s0", "s1"] == pytest.approx(1.0)
    assert np.isnan(corr.loc["s0", "s2"])


def test_deseasonalize_removes_shared_cycle():
    # Cycle constant within each (weekday, hour) cell, so the hourly profile captures it fully.
    smooth = _daily_sine(days=14)
    cycle = pd.Series(
        60 - 10 * np.cos(2 * np.pi * (smooth.index.hour - 8) / 24), index=smooth.index
    )
    rng = np.random.default_rng(2)
    a = cycle + rng.normal(0, 0.5, len(cycle))
    b = cycle + rng.normal(0, 0.5, len(cycle))
    masked = pd.DataFrame({"a": a, "b": b})
    ordinary = correlation.pairwise_correlation(masked, 100).loc["a", "b"]
    deseason = correlation.pairwise_correlation(correlation.deseasonalize(masked), 100).loc[
        "a", "b"
    ]
    assert ordinary > 0.9  # inflated by the shared daily cycle
    assert abs(deseason) < 0.1  # independent noise once the cycle is removed


def test_deseasonalize_keeps_nan():
    masked = _frame([[np.nan, 1.0], [2.0, 3.0]])
    assert np.isnan(correlation.deseasonalize(masked).iloc[0, 0])


def test_upper_triangle_and_cluster_order():
    corr = pd.DataFrame(
        [[1, 0.9, 0.1], [0.9, 1, 0.2], [0.1, 0.2, 1]],
        index=list("abc"),
        columns=list("abc"),
        dtype=float,
    )
    assert correlation.upper_triangle(corr).tolist() == [0.9, 0.1, 0.2]
    order = correlation.cluster_order(corr)
    assert sorted(order) == ["a", "b", "c"]
    assert abs(order.index("a") - order.index("b")) == 1  # most correlated pair adjacent


def test_repeated_value_runs_ignores_zero_and_short_runs():
    col_a = [50, 50, 50, 50, 10, 0, 0, 0, 0]  # 4x 50 (kept), 4x 0 (sentinel, ignored)
    col_b = [1, 2, 3, 3, 4, 5, 6, 7, 8]  # only a 2-step repeat
    raw = _frame(np.column_stack([col_a, col_b]))
    runs = missingness.repeated_value_runs(raw, min_steps=3)
    assert runs[["sensor_id", "n_steps", "value"]].to_dict("records") == [
        {"sensor_id": "s0", "n_steps": 4, "value": 50.0}
    ]
    assert missingness.repeated_value_runs(raw, min_steps=5).empty
