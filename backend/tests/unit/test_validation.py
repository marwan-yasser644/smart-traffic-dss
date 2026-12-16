import numpy as np
import pandas as pd
import pytest

from stcp.data.loader import load_metr_la
from stcp.data.validation import format_report, validate_speed_frame
from tests.conftest import default_timestamps, default_values


def _frame(values=None, timestamps=None, columns=("a", "b", "c")) -> pd.DataFrame:
    timestamps = default_timestamps() if timestamps is None else timestamps
    values = default_values(len(timestamps), len(columns)) if values is None else values
    return pd.DataFrame(values, index=pd.to_datetime(timestamps, unit="ns"), columns=columns)


def _codes(report) -> set[str]:
    return {i.code for i in report.issues}


def test_clean_frame_passes(h5_factory):
    report = validate_speed_frame(load_metr_la(h5_factory()))
    assert report.passed
    assert report.n_rows == 6 and report.n_columns == 3
    assert report.step_counts == {pd.Timedelta(minutes=5): 5}
    assert report.raw_zero_count == 1
    assert report.raw_zero_pct == pytest.approx(100 / 18)
    assert report.all_zero_rows == 0
    assert report.start == pd.Timestamp("2012-03-01 00:00")
    assert report.end == pd.Timestamp("2012-03-01 00:25")


def test_validation_does_not_modify_frame():
    df = _frame()
    before = df.copy()
    validate_speed_frame(df)
    pd.testing.assert_frame_equal(df, before)


def test_zero_stats_are_raw_not_masked():
    values = default_values()
    values[:, 1] = 0.0
    report = validate_speed_frame(_frame(values))
    assert report.raw_zero_count == 6 + 1
    assert report.zero_pct_per_sensor["b"] == 100.0
    assert report.nan_count == 0  # zeros were not converted to NaN


def test_all_zero_rows_detected():
    values = default_values()
    values[2, :] = 0.0
    values[4, :] = 0.0
    report = validate_speed_frame(_frame(values))
    assert report.all_zero_rows == 2
    assert "all_zero_rows" in _codes(report)
    assert report.passed  # a quality warning, not an integrity failure


def test_duplicate_timestamps_fail():
    ts = default_timestamps()
    ts[3] = ts[2]
    report = validate_speed_frame(_frame(timestamps=ts))
    assert report.duplicate_timestamps == 1
    assert not report.passed


def test_non_monotonic_timestamps_fail():
    ts = default_timestamps()
    ts[[2, 3]] = ts[[3, 2]]
    report = validate_speed_frame(_frame(timestamps=ts))
    assert not report.is_monotonic
    assert "non_monotonic" in _codes(report)
    assert not report.passed


def test_duplicate_sensor_ids_fail():
    report = validate_speed_frame(_frame(columns=("a", "a", "b")))
    assert report.duplicate_sensor_ids == ["a"]
    assert not report.passed


def test_timestamp_gap_is_warning():
    ts = np.delete(default_timestamps(7), 3)
    report = validate_speed_frame(_frame(timestamps=ts))
    assert report.n_gaps == 1
    assert "timestamp_gaps" in _codes(report)
    assert report.passed


def test_nan_is_warning():
    values = default_values()
    values[0, 0] = np.nan
    report = validate_speed_frame(_frame(values))
    assert report.nan_count == 1
    assert "nan_values" in _codes(report)
    assert report.passed


def test_inf_fails():
    values = default_values()
    values[0, 0] = np.inf
    report = validate_speed_frame(_frame(values))
    assert report.inf_count == 1
    assert not report.passed


def test_negative_fails():
    values = default_values()
    values[0, 2] = -3.0
    report = validate_speed_frame(_frame(values))
    assert report.negative_count == 1
    assert not report.passed


def test_hard_cap_observed():
    values = default_values()
    values[:, 0] = 70.0
    report = validate_speed_frame(_frame(values))
    assert report.possible_cap == 70.0
    assert report.count_at_max == 6
    assert report.nonzero_max == 70.0
    assert "possible_hard_cap" in _codes(report)


def test_empty_frame_fails():
    report = validate_speed_frame(_frame(values=np.empty((0, 3)), timestamps=np.array([], "i8")))
    assert not report.passed
    assert report.start is None


def test_zero_pct_per_month():
    ts = pd.to_datetime(["2012-05-31 23:55", "2012-06-01 00:00"]).as_unit("ns").asi8
    values = np.array([[10.0, 20.0], [0.0, 0.0]])
    report = validate_speed_frame(_frame(values, ts, columns=("a", "b")))
    assert report.zero_pct_per_month.tolist() == [0.0, 100.0]


def test_format_report_mentions_result():
    text = format_report(validate_speed_frame(_frame()))
    assert "RESULT: PASS" in text
    assert "[not masked]" in text


def test_step_detection_independent_of_index_unit():
    df = _frame()
    df.index = df.index.as_unit("us")
    report = validate_speed_frame(df)
    assert report.step_counts == {pd.Timedelta(minutes=5): 5}
    assert report.n_gaps == 0
