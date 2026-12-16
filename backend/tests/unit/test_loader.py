import h5py
import numpy as np
import pandas as pd
import pytest

from stcp.data.loader import DatasetFormatError, load_metr_la
from tests.conftest import SENSORS, START, default_timestamps, default_values


def test_loads_expected_frame(h5_factory):
    values = default_values()
    df = load_metr_la(h5_factory(values=values))
    assert df.shape == (6, 3)
    assert list(df.columns) == SENSORS
    assert df.columns.name == "sensor_id"
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.name == "timestamp"
    assert df.index[0] == START
    assert df.index[-1] == START + pd.Timedelta(minutes=25)
    assert df.index.tz is None
    np.testing.assert_array_equal(df.to_numpy(), values)


def test_zero_values_preserved(h5_factory):
    df = load_metr_la(h5_factory())
    assert df.iloc[1, 0] == 0.0
    assert not df.isna().any().any()


def test_source_file_unchanged(h5_factory):
    path = h5_factory()
    before = path.read_bytes()
    load_metr_la(path)
    assert path.read_bytes() == before


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_metr_la(tmp_path / "absent.h5")


def test_not_hdf5(tmp_path):
    path = tmp_path / "fake.h5"
    path.write_text("not hdf5", encoding="utf-8")
    with pytest.raises(DatasetFormatError, match="Not a valid HDF5"):
        load_metr_la(path)


def test_missing_group(tmp_path):
    path = tmp_path / "nogroup.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("other", data=[1])
    with pytest.raises(DatasetFormatError, match="Missing group /df"):
        load_metr_la(path)


@pytest.mark.parametrize("key", ["axis0", "axis1", "block0_items", "block0_values"])
def test_missing_dataset_key(h5_factory, key):
    with pytest.raises(DatasetFormatError, match=key):
        load_metr_la(h5_factory(skip=(key,)))


def test_unsupported_pandas_type(h5_factory):
    with pytest.raises(DatasetFormatError, match="pandas_type"):
        load_metr_la(h5_factory(pandas_type="series"))


def test_values_rows_mismatch(h5_factory):
    with pytest.raises(DatasetFormatError, match="does not match axes"):
        load_metr_la(h5_factory(values=default_values(5, 3)))


def test_values_columns_mismatch(h5_factory):
    with pytest.raises(DatasetFormatError, match="does not match axes"):
        load_metr_la(h5_factory(values=default_values(6, 2)))


def test_items_differ_from_columns(h5_factory):
    with pytest.raises(DatasetFormatError, match="block0_items"):
        load_metr_la(h5_factory(items=["111111", "222222", "333333"]))


def test_non_int64_timestamps(h5_factory):
    with pytest.raises(DatasetFormatError, match="int64"):
        load_metr_la(h5_factory(timestamps=default_timestamps().astype(np.float64)))


def test_non_float_values(h5_factory):
    with pytest.raises(DatasetFormatError, match="floating point"):
        load_metr_la(h5_factory(values=np.ones((6, 3), dtype=np.int64)))


def test_non_ascii_sensor_ids(tmp_path, h5_factory):
    path = h5_factory()
    with h5py.File(path, "a") as f:
        del f["df/axis0"], f["df/block0_items"]
        bad = np.array([b"\xff\xfe12", b"000001", b"000002"], dtype="S6")
        f["df"].create_dataset("axis0", data=bad)
        f["df"].create_dataset("block0_items", data=bad)
    with pytest.raises(DatasetFormatError, match="non-ASCII"):
        load_metr_la(path)


def test_duplicate_ids_and_timestamps_are_loaded_not_hidden(h5_factory):
    # Structural loading succeeds; detection is the validator's job (tested there).
    ts = default_timestamps()
    ts[3] = ts[2]
    df = load_metr_la(h5_factory(sensors=["1", "1", "2"], timestamps=ts))
    assert df.columns.duplicated().any()
    assert df.index.duplicated().any()
