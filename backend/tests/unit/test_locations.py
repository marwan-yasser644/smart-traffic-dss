import pandas as pd
import pytest

from stcp.data.locations import LocationsError, load_sensor_locations

IDS = ["773869", "767541", "767542"]
GOOD = [
    ("773869", 34.15497, -118.31829),
    ("767541", 34.11621, -118.23799),
    ("767542", 34.11641, -118.23819),
]


def _write(tmp_path, rows, columns=("sensor_id", "latitude", "longitude"), with_index=True):
    df = pd.DataFrame(rows, columns=list(columns))
    if with_index:
        df.insert(0, "index", range(len(df)))
    path = tmp_path / "locs.csv"
    df.to_csv(path, index=False)
    return path


def test_loads_in_dataset_order(tmp_path):
    path = _write(tmp_path, list(reversed(GOOD)))
    df = load_sensor_locations(path, IDS)
    assert list(df.index) == IDS
    assert df.loc["773869", "latitude"] == pytest.approx(34.15497)
    assert df.loc["773869", "longitude"] == pytest.approx(-118.31829)


def test_ids_are_read_as_strings(tmp_path):
    path = _write(tmp_path, [("000123", 34.1, -118.3)])
    assert list(load_sensor_locations(path, ["000123"]).index) == ["000123"]


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_sensor_locations(tmp_path / "nope.csv", IDS)


def test_missing_and_extra_ids(tmp_path):
    with pytest.raises(LocationsError, match="1 missing"):
        load_sensor_locations(_write(tmp_path, GOOD[:2]), IDS)
    with pytest.raises(LocationsError, match="1 unexpected"):
        load_sensor_locations(_write(tmp_path, [*GOOD, ("999999", 34.1, -118.3)]), IDS)


def test_duplicate_ids(tmp_path):
    with pytest.raises(LocationsError, match="Duplicate"):
        load_sensor_locations(_write(tmp_path, [*GOOD, GOOD[0]]), IDS)


@pytest.mark.parametrize(
    "lat, lon, match",
    [
        (95.0, -118.3, "valid latitude"),
        (34.1, -190.0, "valid latitude"),
        (40.7, -74.0, "Los Angeles"),
        (34.1, 118.3, "Los Angeles"),
    ],
)
def test_out_of_range_coordinates(tmp_path, lat, lon, match):
    rows = [GOOD[0], GOOD[1], ("767542", lat, lon)]
    with pytest.raises(LocationsError, match=match):
        load_sensor_locations(_write(tmp_path, rows), IDS)


def test_missing_columns_and_non_numeric(tmp_path):
    path = _write(tmp_path, [(s, la) for s, la, _ in GOOD], columns=("sensor_id", "latitude"))
    with pytest.raises(LocationsError, match="Missing columns: longitude"):
        load_sensor_locations(path, IDS)
    rows = [GOOD[0], GOOD[1], ("767542", "north", -118.2)]
    with pytest.raises(LocationsError, match="Non-numeric"):
        load_sensor_locations(_write(tmp_path, rows), IDS)


def test_source_file_unchanged(tmp_path):
    path = _write(tmp_path, GOOD)
    before = path.read_bytes()
    load_sensor_locations(path, IDS)
    assert path.read_bytes() == before
