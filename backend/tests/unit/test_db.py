import sqlite3

import pytest

from stcp.db.repository import LogEntryNotFoundError, RecommendationLog


def _item(sid, severity="high"):
    return {
        "sensor_id": sid,
        "severity": severity,
        "recommendation": "text",
        "reasons": ["r1"],
        "rules": ["NOW_HEAVY"],
    }


def test_creates_db_and_schema(tmp_path):
    path = tmp_path / "sub" / "app.db"
    RecommendationLog(path)
    tables = (
        sqlite3.connect(path)
        .execute("SELECT name FROM sqlite_master WHERE type='table'")
        .fetchall()
    )
    assert ("recommendation_log",) in tables


def test_record_is_idempotent_per_demo_time(tmp_path):
    log = RecommendationLog(tmp_path / "app.db")
    first = log.record("2012-06-11 08:00:00", [_item("a"), _item("b")])
    second = log.record("2012-06-11 08:00:00", [_item("a"), _item("b")])
    assert first == second and len(first) == 2
    other = log.record("2012-06-11 08:05:00", [_item("a")])
    assert other["a"]["id"] != first["a"]["id"]
    assert len(log.list()) == 3


def test_status_transitions_and_note(tmp_path):
    log = RecommendationLog(tmp_path / "app.db")
    rid = log.record("t", [_item("a")])["a"]["id"]
    entry = log.set_status(rid, "acknowledged", "on it")
    assert entry["status"] == "acknowledged" and entry["operator_note"] == "on it"
    assert entry["why"] == {"reasons": ["r1"], "rules": ["NOW_HEAVY"]}
    entry = log.set_status(rid, "dismissed")  # note kept when none given
    assert entry["status"] == "dismissed" and entry["operator_note"] == "on it"
    assert log.record("t", [_item("a")])["a"]["status"] == "dismissed"


def test_invalid_status_and_unknown_id(tmp_path):
    log = RecommendationLog(tmp_path / "app.db")
    with pytest.raises(ValueError):
        log.set_status(1, "done")
    with pytest.raises(LogEntryNotFoundError):
        log.set_status(42, "acknowledged")


def test_list_filters_by_status_and_persists(tmp_path):
    path = tmp_path / "app.db"
    log = RecommendationLog(path)
    ids = log.record("t", [_item("a"), _item("b")])
    log.set_status(ids["b"]["id"], "acknowledged")
    reopened = RecommendationLog(path)
    acked = reopened.list(status="acknowledged")
    assert [e["sensor_id"] for e in acked] == ["b"]
    assert len(reopened.list(limit=1)) == 1
