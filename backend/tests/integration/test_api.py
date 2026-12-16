"""API tests with FastAPI TestClient on small synthetic artifacts (no real data needed)."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from stcp.api.main import create_app
from stcp.api.store import DemoStore
from stcp.config import DecisionConfig
from stcp.db.repository import RecommendationLog

N_STEPS = 20  # 100 minutes; cursor range = first 8 steps (60-min lead needed)
START = pd.Timestamp("2012-06-11 00:00")
RULE = "FFS = P85 of TRAIN speeds per sensor; ..."


def _sensor(sid, excluded=False, cluster=0):
    return {
        "sensor_id": sid,
        "cluster": cluster,
        "excluded_low_quality": excluded,
        "free_flow_speed_mph": 60.0,
        "free_flow_min_mph": 45.0,
        "moderate_min_mph": 30.0,
        "train_mean_speed_mph": 55.0,
    }


@pytest.fixture
def artifacts(tmp_path):
    reports, models = tmp_path / "reports", tmp_path / "models"
    demo = reports / "models" / "demo"
    demo.mkdir(parents=True)
    models.mkdir()
    sensors = [_sensor("100"), _sensor("200", excluded=True, cluster=1), _sensor("300")]
    (demo / "sensors.json").write_text(json.dumps(sensors))
    profile = [60.0] * 24
    (demo / "clusters.json").write_text(
        json.dumps(
            {
                "k": 2,
                "clusters": [
                    {
                        "cluster": c,
                        "n_sensors": n,
                        "mean_speed_mph": 60.0,
                        "min_hour": 8,
                        "min_hour_speed_mph": 50.0,
                        "max_minus_min_mph": 10.0,
                        "hourly_profile_mph": profile,
                    }
                    for c, n in ((0, 2), (1, 1))
                ],
            }
        )
    )
    times = pd.date_range(START, periods=N_STEPS, freq="5min")
    rows = []
    for k, ts in enumerate(times):
        # 100: heavy now, recovering later; 200: missing; 300: free flow, worsening
        rows.append((ts, "100", 20.0, 20.0, 25.0 + k, 50.0))
        rows.append((ts, "200", np.nan, 50.0, 50.0, 50.0))
        rows.append((ts, "300", 60.0 - 2 * k, 55.0 - 2 * k, 50.0 - 2 * k, 45.0 - 2 * k))
    pd.DataFrame(
        rows, columns=["target_timestamp", "sensor_id", "actual", "pred_15", "pred_30", "pred_60"]
    ).to_csv(demo / "test_day.csv", index=False)
    metrics = {
        "provenance": {"source_git": {"commit": "abc", "dirty": False}},
        "forecasting": {
            str(h): {"interval_p10_p90_residual_mph": [-2.0, 2.0], "model": {"mae": 3.0}}
            for h in (15, 30, 60)
        },
        "classification": {
            "rule": RULE,
            "selected_candidate": "unweighted",
            "random_forest": {"accuracy": 0.93, "macro_f1": 0.74},
            "persistence_baseline": {"accuracy": 0.92, "macro_f1": 0.73},
        },
        "clustering": {"silhouette_by_k": {"2": 0.5, "3": 0.4}},
    }
    (reports / "models" / "metrics.json").write_text(json.dumps(metrics))
    (reports / "eda").mkdir()
    (reports / "eda" / "summary.json").write_text(json.dumps({"provenance": {"x": 1}}))
    return reports, models


@pytest.fixture
def client(artifacts):
    reports, models = artifacts
    store = DemoStore.load(reports, models, DecisionConfig(), "2012-06-11 00:10:00")
    return TestClient(create_app(store, RecommendationLog(reports.parent / "app.db")))


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["default_demo_time"] == "2012-06-11 00:10:00"
    assert body["demo_time_range"] == ["2012-06-11 00:00:00", "2012-06-11 00:35:00"]
    assert body["n_sensors"] == 3
    assert body["models_available"]["forecast_15min"] is False  # no model files in tmp
    assert body["artifacts_git_commit"] == "abc"


def test_sensors_list_and_missing_reading(client):
    body = client.get("/sensors").json()
    assert body["count"] == 3 and body["timestamp"] == "2012-06-11 00:10:00"
    by_id = {x["sensor_id"]: x for x in body["sensors"]}
    assert by_id["100"]["current_class"] == "Heavy Congestion"
    assert by_id["200"]["current_speed_mph"] is None and by_id["200"]["current_class"] is None
    assert by_id["300"]["current_speed_mph"] == 56.0  # 60 - 2*2 at step 2


def test_sensor_detail(client):
    body = client.get("/sensors/300", params={"at": "2012-06-11 00:00:00"}).json()
    assert body["current_speed_mph"] == 60.0
    assert [f["horizon_min"] for f in body["forecasts"]] == [15, 30, 60]
    f15 = body["forecasts"][0]
    assert f15["target_timestamp"] == "2012-06-11 00:15:00"
    assert f15["speed_mph"] == 49.0  # pred_15 at target row 3: 55 - 6
    assert (f15["interval_low_mph"], f15["interval_high_mph"]) == (47.0, 51.0)
    assert body["thresholds"]["free_flow_min_mph"] == 45.0
    assert body["recommendation"]["severity"] in ("low", "medium", "high", "critical", "info")


def test_unknown_sensor_404(client):
    for path in ("/sensors/999", "/forecast/999", "/classification/999"):
        r = client.get(path)
        assert r.status_code == 404
        assert r.json()["detail"] == "Unknown sensor '999'"


@pytest.mark.parametrize("at", ["2012-06-11 00:40:00", "2012-06-11 00:07:00", "not-a-date"])
def test_bad_demo_time_400(client, at):
    r = client.get("/overview", params={"at": at})
    assert r.status_code == 400


def test_forecast_series_never_shows_future_actuals(client):
    body = client.get("/forecast/100", params={"at": "2012-06-11 00:10:00"}).json()
    series = body["series"]
    cursor = "2012-06-11 00:10:00"
    assert all(p["actual_mph"] is None for p in series if p["timestamp"] > cursor)
    assert all(p["actual_mph"] is not None for p in series if p["timestamp"] <= cursor)
    assert series[-1]["timestamp"] == "2012-06-11 01:10:00"  # cursor + 60 min
    assert series[-1]["pred_15_mph"] is None and series[-1]["pred_60_mph"] is not None
    assert body["test_mae_mph"] == {"15": 3.0, "30": 3.0, "60": 3.0}


def test_classification(client):
    body = client.get("/classification/100").json()
    assert body["current_class"] == "Heavy Congestion"
    assert [c["forecast_class"] for c in body["forecast_classes"]] == [
        "Heavy Congestion",
        "Moderate Traffic",
        "Free Flow",
    ]
    assert body["classifier_test_metrics"]["selected_candidate"] == "unweighted"


def test_clusters(client):
    body = client.get("/clusters").json()
    assert body["k"] == 2 and len(body["clusters"]) == 2
    assert body["membership"] == {"100": 0, "200": 1, "300": 0}


def test_overview(client):
    body = client.get("/overview", params={"at": "2012-06-11 00:00:00"}).json()
    assert body["n_sensors"] == 3 and body["sensors_with_reading"] == 2
    assert body["class_counts"] == {
        "Free Flow": 1,
        "Moderate Traffic": 0,
        "Heavy Congestion": 1,
        "No reading": 1,
    }
    assert sum(body["severity_counts"].values()) == 3
    assert [w["sensor_id"] for w in body["worst_sensors"]] == ["100", "300"]  # 200 excluded
    assert body["network_mean_speed_mph"] == 40.0


def test_recommendations_sorted_and_filtered(client):
    body = client.get("/recommendations", params={"at": "2012-06-11 00:00:00"}).json()
    sev = [r["severity"] for r in body["items"]]
    order = ["info", "low", "medium", "high", "critical"]
    assert sev == sorted(sev, key=order.index, reverse=True)
    rec_100 = next(r for r in body["items"] if r["sensor_id"] == "100")
    assert "RECOVERY" in rec_100["rules"] and rec_100["reasons"]
    only = client.get("/recommendations", params={"severity": sev[0]}).json()
    assert only["count"] >= 1 and {r["severity"] for r in only["items"]} == {sev[0]}
    assert client.get("/recommendations", params={"severity": "bogus"}).status_code == 422


def test_eda_and_model_metrics(client):
    assert client.get("/eda/summary").json()["data"] == {"provenance": {"x": 1}}
    assert client.get("/models/metrics").json()["data"]["clustering"]["silhouette_by_k"]["2"]


def test_eda_missing_503(artifacts):
    reports, models = artifacts
    (reports / "eda" / "summary.json").unlink()
    store = DemoStore.load(reports, models, DecisionConfig(), "2012-06-11 00:10:00")
    log = RecommendationLog(reports.parent / "app.db")
    assert TestClient(create_app(store, log)).get("/eda/summary").status_code == 503


def test_bad_default_time_fails_at_startup(artifacts):
    reports, models = artifacts
    with pytest.raises(ValueError):
        DemoStore.load(reports, models, DecisionConfig(), "2030-01-01 00:00:00")


def test_cors_allows_frontend_origin(client):
    r = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_responses_are_deterministic(client):
    a = client.get("/recommendations").json()
    b = client.get("/recommendations").json()
    assert a == b


def test_recommendations_sorted_by_severity_then_speed_ratio(client):
    items = client.get("/recommendations", params={"at": "2012-06-11 00:00:00"}).json()["items"]
    order = ["info", "low", "medium", "high", "critical"]
    keys = [
        (-order.index(r["severity"]), r["speed_ratio"] is None, r["speed_ratio"] or 0.0)
        for r in items
    ]
    assert keys == sorted(keys)
    by_id = {r["sensor_id"]: r for r in items}
    assert by_id["100"]["speed_ratio"] == round(20.0 / 60.0, 3)
    assert by_id["200"]["speed_ratio"] is None  # no current reading


def test_recommendations_carry_log_ids_and_ack_persists(artifacts, client):
    items = client.get("/recommendations").json()["items"]
    assert all(r["log_id"] and r["status"] == "new" for r in items)
    target = items[0]
    r = client.post(f"/recommendations/{target['log_id']}/ack", json={"note": "checked"})
    assert r.status_code == 200
    assert r.json()["status"] == "acknowledged" and r.json()["operator_note"] == "checked"
    # Same demo time again: status is preserved, no duplicate rows.
    again = {x["sensor_id"]: x for x in client.get("/recommendations").json()["items"]}
    assert again[target["sensor_id"]]["status"] == "acknowledged"
    assert again[target["sensor_id"]]["log_id"] == target["log_id"]
    # A new app instance on the same DB file (API restart) still sees the action.
    reports, models = artifacts
    store = DemoStore.load(reports, models, DecisionConfig(), "2012-06-11 00:10:00")
    restarted = TestClient(create_app(store, RecommendationLog(reports.parent / "app.db")))
    log = restarted.get("/recommendations/log", params={"status": "acknowledged"}).json()
    assert log["count"] == 1 and log["items"][0]["id"] == target["log_id"]
    assert log["items"][0]["why"]["rules"] == target["rules"]


def test_dismiss_without_body_and_unknown_id(client):
    rid = client.get("/recommendations").json()["items"][0]["log_id"]
    assert client.post(f"/recommendations/{rid}/dismiss").json()["status"] == "dismissed"
    assert client.post("/recommendations/99999/ack").status_code == 404
    assert client.get("/recommendations/log", params={"status": "bogus"}).status_code == 422


def test_figures_are_served_read_only(client):
    # The real reports/figures directory is mounted when present.
    r = client.get("/figures/eda/03_hourly_profile.png")
    assert r.status_code in (200, 404)
    if r.status_code == 200:
        assert r.content[:4] == bytes([0x89]) + b"PNG"


# --- sensor locations -------------------------------------------------------------------

LOC_ROWS = "\n".join(
    [
        "index,sensor_id,latitude,longitude",
        "0,100,34.10,-118.30",
        "1,200,34.11,-118.31",
        "2,300,34.12,-118.32",
        "",
    ]
)


def _client_with_locations(artifacts, content, sha=None):
    import hashlib

    reports, models = artifacts
    path = reports.parent / "locs.csv"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    expected = (
        sha
        if sha is not None
        else hashlib.sha256(path.read_bytes()).hexdigest()
        if content
        else None
    )
    store = DemoStore.load(
        reports,
        models,
        DecisionConfig(),
        "2012-06-11 00:10:00",
        locations_path=path,
        locations_sha256=expected,
    )
    return TestClient(create_app(store, RecommendationLog(reports.parent / "app.db")))


def test_sensors_include_official_coordinates(artifacts):
    c = _client_with_locations(artifacts, LOC_ROWS)
    health = c.get("/health").json()
    assert health["locations_available"] is True and health["locations_status"].startswith("ok")
    by_id = {s["sensor_id"]: s for s in c.get("/sensors").json()["sensors"]}
    assert (by_id["100"]["latitude"], by_id["100"]["longitude"]) == (34.10, -118.30)
    assert c.get("/sensors/300").json()["latitude"] == 34.12


def test_missing_locations_file_gives_null_coordinates(artifacts):
    c = _client_with_locations(artifacts, None)
    health = c.get("/health").json()
    assert health["locations_available"] is False and "not found" in health["locations_status"]
    assert all(s["latitude"] is None for s in c.get("/sensors").json()["sensors"])


def test_checksum_mismatch_is_not_used(artifacts):
    c = _client_with_locations(artifacts, LOC_ROWS, sha="0" * 64)
    assert "checksum" in c.get("/health").json()["locations_status"]
    assert c.get("/sensors").json()["sensors"][0]["longitude"] is None


def test_invalid_locations_are_not_used(artifacts):
    bad = LOC_ROWS.replace("2,300,34.12,-118.32", "2,300,40.71,-74.00")  # New York
    c = _client_with_locations(artifacts, bad)
    assert "validation failed" in c.get("/health").json()["locations_status"]
    assert c.get("/sensors").json()["sensors"][2]["latitude"] is None
