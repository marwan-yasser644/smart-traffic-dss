"""Read-only FastAPI backend for the STCP-DSS demo.

Run with ``python backend/scripts/serve.py``. Interactive docs at ``/docs``.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from stcp.api import schemas
from stcp.api.store import HORIZONS, DemoStore, DemoTimeError, UnknownSensorError
from stcp.config import get_settings
from stcp.db.repository import LogEntryNotFoundError, RecommendationLog
from stcp.decision.engine import SEVERITIES
from stcp.models.thresholds import CLASS_NAMES

AT_HELP = "Demo time on the 5-minute grid, e.g. 2012-06-11 08:00:00 (default from config)."
REPLAY_NOTE = (
    "Historical replay of a test day; not live data. Timestamps have no timezone "
    "(timezone unknown)."
)


def _manifest_locations_sha(manifest: Path) -> str | None:
    try:
        return json.loads(manifest.read_text(encoding="utf-8"))["sensor_locations"]["sha256"]
    except (OSError, KeyError, json.JSONDecodeError):
        return None


def create_app(store: DemoStore | None = None, log: RecommendationLog | None = None) -> FastAPI:
    """Build the app. Artifacts are loaded here, once, before serving any request."""
    settings = get_settings()
    if store is None:
        store = DemoStore.load(
            settings.paths.reports,
            settings.paths.models,
            settings.decision,
            settings.api.demo_time,
            locations_path=settings.paths.raw_data / settings.dataset.locations_filename,
            locations_sha256=_manifest_locations_sha(settings.paths.raw_data / "manifest.json"),
        )
    app = FastAPI(
        title="STCP-DSS API",
        version="0.1.0",
        description="Read-only traffic analytics and decision support (historical replay).",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    if log is None:
        log = RecommendationLog(settings.paths.database)  # created automatically if missing
    app.state.store = store
    app.state.log = log
    figures_dir = settings.paths.reports / "figures"
    if figures_dir.is_dir():
        app.mount("/figures", StaticFiles(directory=figures_dir), name="figures")
    s = store
    rule = s.metrics["classification"]["rule"]

    def cursor(at: str | None) -> int:
        try:
            return s.resolve_time(at)
        except DemoTimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def sensor(sensor_id: str) -> int:
        try:
            return s.sensor_pos(sensor_id)
        except UnknownSensorError as exc:
            raise HTTPException(status_code=404, detail=f"Unknown sensor '{sensor_id}'") from exc

    def thresholds(j: int) -> schemas.Thresholds:
        m = s.sensors[j]
        return schemas.Thresholds(
            free_flow_speed_mph=m["free_flow_speed_mph"],
            free_flow_min_mph=m["free_flow_min_mph"],
            moderate_min_mph=m["moderate_min_mph"],
            rule=rule,
        )

    @app.get("/health", response_model=schemas.Health)
    def health() -> schemas.Health:
        lo, hi = s.time_range
        git = s.metrics.get("provenance", {}).get("source_git", {})
        return schemas.Health(
            status="ok",
            mode="historical replay (read-only)",
            demo_day=str(s.times[0].date()),
            default_demo_time=str(s.times[s.resolve_time(None)]),
            demo_time_range=[str(lo), str(hi)],
            step_minutes=5,
            n_sensors=len(s.sensors),
            models_available=s.models_available,
            artifacts_git_commit=git.get("commit"),
            artifacts_git_dirty=git.get("dirty"),
            locations_available=s.locations is not None,
            locations_status=s.locations_status,
        )

    @app.get("/sensors", response_model=schemas.SensorsResponse)
    def sensors(at: str | None = Query(None, description=AT_HELP)) -> schemas.SensorsResponse:
        i = cursor(at)
        items = [s.summary(j, i) for j in range(len(s.sensors))]
        return schemas.SensorsResponse(timestamp=str(s.times[i]), count=len(items), sensors=items)

    @app.get("/sensors/{sensor_id}", response_model=schemas.SensorDetail)
    def sensor_detail(
        sensor_id: str, at: str | None = Query(None, description=AT_HELP)
    ) -> schemas.SensorDetail:
        j, i = sensor(sensor_id), cursor(at)
        return schemas.SensorDetail(
            **s.summary(j, i),
            timestamp=str(s.times[i]),
            train_mean_speed_mph=s.sensors[j]["train_mean_speed_mph"],
            thresholds=thresholds(j),
            forecasts=s.forecasts(j, i),
            recommendation=asdict(s.recommendation(j, i)),
        )

    @app.get("/forecast/{sensor_id}", response_model=schemas.ForecastResponse)
    def forecast(
        sensor_id: str, at: str | None = Query(None, description=AT_HELP)
    ) -> schemas.ForecastResponse:
        j, i = sensor(sensor_id), cursor(at)
        return schemas.ForecastResponse(
            sensor_id=sensor_id,
            timestamp=str(s.times[i]),
            forecasts=s.forecasts(j, i),
            series=s.series(j, i),
            test_mae_mph={
                str(h): s.metrics["forecasting"][str(h)]["model"]["mae"] for h in HORIZONS
            },
            note="Intervals: 10th-90th percentile of validation residuals. " + REPLAY_NOTE,
        )

    @app.get("/classification/{sensor_id}", response_model=schemas.ClassificationResponse)
    def classification(
        sensor_id: str, at: str | None = Query(None, description=AT_HELP)
    ) -> schemas.ClassificationResponse:
        j, i = sensor(sensor_id), cursor(at)
        summ = s.summary(j, i)
        c = s.metrics["classification"]
        return schemas.ClassificationResponse(
            sensor_id=sensor_id,
            timestamp=str(s.times[i]),
            current_speed_mph=summ["current_speed_mph"],
            current_class=summ["current_class"],
            thresholds=thresholds(j),
            forecast_classes=[
                {
                    "horizon_min": f["horizon_min"],
                    "forecast_speed_mph": f["speed_mph"],
                    "forecast_class": f["forecast_class"],
                }
                for f in s.forecasts(j, i)
            ],
            classifier_test_metrics={
                "selected_candidate": c["selected_candidate"],
                "random_forest": {k: c["random_forest"][k] for k in ("accuracy", "macro_f1")},
                "persistence_baseline": {
                    k: c["persistence_baseline"][k] for k in ("accuracy", "macro_f1")
                },
            },
            note="Forecast classes apply the sensor's train-derived thresholds to the speed "
            "forecasts. " + REPLAY_NOTE,
        )

    @app.get("/clusters", response_model=schemas.ClustersResponse)
    def clusters() -> schemas.ClustersResponse:
        cl = s.metrics["clustering"]
        return schemas.ClustersResponse(
            k=s.clusters["k"],
            silhouette_by_k=cl["silhouette_by_k"],
            clusters=s.clusters["clusters"],
            membership={m["sensor_id"]: m["cluster"] for m in s.sensors},
            note="K-Means on train-partition hourly profiles; hours are timestamp hours "
            "(timezone unknown).",
        )

    @app.get("/overview", response_model=schemas.OverviewResponse)
    def overview(at: str | None = Query(None, description=AT_HELP)) -> schemas.OverviewResponse:
        i = cursor(at)
        summaries = [s.summary(j, i) for j in range(len(s.sensors))]
        speeds = [x["current_speed_mph"] for x in summaries if x["current_speed_mph"] is not None]
        counts = Counter(x["current_class"] or "No reading" for x in summaries)
        sev = Counter(s.recommendation(j, i).severity for j in range(len(s.sensors)))
        ranked = sorted(
            (
                {**x, "speed_ratio": round(x["current_speed_mph"] / x["free_flow_speed_mph"], 3)}
                for x in summaries
                if x["current_speed_mph"] is not None and not x["excluded_low_quality"]
            ),
            key=lambda x: (x["speed_ratio"], x["sensor_id"]),
        )
        return schemas.OverviewResponse(
            timestamp=str(s.times[i]),
            n_sensors=len(summaries),
            sensors_with_reading=len(speeds),
            network_mean_speed_mph=round(sum(speeds) / len(speeds), 3) if speeds else None,
            class_counts={name: counts.get(name, 0) for name in (*CLASS_NAMES, "No reading")},
            severity_counts={name: sev.get(name, 0) for name in SEVERITIES},
            worst_sensors=ranked[:10],
            note="Worst sensors: lowest current speed / free-flow speed, excluding "
            "low-quality sensors. " + REPLAY_NOTE,
        )

    @app.get("/recommendations", response_model=schemas.RecommendationsResponse)
    def recommendations(
        at: str | None = Query(None, description=AT_HELP),
        severity: schemas.Severity | None = Query(None, description="Filter by severity."),
    ) -> schemas.RecommendationsResponse:
        i = cursor(at)
        recs = []
        for j in range(len(s.sensors)):
            r = s.recommendation(j, i)
            if severity and r.severity != severity:
                continue
            summ = s.summary(j, i)
            cur, ffs = summ["current_speed_mph"], summ["free_flow_speed_mph"]
            ratio = round(cur / ffs, 3) if cur is not None and ffs else None
            recs.append({**asdict(r), "speed_ratio": ratio})
        # Severity (highest first), then lowest speed ratio; sensors without a reading last.
        recs.sort(
            key=lambda r: (
                -SEVERITIES.index(r["severity"]),
                r["speed_ratio"] is None,
                r["speed_ratio"] if r["speed_ratio"] is not None else 0.0,
                r["sensor_id"],
            )
        )
        logged = log.record(str(s.times[i]), recs)
        for r in recs:
            entry = logged[r["sensor_id"]]
            r.update(
                log_id=entry["id"], status=entry["status"], operator_note=entry["operator_note"]
            )
        return schemas.RecommendationsResponse(
            timestamp=str(s.times[i]), count=len(recs), items=recs
        )

    @app.get("/recommendations/log", response_model=schemas.LogResponse)
    def recommendation_log(
        status: schemas.LogStatus | None = Query(None, description="Filter by status."),
        limit: int = Query(200, ge=1, le=1000),
    ) -> schemas.LogResponse:
        items = log.list(status=status, limit=limit)
        return schemas.LogResponse(count=len(items), items=items)

    def _set_status(entry_id: int, status: str, note: str | None) -> schemas.LogEntry:
        try:
            return schemas.LogEntry(**log.set_status(entry_id, status, note))
        except LogEntryNotFoundError as exc:
            raise HTTPException(
                status_code=404, detail=f"Unknown recommendation log id {entry_id}"
            ) from exc

    @app.post("/recommendations/{entry_id}/ack", response_model=schemas.LogEntry)
    def acknowledge(
        entry_id: int, body: schemas.ActionBody | None = Body(None)
    ) -> schemas.LogEntry:
        return _set_status(entry_id, "acknowledged", body.note if body else None)

    @app.post("/recommendations/{entry_id}/dismiss", response_model=schemas.LogEntry)
    def dismiss(entry_id: int, body: schemas.ActionBody | None = Body(None)) -> schemas.LogEntry:
        return _set_status(entry_id, "dismissed", body.note if body else None)

    @app.get("/eda/summary", response_model=schemas.JsonDocument)
    def eda_summary() -> schemas.JsonDocument:
        if s.eda_summary is None:
            raise HTTPException(status_code=503, detail="EDA summary has not been generated")
        return schemas.JsonDocument(source="reports/eda/summary.json", data=s.eda_summary)

    @app.get("/models/metrics", response_model=schemas.JsonDocument)
    def model_metrics() -> schemas.JsonDocument:
        return schemas.JsonDocument(source="reports/models/metrics.json", data=s.metrics)

    return app
