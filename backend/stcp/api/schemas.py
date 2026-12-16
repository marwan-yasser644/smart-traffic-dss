"""Pydantic response models (the API's typed contract with the frontend)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Severity = Literal["info", "low", "medium", "high", "critical"]


class Health(BaseModel):
    status: Literal["ok"]
    mode: str
    demo_day: str
    default_demo_time: str
    demo_time_range: list[str]
    step_minutes: int
    n_sensors: int
    models_available: dict[str, bool]
    artifacts_git_commit: str | None
    artifacts_git_dirty: bool | None
    locations_available: bool = False
    locations_status: str = "not configured"


class SensorSummary(BaseModel):
    sensor_id: str
    cluster: int | None
    excluded_low_quality: bool
    current_speed_mph: float | None
    current_class: str | None
    free_flow_speed_mph: float | None
    latitude: float | None = None  # official locations file only; null if unavailable
    longitude: float | None = None


class SensorsResponse(BaseModel):
    timestamp: str
    count: int
    sensors: list[SensorSummary]


class ForecastPoint(BaseModel):
    horizon_min: int
    target_timestamp: str
    speed_mph: float | None
    interval_low_mph: float | None
    interval_high_mph: float | None
    forecast_class: str | None


class RecommendationOut(BaseModel):
    sensor_id: str
    timestamp: str
    severity: Severity
    confidence: Literal["normal", "low"]
    recommendation: str
    reasons: list[str]
    rules: list[str]
    current_class: str | None
    speed_ratio: float | None = None  # current speed / free-flow speed
    log_id: int | None = None
    status: str | None = None
    operator_note: str | None = None


class Thresholds(BaseModel):
    free_flow_speed_mph: float
    free_flow_min_mph: float
    moderate_min_mph: float
    rule: str


class SensorDetail(SensorSummary):
    timestamp: str
    train_mean_speed_mph: float | None
    thresholds: Thresholds
    forecasts: list[ForecastPoint]
    recommendation: RecommendationOut


class SeriesPoint(BaseModel):
    timestamp: str
    actual_mph: float | None
    pred_15_mph: float | None
    pred_30_mph: float | None
    pred_60_mph: float | None


class ForecastResponse(BaseModel):
    sensor_id: str
    timestamp: str
    forecasts: list[ForecastPoint]
    series: list[SeriesPoint]
    test_mae_mph: dict[str, float]
    note: str


class HorizonClass(BaseModel):
    horizon_min: int
    forecast_speed_mph: float | None
    forecast_class: str | None


class ClassificationResponse(BaseModel):
    sensor_id: str
    timestamp: str
    current_speed_mph: float | None
    current_class: str | None
    thresholds: Thresholds
    forecast_classes: list[HorizonClass]
    classifier_test_metrics: dict[str, Any]
    note: str


class ClusterOut(BaseModel):
    cluster: int
    n_sensors: int
    mean_speed_mph: float
    min_hour: int
    min_hour_speed_mph: float
    max_minus_min_mph: float
    hourly_profile_mph: list[float]


class ClustersResponse(BaseModel):
    k: int
    silhouette_by_k: dict[str, float]
    clusters: list[ClusterOut]
    membership: dict[str, int | None]
    note: str


class WorstSensor(SensorSummary):
    speed_ratio: float


class OverviewResponse(BaseModel):
    timestamp: str
    n_sensors: int
    sensors_with_reading: int
    network_mean_speed_mph: float | None
    class_counts: dict[str, int]
    severity_counts: dict[str, int]
    worst_sensors: list[WorstSensor]
    note: str


class RecommendationsResponse(BaseModel):
    timestamp: str
    count: int
    items: list[RecommendationOut]


class JsonDocument(BaseModel):
    source: str
    data: dict[str, Any]


LogStatus = Literal["new", "acknowledged", "dismissed"]


class ActionBody(BaseModel):
    note: str | None = Field(default=None, max_length=500)


class LogEntry(BaseModel):
    id: int
    demo_time: str
    sensor_id: str
    severity: Severity
    recommendation: str
    why: dict[str, Any]
    status: LogStatus
    operator_note: str | None
    created_at: str
    updated_at: str


class LogResponse(BaseModel):
    count: int
    items: list[LogEntry]
