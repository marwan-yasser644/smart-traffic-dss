"""Typed, validated application configuration loaded from YAML.

The config file location defaults to ``backend/config/settings.yaml`` and can be
overridden with the ``STCP_CONFIG`` environment variable. A relative ``STCP_CONFIG``
value is resolved against the repository root, independent of the working directory.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
DEFAULT_CONFIG_PATH = BACKEND_DIR / "config" / "settings.yaml"
CONFIG_ENV_VAR = "STCP_CONFIG"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProjectConfig(_Strict):
    name: str
    random_seed: int = Field(ge=0)


class PathsConfig(_Strict):
    raw_data: Path
    processed_data: Path
    models: Path
    database: Path
    reports: Path

    def resolve(self, root: Path = REPO_ROOT) -> PathsConfig:
        """Return a copy with relative paths resolved against ``root``."""
        return PathsConfig(**{name: (p if p.is_absolute() else root / p) for name, p in self})


class DatasetConfig(_Strict):
    name: str
    raw_filename: str = Field(min_length=1)
    sampling_interval_minutes: int = Field(gt=0)
    missing_value_sentinel: float


class SplitConfig(_Strict):
    train: float = Field(gt=0, lt=1)
    validation: float = Field(ge=0, lt=1)
    test: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def _fractions_sum_to_one(self) -> SplitConfig:
        total = self.train + self.validation + self.test
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"split fractions must sum to 1.0, got {total}")
        return self


class ForecastingConfig(_Strict):
    horizons_minutes: list[int] = Field(min_length=1)

    @model_validator(mode="after")
    def _positive_horizons(self) -> ForecastingConfig:
        if any(h <= 0 for h in self.horizons_minutes):
            raise ValueError("forecast horizons must be positive")
        return self


class ClassificationConfig(_Strict):
    free_flow_min_speed: float = Field(gt=0)
    moderate_min_speed: float = Field(gt=0)

    @model_validator(mode="after")
    def _ordered_thresholds(self) -> ClassificationConfig:
        if self.moderate_min_speed >= self.free_flow_min_speed:
            raise ValueError("moderate_min_speed must be below free_flow_min_speed")
        return self


LogLevel = Literal["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"]


class LoggingConfig(_Strict):
    level: LogLevel = "INFO"

    @field_validator("level", mode="before")
    @classmethod
    def _normalize_level(cls, value: object) -> object:
        return value.upper() if isinstance(value, str) else value


class Settings(_Strict):
    project: ProjectConfig
    paths: PathsConfig
    dataset: DatasetConfig
    split: SplitConfig
    forecasting: ForecastingConfig
    classification: ClassificationConfig
    logging: LoggingConfig


def _config_path_from_env() -> Path | None:
    """Return ``$STCP_CONFIG`` as a path; relative values resolve against the repo root."""
    value = os.environ.get(CONFIG_ENV_VAR)
    if not value:
        return None
    env_path = Path(value)
    return env_path if env_path.is_absolute() else REPO_ROOT / env_path


def load_settings(path: str | Path | None = None) -> Settings:
    """Load and validate settings from YAML.

    Args:
        path: Explicit config path. Falls back to ``$STCP_CONFIG`` then the default file.

    Raises:
        FileNotFoundError: If the config file does not exist.
        pydantic.ValidationError: If the content is invalid.
    """
    config_path = Path(path) if path else _config_path_from_env() or DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    settings = Settings.model_validate(raw)
    return settings.model_copy(update={"paths": settings.paths.resolve()})


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return process-wide cached settings."""
    return load_settings()
