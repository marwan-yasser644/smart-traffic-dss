from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from stcp.config import DEFAULT_CONFIG_PATH, REPO_ROOT, load_settings


def _write(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.fixture
def base_config() -> dict:
    return yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))


def test_default_settings_load():
    settings = load_settings()
    assert settings.dataset.name == "METR-LA"
    assert settings.forecasting.horizons_minutes == [15, 30, 60]
    assert settings.split.train == pytest.approx(0.7)


def test_relative_paths_resolve_to_repo_root():
    settings = load_settings()
    assert settings.paths.raw_data == REPO_ROOT / "data" / "raw"
    assert settings.paths.raw_data.is_absolute()


def test_env_var_overrides_path(tmp_path, base_config, monkeypatch):
    base_config["project"]["random_seed"] = 7
    monkeypatch.setenv("STCP_CONFIG", str(_write(tmp_path, base_config)))
    assert load_settings().project.random_seed == 7


@pytest.fixture(params=["repo_root", "backend", "tmp"])
def any_cwd(request, tmp_path, monkeypatch) -> Path:
    """Run the test from several working directories."""
    cwd = {"repo_root": REPO_ROOT, "backend": REPO_ROOT / "backend", "tmp": tmp_path}[request.param]
    monkeypatch.chdir(cwd)
    return cwd


def test_default_path_works_from_any_cwd(any_cwd, monkeypatch):
    monkeypatch.delenv("STCP_CONFIG", raising=False)
    settings = load_settings()
    assert settings.dataset.name == "METR-LA"
    assert settings.paths.raw_data == REPO_ROOT / "data" / "raw"


def test_relative_env_path_resolves_from_repo_root(any_cwd, monkeypatch):
    monkeypatch.setenv("STCP_CONFIG", "backend/config/settings.yaml")
    assert load_settings().project.random_seed == 42


def test_relative_env_path_ignores_cwd_decoy(tmp_path, base_config, monkeypatch):
    # A same-named file under the CWD must not shadow the repo-root-relative one.
    decoy = tmp_path / "backend" / "config"
    decoy.mkdir(parents=True)
    base_config["project"]["random_seed"] = 999
    (decoy / "settings.yaml").write_text(yaml.safe_dump(base_config), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("STCP_CONFIG", "backend/config/settings.yaml")
    assert load_settings().project.random_seed == 42


def test_absolute_env_path_works_from_any_cwd(any_cwd, tmp_path, base_config, monkeypatch):
    base_config["project"]["random_seed"] = 123
    config_path = _write(tmp_path, base_config)
    assert config_path.is_absolute()
    monkeypatch.setenv("STCP_CONFIG", str(config_path))
    assert load_settings().project.random_seed == 123


def test_missing_relative_env_path_reports_resolved_location(monkeypatch):
    monkeypatch.setenv("STCP_CONFIG", "backend/config/missing.yaml")
    with pytest.raises(FileNotFoundError, match="missing.yaml"):
        load_settings()


def test_explicit_path_overrides_env(tmp_path, base_config, monkeypatch):
    base_config["project"]["random_seed"] = 5
    monkeypatch.setenv("STCP_CONFIG", "backend/config/missing.yaml")
    assert load_settings(_write(tmp_path, base_config)).project.random_seed == 5


@pytest.mark.parametrize("level", ["DEBUG", "info", "Warning", "ERROR", "CRITICAL", "NOTSET"])
def test_valid_log_levels_accepted(tmp_path, base_config, level):
    base_config["logging"]["level"] = level
    assert load_settings(_write(tmp_path, base_config)).logging.level == level.upper()


@pytest.mark.parametrize("level", ["LOUD", "", "VERBOSE", 10, None])
def test_invalid_log_levels_rejected_at_load(tmp_path, base_config, level):
    base_config["logging"]["level"] = level
    with pytest.raises(ValidationError, match="logging.level"):
        load_settings(_write(tmp_path, base_config))


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "nope.yaml")


def test_split_must_sum_to_one(tmp_path, base_config):
    base_config["split"]["test"] = 0.3
    with pytest.raises(ValidationError, match="sum to 1.0"):
        load_settings(_write(tmp_path, base_config))


def test_thresholds_must_be_ordered(tmp_path, base_config):
    base_config["classification"]["moderate_min_speed"] = 60.0
    with pytest.raises(ValidationError, match="moderate_min_speed"):
        load_settings(_write(tmp_path, base_config))


def test_non_positive_horizon_rejected(tmp_path, base_config):
    base_config["forecasting"]["horizons_minutes"] = [15, 0]
    with pytest.raises(ValidationError):
        load_settings(_write(tmp_path, base_config))


def test_unknown_keys_rejected(tmp_path, base_config):
    base_config["project"]["typo_key"] = 1
    with pytest.raises(ValidationError):
        load_settings(_write(tmp_path, base_config))
