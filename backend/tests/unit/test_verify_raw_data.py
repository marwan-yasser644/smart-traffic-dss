"""Tests for the verify_raw_data CLI using synthetic files only."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import default_values

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "verify_raw_data.py"


@pytest.fixture(scope="module")
def verify():
    spec = importlib.util.spec_from_file_location("verify_raw_data", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _manifest(tmp_path: Path, data_path: Path, sha: str | None = None) -> Path:
    sha = sha or hashlib.sha256(data_path.read_bytes()).hexdigest()
    path = tmp_path / "manifest.json"
    payload = {"file": {"sha256": sha, "size_bytes": data_path.stat().st_size}}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _run(verify, monkeypatch, capsys, *args: str) -> tuple[int, str]:
    monkeypatch.setattr(sys, "argv", ["verify_raw_data.py", *args])
    code = verify.main()
    return code, capsys.readouterr().out


def _result_lines(out: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith("RESULT:")]


def test_pass_when_checksum_and_data_pass(verify, h5_factory, tmp_path, monkeypatch, capsys):
    data = h5_factory()
    code, out = _run(
        verify,
        monkeypatch,
        capsys,
        "--path",
        str(data),
        "--manifest",
        str(_manifest(tmp_path, data)),
    )
    assert code == 0
    assert _result_lines(out) == ["RESULT: PASS"]


def test_fail_on_checksum_mismatch_even_if_data_valid(
    verify, h5_factory, tmp_path, monkeypatch, capsys
):
    data = h5_factory()
    manifest = _manifest(tmp_path, data, sha="0" * 64)
    code, out = _run(verify, monkeypatch, capsys, "--path", str(data), "--manifest", str(manifest))
    assert code == 1
    assert "Data validation:       PASS" in out
    assert "Checksum verification: FAIL" in out
    assert _result_lines(out) == ["RESULT: FAIL"]


def test_fail_on_critical_data_issue_with_matching_checksum(
    verify, h5_factory, tmp_path, monkeypatch, capsys
):
    values = default_values()
    values[0, 0] = -1.0
    data = h5_factory(values=values)
    manifest = _manifest(tmp_path, data)
    code, out = _run(verify, monkeypatch, capsys, "--path", str(data), "--manifest", str(manifest))
    assert code == 1
    assert "Checksum verification: PASS" in out
    assert _result_lines(out) == ["RESULT: FAIL"]


def test_missing_data_file_exits_2(verify, tmp_path, monkeypatch, capsys):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    code, _ = _run(
        verify, monkeypatch, capsys, "--path", str(tmp_path / "x.h5"), "--manifest", str(manifest)
    )
    assert code == 2


def test_missing_manifest_exits_2(verify, h5_factory, tmp_path, monkeypatch, capsys):
    code, _ = _run(
        verify,
        monkeypatch,
        capsys,
        "--path",
        str(h5_factory()),
        "--manifest",
        str(tmp_path / "absent.json"),
    )
    assert code == 2


def test_structure_error_exits_1(verify, h5_factory, tmp_path, monkeypatch, capsys):
    data = h5_factory(values=np.ones((5, 3)))  # rows do not match timestamps
    code, _ = _run(
        verify,
        monkeypatch,
        capsys,
        "--path",
        str(data),
        "--manifest",
        str(_manifest(tmp_path, data)),
    )
    assert code == 1
