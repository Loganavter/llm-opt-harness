"""Contract tests for the explicit RVE checkout bridge."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from harness import rve_bridge


def _fake_rve(tmp_path: Path) -> Path:
    root = tmp_path / "rve"
    (root / "backend" / "src").mkdir(parents=True)
    (root / "src").mkdir()
    (root / "REAL-Video-Enhancer.py").write_text("# marker\n", encoding="utf-8")
    (root / "src" / "sample.py").write_text("line one\nline two\n", encoding="utf-8")
    return root


def test_missing_root_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("RVE_ROOT", str(tmp_path / "missing"))
    with pytest.raises(rve_bridge.RveRootError):
        rve_bridge.rve_root()


def test_non_rve_directory_fails_closed(tmp_path, monkeypatch):
    bad = tmp_path / "empty"
    bad.mkdir()
    monkeypatch.setenv("RVE_ROOT", str(bad))
    with pytest.raises(rve_bridge.RveRootError, match="not an RVE checkout"):
        rve_bridge.rve_root()


def test_env_and_explicit_root(tmp_path, monkeypatch):
    root = _fake_rve(tmp_path)
    monkeypatch.setenv("RVE_ROOT", str(root))
    assert rve_bridge.rve_root() == root.resolve()
    other = _fake_rve(tmp_path / "other")
    assert rve_bridge.rve_root(other) == other.resolve()


def test_read_helpers_use_rve_root(tmp_path, monkeypatch):
    root = _fake_rve(tmp_path)
    monkeypatch.setenv("RVE_ROOT", str(root))
    assert rve_bridge.read_text("src/sample.py").startswith("line one")
    assert rve_bridge.source_line("src/sample.py", 2) == "line two"
    assert rve_bridge.exists("src/sample.py")
    assert not rve_bridge.exists("src/missing.py")
    with pytest.raises(IndexError):
        rve_bridge.source_line("src/sample.py", 9)


def test_run_rve_sets_pythonpath_and_is_not_in_process(tmp_path, monkeypatch):
    root = _fake_rve(tmp_path)
    monkeypatch.setenv("RVE_ROOT", str(root))
    result = rve_bridge.run_rve(
        ["-c", "import os,sys; print(os.getcwd()); print(os.environ.get('PYTHONPATH', '').split(os.pathsep)[0])"],
        python=sys.executable,
    )
    assert result.returncode == 0
    lines = result.stdout.splitlines()
    assert Path(lines[0]) == root.resolve()
    assert lines[1] == str(root.resolve())


def test_add_rve_to_path_validates(tmp_path, monkeypatch):
    root = _fake_rve(tmp_path)
    monkeypatch.setenv("RVE_ROOT", str(root))
    got = rve_bridge.add_rve_to_path()
    assert got == root.resolve()
    assert str(root / "backend") in sys.path
