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


def test_layout_map_canonicalizes_legacy_and_logical_source_locators():
    current = rve_bridge.source_prefix()
    assert rve_bridge.canonical_relpath("rve:render_video.py") == f"{current}/render_video.py"
    assert rve_bridge.canonical_relpath("backend/src/render_video.py") == f"{current}/render_video.py"
    assert rve_bridge.rve_path_candidates("backend/src/render_video.py") == [
        "backend/src/render_video.py", f"{current}/render_video.py"]
    assert rve_bridge.is_rve_locator("rve:pytorch/compact/int8_body.py")


def test_resolve_locator_follows_the_versioned_map_into_the_current_layout(tmp_path, monkeypatch):
    root = _fake_rve(tmp_path)
    body = root / rve_bridge.source_prefix() / "pytorch" / "compact"
    body.mkdir(parents=True)
    (body / "int8_body.py").write_text("line one\nline two\n", encoding="utf-8")
    monkeypatch.setenv("RVE_ROOT", str(root))
    resolved, relpath = rve_bridge.resolve_locator("backend/src/pytorch/compact/int8_body.py")
    assert resolved == body / "int8_body.py"
    assert relpath == f"{rve_bridge.source_prefix()}/pytorch/compact/int8_body.py"
    assert rve_bridge.read_text("rve:pytorch/compact/int8_body.py").startswith("line one")


def test_resolve_locator_fails_with_the_layout_version_and_policy(tmp_path, monkeypatch):
    root = _fake_rve(tmp_path)
    monkeypatch.setenv("RVE_ROOT", str(root))
    with pytest.raises(rve_bridge.RveLocatorError, match="layout v\\d+.*RVE_ROOT"):
        rve_bridge.resolve_locator("rve:missing.py")


def test_locator_baseline_entry_exists_for_a_generator_locator():
    entry = rve_bridge.recorded_code_locator(
        "rve:render_video.py", 'return "fp16" if quality_preset == "best" else "int8"')
    assert entry["path"] == f"{rve_bridge.source_prefix()}/render_video.py"
    assert entry["line"] > 0
    with pytest.raises(rve_bridge.RveLocatorError, match="no recorded locator"):
        rve_bridge.recorded_code_locator("rve:render_video.py", "token-that-is-not-recorded")
