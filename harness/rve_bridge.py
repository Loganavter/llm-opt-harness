"""Explicit boundary between the standalone harness and an RVE product checkout.

The harness repository owns evidence, probes and gates; product source lives in an
RVE checkout selected by ``RVE_ROOT`` (environment) or an explicit path. Nothing
here searches the harness tree itself for ``src.*``/``backend.*``: without a valid
checkout the helpers fail closed with an actionable message.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Mapping, Sequence

HARNESS_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SIBLING = "REAL-Video-Enhancer"
ENV_VAR = "RVE_ROOT"


class RveRootError(RuntimeError):
    """The RVE checkout is missing or not a valid RVE tree."""


def candidate_root(explicit: str | os.PathLike[str] | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env = os.environ.get(ENV_VAR)
    if env:
        return Path(env).expanduser()
    return HARNESS_ROOT.parent / DEFAULT_SIBLING


def rve_root(explicit: str | os.PathLike[str] | None = None, *, must_exist: bool = True) -> Path:
    root = candidate_root(explicit)
    if not root.is_absolute():
        root = (Path.cwd() / root).resolve()
    else:
        root = root.resolve()
    if must_exist:
        if not root.is_dir():
            raise RveRootError(
                f"RVE checkout not found at {root}; set {ENV_VAR} or pass --rve-root"
            )
        if not (root / "REAL-Video-Enhancer.py").is_file() or not (root / "backend").is_dir():
            raise RveRootError(
                f"{root} is not an RVE checkout (expected REAL-Video-Enhancer.py and backend/); "
                f"set {ENV_VAR} or pass --rve-root"
            )
    return root


def add_rve_to_path(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Validate the checkout and put its product import roots on ``sys.path``."""
    root = rve_root(explicit)
    os.environ.setdefault(ENV_VAR, str(root))
    for path in (str(root / "backend"), str(root)):
        if path not in sys.path:
            sys.path.insert(0, path)
    return root


def resolve(relpath: str | os.PathLike[str], *, root: str | os.PathLike[str] | None = None) -> Path:
    path = Path(relpath)
    if path.is_absolute():
        return path
    return rve_root(root) / path


def exists(relpath: str | os.PathLike[str], *, root: str | os.PathLike[str] | None = None) -> bool:
    try:
        return resolve(relpath, root=root).exists()
    except RveRootError:
        return False


def read_text(relpath: str | os.PathLike[str], *, root: str | os.PathLike[str] | None = None) -> str:
    return resolve(relpath, root=root).read_text(encoding="utf-8")


def source_line(relpath: str | os.PathLike[str], line: int,
                *, root: str | os.PathLike[str] | None = None) -> str:
    lines = read_text(relpath, root=root).splitlines()
    if not 1 <= line <= len(lines):
        raise IndexError(f"{relpath}:{line} out of range (file has {len(lines)} lines)")
    return lines[line - 1]


def run_rve(args: Sequence[str], *, python: str | os.PathLike[str] | None = None,
            timeout: float | None = None, cwd: str | os.PathLike[str] | None = None,
            env: Mapping[str, str] | None = None, check: bool = False,
            input_text: str | None = None) -> subprocess.CompletedProcess[str]:
    """Run a command in the RVE checkout with the product import roots configured."""
    root = rve_root()
    child_env = dict(os.environ)
    if env:
        child_env.update(env)
    existing = child_env.get("PYTHONPATH", "")
    prefix = os.pathsep.join([str(root), str(root / "backend")])
    child_env["PYTHONPATH"] = prefix + ((os.pathsep + existing) if existing else "")
    child_env.setdefault(ENV_VAR, str(root))
    cmd = [str(python or sys.executable), *[str(a) for a in args]]
    return subprocess.run(
        cmd,
        cwd=str(cwd or root),
        env=child_env,
        input=input_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=check,
    )
