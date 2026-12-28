"""Explicit boundary between the standalone harness and an RVE product checkout.

The harness repository owns evidence, probes and gates; product source lives in an
RVE checkout selected by ``RVE_ROOT`` (environment) or an explicit path. Nothing
here searches the harness tree itself for ``src.*``/``backend.*``: without a valid
checkout the helpers fail closed with an actionable message.

RVE source-layout policy (versioned, one table):

* Every production-code locator a harness generator, gate or test reads goes through
  :func:`rve_path_candidates` / :func:`resolve_locator` and the versioned
  ``RVE_LAYOUTS`` table below - never a literal ``backend/src`` path in a script.
* ``rve:<path>`` is a layout-independent source locator: it resolves under the
  current RVE source root (``backend/rve_backend/`` at :data:`RVE_LAYOUT_VERSION` 2).
* Older citations (``backend/src/...``) remain resolvable: the table maps every
  legacy source prefix to the current one. A future RVE source move edits THIS
  table and bumps :data:`RVE_LAYOUT_VERSION`; generators and gates do not change.
* ``RVE_ROOT`` policy: harness evidence gates that do not need production source
  run without a checkout. Gates that genuinely need production code call
  :func:`rve_root` and fail with the actionable message below. Generated-doc checks
  may use the recorded locator baseline ``harness/docs/wsp/rve-locators-baseline.json``
  when no checkout is present; a locator absent from that baseline still fails.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Mapping, Sequence

HARNESS_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SIBLING = "REAL-Video-Enhancer"
ENV_VAR = "RVE_ROOT"

#: Bump together with RVE_LAYOUTS when RVE moves its source tree again.
RVE_LAYOUT_VERSION = 2

#: Versioned RVE source layout: generation -> repo-relative source root inside the checkout.
RVE_LAYOUTS: dict[int, str] = {
    1: "backend/src",
    2: "backend/rve_backend",
}

#: Logical prefix for layout-independent source locators in harness generators.
LOGICAL_SOURCE_PREFIX = "rve:"

#: Explicit legacy -> current prefix table, derived from RVE_LAYOUTS (kept as data so
#: a reader can see the whole migration in one place).
RVE_PATH_MAP: dict[str, str] = {
    f"{RVE_LAYOUTS[old]}/": f"{RVE_LAYOUTS[RVE_LAYOUT_VERSION]}/"
    for old in RVE_LAYOUTS if old != RVE_LAYOUT_VERSION
}

_ENTRY_MARKERS = ("REAL-Video-Enhancer.py", "rve-backend.py")


class RveRootError(RuntimeError):
    """The RVE checkout is missing or not a valid RVE tree."""


class RveLocatorError(RuntimeError):
    """A production-code locator cannot be resolved in the selected RVE checkout."""


def candidate_root(explicit: str | os.PathLike[str] | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env = os.environ.get(ENV_VAR)
    if env:
        return Path(env).expanduser()
    return HARNESS_ROOT.parent / DEFAULT_SIBLING


def _validated_root(root: Path) -> bool:
    if not root.is_dir() or not (root / "backend").is_dir():
        return False
    return any((root / marker).is_file() for marker in _ENTRY_MARKERS) or \
        (root / "backend" / "rve-backend.py").is_file()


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
        if not _validated_root(root):
            raise RveRootError(
                f"{root} is not an RVE checkout (expected one of "
                f"{', '.join(_ENTRY_MARKERS)} and backend/); "
                f"set {ENV_VAR} or pass --rve-root"
            )
    return root


def rve_available(explicit: str | os.PathLike[str] | None = None) -> bool:
    """True when RVE_ROOT/explicit/default sibling points at a valid checkout."""
    try:
        root = candidate_root(explicit)
        if not root.is_absolute():
            root = (Path.cwd() / root).resolve()
        else:
            root = root.resolve()
        return _validated_root(root)
    except OSError:
        return False


def source_prefix() -> str:
    """Current repo-relative RVE source root, e.g. ``backend/rve_backend``."""
    return RVE_LAYOUTS[RVE_LAYOUT_VERSION]


def source_roots() -> tuple[str, ...]:
    """Directories in an RVE checkout that hold scan-able production Python source."""
    return ("src", source_prefix())


def canonical_relpath(relpath: str | os.PathLike[str]) -> str:
    """Map a legacy or logical RVE locator to the current layout's repo-relative path."""
    text = str(relpath).replace("\\", "/")
    if text.startswith(LOGICAL_SOURCE_PREFIX):
        rest = text[len(LOGICAL_SOURCE_PREFIX):].lstrip("/")
        return f"{source_prefix()}/{rest}"
    for old, new in RVE_PATH_MAP.items():
        if text.startswith(old):
            return new + text[len(old):]
    return text


def rve_path_candidates(relpath: str | os.PathLike[str]) -> list[str]:
    """Candidate repo-relative paths for a locator: literal first (old checkout), then current."""
    text = str(relpath).replace("\\", "/")
    if text.startswith(LOGICAL_SOURCE_PREFIX):
        return [canonical_relpath(text)]
    canonical = canonical_relpath(text)
    return [text] if canonical == text else [text, canonical]


def is_rve_locator(relpath: str | os.PathLike[str]) -> bool:
    """True for a production source locator (logical, legacy-layout or ``backend/``/``src/``)."""
    text = str(relpath).replace("\\", "/")
    if text.startswith(LOGICAL_SOURCE_PREFIX):
        return True
    if any(text.startswith(prefix) for prefix in RVE_PATH_MAP):
        return True
    return text.startswith(("backend/", "src/")) or text in _ENTRY_MARKERS


def resolve_locator(relpath: str | os.PathLike[str], *,
                    root: str | os.PathLike[str] | None = None) -> tuple[Path, str]:
    """Resolve a locator inside the RVE checkout; return ``(absolute path, repo-relative path)``."""
    checkout = rve_root(root)
    candidates = rve_path_candidates(relpath)
    for candidate in candidates:
        path = checkout / candidate
        if path.exists():
            return path, candidate
    raise RveLocatorError(
        f"RVE locator {str(relpath)!r} does not resolve under {checkout} "
        f"(layout v{RVE_LAYOUT_VERSION}, source root {source_prefix()!r}); tried {candidates}. "
        f"If RVE moved its source tree, update harness/rve_bridge.py RVE_LAYOUTS/RVE_PATH_MAP, "
        f"or set {ENV_VAR} / --rve-root to a matching checkout."
    )


def locator_baseline_path() -> Path:
    override = os.environ.get("RVE_LOCATOR_BASELINE")
    if override:
        return Path(override).expanduser()
    return HARNESS_ROOT / "harness" / "docs" / "wsp" / "rve-locators-baseline.json"


def load_locator_baseline() -> dict:
    path = locator_baseline_path()
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def recorded_code_locator(relpath: str | os.PathLike[str], token: str) -> dict:
    """Recorded offline locator for a production ``(path, token)`` pair.

    Used only when no RVE checkout is available.  A locator that is not recorded fails
    closed with an actionable message instead of letting generation guess a line.
    """
    canonical = canonical_relpath(relpath)
    data = load_locator_baseline()
    for entry in data.get("code_locators", []):
        if entry.get("path") == canonical and entry.get("token") == token:
            return entry
    raise RveLocatorError(
        f"no recorded locator for {canonical} token={token!r} in {locator_baseline_path()} "
        f"(layout v{RVE_LAYOUT_VERSION}); set {ENV_VAR} to resolve it live or refresh the "
        f"recorded baseline from a checkout with that layout"
    )


def recorded_citation(relpath: str | os.PathLike[str], line: int) -> bool:
    """True when an offline production citation ``path:line`` is in the recorded baseline."""
    canonical = canonical_relpath(relpath)
    data = load_locator_baseline()
    for entry in data.get("citations", []):
        if entry.get("path") == canonical and line in entry.get("lines", []):
            return True
    return False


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
    return resolve_locator(relpath, root=root)[0]


def exists(relpath: str | os.PathLike[str], *, root: str | os.PathLike[str] | None = None) -> bool:
    try:
        return resolve(relpath, root=root).exists()
    except (RveRootError, RveLocatorError):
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
