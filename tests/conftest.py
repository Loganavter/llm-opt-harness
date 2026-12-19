"""Make the extracted harness tests runnable from this repository.

The new repository owns `harness/` at its root. Product code lives in an explicit
RVE checkout: `RVE_ROOT` when set, otherwise the sibling `../REAL-Video-Enhancer`
(development default until P2 moves every product read behind the bridge).
"""
import faulthandler
import os
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_RVE_ENV = os.environ.get("RVE_ROOT")
RVE_ROOT = Path(_RVE_ENV).expanduser() if _RVE_ENV else ROOT.parent / "REAL-Video-Enhancer"

for _path in reversed((str(ROOT), str(RVE_ROOT / "backend"), str(RVE_ROOT))):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

_SUITE = Path(__file__).resolve().parent
for _group in sorted(p for p in _SUITE.iterdir() if p.is_dir()):
    _path = str(_group)
    if _path not in sys.path:
        sys.path.insert(0, _path)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("RVE_ROOT", str(RVE_ROOT))

for _name, _stub in (
    ("cpuinfo", lambda: types.SimpleNamespace(get_cpu_info=lambda: {"brand_raw": "unknown"})),
    ("pypresence", lambda: types.SimpleNamespace(Presence=object)),
    ("resources_rc", lambda: types.ModuleType("resources_rc")),
):
    if _name not in sys.modules:
        _obj = _stub()
        if not isinstance(_obj, types.ModuleType):
            mod = types.ModuleType(_name)
            for key, value in vars(_obj).items():
                setattr(mod, key, value)
            _obj = mod
        sys.modules[_name] = _obj

def _qt_widgets():
    try:
        from PySide6 import QtWidgets
    except Exception:
        return None
    return QtWidgets


HANG_SECONDS = 300

def _rebind_app_src_modules() -> None:
    """Bind `src.constants` and `src.version` to the APP's modules (see the docstring below).

    Both names exist in this tree and in `backend/src/`, and the path order puts the backend first. The app's modules
    work around that by dropping the cache entry and re-importing under the app root - but the re-import is a NO-OP
    when the module that pulls them (`src.ui.tabs.ProcessTab`) is already cached, so the entry stays ABSENT and the next
    lazy import binds the backend's: `from src.constants import BACKEND_PATH` then raises inside whatever test runs
    later (measured 2026-12-11, after the suite was grouped: the folder-add test failed with exactly that ImportError,
    and only in a full run).
    """
    import importlib

    stored = list(sys.path)
    for name in ("src.constants", "src.version"):
        app_file = os.path.join(str(RVE_ROOT), "src", name.split(".")[1] + ".py")
        current = sys.modules.get(name)
        if current is not None and os.path.abspath(getattr(current, "__file__", "") or "") == app_file:
            continue
        try:
            sys.path.insert(0, str(RVE_ROOT))
            sys.modules.pop(name, None)
            importlib.import_module(name)
        except Exception:
            pass
        finally:
            sys.path[:] = stored


@pytest.fixture(autouse=True)
def _app_src_modules_bound():
    """EVERY test starts with the app's `src.constants`/`src.version`, not whichever module a previous test left.

    The collection hook below binds them once; a test that pops the entry mid-run (twenty modules do, in their
    module-level preamble, and two do it inside a test body) can leave it absent for everything after it, so the
    fixture states the invariant on the clock every test already runs on. One `sys.modules` lookup when nothing moved.
    """
    _rebind_app_src_modules()
    yield


def pytest_collection_finish(session):
    """Re-bind `src.constants` to the APP's module once every test module is imported.

    Both the app (`src/constants.py`) and the backend (`backend/src/constants.py`) are namespace submodules named
    `src.constants`, and the path setup above resolves the backend's first. The app's modules each work around that
    by dropping the cache entry and importing under the app root - but a module that drops it LAST leaves no entry,
    and the next lazy import (`src.ui.render.render_command` -> `..constants`) then binds the BACKEND's module, which has no
    `BACKEND_PATH`. Which module is last depends on the file list, so a run that adds one test file can move the leak
    into a shard that previously healed itself (measured 2026-12-02: shard 0 of `run_suite_shards.sh 4` failed
    `test_display_wiring::test_the_process_tab_points_the_command_at_its_own_block` with `ImportError: cannot import
    name 'BACKEND_PATH' from 'src.constants'`).
    """
    _rebind_app_src_modules()


@pytest.fixture(scope="session", autouse=True)
def _qt_session_shutdown():
    """Report (and, when asked, close) what Qt still owns when the session ends.

    A ``QApplication`` that outlives the last test leaves Qt's own helper threads alive across interpreter
    finalization, which is the shape of the teardown crash seen on 2026-12-07: SIGSEGV inside ``Py_RunMain``
    with a Qt DBus thread still in ``QEventDispatcherGlib::processEvents`` -> ``QThread::exec``. The suite prints
    ``2806 passed`` and then exits 139, so the verdict a supervisor reads is the exit code, not the summary.

    With ``RVE_TEST_QT_SHUTDOWN_LOG=1`` it prints what is still alive at session end; that is the observation,
    and it costs nothing when the variable is unset.
    """
    yield
    QtWidgets = _qt_widgets()
    app = QtWidgets.QApplication.instance() if QtWidgets is not None else None
    log_path = os.environ.get("RVE_TEST_QT_SHUTDOWN_LOG")
    if log_path:
        # A FILE, not stdout: pytest captures stdout/stderr, so a print here is swallowed exactly when the
        # observation matters (a green run shows nothing, a crashing run shows nothing either). The file survives
        # the segfault, which is what makes it evidence.
        import threading
        alive = [f"{t.name}{'(daemon)' if t.daemon else ''}" for t in threading.enumerate()
                 if t is not threading.main_thread()]
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(f"app={'present' if app is not None else 'absent'} threads_still_alive={alive}\n")
    if app is None:
        return
    try:
        from PySide6.QtCore import QEvent
        for widget in app.topLevelWidgets():
            widget.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
        app.quit()
        app.processEvents()
    except Exception:
        pass




def _hang_seconds() -> float:
    try:
        return max(1.0, float(os.environ.get("RVE_TEST_HANG_S", HANG_SECONDS)))
    except ValueError:
        return float(HANG_SECONDS)


@pytest.fixture(autouse=True)
def _hang_guard():
    faulthandler.dump_traceback_later(_hang_seconds(), repeat=False)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


@pytest.fixture(scope="session")
def qapp():
    try:
        from PySide6 import QtWidgets
    except Exception:
        pytest.skip("PySide6 is not installed for this interpreter")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture(autouse=True)
def _qt_toplevel_sweep():
    yield
    try:
        from PySide6 import QtWidgets
    except Exception:
        return
    app = QtWidgets.QApplication.instance()
    if app is None:
        return
    try:
        from PySide6.QtCore import QEvent
        for widget in app.topLevelWidgets():
            try:
                widget.deleteLater()
            except RuntimeError:
                pass
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
    except Exception:
        pass


TYPE_MARKERS = {
    "test_bench_tool.py": "harness",
    "test_evidence_records.py": "harness",
    "test_harness_db.py": "harness",
    "test_harness_evidence.py": "harness",
    "test_harness_paths.py": "harness",
    "test_harness_redteam.py": "harness",
    "test_harness_source.py": "harness",
    "test_harness_verdicts.py": "harness",
    "test_ingest.py": "harness",
    "test_wsp_reading.py": "harness",
    "test_check_report_locators.py": "gate",
    "test_check_translations.py": "gate",
    "test_evidence_artifacts.py": "gate",
    "test_ffmpeg_call_sites.py": "gate",
    "test_gate_selftest.py": "gate",
    "test_nav_suppressions.py": "gate",
    "test_navigation_audit.py": "gate",
    "test_reference_declarations.py": "gate",
    "test_ui_gates.py": "gate",
    "test_seek_e1_report.py": "seek",
    "test_seek_profile.py": "seek",
    "test_splitter_profile.py": "splitter",
    "test_ui_layout_diff.py": "tools",
    "test_wait_for.py": "tools",
}
SLOW_FILES = frozenset({"test_check_report_locators.py", "test_gate_selftest.py"})


def _has_marker(item, name):
    getter = getattr(item, "get_closest_marker", None)
    return getter is not None and getter(name) is not None


def pytest_collection_modifyitems(config, items):
    for item in items:
        path = getattr(item, "path", None)
        if path is None:
            continue
        base = os.path.basename(str(path))
        marker = TYPE_MARKERS.get(base)
        if marker and not _has_marker(item, marker):
            item.add_marker(getattr(pytest.mark, marker))
        if base in SLOW_FILES and not _has_marker(item, "slow"):
            item.add_marker(pytest.mark.slow)
