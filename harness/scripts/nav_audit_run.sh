#!/usr/bin/env bash
# nav_audit_run.sh — run the key-press audit in the APP's interpreter.
#
# Why a wrapper: `nav_audit.py` builds the real window, and the app's entry imports `cpuinfo` and the rest of its
# runtime, which the system interpreter does not have. A clone cell has no venv either - the supervisor runs this.
#
# Usage: harness/scripts/nav_audit_run.sh [--all] [--tabs] [--page NAME] [--json FILE] [--debug]
# Exit:   0 when the audit reports no finding, 1 when it reports any (so a shell gate can use it).
set -uo pipefail
HARNESS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RVE_ROOT="${RVE_ROOT:-"$HARNESS_ROOT/../REAL-Video-Enhancer"}"
if [ -n "${RVE_VENV:-}" ]; then
    PYTHON="$RVE_VENV/bin/python"
elif [ -x "$RVE_ROOT/venv/bin/python" ]; then
    PYTHON="$RVE_ROOT/venv/bin/python"
else
    PYTHON="${RVE_PYTHON:-python3}"
fi
[ -x "$(command -v "$PYTHON" 2>/dev/null || echo "$PYTHON")" ] || { echo "nav_audit_run: no app interpreter at $PYTHON (set RVE_VENV)" >&2; exit 2; }
cd "$HARNESS_ROOT" || exit 2
export QT_QPA_PLATFORM=offscreen PYTHONDONTWRITEBYTECODE=1 LIBGL_ALWAYS_SOFTWARE=1
export PYTHONPATH="$HARNESS_ROOT:$RVE_ROOT:$RVE_ROOT/src:${RVE_TOOLKIT_PATH:-$(dirname "$RVE_ROOT")/sli-ui-toolkit/src}"
# A live DISPLAY makes the RHI preview surface build a GLX context and abort the process (measured 2026-12-04); the
# audit is offscreen and needs no X at all.
unset DISPLAY WAYLAND_DISPLAY
exec "$PYTHON" "$HARNESS_ROOT/harness/scripts/nav_audit.py" "$@"
