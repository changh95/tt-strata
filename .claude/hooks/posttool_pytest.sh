#!/usr/bin/env bash
# PostToolUse hook for Write|Edit: run the device-free tests under tt/.
# Failure: exit 2 with the last 30 lines on stderr. Silent (exit 0) when python/pytest is missing or no tests exist yet.
# Device and slow tests never run here (-m "not device and not slow"); device tests run only when selected with -m device (ADR-017).
# TT_HOOK_PYTHON overrides the interpreter (used by the hook's own tests).
proj="${CLAUDE_PROJECT_DIR:-$(pwd)}"
cd "$proj" 2>/dev/null || exit 0
py="${TT_HOOK_PYTHON:-}"
if [ -z "$py" ]; then
  if [ -x "$proj/.venv-tt/bin/python" ]; then py="$proj/.venv-tt/bin/python"; else py="$(command -v python3 || true)"; fi
fi
[ -n "$py" ] || exit 0
"$py" -c 'import pytest' >/dev/null 2>&1 || exit 0
[ -f tt/pytest.ini ] || exit 0
find tt -name 'test_*.py' 2>/dev/null | grep -q . || exit 0
out="$("$py" -m pytest -c tt/pytest.ini --confcutdir=tt --rootdir=tt -m "not device and not slow" -q -x --no-header -p no:cacheprovider tt 2>&1)"
rc=$?
if [ "$rc" -eq 0 ] || [ "$rc" -eq 5 ]; then exit 0; fi
printf '%s\n' "$out" | tail -n 30 >&2
exit 2
