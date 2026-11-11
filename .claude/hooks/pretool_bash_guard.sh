#!/usr/bin/env bash
# PreToolUse hook for the Bash tool: block forbidden device/power commands.
# Logic lives in pretool_bash_guard.py (exit 2 + reason on stderr blocks the call).
exec python3 -I "$(dirname "${BASH_SOURCE[0]}")/pretool_bash_guard.py"
