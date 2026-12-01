#!/usr/bin/env bash
# One run of the demo's own device tests on the chips of the host's profile (bring-up C2, C3; docs/tt/bringup.md).
#   tt/tools/run_demo_tests.sh LABEL TIMEOUT_S TEST_FILE[::test_id] ...
# Output: <data>/probes/LABEL.{out,err}; exit code: pytest's (124 on timeout). DEMO_PYTEST_ARGS: more pytest arguments, e.g. "--maxfail=100".
# No lease (ADR-017): refuses to start when another process holds a /dev/tenstorrent node.
set -u
LABEL=$1; TIMEOUT=$2; shift 2
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
D=${STRATA_DATA:-$(dirname "$ROOT")/strata-data}
holders=$(python3 -c "import sys; sys.path.insert(0, '$ROOT/tt/tools'); import engine_smoke; print(' '.join(map(str, engine_smoke.device_holders())))")
if [ -n "$holders" ]; then echo "$LABEL: /dev/tenstorrent is held by pid(s) $holders: not starting" >&2; exit 3; fi
mkdir -p "$D/probes" "$D/run-cwd"
cd "$D/run-cwd" || exit 2
CMD=$(python3 "$ROOT/tt/serve/demo_env.py" --mode pytest --tests "$@" ${DEMO_PYTEST_ARGS:+--pytest-args="$DEMO_PYTEST_ARGS"} --mkdirs) || exit 2
timeout --signal=TERM --kill-after=120 "$TIMEOUT" bash -c "$CMD" > "$D/probes/$LABEL.out" 2> "$D/probes/$LABEL.err"
rc=$?
echo "$LABEL: rc=$rc"
exit $rc
