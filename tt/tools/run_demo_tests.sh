#!/usr/bin/env bash
# One run of the demo's own device tests on the leased line (bring-up D3, D4; docs/tt/bringup.md): through `chip run`, under strace, then the isolation verdict.
#   tt/tools/run_demo_tests.sh LABEL TIMEOUT_S TEST_FILE[::test_id] ...
# Output: strata-data/probes/LABEL.{out,err}, strata-data/strace/LABEL.log; exit code: pytest's (via the launcher), else 1 when strace shows a node outside the lease.
# DEMO_LINE (default tray2-41-45-46-47) must match DEMO_BDFS and DEMO_NODES.
set -u
LABEL=$1; TIMEOUT=$2; shift 2
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
D=${STAGE_B_DATA:-$HOME/experiments/strata-data}
LINE=${DEMO_LINE:-tray2-41-45-46-47}
BDFS=${DEMO_BDFS:-0000:41:00.0,0000:45:00.0,0000:46:00.0,0000:47:00.0}
NODES=${DEMO_NODES:-8,12,13,14}
mkdir -p "$D/strace" "$D/probes" "$D/run-cwd"
cd "$D/run-cwd" || exit 2
CMD=$(python3 "$ROOT/tt/serve/demo_env.py" --line "$LINE" --mode pytest --tests "$@" ${DEMO_PYTEST_ARGS:+--pytest-args="$DEMO_PYTEST_ARGS"} --mkdirs) || exit 2   # DEMO_PYTEST_ARGS: more pytest arguments, e.g. "--maxfail=100"
"$ROOT/tt/tools/chip" run --chips "$BDFS" --cores 8 --timeout "$TIMEOUT" --note "demo device tests $LABEL: $*" -- \
  strace -f -y -s 200 --seccomp-bpf -e trace=openat,open,ioctl -o "$D/strace/$LABEL.log" bash -c "$CMD" \
  > "$D/probes/$LABEL.out" 2> "$D/probes/$LABEL.err"
rc=$?
echo "$LABEL: chip rc=$rc"
python3 -I "$ROOT/tt/tools/strace_devices.py" "$D/strace/$LABEL.log" --leased "$NODES" --bdfs "$BDFS" || { [ $rc -eq 0 ] && rc=1; }
exit $rc
