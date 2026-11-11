#!/usr/bin/env bash
# One Stage B probe run (docs/tt/stage-b-plan.md): the probe through tt/tools/chip under strace, then the isolation verdict.
#   tt/tools/stage_b_run.sh LABEL CHIPS DEVS [extra `chip run` options]
#   CHIPS = comma-separated full BDFs, DEVS = comma-separated /dev numbers of the same chips.
# Exit code: the launcher's if it failed, else 1 when strace shows an open or ioctl outside the lease, else 0.
set -u
LABEL=$1; CHIPS=$2; DEVS=$3; shift 3
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
D=${STAGE_B_DATA:-$HOME/experiments/strata-data}
PY=${STAGE_B_PYTHON:-$HOME/experiments/strata-deps/venv-umd/bin/python}
mkdir -p "$D/strace" "$D/probes"
REPEAT=${STAGE_B_REPEAT:-1}   # N > 1: the probe runs N times in one lease (only the last output is kept), to make concurrent leases overlap
"$ROOT/tt/tools/chip" run --chips "$CHIPS" --cores 2 --timeout 120 --note "stage $LABEL: probe_topology under strace (x$REPEAT)" "$@" -- \
  strace -f -y -s 200 -e trace=openat,open,ioctl -o "$D/strace/$LABEL.log" \
  bash -c 'n=$1; shift; for i in $(seq 2 "$n"); do "$@" >/dev/null 2>&1; done; exec "$@"' _ "$REPEAT" "$PY" "$ROOT/tt/tools/probe_topology.py" \
  > "$D/probes/$LABEL.json" 2> "$D/probes/$LABEL.err"
rc=$?
if [ $rc -ne 0 ]; then echo "$LABEL: chip rc=$rc (see $D/probes/$LABEL.err)"; exit $rc; fi
python3 -I "$ROOT/tt/tools/strace_devices.py" "$D/strace/$LABEL.log" --leased "$DEVS" --bdfs "$CHIPS"
