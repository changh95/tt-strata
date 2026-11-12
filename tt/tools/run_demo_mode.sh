#!/usr/bin/env bash
# One run of the demo server's own entry on the leased line (bring-up D5 prepare, D6 acceptance; docs/tt/bringup.md): through `chip run`, under strace, then the isolation verdict.
#   tt/tools/run_demo_mode.sh LABEL TIMEOUT_S MODE [demo_env.py options, e.g. --stage-limit 4]
# MODE is validate, prepare or acceptance. Output: strata-data/probes/LABEL.{out,err}, strata-data/strace/LABEL.log; exit code: the launcher's, else 1 when strace shows a node outside the lease.
# Refuses to start when the disk has less than MIN_FREE_GB (default 60) free: a cache build must never fill the disk.
# DEMO_LINE (default tray2-41-45-46-47) must match DEMO_BDFS and DEMO_NODES.
set -u
LABEL=$1; TIMEOUT=$2; MODE=$3; shift 3
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
D=${STAGE_B_DATA:-$HOME/experiments/strata-data}
LINE=${DEMO_LINE:-tray2-41-45-46-47}
BDFS=${DEMO_BDFS:-0000:41:00.0,0000:45:00.0,0000:46:00.0,0000:47:00.0}
NODES=${DEMO_NODES:-8,12,13,14}
MIN_FREE_GB=${MIN_FREE_GB:-60}
free_gb=$(df -P --block-size=1G "$D" | awk 'NR==2 {print $4}')
if [ "$free_gb" -lt "$MIN_FREE_GB" ]; then echo "$LABEL: only ${free_gb} GB free under $D (minimum $MIN_FREE_GB): not starting" >&2; exit 3; fi
mkdir -p "$D/strace" "$D/probes" "$D/run-cwd"
cd "$D/run-cwd" || exit 2
CMD=$(python3 "$ROOT/tt/serve/demo_env.py" --line "$LINE" --mode "$MODE" "$@" --mkdirs) || exit 2
date -u +%Y-%m-%dT%H:%M:%SZ > "$D/probes/$LABEL.start"
"$ROOT/tt/tools/chip" run --chips "$BDFS" --cores 8 --timeout "$TIMEOUT" --note "demo $MODE $LABEL: $*" -- \
  strace -f -y -s 200 --seccomp-bpf -e trace=openat,open,ioctl -o "$D/strace/$LABEL.log" bash -c "$CMD" \
  > "$D/probes/$LABEL.out" 2> "$D/probes/$LABEL.err"
rc=$?
echo "$LABEL: chip rc=$rc ($(date -u +%H:%M:%S), ${free_gb} GB free before)"
python3 -I "$ROOT/tt/tools/strace_devices.py" "$D/strace/$LABEL.log" --leased "$NODES" --bdfs "$BDFS" || { [ $rc -eq 0 ] && rc=1; }
exit $rc
