#!/usr/bin/env bash
# One run of the demo server's own entry on the chips of the host's profile (bring-up C4 prepare, C5 acceptance; docs/tt/bringup.md).
#   tt/tools/run_demo_mode.sh LABEL TIMEOUT_S MODE [demo_env.py options, e.g. --stage-limit 4 or --profile tt-quietbox-2]
# MODE is validate, prepare or acceptance. Output: <data>/probes/LABEL.{out,err,start}; exit code: the demo's (124 on timeout).
# No lease (ADR-017): run one device process at a time. Refuses to start when another process holds a /dev/tenstorrent node, or when the
# disk has less than MIN_FREE_GB (default 60) free: a cache build must never fill the disk.
set -u
LABEL=$1; TIMEOUT=$2; MODE=$3; shift 3
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
D=${STRATA_DATA:-$(dirname "$ROOT")/strata-data}
MIN_FREE_GB=${MIN_FREE_GB:-60}
free_gb=$(df -P --block-size=1G "$D" | awk 'NR==2 {print $4}')
if [ "$free_gb" -lt "$MIN_FREE_GB" ]; then echo "$LABEL: only ${free_gb} GB free under $D (minimum $MIN_FREE_GB): not starting" >&2; exit 3; fi
holders=$(python3 -c "import sys; sys.path.insert(0, '$ROOT/tt/tools'); import engine_smoke; print(' '.join(map(str, engine_smoke.device_holders())))")
if [ -n "$holders" ]; then echo "$LABEL: /dev/tenstorrent is held by pid(s) $holders: not starting" >&2; exit 3; fi
mkdir -p "$D/probes" "$D/run-cwd"
cd "$D/run-cwd" || exit 2
CMD=$(python3 "$ROOT/tt/serve/demo_env.py" --mode "$MODE" "$@" --mkdirs) || exit 2
date -u +%Y-%m-%dT%H:%M:%SZ > "$D/probes/$LABEL.start"
timeout --signal=TERM --kill-after=120 "$TIMEOUT" bash -c "$CMD" > "$D/probes/$LABEL.out" 2> "$D/probes/$LABEL.err"
rc=$?
echo "$LABEL: rc=$rc ($(date -u +%H:%M:%S), ${free_gb} GB free before)"
exit $rc
