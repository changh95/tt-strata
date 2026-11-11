#!/usr/bin/env bash
# Stage B5 (docs/tt/stage-b-plan.md): a 4-chip group lease (row-b: 45-46-47-48, holds the x8 chip) and four single-chip leases (41-44) run at the same time,
# each through tt/tools/chip under strace; while they run, a lease on a chip inside the busy group must be refused.
# Each run repeats the probe 40 times so that the five runs really overlap. Exit code 0 only if every run and every isolation verdict is clean and the refusal happened.
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
D=${STAGE_B_DATA:-$HOME/experiments/strata-data}
OUT="$D/probes/B5"; mkdir -p "$OUT"
export STAGE_B_REPEAT=${STAGE_B_REPEAT:-40}
declare -A DEV=( [41]=8 [42]=9 [43]=10 [44]=11 )
pids=()
"$ROOT/tt/tools/stage_b_run.sh" B5-group-row-b "0000:45:00.0,0000:46:00.0,0000:47:00.0,0000:48:00.0" "12,13,14,15" > "$OUT/group.out" 2>&1 & pids+=($!)
for b in 41 42 43 44; do
  "$ROOT/tt/tools/stage_b_run.sh" "B5-single-$b" "0000:$b:00.0" "${DEV[$b]}" > "$OUT/single-$b.out" 2>&1 & pids+=($!)
done
sleep 1.5
# a chip inside the busy group must be refused before anything starts
"$ROOT/tt/tools/chip" run --chips 0000:46:00.0 --timeout 20 --note "stage B5: must be refused while row-b is leased" -- true > "$OUT/refused.out" 2>&1
refused_rc=$?
bad=0
for p in "${pids[@]}"; do wait "$p" || bad=1; done
echo "refusal of a chip inside the busy group: rc=$refused_rc ($(head -c 160 "$OUT/refused.out" | tr '\n' ' '))"
for f in group single-41 single-42 single-43 single-44; do echo "$f: $(tail -1 "$OUT/$f.out")"; done
[ "$refused_rc" -eq 2 ] && [ "$bad" -eq 0 ]
