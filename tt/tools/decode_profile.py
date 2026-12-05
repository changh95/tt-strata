#!/usr/bin/env python3
"""Where a decode token's time goes (P1 stage 0.2): the engine's demo backend opened in this process, one request, and two kinds of timing.

    decode_profile.py --out DIR [--prompt-ids FILE --prompt-name NAME] [--tokens 32] [--device-profiler [--programs 20000]] [-- ENGINE OPTIONS]

Run it with the demo's python, on cores 1-7 and 9-15, with nothing else on the chips (one device process at a time), under tt/tools/thermal_log.py.

- Host timing (always): the decode loop's steps are wrapped with a monotonic clock (`qwen38_chat_session.py:995-1007`: read the token row,
  record an event, HEAD, wait for the event, PLE row, TAIL). Per token it reports the wait (the device still busy with the previous TAIL), the PLE
  lookup and write, and the host time from the wait's return to the TAIL enqueue (the host's part of the critical path while HEAD runs).
- Device profiler (`--device-profiler`, recipe in docs/tt/profile.md): tt-metal's in-process profiler (`TT_METAL_DEVICE_PROFILER`,
  `ttnn.ReadDeviceProfiler`, `cpp_device_perf_report.csv`; tt_metal/llrt/rtoptions.cpp:1057-1069, ttnn-nanobind/device.cpp:765-781,
  profiler_analysis.cpp:670-687). Per chip it sums device kernel time by op over the HEAD and TAIL replays of the request and per replay. The
  profiler rebuilds kernels with markers and syncs on each read, so its wall-clock numbers are not the unprofiled speed; take those from host timing.
- Prefill (always): the demo's own per-request record (`Qwen38ChatCompletion.as_dict`, qwen38_chat_session.py:620-680: prefill seconds, slab,
  chunk and tail replays, the slabs' host prepare / upload / wait ms) and the time of every prefill progress callback. With the profiler, the
  prefill traces (every trace that is not HEAD or TAIL) are summed per trace and replay, and ops outside any trace are counted. Use
  `--tokens 1` and a long `--prompt-name` to look at prefill alone.
- Per-op dump (with the profiler): `DIR/prefill-ops/dev{D}-trace{T}.csv`, one row per op of one replay of every prefill trace in call order
  (op, cores, kernel ns, op-to-op ns), and `device.prefill_ops` in the report. The profiler's DRAM buffers can overflow and drop ops, so a
  trace's op set is the union of the GLOBAL CALL COUNTs seen over all its replay sessions; a replay is complete when it holds all of them.
  The dump is a complete replay when one exists, else the union rebuilt op by op (median over the sessions that hold each op), and the
  summary names the incomplete sessions and the ops no session holds (gaps in the call-count stride). `--from-csv` redoes the device
  analysis and the dump on DIR's saved CSV and report, without opening the chips.
The engine refuses the profiler variables; this tool sets `STRATA_ENGINE_PROFILE=1`, the only way past that check (tt/engine/engine_demo.py).

Disk (after RP0 D1c, 2026-12-04: tt-metal's raw device log grew to 342 GB in 27 minutes with a drain before every replay):
- Every read appends the markers it took off the device, one CSV line per marker, to the raw `profile_log_device.csv` (profiler.cpp:1200-1222
  opens it in append mode; :2518 and :2634-2647 write it at every mid-run dump; :2524 then clears the markers). A 2048 slab is about 12.8K
  ops x 110 cores x 5 RISC-Vs of markers per chip: gigabytes per slab. The per-op report `cpp_device_perf_report.csv`, which this tool and
  tt/tools/prefill_blocks.py read, is a separate, small file (one row per op per chip; profiler.cpp:2474-2475, profiler_analysis.cpp:483,
  :664-667).
- So the raw log is off by default: `TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES=1` (tt_metal/llrt/rtoptions.cpp:1364-1373; the only gate is in
  writeDeviceResultsToFiles, profiler.cpp:2637; the report is not gated, as tt-metal's own tests/ttnn/profiling/test_get_perf_data.py:20-25
  runs it). `--raw-log` turns it back on.
- A hard bound (ProfilerGuard): after every read, the profiler directory's size and the file system's free space; past `--profiler-max-gb`
  (20) or under `--min-free-gb` (50) the read raises, the request stops, and the report says why (exit 5).
- `--drain-replays A-B` drains before only those prefill trace replays of each request (0-based); the report lists every replay
  (`profiler.replays`: request, index, trace, drained), so a rerun can pick the window.

The prefill's costs and the resident's hand-off (both off by default; host timing, no profiler):
- `--time-items`: every prefill replay blocking and timed, the driver's own `time_each_chunk` (qwen38_prefill_driver.py:742-753; installed
  after the engine's start, so its start-up replay is as in serving). Each request's `resident_flow.items` lists every replay in order:
  kind, form rows, rows accepted, start position, ms. The host's preparation is no longer under the replays, so the wall time is not the
  serving one; the items' times are what the plan's cost table (`PREFILL_COSTS_S`, :104) stands for.
- `--time-handoff`: the resident's start after the driver (the R6/R7 hand-off, tt/resident/r7_engine.py:378-394, r6_engine.py:312-357)
  step by step into `resident_flow.start_ms`: the GDN page copies (model._page_copy, then a synchronize so their device time is theirs),
  the host copies of the demo's state (_demo_host), the host images (images_from_demo), the uploads and the host conversions inside the
  start (ttnn.copy_host_to_device_tensor, ttnn.from_torch: their count and ms), the first state (_first_state) and the whole start; and
  the demo's reset before the driver (chain.reset_and_seed inside the flow's request: `demo_reset`, part of after_driver_ms).
- A prompt name may carry a length, NAME:N (its first N tokens), so one engine start can run each slab form at a low position.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "engine"))
sys.path.insert(0, str(ROOT / "tt" / "tools"))

CCL = ("AllGather", "ReduceScatter", "AllReduce", "AllToAll", "Fabric", "Ccl", "CCL", "PointToPoint", "SendRecv")
STEPS = ("read_token_row_nonblocking", "record_event", "execute_head", "event_synchronize", "pending_value", "refresh_ple_row", "execute_tail")


def profiler_env(out: Path, programs: int, raw_log: bool = False) -> dict[str, str]:
    env = {"TT_METAL_DEVICE_PROFILER": "1", "TT_METAL_PROFILER_CPP_POST_PROCESS": "1", "TT_METAL_PROFILER_MID_RUN_DUMP": "1", "TTNN_OP_PROFILER": "1",
           "TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT": str(programs), "TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY": "1",
           "TT_METAL_PROFILER_DIR": str(out / "profiler"), "STRATA_ENGINE_PROFILE": "1"}
    if not raw_log:
        env["TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES"] = "1"     # no raw profile_log_device.csv; the per-op report stays (docstring)
    return env


class ProfilerOverflow(RuntimeError):
    """The profiler directory grew past its bound, or the disk is nearly full: the run stops."""


def dir_bytes(root: Path) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(root):
        for f in files:
            try:
                total += os.stat(os.path.join(dirpath, f)).st_size
            except OSError:
                pass
    return total


class ProfilerGuard:
    """Every read of the device profiler goes through `read`: it reads (ttnn.ReadDeviceProfiler), then checks the profiler directory's
    size and the free space of its file system, and raises ProfilerOverflow past `max_gb` or under `min_free_gb`. The raw log, when on, is
    written by a thread pool after the read returns (profiler.cpp:2518), so a check can see the previous read's growth: the bound holds to
    one read's worth."""

    def __init__(self, ttnn, root: Path, max_gb: float, min_free_gb: float, log=print):
        self.ttnn, self.root, self.max_bytes, self.min_free = ttnn, root, max_gb * 1e9, min_free_gb * 1e9
        self.log, self.reads, self.peak, self.stopped = log, 0, 0, None

    def check(self, why: str) -> None:
        size = dir_bytes(self.root) if self.root.exists() else 0
        free = shutil.disk_usage(self.root if self.root.exists() else self.root.parent).free
        self.peak = max(self.peak, size)
        if size > self.max_bytes or free < self.min_free:
            self.stopped = (f"after {why} (read {self.reads}): the profiler directory holds {size / 1e9:.1f} GB (bound {self.max_bytes / 1e9:.0f}), "
                            f"{free / 1e9:.0f} GB free (bound {self.min_free / 1e9:.0f})")
            self.log(f"PROFILER GUARD: {self.stopped}; stopping")
            raise ProfilerOverflow(self.stopped)

    def read(self, mesh, why: str) -> None:
        if self.stopped:
            raise ProfilerOverflow(self.stopped)
        self.ttnn.ReadDeviceProfiler(mesh)
        self.reads += 1
        self.check(why)

    def summary(self) -> dict:
        return {"reads": self.reads, "peak_gb": round(self.peak / 1e9, 3), "max_gb": self.max_bytes / 1e9, "min_free_gb": self.min_free / 1e9,
                "stopped": self.stopped}


def parse_window(spec: str | None) -> tuple[int, int] | None:
    """`A-B` -> (A, B), inclusive; None or `all` -> None (every replay)."""
    if not spec or spec == "all":
        return None
    a, _, b = spec.partition("-")
    lo, hi = int(a), int(b or a)
    if lo < 0 or hi < lo:
        raise ValueError(f"--drain-replays {spec!r}: want A-B with 0 <= A <= B")
    return lo, hi


def drain_before_replays(ttnn, driver_cls, guard: ProfilerGuard | None = None, window: tuple[int, int] | None = None,
                         log: list | None = None, request=lambda: 0) -> None:
    """Make the prefill driver (the demo's Qwen38ChunkPrefill, tools/qwen38_prefill_driver.py:462 `_replay_trace`) synchronize and read
    the device profiler before every trace replay, so each slab's ops fit the profiler's buffers by themselves (a 2048 slab is about
    12.8K ops; without this the driver replays every slab of a long prompt before the next progress call drains, and the buffers keep
    only the first few slabs). It serializes the host's one-slab-ahead prepare with the device: kernel times are unchanged, wall times
    are not. With `window` (A, B) only the replays A..B of each request (0-based, counted per `request()`) are drained; the others fill the
    buffers (and drop ops) as without the drain. `log` collects (request, index, trace, drained) per replay. Reads go through `guard`."""
    replay = driver_cls._replay_trace
    count: dict = {}

    def drained(self, trace_id, *, blocking):
        req = request()
        i = count.get(req, 0)
        count[req] = i + 1
        drain = window is None or window[0] <= i <= window[1]
        if log is not None:
            log.append((req, i, trace_id, drain))
        if drain:
            ttnn.synchronize_device(self.mesh)
            if guard is not None:
                guard.read(self.mesh, f"replay {i} of request {req}")
            else:
                ttnn.ReadDeviceProfiler(self.mesh)
        return replay(self, trace_id, blocking=blocking)
    drained.__wrapped__ = replay
    driver_cls._replay_trace = drained


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else None


def summarize_steps(calls: list[tuple[str, float, float]], token_times: list[float]) -> dict:
    """calls: (step, t0, t1) in order. Per token: the wait, the PLE refresh, the host time from the wait's return to the TAIL enqueue."""
    per = defaultdict(list)
    for name, a, b in calls:
        per[name].append((b - a) * 1e3)
    crit = []
    last_sync_end = None
    for name, a, b in calls:
        if name == "event_synchronize":
            last_sync_end = b
        elif name == "execute_tail" and last_sync_end is not None:
            crit.append((b - last_sync_end) * 1e3)
            last_sync_end = None
    periods = [(y - x) * 1e3 for x, y in zip(token_times, token_times[1:])]
    out = {"tokens": len(token_times), "ms_per_token_median": round(statistics.median(periods), 3) if periods else None,
           "ms_per_token_p90": round(pct(periods, 0.9), 3) if periods else None,
           "host_sync_to_tail_enqueue_ms_median": round(statistics.median(crit), 3) if crit else None,
           "host_sync_to_tail_enqueue_ms_p90": round(pct(crit, 0.9), 3) if crit else None, "steps_ms": {}}
    for k, v in per.items():
        out["steps_ms"][k] = {"n": len(v), "median": round(statistics.median(v), 3), "p90": round(pct(v, 0.9), 3), "max": round(max(v), 3)}
    return out


def trace_number(t) -> str:
    """`MeshTraceId(3)` (the chain's ids as Python prints them) or 3 -> "3", the CSV's METAL TRACE ID."""
    m = re.search(r"(\d+)", str(t))
    return m.group(1) if m else str(t)


def analyze_device_csv(path: Path, head_ids, tail_ids, ops_dir: Path | None = None) -> dict:
    """Per chip: device kernel ns by op over the HEAD/TAIL replays (median replay session), and per-replay totals. With `ops_dir`, also the
    per-op dump of every prefill trace (`prefill_op_dump`) under `prefill_ops`."""
    rows = list(csv.DictReader(path.open()))
    if not rows:
        return {"rows": 0}
    key_trace, key_sess, key_dev = "METAL TRACE ID", "METAL TRACE REPLAY SESSION ID", "DEVICE ID"
    key_dur = next(k for k in rows[0] if k.startswith("DEVICE KERNEL DURATION"))
    key_gap = next((k for k in rows[0] if k.startswith("OP TO OP LATENCY")), None)
    key_op = "OP NAME" if "OP NAME" in rows[0] else "OP CODE"

    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return 0.0
    kinds = {**{trace_number(t): "HEAD" for t in head_ids}, **{trace_number(t): "TAIL" for t in tail_ids}}
    by_replay = defaultdict(lambda: {"kernel_ns": 0.0, "gap_ns": 0.0, "ops": 0})
    by_op = defaultdict(lambda: defaultdict(lambda: {"n": 0, "kernel_ns": 0.0}))
    other_traces = defaultdict(int)
    for r in rows:
        t = (r.get(key_trace) or "").strip()
        kind = kinds.get(t)
        if kind is None:
            if t:
                other_traces[t] += 1
            continue
        dev = r.get(key_dev)
        rk = (dev, kind, t, r.get(key_sess))
        by_replay[rk]["kernel_ns"] += num(r.get(key_dur))
        by_replay[rk]["gap_ns"] += num(r.get(key_gap)) if key_gap else 0.0
        by_replay[rk]["ops"] += 1
        op = r.get(key_op) or "?"
        by_op[(dev, kind)][op]["n"] += 1
        by_op[(dev, kind)][op]["kernel_ns"] += num(r.get(key_dur))
    out: dict = {"rows": len(rows), "other_trace_rows": dict(other_traces), "chips": {}, "prefill": prefill_traces(rows, kinds, key_trace, key_sess, key_dev, key_dur, key_op, num)}
    for (dev, kind, _t, _s), v in by_replay.items():
        c = out["chips"].setdefault(str(dev), {"HEAD": [], "TAIL": []})
        c[kind].append(v)
    for dev, c in out["chips"].items():
        for kind in ("HEAD", "TAIL"):
            reps = c[kind]
            c[kind] = {"replays": len(reps),
                       "kernel_ms_median": round(statistics.median(x["kernel_ns"] for x in reps) / 1e6, 4) if reps else None,
                       "op_to_op_ms_median": round(statistics.median(x["gap_ns"] for x in reps) / 1e6, 4) if reps else None,
                       "ops_per_replay": round(statistics.median(x["ops"] for x in reps)) if reps else None}
        ops = []
        for kind in ("HEAD", "TAIL"):
            reps = max(1, c[kind]["replays"] or 1)
            for op, v in by_op[(dev, kind)].items():
                ops.append({"trace": kind, "op": op, "per_replay": round(v["n"] / reps, 2), "ms_per_replay": round(v["kernel_ns"] / reps / 1e6, 4),
                            "ccl": any(s in op for s in CCL)})
        ops.sort(key=lambda o: -o["ms_per_replay"])
        c["ops"] = ops[:60]
        c["ccl_ms_per_token"] = round(sum(o["ms_per_replay"] for o in ops if o["ccl"]), 4)
        c["all_ops_ms_per_token"] = round(sum(o["ms_per_replay"] for o in ops), 4)
    if ops_dir is not None:
        out["prefill_ops"] = prefill_op_dump(rows, kinds, ops_dir, key_trace, key_sess, key_dev, key_dur, key_gap, key_op, num)
    return out


OP_DUMP_COLUMNS = ("index", "call_count", "op", "cores", "kernel_ns", "op_to_op_ns", "sessions_holding")


def prefill_op_dump(rows, kinds, ops_dir: Path, key_trace, key_sess, key_dev, key_dur, key_gap, key_op, num) -> dict:
    """One replay of every prefill trace, op by op in GLOBAL CALL COUNT order, as `ops_dir/dev{D}-trace{T}.csv`; returns the per-trace summary.

    The trace's op set is the union of the call counts over its replay sessions (the profiler drops ops when its DRAM buffers fill). `ops_unseen`
    counts the call counts missing from the union inside its stride (ops no session kept), assuming a trace's ops take consecutive call counts
    (a capture records nothing else); the stride is the smallest call-count step inside any trace's union. A session holding the whole union with nothing unseen is complete; the dump is the last complete session,
    else the union with each op's median kernel and op-to-op ns over the sessions that hold it (`sessions_holding` per row), and its
    `kernel_ms` then lacks the unseen ops. `incomplete_sessions_missing_ops` counts each other session's missing ops against the stride. `op_to_op_ms_in_trace` leaves out the first op's latency (the time
    since the previous command, not part of the replay)."""
    ops_dir.mkdir(parents=True, exist_ok=True)
    replays = defaultdict(lambda: defaultdict(dict))            # (dev, trace) -> session -> call count -> row
    for r in rows:
        t = (r.get(key_trace) or "").strip()
        if not t or t in kinds:
            continue
        try:
            call = int(float(r.get("GLOBAL CALL COUNT") or ""))
        except ValueError:
            continue
        replays[(str(r.get(key_dev)), t)][r.get(key_sess)][call] = r
    # The call-count step of one op: the smallest step between the call counts of any trace's union (one stride for the whole CSV).
    steps = [b - a for sessions in replays.values() for u in [sorted(set().union(*(x.keys() for x in sessions.values())))]
             for a, b in zip(u, u[1:]) if b > a]
    stride = min(steps) if steps else 1
    out: dict = {}
    for (dev, t), sessions in sorted(replays.items(), key=lambda kv: (kv[0][0], (0, int(kv[0][1]), "") if kv[0][1].isdigit() else (1, 0, kv[0][1]))):
        union = sorted(set().union(*(s.keys() for s in sessions.values())))
        span = (union[-1] - union[0]) // stride + 1 if union else 0
        # complete: every op of the union and no call count unseen inside its stride (else no session can be shown whole)
        complete = [s for s, ops in sessions.items() if len(ops) == len(union) == span]
        incomplete = {s: span - len(ops) for s, ops in sessions.items() if s not in complete}
        table = []
        if complete:
            chosen = complete[-1]
            for call in union:
                r = sessions[chosen][call]
                table.append((call, r.get(key_op) or "?", r.get("CORE COUNT") or "", num(r.get(key_dur)), num(r.get(key_gap)) if key_gap else 0.0, 1))
        else:
            chosen = "union"
            for call in union:
                held = [s[call] for s in sessions.values() if call in s]
                table.append((call, held[0].get(key_op) or "?", held[0].get("CORE COUNT") or "",
                              statistics.median(num(r.get(key_dur)) for r in held),
                              statistics.median(num(r.get(key_gap)) for r in held) if key_gap else 0.0, len(held)))
        name = f"dev{dev}-trace{t}.csv"
        with (ops_dir / name).open("w", newline="") as h:
            w = csv.writer(h)
            w.writerow(OP_DUMP_COLUMNS)
            for i, (call, op, cores, k, g, n) in enumerate(table):
                w.writerow((i, call, op, cores, int(k), int(g), n))
        by_op = defaultdict(lambda: {"n": 0, "kernel_ns": 0.0, "op_to_op_ns": 0.0})
        for i, (_call, op, _cores, k, g, _n) in enumerate(table):
            by_op[op]["n"] += 1
            by_op[op]["kernel_ns"] += k
            by_op[op]["op_to_op_ns"] += g if i else 0.0
        out.setdefault(dev, {})[t] = {
            "file": name, "dumped": chosen, "ops": len(union), "ops_unseen": span - len(union), "sessions": {s: len(ops) for s, ops in sessions.items()},
            "complete_sessions": complete, "incomplete_sessions_missing_ops": incomplete,
            "kernel_ms": round(sum(x[3] for x in table) / 1e6, 4), "op_to_op_ms_in_trace": round(sum(x[4] for x in table[1:]) / 1e6, 4),
            "top_ops": sorted(({"op": op, "n": v["n"], "kernel_ms": round(v["kernel_ns"] / 1e6, 4), "op_to_op_ms": round(v["op_to_op_ns"] / 1e6, 4)}
                               for op, v in by_op.items()), key=lambda o: -o["kernel_ms"])[:25]}
    return out


def prefill_traces(rows, kinds, key_trace, key_sess, key_dev, key_dur, key_op, num) -> dict:
    """Per chip: the traces that are neither HEAD nor TAIL (the prefill slabs and chunks, the MTP passes), kernel time per replay and their
    top ops, and the ops run outside any trace."""
    per = defaultdict(lambda: defaultdict(lambda: {"kernel_ns": 0.0, "ops": 0}))
    ops = defaultdict(lambda: defaultdict(lambda: {"n": 0, "kernel_ns": 0.0}))
    untraced = defaultdict(lambda: defaultdict(lambda: {"n": 0, "kernel_ns": 0.0}))
    for r in rows:
        t = (r.get(key_trace) or "").strip()
        dev = str(r.get(key_dev))
        op = r.get(key_op) or "?"
        ns = num(r.get(key_dur))
        if not t:
            untraced[dev][op]["n"] += 1
            untraced[dev][op]["kernel_ns"] += ns
            continue
        if t in kinds:
            continue
        per[(dev, t)][r.get(key_sess)]["kernel_ns"] += ns
        per[(dev, t)][r.get(key_sess)]["ops"] += 1
        ops[(dev, t)][op]["n"] += 1
        ops[(dev, t)][op]["kernel_ns"] += ns
    out: dict = {}
    for (dev, t), sessions in per.items():
        reps = list(sessions.values())
        n = len(reps)
        top = sorted(({"op": op, "per_replay": round(v["n"] / n, 2), "ms_per_replay": round(v["kernel_ns"] / n / 1e6, 4), "ccl": any(c in op for c in CCL)}
                      for op, v in ops[(dev, t)].items()), key=lambda o: -o["ms_per_replay"])
        out.setdefault(dev, {"traces": {}, "untraced": {}})["traces"][t] = {
            "replays": n, "kernel_ms_total": round(sum(x["kernel_ns"] for x in reps) / 1e6, 3),
            "kernel_ms_median": round(statistics.median(x["kernel_ns"] for x in reps) / 1e6, 4),
            "ops_per_replay": round(statistics.median(x["ops"] for x in reps)), "top_ops": top[:25],
            "ccl_ms_per_replay": round(sum(o["ms_per_replay"] for o in top if o["ccl"]), 4)}
    for dev, by_op in untraced.items():
        c = out.setdefault(dev, {"traces": {}, "untraced": {}})
        c["untraced"] = {"ops": sum(v["n"] for v in by_op.values()), "kernel_ms": round(sum(v["kernel_ns"] for v in by_op.values()) / 1e6, 3),
                         "top_ops": sorted(({"op": op, "n": v["n"], "kernel_ms": round(v["kernel_ns"] / 1e6, 3)} for op, v in by_op.items()),
                                           key=lambda o: -o["kernel_ms"])[:25]}
    return out


def reanalyze(out: Path) -> int:
    """`--from-csv`: the device section of OUT/decode-profile.json (and OUT/prefill-ops) rebuilt from OUT's profiler CSV; the host timing and
    the request records are kept as they were."""
    report_path = out / "decode-profile.json"
    csv_path = out / "profiler" / ".logs" / "cpp_device_perf_report.csv"
    if not report_path.exists() or not csv_path.exists():
        print(f"--from-csv needs {report_path} and {csv_path}", file=sys.stderr)
        return 2
    report = json.loads(report_path.read_text())
    report["device"] = analyze_device_csv(csv_path, report.get("head_trace_ids", []), report.get("tail_trace_ids", []), ops_dir=out / "prefill-ops")
    report_path.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps(report["device"].get("prefill_ops", {}), indent=1)[:4000])
    return 0


def prompt_ids(by_name: dict, name: str, cut: int | None) -> list:
    """A prompt's ids: NAME (cut to --prompt-tokens if given) or NAME:N, its first N tokens."""
    base, _, n = name.partition(":")
    ids = by_name[base]["ids"]
    if n:
        if not n.isdigit() or not 0 < int(n) <= len(ids):
            raise SystemExit(f"--prompt-name {name}: N must be 1 .. {len(ids)}")
        return ids[: int(n)]
    return ids[:cut] if cut else ids


def time_items(cls) -> None:
    """--time-items: Qwen38ChunkPrefill.run with time_each_chunk=True (blocking replays, each timed; qwen38_prefill_driver.py:529,
    :742-753)."""
    run = cls.run

    def run_timed(self, *a, **k):
        k["time_each_chunk"] = True
        return run(self, *a, **k)
    cls.run = run_timed


def replay_items(t: dict) -> list:
    """The prefill's replays in order from the driver's timing with time_each_chunk: slabs (their forms and accepted rows), then the
    128-row chunks, then the 32-row chunks (prefill_plan's order, qwen38_prefill_driver.py:186-193): kind, rows, accepted, start, ms."""
    out, pos = [], int(t.get("alignment_steps") or 0)
    for rows, acc, ms in zip(t.get("slab_sizes") or [], t.get("slab_accepts") or [], t.get("slab_replay_ms") or []):
        out.append({"kind": "slab", "rows": int(rows), "accepted": int(acc), "start": pos, "ms": round(ms, 3)})
        pos += int(acc)
    for ms in t.get("long_chunk_replay_ms") or []:
        out.append({"kind": "long", "rows": 128, "accepted": 128, "start": pos, "ms": round(ms, 3)})
        pos += 128
    short = t.get("chunk_replay_ms") or []
    for i, ms in enumerate(short):
        acc = int(t.get("tail_rows") or 32) if i == len(short) - 1 and t.get("tail_rows") else 32
        out.append({"kind": "short", "rows": 32, "accepted": acc, "start": pos, "ms": round(ms, 3)})
        pos += acc
    return out


HANDOFF_STEPS = ("_handoff", "_demo_host", "images_from_demo", "_first_state")


def time_handoff(ttnn, resident, sink: dict, chain=None, in_flow: dict | None = None) -> list:
    """--time-handoff: the resident's start step by step into `sink` (ms; the caller takes and clears it per request). model._page_copy
    is followed by a synchronize, so the GDN copies' device time is theirs and not the next host read's; ttnn.copy_host_to_device_tensor
    and ttnn.from_torch are summed while the start runs (ms and calls). With `chain` and `in_flow` (a flag the caller holds on while the
    resident flow runs a request): the demo's chain.reset_and_seed summed while the flow runs (`demo_reset`: prefill_external's reset
    before the driver's clock, in after_driver_ms; not the session's own reset after a request). Returns the steps wrapped (a step the
    resident or the chain does not have is skipped)."""
    active = {"on": False}

    def timed(obj, name, sync=False) -> bool:
        fn = getattr(obj, name, None)
        if fn is None:
            return False

        def run(*a, **k):
            t0 = time.monotonic()
            try:
                out = fn(*a, **k)
                if sync:
                    ttnn.synchronize_device(resident.mesh)
                return out
            finally:
                sink[name] = round(sink.get(name, 0.0) + (time.monotonic() - t0) * 1e3, 3)
        setattr(obj, name, run)
        return True
    steps = [n for n in HANDOFF_STEPS if timed(resident, n)]
    model = getattr(resident, "model", None)
    if model is not None and timed(model, "_page_copy", sync=True):
        steps.append("model._page_copy")
    upload = ttnn.copy_host_to_device_tensor

    def upload_timed(*a, **k):
        if not active["on"]:
            return upload(*a, **k)
        t0 = time.monotonic()
        try:
            return upload(*a, **k)
        finally:
            sink["uploads"] = round(sink.get("uploads", 0.0) + (time.monotonic() - t0) * 1e3, 3)
            sink["upload_calls"] = sink.get("upload_calls", 0) + 1
    ttnn.copy_host_to_device_tensor = upload_timed
    convert = ttnn.from_torch

    def from_torch_timed(*a, **k):
        if not active["on"]:
            return convert(*a, **k)
        t0 = time.monotonic()
        try:
            return convert(*a, **k)
        finally:
            sink["from_torch"] = round(sink.get("from_torch", 0.0) + (time.monotonic() - t0) * 1e3, 3)
            sink["from_torch_calls"] = sink.get("from_torch_calls", 0) + 1
    ttnn.from_torch = from_torch_timed
    extra = []
    reset = getattr(chain, "reset_and_seed", None) if chain is not None and in_flow is not None else None
    if reset is not None:
        def reset_timed(*a, **k):
            if not in_flow["on"]:
                return reset(*a, **k)
            t0 = time.monotonic()
            try:
                return reset(*a, **k)
            finally:
                sink["demo_reset"] = round(sink.get("demo_reset", 0.0) + (time.monotonic() - t0) * 1e3, 3)
                sink["demo_reset_calls"] = sink.get("demo_reset_calls", 0) + 1
        chain.reset_and_seed = reset_timed
        extra.append("demo_reset")
    start = resident.start

    def start_timed(*a, **k):
        active["on"] = True
        t0 = time.monotonic()
        try:
            return start(*a, **k)
        finally:
            active["on"] = False
            sink["start"] = round((time.monotonic() - t0) * 1e3, 3)
    resident.start = start_timed
    return ["start", *steps, "uploads", "from_torch", *extra]


def main(argv: list[str]) -> int:
    if "--" in argv:
        i = argv.index("--")
        own, engine_argv = argv[:i], argv[i + 1:]
    else:
        own, engine_argv = argv, []
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt-ids", default=str(Path(os.environ.get("STRATA_DATA", ROOT.parent / "strata-data")) / "ref" / "speed-prompts-code-review.jsonl"))
    ap.add_argument("--prompt-name", default="code-review-1000-r0")
    ap.add_argument("--prompt-tokens", type=int, default=None, help="cut the prompt to this many tokens (short prompts keep the profiler's program count down)")
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--device-profiler", action="store_true")
    ap.add_argument("--programs", type=int, default=20000, help="TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT (DRAM reserved: about 4.8 KB per program per DRAM channel)")
    ap.add_argument("--from-csv", action="store_true", help="no device: redo the device analysis and the per-op dump from OUT's saved profiler CSV and report")
    ap.add_argument("--block-labels", action="store_true",
                    help="P1 RP0 D1: record which demo call dispatched every device op (tt/tools/prefill_blocks.py install) into OUT/block-labels.json, "
                         "for prefill_blocks.py analyze")
    ap.add_argument("--drain-each-progress", action="store_true",
                    help="with --device-profiler: read the device profiler at every prefill progress call, so a long prompt's later slabs are not "
                         "dropped when the profiler's buffers fill (it adds host time between slabs, not kernel time)")
    ap.add_argument("--drain-each-replay", action="store_true",
                    help="with --device-profiler: synchronize and read the device profiler before every prefill trace replay (drain_before_replays), "
                         "so every slab of a long prompt is captured whole (kernel times unchanged, wall times not)")
    ap.add_argument("--drain-replays", default="all",
                    help="with --drain-each-replay: only before replays A-B of each request (0-based; the report's profiler.replays lists them)")
    ap.add_argument("--raw-log", action="store_true",
                    help="with --device-profiler: keep tt-metal's raw profile_log_device.csv (one line per marker: gigabytes per slab)")
    ap.add_argument("--profiler-max-gb", type=float, default=20.0, help="stop when the profiler directory exceeds this (ProfilerGuard)")
    ap.add_argument("--min-free-gb", type=float, default=50.0, help="stop when the profiler directory's file system has less free space")
    ap.add_argument("--time-items", action="store_true",
                    help="every prefill replay blocking and timed (the driver's time_each_chunk): resident_flow.items per request")
    ap.add_argument("--time-handoff", action="store_true",
                    help="the resident's start (the hand-off from the demo's state) step by step: resident_flow.start_ms per request")
    ns = ap.parse_args(own)
    if (ns.time_items or ns.time_handoff) and ns.device_profiler:
        ap.error("--time-items / --time-handoff are host timing: not with --device-profiler")
    window = parse_window(ns.drain_replays)
    out = Path(ns.out)
    out.mkdir(parents=True, exist_ok=True)
    if ns.from_csv:
        return reanalyze(out)

    import engine_main as M
    import host_profiles as H
    ens = M.build_parser().parse_args(["--serve", *engine_argv])
    ens.hardware_profile = ens.hardware_profile or H.detect().name
    ens.checkpoint = ens.checkpoint or str(M.paths.CHECKPOINT)
    if ns.device_profiler:
        for k, v in profiler_env(out, ns.programs, ns.raw_log).items():
            os.environ[k] = v
    M.pin_cpus(ens)
    M.demo_environment(ens)

    by_name = {json.loads(l)["name"]: json.loads(l) for l in Path(ns.prompt_ids).read_text().splitlines() if l.strip()}
    names = [n for n in ns.prompt_name.split(",") if n]                  # several names (P1 RP0 D2): two requests each, in one engine start
    if ns.device_profiler and len(names) > 1:
        ap.error("--device-profiler takes one prompt")
    prompts = {n: prompt_ids(by_name, n, ns.prompt_tokens) for n in names}
    ids = prompts[names[0]]

    from engine_backend import GenRequest
    import engine_demo
    from engine_demo import DemoBackend
    labeler = None
    if ns.block_labels:
        # the labels go in after the engine's environment check (it refuses an earlier ttnn import) and before the chain captures its traces
        import importlib
        import prefill_blocks
        check_env = engine_demo.DeviceRuntime._check_env

        def check_env_then_label(self):
            nonlocal labeler
            check_env(self)
            import ttnn as _ttnn_mod
            labeler = prefill_blocks.install(importlib.import_module, _ttnn_mod)
        engine_demo.DeviceRuntime._check_env = check_env_then_label
    backend = DemoBackend(ens)
    log_lines = []
    t_open = time.monotonic()
    info = backend.start(lambda m: (log_lines.append(m), print(m, flush=True)))
    report: dict = {"engine_args": engine_argv, "info": info, "start_s": round(time.monotonic() - t_open, 1), "prompt": ns.prompt_name,
                    "prompt_tokens": len(ids), "tokens": ns.tokens, "device_profiler": ns.device_profiler}
    chain = backend.session.chain
    start_ms: dict = {}
    in_flow = {"on": False}               # --time-handoff: on while the resident flow runs a request (the demo's reset inside it)
    if ns.time_items:
        import importlib as _il
        time_items(_il.import_module(f"{M.paths.DEMO_PKG}.tools.qwen38_prefill_driver").Qwen38ChunkPrefill)
    if ns.time_handoff:
        import ttnn as _ttnn
        resident = getattr(getattr(backend, "flow", None), "resident", None)
        if resident is None:
            ap.error("--time-handoff needs --decode resident or resident-mtp (the resident's start is the hand-off)")
        report["handoff_steps"] = time_handoff(_ttnn, resident, start_ms, chain=chain, in_flow=in_flow)
    calls: list[tuple[str, float, float]] = []

    def wrap(obj, name):
        fn = getattr(obj, name, None)
        if fn is None:
            return

        def timed(*a, **k):
            t0 = time.monotonic()
            try:
                return fn(*a, **k)
            finally:
                calls.append((name, t0, time.monotonic()))
        setattr(obj, name, timed)
    for s in STEPS:
        wrap(chain, s)
    completions: list[dict] = []
    session_complete = backend.session.complete

    def complete(*a, **k):
        c = session_complete(*a, **k)
        completions.append(c.as_dict() if hasattr(c, "as_dict") else {})
        return c
    backend.session.complete = complete
    flow_results: list[dict] = []
    flow = getattr(backend, "flow", None)
    if flow is not None:                                     # --decode resident(-mtp): the request goes prefill_external -> hand-off -> resident decode
        flow_run = flow.run

        def run(*a, **k):
            import dataclasses
            in_flow["on"] = True
            try:
                r = flow_run(*a, **k)
            finally:
                in_flow["on"] = False
            timing = getattr(getattr(r, "prefill", None), "timing", None)
            wall = getattr(timing, "wall_ms", None)
            flow_results.append({"prefill_s": round(r.prefill_seconds, 4), "decode_s": round(r.decode_seconds, 4), "prefill_mode": r.prefill_mode,
                                 "driver_timing": dataclasses.asdict(timing) if dataclasses.is_dataclass(timing) else None,
                                 # the resident's start (the R6/R7 hand-off) and what else prefill_external does beyond the driver's wall time
                                 "after_driver_ms": round(r.prefill_seconds * 1e3 - wall, 3) if wall is not None else None})
            if ns.time_items and dataclasses.is_dataclass(timing):
                flow_results[-1]["items"] = replay_items(dataclasses.asdict(timing))
            if ns.time_handoff:
                flow_results[-1]["start_ms"] = dict(start_ms)
                start_ms.clear()
            return r
        flow.run = run
    import ttnn
    guard = ProfilerGuard(ttnn, out / "profiler", ns.profiler_max_gb, ns.min_free_gb) if ns.device_profiler else None
    replays: list = []
    current = {"request": 0}
    if ns.drain_each_replay and ns.device_profiler:                    # P1 RP0 D1: one complete slab near 30K (after the start's own replays)
        import importlib as _importlib
        drain_before_replays(ttnn, _importlib.import_module(f"{M.paths.DEMO_PKG}.tools.qwen38_prefill_driver").Qwen38ChunkPrefill,
                             guard, window, replays, lambda: current["request"])
    report["head_trace_ids"] = list(getattr(chain, "head_trace_ids", []) or [])
    report["tail_trace_ids"] = list(getattr(chain, "tail_trace_ids", []) or [])

    if guard is not None:
        try:
            guard.read(chain.mesh, "the start-up")           # drain the start-up programs (the replay)
        except ProfilerOverflow:
            pass                                             # the loop below sees guard.stopped and runs no request

    class Hk:
        def __init__(self):
            self.times = []
            self.t0 = time.monotonic()
            self.progress = []

        def on_progress(self, done, total):
            self.progress.append((round(time.monotonic() - self.t0, 4), done, total))
            if ns.drain_each_progress and guard is not None:
                guard.read(chain.mesh, f"progress {done}/{total}")

        def on_token(self, t):
            self.times.append(time.monotonic())

        def should_stop(self):
            return None
    try:
        if guard is not None and guard.stopped:
            raise ProfilerOverflow(guard.stopped)
        for name in names:
            ids = prompts[name]
            target = report if len(names) == 1 else report.setdefault("by_prompt", {}).setdefault(name, {"prompt_tokens": len(ids)})
            for rep in range(2):                             # the first request warms; the second is measured
                current["request"] = rep
                if labeler is not None:
                    labeler.request = rep
                calls.clear()
                hk = Hk()
                res = backend.generate(GenRequest(max_new=ns.tokens, ids=list(ids), sampling=None, keys={}), hk)
                target[f"request_{rep}"] = {"finish": res.finish, "drafts_accepted": res.drafts_accepted, "drafts_offered": res.drafts_offered,
                                            "demo": completions[-1] if completions else None, "resident_flow": flow_results[-1] if flow_results else None,
                                            "prefill_progress_s": hk.progress,
                                            "first_token_s": round(hk.times[0] - hk.t0, 4) if hk.times else None,
                                            **summarize_steps(calls, hk.times)}
                backend.session.reset()
        if guard is not None:
            guard.read(chain.mesh, "the end")
            csv_path = out / "profiler" / ".logs" / "cpp_device_perf_report.csv"
            report["device"] = (analyze_device_csv(csv_path, report["head_trace_ids"], report["tail_trace_ids"], ops_dir=out / "prefill-ops")
                                if csv_path.exists() else {"missing": str(csv_path)})
    except ProfilerOverflow as e:
        report["error"] = f"stopped by the profiler guard: {e}"
    finally:
        if guard is not None:
            report["profiler"] = {**guard.summary(), "raw_log": ns.raw_log, "drain_replays": ns.drain_replays, "replays": replays}
        report["close_errors"] = backend.close()
        (out / "decode-profile.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
        if labeler is not None:
            (out / "block-labels.json").write_text(json.dumps(labeler.dump()) + "\n")
    r = report.get("request_1", {})
    print(json.dumps({"ms_per_token_median": r.get("ms_per_token_median"), "host_sync_to_tail_enqueue_ms_median": r.get("host_sync_to_tail_enqueue_ms_median"),
                      "steps": r.get("steps_ms"), "profiler": {k: v for k, v in report.get("profiler", {}).items() if k != "replays"},
                      "error": report.get("error")}, indent=1))
    return 5 if report.get("error") else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
