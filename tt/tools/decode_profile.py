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
The engine refuses the profiler variables; this tool sets `STRATA_ENGINE_PROFILE=1`, the only way past that check (tt/engine/engine_demo.py).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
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


def profiler_env(out: Path, programs: int) -> dict[str, str]:
    return {"TT_METAL_DEVICE_PROFILER": "1", "TT_METAL_PROFILER_CPP_POST_PROCESS": "1", "TT_METAL_PROFILER_MID_RUN_DUMP": "1", "TTNN_OP_PROFILER": "1",
            "TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT": str(programs), "TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY": "1",
            "TT_METAL_PROFILER_DIR": str(out / "profiler"), "STRATA_ENGINE_PROFILE": "1"}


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


def analyze_device_csv(path: Path, head_ids, tail_ids) -> dict:
    """Per chip: device kernel ns by op over the HEAD/TAIL replays (median replay session), and per-replay totals."""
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
    ns = ap.parse_args(own)
    out = Path(ns.out)
    out.mkdir(parents=True, exist_ok=True)

    import engine_main as M
    import host_profiles as H
    ens = M.build_parser().parse_args(["--serve", *engine_argv])
    ens.hardware_profile = ens.hardware_profile or H.detect().name
    ens.checkpoint = ens.checkpoint or str(M.paths.CHECKPOINT)
    if ns.device_profiler:
        for k, v in profiler_env(out, ns.programs).items():
            os.environ[k] = v
    M.pin_cpus(ens)
    M.demo_environment(ens)

    prompt = next(json.loads(l) for l in Path(ns.prompt_ids).read_text().splitlines() if l.strip() and json.loads(l)["name"] == ns.prompt_name)
    ids = prompt["ids"][: ns.prompt_tokens] if ns.prompt_tokens else prompt["ids"]

    from engine_backend import GenRequest
    from engine_demo import DemoBackend
    backend = DemoBackend(ens)
    log_lines = []
    t_open = time.monotonic()
    info = backend.start(lambda m: (log_lines.append(m), print(m, flush=True)))
    report: dict = {"engine_args": engine_argv, "info": info, "start_s": round(time.monotonic() - t_open, 1), "prompt": ns.prompt_name,
                    "prompt_tokens": len(ids), "tokens": ns.tokens, "device_profiler": ns.device_profiler}
    chain = backend.session.chain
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
    report["head_trace_ids"] = list(getattr(chain, "head_trace_ids", []) or [])
    report["tail_trace_ids"] = list(getattr(chain, "tail_trace_ids", []) or [])

    import ttnn
    if ns.device_profiler:
        ttnn.ReadDeviceProfiler(chain.mesh)                  # drain the start-up programs (the replay)

    class Hk:
        def __init__(self):
            self.times = []
            self.t0 = time.monotonic()
            self.progress = []

        def on_progress(self, done, total):
            self.progress.append((round(time.monotonic() - self.t0, 4), done, total))

        def on_token(self, t):
            self.times.append(time.monotonic())

        def should_stop(self):
            return None
    try:
        for rep in range(2):                                 # the first request warms; the second is measured
            calls.clear()
            hk = Hk()
            res = backend.generate(GenRequest(max_new=ns.tokens, ids=list(ids), sampling=None, keys={}), hk)
            report[f"request_{rep}"] = {"finish": res.finish, "drafts_accepted": res.drafts_accepted, "drafts_offered": res.drafts_offered,
                                        "demo": completions[-1] if completions else None, "prefill_progress_s": hk.progress,
                                        "first_token_s": round(hk.times[0] - hk.t0, 4) if hk.times else None,
                                        **summarize_steps(calls, hk.times)}
            backend.session.reset()
        if ns.device_profiler:
            ttnn.ReadDeviceProfiler(chain.mesh)
            csv_path = out / "profiler" / ".logs" / "cpp_device_perf_report.csv"
            report["device"] = analyze_device_csv(csv_path, report["head_trace_ids"], report["tail_trace_ids"]) if csv_path.exists() else {"missing": str(csv_path)}
    finally:
        report["close_errors"] = backend.close()
        (out / "decode-profile.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    r = report.get("request_1", {})
    print(json.dumps({"ms_per_token_median": r.get("ms_per_token_median"), "host_sync_to_tail_enqueue_ms_median": r.get("host_sync_to_tail_enqueue_ms_median"),
                      "steps": r.get("steps_ms")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
