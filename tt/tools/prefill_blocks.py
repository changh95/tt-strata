#!/usr/bin/env python3
"""Per-block device time of the demo's prefill slabs (P1 RP0, D1; docs/tt/prefill-redesign-plan.md §1).

Two parts:

1. `install(...)`, used on the device run by `tt/tools/decode_profile.py --block-labels FILE`.
   - It wraps the demo methods in `WRAPS` so that every call records the device-op ids it dispatched: `[first, end)` of
     `ttnn._ttnn.get_device_operation_id()` (ttnn/cpp/ttnn-nanobind/__init__.cpp:386-389; each op takes the next id as its program's runtime
     id, ttnn/api/ttnn/device_operation.hpp:200-203).
   - It also records each trace capture's id range and every trace replay in host order: `ttnn.begin_trace_capture` /
     `end_trace_capture` (ttnn-nanobind/operations/trace.cpp:48-80, demo ttnn/model.py:2174-2192) and `ttnn._ttnn_execute_trace` (demo
     tools/qwen38_prefill_driver.py:465).
   - A trace replays the programs captured, with their capture-time ids, so the labels of the capture name the ops of every replay.

2. `analyze(...)`, on the CPU: `prefill_blocks.py analyze --csv cpp_device_perf_report.csv --labels FILE --out blocks.json`.
   - It reads the profiler's per-op rows of every trace replay. GLOBAL CALL COUNT is `(runtime id << 10) | device id`
     (tt_metal/impl/profiler/tt_metal_profiler.cpp:1174-1191).
   - It matches each op to the innermost labelled call that dispatched it, and sums the kernel time per block, per op category and per
     replay session.
   - Sessions map to requests and context positions through the recorded replay order.

The labels are host-side only: nothing in the demo or the device programs changes, and the kernel times are the profiler's.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import functools
import json
import sys
from collections import defaultdict
from pathlib import Path

PKG = "models.demos.blackhole.qwen38_flash_next"

# (module under PKG, class, method, label). Methods missing in the demo are skipped and reported (`Labeler.missing`).
WRAPS = [
    ("ttnn.layer", "Qwen38TTNNDecoderLayer", "forward_chunk_generic", "layer"),          # layer.py:1395
    ("ttnn.layer", "Qwen38TTNNDecoderLayer", "_inject_ple_slab", "ple"),                 # layer.py:1319
    ("ttnn.layer", "Qwen38TTNNDecoderLayer", "_inject_ple_chunk_hook", "ple"),           # layer.py:1428 (p1-slab-ple 0002, --prefill-ple every)
    ("ttnn.ple", "Qwen38TTNNPLE", "inject_rows", "ple"),                                 # ple.py:1514
    ("ttnn.ple", "Qwen38TTNNPLE", "commit_rows", "ple"),                                 # ple.py:1541
    ("ttnn.ple", "Qwen38TTNNPLE", "commit_rows_full", "ple"),                            # ple.py:1723
    ("ttnn.gr", "Qwen38TTNNGatedResidual", "read_rows", "gr.read"),                      # gr.py:766
    ("ttnn.gr", "Qwen38TTNNGatedResidual", "write_rows", "gr.write"),                    # gr.py:1048
    ("ttnn.gdn", "Qwen38TTNNGDN", "forward_rows", "gdn"),                                # gdn.py:3007
    ("ttnn.gdn", "Qwen38TTNNGDN", "commit_rows", "gdn.commit"),                          # gdn.py:3143
    ("ttnn.gdn", "Qwen38TTNNGDN", "commit_rows_full", "gdn.commit"),                     # gdn.py:3216
    ("ttnn.gdn", "Qwen38TTNNGDN", "_conv_window_rows", "gdn.conv"),                      # gdn.py:2561
    ("ttnn.qsa", "Qwen38TTNNQSA", "forward_chunk_generic", "qsa"),                       # qsa.py:6112
    ("ttnn.qsa", "Qwen38TTNNQSA", "_all_gather_hidden_rows", "qsa.gather"),
    ("ttnn.qsa", "Qwen38TTNNQSA", "_index_projection_rows", "qsa.index_proj"),
    ("ttnn.qsa", "Qwen38TTNNQSA", "_write_compressed_index_chunk", "qsa.cache_write"),
    ("ttnn.qsa", "Qwen38TTNNQSA", "_sparse_indices_slab", "qsa.indexer"),
    ("ttnn.qsa", "Qwen38TTNNQSA", "_sparse_indices_slab_demo", "qsa.indexer"),             # tt/patches/p1-slab-indexer (RP3b): the demo's own
    ("ttnn.qsa", "Qwen38TTNNQSA", "_slab_indexer_hook_rows", "qsa.indexer"),               # tt/patches/p1-slab-indexer (RP3b): the hook's
    ("ttnn.qsa", "Qwen38TTNNQSA", "_score_blocks_chunk", "qsa.indexer"),
    ("ttnn.qsa", "Qwen38TTNNQSA", "_materialize_rows_chunk", "qsa.indexer"),
    ("ttnn.qsa", "Qwen38TTNNQSA", "_main_projection_rows", "qsa.proj"),
    ("ttnn.qsa", "Qwen38TTNNQSA", "_write_packed_kv_chunk", "qsa.cache_write"),
    ("ttnn.qsa", "Qwen38TTNNQSA", "_sparse_value_attention_rows", "qsa.attention"),
    ("ttnn.qsa", "Qwen38TTNNQSA", "_slab_qsa_hook_rows", "qsa.slab"),                  # qsa.py:6016, tt/patches/p1-slab-qsa (RP3a)
    ("ttnn.qsa", "Qwen38TTNNQSA", "_project_output_rows", "qsa.out_proj"),
    ("ttnn.moe", "Qwen38TTNNMoE", "forward", "moe"),                                     # moe.py:1750
    ("ttnn.moe", "Qwen38TTNNMoE", "_all_gather_hidden", "moe.gather"),
    ("ttnn.moe", "Qwen38TTNNMoE", "_dense_composite", "moe.router"),
    ("ttnn.moe", "Qwen38TTNNMoE", "_route", "moe.router"),
    ("ttnn.moe", "Qwen38TTNNMoE", "_shared_partial", "moe.shared"),
    ("ttnn.moe", "Qwen38TTNNMoE", "_routed_local_sum", "moe.routed"),
    ("ttnn.moe", "Qwen38TTNNMoE", "_routed_partial", "moe.routed"),
    ("ttnn.moe", "Qwen38TTNNMoE", "_moe_compute", "moe.compute"),                        # moe.py:890
    ("ttnn.moe", "Qwen38TTNNMoE", "_routed_partial_hook", "moe.slab"),                   # moe.py:1512, tt/patches/p1-slab-moe (RP1)
    ("ttnn.mtp_v2", "Qwen38TTNNMTPChunkExtension", "forward_slab_rows", "mtp"),          # mtp_v2.py:3144 (the MTP layer's slab rows)
    ("ttnn.mtp_v2", "Qwen38TTNNMTPChunkExtension", "forward_chunk_rows", "mtp"),         # its 32- and 128-row chunks
]

# The plan's blocks (prefill-redesign-plan.md §1), from the innermost label of an op's dispatching call.
BLOCK_OF_LABEL = {
    "ple": "ple", "gr.attn.read": "hc", "gr.attn.write": "hc", "gr.mlp.read": "hc", "gr.mlp.write": "hc", "gr.read": "hc", "gr.write": "hc",
    "gdn": "gdn", "gdn.commit": "gdn", "gdn.conv": "gdn",
    "qsa": "qsa.other", "qsa.gather": "qsa.proj", "qsa.index_proj": "qsa.proj", "qsa.proj": "qsa.proj", "qsa.out_proj": "qsa.proj",
    "qsa.cache_write": "qsa.cache_write", "qsa.indexer": "qsa.indexer", "qsa.attention": "qsa.attention",
    "moe": "moe.reduce", "moe.gather": "moe.reduce", "moe.router": "moe.router_shared", "moe.shared": "moe.router_shared",
    "moe.routed": "moe.combine", "moe.compute": "moe.compute",
    "moe.slab": "moe.slab", "qsa.slab": "qsa.slab",            # the serving drop-ins' calls (RP1's slab MoE, RP3a's slab QSA)
    "layer": "layer.other",
}
BLOCK_ORDER = ("moe.slab", "moe.compute", "moe.combine", "moe.reduce", "moe.router_shared", "hc", "qsa.slab", "qsa.attention", "qsa.indexer",
               "qsa.proj", "qsa.cache_write", "qsa.other", "gdn", "ple", "mtp", "layer.other", "outside")

_LAYOUT = ("Slice", "Concat", "Tilize", "Untilize", "Transpose", "Permute", "Reshape", "Typecast", "Copy", "Clone", "Pad", "FillPad",
           "ShardedToInterleaved", "InterleavedToSharded", "Repeat", "MeshPartition")
_CCL = ("AllGather", "ReduceScatter", "AllReduce", "AllBroadcast", "AllToAll", "PointToPoint", "Send", "Recv", "MeshBroadcast")
_REDUCE = ("FastReduce", "DeepseekMoEFastReduce", "Reduce", "MorehSum", "TopK", "Topk")
_ATTN = ("SparseSDPA", "SDPA", "IndexerScore", "ChunkGdn", "UpdatePaddedKvCache", "PagedFillCache", "RotaryEmbedding")


def op_category(op: str) -> str:
    """The kind of an op by its name (the profiler's OP NAME)."""
    name = op.removesuffix("DeviceOperation").removesuffix("Operation")
    if name.startswith("MoECompute"):
        return "moe_compute"
    if name.startswith("Matmul"):
        return "matmul"
    if any(name.startswith(p) for p in _CCL):
        return "collective"
    if any(name.startswith(p) for p in _ATTN):
        return "attention"
    if any(name.startswith(p) for p in _REDUCE):
        return "reduce"
    if any(name.startswith(p) for p in _LAYOUT):
        return "layout"
    if name.startswith(("LayerNorm", "Softmax", "RMSNorm", "GroupNorm")):
        return "norm"
    if name.startswith(("BinaryNg", "Binary", "Unary", "Ternary")):
        return "eltwise"
    if name.startswith("GenericOp"):
        return "generic"
    return "other"


def runtime_id(global_call_count: int) -> int:
    """The op's runtime id from the profiler's GLOBAL CALL COUNT: `(base program id << 10) | device id`, MSB = host fallback
    (tt_metal_profiler.cpp:1174-1191)."""
    return (int(global_call_count) & 0x7FFFFFFF) >> 10


# ---- recording (device run) -------------------------------------------------------------------------------------------------------------
class Labeler:
    """Records labelled id intervals, trace captures and replays. `get_id()` returns the next device-op id."""

    def __init__(self, get_id):
        self.get_id = get_id
        self.intervals: list[list] = []          # [start, end, depth, path]
        self.captures: list[dict] = []
        self.replays: list[dict] = []
        self.stack: list[dict] = []
        self.request: int | None = None
        self.missing: list[str] = []
        self.installed: list[str] = []
        self._open_captures: dict = {}

    def path(self, label: str) -> str:
        return "/".join([f["name"] for f in self.stack] + [label])

    def call(self, label: str, fn, args, kwargs, *, frame_extra=None):
        frame = {"name": label, **(frame_extra or {})}
        start = self.get_id()
        self.stack.append(frame)
        try:
            return fn(*args, **kwargs)
        finally:
            self.stack.pop()
            end = self.get_id()
            if end > start:
                self.intervals.append([start, end, len(self.stack), "/".join([f["name"] for f in self.stack] + [frame["name"]])])

    def enclosing_layer(self):
        for f in reversed(self.stack):
            if "layer_obj" in f:
                return f["layer_obj"]
        return None

    def wrap_method(self, cls, method: str, label: str, cls_name: str | None = None) -> bool:
        cls_name = cls_name or cls.__name__
        original = cls.__dict__.get(method)
        if original is None or isinstance(original, (staticmethod, classmethod, property)):
            self.missing.append(f"{cls_name}.{method}")
            return False
        labeler = self

        if label == "layer":
            def wrapped(self, *args, **kwargs):
                # forward_chunk_generic(self, residual_rows, generic_state, chunk_state, ...) (layer.py:1395-1399)
                chunk_state = kwargs.get("chunk_state", args[2] if len(args) > 2 else None)
                rows = getattr(chunk_state, "rows", None)
                name = f"L{getattr(self, 'layer_index', '?')}:r{rows}"
                return labeler.call(name, original, (self,) + args, kwargs, frame_extra={"layer_obj": self, "rows": rows})
        elif label in ("gr.read", "gr.write"):
            def wrapped(self, *args, **kwargs):
                layer = labeler.enclosing_layer()
                role = "attn" if layer is not None and getattr(layer, "attention_gr", None) is self else "mlp" if layer is not None else None
                name = label if role is None else f"gr.{role}.{label.split('.')[1]}"
                return labeler.call(name, original, (self,) + args, kwargs)
        else:
            def wrapped(self, *args, **kwargs):
                return labeler.call(label, original, (self,) + args, kwargs)
        wrapped.__wrapped__ = original
        setattr(cls, method, wrapped)
        self.installed.append(f"{cls_name}.{method}")
        return True

    def wrap_trace_api(self, ttnn) -> None:
        labeler = self
        begin, end = ttnn.begin_trace_capture, ttnn.end_trace_capture
        execute = getattr(ttnn, "_ttnn_execute_trace", None) or ttnn.execute_trace

        # functools.wraps keeps each binding's doc: the demo reads `_ttnn_execute_trace`'s signature line to check its blocking keyword
        # (tools/resident_decode.py:167, 183-184)
        @functools.wraps(begin)
        def begin_trace_capture(*a, **k):
            start = labeler.get_id()
            trace = begin(*a, **k)
            labeler._open_captures[int(trace)] = start
            return trace

        @functools.wraps(end)
        def end_trace_capture(mesh, trace, *a, **k):
            out = end(mesh, trace, *a, **k)
            t = int(trace)
            labeler.captures.append({"trace": t, "start": labeler._open_captures.pop(t, None), "end": labeler.get_id()})
            return out

        @functools.wraps(execute)
        def execute_trace(mesh, trace, *a, **k):
            labeler.replays.append({"trace": int(trace), "request": labeler.request})
            return execute(mesh, trace, *a, **k)

        ttnn.begin_trace_capture, ttnn.end_trace_capture = begin_trace_capture, end_trace_capture
        ttnn._ttnn_execute_trace = execute_trace
        if getattr(ttnn, "execute_trace", None) is execute:
            ttnn.execute_trace = execute_trace

    def dump(self) -> dict:
        return {"intervals": self.intervals, "captures": self.captures, "replays": self.replays, "installed": self.installed, "missing": self.missing}


def install(import_module, ttnn, get_id=None) -> Labeler:
    """Wraps the demo methods of WRAPS and the trace API. `import_module(name)` imports a demo module by its name under PKG."""
    if get_id is None:
        from ttnn import _ttnn
        get_id = _ttnn.get_device_operation_id
    lab = Labeler(get_id)
    for mod, cls_name, method, label in WRAPS:
        try:
            cls = getattr(import_module(f"{PKG}.{mod}"), cls_name)
        except (ImportError, AttributeError):
            lab.missing.append(f"{mod}.{cls_name}")
            continue
        lab.wrap_method(cls, method, label, cls_name)
    lab.wrap_trace_api(ttnn)
    return lab


# ---- analysis (CPU) ---------------------------------------------------------------------------------------------------------------------
class IntervalIndex:
    """The innermost recorded interval holding an id. Calls nest, so the intervals holding an id form a chain; scanning back from the last
    interval starting at or before the id, the first one that still holds it is the innermost (a parent sorts before a child that
    starts at the same id: by its later end, or, when both span the same ids, by its smaller call depth: a caller that dispatches
    nothing but its callee's ops, as the demo's _routed_partial around the slab MoE hook). `reach[i]` (the furthest end among
    intervals 0..i) ends the scan when nothing earlier can hold the id."""

    def __init__(self, intervals):
        self.iv = sorted(intervals, key=lambda x: (x[0], -x[1], x[2]))
        self.starts = [x[0] for x in self.iv]
        self.reach, far = [], -1
        for x in self.iv:
            far = max(far, x[1])
            self.reach.append(far)

    def label(self, op_id: int) -> str | None:
        i = bisect.bisect_right(self.starts, op_id) - 1
        while i >= 0 and self.reach[i] > op_id:
            s, e = self.iv[i][0], self.iv[i][1]
            if s <= op_id < e:
                return self.iv[i][3]
            i -= 1
        return None


def block_of(path: str | None) -> str:
    if not path:
        return "outside"
    parts = path.split("/")
    if "mtp" in parts:
        return "mtp"
    for p in reversed(parts):
        if p in BLOCK_OF_LABEL:
            return BLOCK_OF_LABEL[p]
        if p.startswith("L") and ":r" in p:
            return "layer.other"
    return "outside"


def trace_rows(labels: dict) -> dict[int, int | None]:
    """Each captured trace's row form: the rows of the layer calls inside its capture."""
    out = {}
    for c in labels.get("captures", []):
        if c.get("start") is None:
            continue
        rows = {int(p.split(":r")[1].split("/")[0]) for s, e, d, p in labels["intervals"]
                if c["start"] <= s < c["end"] and p.startswith("L") and ":r" in p.split("/")[0] and p.split(":r")[1].split("/")[0].isdigit()}
        out[c["trace"]] = max(rows) if rows else None
    return out


def read_sessions(csv_path, device: int | None = None) -> tuple[int, dict]:
    """{(trace, session): [ (runtime id, op name, kernel ns, start cycle) ]} of one device's trace replays."""
    sessions: dict = defaultdict(list)
    chosen = device
    with open(csv_path, newline="") as f:
        r = csv.reader(f)
        h = next(r)
        col = {k: h.index(k) for k in ("GLOBAL CALL COUNT", "METAL TRACE ID", "METAL TRACE REPLAY SESSION ID", "DEVICE ID", "OP NAME",
                                       "DEVICE KERNEL DURATION [ns]", "DEVICE KERNEL START CYCLE")}
        for row in r:
            tr = row[col["METAL TRACE ID"]]
            if not tr:
                continue
            dev = int(row[col["DEVICE ID"]])
            if chosen is None:
                chosen = dev
            if dev != chosen:
                continue
            sessions[(int(tr), int(row[col["METAL TRACE REPLAY SESSION ID"]] or 0))].append(
                (runtime_id(row[col["GLOBAL CALL COUNT"]]), row[col["OP NAME"]], int(row[col["DEVICE KERNEL DURATION [ns]"]] or 0),
                 int(row[col["DEVICE KERNEL START CYCLE"]] or 0)))
    return chosen, sessions


def analyze_sessions(sessions: dict, labels: dict) -> dict:
    index = IntervalIndex(labels.get("intervals", []))
    rows_of = trace_rows(labels)
    capture_ops = {c["trace"]: (c["end"] - c["start"]) for c in labels.get("captures", []) if c.get("start") is not None}
    # session -> request: a trace's session id is the count of its replays so far, from 1 (tt_metal/impl/profiler/profiler.cpp:1924-1950,
    # `traces_replayed` from markTraceReplay at :1524), so session k is the k-th recorded replay of that trace
    by_trace = defaultdict(list)
    for n, rep in enumerate(labels.get("replays", [])):
        by_trace[rep["trace"]].append((n, rep.get("request")))
    out = []
    for (trace, sess), ops in sessions.items():
        reps = by_trace.get(trace, [])
        rep = reps[sess - 1] if 1 <= sess <= len(reps) else None
        blocks: dict = defaultdict(lambda: {"ms": 0.0, "ops": 0})
        cats: dict = defaultdict(lambda: {"ms": 0.0, "ops": 0})
        cross: dict = defaultdict(float)
        labelled = 0
        for op_id, name, ns, _start in ops:
            path = index.label(op_id)
            b = block_of(path)
            c = op_category(name)
            labelled += b not in ("outside",)
            blocks[b]["ms"] += ns / 1e6
            blocks[b]["ops"] += 1
            cats[c]["ms"] += ns / 1e6
            cats[c]["ops"] += 1
            cross[f"{b}|{c}"] += ns / 1e6
        out.append({"trace": trace, "session": sess, "replay_index": None if rep is None else rep[0], "request": None if rep is None else rep[1],
                    "rows": rows_of.get(trace), "ops": len(ops), "ops_captured": capture_ops.get(trace), "start_cycle": min(o[3] for o in ops),
                    "kernel_ms": round(sum(o[2] for o in ops) / 1e6, 3), "labelled_share": round(labelled / max(1, len(ops)), 4),
                    "blocks": {b: {"ms": round(v["ms"], 3), "ops": v["ops"]} for b, v in blocks.items()},
                    "categories": {c: {"ms": round(v["ms"], 3), "ops": v["ops"]} for c, v in cats.items()},
                    "block_category_ms": {k: round(v, 3) for k, v in cross.items()}})
    out.sort(key=lambda s: (s["replay_index"] if s["replay_index"] is not None else 1 << 40, s["start_cycle"]))
    positions(out)
    return {"sessions": out, "trace_rows": {str(k): v for k, v in rows_of.items()}}


def positions(sessions: list[dict]) -> None:
    """The context position P each slab or chunk replay started at: the rows of the earlier replays of its request, in replay order."""
    p_of: dict = defaultdict(int)
    for s in sessions:
        if s["rows"] is None or s["request"] is None:
            s["position"] = None
            continue
        s["position"] = p_of[s["request"]]
        p_of[s["request"]] += s["rows"]


def _complete(s: dict) -> bool:
    return s["ops_captured"] is None or s["ops"] >= s["ops_captured"]


def summary(result: dict, rows: int = 2048) -> dict:
    """The first and the last complete `rows`-row slab (context 0 and the deepest position) of the last request that has a complete one,
    side by side with the plan's blocks. The profiler's buffers can fill during a request, so a later request (or a later slab) may hold
    only part of its ops: those are listed (`per_slab`) but not picked while a complete one exists."""
    slabs_all = [s for s in result["sessions"] if s["request"] is not None and s["rows"] == rows]
    if not slabs_all:
        return {}
    reqs = sorted({s["request"] for s in slabs_all})
    with_complete = [r for r in reqs if any(_complete(s) for s in slabs_all if s["request"] == r)]
    last = (with_complete or reqs)[-1]
    slabs = [s for s in slabs_all if s["request"] == last]
    full = [s for s in slabs if _complete(s)] or slabs
    pick = {"slab_p0": full[0], "slab_last": full[-1]}
    out = {}
    for k, s in pick.items():
        out[k] = {"position": s["position"], "trace": s["trace"], "session": s["session"], "kernel_ms": s["kernel_ms"], "ops": s["ops"],
                  "ops_captured": s["ops_captured"], "complete": _complete(s), "labelled_share": s["labelled_share"],
                  "blocks_ms": {b: s["blocks"][b]["ms"] for b in BLOCK_ORDER if b in s["blocks"]},
                  "categories_ms": {c: v["ms"] for c, v in sorted(s["categories"].items(), key=lambda kv: -kv[1]["ms"])}}
    out["request"] = last
    out["slabs"] = len(slabs)
    out["complete_slabs"] = sum(_complete(s) for s in slabs)
    out["mean_slab_ms"] = round(sum(s["kernel_ms"] for s in full) / len(full), 3)
    out["per_slab"] = [{"position": s["position"], "trace": s["trace"], "kernel_ms": s["kernel_ms"], "ops": s["ops"], "ops_captured": s["ops_captured"],
                        "complete": _complete(s)} for s in slabs]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="per-block kernel time of every trace replay")
    a.add_argument("--csv", required=True, help="profiler/.logs/cpp_device_perf_report.csv of a decode_profile.py --device-profiler run")
    a.add_argument("--labels", required=True, help="the --block-labels file of the same run")
    a.add_argument("--out", required=True)
    a.add_argument("--device", type=int, default=None, help="the physical device id to read (default: the first in the file)")
    a.add_argument("--rows", type=int, default=2048, help="the slab form the summary compares")
    ns = ap.parse_args(argv)
    labels = json.loads(Path(ns.labels).read_text())
    device, sessions = read_sessions(ns.csv, ns.device)
    result = analyze_sessions(sessions, labels)
    result["device"] = device
    result["summary"] = summary(result, ns.rows)
    result["labels_missing"] = labels.get("missing", [])
    Path(ns.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
