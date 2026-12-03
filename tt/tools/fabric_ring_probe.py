#!/usr/bin/env python3
"""Line against ring for the T2 chips' cross-chip collectives. A measurement: serving and its defaults are unchanged.

    fabric_ring_probe.py run --variant line|ring|torus2d|mesh2d --out PROBE.json [--what prefill,small,p2p] [--rows 2048,4096]
                             [--reps 8] [--small-reps 64] [--replays 5] [--abort-c 85] [-- ENGINE OPTIONS]
    fabric_ring_probe.py compare --out COMPARE.json LINE.json OTHER.json [...]

Run `run` with the demo's python, on cores 1-7 and 9-15, one variant per process, with nothing else on the chips, under
tt/tools/thermal_log.py (strata-data/probes/p1/ring/ring-probe.sh does all of that). No weights are loaded. `compare` is device-free.

**The four chips.** T2 has 2 Ethernet links on each of 0-1, 1-2, 2-3 and 3-0 (docs/tt/evidence/t2-c1-2026-12-01.json). The engine opens them
as a 1x4 line: the demo's `open_partition_b_mesh` (tools/qwen38_chat_session.py:1913), FABRIC_1D (ttnn/contracts.py:26-30) and the profile's
LINE descriptor. The 3-0 links carry nothing.

**Variants.** One process each: the fabric config cannot change while a mesh is open (tt_metal/impl/context/metal_env.cpp:348-358).
- `line`: the engine's mesh, untouched. FABRIC_1D, the LINE descriptor; reduce_scatter and all_reduce get ttnn.Topology.Linear.
- `ring`: FABRIC_1D_RING (fabric_types.hpp:23) and tt/serve/ring-1x4-2links.textproto (dim 1 RING); ttnn.Topology.Ring.
- `torus2d`: FABRIC_2D_TORUS_X (fabric_types.hpp:25) and the same RING descriptor; ttnn.Topology.Ring.
- `mesh2d`: FABRIC_2D and the LINE descriptor; ttnn.Topology.Linear. What the 2D fabric costs by itself, so a torus2d gain splits into
  "2D fabric" and "ring".
Why torus2d: read from the pin, FABRIC_1D_RING may not wire the 3-0 wrap on this box. `get_fabric_type` gives MESH for FABRIC_1D_RING on every
cluster but a UBB Galaxy (fabric_host_utils.cpp:51-62; P300_X2 is not one, tt_cluster.hpp:352-355); the mesh graph takes its edges from that
type (mesh_graph.cpp:474-487, 247-282); a collective asked for Ring is demoted to Linear when chip 3 and chip 0 are not neighbours in that
graph (ttnn ccl_common.cpp:181-252). FABRIC_2D_TORUS_X gives TORUS_X, whose dim 1 wraps. The probe does not rely on this reading: it records
what the open mesh has (below), and ring numbers count only where `ring_realized` is true.

Every non-line variant uses the demo's own open with only the fabric config swapped. The config is set once before the open, so the route the
open reads from the system mesh comes from that config's embedding; the open sets it again (the same value is allowed, metal_env.cpp:389-399).
The open's checks stay: four local chips, a 1x4 system mesh, the route an Ethernet path, coordinate (0, k) on fabric chip k
(hardware_profiles.py live_mapping). A failed open closes the mesh and disables the fabric (qwen38_chat_session.py:1964-1968, and again here);
the run then writes `refused: true` and exits 4.

**What the open mesh has** (`topology` in the report):
- `ttnn.get_fabric_config()` (ttnn-nanobind/fabric.cpp:145);
- `ttnn.get_usable_topology(x, topology=Ring, cluster_axis=1)` (ccl_nanobind.cpp:40-67): the check the collectives make; Ring means wired;
- the mesh graph's neighbours of each chip (`ttnn._ttnn.multi_device.experimental.get_chip_neighbors`, pipeline_module_nanobind.cpp:300-330,
  bound at core/distributed/distributed_nanobind.cpp:1660) and `ttnn.get_num_links(mesh, 1)` (ccl_nanobind.cpp:77-96).

**The collectives** (parameter names from the pinned nanobind sources):
- `ttnn.all_gather(x, dim, cluster_axis=, memory_config=)` (ccl/all_gather/all_gather_nanobind.cpp:76-94). Its `topology` argument is
  deprecated and ignored (all_gather.cpp:143-160); the op takes the axis topology from the fabric (all_gather_device_operation.cpp:308-322).
- `ttnn.reduce_scatter(x, dim, cluster_axis=, memory_config=, topology=)` (reduce_scatter_nanobind.cpp:63-81; resolved by get_usable_topology,
  reduce_scatter.cpp:139-140).
- `ttnn.all_reduce(x, cluster_axis=, memory_config=, topology=)` (all_reduce_nanobind.cpp:55-65; all_reduce.cpp:42-43).
- `ttnn.point_to_point(x, sender_coord, receiver_coord, topology=)` (point_to_point_nanobind.cpp:63-71): one chip's row to another chip, the
  cost of 1 and 3 hops. It builds 1D packet headers (kernels/dataflow/writer_send.cpp:50, 114), so it runs on the 1D variants only. It always
  gets Linear: its Ring branch never finds a shorter way (it adds the ring length to an absolute hop count, point_to_point_device_op.cpp:46-98).

**Cases.**
- `prefill`: RP0 D3's SP <-> TP switches (prefill_probe.ccl_cases) at [2048, 2560] and [4096, 2560], bf16 and bfp8_b, in DRAM.
- `small` (the decode's sizes, in L1): all_gather and all_reduce of [1,1,32,W] bf16 tiles per chip, W = 32, 64 (2 KB, 4 KB); all_gather of one
  bf16 row per chip, 64 B, 1 KB, 4 KB and 5,120 B (one hub vector: batch 1 x 2,560).
- `p2p` (1D variants, in L1): point_to_point of those rows over 0->1, 1->2, 2->3 (one hop each) and 0->3, 3->0 (three hops on the line).

**Timing** (prefill_probe.py's method, with more replays): one warm call (compile), `reps` calls in one trace (`begin_trace_capture` /
`end_trace_capture`, ttnn-nanobind/operations/trace.cpp:48-130), one untimed blocking replay, then `replays` timed blocking replays; the time
per call is the median replay over `reps`. Prefill cases use `--reps` (8, as D3). Small and p2p cases use two traces, `--small-reps` calls and a
quarter of that: `us_per_call` from the long trace, and `us_slope` = (long - short) / (difference of reps), which drops a replay's fixed cost.

**Report.** Per case `ms` (prefill) or `us_per_call` / `us_slope` (small, p2p), or its error. Per variant the slab totals comparable to D3
(49 layers x 2 x (all-gather + reduce-scatter), prefill_probe.slab_ccl_ms; D3 measured 29.645 ms on the line at 2048 rows, bfp8_b,
docs/tt/evidence/p1-prefill-rp0-2026-12-04.json), the per-hop cost from p2p, and `close_errors`. `compare` puts each variant beside the line:
per-case ratio (variant / line), slab totals, and the decode estimate (one hop less to the farthest peer in every hub round).

**Safety.** Before each case the chips' temperatures are read from sysfs (thermal_log.sample / hot): at `--abort-c` or a new thermal trip the
run stops measuring, closes the mesh and exits 3 (thermal_log.py itself signals only the engine's process). SIGTERM also closes the mesh.
A case that fails is recorded and the next one runs, unless the device then no longer synchronizes (an op timeout): measuring stops
there. The report is rewritten after every case, so a killed run keeps what it measured.
Exit: 0 done, 1 close errors, 2 usage, 3 thermal stop, 4 open refused (fabric disabled), 5 open refused and its teardown failed,
6 device error during the cases (the mesh is closed all the same).
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import re
import signal
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "engine"))
sys.path.insert(0, str(ROOT / "tt" / "tools"))

import prefill_probe as PP  # noqa: E402   (standard library at import: D3's case list, slab arithmetic and mesh close)

PKG = PP.PKG
CHIPS, TP_AXIS = PP.CHIPS, PP.TP_AXIS
RING_DESCRIPTOR = ROOT / "tt" / "serve" / "ring-1x4-2links.textproto"
LINE_DESCRIPTOR_NAME = "qb2_p300_1x4_line_mesh_graph_descriptor.textproto"   # the demo's, next to its hardware_profiles.py
D3_LINE_SLAB_MS = 29.645          # RP0 D3, the line, 2048 rows, bfp8_b (docs/tt/evidence/p1-prefill-rp0-2026-12-04.json d3_gate)
HUB_VECTOR_BYTES = 2 * 2560       # one hub partial: batch 1 x hidden 2,560 in bf16
ROUNDS_PER_STEP = 6 * 48          # hub rounds per decode step: about 6 a layer, 48 layers (docs/tt/qb2-regen-lessons.md L1)
LINE_FARTHEST_HOPS = CHIPS - 1    # an end chip's farthest peer on the 4-chip line (mlp_hub.cpp hops_of)
RING_FARTHEST_HOPS = CHIPS // 2   # on the 4-chip ring (mlp_hub.cpp hops_of, kRing)

SMALL_ROW_ELEMS = (32, 512, 2048, 2560)        # bf16 per chip: 64 B, 1 KB, 4 KB, one hub vector
SMALL_TILE_WIDTHS = (32, 64)                   # [1,1,32,W] bf16 per chip: 2 KB, 4 KB
P2P_PAIRS = ((0, 1), (1, 2), (2, 3), (0, 3), (3, 0))
PREFILL_DTYPES = ("bfloat16", "bfloat8_b")
GROUPS = ("prefill", "small", "p2p")
EXIT_OK, EXIT_CLOSE, EXIT_USAGE, EXIT_THERMAL, EXIT_REFUSED, EXIT_REFUSED_DIRTY, EXIT_DEVICE = 0, 1, 2, 3, 4, 5, 6


@dataclass(frozen=True)
class Variant:
    name: str
    fabric: str        # a ttnn.FabricConfig member (ttnn-nanobind/fabric.cpp:59-69)
    descriptor: str    # "line": the profile's own; "ring": RING_DESCRIPTOR
    topology: str      # the ttnn.Topology member given to reduce_scatter and all_reduce (ccl_nanobind.cpp:34-38)
    p2p: bool          # point_to_point builds 1D packet headers: 1D fabrics only


VARIANTS = {
    "line": Variant("line", "FABRIC_1D", "line", "Linear", True),
    "ring": Variant("ring", "FABRIC_1D_RING", "ring", "Ring", True),
    "torus2d": Variant("torus2d", "FABRIC_2D_TORUS_X", "ring", "Ring", False),
    "mesh2d": Variant("mesh2d", "FABRIC_2D", "line", "Linear", False),
}


# ---- the descriptor (device-free) ------------------------------------------------------------------------------------------------------
def _list(text: str) -> list[str]:
    return [t.strip() for t in text.split(",") if t.strip()]


def descriptor_fields(text: str) -> dict:
    """The fields of a one-mesh mesh graph descriptor this probe relies on. Missing dim_types read as LINE (mesh_graph_descriptor.cpp:742-748)."""
    body = "\n".join(line.split("#", 1)[0] for line in text.splitlines())
    dev = re.search(r"device_topology\s*\{([^}]*)\}", body)
    host = re.search(r"host_topology\s*\{([^}]*)\}", body)
    chan = re.search(r"channels\s*\{\s*count:\s*(\d+)\s*policy:\s*(\w+)\s*\}", body)
    arch = re.search(r"\barch:\s*(\w+)", body)
    if not (dev and host and chan and arch):
        raise ValueError("not a one-mesh descriptor with device_topology, host_topology, channels and arch")
    dims = [int(d) for d in _list(re.search(r"dims:\s*\[([^\]]*)\]", dev.group(1)).group(1))]
    types = re.search(r"dim_types:\s*\[([^\]]*)\]", dev.group(1))
    dim_types = _list(types.group(1)) if types else ["LINE"] * len(dims)
    return {"arch": arch.group(1), "dims": dims, "dim_types": dim_types,
            "host_dims": [int(d) for d in _list(re.search(r"dims:\s*\[([^\]]*)\]", host.group(1)).group(1))],
            "channels": int(chan.group(1)), "policy": chan.group(2)}


def ring_axes(fields: dict) -> list[int]:
    """Axes that close into a ring: declared RING and longer than 2 (fabric_types.hpp is_genuine_torus_dim)."""
    return [a for a, (n, t) in enumerate(zip(fields["dims"], fields["dim_types"])) if t == "RING" and n > 2]


# ---- the cases (device-free) -----------------------------------------------------------------------------------------------------------
def small_cases() -> list[dict]:
    out = []
    for w in SMALL_TILE_WIDTHS:
        out.append({"kind": "small", "op": "all_gather", "layout": "tile", "in_shape": [1, 1, 32, w], "dim": 3, "bytes_per_chip": 64 * w})
        out.append({"kind": "small", "op": "all_reduce", "layout": "tile", "in_shape": [1, 1, 32, w], "bytes_per_chip": 64 * w})
    for e in SMALL_ROW_ELEMS:
        out.append({"kind": "small", "op": "all_gather", "layout": "row_major", "in_shape": [1, 1, 1, e], "dim": 2, "bytes_per_chip": 2 * e})
    return out


def p2p_cases() -> list[dict]:
    return [{"kind": "p2p", "op": "point_to_point", "layout": "row_major", "in_shape": [1, 1, 1, e], "bytes": 2 * e,
             "sender": s, "receiver": r, "line_hops": abs(r - s)} for e in SMALL_ROW_ELEMS for s, r in P2P_PAIRS]


def prefill_cases(rows: list[int], dtypes=PREFILL_DTYPES) -> list[dict]:
    return [dict(c, kind="prefill") for c in PP.ccl_cases(rows, list(dtypes))]


def case_key(c: dict) -> str:
    if c["kind"] == "prefill":
        return f"prefill/{c['op']}/{c['rows']}/{c['dtype']}"
    if c["kind"] == "p2p":
        return f"p2p/{c['sender']}-{c['receiver']}/{c['bytes']}B"
    return f"small/{c['op']}/{c['layout']}/{c['bytes_per_chip']}B"


def case_value(c: dict) -> float | None:
    """ms for a prefill case; us for small and p2p: the slope when it is positive (no fixed replay cost), else the per-call time."""
    if c.get("error") or c.get("skipped"):
        return None
    if c["kind"] == "prefill":
        return c.get("ms")
    s = c.get("us_slope")
    return s if s is not None and s > 0 else c.get("us_per_call")


# ---- arithmetic (device-free) ----------------------------------------------------------------------------------------------------------
def per_call(times: list[float], reps: int) -> float:
    return statistics.median(times) / reps


def slope(times_lo: list[float], reps_lo: int, times_hi: list[float], reps_hi: int) -> float:
    return (statistics.median(times_hi) - statistics.median(times_lo)) / (reps_hi - reps_lo)


def slab_totals(prefill: list[dict], rows: list[int], dtypes=PREFILL_DTYPES) -> dict:
    """Per row count and dtype: one slab's SP <-> TP switches, 49 layers x 2 x (all-gather + reduce-scatter), ms (prefill_probe.slab_ccl_ms)."""
    ok = [c for c in prefill if not c.get("error")]
    return {f"{r}/{dt}": PP.slab_ccl_ms(ok, r, dt) for r in rows for dt in dtypes}


def hop_costs(p2p: list[dict]) -> dict:
    """Per payload: the mean one-hop and three-hop point_to_point time and the cost of one more hop, (three - one) / 2, in us."""
    out = {}
    for b in sorted({c["bytes"] for c in p2p}):
        one = [case_value(c) for c in p2p if c["bytes"] == b and c["line_hops"] == 1 and case_value(c) is not None]
        three = [case_value(c) for c in p2p if c["bytes"] == b and c["line_hops"] == 3 and case_value(c) is not None]
        if one and three:
            o, t = statistics.fmean(one), statistics.fmean(three)
            out[f"{b}B"] = {"one_hop_us": round(o, 3), "three_hop_us": round(t, 3), "per_hop_us": round((t - o) / 2, 3)}
    return out


def decode_estimate(hops: dict, rounds: int = ROUNDS_PER_STEP) -> dict | None:
    """An estimate, not a measurement: if every hub round waited one hop less for its farthest peer (3 hops on the line, 2 on the ring), the
    step would save per_hop x rounds. The bandwidth part (the line's end links carry 3 hub slots a round, the ring's links 1.5) is not in it."""
    h = hops.get(f"{HUB_VECTOR_BYTES}B")
    if not h:
        return None
    saved_us = h["per_hop_us"] * (LINE_FARTHEST_HOPS - RING_FARTHEST_HOPS)
    return {"payload_bytes": HUB_VECTOR_BYTES, "per_hop_us": h["per_hop_us"], "hops_saved_per_round": LINE_FARTHEST_HOPS - RING_FARTHEST_HOPS,
            "rounds_per_step": rounds, "saved_us_per_round": round(saved_us, 3), "saved_ms_per_step": round(saved_us * rounds / 1e3, 4),
            "basis": "point_to_point on the line (ttnn's op, not the resident hub's kernel); the hub round itself is ~5-6.5 us "
                     "(docs/tt/evidence/p1-r2-d0-rounds-2026-12-02.json)"}


def geomean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x and x > 0]
    return round(math.exp(statistics.fmean(math.log(x) for x in xs)), 3) if xs else None


def summarize(report: dict) -> dict:
    return {"slab_ccl_ms": slab_totals(report.get("prefill", []), report.get("rows", [])),
            "d3_line_slab_ms_2048_bfp8": D3_LINE_SLAB_MS, "p2p_hops": hop_costs(report.get("p2p", []))}


def all_cases(report: dict) -> list[dict]:
    return [c for g in GROUPS for c in report.get(g, [])]


def compare(reports: list[dict]) -> dict:
    """Each variant beside the line: per-case ratio (variant / line; below 1 is faster), slab totals, geometric means per group."""
    by = {r["variant"]: r for r in reports}
    if "line" not in by:
        raise ValueError("compare needs the line run (variant 'line')")
    base = by["line"]
    if base.get("refused"):
        raise ValueError("the line run was refused: nothing to compare against")
    bcases = {case_key(c): c for c in all_cases(base)}
    bslab = summarize(base)["slab_ccl_ms"]
    out = {"base": "line", "line": {"topology": base.get("topology"), "slab_ccl_ms": bslab, "p2p_hops": hop_costs(base.get("p2p", []))},
           "variants": {}, "decode_estimate": decode_estimate(hop_costs(base.get("p2p", [])))}
    for name, r in by.items():
        if name == "line":
            continue
        v: dict = {"fabric_requested": r.get("fabric_requested"), "refused": bool(r.get("refused"))}
        if r.get("refused"):
            v["open_error"] = r.get("open_error")
            out["variants"][name] = v
            continue
        topo = r.get("topology") or {}
        v.update(fabric_config=topo.get("fabric_config"), ring_realized=topo.get("ring_realized"), wrap_edge=topo.get("wrap_edge"),
                 thermal_stop=r.get("thermal_stop"), close_errors=r.get("close_errors"))
        rows, ratios = [], {g: [] for g in GROUPS}
        for c in all_cases(r):
            b = bcases.get(case_key(c))
            if b is None:
                continue
            a, o = case_value(b), case_value(c)
            ratio = round(o / a, 3) if a and o else None
            rows.append({"case": case_key(c), "line": a, name: o, "ratio": ratio})
            if ratio:
                ratios[c["kind"]].append(ratio)
        v["cases"] = rows
        v["geomean_ratio"] = {g: geomean(x) for g, x in ratios.items()}
        slab = summarize(r)["slab_ccl_ms"]
        v["slab_ccl_ms"] = {k: {"line": bslab.get(k), name: s, "ratio": round(s / bslab[k], 3) if s and bslab.get(k) else None}
                            for k, s in slab.items()}
        out["variants"][name] = v
    return out


def wrap_edge(neighbours: dict, first: int = 0, last: int = CHIPS - 1) -> bool:
    """Fabric chip `last` has fabric chip `first` as a neighbour: the question ccl_common.cpp is_axis_wrap_wired asks the control plane."""
    return any(first in chips for chips in neighbours.get(str(last), {}).values())


class ThermalGuard:
    """The chips' sysfs temperatures before each case (thermal_log.sample / hot): the reason to stop, or None."""

    def __init__(self, abort_c: float):
        import thermal_log
        self.tl, self.abort_c, self.trips0, self.why = thermal_log, abort_c, None, None

    def check(self) -> str | None:
        if self.why:
            return self.why
        try:
            s = self.tl.sample()
        except OSError:
            return None
        if self.trips0 is None:
            self.trips0 = {c["chip"]: c["therm_trips"] for c in s["chips"] if c["therm_trips"] is not None}
        self.why = self.tl.hot(s, self.abort_c, self.trips0)
        return self.why


# ---- device ------------------------------------------------------------------------------------------------------------------------------
def trace_times(ttnn, mesh, call, reps: int, replays: int) -> list[float]:
    """Wall seconds of `replays` blocking replays of one trace of `reps` calls, after a warm call and one untimed replay. The outputs stay
    alive until the trace is released (a replay writes them); a failure inside the capture still ends the capture and frees everything."""
    keep = [call()]
    try:
        ttnn.synchronize_device(mesh)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            try:
                for _ in range(reps):
                    keep.append(call())
            finally:
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            times = []
            for _ in range(replays):
                t0 = time.perf_counter()
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                times.append(time.perf_counter() - t0)
            return times
        finally:
            ttnn.release_trace(mesh, trace)
    finally:
        for t in keep:
            ttnn.deallocate(t)


def build_case(ttnn, torch, mesh, v: Variant, c: dict):
    """(input tensor, the call) of one case on the open mesh."""
    dtype = getattr(ttnn, c.get("dtype", "bfloat16"))
    layout = ttnn.ROW_MAJOR_LAYOUT if c.get("layout") == "row_major" else ttnn.TILE_LAYOUT
    mem = ttnn.DRAM_MEMORY_CONFIG if c["kind"] == "prefill" else ttnn.L1_MEMORY_CONFIG
    shape, op = list(c["in_shape"]), c["op"]
    put = dict(dtype=dtype, layout=layout, device=mesh, memory_config=mem)
    if op.startswith("all_gather"):
        dim = c["dim"]
        full = list(shape)
        full[dim] *= CHIPS
        x = ttnn.from_torch(torch.randn(full), mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=dim), **put)
        return x, lambda: ttnn.all_gather(x, dim, cluster_axis=TP_AXIS, memory_config=mem)
    x = ttnn.from_torch(torch.randn(shape), mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), **put)
    topo = getattr(ttnn.Topology, v.topology)
    if op == "reduce_scatter_rows":
        return x, lambda: ttnn.reduce_scatter(x, 2, cluster_axis=TP_AXIS, memory_config=mem, topology=topo)
    if op == "all_reduce":
        return x, lambda: ttnn.all_reduce(x, cluster_axis=TP_AXIS, memory_config=mem, topology=topo)
    if op == "point_to_point":
        if not v.p2p:
            ttnn.deallocate(x)
            raise ValueError(f"point_to_point builds 1D packet headers; variant {v.name} runs {v.fabric}")
        src, dst = ttnn.MeshCoordinate(0, c["sender"]), ttnn.MeshCoordinate(0, c["receiver"])
        return x, lambda: ttnn.point_to_point(x, src, dst, topology=ttnn.Topology.Linear)
    ttnn.deallocate(x)
    raise ValueError(f"unknown op {op!r}")


def time_case(ttnn, mesh, call, kind: str, ns) -> dict:
    if kind == "prefill":
        t = trace_times(ttnn, mesh, call, ns.reps, ns.replays)
        return {"ms": round(per_call(t, ns.reps) * 1e3, 4), "ms_min": round(min(t) / ns.reps * 1e3, 4)}
    lo = max(1, ns.small_reps // 4)
    t_hi = trace_times(ttnn, mesh, call, ns.small_reps, ns.replays)
    t_lo = trace_times(ttnn, mesh, call, lo, ns.replays)
    return {"us_per_call": round(per_call(t_hi, ns.small_reps) * 1e6, 3), "us_slope": round(slope(t_lo, lo, t_hi, ns.small_reps) * 1e6, 3),
            "reps": [lo, ns.small_reps]}


def neighbours(ttnn, mesh) -> dict:
    """{fabric chip: {direction: [neighbour chip per Ethernet port]}} from the control plane's mesh graph."""
    exp = ttnn._ttnn.multi_device.experimental
    out = {}
    for col in range(CHIPS):
        node = mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, col))
        row = {}
        for d in ("N", "E", "S", "W"):
            got = exp.get_chip_neighbors(node, getattr(exp.RoutingDirection, d))
            chips = sorted(int(x) for ids in got.values() for x in ids)
            if chips:
                row[d] = chips
        out[str(int(node.chip_id))] = row
    return out


def topology_witness(ttnn, torch, mesh) -> dict:
    """What the open mesh has. Every item is a record: one that fails is written as its error and the run goes on (`ring_realized` then
    stays None; point_to_point always runs Linear, so nothing below depends on it)."""
    out: dict = {"ring_realized": None}

    def ring_check() -> dict:
        x = ttnn.from_torch(torch.zeros(1, 1, 32, 32 * CHIPS), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=3))
        try:
            ring = ttnn.get_usable_topology(x, topology=ttnn.Topology.Ring, cluster_axis=TP_AXIS)
            return {"usable_ring_axis1": str(ring), "usable_default_axis1": str(ttnn.get_usable_topology(x, cluster_axis=TP_AXIS)),
                    "ring_realized": ring == ttnn.Topology.Ring}
        finally:
            ttnn.deallocate(x)

    for key, fn in (("fabric_config", lambda: str(ttnn.get_fabric_config())), ("usable", ring_check),
                    ("num_links_axis1", lambda: int(ttnn.get_num_links(mesh, TP_AXIS))), ("neighbours", lambda: neighbours(ttnn, mesh))):
        try:
            got = fn()
            if key == "usable":
                out.update(got)
            else:
                out[key] = got
        except Exception as e:                                       # noqa: BLE001  (a record, not a reason to stop)
            out[f"{key}_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    if "neighbours" in out:
        out["wrap_edge"] = wrap_edge(out["neighbours"])
    return out


def open_variant(v: Variant, profile_name: str, log):
    """(ttnn, mesh, the demo's open record). The line is the engine's open as it is; the other variants set their fabric config first and
    run the same open with only that config swapped. Any failure leaves the fabric disabled."""
    import ttnn
    hwp = importlib.import_module(f"{PKG}.tools.hardware_profiles")
    sess = importlib.import_module(f"{PKG}.tools.qwen38_chat_session")
    hp = hwp.resolve_hardware_profile(profile_name)
    if os.environ.get("TT_VISIBLE_DEVICES") != hp.visible_devices:
        raise RuntimeError(f"TT_VISIBLE_DEVICES={os.environ.get('TT_VISIBLE_DEVICES')!r} differs from the profile's {hp.visible_devices!r}")
    want = RING_DESCRIPTOR if v.descriptor == "ring" else hwp.mesh_graph_descriptor_path(hp)
    have = os.environ.get("TT_MESH_GRAPH_DESC_PATH")
    if not have or Path(have).resolve() != Path(want).resolve():
        raise RuntimeError(f"TT_MESH_GRAPH_DESC_PATH={have!r}, variant {v.name} needs {str(want)!r}")
    cfg = dict(sess.FABRIC_CONFIG, config=getattr(ttnn.FabricConfig, v.fabric))
    if v.name == "line":
        if cfg != sess.FABRIC_CONFIG:
            raise RuntimeError(f"the line variant is the demo's own fabric config, {sess.FABRIC_CONFIG}")
        mesh, info = sess.open_partition_b_mesh(lambda phase: None, hp, command_queues=1)
        return ttnn, mesh, info
    saved = sess.FABRIC_CONFIG
    try:
        log(f"set_fabric_config({v.fabric}) before the open")
        ttnn.set_fabric_config(**cfg)
        sess.FABRIC_CONFIG = cfg
        mesh, info = sess.open_partition_b_mesh(lambda phase: None, hp, command_queues=1)
    except BaseException:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        raise
    finally:
        sess.FABRIC_CONFIG = saved
    return ttnn, mesh, info


def _sigterm(signum, _frame):
    raise SystemExit(128 + signum)


def cmd_run(ns, engine_argv: list[str]) -> int:
    v = VARIANTS[ns.variant]
    import engine_main as M
    import host_profiles as H
    ens = M.build_parser().parse_args(["--serve", *engine_argv])
    ens.hardware_profile = ens.hardware_profile or H.detect().name
    ens.checkpoint = ens.checkpoint or str(M.paths.CHECKPOINT)
    if v.descriptor == "ring":
        if ens.mesh_descriptor and Path(ens.mesh_descriptor).resolve() != RING_DESCRIPTOR.resolve():
            print(f"variant {v.name} opens {RING_DESCRIPTOR}; --mesh-descriptor {ens.mesh_descriptor} disagrees", file=sys.stderr)
            return EXIT_USAGE
        ens.mesh_descriptor = str(RING_DESCRIPTOR)
    elif ens.mesh_descriptor:
        print(f"variant {v.name} opens the profile's own LINE descriptor; drop --mesh-descriptor", file=sys.stderr)
        return EXIT_USAGE
    M.pin_cpus(ens)
    M.demo_environment(ens)
    rows = [int(r) for r in ns.rows.split(",") if r]
    what = [g for g in GROUPS if g in set(ns.what.split(","))]
    out = Path(ns.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report: dict = {"tool": "tt/tools/fabric_ring_probe.py", "variant": v.name, "fabric_requested": v.fabric, "topology_requested": v.topology,
                    "mesh_descriptor": os.environ.get("TT_MESH_GRAPH_DESC_PATH"), "rows": rows, "reps": ns.reps, "small_reps": ns.small_reps,
                    "replays": ns.replays, "what": what, "engine_args": engine_argv, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "partial": True}

    def log(m: str) -> None:
        print(m, flush=True)

    def save() -> None:
        out.write_text(json.dumps(report, indent=1) + "\n")

    signal.signal(signal.SIGTERM, _sigterm)
    guard = ThermalGuard(ns.abort_c)
    import torch
    t0 = time.perf_counter()
    try:
        ttnn, mesh, info = open_variant(v, ens.hardware_profile, log)
    except BaseException as e:                                       # noqa: BLE001  (a refused open is a result of this probe)
        report.update(refused=True, open_error=f"{type(e).__name__}: {str(e)[:1000]}", open_s=round(time.perf_counter() - t0, 2), partial=False)
        teardown = []
        if "ttnn" in sys.modules:                                    # (else the fabric was never touched)
            try:
                sys.modules["ttnn"].set_fabric_config(sys.modules["ttnn"].FabricConfig.DISABLED)
            except BaseException as e2:                              # noqa: BLE001
                teardown.append(f"fabric: {type(e2).__name__}: {e2}")
        report["teardown_errors"] = teardown
        interrupted = isinstance(e, (SystemExit, KeyboardInterrupt))  # SIGTERM or ^C during the open: not a refusal, stop
        report["interrupted"] = interrupted
        save()
        log(f"open refused: {report['open_error']}")
        if interrupted:
            raise
        return EXIT_REFUSED_DIRTY if teardown else EXIT_REFUSED
    report["open_s"] = round(time.perf_counter() - t0, 2)
    report["open"] = {k: info.get(k) for k in ("canonical_logical_route", "canonical_device_node_route", "route_derivation", "ring_walk_route",
                                                "ring_walk_agrees", "live_mapping", "l1_after_open")}
    log(f"mesh open ({v.name}): {tuple(mesh.shape)} in {report['open_s']} s")
    try:
        report["topology"] = topology_witness(ttnn, torch, mesh)
        log(json.dumps(report["topology"]))
        save()
        cases = {"prefill": prefill_cases(rows), "small": small_cases(), "p2p": p2p_cases()}
        for group in what:
            report[group] = []
            if group == "p2p" and not v.p2p:
                report["p2p_skipped"] = f"point_to_point builds 1D packet headers; {v.fabric} is a 2D fabric"
                continue
            for c in cases[group]:
                why = guard.check()
                if why:
                    report["thermal_stop"] = why
                    break
                row = dict(c)
                try:
                    x, call = build_case(ttnn, torch, mesh, v, c)
                    try:
                        row.update(time_case(ttnn, mesh, call, c["kind"], ns))
                    finally:
                        ttnn.deallocate(x)
                except Exception as e:                               # noqa: BLE001  (a case that does not run is reported, not fatal)
                    row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                    try:                                             # ... unless the device no longer finishes its queue (an op timeout)
                        ttnn.synchronize_device(mesh)
                    except Exception as e2:                          # noqa: BLE001
                        report["device_error"] = f"after {case_key(c)}: {type(e2).__name__}: {str(e2)[:300]}"
                log(json.dumps(row))
                report[group].append(row)
                save()
                if report.get("device_error"):
                    break
            if report.get("thermal_stop") or report.get("device_error"):
                break
    finally:
        report["close_errors"] = PP.close_mesh(ttnn, mesh)
        report["summary"] = summarize(report)
        report["partial"] = False
        report["wall_s"] = round(time.perf_counter() - t0, 1)
        save()
        log(json.dumps(report["summary"], indent=1))
    if report.get("thermal_stop"):
        log(f"thermal stop: {report['thermal_stop']}")
        return EXIT_THERMAL
    if report.get("device_error"):
        log(f"device error, measuring stopped: {report['device_error']}")
        return EXIT_DEVICE
    return EXIT_OK if not report["close_errors"] else EXIT_CLOSE


def cmd_compare(ns) -> int:
    reports = [json.loads(Path(p).read_text()) for p in ns.reports]
    try:
        res = compare(reports)
    except ValueError as e:
        print(f"compare: {e}", file=sys.stderr)
        return EXIT_USAGE
    Path(ns.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"line_slab_ccl_ms": res["line"]["slab_ccl_ms"], "decode_estimate": res["decode_estimate"]}, indent=1))
    for name, v in res["variants"].items():
        brief = {k: v.get(k) for k in ("fabric_config", "ring_realized", "wrap_edge", "refused", "open_error", "geomean_ratio")}
        brief["slab_ratio"] = {k: s["ratio"] for k, s in v.get("slab_ccl_ms", {}).items()}
        print(name, json.dumps(brief))
    return EXIT_OK


def main(argv: list[str]) -> int:
    own, engine_argv = (argv[: argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="one variant on the device")
    r.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    r.add_argument("--out", required=True)
    r.add_argument("--what", default=",".join(GROUPS), help=f"comma-separated, of {', '.join(GROUPS)}")
    r.add_argument("--rows", default="2048,4096")
    r.add_argument("--reps", type=int, default=8, help="calls per trace for the prefill cases (D3: 8)")
    r.add_argument("--small-reps", type=int, default=64, help="calls in the long trace of a small or p2p case (the short one: a quarter)")
    r.add_argument("--replays", type=int, default=5, help="timed replays per trace (the median is kept)")
    r.add_argument("--abort-c", type=float, default=85.0, help="stop at this chip temperature (sysfs)")
    c = sub.add_parser("compare", help="each variant beside the line (device-free)")
    c.add_argument("--out", required=True)
    c.add_argument("reports", nargs="+")
    ns = ap.parse_args(own)
    if ns.cmd == "compare":
        if engine_argv:
            ap.error("compare takes no engine options")
        return cmd_compare(ns)
    if ns.reps < 1 or ns.replays < 1 or ns.small_reps < 8:
        ap.error("--reps and --replays at least 1, --small-reps at least 8")
    if not set(ns.what.split(",")) <= set(GROUPS):
        ap.error(f"--what takes {', '.join(GROUPS)}")
    return cmd_run(ns, engine_argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
