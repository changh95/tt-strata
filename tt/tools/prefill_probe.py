#!/usr/bin/env python3
"""Building-block rates for the slab program (P1 RP0, D3; docs/tt/prefill-redesign-plan.md §1 and §3 RP0's gate).

    prefill_probe.py --out PROBE.json [--what ccl,matmul] [--rows 2048,4096] [--reps 8] [-- ENGINE OPTIONS]

Run it with the demo's python, on cores 1-7 and 9-15, with nothing else on the chips (one device process at a time), under
tt/tools/thermal_log.py.

The mesh is opened exactly as the engine opens it: the demo's `open_partition_b_mesh` (tools/qwen38_chat_session.py:1913), a 1×4 line with
FABRIC_1D, l1_small 24,576 B, no trace region. No weights are loaded.

**D3a, the SP ↔ TP switches.** A sequence-parallel slab keeps R/4 rows per chip; a tensor-parallel matmul wants every row.
- `ttnn.all_gather(x, dim=2, cluster_axis=1)` takes [1,1,R/4,2560] per chip to [1,1,R,2560] (ccl/all_gather/all_gather_nanobind.cpp:17-94).
- `ttnn.reduce_scatter(x, dim=2, cluster_axis=1)` takes [1,1,R,2560] partial sums to [1,1,R/4,2560] (ccl/reduce_scatter/reduce_scatter_nanobind.cpp:63-81).
- Both are timed in bf16 and bfp8_b. Today's width all-gather ([1,1,R,640] → [1,1,R,2560] on dim 3, the demo's own form, e.g. ttnn/gr.py:787) is
  timed for reference.

**D3b, the projections.** `ttnn.matmul` (matmul_nanobind.cpp:699) at M = R rows for each per-chip tensor-parallel projection of Flash-Next, with bfp8_b
weights and bfp8_b or bf16 activations, LoFi (`ttnn.init_device_compute_kernel_config`, ttnn/ttnn/device.py:45). Each shape runs with ttnn's own
choice and over a sweep of `MatmulMultiCoreReuseMultiCastProgramConfig` (matmul_nanobind.cpp:148-200: grid, in0_block_w, out subblock), the method of
the owner's 27B prefill (tt/resident/qwen36_resident/prefill/pp_prefill.py:97-125, 945-990).

**Timing.** Every case is warmed once (compile), then `reps` calls are captured in one trace (`ttnn.begin_trace_capture` / `end_trace_capture`,
ttnn-nanobind/operations/trace.cpp:48-80) and replayed blocking (`execute_trace`, :106). The time per call is the replay's wall time over `reps`:
device time with no host dispatch in it. Outputs stay alive until the trace is released (`release_trace`, :130): a replay writes them.

**The gate** (plan §3, RP0):
- The switches (2 all-gathers and 2 reduce-scatters per layer, 48 layers + the MTP layer, at R = 2048, bfp8_b) must total ≤ 35 ms per slab.
- The best rate of each projection, weighted by its FLOPs per slab, must reach ≥ 150 TFLOPS.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "engine"))
sys.path.insert(0, str(ROOT / "tt" / "tools"))

PKG = "models.demos.blackhole.qwen38_flash_next"
HIDDEN, CHIPS, TILE = 2560, 4, 32
LAYERS, QSA_LAYERS, GDN_LAYERS, MTP_LAYERS = 48, 12, 36, 1
TP_AXIS = 1                                       # the 1×4 mesh's tensor-parallel axis (demo ttnn/gr.py:44)
CCL_GATE_MS, MATMUL_GATE_TFLOPS = 35.0, 150.0

# Flash-Next's per-chip tensor-parallel projections (K, N per chip) and how many run per slab.
# GDN in: q 2048 + k 2048 + v 6144 + z 6144 + a 48 + b 48 = 16,480 columns, a quarter per chip, tile-padded; out: 6,144 / 4 rows.
# QSA in: q + gate 2 × 6,144 / 4 plus the chip's KV head (256 + 256, chips paired per head) and the indexer (4 × 128 + 128); out: 6,144 / 4.
# Shared expert: gate + up 2 × 640 / 4, down 640 / 4. Router: 2,560 → 512 (replicated).
PROJECTIONS = {
    "gdn_in": (HIDDEN, 4128, GDN_LAYERS),
    "gdn_out": (1536, HIDDEN, GDN_LAYERS),
    "qsa_in": (HIDDEN, 3072 + 512 + 640, QSA_LAYERS + MTP_LAYERS),
    "qsa_out": (1536, HIDDEN, QSA_LAYERS + MTP_LAYERS),
    "shared_gate_up": (HIDDEN, 320, LAYERS + MTP_LAYERS),
    "shared_down": (160, HIDDEN, LAYERS + MTP_LAYERS),
    "router": (HIDDEN, 512, LAYERS + MTP_LAYERS),
}
SWEEP_GRIDS = ((13, 10), (12, 10), (11, 10), (10, 10), (8, 8))
SWEEP_IN0_BLOCK_W = (2, 4, 8)
BF8_TILE, BF16_TILE = 1088, 2048
L1_BUDGET = 1_100_000                           # bytes per core the sweep allows for the matmul's circular buffers (KCB 40 leaves about 1.33 MB)


def flops(m: int, k: int, n: int) -> float:
    return 2.0 * m * k * n


def tflops(m: int, k: int, n: int, ms: float) -> float:
    return flops(m, k, n) / (ms * 1e-3) / 1e12 if ms > 0 else 0.0


def subblocks(per_core_m: int, per_core_n: int, limit: int = 8) -> list[tuple[int, int]]:
    """(h, w) out subblocks that divide the core's block, h·w ≤ limit (8 without fp32 accumulation), largest first."""
    out = [(h, w) for h in range(1, per_core_m + 1) for w in range(1, per_core_n + 1)
           if per_core_m % h == 0 and per_core_n % w == 0 and h * w <= limit]
    return sorted(out, key=lambda hw: (-hw[0] * hw[1], -hw[1]))


def sweep_configs(m: int, k: int, n: int, grid: tuple[int, int], act_tile: int = BF8_TILE, max_configs: int = 12) -> list[dict]:
    """2D multicast configs for an [m, k] × [k, n] matmul on a grid of at most `grid` cores, with their L1 estimate."""
    mt, kt, nt = math.ceil(m / TILE), math.ceil(k / TILE), math.ceil(n / TILE)
    out = []
    for gx, gy in SWEEP_GRIDS:
        if gx > grid[0] or gy > grid[1]:
            continue
        pm, pn = math.ceil(mt / gy), math.ceil(nt / gx)
        if pm * gy < mt or pn * gx < nt:
            continue
        for bw in SWEEP_IN0_BLOCK_W:
            if kt % bw:
                continue
            subs = subblocks(pm, pn)
            if not subs:
                continue
            sh, sw = subs[0]
            l1 = 2 * pm * bw * act_tile + 2 * bw * pn * BF8_TILE + pm * pn * BF16_TILE
            if l1 > L1_BUDGET:
                continue
            out.append({"grid": (gx, gy), "in0_block_w": bw, "out_subblock": (sh, sw), "per_core_M": pm, "per_core_N": pn, "l1_bytes": l1})
    out.sort(key=lambda c: (-c["grid"][0] * c["grid"][1], -c["in0_block_w"]))
    return out[:max_configs]


def ccl_cases(rows: list[int], dtypes: list[str]) -> list[dict]:
    out = []
    for r in rows:
        for dt in dtypes:
            out.append({"op": "all_gather_rows", "rows": r, "dtype": dt, "in_shape": [1, 1, r // CHIPS, HIDDEN], "dim": 2})
            out.append({"op": "reduce_scatter_rows", "rows": r, "dtype": dt, "in_shape": [1, 1, r, HIDDEN], "dim": 2})
            out.append({"op": "all_gather_width", "rows": r, "dtype": dt, "in_shape": [1, 1, r, HIDDEN // CHIPS], "dim": 3})
    return out


def slab_ccl_ms(results: list[dict], rows: int = 2048, dtype: str = "bfloat8_b") -> float | None:
    """The SP ↔ TP switches of one slab: per layer 2 all-gathers and 2 reduce-scatters (before and after the attention block and the MoE)."""
    get = {(r["op"], r["rows"], r["dtype"]): r.get("ms") for r in results}
    ag, rs = get.get(("all_gather_rows", rows, dtype)), get.get(("reduce_scatter_rows", rows, dtype))
    if ag is None or rs is None:
        return None
    return round((LAYERS + MTP_LAYERS) * 2 * (ag + rs), 3)


def slab_matmul(results: list[dict], rows: int = 2048, act: str = "bfloat8_b") -> dict:
    """Per projection the best measured rate at `rows`; the slab's projection time and its FLOP-weighted rate."""
    best: dict = {}
    for r in results:
        if r.get("rows") != rows or r.get("act") != act or not r.get("ms"):
            continue
        b = best.get(r["name"])
        if b is None or r["ms"] < b["ms"]:
            best[r["name"]] = r
    total_ms, total_flops = 0.0, 0.0
    for name, (k, n, count) in PROJECTIONS.items():
        if name not in best:
            return {"missing": name, "best": best}
        total_ms += count * best[name]["ms"]
        total_flops += count * flops(rows, k, n)
    return {"slab_ms": round(total_ms, 3), "weighted_tflops": round(total_flops / (total_ms * 1e-3) / 1e12, 1) if total_ms else 0.0,
            "best": {k: {"ms": v["ms"], "tflops": v["tflops"], "config": v.get("config")} for k, v in best.items()}}


def gate(ccl_ms: float | None, mm: dict) -> dict:
    out = {"ccl_slab_ms": ccl_ms, "ccl_limit_ms": CCL_GATE_MS, "matmul_weighted_tflops": mm.get("weighted_tflops"), "matmul_limit_tflops": MATMUL_GATE_TFLOPS}
    out["ccl_pass"] = ccl_ms is not None and ccl_ms <= CCL_GATE_MS
    out["matmul_pass"] = bool(mm.get("weighted_tflops")) and mm["weighted_tflops"] >= MATMUL_GATE_TFLOPS
    out["pass"] = out["ccl_pass"] and out["matmul_pass"]
    return out


# ---- device ------------------------------------------------------------------------------------------------------------------------------
def time_traced(ttnn, mesh, call, reps: int) -> float:
    """ms per call: one warm call (compile), then `reps` calls in one trace, replayed blocking (twice; the second replay is timed)."""
    keep = [call()]
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(reps):
        keep.append(call())
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    ms = (time.perf_counter() - t0) * 1e3 / reps
    ttnn.release_trace(mesh, trace)
    for t in keep:
        ttnn.deallocate(t)
    return ms


def run_ccl(ttnn, torch, mesh, cases, reps, log) -> list[dict]:
    out = []
    dram = ttnn.DRAM_MEMORY_CONFIG
    for c in cases:
        row = dict(c)
        try:
            dtype = getattr(ttnn, c["dtype"])
            shape = list(c["in_shape"])
            full = torch.randn([shape[0], shape[1], shape[2] * (CHIPS if c["dim"] == 2 and c["op"] == "all_gather_rows" else 1),
                                shape[3] * (CHIPS if c["dim"] == 3 else 1)])
            if c["op"] == "reduce_scatter_rows":
                x = ttnn.from_torch(torch.randn(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), memory_config=dram)
                call = lambda: ttnn.reduce_scatter(x, 2, cluster_axis=TP_AXIS, memory_config=dram)        # noqa: E731
            else:
                x = ttnn.from_torch(full, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                                    mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=c["dim"]), memory_config=dram)
                call = lambda: ttnn.all_gather(x, c["dim"], cluster_axis=TP_AXIS, memory_config=dram)    # noqa: E731
            row["ms"] = round(time_traced(ttnn, mesh, call, reps), 4)
            ttnn.deallocate(x)
        except Exception as e:                                       # noqa: BLE001  (a case that does not run is reported, not fatal)
            row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        log(json.dumps(row))
        out.append(row)
    return out


def run_matmul(ttnn, torch, mesh, rows, reps, log, max_configs: int) -> list[dict]:
    out = []
    dram = ttnn.DRAM_MEMORY_CONFIG
    grid = mesh.compute_with_storage_grid_size()
    grid = (grid.x, grid.y)
    cfg = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=False, packer_l1_acc=True)
    rep = ttnn.ReplicateTensorToMesh(mesh)
    for m in rows:
        for name, (k, n, _count) in PROJECTIONS.items():
            w = ttnn.from_torch(torch.randn(1, 1, k, n) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=dram)
            for act in ("bfloat8_b", "bfloat16"):
                a = ttnn.from_torch(torch.randn(1, 1, m, k), dtype=getattr(ttnn, act), layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=dram)
                configs = [None] + (sweep_configs(m, k, n, grid, BF8_TILE if act == "bfloat8_b" else BF16_TILE, max_configs) if act == "bfloat8_b" else [])
                for c in configs:
                    row = {"name": name, "rows": m, "k": k, "n": n, "act": act, "config": c}
                    try:
                        pc = None
                        if c is not None:
                            pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                                compute_with_storage_grid_size=c["grid"], in0_block_w=c["in0_block_w"], out_subblock_h=c["out_subblock"][0],
                                out_subblock_w=c["out_subblock"][1], per_core_M=c["per_core_M"], per_core_N=c["per_core_N"], transpose_mcast=False,
                                fused_activation=None, fuse_batch=False)
                        call = lambda: ttnn.matmul(a, w, program_config=pc, compute_kernel_config=cfg, memory_config=dram, dtype=ttnn.bfloat16)  # noqa: E731
                        ms = time_traced(ttnn, mesh, call, reps)
                        row.update(ms=round(ms, 4), tflops=round(tflops(m, k, n, ms), 1))
                    except Exception as e:                           # noqa: BLE001
                        row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                    log(json.dumps(row))
                    out.append(row)
                ttnn.deallocate(a)
            ttnn.deallocate(w)
    return out


def open_mesh(ens, log):
    """The engine's mesh: the demo's hardware profile, route and `open_partition_b_mesh` (as tt/engine/engine_demo.py DeviceRuntime.open)."""
    import ttnn
    hwp = importlib.import_module(f"{PKG}.tools.hardware_profiles")
    sess = importlib.import_module(f"{PKG}.tools.qwen38_chat_session")
    hp = hwp.resolve_hardware_profile(ens.hardware_profile)
    if os.environ.get("TT_VISIBLE_DEVICES") != hp.visible_devices:
        raise RuntimeError(f"TT_VISIBLE_DEVICES={os.environ.get('TT_VISIBLE_DEVICES')!r} differs from the profile's {hp.visible_devices!r}")
    hwp.verify_inherited_locks(hp)
    hp, _route = sess.resolve_route(hp)
    mesh, _topology = sess.open_partition_b_mesh(lambda phase: None, hp, command_queues=1)
    log(f"mesh open: {tuple(mesh.shape)}")
    return ttnn, mesh


def close_mesh(ttnn, mesh) -> list[str]:
    errors = []
    for label, fn in (("synchronize", lambda: ttnn.synchronize_device(mesh)), ("cache", mesh.disable_and_clear_program_cache),
                      ("close", lambda: ttnn.close_mesh_device(mesh)), ("fabric", lambda: ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED))):
        try:
            fn()
        except Exception as e:                                       # noqa: BLE001
            errors.append(f"{label}: {type(e).__name__}: {e}")
    return errors


def main(argv: list[str]) -> int:
    own, engine_argv = (argv[: argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--what", default="ccl,matmul")
    ap.add_argument("--rows", default="2048,4096")
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--max-configs", type=int, default=12, help="matmul configs swept per shape (plus ttnn's own choice)")
    ns = ap.parse_args(own)
    import engine_main as M
    import host_profiles as H
    ens = M.build_parser().parse_args(["--serve", *engine_argv])
    ens.hardware_profile = ens.hardware_profile or H.detect().name
    ens.checkpoint = ens.checkpoint or str(M.paths.CHECKPOINT)
    M.pin_cpus(ens)
    M.demo_environment(ens)
    rows = [int(r) for r in ns.rows.split(",") if r]
    what = set(ns.what.split(","))
    report: dict = {"tool": "tt/tools/prefill_probe.py", "rows": rows, "reps": ns.reps, "engine_args": engine_argv}

    def log(m: str) -> None:
        print(m, flush=True)

    import torch
    ttnn, mesh = open_mesh(ens, log)
    try:
        report["grid"] = list((mesh.compute_with_storage_grid_size().x, mesh.compute_with_storage_grid_size().y))
        if "ccl" in what:
            report["ccl"] = run_ccl(ttnn, torch, mesh, ccl_cases(rows, ["bfloat16", "bfloat8_b"]), ns.reps, log)
        if "matmul" in what:
            report["matmul"] = run_matmul(ttnn, torch, mesh, rows, ns.reps, log, ns.max_configs)
    finally:
        report["close_errors"] = close_mesh(ttnn, mesh)
        ccl_ms = slab_ccl_ms(report.get("ccl", []))
        mm = slab_matmul(report.get("matmul", []))
        report["slab"] = {"ccl_ms_bf8": ccl_ms, "ccl_ms_bf16": slab_ccl_ms(report.get("ccl", []), dtype="bfloat16"), "matmul": mm}
        report["gate"] = gate(ccl_ms, mm)
        Path(ns.out).write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps(report["gate"], indent=1), flush=True)
    return 0 if not report["close_errors"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
