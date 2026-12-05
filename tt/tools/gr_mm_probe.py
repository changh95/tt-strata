"""The gated residual's two projections under other matmul program configs (P1 RP2a C1, docs/tt/prefill-rp2-gr.md §5): speed, and
whether each config gives today's bits.

Each read of a slab's gated residual (RP2a-1, tt/slab/gr.py read_rows) runs two projections per chip, as the demo does:
    down: n [rows, 2560] BF16 x down_inject [2560, 384] BF16 -> fp32 [rows, 384]   (demo ttnn/gr.py:349-355, :983-988)
    up:   low [rows, 384] BF16 x up [384, 2560] BF16 -> BF16 [rows, 2560]          (demo ttnn/gr.py:356-361)
with the GR's compute config (HiFi4, fp32 accumulation, no approximation, no packer L1 accumulation; demo ttnn/gr.py:437-443) and the
demo's prefill config (prefill_dense.py:144-180 wide_prefill_matmul_program_config, through Qwen38TTNNPrefillDense.program_config,
:239-245). The weights are resident DRAM width-sharded for the decode program (decode_matmul.py:244-251), so every prefill call first
copies the weight to an interleaved DRAM tensor (prefill_linear, decode_matmul.py:359-375). RP2a's breakdown (queue179, 8bffc71e):
mm_down 0.102 ms, mm_up 0.085 ms a call, about 39 and 47 TFLOPS, 18 ms a slab (96 reads).

Per projection, on random BF16 operands replicated to the four chips, at --rows rows:
  served     the demo's call as it runs today: prefill_linear on the width-sharded weight (the copy and the linear)
  resident   the same linear and config on a resident interleaved copy of the weight (no copy per call); the reference bits
  copy       the weight copy alone (to_memory_config, sharded to interleaved)
  direct     the linear reading the width-sharded weight itself, no copy and no extra DRAM: today's config, and the first
             --direct-configs swept 2D configs. The pinned 2D multicast program has a DRAM width-sharded in1 path (ttnn/cpp/ttnn/
             operations/matmul/device/factory/matmul_multicore_reuse_mcast_2d_program_factory.cpp:585-596 per_core_N_storage =
             ceil(N / banks), :686-694 IN1_DRAM_WIDTH_SHARDED, :1021-1027 a bank assignment per core; validation
             matmul_device_operation.cpp:1914-1928) and the decode's shards are ceil(N / banks) tiles wide (demo decode_matmul.py:
             234-251), but the demo copies because the program "reads it wrong" (decode_matmul.py:359-362): the bit compare decides.
  default    ttnn's own choice of program config
  sweep      2D multicast configs (grid, in0_block_w, output subblock) and 1D configs that split the rows over the cores
             (in1 multicast), each within the L1 budget the serving engine leaves (L1_BUDGET)
For each: ms a call (a trace of --reps calls, replayed blocking; the second replay timed, as tt/tools/prefill_probe.py), TFLOPS,
and the output against `resident` per chip, bit for bit (BF16 or fp32 as the projection returns it), with the count of differing
elements and the largest difference when not equal. A config that gives the same bits can replace today's without new records.

A case that keeps today's bits and the decode's weight as it is costs no DRAM; one on a resident interleaved copy costs that copy
(about 3.9 MB a GR module and chip, 98 modules: about 385 MB a chip). No engine and no weights: the mesh opens as
tt/tools/prefill_probe.py opens it, so there are no trace captures of the engine's (the
rule of incident 2026-12-05 does not apply: every program here is built before this tool's own timing traces). Hang safety: each
case's first run and its timing trace run under a host watchdog (slab_check.bounded, STEP_BUDGET_S); a stuck case is named in the
log and the process exits HANG_EXIT (4).

ttnn (pinned tree): MatmulMultiCoreReuseMultiCastProgramConfig and MatmulMultiCoreReuseMultiCast1DProgramConfig
(ttnn/cpp/ttnn/operations/matmul/matmul_nanobind.cpp:148-200, :332-410), linear, to_memory_config, the trace calls as
tt/tools/prefill_probe.py uses them.

Usage (the demo's python, cores 1-7 and 9-15, nothing else on the chips, under tt/tools/thermal_log.py):
    gr_mm_probe.py --out OUT.json [--rows 2048] [--reps 10] [--max-configs 14] [--direct-configs 4] -- --hardware-profile tt-quietbox-2
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "engine"))
sys.path.insert(0, str(ROOT / "tt" / "tools"))

PKG = "models.demos.blackhole.qwen38_flash_next"
TILE = 32
# name -> (K, N, fp32 output): the per-chip GR projections (demo ttnn/gr.py: FLAT_LOCAL_WIDTH 2560, PARTIAL_WIDTH 384)
SHAPES = {"down": (2560, 384, True), "up": (384, 2560, False)}
CALLS_PER_SLAB = 96                               # 48 layers x (attn, mlp): one read each
BF16_TILE, FP32_TILE = 2048, 4096
L1_BUDGET = 1_100_000                             # bytes per core for the matmul's circular buffers (as tt/tools/prefill_probe.py)
DEST_TILES = 4                                    # fp32 accumulation: half of DEST's 8 tiles a subblock (h x w <= 4)
GRID_ROWS = (10, 8)
IN0_BLOCK_W = (2, 4, 6, 8, 10, 12, 16, 20)


def flops(m: int, k: int, n: int) -> float:
    return 2.0 * m * k * n


def tflops(m: int, k: int, n: int, ms: float) -> float:
    return flops(m, k, n) / (ms * 1e-3) / 1e12 if ms and ms > 0 else 0.0


def subblock(per_core_m: int, per_core_n: int) -> tuple[int, int] | None:
    """The largest (h, w) output subblock dividing the core's block with h x w <= DEST_TILES, the widest first."""
    best = None
    for h in range(1, per_core_m + 1):
        for w in range(1, per_core_n + 1):
            if per_core_m % h or per_core_n % w or h * w > DEST_TILES:
                continue
            if best is None or (h * w, w) > (best[0] * best[1], best[1]):
                best = (h, w)
    return best


def l1_bytes(per_core_m: int, per_core_n: int, bw: int, out_fp32: bool) -> int:
    """Double-buffered in0 and in1 blocks (BF16), the output block and, with fp32 accumulation, its fp32 partials."""
    out_tile = FP32_TILE if out_fp32 else BF16_TILE
    return 2 * per_core_m * bw * BF16_TILE + 2 * bw * per_core_n * BF16_TILE + per_core_m * per_core_n * (out_tile + FP32_TILE)


def candidates(m: int, k: int, n: int, grid: tuple[int, int], out_fp32: bool, max_configs: int) -> list[dict]:
    """2D multicast configs over at most `grid` cores (distinct blocks only) and 1D configs splitting the rows (in1 multicast), each
    within L1_BUDGET; the most cores first, then the widest K block."""
    mt, kt, nt = math.ceil(m / TILE), math.ceil(k / TILE), math.ceil(n / TILE)
    seen, out = set(), []
    for gx in range(1, grid[0] + 1):
        pn = math.ceil(nt / gx)
        cols = math.ceil(nt / pn)
        for gy in GRID_ROWS:
            if gy > grid[1]:
                continue
            pm = math.ceil(mt / gy)
            rows = math.ceil(mt / pm)
            sub = subblock(pm, pn)
            if sub is None:
                continue
            for bw in IN0_BLOCK_W:
                key = ("2d", cols, rows, pm, pn, bw)
                if kt % bw or key in seen:
                    continue
                l1 = l1_bytes(pm, pn, bw, out_fp32)
                if l1 > L1_BUDGET:
                    continue
                seen.add(key)
                out.append({"kind": "2d", "grid": (cols, rows), "in0_block_w": bw, "out_subblock": sub, "per_core_M": pm,
                            "per_core_N": pn, "cores": cols * rows, "l1_bytes": l1})
    for pm in (1, 2):
        cores = math.ceil(mt / pm)
        if cores > grid[0] * grid[1]:
            continue
        sub = subblock(pm, nt)
        for bw in IN0_BLOCK_W:
            if sub is None or kt % bw:
                continue
            l1 = l1_bytes(pm, nt, bw, out_fp32)
            if l1 > L1_BUDGET:
                continue
            out.append({"kind": "1d", "grid": tuple(grid), "in0_block_w": bw, "out_subblock": sub, "per_core_M": pm, "per_core_N": nt,
                        "cores": cores, "l1_bytes": l1})
    out.sort(key=lambda c: (-c["cores"], -c["in0_block_w"], c["kind"]))
    return out[:max_configs]


def program_config(ttnn, c: dict):
    if c["kind"] == "2d":
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=tuple(c["grid"]), in0_block_w=int(c["in0_block_w"]), out_subblock_h=int(c["out_subblock"][0]),
            out_subblock_w=int(c["out_subblock"][1]), per_core_M=int(c["per_core_M"]), per_core_N=int(c["per_core_N"]),
            transpose_mcast=False, fused_activation=None, fuse_batch=False)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=tuple(c["grid"]), in0_block_w=int(c["in0_block_w"]), out_subblock_h=int(c["out_subblock"][0]),
        out_subblock_w=int(c["out_subblock"][1]), per_core_M=int(c["per_core_M"]), per_core_N=int(c["per_core_N"]), fuse_batch=False,
        fused_activation=None, mcast_in0=False)


def describe(pc) -> dict:
    """A program config's fields, for the report (today's config comes from the demo's function)."""
    out = {}
    for name in ("compute_with_storage_grid_size", "in0_block_w", "out_subblock_h", "out_subblock_w", "per_core_M", "per_core_N"):
        v = getattr(pc, name, None)
        out[name] = (int(v.x), int(v.y)) if hasattr(v, "x") else v
    return out


def compare(base: list, got: list) -> dict:
    """Per chip, bit for bit (the values as float: BF16 and fp32 convert exactly); else the differing count and largest difference."""
    import torch
    equal = all(a.shape == b.shape and torch.equal(a, b) for a, b in zip(base, got)) and len(base) == len(got)
    if equal:
        return {"bit_equal": True}
    diff = [int((a != b).sum()) for a, b in zip(base, got)]
    worst = max(float((a - b).abs().max()) for a, b in zip(base, got))
    scale = max(float(a.abs().max()) for a in base)
    return {"bit_equal": False, "differing": diff, "max_abs_diff": worst, "max_abs": scale}


def summarize(m: int, k: int, n: int, rows: list[dict]) -> dict:
    """The served call, the fastest bit-equal case, the fastest bit-equal case on the decode's own weight (no extra DRAM) and the
    fastest case; ms a slab saved against the served call."""
    ok = [r for r in rows if isinstance(r.get("ms"), float)]
    served = next((r for r in ok if r["case"] == "served"), None)
    base = served or next((r for r in ok if r["case"] == "resident"), None)
    equal = [r for r in ok if r.get("bit_equal") and r["case"] not in ("served", "copy")]
    best_equal = min(equal, key=lambda r: r["ms"]) if equal else None
    direct = [r for r in equal if r["case"] == "direct"]
    best_direct = min(direct, key=lambda r: r["ms"]) if direct else None
    runs = [r for r in ok if r["case"] != "copy"]
    best = min(runs, key=lambda r: r["ms"]) if runs else None

    def pick(r):
        if r is None:
            return None
        out = {key: r[key] for key in ("case", "ms", "tflops", "bit_equal", "config") if key in r}
        if base is not None:
            out["ms_a_slab_saved"] = round((base["ms"] - r["ms"]) * CALLS_PER_SLAB, 2)
        return out
    return {"served": pick(served), "best_bit_equal": pick(best_equal), "best_bit_equal_no_extra_dram": pick(best_direct),
            "best": pick(best)}


def time_traced(ttnn, mesh, call, reps: int) -> float:
    """ms a call: `reps` calls captured in one trace, replayed blocking twice, the second timed. The outputs stay alive until the trace
    is released. The capture is always ended and released, also on an error."""
    keep: list = []
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        try:
            for _ in range(reps):
                keep.append(call())
        finally:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        t0 = time.perf_counter()
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        return (time.perf_counter() - t0) * 1e3 / reps
    finally:
        ttnn.release_trace(mesh, trace)
        for t in keep:
            ttnn.deallocate(t)


def run_shape(ttnn, torch, mesh, name: str, m: int, reps: int, max_configs: int, log, bounded, budget: float,
              direct_configs: int = 4) -> list[dict]:
    k, n, out_fp32 = SHAPES[name]
    dm = importlib.import_module(f"{PKG}.ttnn.decode_matmul")
    pd = importlib.import_module(f"{PKG}.ttnn.prefill_dense")
    dram = ttnn.DRAM_MEMORY_CONFIG
    rep = ttnn.ReplicateTensorToMesh(mesh)
    cc = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                fp32_dest_acc_en=True, packer_l1_acc=False)
    dtype = ttnn.float32 if out_fp32 else None
    g = torch.Generator().manual_seed(7 + len(name))
    a_cpu = torch.randn(1, 1, m, k, generator=g)
    w_cpu = torch.randn(1, 1, k, n, generator=g) * (1.0 / math.sqrt(k))
    a = ttnn.from_torch(a_cpu, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=dram)
    w = ttnn.from_torch(w_cpu, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=dram)
    w_sharded = None
    rows: list[dict] = []
    try:
        w_sharded = ttnn.from_torch(w_cpu, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep,
                                    memory_config=dm.dram_sharded_weight_memory_config(mesh, k, n))
    except Exception as e:                                          # noqa: BLE001  (then no `served` and no `copy`)
        rows.append({"case": "served", "error": f"the width-sharded weight: {type(e).__name__}: {str(e)[:300]}"})
    today = pd.wide_prefill_matmul_program_config(mesh, m, k, n)
    grid = mesh.compute_with_storage_grid_size()
    cases = [("resident", {"today": describe(today)}, lambda: ttnn.linear(a, w, memory_config=dram, program_config=today,
                                                                          compute_kernel_config=cc, dtype=dtype))]
    swept = candidates(m, k, n, (int(grid.x), int(grid.y)), out_fp32, max_configs)
    if w_sharded is not None:
        cases.append(("served", {"today": describe(today)}, lambda: dm.prefill_linear(a, w_sharded, today, compute_kernel_config=cc,
                                                                                         dtype=dtype)))
        cases.append(("copy", {}, lambda: ttnn.to_memory_config(w_sharded, dram)))
        cases.append(("direct", {"today": describe(today)}, lambda: ttnn.linear(a, w_sharded, memory_config=dram, program_config=today,
                                                                                 compute_kernel_config=cc, dtype=dtype)))
        for c in [c for c in swept if c["kind"] == "2d"][:direct_configs]:
            cases.append(("direct", {"config": c}, (lambda c=c: ttnn.linear(a, w_sharded, memory_config=dram,
                                                                            program_config=program_config(ttnn, c),
                                                                            compute_kernel_config=cc, dtype=dtype))))
    cases.append(("default", {}, lambda: ttnn.linear(a, w, memory_config=dram, compute_kernel_config=cc, dtype=dtype)))
    for c in swept:
        cases.append(("sweep", {"config": c}, (lambda c=c: ttnn.linear(a, w, memory_config=dram, program_config=program_config(ttnn, c),
                                                                       compute_kernel_config=cc, dtype=dtype))))
    base = None
    try:
        for case, extra, call in cases:
            row = {"shape": name, "rows": m, "k": k, "n": n, "case": case, **extra}
            what = f"{name} {case} {json.dumps(extra.get('config') or extra.get('today') or {})}"
            try:
                with bounded(f"the first run of {what}", budget, log):
                    out = call()
                    ttnn.synchronize_device(mesh)
                if case != "copy":
                    chips = [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(out)]
                    if case == "resident":
                        base = chips
                    row.update(compare(base, chips) if base is not None else {"bit_equal": None})
                ttnn.deallocate(out)
                with bounded(f"the timing trace of {what}", budget, log):
                    ms = time_traced(ttnn, mesh, call, reps)
                row.update(ms=round(ms, 4), tflops=round(tflops(m, k, n, ms), 1) if case != "copy" else None)
            except Exception as e:                                  # noqa: BLE001  (a config the op refuses is reported, not fatal)
                row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            log(json.dumps(row))
            rows.append(row)
    finally:
        for t in (a, w, w_sharded):
            if t is not None:
                ttnn.deallocate(t)
    return rows


def main(argv: list[str]) -> int:
    own, engine_argv = (argv[: argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="2048")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--max-configs", type=int, default=14, help="swept configs per projection (besides today's and ttnn's own)")
    ap.add_argument("--shapes", default="down,up")
    ap.add_argument("--direct-configs", type=int, default=4, help="swept 2D configs also run on the width-sharded weight itself")
    ns = ap.parse_args(own)
    import engine_main as M
    import host_profiles as H
    import prefill_probe as PP
    import slab_check as SC
    ens = M.build_parser().parse_args(["--serve", *engine_argv])
    ens.hardware_profile = ens.hardware_profile or H.detect().name
    ens.checkpoint = ens.checkpoint or str(M.paths.CHECKPOINT)
    M.pin_cpus(ens)
    M.demo_environment(ens)
    report: dict = {"tool": "tt/tools/gr_mm_probe.py", "rows": ns.rows, "reps": ns.reps, "engine_args": engine_argv, "cases": []}

    def log(msg: str) -> None:
        print(msg, flush=True)

    import torch
    with SC.bounded("the mesh open", SC.STEP_BUDGET_S, log):
        ttnn, mesh = PP.open_mesh(ens, log)
    try:
        report["grid"] = [int(mesh.compute_with_storage_grid_size().x), int(mesh.compute_with_storage_grid_size().y)]
        for m in (int(r) for r in ns.rows.split(",") if r):
            for name in ns.shapes.split(","):
                report["cases"] += run_shape(ttnn, torch, mesh, name, m, ns.reps, ns.max_configs, log, SC.bounded, SC.STEP_BUDGET_S,
                                             ns.direct_configs)
    finally:
        report["close_errors"] = PP.close_mesh(ttnn, mesh)
        report["summary"] = {f"{name} {m}": summarize(m, *SHAPES[name][:2], [r for r in report["cases"]
                                                                              if r["shape"] == name and r["rows"] == m])
                             for name in SHAPES for m in sorted({r["rows"] for r in report["cases"]})}
        Path(ns.out).write_text(json.dumps(report, indent=1) + "\n")
        log(json.dumps(report["summary"], indent=1))
    return 0 if not report["close_errors"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
