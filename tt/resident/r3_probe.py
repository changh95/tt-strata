"""P1 R3 probe: two numerics questions of the router and the matmuls, in one device run, on its own kernels (tt/resident/r3_probe_kernels;
nothing of the engine is built or changed). One core per chip, the same program and data on the 4 chips (their results are compared).

  (a) the router as a HiFi4 regular matmul (matmul_tiles; the streamers' compute config is HiFi4) with the 1 x 32 bf16 tiles of h as in0
      (the engine's cb_h) on a real layer's bf16 router [2560 x 512], fp32 logits: rel against the exact logits (fp64 sums of the exact
      products), the top-10 set against exact and against Ref A''s routing of the same tokens;
  (b) custom_mm (LoFi only, custom_mm.h:38) on the same rows with the router's weights stored bf16 / bf8 / bf4: against the exact products
      (output rounded to bf16) and against fn_moe's LoFi emulation (keep_bits: SrcA = the weights 5 significand bits, SrcB = h 7):
      does Blackhole's custom_mm truncate bf8 and bf16 weights to 5 bits (the engine's bf8 projections too)?

The rows are real MoE inputs: layer L's dumped residual (strata-data/ref/dump-q2_0) through its attention half and mlp hyper-connection
read in the demo's oracle with Strata's pack (r3_check.capture_moe_inputs), R / 2 tokens of each of the two items.

    python -m r3_probe device [--layer 24] [--rows 64]        (through tt/tools/resident_bench.py; RESIDENT_MODEL=flashnext)
    python -m r3_probe cpu [--layer 24] [--rows 64]           the same analysis with the device replaced by the emulations (a dry run)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

import fn_moe as M
import r3_check as C

KDIR = Path(__file__).resolve().parent / "r3_probe_kernels"
KT, NT = M.HT, M.NE // 32        # 80 K tiles, 16 column tiles


def rows_of(ns):
    """R real MoE inputs of layer ns.layer (bf16 values) and their Ref A' top-10 ids."""
    xs, want = [], []
    for L, k, X, ids in C.capture_moe_inputs(ns.pack, ns.tier, ns.dump, [ns.layer]):
        idx = torch.linspace(0, X.shape[0] - 1, ns.rows // 2).round().long()
        xs.append(X[idx])
        want.append(ids[idx])
    return M.bf16(torch.cat(xs)), torch.cat(want)


def weight_tiles(w: torch.Tensor) -> torch.Tensor:
    """The router [512, 2560] as W^T's tiles, column tile c's Kt K tiles together: [Nt Kt 32, 32] (tile c Kt + k = W^T[32 k.., 32 c..])."""
    wt = w.T.contiguous()
    return torch.cat([wt[32 * k: 32 * k + 32, 32 * c: 32 * c + 32] for c in range(NT) for k in range(KT)])


def topk_sets(logits: torch.Tensor) -> list:
    keys = torch.tensor([[M.f32_key(M.f32_bits(float(v))) for v in row] for row in logits])
    return [set(torch.argsort(-k, stable=True)[:M.TOPK].tolist()) for k in keys]


def run_device(X: torch.Tensor, w: torch.Tensor):
    """(a)'s logits [R, 512] fp32 and (b)'s outputs per weight copy [3, R, 512] (bf16 values), chip 0's; and whether the chips agree."""
    import ttnn
    R = X.shape[0]
    with C.device_session() as mesh:
        rep = ttnn.ReplicateTensorToMesh(mesh)
        dram = ttnn.DRAM_MEMORY_CONFIG
        put = lambda t, dt, layout: ttnn.from_torch(t, dtype=dt, layout=layout, device=mesh, memory_config=dram, mesh_mapper=rep)  # noqa: E731
        x_t = put(X, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        wt = weight_tiles(w)
        w16, w8, w4 = (put(wt, dt, ttnn.TILE_LAYOUT) for dt in (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b))
        out_a = put(torch.zeros(R * NT * 32, 32), ttnn.float32, ttnn.TILE_LAYOUT)
        out_b = put(torch.zeros(3 * R, NT * 32), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.synchronize_device(mesh)
        core = ttnn.CoreCoord(0, 0)
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])

        def cb(idx, pages, dt, page, tiny=False):
            fd = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page,
                                         **({"tile": ttnn.TileDescriptor(1, 32)} if tiny else {}))
            return ttnn.CBDescriptor(total_size=pages * page, core_ranges=crs, format_descriptors=[fd])

        cbs = [cb(0, R * KT, ttnn.bfloat16, 64, tiny=True), cb(1, 2 * KT, ttnn.bfloat16, 2048), cb(2, 2 * KT, ttnn.bfloat8_b, 1088),
               cb(3, 2 * KT, ttnn.bfloat4_b, 576), cb(16, 2, ttnn.float32, 4096), cb(17, 16, ttnn.bfloat16, 64, tiny=True)]
        ct = [R, KT, NT]

        def rt(args):
            r = ttnn.RuntimeArgs()
            r[core.x][core.y] = args
            return r

        cc = ttnn.ComputeConfigDescriptor()
        cc.math_fidelity = ttnn.MathFidelity.HiFi4
        cc.fp32_dest_acc_en = True
        cc.dst_full_sync_en = True
        k = lambda src, args, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=str(KDIR / src), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt(args), config=cfg)
        kernels = [
            k("probe_reader.cpp", [x_t.buffer_address(), w16.buffer_address(), w8.buffer_address(), w4.buffer_address()],
              ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.RISCV_1_default)),
            k("probe_writer.cpp", [out_a.buffer_address(), out_b.buffer_address()],
              ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default)),
            k("probe_compute.cpp", [], cc),
        ]
        program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        pd = ttnn.MeshProgramDescriptor()
        n = mesh.get_num_devices()
        pd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, n - 1))] = program
        t0 = time.time()
        ttnn.generic_op([x_t, w16, w8, w4, out_a, out_b], pd)
        ttnn.synchronize_device(mesh)
        dt_s = time.time() - t0
        comp = ttnn.ConcatMeshToTensor(mesh, dim=0)
        a = ttnn.to_torch(out_a, mesh_composer=comp).float().reshape(n, R, NT, 32, 32)[:, :, :, 0, :].reshape(n, R, NT * 32)
        b = ttnn.to_torch(out_b, mesh_composer=comp).float().reshape(n, 3, R, NT * 32)
        same = bool(all(torch.equal(a[0], a[i]) and torch.equal(b[0], b[i]) for i in range(1, n)))
    return a[0], b[0], same, dt_s


def analyse(X, w, want, a, b) -> dict:
    rel = C.rel
    exact = (X.double() @ w.double().T).float()
    sets_exact, sets_a = topk_sets(exact), topk_sets(a)
    want_sets = [set(r.tolist()) for r in want]
    out = dict(a_hifi4=dict(
        rel_vs_exact=float(f"{rel(a, exact):.3g}"), max_abs_vs_exact=float(f"{float((a - exact).abs().max()):.3g}"),
        same_top10_as_exact=f"{sum(x == y for x, y in zip(sets_a, sets_exact))}/{len(sets_a)}",
        same_top10_as_ref_a=f"{sum(x == y for x, y in zip(sets_a, want_sets))}/{len(sets_a)}",
        exact_same_top10_as_ref_a=f"{sum(x == y for x, y in zip(sets_exact, want_sets))}/{len(sets_a)}"))
    Xl = M.keep_bits(X, M.LOFI_B)
    for f, (name, wf) in enumerate((("bf16", w), ("bf8", M.bf8(w)), ("bf4", M.bf4(w)))):
        dev = b[f]
        ex = (X.double() @ wf.double().T).float()
        lo = (Xl.double() @ M.keep_bits(wf, M.LOFI_A).double().T).float()
        out[f"b_custom_mm_{name}"] = dict(
            rel_vs_exact=float(f"{rel(dev, M.bf16(ex)):.3g}"), rel_vs_lofi_emulation=float(f"{rel(dev, M.bf16(lo)):.3g}"),
            bits_equal_exact_rne=round(float((dev == M.bf16(ex)).float().mean()), 4),
            bits_equal_lofi_rne=round(float((dev == M.bf16(lo)).float().mean()), 4),
            bits_equal_lofi_trunc=round(float((dev == M.keep_bits(lo, 8)).float().mean()), 4),
            lofi_emulation_rel_vs_exact=float(f"{rel(lo, ex):.3g}"))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("device", "cpu"))
    ap.add_argument("--layer", type=int, default=24)
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--pack", default="/home/ttuser/experiments/strata/strata-data/packs/ista-qwen3.8-flash-next-gsq-rco")
    ap.add_argument("--tier", default="Q2_0")
    ap.add_argument("--dump", default="/home/ttuser/experiments/strata/strata-data/ref/dump-q2_0")
    ap.add_argument("--out")
    ns = ap.parse_args(argv)
    t0 = time.time()
    X, want = rows_of(ns)
    w = M.PackMoe(ns.pack, ns.tier).layer(ns.layer).router
    print(f"rows: {X.shape[0]} real MoE inputs of layer {ns.layer} ({time.time() - t0:.0f} s)", flush=True)
    res = dict(mode=ns.mode, layer=ns.layer, rows=X.shape[0])
    if ns.mode == "device":
        a, b, same, dt_s = run_device(X, w)
        res.update(chips_agree=same, run_s=round(dt_s, 2))
    else:                               # the emulations in place of the device: (a) exact, (b) LoFi with an RNE bf16 output
        a = (X.double() @ w.double().T).float()
        Xl = M.keep_bits(X, M.LOFI_B)
        b = torch.stack([M.bf16((Xl.double() @ M.keep_bits(wf, M.LOFI_A).double().T).float()) for wf in (w, M.bf8(w), M.bf4(w))])
    res.update(analyse(X, w, want, a, b))
    print(json.dumps(res, indent=1), flush=True)
    if ns.out:
        open(ns.out, "w").write(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
