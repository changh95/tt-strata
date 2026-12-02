"""P1 R3 probe 2: the compute cost and the accuracy of the matmul paths for bf8 weights with the engine's 1 x 32 activation tiles, from L1
only (its own kernels, tt/resident/r3_probe2_kernels; nothing of the engine is built or changed). One core per chip, the same program and
data on the 4 chips; one program per variant, run one after another in one device session:

    custom_mm LoFi ct 1 (the engine's projections) and ct 8; matmul_tiles at LoFi / HiFi2 / HiFi4; matmul_block (ct weight tiles per call
    sharing the in0 tile; its kt_dim is only in0's row stride, matmul.h:238-277) at HiFi2 with ct 1 / 4 / 8 and at HiFi4 with ct 8;
    and the router's own case, bf16 weights with matmul_tiles at LoFi / HiFi2 / HiFi4 (half the columns: L1).

The stamps are taken after tensix_sync (the packer's real progress; a bare PACK-thread stamp is the RISC-V's issue time, which runs ahead)
and the writer only copies each output to L1 (its DRAM writes come after the loop), so the loop is the compute's own rate.

Rows: R real MoE inputs of layer L (r3_check.capture_moe_inputs, as r3_probe); weights: the first N column tiles of that layer's router as
a [2560 x 32 N] bf8 matrix (ttnn's conversion). Per variant: wall-clock ticks per product tile ([1 x 32] x [32 x 32]) over the compute loop
(the PACK thread, first output to last; cycles if the wall clock runs at AICLK), and the fp32 outputs against the exact products (fp64 sums
of the bf16 rows and the bf8 weights) and against fn_moe's LoFi emulation (weights 5, activations 7 significand bits): rel, max relative,
and the fraction bit-equal in fp32. The DRAM budget of a GDN layer is about 72 ns per bf8 tile per streamer core (19 MB per chip at
480 GB/s over 32 cores x ~550 tiles).

    python -m r3_probe2 device [--layer 24] [--rows 16] [--cols 8]    (through tt/tools/resident_bench.py; RESIDENT_MODEL=flashnext)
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
import r3_probe as P1

KDIR = Path(__file__).resolve().parent / "r3_probe2_kernels"
KT = M.HT
# (name, mode, ct, fidelity name, weight dtype)
VARIANTS = (
    ("custom_mm_ct1_lofi", 0, 1, "LoFi", "bf8"),
    ("custom_mm_ct8_lofi", 0, 8, "LoFi", "bf8"),
    ("matmul_tiles_lofi", 1, 1, "LoFi", "bf8"),
    ("matmul_tiles_hifi2", 1, 1, "HiFi2", "bf8"),
    ("matmul_tiles_hifi4", 1, 1, "HiFi4", "bf8"),
    ("matmul_block_ct1_hifi2", 2, 1, "HiFi2", "bf8"),
    ("matmul_block_ct4_hifi2", 2, 4, "HiFi2", "bf8"),
    ("matmul_block_ct8_hifi2", 2, 8, "HiFi2", "bf8"),
    ("matmul_block_ct8_hifi4", 2, 8, "HiFi4", "bf8"),
    ("router_bf16_matmul_tiles_lofi", 1, 1, "LoFi", "bf16"),
    ("router_bf16_matmul_tiles_hifi2", 1, 1, "HiFi2", "bf16"),
    ("router_bf16_matmul_tiles_hifi4", 1, 1, "HiFi4", "bf16"),
    # (the engine's kProjHiFi pack: a regular matmul's DEST tile into a bf16 1 x 32 tile, by pack_tile and by pack_block_contiguous)
    ("matmul_tiles_hifi2_pack_tiny_bf16", 3, 1, "HiFi2", "bf8"),
    ("matmul_tiles_hifi2_packblock_tiny_bf16", 4, 1, "HiFi2", "bf8"),
)
W_TILE = {"bf8": 1088, "bf16": 2048}


def weight_tiles(w_kn: torch.Tensor, ct: int) -> torch.Tensor:
    """W [K, N] as tiles in groups of ct columns, each group's K rows of ct tiles row-major (tile (c // ct) K ct + k ct + c % ct =
    W[32 k.., 32 c..]); ct 1 = column after column: [N K 32, 32]."""
    K, N = w_kn.shape[0] // 32, w_kn.shape[1] // 32
    t = lambda k, c: w_kn[32 * k: 32 * k + 32, 32 * c: 32 * c + 32]  # noqa: E731
    return torch.cat([t(k, g * ct + j) for g in range(N // ct) for k in range(K) for j in range(ct)])


def run_variant(mesh, X, w_kn, mode, ct, fid, wdt, ns):
    import ttnn
    R, N = X.shape[0], w_kn.shape[1] // 32
    wtt = {"bf8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16}[wdt]
    rep = ttnn.ReplicateTensorToMesh(mesh)
    dram = ttnn.DRAM_MEMORY_CONFIG
    put = lambda t, dt, layout: ttnn.from_torch(t, dtype=dt, layout=layout, device=mesh, memory_config=dram, mesh_mapper=rep)  # noqa: E731
    x_t = put(X, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    w_t = put(weight_tiles(w_kn, ct), wtt, ttnn.TILE_LAYOUT)
    out = put(torch.zeros(R, N * 32), ttnn.bfloat16 if mode >= 3 else ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
    ts = put(torch.zeros(1, 16, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    ttnn.synchronize_device(mesh)
    core = ttnn.CoreCoord(0, 0)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])

    def cb(idx, pages, dt, page, tiny=False):
        fd = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page, **({"tile": ttnn.TileDescriptor(1, 32)} if tiny else {}))
        return ttnn.CBDescriptor(total_size=pages * page, core_ranges=crs, format_descriptors=[fd])

    cbs = [cb(0, R * KT, ttnn.bfloat16, 64, tiny=True), cb(1, N * KT, wtt, W_TILE[wdt]),
           cb(16, 8, ttnn.float32, 128, tiny=True), cb(17, 8, ttnn.float32, 4096), cb(18, 1, ttnn.uint32, 64),
           cb(19, 1, ttnn.uint32, R * N * 128),                   # (the writer's L1 staging of the outputs)
           cb(20, 8, ttnn.bfloat16, 64, tiny=True)]               # (modes 3, 4: the bf16 1 x 32 output tiles)
    ctargs = [R, KT, N, mode, ct, W_TILE[wdt]]

    def rt(args):
        r = ttnn.RuntimeArgs()
        r[core.x][core.y] = args
        return r

    cc = ttnn.ComputeConfigDescriptor()
    cc.math_fidelity = getattr(ttnn.MathFidelity, fid)
    cc.fp32_dest_acc_en = True
    cc.dst_full_sync_en = True
    k = lambda src, args, cfg: ttnn.KernelDescriptor(  # noqa: E731
        kernel_source=str(KDIR / src), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
        compile_time_args=ctargs, runtime_args=rt(args), config=cfg)
    kernels = [
        k("p2_reader.cpp", [x_t.buffer_address(), w_t.buffer_address()],
          ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.RISCV_1_default)),
        k("p2_writer.cpp", [out.buffer_address(), ts.buffer_address()],
          ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default)),
        k("p2_compute.cpp", [], cc),
    ]
    pd = ttnn.MeshProgramDescriptor()
    n = mesh.get_num_devices()
    pd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, n - 1))] = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    ttnn.generic_op([x_t, w_t, out, ts], pd)
    ttnn.synchronize_device(mesh)
    comp = ttnn.ConcatMeshToTensor(mesh, dim=0)
    o = ttnn.to_torch(out, mesh_composer=comp).float().reshape(n, R, N * 32)
    t = (ttnn.to_torch(ts, mesh_composer=comp).to(torch.int64) & 0xFFFFFFFF).reshape(n, 16)
    same = bool(all(torch.equal(o[0], o[i]) for i in range(1, n)))
    ticks = [int((t[i, 1] - t[i, 0]) % 2**32) for i in range(n)]
    for tt in (x_t, w_t, out, ts):
        ttnn.deallocate(tt)
    return o[0], ticks, same


def analyse(X, w8_kn, dev) -> dict:
    exact = (X.double() @ w8_kn.double()).float()
    lofi = (M.keep_bits(X, M.LOFI_B).double() @ M.keep_bits(w8_kn, M.LOFI_A).double()).float()
    relmax = lambda a, b: float(((a - b).abs() / (b.abs() + 1e-3 * b.abs().mean())).max())  # noqa: E731
    return dict(rel_vs_exact=float(f"{C.rel(dev, exact):.3g}"), rel_vs_lofi_emulation=float(f"{C.rel(dev, lofi):.3g}"),
                max_rel_vs_exact=float(f"{relmax(dev, exact):.3g}"),
                fp32_equal_exact=round(float((dev == exact).float().mean()), 4), fp32_equal_lofi=round(float((dev == lofi).float().mean()), 4))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("device",))
    ap.add_argument("--layer", type=int, default=24)
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--cols", type=int, default=8, help="weight column tiles (a multiple of 8)")
    ap.add_argument("--pack", default="/home/ttuser/experiments/strata/strata-data/packs/ista-qwen3.8-flash-next-gsq-rco")
    ap.add_argument("--tier", default="Q2_0")
    ap.add_argument("--dump", default="/home/ttuser/experiments/strata/strata-data/ref/dump-q2_0")
    ap.add_argument("--only", help="comma-separated variant names (default all)")
    ap.add_argument("--out")
    ns = ap.parse_args(argv)
    t0 = time.time()
    X, _ = P1.rows_of(argparse.Namespace(layer=ns.layer, rows=ns.rows, pack=ns.pack, tier=ns.tier, dump=ns.dump))
    w = M.PackMoe(ns.pack, ns.tier).layer(ns.layer).router[: 32 * ns.cols]      # [32 N, 2560] bf16 values
    w8_kn = M.bf8(w).T.contiguous()           # [2560, 32 N] on the bf8 grid (ttnn's conversion maps such values to themselves: r3_check upload)
    w16_kn = w[: 16 * ns.cols].bfloat16().float().T.contiguous()  # (bf16: half the columns, the router's own weights)
    print(f"rows: {X.shape[0]} real MoE inputs of layer {ns.layer}, weights [2560 x {32 * ns.cols}] bf8 ({time.time() - t0:.0f} s)", flush=True)
    res = dict(mode="device", layer=ns.layer, rows=X.shape[0], cols=ns.cols, variants={})
    only = set(ns.only.split(",")) if ns.only else None
    outs = {}
    with C.device_session() as mesh:
        for name, mode, ct, fid, wdt in VARIANTS:
            if only and name not in only:
                continue
            w_kn = w8_kn if wdt == "bf8" else w16_kn
            dev, ticks, same = run_variant(mesh, X, w_kn, mode, ct, fid, wdt, ns)
            outputs = X.shape[0] * (w_kn.shape[1] // 32) // ct
            per_tile = sorted(ticks)[len(ticks) // 2] / ((outputs - 1) * ct * KT)
            row = dict(ticks_per_tile=round(per_tile, 2), ticks_per_tile_chips=[round(t_ / ((outputs - 1) * ct * KT), 2) for t_ in ticks],
                       chips_agree=same, **analyse(X, w_kn, dev))
            if mode >= 3 and "matmul_tiles_hifi2" in outs:              # (the same products: the bf16 pack of the fp32 result?)
                ref16 = outs["matmul_tiles_hifi2"].bfloat16().float()
                row["bf16_equal_to_fp32_variant_rounded"] = round(float((dev == ref16).float().mean()), 4)
                row["bf16_close_to_fp32_variant"] = round(float(((dev - outs["matmul_tiles_hifi2"]).abs()
                                                                 <= 2 ** -7 * outs["matmul_tiles_hifi2"].abs() + 1e-30).float().mean()), 4)
            outs[name] = dev
            res["variants"][name] = row
            print(f"{name}: {json.dumps(row)}", flush=True)
    if ns.out:
        open(ns.out, "w").write(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
