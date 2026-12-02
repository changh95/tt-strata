#!/usr/bin/env python3
"""R4 device reference: the rows the demo's own QSA decode writes (and its output) for given inputs, so the resident's QSA can be
compared with them, not only with the CPU mirror. A later request may reuse a prefix the resident decoded: the demo prefill then reads
the resident's KV / ring / compressed rows, which must match what the demo decode would have written.

Per position P (one fresh state each): an oracle prefill (tt/qsa.py Qwen38QSA, the pack's weights) of P random hidden rows gives the
history; the demo layer's generic state is seeded from it (ttnn.copy_host_to_device_tensor into its fixed buffers, in the demo's
layouts: packed KV [1,1,C,512] ROW_MAJOR pair-grouped, compressed index [1,1,C/4+32,128] TILE replicated (the last 32 rows zero), the
raw-key ring [1,1,32,128] TILE (rows < P % 4 the open block's keys, rows 4.. zero), the KV staging tile [1,1,32,512] TILE pair-grouped
(rows < P % 32 the cache rows of P's 32-row block: the decode writes the whole block back from it)); then one decode step
(forward_decode_generic, the fused default) of a random row x at P. Saved per P: the seed, x, the demo's KV row P (per chip), ring row
P % 4, compressed row P // 4 (written every step: final at P % 4 == 3, else the running mean), the layer output [2560], and the
oracle's step (output, K / V row, selected rows) for the same inputs.

    resident_bench.py qsa_demo_rows --positions 37,38,39,40,2051,2052,2053,2054 --context 8192 --out r0/qsa-demo-rows.pt
(pinned tt-metal, RESIDENT_MODEL=flashnext). Recipe: tt-metal models/demos/blackhole/qwen38_flash_next tests/test_qsa_tp.py (module and
weights), ttnn/qsa.py allocate_generic_state / forward_decode_generic / derive_qsa_position_inputs, ttnn/model.py Qwen38TTNNRoPETable,
ttnn/contracts.py Qwen38TTNNDevicePosition (from the prefill agent, 2026-12-03).
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "quant"))
sys.path.insert(0, str(HERE.parent / "tools"))
import fn_qsa as Q  # noqa: E402


def demo_inputs(seed: int, P: int) -> torch.Tensor:
    """The rows x_0 .. x_P [P + 1, 2560] of position P's case: normal, each row scaled to rms 1 — the resident's check (r2_check
    demo-rows) feeds x_P through its identity mixer (x_in = x / rms(x)), so both layers see the same input"""
    g = torch.Generator().manual_seed(seed * 1_000_003 + P)
    xs = torch.randn(P + 1, Q.H, generator=g)
    return xs * torch.rsqrt(xs.square().mean(-1, keepdim=True))


def host_tensors(state, P: int, C: int, w: dict) -> dict:
    """The demo state's buffers seeded from the oracle's history of P tokens (fn_qsa.Cache's rows, in the demo's per-chip layouts):
    kv [1, 4, C, 512] (chip d: KV head d // 2), comp [1, 1, C / 4 + 32, 128], ring [1, 1, 32, 128], staging [1, 4, 32, 512]"""
    cache = Q.Cache.from_oracle(state, w, C) if state is not None else Q.Cache(C)
    kv = torch.stack([cache.kv[d // 2] for d in range(4)])[None]
    ring = torch.zeros(1, 1, 32, Q.ID, dtype=torch.bfloat16)
    ring[0, 0, :Q.RATIO] = cache.ring  # (slots past P % 4 zero, as a prefill leaves the ring)
    base = P - P % 32
    staging = torch.zeros(1, 4, 32, 2 * Q.HD, dtype=torch.bfloat16)
    staging[0, :, :P % 32] = kv[0, :, base:P]
    return dict(kv=kv, comp=cache.comp[None, None].clone(), ring=ring, staging=staging)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--positions", default="37,38,39,40,2051,2052,2053,2054")
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--pack", default="/home/ttuser/experiments/strata/strata-data/packs/ista-qwen3.8-flash-next-gsq-rco")
    ap.add_argument("--tier", default="Q2_0")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--out", required=True)
    ns = ap.parse_args(argv)
    import ttnn
    import paths
    import pack_source
    tm = Q.demo_modules()  # (puts the tt-metal tree on the path)
    from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
    from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import Qwen38TPHarness
    from models.demos.blackhole.qwen38_flash_next.tt.qsa import Qwen38QSA, Qwen38QSAWeights
    from models.demos.blackhole.qwen38_flash_next.ttnn import ple as ttnn_ple
    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as tq
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (FABRIC_CONFIG, Qwen38TTNNDevicePosition,
                                                                         replicate_tensor_2d_mesh_mapper)
    from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNRoPETable
    del tm
    undo = pack_source.install(Qwen38Checkpoint, ttnn_ple, pack_source.Pack.from_dir(ns.pack, ns.tier))
    C, L = ns.context, ns.layer
    # (the demo's fused block scores, ttnn/qsa.py _score_blocks_fused: the score row is reshaped into C / 4 / 1024 pages of 1,024 and the
    # row deallocated; with one page (C = 4096) the shape is unchanged and ttnn.reshape returns the row itself (pinned tt-metal
    # ttnn/cpp/ttnn/operations/data_movement/reshape_view/reshape.cpp:327), so the all-gather gets a freed tensor — qsa-demo-rows-b
    # died in MeshDevice::shape() under ttnn::all_gather. Two or more pages make the reshape a real op; the served contexts have 32+)
    if C // 4 < 2 * 1024:
        raise SystemExit(f"--context {C}: the demo's fused block-score gather needs C / 4 >= 2048 (C >= 8192)")
    rows = []
    ttnn.set_fabric_config(**FABRIC_CONFIG)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=0)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            h = Qwen38TPHarness(mesh, Path(tmp), Path(ns.checkpoint or paths.CHECKPOINT))
            weights = tq.Qwen38TTNNQSAWeights.from_checkpoint(h.checkpoint, h.placement, mesh, h.contract, h.component_cache_root,
                                                              layer_index=L, tt_metal_sha=h.tt_metal_sha)
            layer = tq.Qwen38TTNNQSA(mesh, h.contract, weights, layer_index=L, rms_norm_eps=h.config.rms_norm_eps,
                                     max_context=h.config.max_position_embeddings, allocated_context=C, collective_topology=h.topology)
            orc = Qwen38QSA(Qwen38QSAWeights.from_checkpoint(h.checkpoint, L))
            wq = {f: getattr(orc.weights, f) for f in ("qg", "k", "v", "out", "q_norm", "k_norm", "index_qk", "index_q_norm",
                                                       "index_k_norm")}
            table = Qwen38TTNNRoPETable.build(mesh, h.contract, h.config, C)
            consts = tq.Qwen38TTNNQSAPositionConstants.build(mesh, h.contract, C // Q.RATIO)
            for P in (int(p) for p in ns.positions.split(",")):
                t0 = time.time()
                xs = demo_inputs(ns.seed, P)
                st = Q.oracle_run(orc, xs[:P])[1] if P else None
                ht = host_tensors(st, P, C, wq)
                state = layer.allocate_generic_state()
                for name, key, mapper_dims, layout in (("packed_kv_cache", "kv", (None, 1), ttnn.ROW_MAJOR_LAYOUT),
                                                       ("compressed_index_cache", "comp", None, ttnn.TILE_LAYOUT),
                                                       ("raw_key_ring", "ring", None, ttnn.TILE_LAYOUT),
                                                       ("kv_staging", "staging", (None, 1), ttnn.TILE_LAYOUT)):
                    # (replicated: the demo's (1, 4) two-axis replicate, contracts.py replicate_tensor_2d_mesh_mapper — the copy takes the
                    # host tensor's topology, and the state check wants distribution (1, 4); ReplicateTensorToMesh gives (4,))
                    mapper = (ttnn.ShardTensor2dMesh(mesh, mesh_shape=(1, 4), dims=mapper_dims) if mapper_dims
                              else replicate_tensor_2d_mesh_mapper(mesh))
                    host = ttnn.from_torch(ht[key], dtype=ttnn.bfloat16, layout=layout, mesh_mapper=mapper)
                    ttnn.copy_host_to_device_tensor(host, getattr(state, name))
                pos = Qwen38TTNNDevicePosition.allocate(mesh, h.contract, position=P)
                qpos = tq.derive_qsa_position_inputs(pos.scalar, consts)
                ir = pos.index_row()
                rope = table.rows(pos.rope_index_row(ir), pos.rope_block_start_index_row(ir))
                xdev = h.upload_sharded(Q.bf16(xs[P]).reshape(1, 1, 1, Q.H))
                out = layer.forward_decode_generic(xdev, state, cos=rope.cos, sin=rope.sin, block_start_cos=rope.block_start_cos,
                                                   block_start_sin=rope.block_start_sin, position=qpos)
                ttnn.synchronize_device(mesh)
                got = h.download_sharded(out).reshape(-1)
                kv = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(state.packed_kv_cache)]
                ring = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(state.raw_key_ring)]
                comp = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(state.compressed_index_cache)]
                want, st2, sel = Q.oracle_run(orc, xs[P:P + 1], st, P)
                rows.append(dict(P=P, seed=ns.seed, x=Q.bf16(xs[P]), demo_out=got, demo_kv_row=torch.stack([k.reshape(-1, 512)[P] for k in kv]),
                                 demo_ring_row=torch.stack([r.reshape(-1, Q.ID)[P % Q.RATIO] for r in ring]),
                                 demo_comp_row=torch.stack([c.reshape(-1, Q.ID)[P // Q.RATIO] for c in comp]),
                                 oracle_out=want[0], oracle_k=st2.keys[0, :, P], oracle_v=st2.values[0, :, P],
                                 oracle_rows=torch.nonzero(sel[0]).flatten()))
                r = rows[-1]
                rel = float((r["demo_out"].float() - r["oracle_out"].float()).norm() / r["oracle_out"].float().norm())
                print(f"demo rows P={P}: out vs oracle rel {rel:.3e}; {time.time() - t0:.1f} s", flush=True)
                for t in (xdev, out):
                    ttnn.deallocate(t)
                layer.release_generic_state(state)
            del wq
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        undo()
    torch.save(dict(context=C, layer=L, rows=rows, inputs="unit-rms"), ns.out)  # (demo_inputs: r2_check demo-rows needs it)
    return 0


if __name__ == "__main__":
    sys.exit(main())
