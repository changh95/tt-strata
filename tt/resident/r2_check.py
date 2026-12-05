#!/usr/bin/env python3
"""P1 R2 C1/C2: the engine's hyper-connections (layout A, docs/tt/resident-r2-hc.md 4.3; tt/resident/fn_hc.py) against the demo's own CPU
oracle, CPU only (no ttnn device; ttnn is imported for its dtypes only, with TT_VISIBLE_DEVICES= set):

    r2_check gr    --pack DIR [--residuals residuals.pt] [--layers 2,12,24,47] [--tokens 32]
        every GR of the layers (and the final mixer) on real residuals: fn_hc.hc_read_device (bfp8 weights, the slots' bf16 rounding,
        ss as hi / lo, HiFi2 operands) against reference.gated_residual_read + the injection; also with fp32 slots and with exact weights
    r2_check ple   --pack DIR [--steps 12]
        the PLE alone: fn_hc.ple_device_step against tt/ple.py Qwen38PLE (a stub host embedding over the pack's n-gram table), the
        same residual and tokens, 12+ steps so the 9-row conv state fills
    r2_check chain --pack DIR [--steps 12] [--exact-hc]
        torch_step(hc=HcRef) on pack layers 0, 1, 2 (GDN + the shared expert as R1's SwiGLU, the PLE at layer 1) + an empty attention
        layer, against the demo chain (tt/gdn.py Qwen38GDN, gated_residual_read / write, Qwen38PLE, the same SwiGLU in bf16) and the
        final mixer: per step R (pcc, rel), every GR's x_in, and the final mixer's output

(through the demo's interpreter: TT_VISIBLE_DEVICES= ../strata-deps/tt-metal/python_env/bin/python -m r2_check ..., RESIDENT_MODEL=flashnext)

Device modes (R2 D1, the kernels' hc path; through tt/tools/resident_bench.py like r3_check, the lead's runs only):

    r2_check device [--steps 3] [--tap-layer 1] [--preset real | identity] [--time-steps 0] [--timeline]
        pack layers 0, 1, 2 (GDN) + a zero attention layer, their real GRs (copy per GR), the mlp half R3's bf8 shared expert (fixed
        records with no routed expert, gate 1) on device, against torch_step(hc=fn_hc.HcRef) with the same mlp half (exact and with
        custom_mm's LoFi). Per step: R after every half-layer (the writer's R dump) against both references, per chip and branch;
        plumbing (hub taps of the tap layer's rounds DJ_attn, x_in_attn, y_attn, DJ_mlp, x_in_mlp): each round recomputed from the
        device's own inputs (its R dump, its DJ tap) so a mismatch names the round, then against the references' own vectors; per unit
        owner (streamer model.hc_unit_streamer(u)), ss streamer, up streamer (chip, j) errors. --preset identity: GR weights dj = 0, up = 0, gamma = 1 / 2
        (a = 1, x_in = rmsnorm(R), all branches equal): the device's R against the plain torch_step (hc=None) as well
    r2_check timing [--n-layers 48] [--gr-copies 4] [--time-steps 50] [--timeline] [--no-hc]
        the 48-layer skeleton of r3_check timing --shared (random weights, fixed records, bf8 shared expert) with the hyper-connections
        (random GR weights, --gr-copies distinct), traced step time; --timeline: the hub's round times by kind (DJ, gather, y) and the
        streamers' GR read times. --no-hc: the same skeleton without (r3_check timing --shared)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F_

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("RESIDENT_MODEL", "flashnext")
TM = HERE.parents[2] / "strata-deps" / "tt-metal"
PACK = "/home/ttuser/experiments/strata/strata-data/packs/ista-qwen3.8-flash-next-gsq-rco"
EOS, VOCAB = 248044, 248320


def pcc(a, b) -> float:
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def rel(a, b) -> float:
    return float((a.float() - b.float()).norm() / (b.float().norm() + 1e-30))


def cpu_quantize_everywhere():
    """flashnext / the engine round weights with ttnn's host converter, which opens the cluster: use fn_moe.cpu_quantize instead."""
    import fn_moe
    import qwen36_resident.common as common
    import qwen36_resident.model as model_mod
    common.quantize = model_mod.quantize = fn_moe.cpu_quantize
    if common.MODEL == "flashnext":  # (host-build of the 27B: no Flash-Next loader)
        import flashnext
        flashnext.quantize = fn_moe.cpu_quantize


def demo():
    sys.path.insert(0, str(TM))
    from models.demos.blackhole.qwen38_flash_next import reference
    from models.demos.blackhole.qwen38_flash_next.tt import gdn, ple
    return SimpleNamespace(ref=reference, gdn=gdn, ple=ple)


class StubPLEEmbedding:
    """tt/ple.py Qwen38HostPLEEmbedding's lookup over the pack's n-gram table (pack_source.ple_rows): the config fields Qwen38PLE reads
    (tt/ple.py:190, 209) and the checkpoint's hash spec (config.py:146-159; reference.py build_ngram_hash_spec, ngram_token_ids)."""

    def __init__(self, src, D):
        import pack_source
        self.ps, self.pack, self.D = pack_source, src.pack, D
        self.config = SimpleNamespace(ple_checkpoint_layer=1, ngram_size=3, eos_token_id=EOS)
        self.spec = D.ref.build_ngram_hash_spec(unigram_vocab_size=VOCAB, ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=20_000_000,
                                                ple_layer_index=0, seed=1234, divisible_by=128)
        assert self.spec.padded_vocab_size == pack_source.PLE_PARTS * pack_source.PLE_PART_ROWS

    def lookup(self, input_ids, previous_context=None):
        ids, ctx = self.D.ref.ngram_token_ids(input_ids, previous_context, EOS, self.spec)
        rows = []
        for i in ids.reshape(-1).tolist():
            part, r = divmod(int(i), self.ps.PLE_PART_ROWS)
            rows.append(torch.from_numpy(self.ps.ple_rows(self.pack, part, [r]))[0])
        e = torch.stack(rows).bfloat16().reshape(*ids.shape, self.ps.PLE_DIM).flatten(-2)
        return e, ctx


def ple_lookup(src, ns):
    """R5.3: the decode's host PLE lookup — ple_host.PLEHostLookup (default: the same bits as the stub, ~0.02 ms a token instead of
    0.24-2.2 ms; the n-gram table asked into the page cache first, while the model builds) or StubPLEEmbedding (--ple-host stub)"""
    stub = StubPLEEmbedding(src, demo())
    if getattr(ns, "ple_host", "fast") == "stub":
        return stub
    import ple_host
    fast = ple_host.PLEHostLookup(src.pack, stub.spec, EOS)
    if getattr(ns, "ple_host", "fast") == "ram":  # (P1 R6: the whole table in this process's memory, timed)
        fast.load_ram(log=lambda m: print(m, flush=True))
    else:
        fast.prewarm(log=lambda m: print(m, flush=True))
    return fast


def embed_rows(src, cache: int = 32768):
    """R5.3: flashnext.embed of one token (dequantized from the pack, ~0.04 ms: a file open and a dequantize call each), memoized for
    the last `cache` distinct tokens (a decode's tokens repeat; 12 KB a row)"""
    import functools
    import flashnext as F
    return functools.lru_cache(maxsize=cache)(lambda t: F.embed(src, [t])[0])


def demo_ple(src, D):
    p = f"{F_LM}layers.1.ple."
    t = {f: src.get(p + n).bfloat16() for f, n in (("key", "key_proj.weight"), ("value", "value_proj.weight"), ("norm_key", "norm_key.weight"),
                                                    ("norm_query", "norm_query.weight"), ("norm_conv", "norm_conv.weight"), ("conv", "conv1d.weight"))}
    w = D.ple.Qwen38PLEWeights(layer_idx=1, hidden_size=2560, residual_branches=4, embedding_width=2560, conv_kernel=4, conv_dilation=3,
                               rms_norm_eps=1e-6, **t)
    return D.ple.Qwen38PLE(StubPLEEmbedding(src, D), w)


F_LM = "model.language_model."


def token_ids(n: int, seed: int = 7) -> list[int]:
    g = torch.Generator().manual_seed(seed)
    out = []
    while len(out) < n:
        t = int(torch.randint(0, VOCAB, (1,), generator=g))
        if t != EOS:
            out.append(t)
    return out


# ---- gr -------------------------------------------------------------------------------------------------------------------------------

def gr(ns) -> dict:
    import fn_hc
    import fn_hc_check
    import flashnext as F
    ref = fn_hc_check.demo_reference()
    src = F.PackSource(ns.pack, ns.tier)
    dump = torch.load(ns.residuals, weights_only=False)
    layers = [int(x) for x in ns.layers.split(",")]
    rows = []

    def run(Rs, w, label):
        variants = {"device (bfp8, bf16 slots)": (fn_hc.gr_device(w), False), "fp32 slots": (fn_hc.gr_device(w), True),
                    "exact weights, fp32 slots": (fn_hc.gr_device(w, quant=lambda t: t.float()), True)}
        res = {"gr": label}
        for name, (gw, f32) in variants.items():
            xs, xr, aa = [], [], []
            for R in Rs:
                x_ref, a_ref = fn_hc.read_demo(R, w, ref)
                x, a, _ = fn_hc.hc_read_device(R.float().reshape(4, 2560), gw, f32)
                xs.append(x)
                xr.append(x_ref)
                if a is not None:
                    aa.append(float((a - a_ref).abs().max()))
            res[name] = dict(x_in_pcc_min=round(min(pcc(a, b) for a, b in zip(xs, xr)), 6),
                             x_in_rel_max=round(max(rel(a, b) for a, b in zip(xs, xr)), 5), a_abs_max=round(max(aa), 5) if aa else None)
        print(json.dumps(res), flush=True)
        rows.append(res)

    for L in layers:
        Rs = [r for t in dump["layers"][L] for r in t[: ns.tokens]]
        for kind in ("attn", "mlp"):
            run(Rs, fn_hc.weights(src, L, kind), f"layer {L} {kind}")
    deepest = max(dump["layers"])
    run([r for t in dump["layers"][deepest] for r in t[: ns.tokens]], fn_hc.weights(src, None, "final"), f"final mixer on layer {deepest}'s input")
    return dict(mode="gr", rows=rows)


# ---- ple ------------------------------------------------------------------------------------------------------------------------------

def ple(ns) -> dict:
    import fn_hc
    import flashnext as F
    D = demo()
    src = F.PackSource(ns.pack, ns.tier)
    oracle = demo_ple(src, D)
    pw = fn_hc.ple_device(src)
    ids = token_ids(ns.steps)
    g = torch.Generator().manual_seed(3)
    hist = [torch.zeros(4, 2560) for _ in range(9)]
    state, ctx = None, None
    rows = []
    for s, t in enumerate(ids):
        R = (torch.randn(4, 2560, generator=g) * torch.tensor([0.5, 2.0, 8.0, 1.0])[:, None]).bfloat16().float()
        out, state = oracle.forward(R.reshape(1, 1, -1).bfloat16(), torch.tensor([[t]]), state)
        want = out[0, 0].float().reshape(4, 2560)
        e, ctx = oracle.embedding.lookup(torch.tensor([[t]]), ctx)
        R2, nc = fn_hc.ple_device_step(R, e[0, 0].float(), pw, hist)
        hist = hist[1:] + [nc]
        got = R2 - R
        rows.append(dict(step=s, pcc=round(pcc(got, want), 6), rel=round(rel(got, want), 5)))
        print(f"ple step {s}: device decomposition vs Qwen38PLE PCC {rows[-1]['pcc']} rel {rows[-1]['rel']}", flush=True)
    return dict(mode="ple", rows=rows)


# ---- chain ----------------------------------------------------------------------------------------------------------------------------

def chain(ns) -> dict:
    import fn_hc
    import flashnext as F
    from qwen36_resident.common import HIDDEN
    from qwen36_resident.model import Dims, State, torch_step
    D = demo()
    src = F.PackSource(ns.pack, ns.tier)
    gdn_layers = [0, 1, 2]
    d = Dims(4, 8)
    w = F.load_gdn_block(src, gdn_layers, d)
    n = len(gdn_layers) + 1
    quant = (lambda t: t.float()) if ns.exact_hc else None
    grs = F.hc_grs(src, gdn_layers + [3], quant=quant)
    hc = fn_hc.HcRef(grs, final=F.hc_final(src, quant=quant), ple=F.ple_weights(src, quant=quant), fp32_slots=ns.exact_hc)
    st = State(d, len(gdn_layers), 1, 0, 256, zero=True)
    # the demo chain: its GDN oracles, the GR read / write, the PLE, the same SwiGLU (bf16), the final mixer
    oracles = [F.demo_gdn(src, i, D.gdn) for i in gdn_layers]
    ostates = [None] * len(gdn_layers)
    pple, pstate = demo_ple(src, D), None
    W = {(L, k): {kk: v.bfloat16() for kk, v in fn_hc.weights(src, L, k).items()} for L in gdn_layers for k in ("attn", "mlp")}
    Wf = {kk: v.bfloat16() for kk, v in fn_hc.weights(src, None, "final").items()}
    mlp = {i: [src.layer(i, f"mlp.shared_expert.{p}_proj.weight").bfloat16() for p in ("gate", "up", "down")] for i in gdn_layers}

    def read(R, wd):
        x, normalized = D.ref.gated_residual_read(R, wd["norm"], wd["down"], wd["up"], 4, 2560, 1e-6)
        return x, normalized

    ids = token_ids(ns.steps)
    x0s = F.embed(src, ids)
    ctx = None
    rows = []
    for s, (t, x0) in enumerate(zip(ids, x0s)):
        e, ctx = pple.embedding.lookup(torch.tensor([[t]]), ctx)
        hc.e = e[0, 0].float()
        xs = []
        got = torch_step(x0, d, w, st, n, n, xs=xs, hc=hc, lm_head=False)
        h_eng = hc.final(HIDDEN)[:2560]
        # the demo
        R = x0[:2560].bfloat16().repeat(4)
        x_demo, per_layer = [], []
        for li, L in enumerate(gdn_layers):
            if L == 1:
                out, pstate = pple.forward(R[None, None], torch.tensor([[t]]), pstate)
                R = R + out[0, 0]
            x, nrm = read(R, W[(L, "attn")])
            x_demo.append(x.float())
            y, ostates[li] = oracles[li].forward(x[None, None], ostates[li])
            R = D.ref.gated_residual_write(y[0, 0], R, nrm, W[(L, "attn")]["inject"], 4, 2560)
            x, nrm = read(R, W[(L, "mlp")])
            x_demo.append(x.float())
            g_, u_, dn = mlp[L]
            y = (F_.silu(x @ g_.T) * (x @ u_.T)) @ dn.T
            R = D.ref.gated_residual_write(y, R, nrm, W[(L, "mlp")]["inject"], 4, 2560)
            per_layer.append(R.float())
        h_demo, _ = read(R, Wf)
        x_eng = [tr[2] for tr in hc.trace]
        row = dict(step=s, token=t, R_pcc=round(pcc(got, R), 6), R_rel=round(rel(got, R.float()), 5),
                   R_per_layer_pcc=[round(pcc(a, b), 6) for a, b in zip(xs, per_layer)],
                   x_in_pcc_min=round(min(pcc(a, b) for a, b in zip(x_eng, x_demo)), 6),
                   final_pcc=round(pcc(h_eng, h_demo), 6), final_rel=round(rel(h_eng, h_demo.float()), 5))
        rows.append(row)
        print(f"chain step {s}: {json.dumps(row)}", flush=True)
    return dict(mode="chain", exact_hc=ns.exact_hc, exact_blocks=ns.exact_blocks, rows=rows)


# ---- device (R2 D1) ----------------------------------------------------------------------------------------------------------------

ROUND_NAMES = ("DJ_attn", "x_in_attn", "y_attn", "DJ_mlp", "x_in_mlp", "y_mlp")


def hc_r0(l: int, ple: bool = False) -> int:
    """layer l's first hub round (streamer_common.hpp hc_r0: with the PLE (D3) its round 6 shifts layers 1.. by one)"""
    return 6 * l + (1 if ple and l >= 1 else 0)


def identity_gr() -> dict:
    """The identity preset: dj = 0 (P = 0, J = 0: a = 2 sigmoid(0) = 1), up = 0 (G = 1 / 2), gamma = 1 / 2: x_in = bf16(bf16(R) r), every
    branch the plain residual (fn_hc tests: test_the_identity_preset_reads_the_plain_residual)."""
    return dict(dj=torch.zeros(4, 2560, 352), up=torch.zeros(320, 4, 2560), gamma=torch.full((4, 2560), 0.5), inject=True)


def zero_moe_layer():
    import fn_moe as M
    z = torch.zeros
    return M.MoeLayer(z(M.NE, M.H), z(M.H), dict(gate=z(M.I, M.H), up=z(M.I, M.H), down=z(M.H, M.I)),
                      lambda e: (z(2 * M.I, M.H), z(M.H, M.I)))


def shared_moe_inputs(mesh, lays: list, routes: list, E: int = 8):
    """R3's fixed-records MoE inputs with the shared expert of `lays` (bf8 bank streams) and no routed expert ever read: one zeroed
    expert pair (allocated on device, r3_check.router_inputs' fill=None path) for every copy."""
    import ttnn
    import fn_moe as M
    from qwen36_resident.common import zero_dram
    order = M.live_ring_order(mesh)
    mc = ttnn.experimental.get_weight_mem_configs(mesh, num_layers=1, experts_per_device=E, hidden_size=M.H, intermediate_size=M.I,
                                                  has_bias=False)
    t01 = ttnn.allocate_tensor_on_device(ttnn.Shape([M.RING, 1, E, M.W01_BLOCKS, 320, 128]), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, mesh, mc.w0_w1)
    t2 = ttnn.allocate_tensor_on_device(ttnn.Shape([M.RING, 1, E, M.W2_BLOCKS, 320, 128]), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, mesh, mc.w2)
    zero_dram(mesh, [t01, t2])
    recs = M.records_tensor(mesh, [[M.record(r, chip) for r in routes] for chip in range(M.CHIPS)])
    streams = [[M.shared_bank_stream(lays, chip, order.index(b)) for b in range(M.RING)] for chip in range(M.CHIPS)]
    sh, _ = M.bank_streams_tensor(mesh, streams, ttnn.bfloat8_b)
    return dict(w01=[t01] * len(lays), w2=[t2] * len(lays), records=recs, ring_order=order, shared=sh)


def tap_tensor(mesh):
    """A hub tap (mlp_hub.cpp: the round's vector, chip c's columns [768 c, 768 c + 768) of row 0 of a 32-row bf16 TILE tensor)."""
    import ttnn
    from qwen36_resident.common import HIDDEN
    return ttnn.from_torch(torch.zeros(1, 1, 32, HIDDEN), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=-1))


def read_tap(mesh, t) -> torch.Tensor:
    import ttnn
    from qwen36_resident.common import HIDDEN
    return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=-1)).float().reshape(-1, HIDDEN)[0]


def _rel(a, b) -> float:
    return round(float((a.float() - b.float()).norm() / (b.float().norm() + 1e-30)), 6)


def _maxn(a, b, scale) -> float:
    """max |a - b| over the rms of scale (the whole vector a and b are part of)"""
    return round(float((a.float() - b.float()).abs().max() / (scale.float().pow(2).mean().sqrt() + 1e-30)), 6)


def read_tap_rows(mesh, t, rows: int) -> torch.Tensor:
    """a hub tap's first `rows` rows [rows, HIDDEN] (a verify step's NR rows: row u of every batch x 32 tile, mlp_hub.cpp write_tap)"""
    import ttnn
    from qwen36_resident.common import HIDDEN
    return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=-1)).float().reshape(-1, HIDDEN)[:rows]


def verify_round_checks(R_dev: torch.Tensor, taps: dict, grs: dict, L: int, ple: bool, refs: list) -> dict:
    """(R7.1) round_checks for NR rows (fn_hcb's device scheme): per half of layer L, from the device's own inputs — the DJ round (fn_hcb
    dj_round of R_dev's rows) against the DJ tap, x_in (post_rows of R_dev and the DJ tap) against the gather tap, the write (R_dev[h] +
    a . bf16(y tap)) against R_dev[h + 1] — and every tapped stage against the per-row references' own (refs[u].log: P, ss, x, a, y)."""
    import fn_hcb as HB
    nr = R_dev.shape[1]

    def vec(t):
        v = HB.Vec(3 * nr, nr)
        for k in range(t.shape[1] // 32):
            v.put(k, t[:, 32 * k: 32 * k + 32])
        return v
    out = {}
    for half, block in enumerate(("attn", "mlp")):
        h, r0, gw = 2 * L + half, hc_r0(L, ple) + 3 * half, grs[(L, block)]
        R = R_dev[h]
        reads = [[e for e in rf.log if e["kind"] == "read" and e["l"] == L][half] for rf in refs]
        y_ref = [[e for e in rf.log if e["kind"] == "write"][h]["y"] for rf in refs]
        res = {}
        if r0 in taps:
            v_dev = vec(taps[r0])
            P_dev, ss_dev = HB.dj_unpack_rows(v_dev, nr)
            P_cpu, ss_cpu = HB.dj_unpack_rows(HB.dj_round(R, gw, nr), nr)
            res["DJ"] = dict(P_rel=[_rel(P_dev[u], P_cpu[u]) for u in range(nr)], ss_rel=[_rel(ss_dev[u], ss_cpu[u]) for u in range(nr)],
                             P_rel_vs_ref=[_rel(P_dev[u], reads[u]["P"]) for u in range(nr)],
                             ss_rel_vs_ref=[_rel(ss_dev[u], reads[u]["ss"]) for u in range(nr)])
            x_cpu, a_cpu, _, r_cpu, _ = HB.post_rows(R, v_dev, gw, nr, tf32=True)
            res["a"] = dict(cpu=[[round(float(v), 5) for v in a_cpu[u]] for u in range(nr)] if a_cpu is not None else None,
                            ref=[[round(float(v), 5) for v in reads[u]["a"]] for u in range(nr)] if reads[0]["a"] is not None else None)
            if r0 + 1 in taps:
                x_dev = taps[r0 + 1][:, :2560]
                res["x_in"] = dict(rel=[_rel(x_dev[u], x_cpu[u]) for u in range(nr)], rel_vs_ref=[_rel(x_dev[u], reads[u]["x"]) for u in range(nr)],
                                   per_chip=[[_rel(x_dev[u, 640 * c: 640 * c + 640], x_cpu[u, 640 * c: 640 * c + 640]) for c in range(4)]
                                             for u in range(nr)],
                                   pad_max=float(taps[r0 + 1][:, 2560:].abs().max()),
                                   **x_in_hypotheses(R, v_dev, gw, nr, x_dev))
            if r0 + 2 in taps and a_cpu is not None:
                y = HB.bf16(taps[r0 + 2][:, :2560])
                want = HB.write_rows(R, a_cpu, y)
                res["y"] = dict(rel_vs_ref=[_rel(y[u], y_ref[u]) for u in range(nr)])
                res["write"] = dict(rel=[_rel(R_dev[h + 1][u], want[u]) for u in range(nr)],
                                    per_branch_chip=[per_chip_branch(R_dev[h + 1][u], want[u]) for u in range(nr)])
        out[f"layer {L} {block}"] = res
    return out


def x_in_hypotheses(R: torch.Tensor, v_dev, gw: dict, nr: int, x_dev: torch.Tensor) -> dict:
    """(R7.1 triage) the gather tap x_dev [nr, 2560] against variants of fn_hcb.post_rows' x_in from the device's own inputs (its DJ tap and
    R): x = sum_b G_b g_b bf16(R_b) r_b with one factor dropped, halved or taken from the other row; its best scale c per row (<x_dev, x> /
    |x|^2), norm ratio and cosine; and per row the least-squares fit of x_dev over the 8 terms T_b,u' = G g bf16(R) r of branch b and row
    u' (a dropped factor or a mixed-up row shows as coefficients != [1 on its own row, 0 on the other])."""
    import fn_hc as HC
    import fn_hcb as HB
    x, _, _, r, in0 = HB.post_rows(R, v_dev, gw, nr, tf32=True)
    up = gw["up"][HC.up_k_order()]
    G = torch.sigmoid(torch.einsum("uk,kbj->ubj", HC.act7(in0).double(), up.double()).float())  # [nr, 4, 2560]
    g = HC.gamma_device(gw["gamma"])[None]
    Rb = HB.bf16(R)
    rr = r[:, :, None]
    sb = lambda t: HB.bf16(t.sum(1))  # noqa: E731  (the sum over the branches)
    hyp = dict(full=sb(G * g * Rb * rr), no_r=sb(G * g * Rb), no_G=sb(g * Rb * rr), G_half=sb(0.5 * g * Rb * rr), no_gamma=sb(G * Rb * rr),
               r_other_row=sb(G * g * Rb * rr.flip(0)), G_other_row=sb(G.flip(0) * g * Rb * rr), R_other_row=sb(G * g * Rb.flip(0) * rr),
               r_row0=sb(G * g * Rb * rr[:1]), G_row0=sb(G[:1] * g * Rb * rr), twice=2 * x)
    out = dict(hyp={k: [_rel(x_dev[u], v[u]) for u in range(nr)] for k, v in hyp.items()},
               scale=[round(float((x_dev[u] * x[u]).sum() / ((x[u] * x[u]).sum() + 1e-30)), 6) for u in range(nr)],
               norm_ratio=[round(float(x_dev[u].norm() / (x[u].norm() + 1e-30)), 6) for u in range(nr)],
               cos=[round(float(torch.nn.functional.cosine_similarity(x_dev[u], x[u], dim=0)), 6) for u in range(nr)])
    T = (G * g * Rb * rr).reshape(nr * 4, -1).double()  # [(u', b), 2560]
    fit = []
    for u in range(nr):
        c = torch.linalg.lstsq(T.T, x_dev[u].double()[:, None]).solution.reshape(nr, 4)
        fit.append([[round(float(v), 4) for v in c[u_]] for u_ in range(nr)])
    out["lstsq_coef_rows_branches"] = fit
    out["r"] = [[round(float(v), 4) for v in r[u]] for u in range(nr)]
    return out


def per_chip_branch(got, want) -> list:
    """[branch][chip] rel of R [4, 2560] (chip c: columns [640 c, 640 c + 640))."""
    return [[_rel(got[b, 640 * c:640 * c + 640], want[b, 640 * c:640 * c + 640]) for c in range(4)] for b in range(4)]


def round_checks(R_dev: list, taps: dict, gw_of, L: int, ple: bool = False) -> dict:
    """The tap layer's rounds from the device's own inputs: DJ(R after the previous write) against the DJ tap (per unit u, fn_hc.dj_units:
    its slot tile, streamer model.hc_unit_streamer(u); ss), x_in(R, the DJ tap) against the gather tap (per chip, per up streamer j), the
    write R_dev[h + 1] against R_dev[h] + a(DJ tap) bf16(y tap)."""
    import fn_hc
    import qwen36_resident.model as model_mod
    out = {}
    for half, block in enumerate(("attn", "mlp")):
        h = 2 * L + half
        r0 = hc_r0(L, ple) + 3 * half
        gw = gw_of(L, block)
        R = R_dev[h]
        res = {}
        if r0 in taps:
            P_dev, ss_dev = fn_hc.dj_unpack(taps[r0])
            P_cpu, ss_cpu = fn_hc.dj_device(R, gw)
            v_dev = taps[r0].float().reshape(-1, 32)
            v_cpu = fn_hc.dj_vector(P_cpu, ss_cpu).reshape(-1, 32)
            units = fn_hc.dj_units()
            unit = [_maxn(v_dev[sl_], v_cpu[sl_], P_cpu[b]) for sl_, b, _, _ in units]
            worst = sorted(range(len(units)), key=lambda u: -unit[u])[:4]
            ss_t = fn_hc.dj_device(R, gw, tf32=True)[1]
            res["DJ"] = dict(P_rel=_rel(P_dev, P_cpu), ss_rel=[_rel(ss_dev[b:b + 1], ss_cpu[b:b + 1]) for b in range(4)],
                             unit_err=[round(float(e), 3) for e in unit],
                             ss_rel_tf32=[_rel(ss_dev[b:b + 1], ss_t[b:b + 1]) for b in range(4)],
                             worst_units=[dict(unit=u, slot=units[u][0], b=units[u][1], streamer=model_mod.hc_unit_streamer(u), err=unit[u])
                                          for u in worst])
            if r0 + 1 in taps:
                x_dev = taps[r0 + 1]
                x_cpu, a_cpu, _, _ = fn_hc.post_device(R, P_dev, ss_dev, gw)
                pad = float(x_dev[2560:].abs().max())
                chips = [_rel(x_dev[640 * c:640 * c + 640], x_cpu[640 * c:640 * c + 640]) for c in range(4)]
                ups = [(c, j, _maxn(x_dev[640 * c + 32 * j:640 * c + 32 * j + 32], x_cpu[640 * c + 32 * j:640 * c + 32 * j + 32], x_cpu))
                       for c in range(4) for j in range(20)]
                ups.sort(key=lambda v: -v[2])
                x_t, a_t, _, _ = fn_hc.post_device(R, P_dev, ss_dev, gw, tf32=True)
                res["x_in"] = dict(rel=_rel(x_dev[:2560], x_cpu), rel_tf32=_rel(x_dev[:2560], x_t), per_chip=chips, pad_max=pad,
                                   worst_up_streamers=[dict(chip=c, j=j, streamer=12 + j, err=e) for c, j, e in ups[:4]])
                if r0 + 2 in taps and a_cpu is not None:
                    y = fn_hc.bf16(taps[r0 + 2][:2560])
                    want = R + a_cpu[:, None] * y[None]
                    want_t = R + a_t[:, None] * y[None]
                    res["write"] = dict(rel=_rel(R_dev[h + 1], want), rel_tf32=_rel(R_dev[h + 1], want_t),
                                        per_branch_chip=per_chip_branch(R_dev[h + 1], want),
                                        a=[round(float(v), 6) for v in a_cpu])
        out[f"layer {L} {block}"] = res
    return out


def ref_round_checks(taps: dict, hc_ref, L: int, ple: bool = False) -> dict:
    """The tap layer's round vectors against the reference's own (HcRef.log)."""
    import fn_hc
    reads = [e for e in hc_ref.log if e["kind"] == "read" and e["l"] == L]
    writes = [e for e in hc_ref.log if e["kind"] == "write"]
    out = {}
    for half, e in enumerate(reads):
        r0 = hc_r0(L, ple) + 3 * half
        row = {}
        if r0 in taps:
            P_dev, ss_dev = fn_hc.dj_unpack(taps[r0])
            row["P_rel"], row["ss_rel"] = _rel(P_dev, e["P"]), _rel(ss_dev, e["ss"])
        if r0 + 1 in taps:
            row["x_in_rel"] = _rel(taps[r0 + 1][:2560], e["x"])
        if r0 + 2 in taps:
            row["y_rel"] = _rel(taps[r0 + 2][:2560], writes[2 * L + half]["y"])
        out[e["block"]] = row
    return out


def ple_round_vector(info: dict) -> torch.Tensor:
    """(R2 D3) the PLE round's vector [96 x 32] from fn_ple.ple_step's intermediates: V (tiles 0..79), the segments (tile 80 + k, element
    8 b + q of streamer 8 b + k: kk, kr, vv), rr_b at element b of tile 88 + b"""
    v = torch.zeros(96 * 32)
    v[:2560] = info["V"]
    for i in range(32):
        b, k = divmod(i, 8)
        for q in range(3):
            v[32 * (80 + k) + 8 * b + q] = info["seg"][i, q]
    for b in range(4):
        v[32 * (88 + b) + b] = info["rr"][b]
    return v


def ple_round_check(tap: torch.Tensor, info: dict) -> dict:
    """the PLE round's tap against the mirror's vector: V, the segments (kk, kr, vv per streamer), rr"""
    want = ple_round_vector(info)
    got = tap.float().reshape(-1)[: 96 * 32]
    seg = lambda v: torch.stack([v[32 * (80 + k) + 8 * b + q] for b in range(4) for k in range(8) for q in range(3)])  # noqa: E731
    return dict(V_rel=_rel(got[:2560], want[:2560]), seg_rel=_rel(seg(got), seg(want)),
                rr_rel=_rel(torch.stack([got[32 * (88 + b) + b] for b in range(4)]), info["rr"]),
                seg_worst=float((seg(got) - seg(want)).abs().max()))


def ple_inputs(src, ids) -> tuple:
    """(R2 D3) the PLE's device weights (fn_ple.ple_weights_device of fn_hc.ple_device) and the steps' e rows (the stub host lookup over the
    pack's n-gram table)"""
    import fn_hc
    import fn_ple
    emb = StubPLEEmbedding(src, demo())
    es, ctx = [], None
    for t in ids:
        e, ctx = emb.lookup(torch.tensor([[t]]), ctx)
        es.append(e[0, 0].float())
    return fn_ple.ple_weights_device(fn_hc.ple_device(src)), es


def rand_ple(seed: int = 7) -> dict:
    """random PLE weights in fn_ple.ple_weights_device's form (timing)"""
    import fn_hc
    g = torch.Generator().manual_seed(seed)
    r = lambda *sh, s=1.0: s * torch.randn(*sh, generator=g)  # noqa: E731
    return dict(key=fn_hc.bfp8_kn(r(2560, 4 * 2560, s=0.02)), value=fn_hc.bfp8_kn(r(2560, 2560, s=0.02)),
                w=fn_hc.bf16(1 + r(4, 2560, s=0.1)), g=fn_hc.bf16(1 + r(4, 2560, s=0.1)), taps=fn_hc.bf16(r(4, 4, 2560, s=0.3)))


def d1_inputs(ns) -> SimpleNamespace:
    """The device check's host inputs (no mesh): pack layers 0, 1, 2 + a zero attention layer, their GRs (or the identity preset), the
    MoE copies (the shared experts, a zero layer for the attention layer), the records (no routed expert, gate 1), the tokens."""
    import fn_moe as M
    import flashnext as F
    gdn_layers = [0, 1, 2]
    layers = len(gdn_layers) + 1
    src = F.PackSource(ns.pack, ns.tier)
    if ns.preset == "identity":
        grs = {(l, b): identity_gr() for l in range(layers) for b in ("attn", "mlp")}
    else:
        grs = F.hc_grs(src, gdn_layers + [3])
    pm = M.PackMoe(ns.pack, ns.tier)
    ids = token_ids(ns.steps)
    final = None
    if getattr(ns, "lm_head", 0):  # (D2: the final mixer; identity preset: the identity GR)
        final = identity_gr() if ns.preset == "identity" else F.hc_final(src)
        final = dict(final, inject=False)
    pd, es = ple_inputs(src, ids) if getattr(ns, "ple", False) else (None, None)
    return SimpleNamespace(src=src, gdn_layers=gdn_layers, layers=layers, grs=grs, final=final, pd=pd, es=es,
                           gr_list=[grs[(l, b)] for l in range(layers) for b in ("attn", "mlp")],
                           lays=[pm.layer(i) for i in gdn_layers] + [zero_moe_layer()],
                           routes=[M.fixed_routing([], gate=1.0) for _ in range(layers)], ids=ids, x0s=F.embed(src, ids))


def verify2(ns) -> dict:
    """R7.1(a) on device: a verify step of 2 rows (the token at p, the draft at p + 1; R = 2) through the hyper-connections, the PLE, pack
    layers 0..2 (GDN) + a zero attention layer, the shared expert as each layer's SwiGLU (no MoE, no QSA in place: both batch 1 still) and
    the final mixer + LM head over ns.lm_head rows, against the CPU reference of 2 sequential steps (torch_step with HcRef on copies, LoFi
    like the device: row 1 continues row 0's state). The draft is the stream's next token, so a row-0 argmax equal to it accepts it (a = 1):
    the next step at p + 1 + a, ring + 1 + a, slot ^ a (model.token_state), the reference from the matching row's state. Per step and row:
    the device's argmax and logits against the reference's, the R dumps (hc['dump']) against HcRef's halves."""
    import ttnn
    import fn_hc
    import fn_moe as M
    import flashnext as F
    from qwen36_resident.model import Dims, ResidentModel, State, torch_step
    ns.preset = "real"
    n_steps = ns.steps
    if getattr(ns, "accept", "argmax") != "argmax":  # (--accept all / alt: up to two tokens a step)
        ns.steps = 2 * n_steps + 2
    inp = d1_inputs(ns)
    ns.steps = n_steps
    layers = interval = inp.layers
    V = getattr(ns, "lm_head", 0)
    ple = inp.pd is not None
    res = dict(mode="verify2", rows=[], accept=getattr(ns, "accept", "argmax"))
    with session(ns) as mesh:
        t0 = time.time()
        d = Dims(mesh.get_num_devices(), mesh.dram_grid_size().x, **(dict(vocab=V) if V else {}))
        # (w["mlp"]: the shared experts as SwiGLU, a zero one at layer 3; --qsa: layer 3's QSA mixer in place, R7.1(b2) — from
        # --start-pos P0 (random KV rows, compressed and raw keys below it): dense while (P0 + p + 2) / 4 <= 512, then (ii) sparse — each
        # row its own top-512 (with RESIDENT_QSA_DEBUG=1 the per-row block lists against the reference's and the 1-row model's))
        qsa = getattr(ns, "qsa", False)
        w = F.load_gdn_block(inp.src, inp.gdn_layers, d, qsa=3 if qsa else None)
        if V:
            w["head"] = head_weights(inp.src, d, V)
        st = State(d, len(inp.gdn_layers), 1, 0, ns.max_pos, zero=True)
        seed_start_state(st, d, ns)
        P0, st0 = st.pos, copy.deepcopy(st)
        moe, mlp_fn = None, None
        if getattr(ns, "moe", False):
            # (R7.1(b): every layer's real MoE — the router on device routing each row, the shared expert, the routed experts from the
            # demo's BF4 cache (--fake: zeroed on device) — instead of the shared expert as SwiGLU; the reference routes each row as the
            # TP router does: route(q16 weights, math "split" = HiFi2), fn_moe's partials at LoFi)
            from r3_check import router_inputs
            pm = M.PackMoe(ns.pack, ns.tier)
            lays = [pm.layer(i) for i in range(layers)]
            order = M.live_ring_order(mesh)
            if ns.fake:
                moe = router_inputs(mesh, lays, order, None)
            else:
                w01, w2 = F.routed_from_cache(mesh, list(range(layers)))
                shared = [[M.shared_bank_stream(lays, chip, order.index(b)) for b in range(M.RING)] for chip in range(M.CHIPS)]
                router = [[M.router_bank_stream(lays, order.index(b), chip) for b in range(M.RING)] for chip in range(M.CHIPS)]
                sh, _ = M.bank_streams_tensor(mesh, shared, ttnn.bfloat8_b)
                rt, _ = M.bank_streams_tensor(mesh, router, ttnn.bfloat16)
                moe = dict(w01=w01, w2=w2, shared=sh, router=rt, ring_order=order)
            w = dict(w, mlp=[])

            def mlp_fn(l, h, x):
                r = M.route(h, lays[l], q16_weights=True, math="split")
                y = sum(M.routed_partial(h, lays[l], r, c, True) + M.shared_partial(h, lays[l], r.gate, c, True) for c in range(M.CHIPS))
                out = x.clone()
                out[:M.H] += y
                return out
        # (--taps: the hub taps layer --tap-layer's 5 rounds — its mixer half's DJ round, x_in and y, its MLP half's DJ round and x_in
        # (D3: the PLE round first at layer 1) — on both models, B rows each: verify_round_checks localizes the first wrong stage)
        TL = ns.tap_layer if getattr(ns, "taps", False) else None
        rounds = ([6] if ple and TL == 1 else []) + [hc_r0(TL, ple) + k for k in range(5)] if TL is not None else []
        taps = [(r, tap_tensor(mesh)) for r in rounds[:5]]
        one_taps = [(r, tap_tensor(mesh)) for r in rounds[:5]]
        model = ResidentModel(mesh, d, w, st, layers, interval, lm_head=bool(V), verify=True, moe=moe,
                              hc=dict(grs=inp.gr_list, final=inp.final, dump=True, ple=inp.pd, taps=taps))
        # (R7.1: the 1-row decode beside it, the same weights and MoE tensors, fed the accepted tokens only: each verify row must equal
        # its 1-row step bit for bit — row 0 the step at p, row 1 (an accepted draft) the step at p + 1)
        # (--alone: the verify model only — incident 2026-12-03 (2) splits its two suspects: the 2-row path, two programs on one mesh)
        one = None if getattr(ns, "alone", False) else ResidentModel(
            mesh, d, w, copy.deepcopy(st0), layers, interval,
            lm_head=bool(V), moe=moe, hc=dict(grs=inp.gr_list, final=inp.final, dump=True, ple=inp.pd, taps=one_taps))
        exact = dict(rows=[0, 0], equal=[0, 0])
        lists = qsa and model.qsa_list_t is not None  # (R7.1(b2)(ii): the block lists, RESIDENT_QSA_DEBUG=1)
        one_lists = {}

        def one_step(q):
            one.step(one.token_state(x0s[q], P0 + q, ple_e=es[q] if ple else None))
            ttnn.synchronize_device(mesh)
            if lists and (P0 + q + 1) // 4 > 512:
                one_lists[q] = one.qsa_list()[0, 0]
            lg1 = one.logits().reshape(d.n, -1)[:, : d.vocab_chip].reshape(-1) if V else None
            tv1 = {r: read_tap_rows(mesh, t, 1)[0] for r, t in one_taps}
            return one.hc_r(), lg1, (int(one.argmax()) if V else None), tv1
        print(f"verify2: built in {time.time() - t0:.1f} s", flush=True)
        ref = copy.deepcopy(st0)
        hc = fn_hc.HcRef(inp.grs, final=inp.final, ple_d3=inp.pd)
        hc.mm = M.lofi_mm
        ids, x0s, es = inp.ids, inp.x0s, inp.es
        p, ring, slot, step = 0, 0, 0, 0
        prev = None  # (the chunked GDN at R = 2, model.GDN_CHUNK2: the previous step's accepted row; None: the first step)
        while p + 1 < len(ids) and step < ns.steps:
            # the reference, row by row on copies (row 1 from row 0's state)
            states, hcs, outs = [], [], []
            r_st, r_hc = ref, hc
            for k in range(2):
                r_st, r_hc = copy.deepcopy(r_st), copy.deepcopy(r_hc)
                r_hc.e, r_hc.pos = (es[p + k] if ple else None), P0 + p + k
                o = torch_step(x0s[p + k], d, w, r_st, layers, interval, mm=M.lofi_mm, hc=r_hc, lm_head=bool(V), mlp_fn=mlp_fn)
                states.append(r_st)
                hcs.append(r_hc)
                outs.append(torch.cat([lg[: d.vocab_chip] for lg in o[1]]) if V else None)
            ts = model.token_state(torch.stack([x0s[p], x0s[p + 1]]), [P0 + p, P0 + p + 1], ring=ring, slot=slot, prev=prev,
                                   ple_e=torch.stack([es[p], es[p + 1]]) if ple else None)
            model.step(ts)
            ttnn.synchronize_device(mesh)
            row = dict(step=step, p=P0 + p, tokens=[ids[p], ids[p + 1]], ring=ring, slot=slot)
            R_dev = model.hc_r()  # [halves, 2, 4, 2560]
            tv = {r: read_tap_rows(mesh, t, 2) for r, t in taps}
            if tv:
                row["rounds"] = verify_round_checks(R_dev, tv, inp.grs, TL, ple, hcs)
                if getattr(ns, "out", None):  # (the raw taps and R dumps, for offline triage: <out>.step<k>.taps.pt)
                    torch.save(dict(taps=tv, R=R_dev, layer=TL, ple=ple, tokens=[ids[p], ids[p + 1]], p=p),
                               str(ns.out).replace(".json", "") + f".step{step}.taps.pt")
            for k in range(2):
                want = hcs[k].halves()
                row[f"R_rel_row{k}"] = [round(_rel(R_dev[h, k], want[h]), 5) for h in range(min(len(want), R_dev.shape[0]))]
            if V:
                lg = model.logits().reshape(2, d.n, -1)[:, :, : d.vocab_chip].reshape(2, -1)
                am = model.argmax()
                for k in range(2):
                    row[f"logits_rel_row{k}"] = round(_rel(lg[k], outs[k]), 5)
                    row[f"argmax_row{k}"] = [int(am[k]), int(outs[k].argmax()), int(lg[k].argmax())]
                a = 1 if int(am[0]) == ids[p + 1] else 0
            else:
                a = 1
            # (--accept: all — both rows taken every step, the stream fed two tokens a step; alt — rows 0, 1 alternately: the
            # next step continues from either row, e.g. the chunked GDN's commit of row a, model.GDN_CHUNK2)
            acc = getattr(ns, "accept", "argmax")
            a = 1 if acc == "all" else (step % 2 if acc == "alt" else a)
            sparse = lists and (P0 + p + 2) // 4 > 512  # (the last row's switch: then both rows select, row 0 possibly all of 512)
            if sparse:
                lst = model.qsa_list()[:, 0]  # [n, 2, 512]
                for k in range(2):
                    rs = states[k].qsa_last[(0, 0)]
                    want = rs["chosen"].tolist() if "chosen" in rs else list(range(rs["complete"]))
                    got = lst[0, k].tolist()
                    row[f"qsa_list_row{k}"] = dict(
                        complete=rs["complete"], chips_equal=bool((lst[:, k] == lst[:1, k]).all()), ascending=got == sorted(got),
                        equal_ref=got == sorted(want), overlap_ref=len(set(got) & set(want)) / 512,
                        missing=sorted(set(want) - set(got))[:8], extra=sorted(set(got) - set(want))[:8])
            # (bit equality per row against the 1-row decode: every half's R dump, the logits, the argmax)
            for k in range(1 + a if one is not None else 0):
                R1, lg1, am1, tv1 = one_step(p + k)
                if sparse and p + k in one_lists:  # (row k's list against the 1-row model's at the same position)
                    l1 = one_lists[p + k].tolist()
                    row[f"qsa_list_row{k}"].update(equal_1row=lst[0, k].tolist() == l1, overlap_1row=len(set(lst[0, k].tolist()) & set(l1)) / 512)
                if tv:  # (the tapped rounds, row k against the 1-row model's: bit equality and rel; the DJ rounds' vectors differ in layout
                    # between NR = 2 and 1, so those compare their unpacked P and ss)
                    import fn_hcb as HB
                    cmp = {}
                    for r_, t_ in tv.items():
                        if r_ in (hc_r0(TL, ple), hc_r0(TL, ple) + 3):
                            v2 = HB.Vec(6, 2)
                            for q in range(96):
                                v2.put(q, t_[:, 32 * q: 32 * q + 32])
                            P2, ss2 = HB.dj_unpack_rows(v2, 2)
                            P1, ss1 = fn_hc.dj_unpack(tv1[r_])
                            cmp[r_] = dict(P_equal=bool(torch.equal(P2[k], P1)), P_rel=_rel(P2[k], P1), ss_equal=bool(torch.equal(ss2[k], ss1)),
                                           ss_rel=_rel(ss2[k], ss1))
                        else:
                            cmp[r_] = dict(equal=bool(torch.equal(t_[k], tv1[r_])), rel=_rel(t_[k], tv1[r_]))
                    row[f"taps_vs_1row_row{k}"] = cmp
                # (the 1-row model's own numbers against the same reference: is the 1-row decode right in this process)
                want = hcs[k].halves()
                row[f"one_R_rel_row{k}"] = [round(_rel(R1[h], want[h]), 5) for h in range(min(len(want), R1.shape[0]))]
                if V:
                    row[f"one_logits_rel_row{k}"] = round(_rel(lg1, outs[k]), 5)
                    row[f"one_argmax_row{k}"] = [am1, int(outs[k].argmax()), int(lg1.argmax())]
                eq = dict(R=[bool(torch.equal(R_dev[h, k], R1[h])) for h in range(R1.shape[0])])
                if V:
                    eq.update(logits=bool(torch.equal(lg[k], lg1)), argmax=int(am[k]) == am1)
                ok = all(eq["R"]) and eq.get("logits", True) and eq.get("argmax", True)
                row[f"bit_equal_row{k}"] = ok if ok else eq
                exact["rows"][k] += 1
                exact["equal"][k] += int(ok)
            row["accept"] = a
            res["rows"].append(row)
            print(f"verify2 {json.dumps(row)}", flush=True)
            ref, hc = states[a], hcs[a]
            ring, slot, p, step, prev = ring + 1 + a, slot ^ a, p + 1 + a, step + 1, a
        res["bit_equal_vs_1row"] = exact
        print(f"verify2 bit-equal to the 1-row decode: row 0 {exact['equal'][0]}/{exact['rows'][0]}, "
              f"row 1 {exact['equal'][1]}/{exact['rows'][1]}", flush=True)
        del model, one
    return res


def seed_start_state(st, d, ns):
    """(R4.1b, --start-pos P0) st from position P0: the KV rows below it random (per KV head, a chip pair's alike), the GDN / conv state
    zero; with QSA in place the complete blocks' compressed keys and the open block's raw keys random, every chip alike (R4.2a / b, R4.3d
    options --qsa-nonzero-blocks, --qsa-tie-boundary). Used by d1_model and verify2 (R7.1(b2))."""
    P0 = getattr(ns, "start_pos", 0)
    if P0:  # (R4.1b: from position P0, the KV rows below it random — per KV head, a chip pair's alike — the GDN / conv state zero)
        import qwen36_resident.model as model_mod
        g = torch.Generator().manual_seed(5)
        st.pos = P0
        kv = [(torch.randn(P0, model_mod.HD, generator=g), 0.5 * torch.randn(P0, model_mod.HD, generator=g)) for _ in range(model_mod.NKV)]
        for c in range(len(st.K)):
            for chip in range(d.n):
                k, v = kv[chip * model_mod.NKV // d.n]
                st.K[c][chip][:P0] = model_mod.quantize_rows(k, model_mod.K_DT)
                st.V[c][chip][:P0] = model_mod.quantize_rows(v, model_mod.V_DT)
        if model_mod.QSA_INPLACE:  # (R4.2a: the complete blocks' compressed keys and the open block's raw keys, random, every chip alike)
            comp = model_mod.bf16(torch.randn(P0 // 4, model_mod.QID, generator=g))
            nz = getattr(ns, "qsa_nonzero_blocks", 0)
            if nz:  # (R4.2b: only nz blocks (spread) nonzero — the rest score exactly 0: ties at the threshold, the quota logic)
                keep = torch.zeros(P0 // 4, dtype=torch.bool)
                keep[torch.randperm(P0 // 4, generator=g)[:nz]] = True
                comp[~keep] = 0
            tb = getattr(ns, "qsa_tie_boundary", 0)
            if tb:  # (R4.3d: tb equal compressed rows — equal scores — around chip 2's first block b of the chip-split, 200 rows at twice
                # theirs below b - tb, the rest 2^-8 as large: the ties at the threshold straddle chips 1 and 2; exact in bf16)
                b = 32 * (2 * ((P0 // model_mod.QRATIO) // 32) // d.n)
                r = comp[0].clone()
                comp = comp * 2**-8
                comp[b - tb // 2: b + tb // 2] = r
                comp[torch.randperm(b - tb, generator=g)[:200]] = 2 * r
            ring = model_mod.bf16(torch.randn(4, model_mod.QID, generator=g))
            for c in range(len(st.comp)):
                for chip in range(d.n):
                    st.comp[c][chip][:P0 // 4] = comp
                    st.ring[c][chip][:P0 % 4] = ring[:P0 % 4]


def d1_model(mesh, ns, inp: SimpleNamespace, zero_gdn_out: bool = False):
    """The device check's model on `mesh` (a real one, or fake_mesh's): (model, d, w, st, taps). zero_gdn_out: the GDN layers'
    out-projections zero (they add nothing to the residual; demo-rows)."""
    import flashnext as F
    from qwen36_resident.model import Dims, ResidentModel, State
    d = Dims(mesh.get_num_devices(), mesh.dram_grid_size().x)
    V = getattr(ns, "lm_head", 0)
    if V:
        d = Dims(mesh.get_num_devices(), mesh.dram_grid_size().x, vocab=V)
    w = F.load_gdn_block(inp.src, inp.gdn_layers, d, qsa=3 if getattr(ns, "qsa", False) else None)  # (R4.1: layer 3's QSA mixer)
    w["mlp"] = []
    if zero_gdn_out:
        w["out"] = [[torch.zeros_like(t) for t in o] for o in w["out"][: len(inp.gdn_layers)]] + w["out"][len(inp.gdn_layers):]
    if V:
        w["head"] = head_weights(inp.src, d, V)
    st = State(d, len(inp.gdn_layers), 1, 0, getattr(ns, "max_pos", 256), zero=True)
    seed_start_state(st, d, ns)
    st0 = copy.deepcopy(st)
    moe = shared_moe_inputs(mesh, inp.lays, inp.routes, ns.E)
    ple = inp.pd is not None
    # (D3: the PLE round before the tap layer's when it is layer 1)
    rounds = ([6] if ple and ns.tap_layer == 1 else []) + [hc_r0(ns.tap_layer, ple) + k for k in range(5)]
    taps = [(r, tap_tensor(mesh)) for r in rounds[:5]]
    model = ResidentModel(mesh, d, w, st, inp.layers, inp.layers, moe=moe, lm_head=bool(V),
                          hc=dict(grs=inp.gr_list, final=inp.final, dump=True, taps=taps, ple=inp.pd), timeline=ns.timeline)
    return model, d, w, st0, taps


def session(ns):
    """the device (r3_check.device_session), or with --fake fake_mesh's host-only mesh (every host-side path of the mode runs; the
    'device' results are zeros)"""
    if getattr(ns, "fake", False):
        import fake_mesh
        return fake_mesh.fake_ttnn(ns.grid_x)
    from r3_check import device_session
    return device_session()


def head_weights(src, d, V: int) -> list:
    """the LM head's first V vocab rows (lm_head.weight), per chip its vocab_chip rows as [HIDDEN, d.vocab] (rows past 2560 and columns
    past vocab_chip zero), on the device's grid (HEAD_DT)"""
    from qwen36_resident.common import HIDDEN, HIDDEN_REAL
    import qwen36_resident.model as model_mod
    W = src.get("lm_head.weight")[:V].float()
    out = []
    for c in range(d.n):
        m = torch.zeros(HIDDEN, d.vocab)
        m[:HIDDEN_REAL, : d.vocab_chip] = W[c * d.vocab_chip:(c + 1) * d.vocab_chip].T
        out.append(model_mod.quantize(m, model_mod.HEAD_DT))
    return out


def device(ns) -> dict:
    import ttnn
    import fn_hc
    import fn_moe as M
    from r3_check import moe_mlp_fn, time_model
    from qwen36_resident.model import QRATIO, QSA_CHIPSPLIT, QSA_CS_MIN_BLOCKS, QSA_INPLACE, qsa_comp_row, torch_step
    if QSA_INPLACE and os.environ.get("RESIDENT_QSA_DEBUG", "1") != "1":
        # (the per-step checks read the QSA debug readers — model.qsa_scores / qsa_list — which RESIDENT_QSA_DEBUG=0 leaves out,
        # model.py qsa_dbg: refuse before the build, not at the first step's readback, r7cs-acc 2026-12-03)
        raise SystemExit("r2_check device reads the QSA debug buffers (block scores, list): run it with RESIDENT_QSA_DEBUG=1 "
                         "(the default), not the speed runs' 0")
    inp = d1_inputs(ns)
    layers = interval = inp.layers
    grs, lays, routes, x0s = inp.grs, inp.lays, inp.routes, inp.x0s
    L = ns.tap_layer
    rows = []
    with session(ns) as mesh:
        t0 = time.time()
        model, d, w, st, taps = d1_model(mesh, ns, inp)
        print(f"built in {time.time() - t0:.1f} s; preset {ns.preset}, taps on layer {L}'s rounds {[r for r, _ in taps]}", flush=True)
        # (lofi_tf32: the LoFi reference with the post-op's S0 / S1 and the ss squares as the HiFi4 matmuls take them, fn_hc tf32)
        refs = {k: copy.deepcopy(st) for k in ("exact", "lofi", "lofi_tf32", "plain_exact", "plain_lofi")}
        P0 = st.pos
        kv0 = model.qsa_kv_rows()[:, 0, :P0] if QSA_INPLACE else None  # (R4.1b: the rows below the start, as uploaded)
        ple = inp.pd is not None
        hcs = {k: fn_hc.HcRef(grs, final=inp.final, tf32=(k == "lofi_tf32"), ple_d3=inp.pd) for k in ("exact", "lofi", "lofi_tf32")}
        hcs["lofi"].mm = hcs["lofi_tf32"].mm = M.lofi_mm  # (D3: the PLE's K / V columns on the projections' custom_mm path)
        V = getattr(ns, "lm_head", 0)
        fns = {k: moe_mlp_fn(lays, routes, shared=True, lofi=("lofi" in k)) for k in refs}
        for s, x0 in enumerate(x0s):
            pos = refs["exact"].pos
            if ple:
                for hc in hcs.values():
                    hc.e, hc.pos = inp.es[s], pos
            model.step(model.token_state(x0, pos, ple_e=inp.es[s] if ple else None))
            ttnn.synchronize_device(mesh)
            R_dev = list(model.hc_r())
            tv = {r: read_tap(mesh, t) for r, t in taps}
            logits = {}
            for k, hc in hcs.items():
                o = torch_step(x0, d, w, refs[k], layers, interval, mlp_fn=fns[k], mm=M.lofi_mm if "lofi" in k else None, hc=hc,
                               lm_head=bool(V))
                if V:
                    logits[k] = torch.cat([lg[: d.vocab_chip] for lg in o[1]])
            row = dict(step=s, token=inp.ids[s])
            cs_st = model.qsa_cs_status()  # (the R4.3d hang probe, RESIDENT_QSA_CS_PROBE=1: None without it)
            if cs_st is not None:
                row["qsa_cs_status"] = cs_st
                print(f"step {s} P={pos} qsa_cs_status {json.dumps(cs_st)}", flush=True)
            for k, hc in hcs.items():
                want = hc.halves()
                row[f"R_rel_vs_{k}"] = [_rel(a, b) for a, b in zip(R_dev, want)]
            row["R_final_per_branch_chip_vs_lofi"] = per_chip_branch(R_dev[-1], hcs["lofi"].halves()[-1])
            row["rounds_from_device_inputs"] = round_checks(R_dev, tv, lambda l, b: grs[(l, b)], L, ple)
            row["rounds_vs_lofi_reference"] = ref_round_checks(tv, hcs["lofi"], L, ple)
            if ple:  # (D3: the PLE round's vector, the conv ring's new row, the scalars)
                info = hcs["lofi"].ple_info
                if 6 in tv:
                    row["ple_round_vs_lofi"] = ple_round_check(tv[6], info)
                ring = model.ple_ring()
                row["ple_ring_row_rel"] = {k: _rel(ring[pos % 9], hcs[k].ring[pos % 9]) for k in hcs}
                row["ple_ring_rel_all"] = _rel(ring, hcs["lofi"].ring)
                row["ple_sg"] = [round(float(v), 5) for v in info["sg"]]
            if QSA_INPLACE:  # (R4.1b: the device's new row P [V | K] per chip against the references' rows; no other row touched)
                kv = model.qsa_kv_rows()[:, 0]
                for k in ("exact", "lofi", "lofi_tf32"):
                    want = torch.stack([torch.cat([refs[k].V[0][c][pos], refs[k].K[0][c][pos]]) for c in range(d.n)]).float()
                    got = kv[:, pos]
                    row[f"qsa_row_vs_{k}"] = dict(rel_v=_rel(got[:, :256], want[:, :256]), rel_k=_rel(got[:, 256:], want[:, 256:]),
                                                  max_abs=float((got - want).abs().max()), pair_equal=[bool((got[0] == got[1]).all()),
                                                                                                       bool((got[2] == got[3]).all())])
                row["qsa_rows_start_maxdiff"] = float((kv[:, :P0] - kv0).abs().max()) if P0 else 0.0
                row["qsa_rows_past_max"] = float(kv[:, pos + 1:].abs().max()) if pos + 1 < kv.shape[1] else 0.0
                # (R4.1b-2: the ring row P % 4 and the open block's compressed row P / 4 against the references'; the compressed row also
                # from the device's own ring (the pooling / norm / rope arithmetic alone); the ring's rows 4 .. 31 and the compressed rows
                # past the block untouched (zero))
                ring, comp = (t[:, 0] for t in model.qsa_index_rows())
                r4, b = pos % QRATIO, pos // QRATIO
                wik = w["attn"][0].get("wik", torch.ones(128))
                for k in ("exact", "lofi", "lofi_tf32"):
                    rw = torch.stack([refs[k].ring[0][c][r4] for c in range(d.n)]).float()
                    cw = torch.stack([refs[k].comp[0][c][b] for c in range(d.n)]).float()
                    row[f"qsa_ring_vs_{k}"] = dict(rel=_rel(ring[:, r4], rw), max_abs=float((ring[:, r4] - rw).abs().max()))
                    row[f"qsa_comp_vs_{k}"] = dict(rel=_rel(comp[:, b], cw), max_abs=float((comp[:, b] - cw).abs().max()))
                own = torch.stack([qsa_comp_row(ring[c], wik, pos - r4) for c in range(d.n)]).float()
                row["qsa_comp_vs_own_ring"] = dict(rel=_rel(comp[:, b], own), max_abs=float((comp[:, b] - own).abs().max()))
                row["qsa_ring_rows_4_on_max"] = float(ring[:, QRATIO:].abs().max())
                row["qsa_comp_past_max"] = float(comp[:, b + 1:].abs().max())
                row["qsa_index_chips_equal"] = bool((ring == ring[:1]).all() and (comp == comp[:1]).all())
                # (R4.2a: the complete blocks' scores against the references' (q' and scores per chip; the same on every chip); the
                # top-512 sets' overlap once more than 512 blocks are complete)
                sc = model.qsa_scores()[:, 0]
                nb = refs["exact"].qsa_last[(0, 0)]["complete"]
                row["qsa_scores_complete"] = nb
                if QSA_CHIPSPLIT and nb > QSA_CS_MIN_BLOCKS:
                    # (R4.3d: chip c scored only its quarter of the tile rows 0 .. Rw - 1, the last chip the tail row Rw: the four parts
                    # merged, then checked as one chip's scores were)
                    Rw, n = (pos // QRATIO) // 32, d.n
                    m = sc[n - 1].clone()
                    for c in range(n - 1):
                        m[32 * (c * Rw // n): 32 * ((c + 1) * Rw // n)] = sc[c, 32 * (c * Rw // n): 32 * ((c + 1) * Rw // n)]
                    sc = m.unsqueeze(0).expand(n, -1)
                    row["qsa_chip_split"] = True
                row["qsa_scores_chips_equal"] = bool((sc[:, :nb] == sc[:1, :nb]).all())
                # (R4.2c: the scores exist only for a sparse step — more than 512 complete blocks)
                for k in ("exact", "lofi", "lofi_tf32") if nb > 512 else ():
                    want = torch.stack([refs[k].qsa_last[(0, c)]["scores"] for c in range(d.n)]).float()
                    got = sc[:, :nb]
                    r = dict(rel=_rel(got, want), max_abs=float((got - want).abs().max()) if nb else 0.0)
                    if nb > 512:
                        top = lambda t: set(t.topk(512).indices.tolist())  # noqa: E731
                        r["top512_overlap"] = len(top(got[0]) & top(want[0])) / 512
                    row[f"qsa_scores_vs_{k}"] = r
                if nb > 512:  # (R4.2b: the device's block list against fn_qsa.select(tie='low') on the device's own scores — exact)
                    import fn_qsa as Q
                    lst = model.qsa_list()[:, 0]
                    want = sorted(Q.select(sc[0, :nb].float(), nb, tie="low").tolist())
                    thr = float(sc[0, :nb].float().topk(512).values[-1])
                    row["qsa_list"] = dict(
                        equal=[lst[c].tolist() == want for c in range(d.n)],
                        ascending=[bool((lst[c][1:] > lst[c][:-1]).all()) for c in range(d.n)],
                        threshold=thr, at_threshold=int((sc[0, :nb].float() == thr).sum()),
                        above=int((sc[0, :nb].float() > thr).sum()),
                        missing=sorted(set(want) - set(lst[0].tolist()))[:8], extra=sorted(set(lst[0].tolist()) - set(want))[:8])
                    if row.get("qsa_chip_split"):  # (R4.3d: the listed blocks per chip quarter, the tail row with the last chip)
                        Rw, n = (pos // QRATIO) // 32, d.n
                        e = [32 * (c * Rw // n) for c in range(n)] + [nb]
                        row["qsa_list"]["per_chip"] = [int(((lst[0] >= e[c]) & (lst[0] < e[c + 1])).sum()) for c in range(n)]
                        row["qsa_list"]["at_threshold_per_chip"] = [
                            int((sc[0, e[c]:e[c + 1]].float() == thr).sum()) for c in range(n)]
                        rs = refs["exact"].qsa_last[(0, 0)]  # (the exact reference's own: its chosen blocks and ties per chip quarter)
                        rch, rsc = torch.as_tensor(rs["chosen"]).long(), rs["scores"].float()
                        rthr = float(rsc[:nb].topk(512).values[-1])
                        row["qsa_list"]["ref_exact_per_chip"] = [int(((rch >= e[c]) & (rch < e[c + 1])).sum()) for c in range(n)]
                        row["qsa_list"]["ref_exact_at_threshold_per_chip"] = [
                            int((rsc[e[c]:e[c + 1]] == rthr).sum()) for c in range(n)]
                    # (R4.2c: the device's list against the references' own choice, on their scores)
                    for k in ("exact", "lofi"):
                        ch = set(refs[k].qsa_last[(0, 0)]["chosen"].tolist())
                        row["qsa_list"][f"overlap_vs_{k}"] = len(ch & set(lst[0].tolist())) / 512
            if V:  # (D2: the final mixer + LM head; logits per chip in vocab order, the argmax)
                lg = model.logits().reshape(d.n, -1)[:, : d.vocab_chip].reshape(-1)
                for k in ("exact", "lofi"):
                    row[f"logits_rel_vs_{k}"] = _rel(lg, logits[k])
                    row[f"argmax_vs_{k}"] = [int(lg.argmax()), int(logits[k].argmax())]
                row["argmax_device"] = model.argmax()
            if ns.preset == "identity":
                row["branches_equal_max"] = float((R_dev[-1] - R_dev[-1][:1]).abs().max())
                for k in ("plain_exact", "plain_lofi"):
                    x = torch_step(x0, d, w, refs[k], layers, interval, mlp_fn=fns[k], mm=M.lofi_mm if k == "plain_lofi" else None)
                    row[f"R0_rel_vs_{k}"] = _rel(R_dev[-1][0], x[:2560])
            rows.append(row)
            print(f"device step {s}: {json.dumps(row)}", flush=True)
        res = dict(mode="device", preset=ns.preset, tap_layer=L, rows=rows)
        if ns.time_steps:
            res.update(time_model(mesh, model, x0s, refs["exact"], layers, ns))
        del model
    return res


def r5_model(mesh, ns, loaded=None, fake_routed: bool = False, verify: bool = False, hc_dump: bool = False, **feed):
    """R5: the whole model on `mesh` — every layer's pack weights (flashnext.load_model: 36 GDN + 12 QSA mixers, out-projections, the
    routers and shared experts, 97 GRs, PLE, the LM head over ns.vocab rows), the routed experts from the demo's BF4 cache (or zeroed
    on device: fake_routed, a host-only build), the real router on device; a State at position 0 of ns.max_pos (zero: a fresh
    sequence). verify: the 2-row verify step (R7.1) of the same model. Returns (model, d, loaded)."""
    import fn_moe as M
    import flashnext as F
    from qwen36_resident.model import Dims, ResidentModel, State
    from r3_check import router_inputs
    layers = getattr(ns, "n_layers", F.LAYERS) or F.LAYERS
    V = getattr(ns, "vocab", F.VOCAB)
    d = Dims(mesh.get_num_devices(), mesh.dram_grid_size().x, vocab=V)
    if loaded is None:
        loaded = F.load_model(F.PackSource(ns.pack, ns.tier), d, layers=layers, vocab=V)
    order = M.live_ring_order(mesh)
    if fake_routed:
        moe = router_inputs(mesh, loaded["lays"], order, None)
    else:
        # (the routed experts straight from the cache — no zeroed tensors made and freed first: their holes broke the weight copies'
        # back-to-back placement; then the shared experts' and routers' bank streams as router_inputs makes them)
        import ttnn
        t0 = time.time()
        w01, w2 = F.routed_from_cache(mesh, list(range(layers)))
        ttnn.synchronize_device(mesh)
        loaded["seconds"]["routed_cache"] = time.time() - t0
        print(f"r5: routed experts of {layers} layers from {F.bf4_cache_dir()} in {loaded['seconds']['routed_cache']:.0f} s "
              f"(w0_w1 {tuple(w01[0].shape)} {w01[0].dtype}, allocated {w01[0].is_allocated()})", flush=True)
        shared = [[M.shared_bank_stream(loaded["lays"], chip, order.index(b)) for b in range(M.RING)] for chip in range(M.CHIPS)]
        router = [[M.router_bank_stream(loaded["lays"], order.index(b), chip) for b in range(M.RING)] for chip in range(M.CHIPS)]
        sh, _ = M.bank_streams_tensor(mesh, shared, ttnn.bfloat8_b)
        rt, _ = M.bank_streams_tensor(mesh, router, ttnn.bfloat16)
        moe = dict(w01=w01, w2=w2, shared=sh, router=rt, ring_order=order)
    st = r5_state(d, loaded, ns)
    hc = dict(grs=loaded["grs"], final=loaded["final"], ple=loaded["ple"], dump=hc_dump)
    t0 = time.time()
    model = ResidentModel(mesh, d, loaded["w"], st, layers, F.INTERVAL, moe=moe, lm_head=bool(V), hc=hc,
                          timeline=getattr(ns, "timeline", False), verify=verify, **feed)  # (feed: R7.2 (1)(B), verify3 --fed)
    loaded["seconds"]["model_build"] = time.time() - t0
    return model, d, loaded


def r5_state(d, loaded, ns):
    """R5.2: the run's State — a fresh sequence at position 0 (zero, the host's KV images), or with --start-pos P0 a seeded one in
    R4.3's long-context form: no host KV images (the device's KV caches start zeroed), the GDN states zero, and per QSA copy the
    compressed keys of the P0 / 4 complete blocks random (bf16, every chip and copy alike): the scores and the selection see spread
    values, the KV rows they pick are zero (the timing's work is the same)."""
    import qwen36_resident.model as model_mod
    from qwen36_resident.model import State
    P0, maxp = getattr(ns, "start_pos", 0) or 0, getattr(ns, "max_pos", 4096)
    n_g, n_a = len(loaded["w"]["gdn"]), len(loaded["w"]["attn"])
    if not P0:
        return State(d, n_g, n_a, 0, maxp, zero=True)
    return seeded_state(d, n_g, n_a, P0, maxp)


def seeded_state(d, n_g, n_a, P0, maxp):
    """r5_state's seeded State at P0 for n_g GDN and n_a QSA layer copies (R7.2 (3): the MTP draft model's one QSA layer too)"""
    import qwen36_resident.model as model_mod
    from qwen36_resident.model import State
    assert P0 < maxp, (P0, maxp)
    st = State(d, n_g, n_a, P0, maxp, zero=True, kv=False)
    if model_mod.QSA_INPLACE:
        g = torch.Generator().manual_seed(12)
        comp = torch.zeros(maxp // model_mod.QRATIO + 32, model_mod.QID)
        comp[: P0 // model_mod.QRATIO] = model_mod.bf16(torch.randn(P0 // model_mod.QRATIO, model_mod.QID, generator=g))
        st.ring = [[torch.zeros(32, model_mod.QID) for _ in range(d.n)] for _ in range(n_a)]
        st.comp = [[comp for _ in range(d.n)] for _ in range(n_a)]
    return st


REF_AB = Path("/home/ttuser/experiments/strata/strata-data/ref/prefill-ab")


def r5(ns) -> dict:
    """R5.0 / R5.1 on device: the whole model (r5_model), then an item of the Ref A' set (REF_AB/items.jsonl: a speed stream's
    prompt and the demo's 256 greedy tokens) teacher-forced from position 0, one decode step per token (the prompt too — no prefill
    before R6). Per position p: the device's argmax against Ref A''s (ref.tsv, the pack's CPU forward) and, past the prompt, against the
    demo's greedy token ids[p + 1]; the step's wall time and the host's PLE lookup apart. --steps: the first positions only."""
    import ttnn
    import flashnext as F
    items = {json.loads(l)["name"]: json.loads(l)["ids"] for l in open(REF_AB / "items.jsonl")}
    meta = json.loads((REF_AB / "meta.json").read_text())
    seg = {s_["name"]: s_ for s_ in json.loads((REF_AB / "ref.tsv.seg.json").read_text())["segments"]}
    ids, plen = items[ns.item], meta[ns.item]["prompt_len"]
    lines = (REF_AB / "ref.tsv").read_text().splitlines()[seg[ns.item]["first_line"]:seg[ns.item]["end_line"]]
    ref_argmax = [int(x.split("\t")[3]) for x in lines]
    n = min(ns.steps or len(ref_argmax), len(ref_argmax))
    src = F.PackSource(ns.pack, ns.tier)
    emb, embed = ple_lookup(src, ns), embed_rows(src)
    ns.max_pos = max(ns.max_pos, -(-len(ids) // 1024) * 1024)  # (the item's positions)
    res = dict(mode="r5", item=ns.item, prompt_len=plen, steps=n, ple_host=ns.ple_host, rows=[])
    with session(ns) as mesh:
        t0 = time.time()
        model, d, loaded = r5_model(mesh, ns, fake_routed=getattr(ns, "fake", False))
        res["seconds"] = dict(loaded["seconds"], total_build=round(time.time() - t0, 1))
        print(f"r5: built in {res['seconds']}", flush=True)
        ctx, agree_ref, agree_demo, n_demo = None, 0, 0, 0
        for p in range(n):
            t1 = time.time()
            e, ctx = emb.lookup(torch.tensor([[ids[p]]]), ctx)
            t_ple = time.time() - t1
            x0 = embed(ids[p])
            t2 = time.time()
            model.step(model.token_state(x0, p, ple_e=e[0, 0].float()))
            ttnn.synchronize_device(mesh)
            t_step = time.time() - t2
            am = model.argmax()
            am = int(am[0] if isinstance(am, (list, tuple)) else am)
            row = dict(p=p, argmax=am, ref=ref_argmax[p], ple_ms=round(t_ple * 1e3, 2), step_ms=round(t_step * 1e3, 2))
            agree_ref += am == ref_argmax[p]
            if p + 1 >= plen and p + 1 < len(ids):
                row["demo"] = ids[p + 1]
                agree_demo += am == ids[p + 1]
                n_demo += 1
            res["rows"].append(row)
            if p < 8 or p % 100 == 0 or p + 1 == n:
                print(f"r5 step {json.dumps(row)}; agree ref {agree_ref}/{p + 1}, demo {agree_demo}/{n_demo}", flush=True)
        res.update(agree_ref=agree_ref / max(n, 1), agree_demo=agree_demo / max(n_demo, 1) if n_demo else None, n_demo=n_demo)
        first = [r["p"] for r in res["rows"] if r["argmax"] != r["ref"]]
        res["first_diff_vs_ref"] = first[0] if first else None
        del model
    return res


def pos_schedule(spec, rows: int = 1) -> list:
    """tpot --pos-schedule 'P:N,P:N,..': each step's first position, N steps from P a segment (a step covers `rows` positions)"""
    out = []
    for seg in (spec or "").split(","):
        if seg.strip():
            p, n = (int(v) for v in seg.split(":"))
            if p < rows or n < 1:
                raise ValueError(f"--pos-schedule segment {seg!r}: P >= {rows}, N >= 1")
            out += [p + rows * k for k in range(n)]
    return out


def tpot(ns) -> dict:
    """R5.2 on device: the whole model (r5_model) decoding with the host feed — per token: the token state written and the trace
    replayed (model.step), the device's argmax read back (model.argmax: every streamer's best candidate, the host takes the largest),
    then for that token the host's PLE lookup (StubPLEEmbedding, the n-gram context carried), its embedding row (flashnext.embed) and
    the next token state (model.token_state) — and the time per output token (TPOT) with that split.
    History: --start-pos 0 = the Ref A' item's prompt (--item) teacher-forced from position 0, traced (real history; the argmax
    against Ref A' as r5), then --gen tokens fed from the device's argmax (compared with the demo's greedy continuation); --start-pos
    P0 = a seeded State (r5_state) and --gen fed tokens from P0 (the item's last prompt token first). The first step runs eagerly (it
    compiles the program), then the trace is captured; the last --split-steps generated tokens synchronize after the replay, which
    splits device time from the read-back (they are left out of the TPOT).
    P1 R7.1, the K = 1 decision (--rows 2, from a --start-pos P0): the 2-row verify step of the same model (r5_model verify), fed the
    item's stream — its last prompt token, then the demo's greedy continuation, cyclic — two tokens a step at p, p + 1, both taken
    (ring + 2, slot ^ 1: the step's work does not depend on the acceptance); a row of the output is a step (the TPOT keys are per step).
    --feed stream feeds the 1-row step the same stream one token a step (the same tokens, the same routing history), instead of its
    own argmax. --timeline: after the run, the last step's stages (step_timeline: MoE W0/W1 and W2 per core and per expert, the experts
    per chip, the router's phases, the hub rounds, the QSA workers' marks)."""
    import ttnn
    import flashnext as F
    from r3_check import capture_trace_safely
    pc = time.perf_counter
    items = {json.loads(l)["name"]: json.loads(l)["ids"] for l in open(REF_AB / "items.jsonl")}
    meta = json.loads((REF_AB / "meta.json").read_text())
    ids, plen = items[ns.item], meta[ns.item]["prompt_len"]
    R = getattr(ns, "rows", 1)
    sched = pos_schedule(getattr(ns, "pos_schedule", None), R)
    if sched:
        ns.start_pos, ns.gen = sched[0] - R, len(sched)
    P0 = ns.start_pos or 0
    stream_feed = R == 2 or getattr(ns, "feed", "argmax") == "stream"
    if sched and not stream_feed:
        raise ValueError("--pos-schedule: with --feed stream or --rows 2 (the fed tokens do not follow the device's argmax)")
    if stream_feed and not P0:
        raise ValueError("--rows 2 / --feed stream: from a seeded --start-pos P0 > 0")
    stream = ids[plen - 1:]  # (the last prompt token, then the demo's greedy continuation)
    ref_argmax = None
    if not P0:
        seg = {s_["name"]: s_ for s_ in json.loads((REF_AB / "ref.tsv.seg.json").read_text())["segments"]}
        lines = (REF_AB / "ref.tsv").read_text().splitlines()[seg[ns.item]["first_line"]:seg[ns.item]["end_line"]]
        ref_argmax = [int(x.split("\t")[3]) for x in lines]
        ns.max_pos = max(ns.max_pos, -(-(plen + ns.gen) // 1024) * 1024)
    else:
        ns.max_pos = max(ns.max_pos, -(-(max([P0 + R * (ns.gen + 1)] + [q + R for q in sched]) + 1) // 1024) * 1024)
    src = F.PackSource(ns.pack, ns.tier)
    emb, embed = ple_lookup(src, ns), embed_rows(src)
    n_split = min(ns.split_steps, ns.gen)
    res = dict(mode="tpot", item=ns.item, start_pos=P0, prompt_len=plen if not P0 else None, gen=ns.gen, split_steps=n_split,
               max_pos=ns.max_pos, qsa_debug=os.environ.get("RESIDENT_QSA_DEBUG"), ple_host=ns.ple_host, verify_rows=R,
               pos_schedule=getattr(ns, "pos_schedule", None),
               feed="stream" if stream_feed else "argmax", rows=[])
    med = lambda v: round(sorted(v)[len(v) // 2], 3) if v else None  # noqa: E731
    with session(ns) as mesh:
        t0 = pc()
        model, d, loaded = r5_model(mesh, ns, fake_routed=getattr(ns, "fake", False), verify=R == 2)
        res["seconds"] = dict(loaded["seconds"], total_build=round(pc() - t0, 1))
        print(f"tpot: built in {res['seconds']}", flush=True)
        ctx = None
        ring, slot, prev = 0, 0, None  # (R = 2: the verify's conv ring step, GDN state slot and (GDN_CHUNK2) accepted row, model.token_state)

        def state_for(tok, p):  # (the host's part of a token: PLE row, embedding row, token state; times in ms; R = 2: a pair at p, p + 1)
            nonlocal ctx
            toks = list(tok) if R == 2 else [tok]
            a = pc()
            es = []
            for t in toks:
                e, ctx = emb.lookup(torch.tensor([[t]]), ctx)
                es.append(e[0, 0].float())
            b = pc()
            x0s = [embed(t) for t in toks]
            c = pc()
            if R == 2:
                ts = model.token_state(torch.stack(x0s), [p, p + 1], ring=ring, slot=slot, prev=prev, ple_e=torch.stack(es))
            else:
                ts = model.token_state(x0s[0], p, ple_e=es[0])
            return ts, dict(ple=(b - a) * 1e3, embed=(c - b) * 1e3, state=(pc() - c) * 1e3)

        def argmax():
            am = model.argmax()
            return [int(v) for v in am] if R == 2 else int(am[0] if isinstance(am, (list, tuple)) else am)

        def fed(q):  # (the stream's tokens of step / token q, the first step's q = 0)
            return [stream[(2 * q) % len(stream)], stream[(2 * q + 1) % len(stream)]] if R == 2 else stream[q % len(stream)]

        # the first position eagerly (the program compiled and cached), then the trace
        p, tok = (0, ids[0]) if not P0 else (P0, fed(0))
        ts, _ = state_for(tok, p)
        a = pc()
        model.step(ts)
        ttnn.synchronize_device(mesh)
        res["first_step_ms"] = round((pc() - a) * 1e3, 2)
        am = argmax()
        ring, slot, prev = ring + 2, slot ^ 1, 1
        capture_trace_safely(model)
        prompt, gen = [], []
        agree_ref = int(ref_argmax is not None and am == ref_argmax[0])
        try:
            # (real history: the prompt's positions 1 .. plen - 1 teacher-forced; the argmax at plen - 1 is the first fed token)
            for p in range(1, plen if not P0 else 0):
                a = pc()
                ts, hs = state_for(ids[p], p)
                b = pc()
                model.step(ts)
                am = argmax()
                prompt.append(dict(p=p, wall=(pc() - a) * 1e3, step_argmax=(pc() - b) * 1e3, **hs))
                agree_ref += am == ref_argmax[p]
                if p % 500 == 0:
                    print(f"tpot prompt p={p}: agree ref {agree_ref}/{p + 1}, step+argmax {prompt[-1]['step_argmax']:.2f} ms", flush=True)
            # the fed tokens: each the device's argmax of the step before (--feed stream / R = 2: the stream's)
            p0 = plen if not P0 else P0 + R
            same_demo, diverged, agree_stream = 0, False, [0] * R
            for j in range(ns.gen):
                p, tok, split = (sched[j] if sched else p0 + R * j), (fed(j + 1) if stream_feed else am), j >= ns.gen - n_split
                a = pc()
                ts, hs = state_for(tok, p)
                b = pc()
                model.step(ts)
                c = pc()
                row = dict(p=p, token=tok, **hs, enqueue=(c - b) * 1e3)
                if split:
                    ttnn.synchronize_device(mesh)
                    row["device"] = (pc() - c) * 1e3
                    c = pc()
                am = argmax()
                row["argmax"] = (pc() - c) * 1e3
                row["wall"] = (pc() - a) * 1e3
                row["split"] = split
                if R == 2:  # (each row's argmax against the stream's next token: the acceptance a K = 1 draft equal to it would see)
                    ring, slot, prev = ring + 2, slot ^ 1, 1
                    nxt = fed(j + 2)
                    row["argmax_rows"] = am
                    agree_stream[0] += am[0] == tok[1]
                    agree_stream[1] += am[1] == nxt[0]
                elif stream_feed:
                    agree_stream[0] += am == fed(j + 2)
                if not P0 and p + 1 < len(ids) and not diverged:  # (the demo's greedy token at p + 1)
                    if am == ids[p + 1]:
                        same_demo += 1
                    else:
                        diverged, row["demo"] = True, ids[p + 1]
                gen.append(row)
                if j < 4 or j % 32 == 0:
                    print(f"tpot gen {json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})}", flush=True)
        finally:
            model.release_trace()
        if stream_feed:
            res["argmax_eq_stream_next"] = [round(a_ / max(len(gen), 1), 3) for a_ in agree_stream]
        timed = [r for r in gen if not r["split"]]
        sp = [r for r in gen if r["split"]]
        res["rows"] = [{k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()} for r in gen]
        res.update(
            tpot_ms=med([r["wall"] for r in timed]),
            tpot_mean_ms=round(sum(r["wall"] for r in timed) / len(timed), 3) if timed else None,
            tok_s=round(1e3 / med([r["wall"] for r in timed]), 2) if timed else None,
            split_ms={k: med([r[k] for r in timed]) for k in ("ple", "embed", "state", "enqueue", "argmax")},
            split_sync_ms={k: med([r[k] for r in sp]) for k in ("device", "argmax")} if sp else None,
        )
        if R == 2:
            res["note"] = "R = 2: tpot_ms, tok_s and the splits are per step of 2 rows"
        if prompt:
            res["prompt"] = dict(steps=len(prompt) + 1, wall_ms=med([r["wall"] for r in prompt]),
                                 step_argmax_ms=med([r["step_argmax"] for r in prompt]), ple_ms=med([r["ple"] for r in prompt]),
                                 agree_ref=round(agree_ref / plen, 4))
        if not P0:
            res["gen_same_as_demo_prefix"] = same_demo
        if getattr(ns, "timeline", False):  # (the last step's, a split one: its device time calibrates the ticks)
            ms = res["split_sync_ms"]["device"] if res.get("split_sync_ms") else res["tpot_ms"]
            res["timeline"] = step_timeline(model, getattr(ns, "n_layers", F.LAYERS) or F.LAYERS, ms)
            print(f"tpot timeline: {json.dumps(res['timeline'])}", flush=True)
        print(f"tpot: {json.dumps({k: v for k, v in res.items() if k not in ('rows', 'timeline')})}", flush=True)
        del model
    return res


def gdn_head_timeline(model, tick_us: float) -> dict:
    """RESIDENT_GDN_TS=1 (the sequential GDN head path): per head core its first 64 (layer, row) steps' marks (gdn_head_compute.cpp: 0 start,
    1 the q / k norms, 2 the gates, 3 delta, 4 k^T, 5 the state update, 6 o, 8 the gated output), medians over the chips' head cores and
    layers 1..; R = 2 rows (verify): step 2 l + r, and row 1's start after row 0's end of the same layer (its wait for row 0's stored state)"""
    import ttnn
    g = ttnn.to_torch(model.gdn_ts_t, mesh_composer=ttnn.ConcatMeshToTensor(model.mesh, dim=0)).to(torch.int64) & 0xFFFFFFFF
    g = g.reshape(-1, 64, 16)
    R = model.R if model.verify else 1
    med = lambda v: round(sorted(v)[len(v) // 2], 3) if v else None  # noqa: E731
    span = lambda c, it, a, b: ((int(g[c, it, b]) - int(g[c, it, a])) % 2**32) * tick_us  # noqa: E731
    parts = dict(norms=(0, 1), gates=(1, 2), delta=(2, 3), kt=(3, 4), state=(4, 5), o=(5, 6), out=(7, 8), step=(0, 8))
    out = {}
    for k, (a, b) in parts.items():
        for r in range(R):
            v = [span(c, it, a, b) for c in range(g.shape[0]) for it in range(R + r, 64, R) if g[c, it, a] and g[c, it, b]]
            out[f"{k}_us" if R == 1 else f"{k}_row{r}_us"] = med(v)
    if R == 2:
        v = [((int(g[c, it + 1, 0]) - int(g[c, it, 8])) % 2**32) * tick_us for c in range(g.shape[0]) for it in range(2, 63, 2)
             if g[c, it, 8] and g[c, it + 1, 0]]
        out["row1_start_after_row0_end_us"] = med(v)
    return out


def step_timeline(model, layers: int, step_ms: float) -> dict:
    """P1 R7.1 (tpot --timeline): the last step's stages, medians over layers 1.. (and chips, cores): the MoE cores' W0/W1, W2 and MLP
    half (r3_check.moe_timeline; ticks to us by the step's device time over the readers' span) and per routed expert (the core's time
    over its chip's experts in the layer's record, word 0: one expert's slice per bank, so a core's time is its chip's experts'), the
    experts per chip and per layer (R = 2: the rows' union); the router's phases (r3_check.routing_breakdown); the hub rounds and the
    GR reads (hc_timeline); the QSA workers' marks after q (qsa_timeline; R = 2: the layer's marks are its last row's)."""
    import ttnn
    from r3_check import moe_timeline, routing_breakdown
    med = lambda v: round(sorted(v)[len(v) // 2], 3) if v else None  # noqa: E731
    out = {}
    try:
        tl = moe_timeline(model, layers, step_ms)
    except Exception as e:  # noqa: BLE001  (a timeline that does not parse leaves the run's numbers)
        return dict(error=f"moe_timeline: {type(e).__name__}: {e}"[:400])
    us = out["tick_us"] = tl["tick_us"]
    rec = None
    if getattr(model, "moe_rec_t", None) is not None:
        rec = ttnn.to_torch(model.moe_rec_t, mesh_composer=ttnn.ConcatMeshToTensor(model.mesh, dim=0)).to(torch.int64) & 0xFFFFFFFF
        rec = rec.reshape(model.d.n, model.S, layers, model.moe_rec_words)
    w01, w2, half, w01e, w2e = [], [], [], [], []
    for c in tl["cores"]:
        for l in range(1, layers):
            if not c["w01"][l] or c["w01"][l] >= 2**31:
                continue
            a, b = c["w01"][l] * us, c["w2"][l] * us
            w01.append(a)
            w2.append(b)
            half.append(c["half"][l] * us)
            n = int(rec[c["chip"], 0, l, 0]) if rec is not None else 0
            if n:
                w01e.append(a / n)
                w2e.append(b / n)
    out["moe"] = dict(w01_us=med(w01), w2_us=med(w2), mlp_half_us=med(half), w01_per_expert_us=med(w01e), w2_per_expert_us=med(w2e))
    if rec is not None:
        nexp = [[int(rec[c, 0, l, 0]) for c in range(model.d.n)] for l in range(layers)]
        out["moe"].update(experts_per_layer_mean=round(sum(map(sum, nexp)) / layers, 3),
                          experts_per_chip_mean=round(sum(map(sum, nexp)) / (layers * model.d.n), 3),
                          experts_per_chip_max=max(max(v) for v in nexp))
        if getattr(model, "moe_router", False):
            # (the expert stream's rate: per MoE core (j0 of a bank) and layer 1.., its readers' expert blocks all in (reader mark 3) after
            # its record (word 26), and its W0/W1 end (compute mark 7) after it, against its chip's experts: a least-squares line t = a + b n,
            # b the time an expert (W0/W1 230,400 B + W2 115,200 B of a bank), a the fixed part; and the layer's slowest chip's experts)
            try:
                ts = ttnn.to_torch(model.ts_t, mesh_composer=ttnn.ConcatMeshToTensor(model.mesh, dim=0)).to(torch.int64) & 0xFFFFFFFF
                ts = ts.reshape(model.d.n, model.S, layers, 32)

                def fit(word):
                    pts = []
                    for c in range(model.d.n):
                        for i in range(0, model.S, 4):
                            for l in range(1, layers):
                                t0, t1 = int(ts[c, i, l, 26]), int(ts[c, i, l, word])
                                dt = ((t1 - t0 + 2**31) % 2**32) - 2**31
                                if t0 and t1 and dt >= 0:
                                    pts.append((nexp[l][c], dt * us))
                    if len({n for n, _ in pts}) < 2:
                        return dict(points=len(pts))
                    mn, mt = sum(n for n, _ in pts) / len(pts), sum(t for _, t in pts) / len(pts)
                    b = sum((n - mn) * (t - mt) for n, t in pts) / sum((n - mn) ** 2 for n, _ in pts)
                    return dict(per_expert_us=round(b, 3), fixed_us=round(mt - b * mn, 3), points=len(pts))
                f_in, f_w01 = fit(3), fit(16 + 7)
                if "per_expert_us" in f_in and f_in["per_expert_us"] > 0:
                    f_in["bank_GBps"] = round(345600 / (f_in["per_expert_us"] * 1e3), 2)
                out["moe"].update(stream_fit=f_in, w01_end_fit=f_w01,
                                  slowest_chip_experts_mean=round(sum(max(v) for v in nexp[1:]) / (layers - 1), 3))
            except Exception as e:  # noqa: BLE001
                out["moe"]["stream_fit"] = dict(error=f"{type(e).__name__}: {e}"[:300])
    if getattr(model, "gdn_ts_t", None) is not None:  # (RESIDENT_GDN_TS=1, the sequential GDN head: gdn_head_compute.cpp marks)
        try:
            out["gdn"] = gdn_head_timeline(model, us)
        except Exception as e:  # noqa: BLE001
            out["gdn"] = dict(error=f"{type(e).__name__}: {e}"[:400])
    for key, fn in (("routing", lambda: routing_breakdown(model, layers, us) if getattr(model, "moe_router", False) else None),
                    ("hc", lambda: hc_timeline(model, layers, us, ple=getattr(model, "ple", None) is not None)
                     if getattr(model, "hub_ts_t", None) is not None and getattr(model, "hc", None) is not None else None),
                    ("qsa", lambda: qsa_timeline(model, us) if model.qsa_timeline() is not None else None)):
        try:
            v = fn()
        except Exception as e:  # noqa: BLE001
            v = dict(error=f"{type(e).__name__}: {e}"[:400])
        if v is not None:
            out[key] = v
    return out


def verify3(ns) -> dict:
    """P1 R7.2, the two-model route host-driven: the main model's 2-row verify step (r5_model: the whole pack model, its R dump on) and the
    MTP draft model (fn_mtp.mtp_model: the MTP's QSA layer, 512-expert MoE from the BF4 cache, GRs, final mixer, the backbone's LM head),
    fed --item's stream from position 0 two tokens a step, both taken (rows t_p, t_p+1 at p, p + 1: a teacher-forced K = 1 trajectory).
    Per step: the main rows' argmax a0 (p + 1's), a1 (p + 2's) and the backbone residuals h_p, h_p+1 (hc_r's last half); the host fuses
    (fn_mtp.fusion) e(t_p+1) with h_p and e(t_p+2) with h_p+1 into the draft step's starting residuals (token_state r0); the draft rows'
    argmax d0 (p + 2's draft), d1 (p + 3's). Acceptance: d0 against a1 — the verifier's token at p + 2 after the true prefix — and d1
    against the next step's a0, over the generated positions, and over those where the stream is the verifier's own greedy path (the
    rate MTP-on decoding of the model's own text would see). --ref-steps: the first steps' draft rows also on the CPU (fn_mtp.mtp_step on
    the device's h and the same weights): the drafts' argmax and the residual against the device's. --fuse (R7.2 (1)): the fusion on
    device — the host writes h and fn_mtp.fusion_e of the tokens (token_state r0 [2, 5, 2560]); r0_rel / r0_max_abs: the device's starting
    residual against the host's fp32 fusion."""
    import ttnn
    import flashnext as F
    import fn_mtp
    from qwen36_resident.common import HIDDEN
    items = {json.loads(l)["name"]: json.loads(l)["ids"] for l in open(REF_AB / "items.jsonl")}
    meta = json.loads((REF_AB / "meta.json").read_text())
    ids, plen = items[ns.item], meta[ns.item]["prompt_len"]
    if getattr(ns, "ids_json", None):  # (R7.2 (3): the stream a verify3 --fed run committed — its own greedy path — teacher-forced)
        ids = fed_sequence(json.loads(Path(ns.ids_json).read_text()), ids)
    n_steps = min(ns.steps or 10**9, (len(ids) - 3) // 2)
    ns.max_pos = max(ns.max_pos, -(-(2 * n_steps + 8) // 1024) * 1024)
    src = F.PackSource(ns.pack, ns.tier)
    emb, embed = ple_lookup(src, ns), embed_rows(src)
    fuse = bool(getattr(ns, "fuse", False))
    res = dict(mode="verify3", item=ns.item, prompt_len=plen, steps=n_steps, fuse=fuse, rows=[])
    pc = time.perf_counter
    with session(ns) as mesh:
        t0 = pc()
        main, d, loaded = r5_model(mesh, ns, fake_routed=getattr(ns, "fake", False), verify=True, hc_dump=True)
        mw = fn_mtp.mtp_weights(d)
        moe = None if getattr(ns, "fake", False) else fn_mtp.mtp_moe_device(mesh, mw["lay"])
        dd, dhead, _ = fn_mtp.draft_head_args(src, d, getattr(ns, "draft_vocab", 0), None, loaded["w"]["head"])
        draft = fn_mtp.mtp_model(mesh, dd, mw, dhead, ns.max_pos, moe=moe, dump=True, fuse=fuse)
        res["build_s"] = round(pc() - t0, 1)
        print(f"verify3: built in {res['build_s']} s", flush=True)
        ref_st = None
        if getattr(ns, "ref_steps", 0):
            from qwen36_resident.model import State
            ref_st = State(d, 0, 1, 0, ns.max_pos, zero=True)
        ctx, ring, slot, prev = None, 0, 0, None
        saved_h = {}
        for s_ in range(n_steps):
            p = 2 * s_
            row = dict(p=p)
            a_ = pc()
            es = []
            for t in (ids[p], ids[p + 1]):
                e, ctx = emb.lookup(torch.tensor([[t]]), ctx)
                es.append(e[0, 0].float())
            ts = main.token_state(torch.stack([embed(ids[p]), embed(ids[p + 1])]), [p, p + 1], ring=ring, slot=slot, prev=prev,
                                  ple_e=torch.stack(es))
            main.step(ts)
            ttnn.synchronize_device(mesh)
            a0, a1 = [int(v) for v in main.argmax()]
            h = main.hc_r()[-1]  # [2, 4, 2560]: the residual after the last layer, per row
            b_ = pc()
            e2 = torch.stack([embed(ids[p + 1])[:2560], embed(ids[p + 2])[:2560]])
            if fuse:  # (R7.2 (1): the device fuses; the host's fp32 fusion only for the check below)
                r0_in = torch.cat([h.float().reshape(2, 4, -1), fn_mtp.fusion_e(e2, mw["fw"])[:, None]], dim=1)
            else:
                r0 = r0_in = fn_mtp.fusion(e2, h, mw["fw"])
            c_ = pc()
            draft.step(draft.token_state(torch.zeros(2, HIDDEN), [p, p + 1], ring=p, r0=r0_in))
            ttnn.synchronize_device(mesh)
            d0, d1 = [int(v) for v in draft.argmax()]
            row.update(a=[a0, a1], d=[d0, d1], main_ms=round((b_ - a_) * 1e3, 2), fusion_ms=round((c_ - b_) * 1e3, 2),
                       draft_ms=round((pc() - c_) * 1e3, 2))
            if s_ < 2 or ref_st is not None and s_ < ns.ref_steps:
                r_start = draft.hc_r()[0]  # (the draft step's starting residual as the device holds it: r0 in bf16)
                if fuse:
                    r0 = fn_mtp.fusion(e2, h, mw["fw"])
                    row["r0_rel"] = round(fn_mtp._rel(r_start, r0), 5)
                    row["r0_max_abs"] = float((r_start - r0).abs().max())
                else:
                    row["r0_max_abs"] = float((r_start - r0.bfloat16().float()).abs().max())
            if ref_st is not None and s_ < ns.ref_steps:  # (the CPU's draft rows on the device's h)
                dev_res = draft.hc_r()[-1]
                cpu = []
                for u in range(2):
                    r_, _, am = fn_mtp.mtp_step(e2[u], h[u], d, mw, ref_st, loaded["w"]["head"])
                    cpu.append(dict(draft=am, residual_rel=round(fn_mtp._rel(dev_res[u], r_.reshape(4, -1)), 5)))
                row["cpu"] = cpu
            if getattr(ns, "save_h", None):  # (R7.2: the main's h at p, p + 1, bf16, for fedcmp against a fed run's)
                saved_h[p], saved_h[p + 1] = h.float().reshape(2, 4, -1).bfloat16()
            ring, slot, prev = ring + 2, slot ^ 1, 1
            res["rows"].append(row)
            if s_ < 4 or s_ % 50 == 0:
                print(f"verify3 {json.dumps(row)}", flush=True)
        del draft, main
        if getattr(ns, "save_h", None):
            pos = sorted(saved_h)
            torch.save(dict(pos=pos, h=torch.stack([saved_h[q] for q in pos]) if pos else None), ns.save_h)
    # acceptance: d0 of step s (token p + 2) against a1 of step s; d1 (token p + 3) against a0 of step s + 1
    rows = res["rows"]
    cand = []  # (token position q the draft predicts, draft, verifier's token at q)
    for k, r in enumerate(rows):
        cand.append((r["p"] + 2, r["d"][0], r["a"][1]))
        if k + 1 < len(rows):
            cand.append((r["p"] + 3, r["d"][1], rows[k + 1]["a"][0]))
    a_at = {}  # (the verifier's argmax at position q, predicting q + 1)
    for r in rows:
        a_at[r["p"]], a_at[r["p"] + 1] = r["a"][0], r["a"][1]
    gen = [c for c in cand if c[0] >= plen]
    greedy = [c for c in gen if all(ids[q] == a_at.get(q - 1, -1) for q in (c[0] - 1, c[0]) if q < len(ids))]
    rate = lambda cs: round(sum(c[1] == c[2] for c in cs) / len(cs), 4) if cs else None  # noqa: E731
    res.update(acceptance_generated=rate(gen), n_generated=len(gen), acceptance_greedy_path=rate(greedy), n_greedy_path=len(greedy),
               acceptance_prompt=rate([c for c in cand if c[0] < plen]),
               main_ms=round(sorted(r["main_ms"] for r in rows)[len(rows) // 2], 2) if rows else None,
               draft_ms=round(sorted(r["draft_ms"] for r in rows)[len(rows) // 2], 2) if rows else None,
               fusion_ms=round(sorted(r["fusion_ms"] for r in rows)[len(rows) // 2], 2) if rows else None)
    print(f"verify3: {json.dumps({k: v for k, v in res.items() if k != 'rows'})}", flush=True)
    return res


def _ctx_of(seq):
    """the PLE lookup's n-gram context after the token sequence seq (ple_host.PLEHostLookup.lookup: its last two tokens, EOS before
    the start)"""
    return None if not seq else torch.tensor([[seq[-2] if len(seq) > 1 else EOS, seq[-1]]], dtype=torch.long)


def _tok_regions(m, vectors, rope_rows: int) -> dict:
    """(R7.2 (1)(B)) per chip c the half-word ranges of a token state a feeding hub writes: the head, chip c's slice of each vector in
    `vectors` ({name: index}), the rope tiles (rows' and their block starts')"""
    from qwen36_resident.model import TOK_X0, HC_SLICE
    B, Ht = m.launch_rows, m.d.Ht
    tb = 64 * B
    out = {}
    for c in range(m.d.n):
        r = {"head": (0, 32), "rope": (m.rope_off // 2, (m.rope_off + rope_rows * 3 * 2048) // 2)}
        for name, v in vectors.items():
            o = TOK_X0 + (v * Ht + HC_SLICE * c) * tb
            r[name] = (o // 2, (o + HC_SLICE * tb) // 2)
        out[c] = r
    return out


def _tok_compare(dev, want, regions, tol_bf16: tuple = ()) -> dict:
    """dev [chips, words] int32 (the device's token state copies), want numpy uint16 (token_words): per region the differing half words
    over the chips; regions in tol_bf16 compared as bf16 values: the largest |difference| (the h slices: R16 = the packer's rounding of
    the dump's fp32)"""
    import numpy as np
    d16 = dev.numpy().view(np.uint16)
    out = {}
    for name in regions[0]:
        bad, mx = 0, 0.0
        for c, r in regions.items():
            a, b = r[name]
            x, y = d16[c, a:b], want[a:b]
            bad += int((x != y).sum())
            if name in tol_bf16:
                xv = torch.from_numpy(x.astype(np.int32) << 16).view(torch.float32)
                yv = torch.from_numpy(y.astype(np.int32) << 16).view(torch.float32)
                mx = max(mx, float((xv - yv).abs().max()))
        out[name] = bad if name not in tol_bf16 else dict(differ=bad, max_abs=mx)
    return out


def verify3_fed(ns) -> dict:
    """P1 R7.2 (1)(B) + (2): the MTP loop with the hubs feeding each other (mlp_hub.cpp feed_hc). --item's prompt teacher-forced as
    verify3 --fuse (host token states, two tokens a step; with an even prompt length the last step keeps only its row 0), then --fed
    steps of the loop from the prompt's last token (row 1 first a placeholder draft): the main model's hub writes the draft model's head,
    positions, rope and E rows (T_E, fn_mtp.te_table) and its streamers the draft's h; the draft model's hub writes the main model's head
    (accept, the next rows t', d', ring, slot, prev), x0 rows (the embedding's quarter table) and rope; the host reads the step's two
    records (one 128 B readback: the main's (accept, a0, a1, p), the draft's (d', t', p')) and writes the next PLE e rows (write_ple),
    nothing else. --tok-check K: the first K fed steps also compare both token states with the host's (token_words; the h slices as bf16
    values against the dump's) and the draft record with the draft's argmax. --trace: then the two launches replay as one trace.
    Reports: the records' consistency with the host's commit, the loop's acceptance and tokens a step, the generated tokens against the
    item's continuation, per step the launch-to-records ms and the host's PLE ms (medians).
    --ref (the reject path's exact check): a second, host-driven draft model (the same weights, experts and LM head) runs the prompt with
    the fed one, and after the loop the committed rows only — (h_j, t_j+1) for every kept position j, teacher-forced in pairs, h_j the
    fed main model's own (its R dump at the step that kept j: the bits the main's streamers gave the fed draft) and E from T_E. A row's
    result depends only on its inputs and the KV history, so with the stale rows of rejected steps handled right every fed draft d' equals
    the reference's draft for its position, after accepts and after rejects alike; reported with the first difference. --save-h PATH:
    the h of the committed positions (bf16, {"pos", "h"}) for verify3 --ids-json --save-h's (the main side, fedcmp)."""
    import numpy as np
    import ttnn
    import flashnext as F
    import fn_mtp
    from qwen36_resident.common import HIDDEN
    from qwen36_resident.model import Dims, ResidentModel, TraceL1Guard
    items = {json.loads(l)["name"]: json.loads(l)["ids"] for l in open(REF_AB / "items.jsonl")}
    meta = json.loads((REF_AB / "meta.json").read_text())
    ids, P = items[ns.item], meta[ns.item]["prompt_len"]
    n_fed, n_chk = int(ns.fed), int(getattr(ns, "tok_check", 2))
    n_tf = P // 2  # (teacher-forced steps: rows 2 s, 2 s + 1; positions 0 .. P - 2 kept)
    ns.max_pos = max(ns.max_pos, -(-(P + 2 * n_fed + 8) // 1024) * 1024)
    src = F.PackSource(ns.pack, ns.tier)
    emb, embed = ple_lookup(src, ns), embed_rows(src)
    fw = fn_mtp.fusion_weights(fn_mtp.MtpSource())
    te = fn_mtp.te_table(src, fw, ns.tier)
    res = dict(mode="verify3-fed", item=ns.item, prompt_len=P, tf_steps=n_tf, fed=n_fed, tok_check=n_chk, trace=bool(ns.trace),
               te_check=fn_mtp.te_check(src, fw, te, ids[P - 8: P + 8]), checks=[], steps=[], ref=None)
    use_ref = bool(getattr(ns, "ref", False))
    print(f"verify3-fed: te_check {json.dumps(res['te_check'])}", flush=True)
    pc = time.perf_counter

    def ple_rows(before, t, dd):  # (the PLE e rows of t after `before`, then dd after t)
        e0, _ = emb.lookup(torch.tensor([[t]]), _ctx_of(before))
        e1, _ = emb.lookup(torch.tensor([[dd]]), _ctx_of(before + [t]))
        return torch.stack([e0[0, 0].float(), e1[0, 0].float()])

    with session(ns) as mesh:
        t0 = pc()
        V = getattr(ns, "vocab", F.VOCAB)
        d0_ = Dims(mesh.get_num_devices(), mesh.dram_grid_size().x, vocab=V)
        main_tok = ResidentModel.tok_tensor(mesh, d0_, 2, vectors=2)
        draft_tok = ResidentModel.tok_tensor(mesh, d0_, 2, vectors=5)
        te_q = fn_mtp.quarter_table(mesh, te)
        emb_q = fn_mtp.quarter_table(mesh, fn_mtp.embed_table(src))
        main, d, loaded = r5_model(mesh, ns, fake_routed=getattr(ns, "fake", False), verify=True, hc_dump=True, embed=te_q, tok=main_tok,
                                   feed_peer=draft_tok)
        mw = fn_mtp.mtp_weights(d)
        moe = None if getattr(ns, "fake", False) else fn_mtp.mtp_moe_device(mesh, mw["lay"])
        dd, dhead, hshare = fn_mtp.draft_head_args(src, d, getattr(ns, "draft_vocab", 0), main, loaded["w"]["head"])
        draft = fn_mtp.mtp_model(mesh, dd, mw, dhead, ns.max_pos, moe=moe, dump=True, fuse=True, embed=emb_q, tok=draft_tok,
                                 feed_peer=main_tok, feed_out=(main.out_t, 64), **hshare)
        ref = None
        if use_ref:  # (the reference draft: host-driven, its own caches; the fed draft's experts and LM head)
            ref = fn_mtp.mtp_model(mesh, dd, mw, dhead, ns.max_pos, moe=draft.moe if moe is None else moe, fuse=True,
                                   head_share=main if hshare else draft)
        res["build_s"] = round(pc() - t0, 1)
        print(f"verify3-fed: built in {res['build_s']} s", flush=True)
        reg_m = _tok_regions(main, {"x0": 0}, 4 if model_qsa_inplace() else 2)
        reg_d = _tok_regions(draft, {"h0": 0, "h1": 1, "h2": 2, "h3": 3, "E": 4}, 4 if model_qsa_inplace() else 2)
        tok_dev = lambda m: ttnn.to_torch(m.tok_t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))  # noqa: E731
        # ---- the prompt, teacher-forced (verify3 --fuse with the E rows from T_E)
        ring, slot, prev = 0, 0, None
        tf_acc = []
        for s_ in range(n_tf):
            p = 2 * s_
            main.write_ple(main.ple_host(ple_rows(ids[:p], ids[p], ids[p + 1])))
            main.step(main.token_state(torch.stack([embed(ids[p]), embed(ids[p + 1])]), [p, p + 1], ring=ring, slot=slot, prev=prev))
            ttnn.synchronize_device(mesh)
            a0, a1 = [int(v) for v in main.argmax()]
            h = main.hc_r()[-1].float().reshape(2, 4, -1)
            r0_in = torch.cat([h, te[[ids[p + 1], ids[p + 2]]].float()[:, None]], dim=1)
            draft.step(draft.token_state(torch.zeros(2, HIDDEN), [p, p + 1], ring=p, r0=r0_in))
            if ref is not None:
                ref.step(ref.token_state(torch.zeros(2, HIDDEN), [p, p + 1], ring=p, r0=r0_in))
            ttnn.synchronize_device(mesh)
            dd0, dd1 = [int(v) for v in draft.argmax()]
            tf_acc.append((p, a0, a1, dd0, dd1))
            if s_ == n_tf - 1 and P % 2 == 0:  # (the prompt's last token at P - 1 is the loop's first row 0: keep row 0 only)
                ring, prev = ring + 1, 0
            else:
                ring, slot, prev = ring + 2, slot ^ 1, 1
        res["tf_s"] = round(pc() - t0 - res["build_s"], 1)
        print(f"verify3-fed: prompt teacher-forced in {res['tf_s']} s ({n_tf} steps)", flush=True)
        # ---- the fed loop
        seq = list(ids[:P])
        p, t, dd = P - 1, ids[P - 1], ids[P - 1]
        main.write_ple(main.ple_host(ple_rows(seq[:-1], t, dd)))
        main_ts = main.token_state(torch.stack([embed(t), embed(dd)]), [p, p + 1], ring=ring, slot=slot, prev=prev,
                                   words={5: dd, 6: t, 10: 0})
        out_v = ttnn.get_device_tensors(main.out_t)[0]
        bad_rec = 0
        traced = False
        kept_h = {}  # (--ref / --save-h: position -> the fed main's h there, bf16 [4, 2560], at the step that kept it)
        fed_d = []  # (the fed drafts: (step, the position drafted, d', the step's accept))
        for k in range(n_fed):
            chk = k < n_chk
            a_ = pc()
            if traced:
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
            else:
                main.step(main_ts if k == 0 else None)
                if chk:  # (the draft's token state as the main model's hub and streamers wrote it)
                    ttnn.synchronize_device(mesh)
                    a0c, a1c = [int(v) for v in main.argmax()]
                    acc_c = int(a0c == dd)
                    hd = main.hc_r()[-1].float().reshape(2, 4, -1)
                    want = draft.token_words(torch.zeros(2, HIDDEN), [p, p + 1], ring=p, prev=0,
                                             words={5: acc_c, 6: a0c, 7: a1c, 8: ring, 9: slot, 10: 0},
                                             r0=torch.cat([hd, te[[a0c, a1c]].float()[:, None]], dim=1))
                    res["checks"].append(dict(k=k, model="draft", regions=_tok_compare(tok_dev(draft), want, reg_d,
                                                                                    ("h0", "h1", "h2", "h3"))))
                draft.step(None)
            rec = ttnn.to_torch(ttnn.from_device(out_v, blocking=True)).reshape(-1)[:32].tolist()
            b_ = pc()
            accept, a0, a1, pm = (int(v) for v in rec[:4])
            dn, tn, pn = (int(v) for v in rec[16:19])
            fed_d.append((k, pm + 1, dd, accept))
            seq += [dd, a1] if accept else [a0]
            ok = pm == p and accept == int(a0 == dd) and tn == seq[-1] and pn == p + 1 + accept
            bad_rec += int(not ok)
            if chk and not traced:  # (the main model's token state as the draft model's hub wrote it; the draft record against its argmax)
                ttnn.synchronize_device(mesh)
                dr = [int(v) for v in draft.argmax()]
                want = main.token_words(torch.stack([embed(tn), embed(dn)]), [pn, pn + 1], ring=ring + 1 + accept, slot=slot ^ accept,
                                        prev=accept, words={5: dn, 6: tn, 10: 0})
                res["checks"].append(dict(k=k, model="main", regions=_tok_compare(tok_dev(main), want, reg_m),
                                          draft_record=dn == dr[accept]))
                print(f"verify3-fed check {json.dumps(res['checks'][-2:])}", flush=True)
            ring, slot, prev = ring + 1 + accept, slot ^ accept, accept
            p, t, dd = pn, tn, dn
            e_ = ple_rows(seq[:-1], t, dd)
            c_ = pc()
            main.write_ple(main.ple_host(e_))
            res["steps"].append(dict(p=pm, accept=accept, a=[a0, a1], d=dn, ok=ok, ms=round((b_ - a_) * 1e3, 3),
                                     ple_ms=round((c_ - b_) * 1e3, 3), write_ms=round((pc() - c_) * 1e3, 3)))
            if use_ref or getattr(ns, "save_h", None):  # (after the timed part; the main's dump holds this step's R until the next)
                hk = main.hc_r()[-1].float().reshape(2, 4, -1).bfloat16()
                kept_h[pm] = hk[0]
                if accept:
                    kept_h[pm + 1] = hk[1]
            if k < 4 or k % 50 == 0:
                print(f"verify3-fed {json.dumps(res['steps'][-1])}", flush=True)
            if ns.trace and not traced and k + 1 >= n_chk:
                ttnn.synchronize_device(mesh)
                tid, ok_ = ttnn.begin_trace_capture(mesh, cq_id=0), False
                try:
                    ttnn.generic_op(main.ios[0], main.mesh_pds[0])
                    ttnn.generic_op(draft.ios[0], draft.mesh_pds[0])
                    ok_ = True
                finally:
                    ttnn.end_trace_capture(mesh, tid, cq_id=0)
                    if not ok_:
                        ttnn.release_trace(mesh, tid)
                ttnn.synchronize_device(mesh)
                guard = TraceL1Guard(mesh, "mtp", cb_top=max(main._cb_top, draft._cb_top))
                traced = True
            elif traced:
                guard.check()
        ttnn.synchronize_device(mesh)
        if traced:
            ttnn.release_trace(mesh, tid)
        if ref is not None:  # (the committed rows, teacher-forced in pairs from the loop's first position: the reference drafts)
            ref_d = {}
            j = P - 1
            while j + 1 in kept_h and j + 2 < len(seq):
                r0_in = torch.cat([torch.stack([kept_h[j], kept_h[j + 1]]).float(), te[[seq[j + 1], seq[j + 2]]].float()[:, None]], dim=1)
                ref.step(ref.token_state(torch.zeros(2, HIDDEN), [j, j + 1], ring=j, r0=r0_in))
                ttnn.synchronize_device(mesh)
                ref_d[j + 2], ref_d[j + 3] = [int(v) for v in ref.argmax()]
                j += 2
            cmp = [(k_, q, dk, ref_d[q], acc_k) for k_, q, dk, acc_k in fed_d[1:] if q in ref_d]
            prev = {k_: a_ for k_, _, _, a_ in fed_d}
            rate = lambda xs: (round(sum(xs) / len(xs), 4), len(xs)) if xs else None  # noqa: E731
            res["ref"] = dict(rows=len(ref_d), compared=len(cmp), equal=rate([x[2] == x[3] for x in cmp]),
                              equal_after_accept=rate([x[2] == x[3] for x in cmp if prev.get(x[0] - 1) == 1]),
                              equal_after_reject=rate([x[2] == x[3] for x in cmp if prev.get(x[0] - 1) == 0]),
                              first_difference=next(([x[0], x[1], x[2], x[3]] for x in cmp if x[2] != x[3]), None))
            print(f"verify3-fed ref {json.dumps(res['ref'])}", flush=True)
        if getattr(ns, "save_h", None):
            pos = sorted(kept_h)
            torch.save(dict(pos=pos, h=torch.stack([kept_h[q] for q in pos]) if pos else None), ns.save_h)
        del draft, main, ref
    gen = seq[P:]
    st = res["steps"]
    med = lambda xs: round(sorted(xs)[len(xs) // 2], 3) if xs else None  # noqa: E731
    run = st[n_chk:] or st
    agree = next((i for i, (a, b) in enumerate(zip(gen, ids[P:])) if a != b), min(len(gen), len(ids) - P))
    res.update(records_ok=len(st) - bad_rec, records_bad=bad_rec, fed_accept_rate=round(sum(x["accept"] for x in st) / len(st), 4) if st else None,
               tokens_per_step=round(len(gen) / len(st), 4) if st else None, generated=len(gen), agree_with_item=agree,
               step_ms=med([x["ms"] for x in run]), ple_ms=med([x["ple_ms"] for x in run]), write_ms=med([x["write_ms"] for x in run]),
               tokens=gen[:64], tf_draft_match=round(sum(c[3] == c[2] for c in tf_acc) / len(tf_acc), 4) if tf_acc else None)
    if res["step_ms"] and res["tokens_per_step"]:
        res["ms_per_token"] = round((res["step_ms"] + res["ple_ms"] + res["write_ms"]) / res["tokens_per_step"], 3)
    print(f"verify3-fed: {json.dumps({k: v for k, v in res.items() if k not in ('steps', 'checks', 'tokens')})}", flush=True)
    return res


def fed_sequence(fed: dict, ids: list) -> list:
    """the token stream a verify3 --fed run committed (its result's steps: step k commits d_k, a1 when accepted, else a0; d_0 the placeholder
    = the prompt's last token, d_k the previous step's draft) after the item's prompt"""
    P = fed["prompt_len"]
    seq, d = list(ids[:P]), ids[P - 1]
    for s_ in fed["steps"]:
        seq += [d, s_["a"][1]] if s_["accept"] else [s_["a"][0]]
        d = s_["d"]
    return seq


def aiclk_mhz():
    """the chips' AICLK (sysfs tt_aiclk, MHz; tt/tools/thermal_log.py's source), median; None if unreadable"""
    import statistics
    vals = []
    for p in sorted(Path("/sys/class/tenstorrent").glob("tenstorrent!*")):
        try:
            vals.append(float((p / "tt_aiclk").read_text().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    return statistics.median(vals) if vals else None


def draft_timeline(draft, tick_us: float) -> dict:
    """(R7.2 (3)) the fused draft model's last step from its hub's marks (mlp_hub.cpp: per round word 4 its multicast, 5 done; round 0
    word 6 the hub's start, kHcFuseRounds): per round the multicast after the previous one's (round 0: after the start), the four fusion
    rounds together (start to round 3's multicast) and the hub's span (start to the last round done; the LM head's argmax and the feed
    follow it). Medians over chips."""
    import ttnn
    hub = (ttnn.to_torch(draft.hub_ts_t, mesh_composer=ttnn.ConcatMeshToTensor(draft.mesh, dim=0)).to(torch.int64) & 0xFFFFFFFF)
    hub = hub.reshape(draft.d.n, -1, 8)
    n, R = hub.shape[0], hub.shape[1]
    med = lambda v: round(sorted(v)[len(v) // 2], 3) if v else None  # noqa: E731
    dt = lambda a, b: float((int(a) - int(b)) % 2**32) * tick_us  # noqa: E731
    rounds = [med([dt(hub[c, r, 4], hub[c, r - 1, 4] if r else hub[c, 0, 6]) for c in range(n)]) for r in range(R)]
    return dict(round_us=rounds, fusion_us=med([dt(hub[c, 3, 4], hub[c, 0, 6]) for c in range(n)]),
                layer_us=med([dt(hub[c, R - 3, 4], hub[c, 3, 4]) for c in range(n)]),
                final_mixer_us=med([dt(hub[c, R - 1, 4], hub[c, R - 3, 4]) for c in range(n)]),
                hub_span_us=med([dt(hub[c, R - 1, 5], hub[c, 0, 6]) for c in range(n)]), rounds=R)


def tpot_mtp(ns) -> dict:
    """P1 R7.2 (3) (tpot --mtp): the traced K = 1 step of the hub-fed MTP pair (verify3_fed's two models) from a seeded --start-pos P0
    (r5_state; the draft's QSA caches seeded alike, seeded_state). Per step: the pair's trace replayed (the main model's 2-row verify step,
    then the draft step), the 128 B readback of the two records, the host's PLE e rows for the next rows (n-gram contexts of the committed
    tokens) and their write — the loop's period. The last --split-steps replay the main and the draft as two traces with a synchronize
    after each (their device times; the period's median leaves them out). The tokens are the device's own on a seeded (random) history:
    their acceptance is not the model's, so ms per accepted token is the period over 1 + --alpha (verify3 --fed's rate), and also given at
    the run's own rate. --timeline: the last step's stages — the main model's (step_timeline over its device time) and the draft's
    (draft_timeline: its hub's rounds, the fusion's four); ticks also as AICLK cycles (the tt-metal profiler's unit,
    profiler_state_manager.cpp:33-40; sysfs tt_aiclk at the end)."""
    import ttnn
    import flashnext as F
    import fn_mtp
    from qwen36_resident.model import Dims, ResidentModel, TraceL1Guard
    items = {json.loads(l)["name"]: json.loads(l)["ids"] for l in open(REF_AB / "items.jsonl")}
    meta = json.loads((REF_AB / "meta.json").read_text())
    ids, plen = items[ns.item], meta[ns.item]["prompt_len"]
    P0 = ns.start_pos or 0
    assert P0 > 0, "tpot --mtp: from a seeded --start-pos P0"
    n_gen, n_split = int(ns.gen), min(ns.split_steps, ns.gen)
    ns.max_pos = max(ns.max_pos, -(-(P0 + 2 * (n_gen + 2) + 8) // 1024) * 1024)
    src = F.PackSource(ns.pack, ns.tier)
    emb, embed = ple_lookup(src, ns), embed_rows(src)
    fw = fn_mtp.fusion_weights(fn_mtp.MtpSource())
    te = fn_mtp.te_table(src, fw, ns.tier)
    alpha = float(ns.alpha)
    res = dict(mode="tpot-mtp", item=ns.item, start_pos=P0, gen=n_gen, split_steps=n_split, max_pos=ns.max_pos, alpha=alpha,
               qsa_debug=os.environ.get("RESIDENT_QSA_DEBUG"), ple_host=ns.ple_host, rows=[])
    pc = time.perf_counter
    med = lambda v: round(sorted(v)[len(v) // 2], 3) if v else None  # noqa: E731

    def ple_rows(before, t, dd):
        e0, _ = emb.lookup(torch.tensor([[t]]), _ctx_of(before))
        e1, _ = emb.lookup(torch.tensor([[dd]]), _ctx_of(before + [t]))
        return torch.stack([e0[0, 0].float(), e1[0, 0].float()])

    def capture(models):
        tid, ok_ = ttnn.begin_trace_capture(mesh, cq_id=0), False
        try:
            for m in models:
                ttnn.generic_op(m.ios[0], m.mesh_pds[0])
            ok_ = True
        finally:
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            if not ok_:
                ttnn.release_trace(mesh, tid)
        return tid

    with session(ns) as mesh:
        t0 = pc()
        V = getattr(ns, "vocab", F.VOCAB)
        d0_ = Dims(mesh.get_num_devices(), mesh.dram_grid_size().x, vocab=V)
        main_tok = ResidentModel.tok_tensor(mesh, d0_, 2, vectors=2)
        draft_tok = ResidentModel.tok_tensor(mesh, d0_, 2, vectors=5)
        te_q = fn_mtp.quarter_table(mesh, te)
        emb_q = fn_mtp.quarter_table(mesh, fn_mtp.embed_table(src))
        main, d, loaded = r5_model(mesh, ns, fake_routed=getattr(ns, "fake", False), verify=True, embed=te_q, tok=main_tok,
                                   feed_peer=draft_tok)
        mw = fn_mtp.mtp_weights(d)
        moe = None if getattr(ns, "fake", False) else fn_mtp.mtp_moe_device(mesh, mw["lay"])
        dd, dhead, hshare = fn_mtp.draft_head_args(src, d, getattr(ns, "draft_vocab", 0), main, loaded["w"]["head"])
        draft = fn_mtp.mtp_model(mesh, dd, mw, dhead, ns.max_pos, moe=moe, timeline=ns.timeline, fuse=True,
                                 st=seeded_state(dd, 0, 1, P0, ns.max_pos), embed=emb_q, tok=draft_tok, feed_peer=main_tok,
                                 feed_out=(main.out_t, 64), **hshare)
        res["seconds"] = dict(loaded["seconds"], total_build=round(pc() - t0, 1))
        print(f"tpot-mtp: built in {res['seconds']}", flush=True)
        out_v = ttnn.get_device_tensors(main.out_t)[0]
        seq = list(ids[:plen])  # (the PLE contexts' nominal history: the item's prompt, then the committed tokens)
        p, t, dd = P0, ids[plen - 1], ids[plen - 1]
        ring, slot, prev = 0, 0, None
        main.write_ple(main.ple_host(ple_rows(seq[:-1], t, dd)))
        a = pc()
        main.step(main.token_state(torch.stack([embed(t), embed(dd)]), [p, p + 1], ring=ring, slot=slot, prev=prev, words={5: dd, 6: t, 10: 0}))
        draft.step(None)
        rec = ttnn.to_torch(ttnn.from_device(out_v, blocking=True)).reshape(-1)[:32].tolist()
        res["first_step_ms"] = round((pc() - a) * 1e3, 2)

        def commit(rec):
            nonlocal p, t, dd
            accept, a0, a1 = (int(v) for v in rec[:3])
            dn, tn, pn = (int(v) for v in rec[16:19])
            seq.extend([dd, a1] if accept else [a0])
            ok = tn == seq[-1] and pn == p + 1 + accept
            p, t, dd = pn, tn, dn
            return accept, ok

        commit(rec)
        main.write_ple(main.ple_host(ple_rows(seq[:-1], t, dd)))
        ttnn.synchronize_device(mesh)
        tid_pair, tid_m, tid_d = capture([main, draft]), capture([main]), capture([draft])
        ttnn.synchronize_device(mesh)
        guard = TraceL1Guard(mesh, "mtp", cb_top=max(main._cb_top, draft._cb_top))
        bad = 0
        try:
            for j in range(n_gen):
                split = j >= n_gen - n_split
                guard.check()
                a = pc()
                row = dict(p=p, split=split)
                if split:  # (the main and the draft apart, each synchronized: their device times)
                    ttnn.execute_trace(mesh, tid_m, cq_id=0, blocking=False)
                    ttnn.synchronize_device(mesh)
                    b0 = pc()
                    ttnn.execute_trace(mesh, tid_d, cq_id=0, blocking=False)
                    ttnn.synchronize_device(mesh)
                    row.update(main_ms=(b0 - a) * 1e3, draft_ms=(pc() - b0) * 1e3)
                else:
                    ttnn.execute_trace(mesh, tid_pair, cq_id=0, blocking=False)
                rec = ttnn.to_torch(ttnn.from_device(out_v, blocking=True)).reshape(-1)[:32].tolist()
                b = pc()
                accept, ok = commit(rec)
                bad += int(not ok)
                e_ = ple_rows(seq[:-1], t, dd)
                c = pc()
                main.write_ple(main.ple_host(e_))
                e = pc()
                row.update(accept=accept, ok=ok, launch_readback=(b - a) * 1e3, ple=(c - b) * 1e3, write=(e - c) * 1e3, period=(e - a) * 1e3)
                res["rows"].append(row)
                if j < 4 or j % 64 == 0:
                    print(f"tpot-mtp {json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})}", flush=True)
        finally:
            ttnn.synchronize_device(mesh)
            for tid in (tid_pair, tid_m, tid_d):
                ttnn.release_trace(mesh, tid)
        rows = res["rows"]
        timed, sp = [r for r in rows if not r["split"]], [r for r in rows if r["split"]]
        main_ms, draft_ms = med([r["main_ms"] for r in sp]), med([r["draft_ms"] for r in sp])
        res.update(records_bad=bad, period_ms=med([r["period"] for r in timed]), launch_readback_ms=med([r["launch_readback"] for r in timed]),
                   host_ple_ms=med([r["ple"] for r in timed]), host_write_ms=med([r["write"] for r in timed]),
                   main_device_ms=main_ms, draft_device_ms=draft_ms, run_accept_rate=round(sum(r["accept"] for r in rows) / len(rows), 4))
        if res["period_ms"]:
            res["ms_per_token_alpha"] = round(res["period_ms"] / (1 + alpha), 3)
            res["ms_per_token_run"] = round(res["period_ms"] / (1 + res["run_accept_rate"]), 3)
            res["tok_s_alpha"] = round(1e3 / res["ms_per_token_alpha"], 1)
        if ns.timeline and main_ms:
            # (the last replay was the draft trace alone: both models' timelines hold the last split step's)
            res["timeline_main"] = step_timeline(main, main.layers, main_ms)
            tick = res["timeline_main"].get("tick_us")
            mhz = aiclk_mhz()
            res["aiclk_mhz"] = mhz
            res["timeline_draft"] = draft_timeline(draft, tick if tick else 1.0 / mhz)
            if mhz:
                res["timeline_draft_aiclk"] = draft_timeline(draft, 1.0 / mhz)
        del draft, main
    print(f"tpot-mtp: {json.dumps({k: v for k, v in res.items() if k != 'rows'})}", flush=True)
    return res


def model_qsa_inplace() -> bool:
    import qwen36_resident.model as model_mod
    return bool(model_mod.QSA_INPLACE)


def demo_rows(ns) -> dict:
    """R4 note 2: the cache rows the resident's QSA layer writes against the ones the demo's own decode wrote for the same inputs
    (qsa_demo_rows.py's file, --demo-rows; its inputs unit-rms). Per saved position P: the same history (the oracle's prefill of
    x_0 .. x_P-1, seeded into the resident's caches as qsa_demo_rows seeded the demo's), then one resident step of x_P through
    the identity mixers with the GDN outputs and the MLPs zero, so the QSA layer (checkpoint layer 3) reads x_in = x_P / rms = x_P.
    Per chip: the new [V | K] row P, ring row P % 4 and compressed row P / 4 against the demo's (rel, max abs), and K / V against
    the oracle's."""
    import ttnn
    import fn_qsa as Q
    import flashnext as F
    import qwen36_resident.model as model_mod
    from qsa_demo_rows import demo_inputs
    assert model_mod.QSA_INPLACE, "demo-rows: RESIDENT_QSA_INPLACE=1"
    data = torch.load(ns.demo_rows, weights_only=False)
    assert data.get("inputs") == "unit-rms", "demo-rows: a qsa_demo_rows file with unit-rms inputs (regenerate it)"
    C, L = data["context"], data["layer"]
    src = F.PackSource(ns.pack, ns.tier)
    w = Q.qsa_weights(src, L)
    orc = Q.oracle(w, L)
    sub = copy.copy(ns)
    sub.preset, sub.qsa, sub.ple, sub.lm_head, sub.max_pos, sub.start_pos = "identity", True, False, 0, C, 0
    inp = d1_inputs(sub)
    inp.lays = [zero_moe_layer() for _ in inp.lays]
    rows = []
    with session(ns) as mesh:
        model, d, wm, st0, _ = d1_model(mesh, sub, inp, zero_gdn_out=True)
        for r in data["rows"]:
            P = r["P"]
            xs = demo_inputs(r["seed"], P)
            ost = Q.oracle_run(orc, xs[:P])[1] if P else None
            cache = Q.Cache.from_oracle(ost, w, C) if ost is not None else Q.Cache(C)
            st = copy.deepcopy(st0)
            st.pos = P
            for chip in range(d.n):
                st.K[0][chip][:P] = cache.kv[chip // 2, :P, Q.HD:].float()
                st.V[0][chip][:P] = cache.kv[chip // 2, :P, :Q.HD].float()
                st.ring[0][chip][: Q.RATIO] = cache.ring.float()
                st.comp[0][chip][: cache.comp.shape[0]] = cache.comp.float()
            model.load_state(st)
            from qwen36_resident.common import HIDDEN
            x0 = torch.zeros(HIDDEN)
            x0[: Q.H] = Q.bf16(xs[P]).float()
            model.step(model.token_state(x0, P))
            ttnn.synchronize_device(mesh)
            kv = model.qsa_kv_rows()[:, 0, P]
            ring, comp = (t[:, 0] for t in model.qsa_index_rows())
            cmp = lambda a, b: dict(rel=_rel(a, b.float()), max_abs=float((a - b.float()).abs().max()))  # noqa: E731
            row = dict(P=P, k_vs_demo=cmp(kv[:, Q.HD:], r["demo_kv_row"][:, Q.HD:]),
                       v_vs_demo=cmp(kv[:, :Q.HD], r["demo_kv_row"][:, :Q.HD]),
                       ring_vs_demo=cmp(ring[:, P % Q.RATIO], r["demo_ring_row"]),
                       comp_vs_demo=cmp(comp[:, P // Q.RATIO], r["demo_comp_row"]),
                       k_vs_oracle=cmp(kv[:, Q.HD:], torch.stack([r["oracle_k"][c // 2] for c in range(d.n)])),
                       v_vs_oracle=cmp(kv[:, :Q.HD], torch.stack([r["oracle_v"][c // 2] for c in range(d.n)])),
                       demo_k_vs_oracle=cmp(r["demo_kv_row"][:, Q.HD:].float(),
                                            torch.stack([r["oracle_k"][c // 2] for c in range(d.n)])))
            rows.append(row)
            print(f"demo-rows {json.dumps(row)}", flush=True)
        del model
    return dict(mode="demo-rows", file=str(ns.demo_rows), context=C, layer=L, rows=rows)


def round_medians_by_type(hub, layers: int, tick_us: float, interval: int = 4, ple: bool = False) -> dict:
    """hc_timeline's round medians (multicast to multicast, hub mark 4) over the QSA layers and the GDN layers apart (layers 1..; hub
    [chips, rounds, 8] wall-clock words): {"qsa": {round_<name>_us}, "gdn": {...}, "layers": {"qsa": n, "gdn": n}}"""
    med = lambda v: round(sorted(v)[len(v) // 2], 3) if v else None  # noqa: E731
    out, count = {}, {}
    for kind in ("qsa", "gdn"):
        ls = [l for l in range(1, layers) if (l % interval == interval - 1) == (kind == "qsa")]
        count[kind] = len(ls)
        out[kind] = {f"round_{name}_us": med([float((int(hub[c, hc_r0(l, ple) + k, 4]) - int(hub[c, hc_r0(l, ple) + k - 1, 4])) % 2**32) * tick_us
                                              for c in range(hub.shape[0]) for l in ls])
                     for k, name in enumerate(ROUND_NAMES)}
    out["layers"] = count
    return out


def hc_timeline(model, layers: int, tick_us: float, ple: bool = False) -> dict:
    """Medians over layers 1.. (and chips): the hub's round times by kind (multicast to multicast, hub mark 4), the streamers' GR reads
    (compute marks 0 -> 1: the mixer's, 5 -> 6 on the MoE cores: the MLP's)."""
    import ttnn
    comp = ttnn.ConcatMeshToTensor(model.mesh, dim=0)
    hub = (ttnn.to_torch(model.hub_ts_t, mesh_composer=comp).to(torch.int64) & 0xFFFFFFFF).reshape(model.d.n, -1, 8)
    ts = (ttnn.to_torch(model.ts_t, mesh_composer=comp).to(torch.int64) & 0xFFFFFFFF)
    med = lambda v: round(sorted(v)[len(v) // 2], 3) if v else None  # noqa: E731
    out = {}
    for k, name in enumerate(ROUND_NAMES):
        v = [float((hub[c, hc_r0(l, ple) + k, 4] - hub[c, hc_r0(l, ple) + k - 1, 4]) % 2**32) * tick_us
             for c in range(model.d.n) for l in range(1, layers)]
        out[f"round_{name}_us"] = med(v)
    # (P1 R7: the same per layer type — the QSA layers (l % interval == interval - 1) and the GDN layers apart: their mixers differ)
    out["by_type"] = round_medians_by_type(hub, layers, tick_us, getattr(model, "interval", 4), ple)
    if ple:  # (D3: the PLE's round, multicast to multicast)
        out["round_ple_us"] = med([float((hub[c, 6, 4] - hub[c, 5, 4]) % 2**32) * tick_us for c in range(model.d.n)])
    S = model.S
    mix, mlp = [], []
    for c in range(model.d.n):
        for i in range(S):
            t = ts[c * S + i].reshape(layers, 32)
            mix += [float((t[l, 17] - t[l, 16]) % 2**32) * tick_us for l in range(1, layers)]
            if i % 4 == 0:
                mlp += [float((t[l, 22] - t[l, 21]) % 2**32) * tick_us for l in range(1, layers)]
    out["compute_gr_read_mixer_us"], out["compute_gr_read_mlp_us"] = med(mix), med(mlp)
    # (the mixer GR read's HC words 26..31, streamer_compute.cpp hc_mark: write done, DJ pages done, DJ round in, a known, L done, x_in
    # done; the shared-expert build only: the router uses them): per step, medians over layers 1.. and the streamers that have the step.
    # At NR > 1 the up post-op is one acquire, as at NR = 1 (hc_post_rows, P1 R7 (b)): G_xin_us is the G matmuls, the W terms and x_in
    names = ("write_us", "dj_units_us", "dj_round_wait_us", "r_diag_J_us", "D_L_us", "G_xin_us")
    seg = {k: [] for k in names}
    for c in range(model.d.n):
        for i in range(S):
            t = ts[c * S + i].reshape(layers, 32)
            for l in range(1, layers):
                w = [int(t[l, 16])] + [int(t[l, 26 + k]) for k in range(6)]
                for k, name in enumerate(names):
                    if w[k] and w[k + 1] and (k < 4 or i >= 12):
                        dt = (w[k + 1] - w[k]) % 2**32
                        if dt < 2**31:
                            seg[name].append(dt * tick_us)
    out["hc_steps"] = {k: med(v) for k, v in seg.items()}
    # the hub's phases per round kind (mlp_hub.cpp marks: 0 every local partial in, 1 fabric sends issued, 2 the peers' slots in, 3 x
    # summed, 4 x multicast): local = previous multicast -> 0 (the streamers' work and sends), then send, peers, sum, multicast
    phases = ("local_us", "send_us", "peers_us", "sum_us", "mcast_us")
    for k, name in enumerate(ROUND_NAMES):
        segs = {p: [] for p in phases}
        for c in range(model.d.n):
            for l in range(1, layers):
                s_ = hc_r0(l, ple) + k
                w = [int(hub[c, s_ - 1, 4])] + [int(hub[c, s_, m]) for m in range(5)]
                for m, p in enumerate(phases):
                    dt = (w[m + 1] - w[m]) % 2**32
                    if dt < 2**31:
                        segs[p].append(dt * tick_us)
        out[f"hub_{name}"] = {p: med(v) for p, v in segs.items()}
    out["hc_steps_note"] = "write_us counts from compute mark (l, 0): it includes the wait for the y round"
    # (R4.3d, mlp_hub.cpp qsa_phase — the chip-split selection's exchange, QSA layers 1.. only, when it ran: words 6, 7 of the layer's
    # x_in round, then 6, 7 of its y round = the leader's round-1 entry in, rounds 1, 2, 3 relayed back to the leader): scores = x_in
    # multicast -> the leader's first entry (q, the scores, round 1's histograms); round1 its exchange; round2 B1's broadcast, the slots'
    # second histograms and that exchange; round3 the chip lists' exchange)
    qx = {p: [] for p in ("scores_us", "round1_us", "round2_us", "round3_us")}
    for c in range(model.d.n):
        for l in range(1, layers):
            if (l + 1) % model.interval:
                continue
            r1 = hc_r0(l, ple) + 1
            w = [int(hub[c, r1, 4]), int(hub[c, r1, 6]), int(hub[c, r1, 7]), int(hub[c, r1 + 1, 6]), int(hub[c, r1 + 1, 7])]
            if not all(w[1:]):
                continue
            for m, p in enumerate(qx):
                dt = (w[m + 1] - w[m]) % 2**32
                if dt < 2**31:
                    qx[p].append(dt * tick_us)
    if any(qx.values()):
        out["hub_qsa_xchg"] = {p: med(v) for p, v in qx.items()}
    return out


def _rand_gr_w(seed):
    g = torch.Generator().manual_seed(seed)
    return {"norm": 0.1 * torch.randn(4 * 2560, generator=g), "down": 0.02 * torch.randn(320, 4 * 2560, generator=g),
            "up": 0.05 * torch.randn(4 * 2560, 320, generator=g), "inject": 0.02 * torch.randn(4, 4 * 2560, generator=g)}


def timing_model(mesh, ns, hc_on: bool, kind: str = "shared", lm: int = 0, ple: bool = False, verify: int = 0):
    """r3_check timing's skeleton (random weights): kind "shared" (fixed records, the bf8 shared expert; r3_check timing --shared),
    "router" (r3_check timing --router: the pack layers' router on device, routed experts zero) or "r1" (R1's padded SwiGLU, no MoE);
    with random GRs if hc_on: (model, xs, ref)."""
    import fn_hc
    import fn_moe as M
    from r3_check import fixed_routes, moe_inputs, router_inputs, x_seq
    from qwen36_resident.common import HIDDEN
    from qwen36_resident.model import Dims, ResidentModel, State, random_weights
    layers, interval = ns.n_layers, 4
    grs = [fn_hc.gr_device(_rand_gr_w(100 + k)) for k in range(ns.gr_copies)] if hc_on else None
    d = Dims(mesh.get_num_devices(), mesh.dram_grid_size().x, vocab=lm)
    gc, ac, mc = 3, 2, 4
    if verify:  # (R7.1(a): a verify of `verify` rows keeps one state per layer: one GDN copy a GDN layer, one KV cache an attention layer)
        ac = layers // interval
        gc = layers - ac
    w = random_weights(d, gc, ac, mc)
    xs = x_seq(4, HIDDEN)
    # (R4.3: --start-pos / --max-pos — past 4,096 positions no host KV images: the device caches start zeroed)
    P0, maxp = getattr(ns, "start_pos", 0) or 37, getattr(ns, "max_pos", 256)
    st = State(d, gc, ac, P0, maxp, seed=11, kv=maxp <= 4096)
    import qwen36_resident.model as model_mod
    if model_mod.QSA_INPLACE and st.ring is None:
        # (R4.3: random compressed keys for the complete blocks — the scores and the selection see spread values, every chip alike)
        g = torch.Generator().manual_seed(12)
        comp = torch.zeros(maxp // 4 + 32, model_mod.QID)
        comp[: P0 // 4] = model_mod.bf16(torch.randn(P0 // 4, model_mod.QID, generator=g))
        st.ring = [[torch.zeros(32, model_mod.QID) for _ in range(d.n)] for _ in range(ac)]
        st.comp = [[comp for _ in range(d.n)] for _ in range(ac)]
    ref = st if maxp > 4096 else copy.deepcopy(st)
    if kind == "r1":
        moe = None
    elif kind == "router":
        pm = M.PackMoe(ns.pack, ns.tier)
        moe = router_inputs(mesh, [pm.layer(int(L)) for L in ns.pack_layers.split(",")], M.live_ring_order(mesh), None)
        w = dict(w, mlp=[])
    else:
        # (P1 R7 probe, --loads: the experts per chip of every layer's fixed record, e.g. 3,3,2,2 — rotated a chip per layer; default the
        # rotating mix of r3_check.fixed_routes, busiest chip ~4)
        routes = fixed_routes(layers, ns.E, seed=4, loads=parse_loads(getattr(ns, "loads", None), layers))
        _, moe = moe_inputs(mesh, ns.copies, ns.E, routes, shared=True)
        w = dict(w, mlp=[])
    hc = dict(grs=grs, final=dict(fn_hc.gr_device(_rand_gr_w(99)), inject=False), ple=rand_ple() if ple else None) if hc_on else None
    model = ResidentModel(mesh, d, w, st, layers, interval, moe=moe, timeline=ns.timeline, hc=hc, lm_head=bool(lm),
                          verify=verify or False)
    return model, xs, ref


def parse_loads(spec, layers: int):
    """--loads "a,b,c,d": every layer's experts per chip (at most 10 in all), the pattern rotated by one chip a layer (each chip as
    often the busiest); None / "": fixed_routes' default mix. P1 MoE-balance probe: "slice:n" — every chip n record entries (n <= 10, the
    column-split layout's quarters of the step's experts: 10 a row), run with RESIDENT_MOE_SLICE=1 (streamer_common.hpp kMoeSlice)"""
    if not spec:
        return None
    if spec.startswith("slice:"):
        n = int(spec.split(":", 1)[1])
        assert 0 <= n <= 10, f"--loads slice:n, n <= 10 (a chip's record): {spec}"
        return [[n] * 4 for _ in range(layers)]
    pat = [int(v) for v in spec.split(",")]
    assert len(pat) == 4 and sum(pat) <= 10 and min(pat) >= 0, f"--loads: 4 counts, at most 10 in all: {spec}"
    return [pat[l % 4:] + pat[:l % 4] for l in range(layers)]


def timing(ns) -> dict:
    """r3_check timing --shared's skeleton with the hyper-connections (random GRs), or without (--no-hc). P1 R7 probes: --rows 2 times
    the 2-row verify step (R1's MLP, --mlp r1: no routing, so the HC marks of hc_timeline are compiled; streamer_compute.cpp hc_mark);
    --loads fixes the experts per chip of the MoE skeleton (the balanced-MoE measurement: every chip's routed bytes alike)."""
    from r3_check import time_model
    layers = ns.n_layers
    rows = getattr(ns, "rows", 1)
    kind = "router" if ns.router else getattr(ns, "mlp", "shared")
    assert rows == 1 or kind == "r1", "timing --rows 2: with --mlp r1 (the MoE skeleton's fixed records are 1-row)"
    res = dict(mode="timing", layers=layers, hc=not ns.no_hc, gr_copies=ns.gr_copies, router=ns.router, ple=ns.ple, lm_head=ns.lm_head,
               rows=rows, mlp=kind, loads=getattr(ns, "loads", None))
    with session(ns) as mesh:
        model, xs, ref = timing_model(mesh, ns, not ns.no_hc, kind, lm=ns.lm_head, ple=ns.ple, verify=2 if rows == 2 else 0)
        # (2 rows: the verify step's rows [x, x'] at [p, p + 1], every step from the committed state)
        token = (lambda x: model.token_state(torch.stack([x.reshape(-1), x.reshape(-1).flip(0)]), [ref.pos, ref.pos + 1], ring=0, slot=0)) \
            if rows == 2 else None
        out = time_model(mesh, model, xs, ref, layers, ns, token=token)
        if ns.timeline and "timeline" not in out:  # (no MoE, --mlp r1: the ticks from the readers' span of the last step, as moe_timeline)
            from r3_check import moe_timeline
            import ttnn
            model.step(token(xs[0]) if token is not None else model.token_state(xs[0], ref.pos))
            ttnn.synchronize_device(mesh)
            out["timeline"] = dict(tick_us=moe_timeline(model, layers, out["step_ms"])["tick_us"])
        res.update(out)
        if ns.timeline and not ns.no_hc:
            res["hc_timeline"] = hc_timeline(model, layers, out["timeline"]["tick_us"], ple=ns.ple)
            print(f"hc timeline (medians): {json.dumps(res['hc_timeline'])}", flush=True)
        if ns.timeline and model.qsa_timeline() is not None:
            res["qsa_timeline"] = qsa_timeline(model, out["timeline"]["tick_us"])
            print(f"qsa timeline (medians, us): {json.dumps(res['qsa_timeline'])}", flush=True)
        if model.qsa_cs_status() is not None:  # (the R4.3d hang probe: the run's first failed exchange wait, if any)
            res["qsa_cs_status"] = model.qsa_cs_status()
            print(f"qsa_cs_status {json.dumps(res['qsa_cs_status'])}", flush=True)
        print(f"{'no hc' if ns.no_hc else 'hc'}: traced step {out['step_ms']:.3f} ms ({layers} layers)", flush=True)
        del model
    return res


def qsa_timeline(model, tick_us: float) -> dict:
    """R4.2a / b: the attention workers' per-layer words (kernels/attn_common.hpp kTsW) as medians over chips and layers 1.., in us after
    q's arrival ([1]): the compressed rows read ([4], chunk workers with rows), the scores written ([5]), the selection done ([6]), the
    list in (R4.3f: [8]), the first listed KV tile pushed ([9]), the last ([7], a chunk worker's reader), the row max sent ([10], the
    writer), the global row max in ([2]), the partial sent ([3]) — per kind: the chunk workers, the last chunk worker, the tail. Marks a
    core did not write (0) and spans that belong to another layer (negative) are left out. P1 R7 (c), with RESIDENT_QSA_SEL_TS=1: the
    selection's rounds — B1 in ([11]), the slot's round-2 counts sent ([12]), its bins' totals sent ([14], R7 (c)), T in ([13]); else
    None."""
    import statistics
    ts = model.qsa_timeline().long()  # [n, WORKERS, layers, 8]
    n, W, L = ts.shape[:3]
    out = {}
    for name, sel in (("chunk", list(range(W - 1))), ("chunk_last", [W - 2]), ("tail", [W - 1])):
        row = {}
        for key, a in dict(comp_read=4, scores=5, b1_in=11, r2_sent=12, sums_sent=14, t_in=13, selection=6, list=8, kv_first=9,
                           kv_read=7, m_sent=10, row_max=2, partial=3).items():
            v = []
            for c in range(n):
                for w in sel:
                    for l in range(1, L):
                        t0, t1 = int(ts[c, w, l, 1]), int(ts[c, w, l, a])
                        dt = ((t1 - t0 + 2**31) % 2**32) - 2**31
                        if t1 and dt >= 0:
                            v.append(dt * tick_us)
            row[key] = round(statistics.median(v), 2) if v else None
        out[name] = row
    return out


def host_build(ns) -> dict:
    """CPU: ResidentModel's whole host-side build (every tensor placement, CB / kernel descriptor, runtime arg) on fake_mesh's mesh for
    the device modes' configs, with and without hc; no chip is opened. Per config: the CB extent of the busiest core (cb_extent), the
    weight ring, and the streamers' runtime-arg counts against the kernels' HC arg positions."""
    import fake_mesh
    from qwen36_resident.model import HIDDEN
    out = []
    for name in ns.configs.split(","):
        t0 = time.time()
        row = dict(config=name)
        try:
            with fake_mesh.fake_ttnn(ns.grid_x) as mesh:
                if name == "r5":  # (R5.0: the whole model, real pack weights, routed experts zeroed on device)
                    sub = copy.copy(ns)
                    model = r5_model(mesh, sub, fake_routed=True)[0]
                elif name[:2] in ("d1", "d2", "d3"):
                    sub = copy.copy(ns)
                    sub.preset = "identity" if name.endswith("identity") else "real"
                    sub.lm_head = 8192 if name[:2] in ("d2", "d3") else 0
                    sub.ple = name.startswith("d3")
                    sub.qsa = "qsa" in name.split("-")  # (R4.1: e.g. d3-real-qsa)
                    model = d1_model(mesh, sub, d1_inputs(sub))[0]
                else:  # (timing-{hc,nohc}-N: the shared skeleton; router-{hc,nohc}-N; r1-{hc,nohc}-N)
                    sub = copy.copy(ns)
                    parts = name.split("-")
                    nums = [p for p in parts[2:] if p.isdigit()]
                    sub.n_layers = int(nums[-1]) if nums else ns.n_layers
                    kind = {"timing": "shared", "router": "router", "r1": "r1"}[parts[0]]
                    # (lm: the LM head over 8,192 vocab rows; lmV: over V rows, e.g. lm248320 the full vocab — R5.0)
                    lmv = [int(p[2:]) for p in parts if p.startswith("lm") and p[2:].isdigit()]
                    lm = lmv[0] if lmv else (8192 if "lm" in parts else 0)
                    # (R7.1(a): "v2", a verify of 2 rows: e.g. r1-hc-ple-lm-4-v2, RESIDENT_QSA_INPLACE=0)
                    vr = [int(p[1:]) for p in parts if p[:1] == "v" and p[1:].isdigit()]
                    model = timing_model(mesh, sub, parts[1] == "hc", kind, lm=lm, ple="ple" in parts, verify=vr[0] if vr else 0)[0]
                low = min(model.l1_addrs)
                row.update(cb_top=model._cb_top, ring_bytes=model.ring_bytes, hc=model.hc is not None, hidden=HIDDEN,
                           l1_buffers_low=low, l1_slack_est=low - (fake_mesh.L1_BASE + model._cb_top))
                row.update(_streamer_args(model, mesh))
                row["ok"] = True
                del model
        except Exception as e:  # noqa: BLE001  (report every config)
            import traceback
            row.update(ok=False, error=f"{type(e).__name__}: {e}", where=traceback.format_exc().strip().splitlines()[-3:])
        row["seconds"] = round(time.time() - t0, 1)
        out.append(row)
        print(f"host-build {json.dumps(row)}", flush=True)
    return dict(mode="host-build", rows=out)


def _streamer_args(model, mesh) -> dict:
    """The streamer kernels' runtime-arg counts (the program's kernels 0, 1, 2: reader, writer, compute) over the streamer cores of
    chip 0's program, and under hc whether the kernels' HC arg positions hold the HC args (streamer_reader.cpp hc_args = 35 + the MoE
    args, compute 8 + the MoE args: their unit counts and up tiles must agree)."""
    from qwen36_resident.common import streamer_cores
    pd = model.mesh_pds[0].programs[0]
    cores = [c for grp in streamer_cores(mesh)[0] for c in grp]
    out = {}
    for k, name in enumerate(("reader", "writer", "compute")):
        rt = pd.kernels[k].runtime_args
        out[f"{name}_args"] = sorted({len(rt[c.x][c.y]) for c in cores})
    if model.hc is not None:
        m = model.moe
        copies = len(m["w01"]) if m else 0
        r0 = 35 + ((5 + 2 * copies + int(model.moe_shared) + (8 if model.moe_router else 0)) if m else 0)
        c0 = 8 + ((5 if model.moe_router else 3) if m else 0)
        rd, wr, cp = (pd.kernels[k].runtime_args for k in range(3))
        pl = model.ple is not None  # (D3: reader + 8, writer + 2, compute + 1; their PLE columns agree)
        bad = []
        for i, c in enumerate(cores):
            r_, w_, c_ = list(rd[c.x][c.y]), list(wr[c.x][c.y]), list(cp[c.x][c.y])
            ok = len(r_) == r0 + 12 + 8 * pl and len(c_) == c0 + 4 + pl and r_[r0] == c_[c0 + 1] and r_[r0 + 9] == c_[c0 + 3]
            wh = w_[-8:-4] if pl else w_[-6:-2]
            ok = ok and wh == c_[c0:c0 + 4] and (r_[r0 + 4] == 2) == (i >= 12)  # (up: 2 columns of 2 DJ-geometry blocks)
            if pl:
                ok = ok and r_[r0 + 12] == (c_[c0 + 4] >> 16) + (i >= 12) and r_[r0 + 19] == i
            if not ok:
                bad.append(i)
        out["hc_arg_positions_ok"] = not bad and len(cores) == model.S
        out["hc_arg_bad_cores"] = bad[:4]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("gr", "ple", "chain", "device", "timing", "host-build", "demo-rows", "r5", "tpot", "verify2", "verify3"))
    ap.add_argument("--pack", default=PACK)
    ap.add_argument("--tier", default="Q2_0")
    ap.add_argument("--residuals", default="/home/ttuser/experiments/strata/strata-data/ref/dump-q2_0/residuals.pt")
    ap.add_argument("--layers", default="2,12,24,47")
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--exact-hc", action="store_true", help="chain: the HC weights unrounded and fp32 slots (isolates the device rounding)")
    ap.add_argument("--exact-blocks", action="store_true",
                    help="chain: the blocks' weights (GDN, out, MLP) unrounded (isolates the HC part from the engine's bfp8 / bf4 block weights)")
    ap.add_argument("--preset", default="real", choices=("real", "identity"), help="device: the GR weights (identity: x_in = rmsnorm(R))")
    ap.add_argument("--tap-layer", type=int, default=1, help="device: the layer whose rounds the hub taps (plumbing)")
    ap.add_argument("--lm-head", type=int, default=0, help="device: D2, the final mixer + LM head over the first V vocab rows (0: off)")
    ap.add_argument("--E", type=int, default=8, help="device / timing: local experts per chip of the (never read / fixed) expert tensors")
    ap.add_argument("--copies", type=int, default=2, help="timing: distinct MoE layers")
    ap.add_argument("--n-layers", type=int, default=48, help="timing: decoder layers")
    ap.add_argument("--gr-copies", type=int, default=4, help="timing: distinct GR weight copies (GR g = 2 l + half uses g %% copies)")
    ap.add_argument("--no-hc", action="store_true", help="timing: the skeleton without hyper-connections (r3_check timing --shared)")
    ap.add_argument("--time-steps", type=int, default=0, help="device / timing: traced steps to time (0: none)")
    ap.add_argument("--timeline", action="store_true", help="device / timing: the per-layer timeline after the timing")
    ap.add_argument("--configs", default="d1-identity,d1-real,timing-hc-48,timing-nohc-48",
                    help="host-build: configs (d1-identity, d1-real, {timing,router,r1}-{hc,nohc}-N)")
    ap.add_argument("--pack-layers", default="24", help="host-build router-*: the pack layers of the MoE copies")
    ap.add_argument("--grid-x", type=int, default=11, help="host-build / --fake: the fake mesh's logical grid width")
    ap.add_argument("--router", action="store_true", help="timing: R2 D4, the pack layers' router on device (r3_check timing --router's skeleton)")
    ap.add_argument("--mlp", default="shared", choices=("shared", "r1"),
                    help="timing: the MLP half — the MoE skeleton (fixed records, the shared expert) or R1's padded SwiGLU (no routing; --rows 2)")
    ap.add_argument("--loads", default="", help="timing, MoE skeleton: every layer's experts per chip, e.g. 3,3,2,2 (rotated a chip a layer)")
    ap.add_argument("--moe", action="store_true", help="verify2: R7.1(b), the layers' real MoE on the 2 rows (router on device, routed experts)")
    ap.add_argument("--taps", action="store_true", help="verify2: the hub taps layer --tap-layer's rounds on both models (verify_round_checks)")
    ap.add_argument("--alone", action="store_true", help="verify2: the verify model only (no 1-row model beside it: no bit-equality check)")
    ap.add_argument("--accept", default="argmax", choices=("argmax", "all", "alt"),
                    help="verify2: the row the next step continues from — row 0's argmax equal to the draft (argmax), always 1 (all), "
                         "alternately 0 / 1 (alt)")
    ap.add_argument("--qsa", action="store_true", help="device: R4.1, the attention layer is checkpoint layer 3's QSA (dense below 2,048 tokens)")
    ap.add_argument("--max-pos", type=int, default=256, help="device: the State's (and the QSA caches') context")
    ap.add_argument("--vocab", type=int, default=248320, help="r5: the LM head's vocab rows (248,320: all)")
    ap.add_argument("--item", default="s5-code-review-1000-r0", help="r5: the Ref A' item (REF_AB/items.jsonl) to teacher-force")
    ap.add_argument("--demo-rows", default="/home/ttuser/experiments/strata/strata-data/probes/p1/r0/qsa-demo-rows.pt",
                    help="demo-rows: qsa_demo_rows.py's file (unit-rms inputs)")
    ap.add_argument("--qsa-nonzero-blocks", type=int, default=0,
                    help="device, with --start-pos: R4.2b, only this many complete blocks keep nonzero compressed keys (ties at 0)")
    ap.add_argument("--qsa-tie-boundary", type=int, default=0,
                    help="device: R4.3d, that many equal compressed rows around chip 2's first block (ties straddling the chip-split)")
    ap.add_argument("--start-pos", type=int, default=0,
                    help="device: R4.1b, the first position (the KV rows below it random, the GDN state zero): > 32 runs the chunk workers")
    ap.add_argument("--ple", action="store_true", help="device / timing: R2 D3, the PLE at layer 1 (device: the pack's, e from the stub lookup)")
    ap.add_argument("--fake", action="store_true", help="device / timing: on fake_mesh's host-only mesh (CPU; the host-side paths only)")
    ap.add_argument("--gen", type=int, default=128, help="tpot: R5.2, the tokens fed from the device's argmax")
    ap.add_argument("--ple-host", default="fast", choices=("fast", "ram", "stub"),
                    help="r5 / tpot: R5.3, the host PLE lookup (ple_host.py, bit-identical; ram: its table loaded into memory first) or the "
                         "per-row stub")
    ap.add_argument("--ref-steps", type=int, default=0, help="verify3: the first steps' draft rows also on the CPU (fn_mtp.mtp_step)")
    ap.add_argument("--fuse", action="store_true", help="verify3: the MTP's input fusion on device (R7.2 (1))")
    ap.add_argument("--fed", type=int, default=0, help="verify3: R7.2 (1)(B), then this many steps of the hub-fed MTP loop (verify3_fed)")
    ap.add_argument("--tok-check", type=int, default=2, help="verify3 --fed: the first fed steps that also check both token states")
    ap.add_argument("--trace", action="store_true", help="verify3 --fed: after the checked steps the two launches replay as one trace")
    ap.add_argument("--mtp", action="store_true", help="tpot: R7.2 (3), the hub-fed MTP pair's traced K = 1 step (tpot_mtp)")
    ap.add_argument("--alpha", type=float, default=0.77, help="tpot --mtp: the draft acceptance for ms per accepted token (verify3 --fed's)")
    ap.add_argument("--ids-json", help="verify3: teacher-force the stream a verify3 --fed result committed (its own greedy path)")
    ap.add_argument("--ref", action="store_true", help="verify3 --fed: the exact reference draft over the committed rows (the reject path)")
    ap.add_argument("--save-h", help="verify3 (--fed): torch file of the main model's h at the (committed) positions, for fedcmp")
    ap.add_argument("--draft-vocab", type=int, default=0,
                    help="verify3 / tpot --mtp: R7 lever, the draft's LM head over the first N token ids only (fn_mtp.draft_dims; 0: all, the main's head)")
    ap.add_argument("--rows", type=int, default=1, choices=(1, 2),
                    help="tpot: R7.1, 2 = the 2-row verify step of the same model, fed the item's stream two tokens a step (K = 1's cost)")
    ap.add_argument("--feed", default="argmax", choices=("argmax", "stream"),
                    help="tpot, 1 row: the next token from the device's argmax, or the item's stream (the --rows 2 feed, one a step)")
    ap.add_argument("--split-steps", type=int, default=16,
                    help="tpot: the last generated tokens synchronized after the replay (device time apart; not in the TPOT)")
    ap.add_argument("--pos-schedule",
                    help="tpot (with --feed stream / --rows 2): P1 R7 (c), segments 'P:N,P:N,..' — N steps from position P each, in one "
                         "process and one trace (e.g. 4200:8,100:8,4200:8: sparse, dense, sparse again, as serving switches requests); "
                         "--start-pos and --gen come from it")
    ap.add_argument("--out")
    ns = ap.parse_args(argv)
    torch.set_num_threads(14)
    if ns.mode == "timing" and not ns.time_steps:
        ns.time_steps = 50
    if ns.mode not in ("device", "timing", "demo-rows", "r5", "tpot", "verify2", "verify3") or ns.fake:  # (the device modes round with ttnn's own converter: the mesh is open)
        cpu_quantize_everywhere()
    if getattr(ns, "exact_blocks", False):
        import qwen36_resident.common as common
        import qwen36_resident.model as model_mod
        import flashnext
        common.quantize = model_mod.quantize = flashnext.quantize = lambda w, dtype: w.float()
    res = {"gr": gr, "ple": ple, "chain": chain, "device": device, "timing": timing, "host-build": host_build,
           "demo-rows": demo_rows, "r5": r5, "tpot": tpot_mtp if getattr(ns, "mtp", False) else tpot, "verify2": verify2, "verify3": verify3_fed if getattr(ns, "fed", 0) else verify3}[ns.mode](ns)
    if ns.out:
        Path(ns.out).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
