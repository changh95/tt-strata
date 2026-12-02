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
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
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
    import flashnext
    common.quantize = model_mod.quantize = flashnext.quantize = fn_moe.cpu_quantize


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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("gr", "ple", "chain"))
    ap.add_argument("--pack", default=PACK)
    ap.add_argument("--tier", default="Q2_0")
    ap.add_argument("--residuals", default="/home/ttuser/experiments/strata/strata-data/ref/dump-q2_0/residuals.pt")
    ap.add_argument("--layers", default="2,12,24,47")
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--exact-hc", action="store_true", help="chain: the HC weights unrounded and fp32 slots (isolates the device rounding)")
    ap.add_argument("--exact-blocks", action="store_true",
                    help="chain: the blocks' weights (GDN, out, MLP) unrounded (isolates the HC part from the engine's bfp8 / bf4 block weights)")
    ap.add_argument("--out")
    ns = ap.parse_args(argv)
    torch.set_num_threads(14)
    cpu_quantize_everywhere()
    if getattr(ns, "exact_blocks", False):
        import qwen36_resident.common as common
        import qwen36_resident.model as model_mod
        import flashnext
        common.quantize = model_mod.quantize = flashnext.quantize = lambda w, dtype: w.float()
    res = {"gr": gr, "ple": ple, "chain": chain}[ns.mode](ns)
    if ns.out:
        Path(ns.out).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
