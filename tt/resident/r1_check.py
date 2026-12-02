"""P1 R1: Flash-Next's Gated DeltaNet layers in the resident engine, from Strata's pack. Run with RESIDENT_MODEL=flashnext.

    python -m r1_check cpu    --pack DIR [--layer 0] [--steps 6]        the engine's reference (torch_step) against the demo's own GDN oracle
    python -m r1_check device --pack DIR [--layers 0,1,2] [--steps 6]   the device against torch_step: three real GDN layers (+ shared experts)
                                                                         and one empty attention layer, several decode steps
(through tt/tools/resident_bench.py for the device mode: the demo's environment, tt/resident on PYTHONPATH.)
"""
from __future__ import annotations

import argparse
import copy
import json
import sys

import torch

import flashnext as F
from qwen36_resident.common import HIDDEN, HIDDEN_REAL
from qwen36_resident.model import Dims, State, rmsnorm, bf16, torch_step


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def rel(a, b):
    return float((a - b).norm() / (b.norm() + 1e-30))


def x_seq(steps, seed=5):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(steps):
        x = torch.zeros(HIDDEN)
        x[:HIDDEN_REAL] = torch.randn(HIDDEN_REAL, generator=g)
        out.append(x)
    return out


def cpu(ns) -> dict:
    sys.path.insert(0, "/home/ttuser/experiments/strata/strata-deps/tt-metal")
    from models.demos.blackhole.qwen38_flash_next.tt import gdn as demo
    src = F.PackSource(ns.pack, ns.tier)
    d = Dims(4, 8)
    w = dict(gdn=[F.gdn_layer(src, ns.layer, d)], out=[F.out_proj(src, ns.layer, d)], attn=[], mlp=[F.zero_attn_layer(d)[2]])
    st = State(d, 1, 0, 0, 64, zero=True)
    oracle, ost = F.demo_gdn(src, ns.layer, demo), None
    rows = []
    for s, x0 in enumerate(x_seq(ns.steps)):
        x1 = torch_step(x0, d, w, st, 1, 4)
        mine = (x1 - x0)[:HIDDEN_REAL]
        h = bf16(rmsnorm(x0, n=HIDDEN_REAL))[:HIDDEN_REAL]
        o, ost = oracle.forward(h[None, None].bfloat16(), ost)
        theirs = o[0, 0].float()
        rows.append(dict(step=s, pcc=round(pcc(mine, theirs), 6), rel=round(rel(mine, theirs), 5)))
        print(f"layer {ns.layer} step {s}: engine reference vs demo oracle PCC {rows[-1]['pcc']} rel {rows[-1]['rel']}", flush=True)
    return dict(mode="cpu", layer=ns.layer, rows=rows)


def device(ns) -> dict:
    import ttnn
    from qwen36_resident.model import ResidentModel
    from qwen36_resident.tests.e0_bringup import close_mesh, open_mesh
    layers = [int(x) for x in ns.layers.split(",")]
    src = F.PackSource(ns.pack, ns.tier)
    mesh = open_mesh()
    try:
        d = Dims(mesh.get_num_devices(), mesh.dram_grid_size().x)
        w = F.load_gdn_block(src, layers, d)
        n = len(layers) + 1
        st = State(d, len(layers), 1, 0, 256, zero=True)
        ref = copy.deepcopy(st)
        model = ResidentModel(mesh, d, w, st, n, n)
        rows = []
        for s, x0 in enumerate(x_seq(ns.steps)):
            tok = model.token_state(x0, ref.pos)
            model.step(tok)
            ttnn.synchronize_device(mesh)
            got = model.x().reshape(-1)
            want = torch_step(x0, d, w, ref, n, n)
            pad = float(got[HIDDEN_REAL:].abs().max()) if HIDDEN > HIDDEN_REAL else 0.0
            rows.append(dict(step=s, pcc=round(pcc(got[:HIDDEN_REAL], want[:HIDDEN_REAL]), 6), rel=round(rel(got[:HIDDEN_REAL], want[:HIDDEN_REAL]), 5), pad_max=pad))
            print(f"layers {layers} step {s}: device vs torch_step PCC {rows[-1]['pcc']} rel {rows[-1]['rel']} pad {pad}", flush=True)
        del model
    finally:
        close_mesh(mesh)
    return dict(mode="device", layers=layers, rows=rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("cpu", "device"))
    ap.add_argument("--pack", required=True)
    ap.add_argument("--tier", default="Q2_0")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--layers", default="0,1,2")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--out")
    ns = ap.parse_args(argv)
    res = cpu(ns) if ns.mode == "cpu" else device(ns)
    if ns.out:
        open(ns.out, "w").write(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
