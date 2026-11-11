#!/usr/bin/env python3
"""Pick the GPTQ settings of ADR-016 on held-out inputs, one layer at a time (CPU only; run through `tt/tools/chip run --none --cores 16`).

    tune_layer.py --checkpoint DIR --calib data/quant_calib/v1/set.ids.json --layer L [--subset 24] [--configs JSON] [--val-every 5]

The calibration segments are split: every `--val-every`-th one is VALIDATION, the rest TRAIN (the gate's own text is never touched here). The float32 model runs through the layers below L as it is; at layer L
  - the train segments give the Hessians of each routed expert's inputs (the same `Collector` as the real run),
  - the validation segments give, for the chosen experts, the rows each expert sees on text it was not fitted to.
`--subset` experts are chosen evenly over the expert ranking by train token count (busy and quiet experts both). For plain rounding and for every configuration of `--configs` (a JSON list of
{"damp", "prior", "shifts"}; a default grid if absent) the script quantizes those experts (gate/up and down, GPTQ with the train Hessians), and reports the relative L2 error of the expert outputs on the
validation rows (expert output = down(silu(gate) * up), both matrices quantized) next to the plain-rounding value, plus the same on the train rows. The number to lower is the validation one: GPTQ that only fits the
train rows (a Hessian of rank 1,000 against 2,560 inputs) shows it there. Numbers are per layer; layers differ a lot (see docs/tt/gates.md).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ref"))

DEFAULT_GRID = [
    {"damp": 0.01, "prior": 256, "shifts": [0, -1]},
    {"damp": 0.01, "prior": 256, "shifts": [0]},
    {"damp": 0.05, "prior": 256, "shifts": [0, -1]},
    {"damp": 0.2, "prior": 256, "shifts": [0, -1]},
    {"damp": 0.01, "prior": 2048, "shifts": [0, -1]},
    {"damp": 0.05, "prior": 2048, "shifts": [0, -1]},
    {"damp": 0.2, "prior": 2048, "shifts": [0, -1]},
    {"damp": 0.05, "prior": 16384, "shifts": [0, -1]},
    {"damp": 0.2, "prior": 16384, "shifts": [0, -1]},
]


def split(items, every: int):
    train = [it for i, it in enumerate(items) if (i + 1) % every != 0]
    val = [it for i, it in enumerate(items) if (i + 1) % every == 0]
    return train, val


def pick_subset(counts, subset: int, min_val_rows: dict):
    """Experts evenly spaced over the ranking by train token count, skipping those with too few validation rows to measure anything."""
    order = [e for e in sorted(range(len(counts)), key=lambda e: -counts[e]) if min_val_rows.get(e, 0) >= 8]
    if len(order) <= subset:
        return order
    step = len(order) / subset
    return [order[int(i * step)] for i in range(subset)]


def expert_out(x, gate_up, down):
    import torch.nn.functional as F
    gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
    return F.linear(F.silu(gate) * up, down)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--calib", required=True)
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--subset", type=int, default=24)
    p.add_argument("--val-every", type=int, default=5)
    p.add_argument("--configs")
    ns = p.parse_args(argv)
    import torch
    import ref_a
    import ref_oracle
    import bf4_grid
    import gptq_bf4
    import quantize_experts as Q
    log = lambda m: print(m, file=sys.stderr, flush=True)  # noqa: E731
    configs = json.loads(ns.configs) if ns.configs else DEFAULT_GRID
    items = ref_a.load_items(ns.calib)
    train, val = split(items, ns.val_every)
    log(f"{len(train)} train segments ({sum(len(i.ids) for i in train)} tokens), {len(val)} validation segments ({sum(len(i.ids) for i in val)} tokens)")
    oracle, mods = ref_oracle.load(ns.checkpoint)
    cfg, model = oracle.config, mods["model"]
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    with torch.inference_mode():
        ids = {id(it): torch.tensor([it.ids], dtype=torch.long) for it in items}
        hs = {id(it): oracle.model_io.embed(ids[id(it)]).repeat(1, 1, cfg.residual_branches) for it in items}
        ropes = {id(it): model.text_rope(cfg, batch=1, length=len(it.ids), dtype=torch.float32) for it in items}
        masks = {id(it): ref_a.causal_mask(len(it.ids)) for it in items}
        fwd = lambda layer, it: layer.forward(hs[id(it)], input_ids=ids[id(it)], position_embeddings=ropes[id(it)], attention_mask=masks[id(it)], state=None)  # noqa: E731
        for i in range(ns.layer):                                                    # the float32 model up to the layer under test
            t0 = time.monotonic()
            layer = oracle.layer(i)
            for it in items:
                hs[id(it)] = fwd(layer, it)[0]
            oracle._layers.pop(i, None)
            log(f"layer {i + 1}/{ns.layer} (float32 pass-through) {time.monotonic() - t0:.0f} s")
        layer = oracle.layer(ns.layer)
        moe = layer.mlp
        collector = Q.Collector(cfg.num_experts, cfg.hidden_size, cfg.expert_intermediate_size)
        moe._routed = Q.collecting_routed(moe, collector)
        for it in train:
            fwd(layer, it)
        del moe._routed
        val_rows: dict[int, list] = {}
        import torch.nn.functional as F
        original_routed = moe._routed

        def recording(flat, routing, *, owner=None):
            mask = F.one_hot(routing.indices, num_classes=cfg.num_experts).permute(2, 1, 0)
            for e in torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero().flatten().tolist():
                _, tok = torch.where(mask[e])
                val_rows.setdefault(e, []).append(flat[tok].clone())
            return original_routed(flat, routing)

        moe._routed = recording
        for it in val:
            fwd(layer, it)
        del moe._routed
        val_x = {e: torch.cat(r) for e, r in val_rows.items()}
        counts = [int(c) for c in collector.n]
        experts = pick_subset(counts, ns.subset, {e: len(x) for e, x in val_x.items()})
        log(f"layer {ns.layer}: train tokens per expert min {min(counts)} median {sorted(counts)[len(counts) // 2]} max {max(counts)}; {len(experts)} experts under test, "
            f"train tokens {[counts[e] for e in experts[:6]]}..., validation rows {[len(val_x[e]) for e in experts[:6]]}...")
        w = moe.weights
        fp_gu = torch.stack([w.expert(e).gate_up.float() for e in experts])
        fp_dn = torch.stack([w.expert(e).down.float() for e in experts])
        # train rows are not kept (only their Hessians): the train error is the Hessian-weighted one the real run logs
        out_fp = [expert_out(val_x[e], fp_gu[j], fp_dn[j]) for j, e in enumerate(experts)]
        ref_norm = sum(float((o ** 2).sum()) for o in out_fp)

        def validation_error(q_gu, q_dn):
            err = sum(float(((expert_out(val_x[e], q_gu[j], q_dn[j]) - out_fp[j]) ** 2).sum()) for j, e in enumerate(experts))
            return (err / ref_norm) ** 0.5

        rtn_gu = torch.stack([bf4_grid.round_rtn(fp_gu[j]).float() for j in range(len(experts))])
        rtn_dn = torch.stack([bf4_grid.round_rtn(fp_dn[j]).float() for j in range(len(experts))])
        base = validation_error(rtn_gu, rtn_dn)
        best_exp = validation_error(torch.stack([bf4_grid.round_best_exponent(fp_gu[j]).float() for j in range(len(experts))]),
                                    torch.stack([bf4_grid.round_best_exponent(fp_dn[j]).float() for j in range(len(experts))]))
        print(f"layer {ns.layer}, {len(experts)} experts, relative L2 error of the expert outputs on {sum(len(val_x[e]) for e in experts)} validation rows:")
        print(f"  {'plain rounding (packer exponent)':56s} {base:.4f}   (1.000 of itself)")
        print(f"  {'best exponent per block, no feedback':56s} {best_exp:.4f}   ({best_exp / base:.3f} of plain rounding)")
        for c in configs:
            t0 = time.monotonic()
            idx = torch.tensor(experts)
            h_in = collector.H_in[idx] + (collector.H_all * (c["prior"] / max(collector.tokens, 1)))[None]
            h_act = collector.H_act[idx].clone()
            n = collector.n[idx]
            h_act[n == 0] = torch.eye(h_act.shape[-1])
            q_gu, _, _ = gptq_bf4.gptq(fp_gu, h_in, damp=c["damp"], shifts=tuple(c["shifts"]))
            q_dn, _, _ = gptq_bf4.gptq(fp_dn, h_act, damp=max(c["damp"], 0.05) if bool((n < h_act.shape[-1]).any()) else c["damp"], shifts=tuple(c["shifts"]))
            e_val = validation_error(q_gu, q_dn)
            tr = (float(gptq_bf4.weighted_error(fp_gu, q_gu, h_in).sum()) / float(gptq_bf4.weighted_error(fp_gu, rtn_gu, h_in).sum()))
            print(f"  gptq damp {c['damp']:<5} prior {c['prior']:<6} shifts {str(c['shifts']):8s}                  {e_val:.4f}   ({e_val / base:.3f} of plain rounding; train Hessian-weighted gate_up ratio {tr:.3f}; {time.monotonic() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
