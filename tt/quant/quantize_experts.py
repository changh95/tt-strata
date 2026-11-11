#!/usr/bin/env python3
"""Quantize the routed experts of all 48 layers with GPTQ on the device's BF4 grid and write the quantized store (ADR-016). CPU only: run through `tt/tools/chip run --none --cores 16`, workers idle.

    python tt/quant/quantize_experts.py --checkpoint DIR --calib data/quant_calib/v1/set.ids.json --store ROOT --work WORK [--layers A-B] [--prior-tokens 256] [--damp 0.01] [--batch 16]

Layer-major, like Ref A (`tt/ref/ref_a.py`; the same patched float32 oracle): all calibration segments go through layer 0, then 1, and so on. For every layer
  1. a collect pass with the checkpoint's experts: the oracle's `_routed` is replaced by a copy that also adds, per expert, the Hessian of its inputs (`x^T x` of the tokens routed to it: 2560 x 2560 for gate/up,
     640 x 640 for down, whose inputs are `silu(gate) * up`) and, once per token, the layer-wide Hessian of the MoE input;
  2. GPTQ (`gptq_bf4.py`) per expert and matrix, batched: an expert's Hessian gets `--prior-tokens` pseudo tokens of the layer-wide distribution added (an expert with 40 calibration tokens is not left with a
     rank-40 Hessian; with none it is rounded against the layer-wide Hessian), the down projection of an expert with fewer than 640 tokens gets more damping, and one with no token is rounded without feedback;
  3. the layer's experts are replaced by the quantized ones and the layer runs again: its output, with the rounding in it, is the input of the next layer (sequential GPTQ).
The store (`bf4_store.py`) gets codes and exponents; `meta.json` of a layer is written last, so a layer with that file is done. `WORK/state.pt` holds the hidden states after the last finished layer: an interrupted run resumes.
Log lines per layer: expert token counts and, per matrix kind, the Hessian-weighted output error of GPTQ against plain rounding on the same Hessians (what ADR-016 expects to be clearly lower).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ref"))

VERSION = 1


class Collector:
    """Hessian statistics of one MoE layer. Float32 sums on the host; `H_in` [E, 2560, 2560], `H_act` [E, 640, 640], `H_all` [2560, 2560] and the token counts."""

    def __init__(self, experts: int, hidden: int, inter: int):
        import torch
        self.n = torch.zeros(experts, dtype=torch.long)
        self.H_in = torch.zeros(experts, hidden, hidden)
        self.H_act = torch.zeros(experts, inter, inter)
        self.H_all = torch.zeros(hidden, hidden)
        self.tokens = 0

    def reset(self):
        self.n.zero_()
        self.H_in.zero_()
        self.H_act.zero_()
        self.H_all.zero_()
        self.tokens = 0

    def add_all(self, flat):
        self.H_all.addmm_(flat.T, flat)
        self.tokens += flat.shape[0]

    def add(self, expert: int, x, act):
        self.n[expert] += x.shape[0]
        self.H_in[expert].addmm_(x.T, x)
        self.H_act[expert].addmm_(act.T, act)


def collecting_routed(moe, collector: Collector):
    """A replacement for `Qwen38MoE._routed` with the same arithmetic (same loop, same order, so the same float result) that also feeds `collector`."""
    import torch
    import torch.nn.functional as F

    def routed(flat, routing, *, owner=None):
        output = torch.zeros_like(flat)
        with torch.no_grad():
            expert_mask = F.one_hot(routing.indices, num_classes=moe.config.num_experts).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_tensor in expert_hit:
            expert_index = int(expert_tensor[0])
            if owner is not None and moe.weights.owner(expert_index) != owner:
                continue
            top_k_position, token_index = torch.where(expert_mask[expert_index])
            current = flat[token_index]
            expert = moe.weights.expert(expert_index)
            gate, up = F.linear(current, expert.gate_up).chunk(2, dim=-1)
            act = F.silu(gate) * up
            collector.add(expert_index, current, act)
            out = F.linear(act, expert.down)
            out = out * routing.scores[token_index, top_k_position, None]
            output.index_add_(0, token_index, out.to(output.dtype))
        collector.add_all(flat)
        return output

    return routed


def hessians_for(collector: Collector, experts, prior_tokens: float):
    """The Hessians handed to GPTQ for `experts`: gate/up inputs with the layer-wide prior, down inputs as they are (identity for an expert without tokens)."""
    import torch
    idx = torch.tensor(list(experts))
    prior = collector.H_all * (prior_tokens / max(collector.tokens, 1))
    h_in = collector.H_in[idx] + prior[None]
    h_act = collector.H_act[idx].clone()
    n = collector.n[idx]
    eye = torch.eye(h_act.shape[-1])
    h_act[n == 0] = eye
    return h_in, h_act, n


def quantize_layer(collector: Collector, weights, store_writer, *, prior_tokens: float, damp: float, batch: int, shifts, log) -> dict:
    """GPTQ of the 512 experts of one layer, written to `store_writer`; returns the quantized float32 tensors for the second pass and the error summary."""
    import torch
    import gptq_bf4 as G
    E = collector.n.shape[0]
    deq_gu = torch.empty(E, 2 * collector.H_act.shape[-1], collector.H_in.shape[-1])
    deq_dn = torch.empty(E, collector.H_in.shape[-1], collector.H_act.shape[-1])
    err = {"gate_up": [0.0, 0.0], "down": [0.0, 0.0]}
    import bf4_grid as B
    for start in range(0, E, batch):
        ex = list(range(start, min(start + batch, E)))
        h_in, h_act, n = hessians_for(collector, ex, prior_tokens)
        w_gu = torch.stack([weights.expert(e).gate_up.float() for e in ex])
        w_dn = torch.stack([weights.expert(e).down.float() for e in ex])
        q_gu, c_gu, e_gu = G.gptq(w_gu, h_in, damp=damp, shifts=shifts)
        few = bool((n < collector.H_act.shape[-1]).any())
        q_dn, c_dn, e_dn = G.gptq(w_dn, h_act, damp=max(damp, 0.05) if few else damp, shifts=shifts)
        for kind, w, q, h in (("gate_up", w_gu, q_gu, h_in), ("down", w_dn, q_dn, h_act)):
            rtn = torch.stack([B.round_rtn(w[j]).float() for j in range(len(ex))])
            err[kind][0] += float(G.weighted_error(w, q, h).sum())
            err[kind][1] += float(G.weighted_error(w, rtn, h).sum())
        deq_gu[ex], deq_dn[ex] = q_gu, q_dn
        store_writer.put(ex, "gate_up", c_gu, e_gu)
        store_writer.put(ex, "down", c_dn, e_dn)
    return {"deq_gu": deq_gu, "deq_dn": deq_dn, "error": err}


def run(checkpoint: str, items, store_root: str, work: str, *, layers=None, prior_tokens: float = 256.0, damp: float = 0.01, batch: int = 16, shifts=(0, -1),
        calib_digest: str = "", log=lambda m: print(m, file=sys.stderr, flush=True)) -> None:
    import importlib
    import torch
    import ref_a
    import ref_oracle
    import bf4_store as S
    oracle, mods = ref_oracle.load(checkpoint)
    moe_mod = importlib.import_module(f"{ref_oracle.PKG}.tt.moe")
    cfg, model = oracle.config, mods["model"]
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    L = cfg.num_hidden_layers
    first, last = (0, L - 1) if layers is None else layers
    ids = [torch.tensor([i.ids], dtype=torch.long) for i in items]
    key = ref_a.items_digest(items)
    Path(work).mkdir(parents=True, exist_ok=True)
    state_path = Path(work) / "state.pt"
    hs, start = None, first
    if state_path.exists():
        saved = torch.load(state_path, weights_only=False)
        if saved["key"] == key and saved["checkpoint"] == str(Path(checkpoint).resolve()):
            hs, start = saved["hs"], max(first, saved["next_layer"])
            log(f"resuming at layer {start} from {state_path}")
    with torch.inference_mode():
        if hs is None:
            if first != 0:
                raise SystemExit("starting above layer 0 needs a state file of the layers below")
            hs = [oracle.model_io.embed(x).repeat(1, 1, cfg.residual_branches) for x in ids]
        ropes = [model.text_rope(cfg, batch=1, length=x.shape[1], dtype=torch.float32) for x in ids]
        masks = [ref_a.causal_mask(x.shape[1]) for x in ids]
        collector = Collector(cfg.num_experts, cfg.hidden_size, cfg.expert_intermediate_size)
        for i in range(start, last + 1):
            t0 = time.monotonic()
            layer = oracle.layer(i)
            moe = layer.mlp
            collector.reset()
            moe._routed = collecting_routed(moe, collector)
            for k in range(len(items)):
                layer.forward(hs[k], input_ids=ids[k], position_embeddings=ropes[k], attention_mask=masks[k], state=None)
            del moe._routed                                                         # back to the class method
            t1 = time.monotonic()
            params = {"quantizer": "gptq-bf4", "version": VERSION, "prior_tokens": prior_tokens, "damp": damp, "shifts": list(shifts), "block": 128, "calibration_sha256": calib_digest,
                      "checkpoint": str(Path(checkpoint).resolve().name)}
            writer = S.LayerWriter(store_root, i, params)
            result = quantize_layer(collector, moe.weights, writer, prior_tokens=prior_tokens, damp=damp, batch=batch, shifts=shifts, log=log)
            writer.finish([int(x) for x in collector.n])
            t2 = time.monotonic()
            deq_gu, deq_dn = result["deq_gu"], result["deq_dn"]
            moe.weights._expert_cache.clear()
            moe.weights.expert = lambda e, _g=deq_gu, _d=deq_dn: moe_mod.Qwen38ExpertWeights(_g[e], _d[e], cfg.expert_intermediate_size)
            for k in range(len(items)):
                h, state, aux = layer.forward(hs[k], input_ids=ids[k], position_embeddings=ropes[k], attention_mask=masks[k], state=None)
                hs[k] = h
                del state, aux
            n = collector.n
            e = result["error"]
            log(f"layer {i + 1}/{L}: collect {t1 - t0:.0f} s, gptq {t2 - t1:.0f} s, rerun {time.monotonic() - t2:.0f} s; expert tokens min {int(n.min())} median {int(n.median())} max {int(n.max())}, "
                f"{int((n == 0).sum())} without tokens; weighted error gptq/rtn: gate_up {e['gate_up'][0] / max(e['gate_up'][1], 1e-30):.3f}, down {e['down'][0] / max(e['down'][1], 1e-30):.3f}")
            oracle._layers.pop(i, None)
            del layer, moe, result, deq_gu, deq_dn
            gc.collect()
            tmp = state_path.with_suffix(".tmp")
            torch.save({"key": key, "checkpoint": str(Path(checkpoint).resolve()), "next_layer": i + 1, "hs": hs}, tmp)
            os.replace(tmp, state_path)


def parse_layers(text: str | None):
    if text is None:
        return None
    a, _, b = text.partition("-")
    return int(a), int(b or a)


def main(argv=None) -> int:
    import ref_a
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--calib", required=True)
    p.add_argument("--store", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--layers", help="A-B (inclusive); default all")
    p.add_argument("--prior-tokens", type=float, default=256.0)
    p.add_argument("--damp", type=float, default=0.01)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=int, help="use only the first N calibration segments (a pilot)")
    ns = p.parse_args(argv)
    items = ref_a.load_items(ns.calib, ns.limit)
    digest = hashlib.sha256(Path(ns.calib).read_bytes()).hexdigest()
    print(f"{len(items)} calibration segments, {sum(len(i.ids) for i in items)} tokens", file=sys.stderr)
    run(ns.checkpoint, items, ns.store, ns.work, layers=parse_layers(ns.layers), prior_tokens=ns.prior_tokens, damp=ns.damp, batch=ns.batch, calib_digest=digest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
