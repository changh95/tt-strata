#!/usr/bin/env python3
"""Ref A: a float32 forward of the original Qwen3.8-Flash-Next checkpoint on the host CPU, teacher-forced, streamed layer by layer (ADR-013).

    python tt/ref/ref_a.py --checkpoint DIR --items ITEMS --out ref-a.tsv --work WORKDIR [--routing ref-a.routing.pt] [--limit N] [--max-tokens M] [--experts bf16|bf4|bf4best]

ITEMS is the quality set of Strata (`data/quant_quality/v1/set.ids.json`: segments with `ids`), a JSONL file with `item_id`/`token_ids` (the demo's
Q38-REF-v1 corpus) or a JSONL file with `name`/`ids`. Every item is one token sequence; position q is scored on the token at q + 1.

Layer-major: all items go through layer 0, then layer 1, and so on, so each layer's weights (about 5 GB BF16, 10 GB as float32 for the experts) are read
from disk once per pass, not once per item. Only the hidden states of the items (4 branches x 2560, float32) are kept. A work directory holds the state after
every `--save-every` layers, so an interrupted run resumes. The model code is the demo's CPU oracle with its BF16 guards turned to FP32 (ref_oracle.py);
the LM head is a float32 matmul over the full 248,320-token vocabulary. Output: the quality TSV (strata_tsv.py: top-64 log-probabilities per position, the
file `tools/quant_quality.py compare` reads) and, with --routing, the routing trace (10 expert ids and weights per token per layer; ADR-004 placement plans).
Run it when the engine is not serving (RAM), with the demo's interpreter, `TT_VISIBLE_DEVICES=` empty (no chip) and `taskset -c 1-7,9-15`.
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import strata_tsv  # noqa: E402


@dataclasses.dataclass
class Item:
    name: str
    ids: list[int]


# ------------------------------------------------------------------------------------------------ items
def load_items(path: str, limit: int | None = None, max_tokens: int | None = None) -> list[Item]:
    text = Path(path).read_text(encoding="utf-8")
    items: list[Item] = []
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        doc = None
    if isinstance(doc, dict) and "segments" in doc:                                  # Strata's quality set
        items = [Item(s["name"], [int(x) for x in s["ids"]]) for s in doc["segments"]]
    else:
        for line in text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "token_ids" in row:                                                   # the demo's corpus
                items.append(Item(row["item_id"], [int(x) for x in row["token_ids"]]))
            elif "ids" in row:
                items.append(Item(row.get("name", f"item{len(items)}"), [int(x) for x in row["ids"]]))
            else:
                raise ValueError(f"{path}: a row has neither token_ids nor ids")
    if not items:
        raise ValueError(f"{path}: no items")
    if max_tokens is not None:
        items = [Item(i.name, i.ids[:max_tokens]) for i in items]
    if limit is not None:
        items = items[:limit]
    for i in items:
        if len(i.ids) < 2:
            raise ValueError(f"item {i.name} has fewer than 2 tokens: nothing to score")
    names = [i.name for i in items]
    if len(set(names)) != len(names):
        raise ValueError("item names must be unique")
    return items


def items_digest(items: list[Item]) -> str:
    h = hashlib.sha256()
    for i in items:
        h.update(i.name.encode() + b"\0" + json.dumps(i.ids).encode() + b"\0")
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ the head
def topk_rows(hidden, weight, targets, im_end: int, k: int = strata_tsv.TOPK, chunk: int = 256):
    """Log-softmax over the full vocabulary for each row of `hidden` [N, H] against `weight` [V, H] (all float32).

    Returns (top_ids [N, k], top_logp [N, k], target_logp [N], im_end_logp [N]); the top-k is the k most likely tokens of the whole vocabulary."""
    import torch
    n = hidden.shape[0]
    top_ids = torch.empty((n, k), dtype=torch.long)
    top_lp = torch.empty((n, k), dtype=torch.float32)
    tgt_lp = torch.empty(n, dtype=torch.float32)
    end_lp = torch.empty(n, dtype=torch.float32)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        logits = hidden[a:b] @ weight.T
        lse = torch.logsumexp(logits, dim=-1, keepdim=True)
        vals, idx = torch.topk(logits, k, dim=-1)
        top_ids[a:b], top_lp[a:b] = idx, vals - lse
        tgt_lp[a:b] = logits.gather(1, targets[a:b].view(-1, 1)).squeeze(1) - lse.squeeze(1)
        end_lp[a:b] = logits[:, im_end] - lse.squeeze(1)
    return top_ids, top_lp, tgt_lp, end_lp


def rows_of(pos0: int, targets, top_ids, top_lp, tgt_lp, end_lp):
    for q in range(top_ids.shape[0]):
        yield strata_tsv.Row(pos0 + q, int(targets[q]), float(tgt_lp[q]), list(zip(top_ids[q].tolist(), top_lp[q].tolist())), float(end_lp[q]))


# ------------------------------------------------------------------------------------------------ the pass
def causal_mask(length: int):
    import torch
    visible = torch.arange(length).view(1, length) <= torch.arange(length).view(length, 1)
    return torch.where(visible, torch.tensor(0.0, dtype=torch.float32), torch.tensor(torch.finfo(torch.float32).min, dtype=torch.float32)).view(1, 1, length, length)


class StopRun(Exception):
    """Raised by an `after_layer` hook to end `run` early (the checks of check_ref_a.py look at a few layers only)."""


def run(checkpoint: str, items: list[Item], out_tsv: str, work: str, routing_out: str | None = None, save_every: int = 4,
        root: Path | None = None, log=lambda m: print(m, file=sys.stderr, flush=True), after_layer=None, prepare_layer=None, experts: str = "bf16", expert_layers: tuple[int, int] | None = None, store_dir: str | None = None,
        pack: tuple[str, str] | None = None) -> dict:
    import torch
    import ref_oracle
    t_start = time.monotonic()
    patch, pack_id, pack_e = None, None, None
    if pack is not None:                                                              # Ref A': every backbone weight and the n-gram rows from Strata's pack (P1, tt/quant/pack_source.py)
        sys.path.insert(0, str(HERE.parent / "quant"))
        import pack_source
        the_pack = pack_source.Pack.from_dir(*pack)
        pack_id = f"pack-{pack[1]}-{the_pack.identity()}"
        pack_e = pack_source.pack_experts(the_pack)                                    # 512, or 256 for the expert-pruned Coder (Q-L B4)

        def patch(ck):
            # An expert-pruned pack (E < the checkpoint's 512): the expert tensors are served padded with zero experts up to 512, the router keeps
            # the pack's E rows (pack_source.install), so the oracle routes over experts 0..E-1 exactly as the device does.
            pack_source.install(ck.Qwen38Checkpoint, None, the_pack, torch.float32,
                                pad_experts_to=512 if pack_e < 512 else None)            # the CPU oracle reads n-gram rows through tensor_rows (tt/ple.py:99)
    oracle, mods = ref_oracle.load(checkpoint, root or ref_oracle.DEFAULT_ROOT, patch=patch)
    cfg, model = oracle.config, mods["model"]
    if pack_e is not None and pack_e < cfg.num_experts:
        log(f"pack {pack[1]}: {pack_e} routed experts a layer (the checkpoint has {cfg.num_experts}): layers 0..{cfg.num_hidden_layers - 1} route "
            f"over the pack's {pack_e} router rows; expert tensors padded with zero experts {pack_e}..{cfg.num_experts - 1}")
    if store_dir is not None:                                                         # Ref B4g: the routed experts come from the quantized store (layers it has; the others from the checkpoint)
        import bf4_store as quant_store
        quant_store.install(mods["checkpoint"].Qwen38Checkpoint, store_dir, torch.float32)
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    layers = cfg.num_hidden_layers
    ids = [torch.tensor([i.ids], dtype=torch.long) for i in items]
    key = items_digest(items) + ("" if experts == "bf16" else f"+{experts}+{expert_layers}") + (f"+{pack_id}" if pack_id else "")   # a state of other weights is not resumed
    Path(work).mkdir(parents=True, exist_ok=True)
    state_path = Path(work) / "state.pt"
    hs, routing, first = None, None, 0
    if state_path.exists():
        saved = torch.load(state_path, weights_only=False)
        if saved["key"] == key and saved["checkpoint"] == str(Path(checkpoint).resolve()):
            hs, routing, first = saved["hs"], saved["routing"], saved["next_layer"]
            log(f"resuming at layer {first} from {state_path}")
    with torch.inference_mode():
        if hs is None:
            hs = [oracle.model_io.embed(x).repeat(1, 1, cfg.residual_branches) for x in ids]
            routing = [[None] * layers for _ in items]
        ropes = [model.text_rope(cfg, batch=1, length=x.shape[1], dtype=torch.float32) for x in ids]
        masks = [causal_mask(x.shape[1]) for x in ids]
        for i in range(first, layers):
            t0 = time.monotonic()
            layer = oracle.layer(i)
            if prepare_layer is not None and (expert_layers is None or expert_layers[0] <= i <= expert_layers[1]):
                prepare_layer(i, layer)
            for k in range(len(items)):
                h, state, aux = layer.forward(hs[k], input_ids=ids[k], position_embeddings=ropes[k], attention_mask=masks[k], state=None)
                hs[k] = h
                routing[k][i] = (aux.routing.indices.to(torch.int16).clone(), aux.routing.scores.clone())
                if pack_e is not None and int(aux.routing.indices.max()) >= pack_e:
                    raise RuntimeError(f"layer {i}: the oracle routed to expert {int(aux.routing.indices.max())}, past the pack's {pack_e}")
                del state, aux
            oracle._layers.pop(i, None)
            del layer
            gc.collect()
            log(f"layer {i + 1}/{layers} done in {time.monotonic() - t0:.1f} s ({sum(x.shape[1] for x in ids)} tokens)")
            if after_layer is not None:
                after_layer(i, hs)
            if (i + 1) % save_every == 0 and i + 1 < layers:
                tmp = state_path.with_suffix(".tmp")
                torch.save({"key": key, "checkpoint": str(Path(checkpoint).resolve()), "next_layer": i + 1, "hs": hs, "routing": routing}, tmp)
                os.replace(tmp, state_path)
        finals = [oracle.final_mixer(h)[0] for h in hs]                                   # [T, 2560] float32
        del hs
        weight = torch.cat([oracle.model_io.lm_head_weight_shard(d) for d in range(4)], dim=0)   # [248320, 2560] float32
        segments = []
        for it, x, f in zip(items, ids, finals):
            top_ids, top_lp, tgt_lp, end_lp = topk_rows(f[:-1], weight, x[0, 1:], strata_tsv.IM_END)
            segments.append((it.name, list(rows_of(0, x[0, 1:].tolist(), top_ids, top_lp, tgt_lp, end_lp))))
            log(f"scored {it.name}: {len(it.ids) - 1} positions")
    counts = strata_tsv.write(out_tsv, segments)
    if routing_out:
        torch.save({"items": [i.name for i in items], "indices": [[r[0] for r in row] for row in routing], "scores": [[r[1] for r in row] for row in routing]}, routing_out)
    state_path.unlink(missing_ok=True)
    meta = {"tool": "tt/ref/ref_a.py", "checkpoint": str(Path(checkpoint).resolve()), "items_sha256": key, "positions": counts,
            "torch": torch.__version__, "threads": torch.get_num_threads(), "wall_s": round(time.monotonic() - t_start, 1),
            "patches_sha256": hashlib.sha256(json.dumps(ref_oracle.PATCHES).encode()).hexdigest(), "dtype": "float32",
            "weights": pack_id or "checkpoint",
            "routed_experts": {"bf16": "bf16 weights in float32 math", "bf4": "BF4-rounded (demo bfp4_round), float32 math (Ref B4)", "bf4best": "BF4 grid, best exponent per block (tt/quant/bf4_grid.py), float32 math"}.get(experts, f"quantized store {store_dir} (float32 math)"),
            "expert_layers": expert_layers}
    Path(out_tsv + ".meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--items", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--routing")
    p.add_argument("--limit", type=int)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--save-every", type=int, default=4)
    p.add_argument("--experts", default="bf16", help="bf16 | bf4 (Ref B4: the routed experts rounded to the device's BF4 values, a CPU estimate of the quantization error) | bf4best (same grid, best exponent per block) | store:DIR (the quantized store of ADR-016)")
    p.add_argument("--expert-layers", help="A-B (inclusive): quantize the routed experts of these layers only (bf4, bf4best); default all")
    p.add_argument("--dry-run", action="store_true", help="load and list the items, check the patches, run nothing")
    p.add_argument("--dump-layers", help="L1,L2,...: also save the residual entering these layers (float32 [tokens, 4 x 2560] per item; 0 = the embedding) to --dump")
    p.add_argument("--dump", help="file for --dump-layers (torch.save of {'items': names, 'layers': {L: [tensor per item]}})")
    p.add_argument("--pack", help="Ref A': a Strata pack directory; every backbone weight and the n-gram rows come from it (float32 math), MTP from the checkpoint")
    p.add_argument("--pack-tier", default="Q2_0")
    ns = p.parse_args(argv)
    items = load_items(ns.items, ns.limit, ns.max_tokens)
    print(f"{len(items)} items, {sum(len(i.ids) for i in items)} tokens, sha256 {items_digest(items)[:16]}", file=sys.stderr)
    if ns.dry_run:
        import ref_oracle
        problems = ref_oracle.check_patches()
        print("patches:", "ok" if not problems else problems, file=sys.stderr)
        return 1 if problems else 0
    prepare, store_dir = None, None
    if ns.experts.startswith("store:"):
        store_dir = ns.experts[len("store:"):]
    elif ns.experts in ("bf4", "bf4best"):
        import ref_oracle
        prepare = ref_oracle.bf4_expert_rounding(ns.experts)
    elif ns.experts != "bf16":
        p.error(f"--experts: bf16, bf4, bf4best or store:DIR, got {ns.experts!r}")
    layers = None
    if ns.expert_layers:
        lo, _, hi = ns.expert_layers.partition("-")
        layers = (int(lo), int(hi or lo))
    if store_dir is not None:
        sys.path.insert(0, str(HERE.parent / "quant"))
    after, dumped = None, {}
    if ns.dump_layers:
        if not ns.dump:
            p.error("--dump-layers needs --dump")
        want = {int(x) for x in ns.dump_layers.split(",")}

        def after(i, hs):                                                             # hs now enters layer i + 1
            if i + 1 in want:
                dumped[i + 1] = [h[0].float().clone() for h in hs]
        if 0 in want:
            print("--dump-layers: layer 0's input is the embedding repeated 4 times; dump layer 1 or later", file=sys.stderr)
    meta = run(ns.checkpoint, items, ns.out, ns.work, ns.routing, ns.save_every, after_layer=after, prepare_layer=prepare, experts=ns.experts,
               expert_layers=layers, store_dir=store_dir, pack=(ns.pack, ns.pack_tier) if ns.pack else None)
    if ns.dump_layers:
        import torch
        torch.save({"items": [i.name for i in items], "layers": dumped, "weights": meta.get("weights")}, ns.dump)
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
