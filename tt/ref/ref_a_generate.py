#!/usr/bin/env python3
"""Ref A as a generator: greedy decoding of the float32 oracle on the host CPU, for the answers of gate G7 (docs/tt/gates.md; GSM8K-50 `Ref A` accuracy).

    python tt/ref/ref_a_generate.py --checkpoint DIR --items ITEMS.jsonl --out answers.jsonl [--max-new 512] [--limit N] [--rss-limit-gib 200] [--experts store:DIR]

ITEMS rows have `name` and `ids` (the prompt as token ids; `tt/ref/gsm8k.py build` writes them). One row per item goes to OUT as soon as it is done (`name`, `token_ids`, `finish`,
`prompt_tokens`, `seconds`), so an interrupted run resumes: items already in OUT are skipped. Batch 1, one item after the other, the state carried by the oracle (`forward(ids, state=...)`).
Same model code and patches as Ref A (`ref_oracle.load`); the stop tokens are the demo's (`<|im_end|>` 248046 and `<|endoftext|>` 248044) and are part of `token_ids`, like the demo's session returns them.
All 48 layers stay loaded between steps (float32 dense weights); the routed experts a token needs are converted when first used, and the cache of them is dropped when the process passes
`--rss-limit-gib` (the demo's corpus tool does the same). With `--experts store:DIR` the routed experts come from the quantized store of ADR-016 (strict: all 48 layers must be in it): the
generator of the quantizer's replay record and of its GSM8K answers (`Ref B4g`). Run it with the demo's interpreter, `TT_VISIBLE_DEVICES=` empty (no chip) and pinned with `taskset`, when the engine is not serving.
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

STOP_IDS = (248046, 248044)


def greedy(step, ids, max_new: int, stop_ids=STOP_IDS, on_step=None):
    """Greedy decoding with a model `step(tokens, state) -> (logits of the last position, state)`. Returns (generated ids, finish): "stop" (the stop token is included) or "length"."""
    out, state, feed, finish = [], None, list(ids), "length"
    for _ in range(max_new):
        logits, state = step(feed, state)
        token = int(logits.argmax())
        out.append(token)
        if token in stop_ids:
            finish = "stop"
            break
        feed = [token]
        if on_step is not None:
            on_step(len(out))
    return out, finish


def done_names(path: Path) -> set[str]:
    return {json.loads(line)["name"] for line in path.read_text().splitlines() if line.strip()} if path.exists() else set()


def rss_gib() -> float:
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / (1 << 30)
    except OSError:
        return 0.0


def run(checkpoint: str, items, out_path: str, max_new: int, rss_limit_gib: float, log=lambda m: print(m, file=sys.stderr, flush=True), store_dir: str | None = None) -> int:
    import torch
    import ref_oracle
    oracle, mods = ref_oracle.load(checkpoint)
    if store_dir is not None:
        sys.path.insert(0, str(HERE.parent / "quant"))
        import bf4_store
        bf4_store.install(mods["checkpoint"].Qwen38Checkpoint, store_dir, torch.float32, strict=True)
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    path = Path(out_path)
    skip = done_names(path)

    def step(tokens, state):
        o = oracle.forward(torch.tensor([tokens], dtype=torch.long), state=state, return_logits=True, logits_to_keep=1)
        if rss_gib() > rss_limit_gib:
            for layer in oracle._layers.values():
                layer.mlp.weights._expert_cache.clear()
            log(f"expert cache dropped at {rss_gib():.0f} GiB")
        return o.logits.reshape(-1, o.logits.shape[-1])[-1].float(), o.state

    n_done = 0
    with torch.inference_mode(), path.open("a") as f:
        for it in items:
            if it.name in skip:
                continue
            t0 = time.monotonic()
            ids, finish = greedy(step, it.ids, max_new, on_step=lambda n: log(f"{it.name}: {n} tokens, {n / (time.monotonic() - t0):.2f} tok/s") if n % 50 == 0 else None)
            dt = time.monotonic() - t0
            f.write(json.dumps({"name": it.name, "token_ids": ids, "finish": finish, "prompt_tokens": len(it.ids), "seconds": round(dt, 1)}) + "\n")
            f.flush()
            n_done += 1
            log(f"{it.name}: {len(ids)} tokens, finish {finish}, {dt:.0f} s ({len(ids) / dt:.2f} tok/s incl. prefill)")
    return n_done


def main(argv=None) -> int:
    import ref_a
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--items", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-new", type=int, default=512)
    p.add_argument("--limit", type=int)
    p.add_argument("--rss-limit-gib", type=float, default=200.0)
    p.add_argument("--experts", default="bf16", help="bf16 (the checkpoint's experts) | store:DIR (the quantized store of ADR-016)")
    ns = p.parse_args(argv)
    if ns.experts != "bf16" and not ns.experts.startswith("store:"):
        p.error(f"--experts: bf16 or store:DIR, got {ns.experts!r}")
    store_dir = ns.experts[len("store:"):] if ns.experts.startswith("store:") else None
    items = ref_a.load_items(ns.items, ns.limit)
    print(f"{len(items)} items, max {ns.max_new} new tokens each", file=sys.stderr)
    run(ns.checkpoint, items, ns.out, ns.max_new, ns.rss_limit_gib, store_dir=store_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
