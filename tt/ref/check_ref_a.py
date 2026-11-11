#!/usr/bin/env python3
"""Checks that Ref A is what it claims to be, on the real checkpoint (stage C; docs/tt/gates.md). CPU only, no device; run it through `tt/tools/chip run --none`.

    layers MODE --checkpoint DIR --items FILE --item NAME --tokens T --layers K --out X.pt     MODE: bf16 | stock32 | driver32
    compare A.pt B.pt [--min-pcc P]            per-layer Pearson correlation and relative error of the hidden states of two runs
    record-items --record NAMES --out items.jsonl   the demo's CPU greedy records as Ref A items (prompt + the compared tokens, at most 96)
    record-agree --tsv ref-a.tsv --record NAMES     how often Ref A's top-1 equals the record's greedy token, position by position
NAMES is `all` or a comma list of the records' `prompt` field (chat, code, document, fact, json, list, math, multilingual, prose, refactor, sky, story, summary); `json` is the demo's gate.

`bf16` runs the demo's oracle exactly as shipped (BF16 activations); `stock32` runs the same code through ref_oracle's FP32 patches with the oracle's own forward loop;
`driver32` runs Ref A's own layer-major driver (ref_a.run). Expectations: stock32 == driver32 up to float noise (same math, other loop), and BF16 against FP32 close (the
layer-wise correlation stays near 1 and falls only as BF16 rounding accumulates). The record check measures the model, not the loop: the demo's records are CPU greedy outputs
at the pinned checkpoint, so Ref A (a float32 forward) should agree with almost all of the 96 tokens (BF16 greedy can differ from FP32 greedy at near-ties).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ACCEPTANCE = Path("/home/ttuser/experiments/strata-deps/tt-metal/models/demos/blackhole/qwen38_flash_next/tools/acceptance/greedy-prompts.jsonl")


class _Enough(Exception):
    pass


COMPARED = 96                                                                   # the demo's ACCEPTANCE_CONTINUATION; a record that ends on EOS has fewer


def load_records(names: str) -> list[dict]:
    """The demo's acceptance records (`prompt` names the record; every row has `mode` "greedy"), in file order, filtered by NAMES."""
    rows = [json.loads(line) for line in ACCEPTANCE.read_text().splitlines() if line.strip()]
    if names == "all":
        return rows
    wanted = [n.strip() for n in names.split(",") if n.strip()]
    have = {r["prompt"] for r in rows}
    missing = [n for n in wanted if n not in have]
    if missing:
        raise SystemExit(f"no acceptance record named {missing} (have {sorted(have)})")
    return [r for r in rows if r["prompt"] in wanted]


def compared_tokens(r: dict) -> list[int]:
    return [int(t) for t in r["generated_token_ids"][:COMPARED]]


def cmd_layers(ns) -> int:
    import torch
    import ref_a
    items = {i.name: i for i in ref_a.load_items(ns.items)}
    ids = items[ns.item].ids[: ns.tokens]
    keep: dict[int, "torch.Tensor"] = {}

    def done(i, h):
        keep[i] = h.detach().float().clone()
        if len(keep) >= ns.layers:
            raise _Enough

    torch.set_num_threads(max(1, len(__import__("os").sched_getaffinity(0))))
    with torch.inference_mode():
        if ns.mode == "driver32":
            def after_layer(i, hs):
                keep[i] = hs[0].detach().float().clone()
                if len(keep) >= ns.layers:
                    raise _Enough

            try:
                ref_a.run(ns.checkpoint, [ref_a.Item(ns.item, ids)], "/dev/null", str(Path(ns.out).parent / "work-check"), after_layer=after_layer)
            except _Enough:
                pass
        else:
            if ns.mode == "bf16":
                sys.path.insert(0, "/home/ttuser/experiments/strata-deps/tt-metal")
                from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
                from models.demos.blackhole.qwen38_flash_next.config import Qwen38Placement
                from models.demos.blackhole.qwen38_flash_next.tt.model import Qwen38TextModelOracle
                ck = Qwen38Checkpoint(ns.checkpoint)
                oracle = Qwen38TextModelOracle(ck, Qwen38Placement(ck.config, (1, 4), (0, 1, 2, 3)))
            else:
                import ref_oracle
                oracle, _ = ref_oracle.load(ns.checkpoint)
            try:
                oracle.forward(torch.tensor([ids], dtype=torch.long), return_logits=False, layer_observer=lambda i, h, st, aux: done(i, h[0]))
            except _Enough:
                pass
    torch.save({"mode": ns.mode, "ids": ids, "layers": keep}, ns.out)
    print(f"{ns.mode}: saved {len(keep)} layers of {len(ids)} tokens to {ns.out}")
    return 0


def pearson(a, b) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def cmd_compare(ns) -> int:
    import torch
    a, b = torch.load(ns.a, weights_only=False), torch.load(ns.b, weights_only=False)
    if a["ids"] != b["ids"]:
        raise SystemExit("the two runs did not use the same tokens")
    worst = 1.0
    print(f"{a['mode']} vs {b['mode']}")
    for i in sorted(set(a["layers"]) & set(b["layers"])):
        x, y = a["layers"][i], b["layers"][i]
        p = pearson(x, y)
        rel = float((x - y).norm() / (y.norm() + 1e-30))
        worst = min(worst, p)
        print(f"  layer {i:2d}: pcc {p:.6f}  relative error {rel:.5f}")
    ok = worst >= ns.min_pcc
    print("PASS" if ok else f"FAIL: lowest pcc {worst:.6f} < {ns.min_pcc}")
    return 0 if ok else 1


def cmd_record_items(ns) -> int:
    rows = load_records(ns.record)
    with Path(ns.out).open("w") as f:
        for r in rows:
            gen = compared_tokens(r)
            f.write(json.dumps({"name": f"acceptance-{r['prompt']}", "ids": [int(t) for t in r["prompt_token_ids"]] + gen, "prompt_tokens": len(r["prompt_token_ids"])}) + "\n")
            print(f"{r['prompt']}: {len(r['prompt_token_ids'])} prompt + {len(gen)} greedy tokens")
    return 0


def cmd_record_agree(ns) -> int:
    segs = {s["name"]: s for s in json.loads(Path(ns.tsv + ".seg.json").read_text())["segments"]}
    lines = Path(ns.tsv).read_text().splitlines()
    ok = True
    for r in load_records(ns.record):
        name, n_prompt, expected = f"acceptance-{r['prompt']}", len(r["prompt_token_ids"]), compared_tokens(r)
        if name not in segs:
            raise SystemExit(f"{ns.tsv} has no segment {name} (score the items of `record-items` first)")
        seg = segs[name]
        rows = lines[seg["first_line"]:seg["end_line"]]
        agree, first_miss, details = 0, None, []
        for k, tok in enumerate(expected):
            f = rows[n_prompt - 1 + k].split("\t")
            argmax, target = int(f[3]), int(f[1])
            assert target == tok, f"{name} row {n_prompt - 1 + k}: the TSV target {target} is not the record's token {tok}"
            if argmax == tok:
                agree += 1
            else:
                first_miss = k if first_miss is None else first_miss
                details.append((k, tok, argmax, float(f[2]), float(f[4])))
        passed = agree >= ns.min_frac * len(expected)
        ok &= passed
        print(f"{r['prompt']}: Ref A top-1 equals the record's greedy token at {agree}/{len(expected)} positions; first miss: {first_miss}{'' if passed else '  <-- below the floor'}")
        for k, tok, am, lp_t, lp_a in details[:ns.show]:
            print(f"    token {k}: record {tok} (logp {lp_t:.3f}) vs Ref A {am} (logp {lp_a:.3f}), gap {lp_a - lp_t:.3f}")
    return 0 if ok else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("layers")
    s.add_argument("mode", choices=("bf16", "stock32", "driver32"))
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--items", required=True)
    s.add_argument("--item", required=True)
    s.add_argument("--tokens", type=int, default=64)
    s.add_argument("--layers", type=int, default=4)
    s.add_argument("--out", required=True)
    s = sub.add_parser("compare")
    s.add_argument("a")
    s.add_argument("b")
    s.add_argument("--min-pcc", type=float, default=0.99)
    s = sub.add_parser("record-items")
    s.add_argument("--record", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("record-agree")
    s.add_argument("--tsv", required=True)
    s.add_argument("--record", required=True)
    s.add_argument("--min-frac", type=float, default=0.94, help="the share of positions that must agree, per record (the 90 of 96 default)")
    s.add_argument("--show", type=int, default=5, help="misses to print per record")
    ns = p.parse_args(argv)
    return {"layers": cmd_layers, "compare": cmd_compare, "record-items": cmd_record_items, "record-agree": cmd_record_agree}[ns.cmd](ns)


if __name__ == "__main__":
    sys.exit(main())
