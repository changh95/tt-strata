#!/usr/bin/env python3
"""RP0 C1 and D4 on the CPU (docs/tt/prefill-redesign-plan.md §1): Ref A' (the Q2_0 pack's float32 CPU forward, tt/ref/ref_a.py) over speed
prompts, keeping two things the device prefill design needs. Nothing here opens a chip.

    prefill_cpu_stats.py --out STATS.json --work DIR [--prompts code-review-4000-r0,code-review-4000-r1] [--window 2048] [--tiles 32,64,128]

- **C1, QSA selection overlap.** Each QSA layer's per-row selection (`Qwen38DecoderLayerAux.selected_tokens`, demo `tt/layer.py:36-38, 123-132`)
  gives the union of the top-512 blocks over tiles of 32 / 64 / 128 consecutive rows. A tiled sparse attention loads the union of its rows'
  blocks once, so the union against 512 is the KV it reads per tile against one row's. Only rows past 2,051 count: below that every
  complete block is selected (dense attention is exact there).
- **D4, expert load per window.** The routing trace (`ref_a.run(routing_out=...)`) gives every layer's 10 experts per token. Per window of
  2,048 rows: tokens per expert (the hottest expert, how many exceed 64/128/256), and token-expert pairs per chip with the demo's
  ownership, expert e on chip e // 128 (`ttnn/moe.py:57, 263-267`).

The Ref A' oracle runs dense attention with a full [T, T] mask, so 32K prompts do not fit on the CPU. The 4K speed prompts give two
2,048-row windows each, and QSA rows up to 4K (about 1,000 complete blocks). C1 at 32K needs the device (the plan's RP3 measures it there).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "tools"))
sys.path.insert(0, str(ROOT / "tt" / "ref"))

EXPERTS, EXPERTS_PER_CHIP, CHIPS, TOP_K = 512, 128, 4, 10
BLOCK, BUDGET_BLOCKS = 4, 512                    # QSA: 4 tokens per compressed block, top-512 blocks = 2,048 tokens
SPARSE_FROM = BLOCK * BUDGET_BLOCKS + BLOCK - 1  # the first row with more than 512 complete blocks: (q + 1) // 4 > 512


def quantiles(values) -> dict:
    v = sorted(values)
    if not v:
        return {}
    pick = lambda q: v[min(len(v) - 1, int(round(q * (len(v) - 1))))]          # noqa: E731
    return {"n": len(v), "median": pick(0.5), "p90": pick(0.9), "max": v[-1], "min": v[0], "mean": round(sum(v) / len(v), 2)}


# ---- C1 ------------------------------------------------------------------------------------------------------------------------------------
def union_blocks(mask_rows, first_row: int) -> int:
    """Distinct complete blocks selected by any row of a tile. `mask_rows` [S, keys] (bool, a row's selected tokens); only the blocks
    complete for the tile's first row count, so the newest blocks inside the tile (and each row's incomplete tail) stay out."""
    import torch
    cut = ((first_row + 1) // BLOCK) * BLOCK
    tokens = torch.nonzero(mask_rows[:, :cut].any(dim=0), as_tuple=False).flatten()
    return int(torch.unique(tokens // BLOCK).numel())


def tile_unions(mask, tiles, start: int = SPARSE_FROM) -> dict:
    """{tile: [union blocks of each full tile of rows from `start`]} for one layer's [T, T] selection mask."""
    rows = mask.shape[0]
    out = {}
    for s in tiles:
        first = ((start + s - 1) // s) * s
        out[s] = [union_blocks(mask[r:r + s], r) for r in range(first, rows - s + 1, s)]
    return out


def selected_per_row(mask, start: int = SPARSE_FROM) -> list[int]:
    return [int(n) for n in mask[start:].sum(dim=1).tolist()]


# ---- D4 ------------------------------------------------------------------------------------------------------------------------------------
def window_load(indices, start: int, rows: int) -> dict:
    """One layer, one window: indices [T, 10] (expert ids)."""
    import torch
    e = indices[start:start + rows].long().reshape(-1)
    per_expert = torch.bincount(e, minlength=EXPERTS)
    per_chip = per_expert.reshape(CHIPS, EXPERTS_PER_CHIP).sum(dim=1)
    hot = sorted(per_expert.tolist(), reverse=True)
    pairs = int(e.numel())
    return {"rows": rows, "max_expert": hot[0], "top5": hot[:5], "experts_over": {str(k): int((per_expert > k).sum()) for k in (64, 128, 256)},
            "experts_used": int((per_expert > 0).sum()), "chip_pairs": per_chip.tolist(), "busiest_chip_share": round(max(per_chip.tolist()) / pairs, 4)}


def routing_windows(indices_by_layer, window: int) -> list[dict]:
    out = []
    tokens = indices_by_layer[0].shape[0]
    for layer, ind in enumerate(indices_by_layer):
        for start in range(0, tokens, window):
            rows = min(window, tokens - start)
            if rows < window // 2:                                   # a short tail window says little about a full slab
                continue
            out.append(dict(layer=layer, start=start, **window_load(ind, start, rows)))
    return out


def summarize_d4(rows: list[dict]) -> dict:
    full = [r for r in rows if r["rows"] >= 1024]
    return {"windows": len(full), "max_tokens_per_expert": quantiles([r["max_expert"] for r in full]),
            "experts_over_128": quantiles([r["experts_over"]["128"] for r in full]), "experts_over_256": quantiles([r["experts_over"]["256"] for r in full]),
            "experts_used": quantiles([r["experts_used"] for r in full]), "busiest_chip_share": quantiles([r["busiest_chip_share"] for r in full])}


def summarize_c1(per_layer: dict) -> dict:
    out = {}
    for s in sorted({s for v in per_layer.values() for s in v}, key=int):
        u = [x for v in per_layer.values() for x in v.get(s, [])]
        out[str(s)] = {"union_blocks": quantiles(u), "union_over_512": quantiles([round(x / BUDGET_BLOCKS, 3) for x in u]),
                       "kv_read_vs_per_row": quantiles([round(x / (BUDGET_BLOCKS * int(s)), 4) for x in u])}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True, help="ref_a's resumable work directory")
    ap.add_argument("--prompt-ids", default=str(Path(os.environ.get("STRATA_DATA", ROOT.parent / "strata-data")) / "ref" / "speed-prompts-code-review.jsonl"))
    ap.add_argument("--prompts", default="code-review-4000-r0,code-review-4000-r1")
    ap.add_argument("--pack", default=str(Path(os.environ.get("STRATA_DATA", ROOT.parent / "strata-data")) / "packs" / "ista-qwen3.8-flash-next-gsq-rco"))
    ap.add_argument("--pack-tier", default="Q2_0")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--tiles", default="32,64,128")
    ns = ap.parse_args(argv)
    import paths
    import ref_a
    import torch
    names = [n for n in ns.prompts.split(",") if n]
    prompts = {json.loads(l)["name"]: json.loads(l)["ids"] for l in Path(ns.prompt_ids).read_text().splitlines() if l.strip()}
    items = [ref_a.Item(n, prompts[n]) for n in names]
    tiles = [int(t) for t in ns.tiles.split(",")]
    c1: dict = {}                                                    # {item: {layer: {tile: [unions]}}}
    rows_selected: list[int] = []
    calls: dict = {}

    def prepare(layer_index: int, layer) -> None:
        original = layer.forward

        def forward(*a, **k):
            h, state, aux = original(*a, **k)
            k_item = calls.get(layer_index, 0)
            calls[layer_index] = k_item + 1
            sel = getattr(aux, "selected_tokens", None)
            if sel is not None:
                mask = sel[0, 0] if sel.dim() == 4 else sel
                mask = mask.bool() if mask.dtype == torch.bool else (mask == 0) if mask.is_floating_point() else mask.bool()
                c1.setdefault(names[k_item], {})[str(layer_index)] = tile_unions(mask, tiles)
                rows_selected.extend(selected_per_row(mask)[::64])
            return h, state, aux

        layer.forward = forward

    t0 = time.monotonic()
    routing_path = str(Path(ns.work) / "routing.pt")
    meta = ref_a.run(ns.checkpoint or str(paths.CHECKPOINT), items, str(Path(ns.work) / "ref.tsv"), ns.work, routing_out=routing_path,
                     prepare_layer=prepare, pack=(ns.pack, ns.pack_tier))
    routing = torch.load(routing_path, weights_only=False)
    d4_rows = []
    for name, per_layer in zip(routing["items"], routing["indices"]):
        d4_rows.extend(dict(item=name, **r) for r in routing_windows(per_layer, ns.window))
    per_layer_all = {f"{item}/{layer}": v for item, layers in c1.items() for layer, v in layers.items()}
    report = {"tool": "tt/tools/prefill_cpu_stats.py", "prompts": names, "tokens": [len(i.ids) for i in items], "ref_a": meta,
              "c1": {"tiles": tiles, "rows_from": SPARSE_FROM, "summary": summarize_c1(per_layer_all), "selected_tokens_per_row": quantiles(rows_selected),
                     "per_layer": {k: {str(s): quantiles(u) for s, u in v.items()} for k, v in per_layer_all.items()}},
              "d4": {"window": ns.window, "summary": summarize_d4(d4_rows), "windows": d4_rows},
              "wall_s": round(time.monotonic() - t0, 1)}
    Path(ns.out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"c1": report["c1"]["summary"], "d4": report["d4"]["summary"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
