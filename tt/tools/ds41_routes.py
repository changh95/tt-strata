#!/usr/bin/env python3
"""Q-D D2-e: how many routed-expert picks a static resident set of DeepSeek-V4.1-Flash experts would serve.

    ds41_routes.py ROUTES.npz [ROUTES2.npz ...] [--sizes 2000,3000,5869,8000,13585] [--profile FILE] [--out FILE.json]

ROUTES files come from `ds_ref.py logits --routes` (one [positions, 6] int16 array a layer: every position's routed experts). Each
file is one sample. For each sample S and each resident-set size N, the set is the N most picked (layer, expert) pairs of a ranking
sample R (pairs ranked over all layers together, ties broken by layer then expert), and the hit rate is the share of S's picks inside
it:
- in-sample (R = S): an upper bound, the set fitted to the very prompts it serves;
- cross-sample (R = the other files together): a set fitted to other prompts, closer to what a fixed device set would see.
- profile (with --profile): R = Strata's shipped hot-expert tallies (`data/dsv41/profile-2.00.bin`: little-endian uint32 pick counts,
  [layers, 384] with 40 model layers first; the 3 DSpark rows after them are ignored), counted by Strata over its own prompts.
Sizes 5,869 and 13,585 are D2-c's path A (BFP4) and path B (IQ codes) resident counts. Also per sample: picks, distinct pairs used,
the most and least loaded layer, and how concentrated each layer is (share of picks in its top 10% of experts).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

N_EXPERTS = 384


def load(path: str) -> np.ndarray:
    """[layers, experts] pick counts."""
    z = np.load(path)
    layers = sorted(k for k in z.files if k.startswith("layer_"))
    counts = np.zeros((len(layers), N_EXPERTS), dtype=np.int64)
    for i, k in enumerate(layers):
        a = z[k].astype(np.int64).reshape(-1)
        counts[i] = np.bincount(a, minlength=N_EXPERTS)[:N_EXPERTS]
    return counts


def load_profile(path: str, n_layers: int) -> np.ndarray:
    """[n_layers, experts] pick counts from a raw tally file (uint32, layer-major, at least n_layers x 384 entries)."""
    a = np.fromfile(path, dtype="<u4")
    if a.size % N_EXPERTS or a.size // N_EXPERTS < n_layers:
        raise SystemExit(f"{path}: {a.size} tallies is not a whole number of {N_EXPERTS}-expert layers >= {n_layers}")
    return a.reshape(-1, N_EXPERTS)[:n_layers].astype(np.int64)


def ranked(counts: np.ndarray) -> np.ndarray:
    """Flat (layer * 384 + expert) indices, most picked first; ties by index (stable)."""
    flat = counts.reshape(-1)
    return np.argsort(-flat, kind="stable")


def hit_rate(rank: np.ndarray, counts: np.ndarray, n: int) -> float:
    flat = counts.reshape(-1)
    return float(flat[rank[:n]].sum() / flat.sum())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("routes", nargs="+")
    p.add_argument("--sizes", default="1000,2000,3000,4000,5869,8000,10000,13585")
    p.add_argument("--profile", help="raw uint32 tally file (Strata's profile-2.00.bin) as a further ranking")
    p.add_argument("--out")
    ns = p.parse_args(argv)
    sizes = [int(x) for x in ns.sizes.split(",")]
    samples = {Path(r).stem: load(r) for r in ns.routes}
    res = {"sizes": sizes, "samples": {}}
    prof = None
    if ns.profile:
        n_layers = {c.shape[0] for c in samples.values()}
        if len(n_layers) != 1:
            raise SystemExit(f"routes files disagree on the layer count: {sorted(n_layers)}")
        prof = load_profile(ns.profile, n_layers.pop())
        res["profile"] = {"path": Path(ns.profile).name, "picks": int(prof.sum()), "positions": int(prof[0].sum() // 6),
                          "pairs_used": int((prof > 0).sum())}
        print(json.dumps({"profile": res["profile"]}))
    for name, c in samples.items():
        others = [v for k, v in samples.items() if k != name]
        per_layer = c.sum(1)
        top10 = [float(np.sort(row)[::-1][: N_EXPERTS // 10].sum() / max(row.sum(), 1)) for row in c]
        s = {"positions": int(per_layer[0] // 6), "picks": int(c.sum()), "pairs_used": int((c > 0).sum()),
             "pairs_total": int(c.size), "layer_top10pct_share": {"min": round(min(top10), 3), "mean": round(float(np.mean(top10)), 3),
                                                                  "max": round(max(top10), 3)},
             "in_sample": {n: round(hit_rate(ranked(c), c, n), 4) for n in sizes}}
        if others:
            s["cross_sample"] = {n: round(hit_rate(ranked(sum(others)), c, n), 4) for n in sizes}
        if prof is not None:
            s["profile"] = {n: round(hit_rate(ranked(prof), c, n), 4) for n in sizes}
        res["samples"][name] = s
        print(json.dumps({name: s}))
    if ns.out:
        Path(ns.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
