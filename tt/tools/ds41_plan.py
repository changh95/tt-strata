#!/usr/bin/env python3
"""Q-D D3-1: the static resident expert plan of the DeepSeek-V4.1-Flash engine (path A: BFP4 experts on the device, the rest on the
host CPU lane).

    ds41_plan.py [--profile data/dsv41/profile-2.00.bin] [--n 5869] [--layers 40] [--experts 384] --out PLAN.json

The plan is the --n (layer, expert) pairs with the most picks in Strata's shipped profile (little-endian uint32 tallies, [layers, 384],
40 model layers first, then DSpark rows, which are ignored), ranked over all layers together; ties go to the lower layer, then the
lower expert (a stable sort of the flat index, as tt/tools/ds41_routes.py ranks). 5,869 is D2-c's count of BFP4 experts that fit
the four chips' 29.21 GB a chip (docs/tt/deepseek-lab.md "D2-c"). The JSON:
    {"profile": name, "profile_sha256": hex, "n": N, "n_layers": L, "n_experts": E,
     "layers": [[experts of layer 0, ascending], ...], "counts": [per-layer count, ...]}
Both the converter (tt/lab/convert/convert_ds41.py: which experts become BFP4 strips) and the reference (`tt/ref/ds_ref.py --weights
device --resident PLAN`: which experts are BFP4-rounded) read this file, so the device and its judge hold the same experts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_PROFILE = ROOT / "data" / "dsv41" / "profile-2.00.bin"


def load_profile(path: Path, n_layers: int, n_experts: int) -> np.ndarray:
    a = np.fromfile(path, dtype="<u4")
    if a.size % n_experts or a.size // n_experts < n_layers:
        raise SystemExit(f"{path}: {a.size} tallies is not a whole number of {n_experts}-expert layers >= {n_layers}")
    return a.reshape(-1, n_experts)[:n_layers].astype(np.int64)


def make_plan(counts: np.ndarray, n: int) -> list[list[int]]:
    n_layers, n_experts = counts.shape
    if not 0 <= n <= counts.size:
        raise SystemExit(f"--n {n}: must be in 0..{counts.size}")
    top = np.argsort(-counts.reshape(-1), kind="stable")[:n]
    layers = [[] for _ in range(n_layers)]
    for f in sorted(int(x) for x in top):
        layers[f // n_experts].append(f % n_experts)
    return layers


def read_plan(path: str | Path) -> dict:
    """The plan JSON, checked: per-layer lists ascending, unique, in range, and summing to n."""
    p = json.loads(Path(path).read_text())
    L, E = int(p["n_layers"]), int(p["n_experts"])
    if len(p["layers"]) != L:
        raise ValueError(f"{path}: {len(p['layers'])} layer lists, n_layers {L}")
    for li, ex in enumerate(p["layers"]):
        if ex != sorted(set(ex)) or (ex and (ex[0] < 0 or ex[-1] >= E)):
            raise ValueError(f"{path}: layer {li}: experts must be ascending, unique and in 0..{E - 1}")
    if sum(len(x) for x in p["layers"]) != int(p["n"]):
        raise ValueError(f"{path}: the layer lists hold {sum(len(x) for x in p['layers'])} pairs, n is {p['n']}")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--profile", default=str(DEFAULT_PROFILE))
    ap.add_argument("--n", type=int, default=5869)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--experts", type=int, default=384)
    ap.add_argument("--out", required=True)
    ns = ap.parse_args(argv)
    prof = Path(ns.profile)
    counts = load_profile(prof, ns.layers, ns.experts)
    layers = make_plan(counts, ns.n)
    flat = counts.reshape(-1)
    held = int(sum(counts[li, e] for li, ex in enumerate(layers) for e in ex))
    plan = {"profile": prof.name, "profile_sha256": hashlib.sha256(prof.read_bytes()).hexdigest(), "n": ns.n, "n_layers": ns.layers,
            "n_experts": ns.experts, "layers": layers, "counts": [len(x) for x in layers]}
    Path(ns.out).write_text(json.dumps(plan, separators=(",", ":")) + "\n")
    c = plan["counts"]
    print(json.dumps({"out": ns.out, "n": ns.n, "profile_share": round(held / max(int(flat.sum()), 1), 4),
                      "per_layer": {"min": min(c), "max": max(c), "mean": round(sum(c) / len(c), 1)}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
