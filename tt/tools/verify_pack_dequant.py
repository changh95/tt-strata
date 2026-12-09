#!/usr/bin/env python3
"""Check Strata's dequantizers on REAL tensors of the pack: for every type in it, a small sample of a real tensor, dequantized with Strata's C code and with the
independent gguf-py (Q2_0: the numpy formula of the documented layout). Reports finiteness and basic statistics. Device-free; reads a few MB of the pack.

    python3 tt/tools/verify_pack_dequant.py PACK_DIR OUT_JSON
"""
from __future__ import annotations

import glob
import json
import sys

import numpy as np

import dequant
import gguf_header as gh

SAMPLE_ELEMENTS = 64 * 1024                      # per tensor, from the start (a multiple of every block size)


def oracle(type_name: str, raw: bytes, n: int):
    if type_name == "Q2_0":
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
        d = blocks[:, :2].copy().view("<f2").astype(np.float32).reshape(-1, 1)
        j = np.arange(64)
        return (((blocks[:, 2:][:, j // 4] >> (2 * (j % 4))) & 3).astype(np.int32) - 1) * d
    from gguf import GGMLQuantizationType as Q
    from gguf import quants as gq
    qt = {"Q4_0": Q.Q4_0, "Q5_0": Q.Q5_0, "Q8_0": Q.Q8_0, "Q3_K": Q.Q3_K, "Q4_K": Q.Q4_K, "Q5_K": Q.Q5_K, "Q6_K": Q.Q6_K,
          "IQ2_XS": Q.IQ2_XS, "IQ3_XXS": Q.IQ3_XXS, "IQ3_S": Q.IQ3_S, "IQ4_NL": Q.IQ4_NL, "IQ4_XS": Q.IQ4_XS}.get(type_name)
    if qt is None:
        return None
    tsize = next(t[2] for t in gh.TYPES.values() if t[0] == type_name)
    return gq.dequantize(np.frombuffer(raw, dtype=np.uint8).reshape(-1, tsize), qt)


def main(argv=None) -> int:
    pack, out = (argv or sys.argv[1:])[:2]
    results, bad = [], 0
    for path in sorted(glob.glob(f"{pack}/*.gguf")):
        h = gh.read_header(path)
        seen = {}
        for t in h["tensors"]:                       # the first tensor of each type that is large enough for the sample
            n_el = 1
            for d in t["ne"]:
                n_el *= d
            if t["type_name"] in seen or n_el < SAMPLE_ELEMENTS:
                continue
            seen[t["type_name"]] = t
        for tname, t in sorted(seen.items()):
            blck = gh.TYPES[t["type"]][1]
            n = SAMPLE_ELEMENTS - SAMPLE_ELEMENTS % blck
            ours = dequant.read_range(path, h, t, 0, n) if tname in dequant.FUNCS or tname in ("F32", "F16", "BF16") else None
            if ours is None:
                bad += 1
                results.append({"file": h["path"], "tensor": t["name"], "type": tname, "error": "unsupported quant type"})
                print(f"{tname:<7} {t['name']:<36} UNSUPPORTED quant type")
                continue
            tsize = gh.TYPES[t["type"]][2]
            with open(path, "rb") as f:
                f.seek(h["data_offset"] + t["offset"])
                raw = f.read(n // blck * tsize) if blck > 1 else b""
            ref = oracle(tname, raw, n) if raw else None
            diff = float(np.max(np.abs(ours - ref.reshape(-1)))) if ref is not None else None
            row = {"file": h["path"], "tensor": t["name"], "type": tname, "elements_sampled": n, "finite": bool(np.isfinite(ours).all()),
                   "mean": float(ours.mean()), "std": float(ours.std()), "min": float(ours.min()), "max": float(ours.max()),
                   "max_abs_diff_vs_independent": diff}
            if not row["finite"] or (diff is not None and diff > 1e-6):
                bad += 1
            results.append(row)
            print(f"{tname:<7} {t['name']:<36} finite={row['finite']} mean={row['mean']:+.5f} std={row['std']:.5f} range=[{row['min']:+.3f},{row['max']:+.3f}] "
                  f"max|diff| vs independent = {diff}")
    json.dump(results, open(out, "w"), indent=1)
    print(f"{len(results)} types checked, problems: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
