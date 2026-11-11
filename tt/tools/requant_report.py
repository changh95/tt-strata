#!/usr/bin/env python3
"""Aggregate the JSON of requant_error.py into a table per tensor class (markdown). Device-free.

    python3 tt/tools/requant_report.py requant-error.json > table.md
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict


def aggregate(rows: list[dict]) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r["class"]].append(r)
    out = {}
    for cls, rs in by.items():
        d = {"n": len(rs), "types": sorted({r["pack_type"] for r in rs})}
        for key in ("bfp4_b.K", "bfp4_b.N", "bfp8_b.K", "bfp8_b.N"):
            vals = [r["measures"][key]["rel_err"] for r in rs if key in r["measures"]]
            d[key] = (sum(vals) / len(vals), max(vals)) if vals else None
        g = [r["measures"]["bfp4_b.K"]["gaussian_rel_err"] for r in rs if "bfp4_b.K" in r["measures"]]
        z = [r["measures"]["bfp4_b.K"]["zeroed"] for r in rs if "bfp4_b.K" in r["measures"]]
        d["gauss4"] = sum(g) / len(g) if g else None
        d["zeroed4"] = sum(z) / len(z) if z else None
        out[cls] = d
    return out


def render(agg: dict) -> str:
    f = lambda v: "n/a" if v is None else f"{100 * v[0]:.1f}% ({100 * v[1]:.1f}%)"
    lines = ["| class | tensors | pack types | bfp4_b, groups along K: mean (max) | bfp4_b, along N | bfp8_b, along K | bfp8_b, along N | bfp4_b on a Gaussian | zeroed by bfp4_b |",
             "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for cls in sorted(agg):
        d = agg[cls]
        lines.append(f"| {cls} | {d['n']} | {', '.join(d['types'])} | {f(d['bfp4_b.K'])} | {f(d['bfp4_b.N'])} | {f(d['bfp8_b.K'])} | {f(d['bfp8_b.N'])} | "
                     f"{100 * d['gauss4']:.1f}% | {100 * d['zeroed4']:.1f}% |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    rows = json.load(open((argv or sys.argv[1:])[0]))["rows"]
    print(render(aggregate(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
