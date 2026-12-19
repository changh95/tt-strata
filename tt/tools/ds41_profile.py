#!/usr/bin/env python3
"""DeepSeek D5-0: `tt-lab ds41-run --profile --profile-out FILE` rows -> Markdown tables (docs/tt/deepseek-lab.md "D5-0").

    ds41_profile.py FILE [--name NAME] [--layers]

Each row is one prompt: the prefill's accumulator (chip 0's root bins [41 rows][32 stages] in device cycles, summed over the prompt's
chunks; chip 0's helper bins [112][16]) and the decode's, bucketed by position. Times are scaled to the host's wall time of the
commands (ms = cycles x host_ms / device cycles), so a throttled chip does not skew them. Prints, per prompt:
  - prefill: seconds a chunk per stage (all layers), its share, and the cold tasks' split over chip 0's helpers;
  - decode: ms a token per stage for each position bucket, and the CPU lane's host-side split;
  - --layers: the per-layer ms of the attention and MoE stages (which layers carry them).
Standard library only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def stage_totals(acc: dict, stages: list[str], rows: int, nst: int) -> list[tuple[str, int]]:
    """(stage, cycles summed over the rows) in stage order."""
    b = acc["bins"]
    return [(name, sum(b[r * nst + s] for r in range(rows))) for s, name in enumerate(stages)]


def ms_per_cycle(acc: dict) -> float:
    return acc["host_ms"] / acc["dev_cycles"] if acc.get("dev_cycles") else 0.0


def table(acc: dict, stages: list[str], rows: int, nst: int, unit: str) -> list[str]:
    """Stages largest first: time per command (ms; s for a prefill chunk), share of the command's cycles."""
    n = acc["n"]
    k = ms_per_cycle(acc)
    tot = stage_totals(acc, stages, rows, nst)
    marked = sum(c for _, c in tot)
    scale = 1e-3 if unit == "s" else 1.0
    out = [f"| stage | {unit} a {'chunk' if unit == 's' else 'token'} | share |", "| --- | --- | --- |"]
    for name, c in sorted(tot, key=lambda x: -x[1]):
        if c == 0:
            continue
        out.append(f"| {name} | {c * k / n * scale:.3f} | {100.0 * c / acc['dev_cycles']:.1f}% |")
    out.append(f"| (unmarked) | {(acc['dev_cycles'] - marked) * k / n * scale:.3f} | {100.0 * (acc['dev_cycles'] - marked) / acc['dev_cycles']:.1f}% |")
    out.append(f"| **total** | **{acc['host_ms'] / n * scale:.3f}** | 100% |")
    return out


def helper_summary(acc: dict, names: list[str], per: int) -> list[str]:
    """The cold tasks over chip 0's helpers: tasks, and for each part the mean and max seconds a chunk (busy imbalance)."""
    hb = acc.get("hbins") or []
    if not hb:
        return []
    nh = len(hb) // per
    k = ms_per_cycle(acc) * 1e-3 / max(acc["n"], 1)
    idx = {n: i for i, n in enumerate(names)}
    out = ["| cold part | mean s a chunk (helper) | max s a chunk (helper) |", "| --- | --- | --- |"]
    for stage in ("b2", "d2"):
        tasks = [hb[h * per + idx[f"{stage}_tasks"]] for h in range(nh)]
        out.append(f"| {stage} tasks | {sum(tasks) / max(acc['n'], 1):.1f} in all | {max(tasks) / max(acc['n'], 1):.1f} on one helper |")
        busy = [0] * nh
        for part in ("xload", "pull", "decode", "fpu", "tail"):
            v = [hb[h * per + idx[f"{stage}_{part}"]] for h in range(nh)]
            busy = [a + b for a, b in zip(busy, v)]
            out.append(f"| {stage} {part} | {sum(v) / nh * k:.3f} | {max(v) * k:.3f} |")
        out.append(f"| {stage} busy | {sum(busy) / nh * k:.3f} | {max(busy) * k:.3f} |")
    lst = [hb[h * per + idx["list"]] for h in range(nh)]
    out.append(f"| lists | {sum(lst) / nh * k:.3f} | {max(lst) * k:.3f} |")
    return out


def per_layer(acc: dict, stages: list[str], rows: int, nst: int, picks: list[str], scale: float) -> list[str]:
    k = ms_per_cycle(acc) * scale / max(acc["n"], 1)
    b = acc["bins"]
    sel = [(s, n) for s, n in enumerate(stages) if n in picks]
    out = ["| layer | " + " | ".join(n for _, n in sel) + " |", "| --- |" + " --- |" * len(sel)]
    for r in range(rows - 1):
        out.append(f"| {r} | " + " | ".join(f"{b[r * nst + s] * k:.3f}" for s, _ in sel) + " |")
    return out


def report(row: dict, layers: bool) -> str:
    rows, nst, per = row["rows"], row["stages"], row["hbins_per_helper"]
    out = [f"### {row['name']}: {row['n_prompt']} prompt tokens, {row['n_gen']} generated"]
    pf = row["prefill"]
    if pf["n"]:
        out += ["", f"Prefill: {pf['n']} chunk(s), {pf['host_ms'] / 1e3:.1f} s on the host, "
                f"{pf['dev_cycles'] / (pf['host_ms'] * 1e3):.0f} MHz implied.", ""]
        out += table(pf, row["pf_stages"], rows, nst, "s")
        hs = helper_summary(pf, row["helper_bins"], per)
        if hs:
            out += ["", "Cold tasks, chip 0's helpers:", ""] + hs
        if layers:
            out += ["", "Prefill per layer (s a chunk):", ""]
            out += per_layer(pf, row["pf_stages"], rows, nst, ["att_kv", "att_sel", "att_core", "moe_b2_cold", "moe_d2_cold", "mhc_pre_a"], 1e-3)
    for d in row["decode"]:
        a = d["acc"]
        if not a["n"]:
            continue
        out += ["", f"Decode, positions from {d['from']}: {a['n']} tokens, {a['host_ms'] / a['n']:.1f} ms a token, "
                f"{a['dev_cycles'] / (a['host_ms'] * 1e3):.0f} MHz implied.", ""]
        out += table(a, row["dec_stages"], rows, nst, "ms")
        if a["lane_records"]:
            n = a["n"]
            out += ["", f"CPU lane (host): {a['lane_records'] / n:.2f} records and {a['lane_experts'] / n:.2f} experts a token; "
                    f"{a['lane_ms'] / n:.2f} ms a token (x read {a['lane_read_ms'] / n:.2f}, compute {a['lane_compute_ms'] / n:.2f}, "
                    f"write-back {a['lane_write_ms'] / n:.2f})."]
        if layers:
            out += ["", "Decode per layer (ms a token):", ""]
            out += per_layer(a, row["dec_stages"], rows, nst, ["a3b_score", "a3b_radix", "a3b_merge", "a4_partials", "m5_lane_wait"], 1.0)
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("file")
    ap.add_argument("--name", default=None, help="only this prompt")
    ap.add_argument("--layers", action="store_true", help="per-layer tables too")
    ns = ap.parse_args(argv)
    rows = [json.loads(x) for x in Path(ns.file).read_text().splitlines() if x.strip()]
    for r in rows:
        if ns.name and r["name"] != ns.name:
            continue
        sys.stdout.write(report(r, ns.layers) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
