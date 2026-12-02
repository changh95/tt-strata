#!/usr/bin/env python3
"""One table from `engine_speed.py run` results and their thermal logs (P1). Standard library only.

    speed_report.py --base base.json [--name base] VARIANT.json [...]  [--json out.json]

For every run of every result: prompt and output tok/s (the server's formula), the drafts accepted / offered (MTP), the hottest chip and the lowest
AICLK of any chip inside that run's wall-clock window (from `<result>.thermal.jsonl` next to the result, tt/tools/thermal_log.py), and the greedy
agreement with the same prompt in the base result: the share of identical tokens and the first index where the streams differ (ADR-018).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thermal_log as T  # noqa: E402


def agreement(a: list[int], b: list[int]) -> tuple[float | None, int | None]:
    n = min(len(a), len(b))
    if n == 0:
        return None, None
    first = next((i for i in range(n) if a[i] != b[i]), None)
    same = sum(1 for i in range(n) if a[i] == b[i])
    return round(same / n, 4), first


def rows(result: Path, base: dict[str, list[int]] | None) -> list[dict]:
    r = json.loads(result.read_text())
    therm = result.with_suffix(".thermal.jsonl")
    samples = T.load(therm) if therm.exists() else []
    out = []
    for run in r.get("runs", []):
        row = {"variant": result.stem, "name": run["name"], "length": run["length"], "prompt_tps": run.get("prompt_per_second"),
               "output_tps": run.get("predicted_per_second"), "generated": run.get("predicted_n"),
               "drafts": f"{run.get('draft_n_accepted', run.get('drafts_accepted', 0))}/{run.get('draft_n', run.get('drafts_offered', 0))}"}
        if samples and run.get("t_start"):
            s = T.summarize(samples, run["t_start"], run["t_end"])
            ch = s["chips"].values()
            row["temp_max_c"] = max((c["temp_max_c"] for c in ch if c["temp_max_c"] is not None), default=None)
            row["aiclk_min_mhz"] = min((c["aiclk_min_mhz"] for c in ch if c["aiclk_min_mhz"] is not None), default=None)
            row["cpu_max_c"] = s["cpu_tctl_max_c"]
        if base is not None and run.get("tokens") and run["name"] in base:
            row["agree"], row["first_diff"] = agreement(run["tokens"], base[run["name"]])
        out.append(row)
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("results", nargs="+")
    ap.add_argument("--base", help="the result whose token streams are the reference (greedy, MTP off)")
    ap.add_argument("--json")
    ns = ap.parse_args(argv)
    base = None
    if ns.base:
        base = {x["name"]: x.get("tokens") or [] for x in json.loads(Path(ns.base).read_text()).get("runs", [])}
    table = [row for f in ns.results for row in rows(Path(f), base)]
    cols = ["variant", "name", "prompt_tps", "output_tps", "drafts", "agree", "first_diff", "temp_max_c", "aiclk_min_mhz", "cpu_max_c"]
    print(" | ".join(cols))
    for row in table:
        print(" | ".join(str(row.get(c, "")) for c in cols))
    if ns.json:
        Path(ns.json).write_text(json.dumps(table, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
