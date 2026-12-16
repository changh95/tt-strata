#!/usr/bin/env python3
"""Q-D D4a: DeepSeek's short-prompt threshold, measured through the serving engine: each prompt's prompt time (DONE's prompt_ms: the
prompt read and the first token computed) with every prompt through decode (`--lab-prefill-min -1`) and with every prompt through the
prefill (`--lab-prefill-min 1`), one engine start each.

    ds41_threshold.py --config cfg.json --prompts prompts.jsonl --out report.json

The report: per prompt (name, tokens) both times; the break-even (the smallest measured length where the prefill is faster) and a
suggested --lab-prefill-min (that length's positions before the last, rounded down to 32).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "tools"))
import engine_smoke as S  # noqa: E402
import lab_streams as LS  # noqa: E402


def with_prefill_min(args: list[str], value: int) -> list[str]:
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
            continue
        if a == "--lab-prefill-min":
            skip = True
            continue
        out.append(a)
    return out + ["--lab-prefill-min", str(value)]


def run(cfg: dict, args: list[str], prompts: list[dict], err: Path, ready_timeout: float) -> dict:
    eng = S.Engine(cfg["exe"], args, cfg["cwd"], err, cfg.get("env"))
    t0 = time.monotonic()
    info, why = LS.wait_ready(eng, ready_timeout)
    out = {"ready_s": round(time.monotonic() - t0, 1), "prompts": {}}
    if why:
        out["error"] = why
        return out
    for p in prompts:
        r = eng.gen(p["prompt_ids"], 1, timeout=7200.0)
        out["prompts"][p["name"]] = {"tokens": len(p["prompt_ids"]), "prompt_ms": float(r["done"][3]) if r["done"] else None, "err": r["err"]}
    eng.send("QUIT")
    try:
        out["rc"] = eng.p.wait(timeout=300)
    except Exception:                                    # noqa: BLE001
        out["rc"] = None
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--prompts", required=True, help="JSONL of {name, prompt_ids}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ready-timeout", type=float, default=1800.0)
    ns = ap.parse_args(argv)
    cfg = json.loads(Path(ns.config).read_text())
    prompts = [json.loads(x) for x in Path(ns.prompts).read_text().splitlines() if x.strip()]
    out = Path(ns.out)
    rep = {"decode": run(cfg, with_prefill_min(cfg["args"], -1), prompts, out.with_suffix(".decode.err"), ns.ready_timeout),
           "prefill": run(cfg, with_prefill_min(cfg["args"], 1), prompts, out.with_suffix(".prefill.err"), ns.ready_timeout)}
    rows, even = [], None
    for p in prompts:
        d = rep["decode"]["prompts"].get(p["name"], {}).get("prompt_ms")
        f = rep["prefill"]["prompts"].get(p["name"], {}).get("prompt_ms")
        rows.append({"name": p["name"], "tokens": len(p["prompt_ids"]), "decode_ms": d, "prefill_ms": f})
        if d is not None and f is not None and f < d and even is None:
            even = len(p["prompt_ids"])
    rep["rows"] = rows
    rep["break_even_tokens"] = even
    rep["suggested_prefill_min"] = ((even - 1) // 32) * 32 if even else None
    rep["pass"] = all(r["decode_ms"] is not None and r["prefill_ms"] is not None for r in rows)
    out.write_text(json.dumps(rep, indent=1))
    for r in rows:
        print(f"{r['name']}: {r['tokens']} tokens, decode {r['decode_ms']} ms, prefill {r['prefill_ms']} ms")
    print(f"break-even at {even} tokens; suggested --lab-prefill-min {rep['suggested_prefill_min']}")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
