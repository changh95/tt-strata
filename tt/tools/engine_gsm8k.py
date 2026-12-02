#!/usr/bin/env python3
"""GSM8K-50 through our engine (gate G7, docs/tt/gates.md): the items of `tt/ref/gsm8k.py build` go to the engine as token ids, greedy, and the generated ids are written
for `tt/ref/gsm8k.py score`. Starts the engine from a run-config the way Strata's server does (the engine opens the chips of its profile); standard library only.

    tt/tools/engine_gsm8k.py --config cfg.json --items gsm8k50.items.jsonl --out answers.jsonl [--max-new 1024] [--limit N]
    python3 tt/ref/gsm8k.py score --items gsm8k50.items.jsonl --answers answers.jsonl
"""
from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "tools"))
from engine_smoke import Engine  # noqa: E402


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ready-timeout", type=float, default=3600.0)
    ns = ap.parse_args(argv)
    cfg = json.load(open(ns.config))
    items = [json.loads(l) for l in open(ns.items) if l.strip()][: ns.limit]
    out = Path(ns.out)
    eng = Engine(cfg["exe"], cfg["args"], cfg.get("cwd") or ".", out.with_suffix(".engine.err"), cfg.get("env"))
    rc = 1
    try:
        deadline = time.monotonic() + ns.ready_timeout
        while True:
            item = eng.get(max(0.1, deadline - time.monotonic()))
            if item is None or item == "timeout" or time.monotonic() > deadline:
                print("[gsm8k] the engine did not become ready", flush=True)
                return 1
            if item[1].startswith("READY"):
                print(f"[gsm8k] {item[1]}", flush=True)
                break
        t0 = time.monotonic()
        with out.open("w") as f:
            for i, it in enumerate(items):
                ids = it["ids"]
                r = eng.gen(ids, min(ns.max_new, 32704 - 8 - len(ids)), timeout=900.0)
                if r["err"] or r["done"] is None:
                    print(f"[gsm8k] {it['name']}: failed: {r['err']}", flush=True)
                    return 1
                f.write(json.dumps({"name": it["name"], "token_ids": r["tokens"], "finish": r["done"][5]}) + "\n")
                f.flush()
                print(f"[gsm8k] {it['name']}: {len(r['tokens'])} tokens, finish {r['done'][5]}, {time.monotonic() - t0:.0f} s elapsed", flush=True)
        eng.send("QUIT")
        rc = 0
        try:
            erc = eng.p.wait(timeout=300)
        except subprocess.TimeoutExpired:
            erc = None
        print(f"[gsm8k] engine exit code {erc}", flush=True)
        rc = 0 if erc == 0 else 1
    finally:
        if eng.p.poll() is None:
            eng.p.send_signal(signal.SIGTERM)                                    # graceful: the engine closes the mesh; never SIGKILL a process that holds the chips
            try:
                eng.p.wait(timeout=300)
            except subprocess.TimeoutExpired:
                print("[gsm8k] the engine did not exit 300 s after SIGTERM: leaving it; report", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
