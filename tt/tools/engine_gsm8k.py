#!/usr/bin/env python3
"""GSM8K-50 through our engine (gate G7, docs/tt/gates.md): the items of `tt/ref/gsm8k.py build` go to the engine as token ids, greedy, and the generated ids are written
for `tt/ref/gsm8k.py score`. Starts the engine from a run-config the way Strata's server does (the engine opens the chips of its profile); standard library only.

    tt/tools/engine_gsm8k.py --config cfg.json --items gsm8k50.items.jsonl --out answers.jsonl [--max-new 1024] [--limit N] [--concurrent N]
    python3 tt/ref/gsm8k.py score --items gsm8k50.items.jsonl --answers answers.jsonl

`--concurrent N` (Q-L C1, gate C1-3): the engine runs N users (`--batch N`, READY ... multi=N) and N items are always in flight, as N
clients would keep them: a new one goes out as soon as one ends. The answers are written in item order.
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
from lab_streams import concurrent_args  # noqa: E402


def run_concurrent(eng, items: list[dict], n: int, max_new: int, context: int, timeout: float) -> list[dict]:
    """Every item through a multi-mode engine with n requests in flight (rid = item index + 1); answers in item order."""
    answers: dict[int, dict] = {}
    toks: dict[int, list[int]] = {}
    t_sent: dict[int, float] = {}
    nxt = 0
    t0 = time.monotonic()

    def send(i: int) -> None:
        ids = items[i]["ids"]
        rid = i + 1
        toks[rid] = []
        t_sent[rid] = time.monotonic()
        eng.send(f"GEN {min(max_new, context - 8 - len(ids))} rid={rid} {','.join(map(str, ids))}")

    while nxt < len(items) and nxt < n:
        send(nxt)
        nxt += 1
    while len(answers) < len(items):
        item = eng.get(timeout)
        if item == "timeout":
            raise RuntimeError(f"no line for {timeout:.0f} s ({len(answers)} of {len(items)} answered)")
        if item is None:
            raise RuntimeError(f"the engine closed stdout (rc {eng.p.poll()})")
        head, _, rest = item[1].partition(" ")
        f = rest.split()
        if head not in ("T", "DONE", "ERR") or not f or not f[0].isdigit() or int(f[0]) not in toks:
            continue
        rid = int(f[0])
        if head == "T":
            toks[rid].append(int(f[1]))
            continue
        if head == "ERR":
            raise RuntimeError(f"rid {rid} ({items[rid - 1]['name']}): {item[1]}")
        answers[rid] = {"name": items[rid - 1]["name"], "token_ids": toks.pop(rid), "finish": f[5]}
        print(f"[gsm8k] {items[rid - 1]['name']}: {len(answers[rid]['token_ids'])} tokens, finish {f[5]}, "
              f"{time.monotonic() - t_sent[rid]:.1f} s in flight, {time.monotonic() - t0:.0f} s elapsed", flush=True)
        if nxt < len(items):
            send(nxt)
            nxt += 1
    return [answers[i + 1] for i in range(len(items))]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ready-timeout", type=float, default=3600.0)
    ap.add_argument("--concurrent", type=int, default=0, metavar="N", help="N users, N items in flight (2..8; 0 = one at a time)")
    ns = ap.parse_args(argv)
    if ns.concurrent and not 2 <= ns.concurrent <= 8:
        ap.error("--concurrent N needs 2..8 users")
    cfg = json.load(open(ns.config))
    items = [json.loads(l) for l in open(ns.items) if l.strip()][: ns.limit]
    out = Path(ns.out)
    args = concurrent_args(cfg["args"], ns.concurrent) if ns.concurrent else cfg["args"]
    eng = Engine(cfg["exe"], args, cfg.get("cwd") or ".", out.with_suffix(".engine.err"), cfg.get("env"))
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
                ready = item[1]
                break
        t0 = time.monotonic()
        if ns.concurrent:
            if f"multi={ns.concurrent}" not in ready.split():
                print(f"[gsm8k] the engine did not answer READY ... multi={ns.concurrent}: {ready}", flush=True)
                return 1
            context = int(ready.split()[1])
            try:
                answers = run_concurrent(eng, items, ns.concurrent, ns.max_new, context, 900.0)
            except RuntimeError as e:
                print(f"[gsm8k] {e}", flush=True)
                return 1
            with out.open("w") as f:
                for a in answers:
                    f.write(json.dumps(a) + "\n")
            print(f"[gsm8k] {len(answers)} items, {ns.concurrent} in flight, {time.monotonic() - t0:.0f} s", flush=True)
        else:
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
