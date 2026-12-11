#!/usr/bin/env python3
"""How long decoding users stop while a long prompt is admitted (Q-L C1 gate C1-6, reported; decides whether C3 is worth doing).

    stall_check.py --config RUN_CONFIG.json --out stall.json [--users 4] [--decoders 3] [--long 32768] [--prompts FILE]

Starts the engine with --users slots (multi/rid dialect, READY ... multi=N). --decoders requests with short prompts (the records'
first prompts) decode up to 1,024 tokens each; once every one of them has streamed --warm tokens, a request with a --long-token
prompt (the first record's prompt tiled) arrives. Per decoder the report has the largest gap between two of its T lines before the long
request arrived, the largest gap after it, and the long request's first-token time; the stall is the largest gap after arrival.
Run it with nothing else on the chips, under tt/tools/thermal_log.py.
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
import paths  # noqa: E402


def gaps(times: list[float]) -> list[float]:
    return [b - a for a, b in zip(times, times[1:])]


def summarize(t_tokens: dict[int, list[float]], t_long_sent: float, decoders: list[int]) -> dict:
    """Per decoder: the largest inter-token gap before and after the long request was sent (seconds)."""
    out = {}
    for rid in decoders:
        ts = t_tokens.get(rid, [])
        before = [t for t in ts if t <= t_long_sent]
        after_from = before[-1:] + [t for t in ts if t > t_long_sent]
        gb, ga = gaps(before), gaps(after_from)
        out[rid] = {"tokens": len(ts), "max_gap_before_s": round(max(gb), 4) if gb else None,
                    "median_gap_before_s": round(sorted(gb)[len(gb) // 2], 4) if gb else None,
                    "max_gap_after_s": round(max(ga), 4) if ga else None}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--users", type=int, default=4)
    ap.add_argument("--decoders", type=int, default=3)
    ap.add_argument("--long", type=int, default=32768)
    ap.add_argument("--warm", type=int, default=32, help="tokens every decoder streams before the long request is sent")
    ap.add_argument("--prompts", default=str(paths.ACCEPTANCE_RECORDS))
    ap.add_argument("--ready-timeout", type=float, default=1800.0)
    ap.add_argument("--timeout", type=float, default=900.0)
    ns = ap.parse_args(argv)
    if not 1 <= ns.decoders < ns.users <= 8:
        ap.error("need 1 <= decoders < users <= 8")
    cfg = json.loads(Path(ns.config).read_text())
    prompts = LS.read_prompts(Path(ns.prompts))
    out = Path(ns.out)
    eng = S.Engine(cfg["exe"], LS.concurrent_args(cfg.get("args", []), ns.users), cfg.get("cwd") or ".", out.with_suffix(".engine.err"),
                   cfg.get("env"))
    doc: dict = {"users": ns.users, "decoders": ns.decoders, "long": ns.long, "errors": []}
    try:
        info, why = LS.wait_ready(eng, ns.ready_timeout)
        doc["info"] = info
        if why is not None:
            raise RuntimeError(why)
        decoders = list(range(1, ns.decoders + 1))
        long_rid = ns.decoders + 1
        for k, rid in enumerate(decoders):
            ids = prompts[(k + 1) % len(prompts)]["prompt_token_ids"]
            eng.send(f"GEN 1024 rid={rid} {','.join(map(str, ids))}")
        src = prompts[0]["prompt_token_ids"]
        long_ids = [src[i % len(src)] for i in range(ns.long)]
        t_tok: dict[int, list[float]] = {r: [] for r in decoders + [long_rid]}
        done: dict[int, list[str]] = {}
        t_long_sent = None
        deadline = time.monotonic() + ns.timeout
        while len(done) < len(decoders) + 1:
            if t_long_sent is None and all(len(t_tok[r]) >= ns.warm or r in done for r in decoders):
                eng.send(f"GEN 16 rid={long_rid} {','.join(map(str, long_ids))}")
                t_long_sent = time.monotonic()
            item = eng.get(max(0.1, deadline - time.monotonic()))
            if item == "timeout" or time.monotonic() > deadline:
                raise RuntimeError(f"timeout ({len(done)} of {len(decoders) + 1} ended)")
            if item is None:
                raise RuntimeError(f"the engine closed stdout (rc {eng.p.poll()})")
            t, line = item
            head, _, rest = line.partition(" ")
            f = rest.split()
            if not f or not f[0].isdigit() or int(f[0]) not in t_tok:
                continue
            rid = int(f[0])
            if head == "T":
                t_tok[rid].append(t)
            elif head == "DONE":
                done[rid] = f
            elif head == "ERR":
                raise RuntimeError(line)
            if t_long_sent is None and len(done) == len(decoders):
                raise RuntimeError("every decoder ended before the long request was sent")
        doc["decoders"] = summarize(t_tok, t_long_sent, decoders)
        doc["long_first_token_s"] = round(t_tok[long_rid][0] - t_long_sent, 3) if t_tok[long_rid] else None
        doc["long_done"] = done.get(long_rid)
        stalls = [d["max_gap_after_s"] for d in doc["decoders"].values() if d["max_gap_after_s"] is not None]
        doc["stall_s"] = max(stalls) if stalls else None
        print(f"stall_check: long {ns.long} tokens, first token after {doc['long_first_token_s']} s; decoders' largest gap after it "
              f"{doc['stall_s']} s (before: {[d['max_gap_before_s'] for d in doc['decoders'].values()]})", flush=True)
    except RuntimeError as e:
        doc["errors"].append(str(e))
    finally:
        try:
            eng.send("QUIT")
            rc = eng.p.wait(timeout=300)
            if rc != 0:
                doc["errors"].append(f"engine exit code {rc}")
        except Exception as e:                        # noqa: BLE001
            eng.p.terminate()
            eng.p.wait(timeout=120)
            doc["errors"].append(f"QUIT: {type(e).__name__}: {e}")
        out.write_text(json.dumps(doc, indent=1) + "\n")
    return 0 if not doc["errors"] and doc.get("stall_s") is not None else 1


if __name__ == "__main__":
    sys.exit(main())
