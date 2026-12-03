#!/usr/bin/env python3
"""The chip-split A/B through the engine (P1 R6 + R4.3d): the same greedy request after a long prompt, once with the split on (the
resident_env default) and once off (RESIDENT_QSA_CHIPSPLIT=0 in the run's env), one engine process after the other; the tokens must be
identical (the split changes where the QSA block scores are computed, not the block lists).

The prompt is past 32,768 tokens so that the decode runs with more than 8,192 complete blocks (qsa_xchg.hpp kCsMinBlocks; complete =
(position + 1) / 4): 33,000 tokens give 8,250 at the first decode step. It is the long phase's prompt (tt/tools/engine_smoke.py: the
acceptance-document record repeated). Standard library only; the engine opens the chips (one process at a time, ADR-017: the script
waits until no process holds a /dev/tenstorrent node before each start and after each exit).
    python3 tt/resident/r6_cs_ab.py --config cfg.json --out ab.json [--prompt-tokens 33000] [--new 64] [--modes 1,0]
rc 0: every mode READY and complete, and the tokens identical; 1 otherwise; 2 the chips stayed held (stop, check the device)."""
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
import engine_smoke as ES  # noqa: E402


def _wait_free(limit_s: float) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit_s:
        if ES.chips_free():
            return True
        time.sleep(0.5)
    return False


def run_mode(cfg: dict, mode: str, ids: list[int], new: int, out: Path, ready_timeout: float, gen_timeout: float) -> dict:
    """one engine process with RESIDENT_QSA_CHIPSPLIT=mode: READY, one greedy GEN of `new` tokens, QUIT"""
    env = {**(cfg.get("env") or {}), "RESIDENT_QSA_CHIPSPLIT": mode}
    err = out.with_name(f"{out.stem}.split{mode}.engine.err")
    eng = ES.Engine(cfg["exe"], cfg["args"], cfg.get("cwd") or ".", err, env)
    res = dict(mode=mode, engine_err=str(err), ready=None, tokens=[], done=None, err=None)
    t_launch = time.monotonic()
    try:
        while res["ready"] is None:
            item = eng.get(max(0.1, t_launch + ready_timeout - time.monotonic()))
            if item == "timeout" or item is None or time.monotonic() > t_launch + ready_timeout:
                res["err"] = f"no READY (last {[l for _, l in eng.lines][-3:]}, rc {eng.p.poll()})"
                return res
            if item[1].startswith("READY"):
                res["ready"], res["ready_s"] = item[1], round(time.monotonic() - t_launch, 1)
        r = eng.gen(ids, new, timeout=gen_timeout)
        t_tok = [t for t, line in eng.lines if t >= r["t_start"] and line.startswith("T ")]
        gaps = [b - a for a, b in zip(t_tok, t_tok[1:])]
        res.update(tokens=r["tokens"], done=r["done"], err=r["err"], first_token_s=r["t_first_token"],
                   decode_ms_per_token=round(1000 * sum(gaps) / len(gaps), 2) if gaps else None)
        eng.send("QUIT")
        try:
            res["exit"] = eng.p.wait(timeout=300)
        except subprocess.TimeoutExpired:
            res["exit"] = None
    finally:
        if eng.p.poll() is None:
            eng.p.send_signal(signal.SIGTERM)  # (the engine closes the mesh on SIGTERM; never SIGKILL a process that holds the chips)
            try:
                eng.p.wait(timeout=300)
            except subprocess.TimeoutExpired:
                res["err"] = (res["err"] or "") + " | the engine did not exit 300 s after SIGTERM"
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt-tokens", type=int, default=33000)
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--modes", default="1,0", help="RESIDENT_QSA_CHIPSPLIT per run, in order")
    ap.add_argument("--records", default=str(ES.RECORDS))
    ap.add_argument("--ready-timeout", type=float, default=3600.0)
    ap.add_argument("--gen-timeout", type=float, default=3 * 3600.0)
    ns = ap.parse_args(argv)
    assert ns.prompt_tokens + 1 > 4 * 8192, "the prompt must take the decode past 8,192 complete blocks (32,768 positions)"
    ES.RECORDS = Path(ns.records)
    base = ES.load_record("acceptance-document")[0]
    ids = (base * (ns.prompt_tokens // len(base) + 1))[: ns.prompt_tokens]
    cfg = json.load(open(ns.config))
    out = Path(ns.out)
    report = dict(config=ns.config, prompt_tokens=ns.prompt_tokens, new=ns.new, complete_blocks_at_first_step=(ns.prompt_tokens + 1) // 4,
                  runs=[])
    rc = 0
    for mode in ns.modes.split(","):
        if not _wait_free(120):
            report["error"] = f"a /dev/tenstorrent node is held before mode {mode}: {ES.device_holders()}"
            rc = 2
            break
        r = run_mode(cfg, mode, ids, ns.new, out, ns.ready_timeout, ns.gen_timeout)
        report["runs"].append(r)
        print(f"[cs-ab] split={mode}: {json.dumps({k: v for k, v in r.items() if k != 'tokens'})} tokens={r['tokens'][:16]}...", flush=True)
        if not _wait_free(120):
            report["error"] = f"the chips stayed held after mode {mode}: {ES.device_holders()}"
            rc = 2
            break
    toks = [r["tokens"] for r in report["runs"]]
    # (complete: max_new tokens, or an earlier end-of-sequence — DONE finish "stop" — at the same length in every mode; cs-ab-33000 ended at 34)
    ok = (rc == 0 and len(toks) == len(ns.modes.split(","))
          and all(r["ready"] and r["done"] is not None and r["err"] is None for r in report["runs"])
          and all(len(t) == ns.new or r["done"][5] == "stop" for t, r in zip(toks, report["runs"])))
    report["identical"] = ok and all(t == toks[0] for t in toks)
    if ok and not report["identical"]:
        n = min(len(t) for t in toks)
        report["first_difference"] = next((i for i in range(n) if len({t[i] for t in toks}) > 1), n)
    report["ok"] = bool(report["identical"])
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"[cs-ab] identical={report['identical']} "
          + " ".join(f"split{r['mode']}={r.get('decode_ms_per_token')}ms/token" for r in report["runs"]), flush=True)
    return rc or (0 if report["ok"] else 1)


if __name__ == "__main__":
    sys.exit(main())
