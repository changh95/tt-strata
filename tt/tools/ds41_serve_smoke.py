#!/usr/bin/env python3
"""Q-D D4a: DeepSeek-V4.1-Flash's serving engine through the engine protocol (tt/engine/strata-tt-engine started from a run-config, as
Strata's server starts it), before the server itself.

    ds41_serve_smoke.py --config cfg.json --prompts <data>/ref/ds/d3ref/prompts13.jsonl --decode-streams D3A.jsonl
        --prefill-streams D3B.jsonl --out report.json

Checks (each a key of the report; `pass` = all):
- greedy_short: 'fact' (below the short-prompt threshold: through decode) gives D3a's stream (decode-fed ds41-run) for 16 tokens
- greedy_long: 'refactor' (386 tokens: through the prefill) gives D3b's stream (ds41-run --prefill) for 16 tokens
- greedy_repeat: 'fact' again, the same tokens
- sampled_seed: temperature 1.0, top_p 1.0 (the server's DeepSeek default) seed 7 twice: the same 24 tokens, all in the vocabulary;
  seed 8: reported (a different stream is expected but not required)
- stop: STOP after 3 tokens ends the request with finish cancel and the engine answers the next request
- quit: QUIT ends the engine with exit code 0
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

VOCAB = 129280


def by_name(path: str) -> dict:
    return {r["name"]: r for r in (json.loads(x) for x in Path(path).read_text().splitlines() if x.strip())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--decode-streams", required=True, help="D3a's streams (the prompt through decode)")
    ap.add_argument("--prefill-streams", required=True, help="D3b's streams (the prompt through the prefill)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ready-timeout", type=float, default=1800.0)
    ns = ap.parse_args(argv)
    cfg = json.loads(Path(ns.config).read_text())
    prompts = by_name(ns.prompts)
    d3a, d3b = by_name(ns.decode_streams), by_name(ns.prefill_streams)
    err = Path(ns.out).with_suffix(".engine.err")
    eng = S.Engine(cfg["exe"], cfg["args"], cfg["cwd"], err, cfg.get("env"))
    rep: dict = {"config": ns.config}
    t0 = time.monotonic()
    info, why = LS.wait_ready(eng, ns.ready_timeout)
    rep["ready_s"] = round(time.monotonic() - t0, 1)
    rep["info"] = info
    if why:
        rep["error"] = why
        rep["pass"] = False
        Path(ns.out).write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep)[:2000])
        return 1

    def gen(name, n, keys="", **kw):
        r = eng.gen(prompts[name]["prompt_ids"], n, keys=keys, timeout=3600.0, **kw)
        return r

    checks = {}
    r = gen("fact", 16)
    checks["greedy_short"] = {"tokens": r["tokens"], "want": d3a["fact"]["ids"][:16], "done": r["done"], "err": r["err"]}
    checks["greedy_short"]["ok"] = r["err"] is None and r["tokens"] == d3a["fact"]["ids"][:16]
    r = gen("refactor", 16)
    checks["greedy_long"] = {"tokens": r["tokens"], "want": d3b["refactor"]["ids"][:16], "done": r["done"], "err": r["err"],
                             "t_first_token": r["t_first_token"]}
    checks["greedy_long"]["ok"] = r["err"] is None and r["tokens"] == d3b["refactor"]["ids"][:16]
    r2 = gen("fact", 16)
    checks["greedy_repeat"] = {"ok": r2["err"] is None and r2["tokens"] == checks["greedy_short"]["tokens"], "tokens": r2["tokens"]}
    s1 = gen("chat", 24, keys="temperature=1.0 top_p=1.0 seed=7")
    s2 = gen("chat", 24, keys="temperature=1.0 top_p=1.0 seed=7")
    s3 = gen("chat", 24, keys="temperature=1.0 top_p=1.0 seed=8")
    in_vocab = all(0 <= t < VOCAB for t in s1["tokens"] + s3["tokens"])
    checks["sampled_seed"] = {"seed7": s1["tokens"], "seed7_again": s2["tokens"], "seed8": s3["tokens"],
                              "seed8_differs": s3["tokens"] != s1["tokens"],
                              "ok": s1["err"] is None and s2["err"] is None and s3["err"] is None and s1["tokens"] == s2["tokens"] and in_vocab
                              and len(s1["tokens"]) > 0}
    st = gen("story", 40, stop_after_tokens=3)
    after = gen("fact", 4)
    finish = st["done"][5] if st["done"] else None
    checks["stop"] = {"finish": finish, "tokens": len(st["tokens"]), "after_ok": after["err"] is None and after["tokens"] == d3a["fact"]["ids"][:4],
                      "ok": st["err"] is None and finish == "cancel" and after["err"] is None and after["tokens"] == d3a["fact"]["ids"][:4]}
    eng.send("QUIT")
    try:
        rc = eng.p.wait(timeout=300)
    except Exception:                                    # noqa: BLE001
        rc = None
    checks["quit"] = {"rc": rc, "ok": rc == 0}
    rep["checks"] = checks
    rep["pass"] = all(c["ok"] for c in checks.values())
    Path(ns.out).write_text(json.dumps(rep, indent=1))
    for k, c in checks.items():
        print(f"{k}: {'ok' if c['ok'] else 'FAIL'}")
    print(f"VERDICT ds41 serve smoke: {'PASS' if rep['pass'] else 'FAIL'}")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
