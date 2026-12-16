#!/usr/bin/env python3
"""Q-D D4a: GSM8K's first N problems through Strata's real, unmodified server (our pin) in front of our DeepSeek engine.

    ds41_server_gsm8k.py --config cfg.json --test <data>/ref/gsm8k/test.jsonl --out report.json [--n 10] [--port 18081]

Each problem as one chat turn: the question, a blank line and tt/ref/gsm8k.py's INSTRUCTION (the prompt the D1-D3 references use),
greedy (temperature 0, no penalties), thinking off (reasoning_effort none: the server renders DeepSeek's non-thinking form), up to
512 new tokens; scored by gsm8k.py's extract / correct. The server is started and stopped the graceful way (server_e2e.Server).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "tools"))
sys.path.insert(0, str(ROOT / "tt" / "ref"))
import gsm8k  # noqa: E402
import server_e2e as E  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--port", type=int, default=18081)
    ap.add_argument("--load-timeout", type=float, default=3600.0)
    ns = ap.parse_args(argv)
    rows = [json.loads(x) for x in Path(ns.test).read_text().splitlines() if x.strip()][: ns.n]
    out = Path(ns.out)
    srv = E.Server(ns.config, ns.port, out.with_suffix(".server.log"))
    rep: dict = {"config": ns.config, "n": len(rows), "rows": []}
    try:
        loaded = srv.wait_loaded(ns.load_timeout)
        rep["load_s"] = loaded
        if loaded is None:
            rep["error"] = "the server did not load the engine"
            rep["correct"] = 0
            return 1
        for i, r in enumerate(rows):
            body = {"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": f"{r['question']}\n\n{gsm8k.INSTRUCTION}"}],
                    "max_tokens": 512, "temperature": 0, "presence_penalty": 0, "frequency_penalty": 0, "reasoning_effort": "none",
                    "stream": False}
            t0 = time.monotonic()
            status, raw = E.http(ns.port, "/v1/chat/completions", body, timeout=3600.0)
            d = json.loads(raw)
            text = d["choices"][0]["message"].get("content") or ""
            ref = gsm8k.gold(r["answer"])
            ok = gsm8k.correct(text, ref)
            rep["rows"].append({"name": f"gsm8k-{i:03d}", "gold": ref, "answer": gsm8k.extract(text), "correct": ok,
                                "finish": d["choices"][0].get("finish_reason"), "usage": d.get("usage"), "wall_s": round(time.monotonic() - t0, 1),
                                "text": text})
            print(f"gsm8k-{i:03d}: gold {ref} answer {gsm8k.extract(text)} {'ok' if ok else 'WRONG'}", flush=True)
        rep["correct"] = sum(1 for x in rep["rows"] if x["correct"])
    finally:
        if srv.p.poll() is None:                         # the graceful stop: SIGTERM, the server sends QUIT to the engine
            srv.p.terminate()
            try:
                rep["server_rc"] = srv.p.wait(timeout=600)
            except Exception:                            # noqa: BLE001
                srv.p.kill()
                rep["server_rc"] = None
        rep["chips_free_s"] = E.free_within(300)
        out.write_text(json.dumps(rep, indent=1))
    print(f"GSM8K-{len(rows)} through the server: {rep.get('correct')} correct")
    return 0


if __name__ == "__main__":
    sys.exit(main())
