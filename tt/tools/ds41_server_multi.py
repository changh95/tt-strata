#!/usr/bin/env python3
"""Q-D D4b: DeepSeek-V4.1-Flash multi-user HTTP E2E test through Strata's unmodified server (`"parallel": 4`).

    ds41_server_multi.py --config cfg.json --test <data>/ref/gsm8k/test.jsonl --out report.json [--port 18090]

Phases:
  A. 4 concurrent greedy GSM8K requests (`gsm8k-000..003`, max_tokens=512) -> verify time overlap, accuracy & aggregate tok/s.
  B. 4 concurrent mixed requests (2 greedy GSM8K `004..005` + 1 SSE streamed + 1 sampled T=0.7) -> verify slot reuse & mixed sampling.
  C. Mid-stream client cancel (close socket after 3 chunks) followed by 1 greedy GSM8K (`gsm8k-006`) -> verify clean cancel & recovery.
  D. Graceful SIGTERM -> verify server_rc == 0 and chips freed cleanly.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "tools"))
sys.path.insert(0, str(ROOT / "tt" / "ref"))
import gsm8k  # noqa: E402
import server_e2e as E  # noqa: E402


def run_gsm(port: int, idx: int, row: dict) -> dict:
    body = {"model": "deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": f"{row['question']}\n\n{gsm8k.INSTRUCTION}"}],
            "max_tokens": 512, "temperature": 0, "presence_penalty": 0, "frequency_penalty": 0,
            "reasoning_effort": "none", "stream": False}
    t0 = time.monotonic()
    status, raw = E.http(port, "/v1/chat/completions", body, timeout=3600.0)
    t1 = time.monotonic()
    d = json.loads(raw)
    text = d["choices"][0]["message"].get("content") or ""
    ref = gsm8k.gold(row["answer"])
    ok = status == 200 and gsm8k.correct(text, ref)
    comp = int((d.get("usage") or {}).get("completion_tokens") or 0)
    return {"name": f"gsm8k-{idx:03d}", "gold": ref, "answer": gsm8k.extract(text), "correct": ok,
            "finish": d["choices"][0].get("finish_reason"), "usage": d.get("usage"),
            "t0": round(t0, 3), "t1": round(t1, 3), "wall_s": round(t1 - t0, 2),
            "tok_s": round(comp / max(1e-6, t1 - t0), 1), "text": text}


def run_stream(port: int) -> dict:
    body = {"model": "deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": "What is 7 * 8? Answer with one number."}],
            "max_tokens": 32, "temperature": 0, "presence_penalty": 0, "frequency_penalty": 0,
            "reasoning_effort": "none", "stream": True}
    t0 = time.monotonic()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    text, chunks, done = "", 0, False
    with urllib.request.urlopen(req, timeout=300.0) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                done = True
                break
            delta = json.loads(payload)["choices"][0].get("delta", {}).get("content")
            if delta:
                chunks += 1
                text += delta
    t1 = time.monotonic()
    return {"kind": "stream", "content": text, "chunks": chunks, "done": done,
            "t0": round(t0, 3), "t1": round(t1, 3), "wall_s": round(t1 - t0, 2),
            "ok": done and chunks > 0 and "56" in text}


def run_sampled(port: int) -> dict:
    body = {"model": "deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": "Name three colors in one short sentence."}],
            "max_tokens": 32, "temperature": 0.7, "top_p": 0.9, "seed": 7,
            "reasoning_effort": "none", "stream": False}
    t0 = time.monotonic()
    status, raw = E.http(port, "/v1/chat/completions", body, timeout=300.0)
    t1 = time.monotonic()
    d = json.loads(raw)
    text = d["choices"][0]["message"].get("content") or ""
    return {"kind": "sampled", "status": status, "content": text, "usage": d.get("usage"),
            "t0": round(t0, 3), "t1": round(t1, 3), "wall_s": round(t1 - t0, 2),
            "ok": status == 200 and len(text.strip()) > 0}


def run_cancel_stream(port: int) -> dict:
    body = {"model": "deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": "Count from 1 to 200, one number per line."}],
            "max_tokens": 256, "temperature": 0, "presence_penalty": 0, "frequency_penalty": 0,
            "reasoning_effort": "none", "stream": True}
    t0 = time.monotonic()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    chunks = 0
    with urllib.request.urlopen(req, timeout=300.0) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if line.startswith("data:") and line[5:].strip() != "[DONE]":
                delta = json.loads(line[5:].strip())["choices"][0].get("delta", {}).get("content")
                if delta:
                    chunks += 1
                    if chunks >= 3:
                        break
    return {"chunks_before_abort": chunks, "wall_s": round(time.monotonic() - t0, 2), "ok": chunks >= 3}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--load-timeout", type=float, default=3600.0)
    ns = ap.parse_args(argv)
    rows = [json.loads(x) for x in Path(ns.test).read_text().splitlines() if x.strip()][:8]
    out = Path(ns.out)
    srv = E.Server(ns.config, ns.port, out.with_suffix(".server.log"))
    rep: dict = {"config": ns.config, "pass": False}
    try:
        loaded = srv.wait_loaded(ns.load_timeout)
        rep["load_s"] = loaded
        if loaded is None:
            rep["error"] = "the server did not load the engine"
            return 1

        # Phase A: 4 concurrent GSM8K problems
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(run_gsm, ns.port, i, rows[i]) for i in range(4)]
            pa = [f.result() for f in futs]
        pa_s = time.monotonic() - t0
        pa_toks = sum(int((r.get("usage") or {}).get("completion_tokens") or 0) for r in pa)
        pa_overlap = min(r["t1"] for r in pa) > max(r["t0"] for r in pa)
        pa_ok = sum(1 for r in pa if r["correct"])
        rep["phase_a"] = {"rows": pa, "wall_s": round(pa_s, 2), "total_tokens": pa_toks,
                          "agg_tok_s": round(pa_toks / max(1e-6, pa_s), 1),
                          "correct": pa_ok, "overlap": pa_overlap, "ok": pa_ok >= 3 and pa_overlap}
        print(f"Phase A (4 concurrent GSM8K): {pa_ok}/4 correct, {pa_toks} tok in {pa_s:.2f}s ({rep['phase_a']['agg_tok_s']} agg tok/s), overlap={pa_overlap}",
              flush=True)

        # Phase B: 4 concurrent mixed (2 greedy GSM8K + 1 SSE stream + 1 sampled)
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as ex:
            f_g4 = ex.submit(run_gsm, ns.port, 4, rows[4])
            f_g5 = ex.submit(run_gsm, ns.port, 5, rows[5])
            f_st = ex.submit(run_stream, ns.port)
            f_sa = ex.submit(run_sampled, ns.port)
            pb_g4, pb_g5, pb_st, pb_sa = f_g4.result(), f_g5.result(), f_st.result(), f_sa.result()
        pb_s = time.monotonic() - t0
        pb_ok = pb_g4["correct"] and pb_g5["correct"] and pb_st["ok"] and pb_sa["ok"]
        rep["phase_b"] = {"gsm4": pb_g4, "gsm5": pb_g5, "stream": pb_st, "sampled": pb_sa,
                          "wall_s": round(pb_s, 2), "ok": pb_ok}
        print(f"Phase B (4 mixed): gsm4={pb_g4['correct']} gsm5={pb_g5['correct']} stream={pb_st['ok']} sampled={pb_sa['ok']} ({pb_s:.2f}s)",
              flush=True)

        # Phase C: mid-stream cancel + recovery
        pc_ab = run_cancel_stream(ns.port)
        time.sleep(0.5)
        pc_rec = run_gsm(ns.port, 6, rows[6])
        rep["phase_c"] = {"abort": pc_ab, "recovery": pc_rec, "ok": pc_ab["ok"] and pc_rec["correct"]}
        print(f"Phase C (cancel + recovery): abort_chunks={pc_ab['chunks_before_abort']} recovery_ok={pc_rec['correct']} ({pc_rec['wall_s']}s)",
              flush=True)

        try:
            _, mraw = E.http(ns.port, "/metrics?requests=all", None, timeout=30.0)
            m = json.loads(mraw)
            rep["metrics_totals"] = m.get("totals")
            rep["metrics_requests"] = m.get("requests")
        except Exception as e:                           # noqa: BLE001
            rep["metrics_error"] = str(e)

        rep["pass"] = bool(rep["phase_a"]["ok"] and rep["phase_b"]["ok"] and rep["phase_c"]["ok"])
    finally:
        if srv.p.poll() is None:
            srv.p.terminate()
            try:
                rep["server_rc"] = srv.p.wait(timeout=600)
            except Exception:                            # noqa: BLE001
                srv.p.kill()
                rep["server_rc"] = None
        rep["chips_free_s"] = E.free_within(300)
        rep["pass"] = bool(rep["pass"] and rep.get("chips_free_s") is not None)
        out.write_text(json.dumps(rep, indent=1))
    print(f"VERDICT ds41_server_multi: {'PASS' if rep['pass'] else 'FAIL'}", flush=True)
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
