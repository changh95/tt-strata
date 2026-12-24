#!/usr/bin/env python3
"""Track A-1 + A-2 Silicon Gate: Unmodified Strata 0.2.13 HTTP server on DeepSeek-V4.1-Flash with:
  - Hybrid D4b + DSpark (`"parallel": 4` + `--lab-dspark` + async `--lab-adapt-every 32 --lab-adapt-swaps 1`)
  - D4c Host-RAM prefix cache (`--lab-prefix-ram-mib`)
  - C3 Interleaved prefill (`--lab-prefill-segment 2048 --lab-interleave-rounds 2`)

Phases:
  0. Solo DSpark + Async LFU: 4 sequential greedy GSM8K (`gsm8k-000..003`) -> measures B=1 DSpark speed on a parallel=4 engine.
  A. Concurrent B=4: 4 simultaneous greedy GSM8K (`gsm8k-004..007`) -> verifies B=1->B=4->B=1 transition, overlap, accuracy & agg tok/s.
  B. C3 Interleaved Prefill: 1 SSE streaming decoder (counting 1..200) running concurrently with a ~4,096-token cold prompt ->
     verifies the decoder continues emitting tokens DURING the long prefill (tokens_during_prefill >= 2).
  C. Shared Prefix Reuse + Cancel + Recovery: second request sharing the ~4,096-token prefix (verifies fast warm TTFT),
     followed by mid-stream cancel + solo GSM8K recovery (`gsm8k-008`).
  D. Graceful SIGTERM + chips freed cleanly.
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


def run_long_sse_decoder(port: int, max_tokens: int = 240) -> dict:
    body = {"model": "deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": "Count sequentially from 1 to 200, writing one integer per line with no extra commentary."}],
            "max_tokens": max_tokens, "temperature": 0, "presence_penalty": 0, "frequency_penalty": 0,
            "reasoning_effort": "none", "stream": True}
    t0 = time.monotonic()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    ts: list[float] = []
    done = False
    with urllib.request.urlopen(req, timeout=600.0) as r:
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
                ts.append(time.monotonic())
    t1 = time.monotonic()
    gaps = [round(b - a, 3) for a, b in zip(ts, ts[1:])]
    return {"t0": round(t0, 3), "t1": round(t1, 3), "wall_s": round(t1 - t0, 2),
            "chunks": len(ts), "done": done, "timestamps": ts,
            "max_gap_s": max(gaps) if gaps else 0.0, "ok": done and len(ts) >= 20}


def build_long_context_prefix() -> str:
    para = ("Section {i}: The Blackhole quietbox cluster runs four chips over a 1D ring fabric with replicated "
            "multi-query attention KV caches and a host-RAM prefix tier. Every compressed key-value row occupies "
            "five hundred twelve bytes in DRAM alongside a one hundred twenty-eight byte indexer key row. "
            "Deterministic interleaved prefill schedules short decode rounds between two-thousand-token chunks "
            "so active streaming users never stall while a new long document enters the queue.\n")
    return "".join(para.format(i=i) for i in range(65))


def run_long_messages(port: int, messages: list[dict]) -> dict:
    body = {"model": "deepseek-v4.1-flash",
            "messages": messages,
            "max_tokens": 32, "temperature": 0, "presence_penalty": 0, "frequency_penalty": 0,
            "reasoning_effort": "none", "stream": True}
    t0 = time.monotonic()
    t_first: float | None = None
    text = ""
    done = False
    usage = None
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600.0) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                done = True
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            delta = obj["choices"][0].get("delta", {}).get("content")
            if delta:
                if t_first is None:
                    t_first = time.monotonic()
                text += delta
    t1 = time.monotonic()
    ttft = (t_first - t0) if t_first is not None else (t1 - t0)
    return {"t0": round(t0, 3), "t_first": round(t_first or t1, 3), "t1": round(t1, 3),
            "ttft_s": round(ttft, 2), "wall_s": round(t1 - t0, 2), "done": done,
            "text": text, "usage": usage, "ok": done and len(text.strip()) > 0}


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
    ap.add_argument("--port", type=int, default=18091)
    ap.add_argument("--load-timeout", type=float, default=3600.0)
    ns = ap.parse_args(argv)
    rows = [json.loads(x) for x in Path(ns.test).read_text().splitlines() if x.strip()][:10]
    out = Path(ns.out)
    srv = E.Server(ns.config, ns.port, out.with_suffix(".server.log"))
    rep: dict = {"config": ns.config, "pass": False}
    try:
        loaded = srv.wait_loaded(ns.load_timeout)
        rep["load_s"] = loaded
        if loaded is None:
            rep["error"] = "the server did not load the engine"
            return 1

        # Phase 0: 4 sequential solo GSM8K (proves hybrid parallel=4 uses DSpark when B=1!)
        p0_rows = [run_gsm(ns.port, i, rows[i]) for i in range(4)]
        p0_toks = sum(int((r.get("usage") or {}).get("completion_tokens") or 0) for r in p0_rows)
        p0_wall = sum(r["wall_s"] for r in p0_rows)
        p0_ok = sum(1 for r in p0_rows if r["correct"])
        rep["phase_0_solo_dspark"] = {
            "rows": p0_rows, "correct": p0_ok, "total_tokens": p0_toks,
            "wall_s": round(p0_wall, 2), "avg_tok_s": round(p0_toks / max(1e-6, p0_wall), 1),
            "peak_tok_s": max(r["tok_s"] for r in p0_rows), "ok": p0_ok >= 3,
        }
        print(f"Phase 0 (solo B=1 DSpark on parallel=4): {p0_ok}/4 correct, avg={rep['phase_0_solo_dspark']['avg_tok_s']} "
              f"peak={rep['phase_0_solo_dspark']['peak_tok_s']} tok/s", flush=True)

        # Phase A: 4 concurrent GSM8K (B=1 -> B=4 -> B=1 hybrid transition)
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(run_gsm, ns.port, i, rows[i]) for i in range(4, 8)]
            pa = [f.result() for f in futs]
        pa_s = time.monotonic() - t0
        pa_toks = sum(int((r.get("usage") or {}).get("completion_tokens") or 0) for r in pa)
        pa_overlap = min(r["t1"] for r in pa) > max(r["t0"] for r in pa)
        pa_ok = sum(1 for r in pa if r["correct"])
        rep["phase_a_batch4"] = {
            "rows": pa, "wall_s": round(pa_s, 2), "total_tokens": pa_toks,
            "agg_tok_s": round(pa_toks / max(1e-6, pa_s), 1),
            "correct": pa_ok, "overlap": pa_overlap, "ok": pa_ok >= 3 and pa_overlap,
        }
        print(f"Phase A (4 concurrent GSM8K): {pa_ok}/4 correct, {pa_toks} tok in {pa_s:.2f}s "
              f"({rep['phase_a_batch4']['agg_tok_s']} agg tok/s), overlap={pa_overlap}", flush=True)

        # Phase B: C3 Interleaved Prefill under active streaming decoder
        prefix = build_long_context_prefix()
        turn1_user = f"{prefix}\nQuestion: How many chips does the Blackhole quietbox cluster run? Answer in one short sentence."
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_dec = ex.submit(run_long_sse_decoder, ns.port, 240)
            time.sleep(1.5)
            f_pf = ex.submit(run_long_messages, ns.port, [{"role": "user", "content": turn1_user}])
            pf_cold = f_pf.result()
            dec_res = f_dec.result()
        ts = dec_res.pop("timestamps", [])
        in_pf = [t for t in ts if pf_cold["t0"] + 0.5 <= t <= pf_cold["t_first"] - 0.1]
        pb_ok = dec_res["ok"] and pf_cold["ok"] and len(in_pf) >= 2
        rep["phase_b_c3_interleave"] = {
            "decoder": dec_res, "prefill_cold": pf_cold,
            "decoder_chunks_during_prefill": len(in_pf),
            "ok": pb_ok,
        }
        print(f"Phase B (C3 interleave): pf_ttft={pf_cold['ttft_s']}s dec_chunks={dec_res['chunks']} "
              f"chunks_during_pf={len(in_pf)} max_gap={dec_res['max_gap_s']}s ok={pb_ok}", flush=True)

        # Phase C: Warm multi-turn prefix reuse + cancel + recovery
        pf_warm = run_long_messages(ns.port, [
            {"role": "user", "content": turn1_user},
            {"role": "assistant", "content": pf_cold["text"]},
            {"role": "user", "content": "How many bytes does every compressed key-value row occupy? Answer in one short sentence."},
        ])
        speedup_ok = pf_warm["ok"] and pf_warm["ttft_s"] < pf_cold["ttft_s"] * 0.5
        pc_ab = run_cancel_stream(ns.port)
        time.sleep(0.5)
        pc_rec = run_gsm(ns.port, 8, rows[8])
        pc_ok = speedup_ok and pc_ab["ok"] and pc_rec["correct"]
        rep["phase_c_prefix_cancel"] = {
            "prefill_warm": pf_warm, "ttft_speedup": round(pf_cold["ttft_s"] / max(0.01, pf_warm["ttft_s"]), 2),
            "abort": pc_ab, "recovery": pc_rec, "ok": pc_ok,
        }
        print(f"Phase C (prefix+cancel+rec): warm_ttft={pf_warm['ttft_s']}s (cold {pf_cold['ttft_s']}s, "
              f"{rep['phase_c_prefix_cancel']['ttft_speedup']}x) rec={pc_rec['correct']} ({pc_rec['tok_s']} tok/s) ok={pc_ok}",
              flush=True)

        try:
            _, mraw = E.http(ns.port, "/metrics?requests=all", None, timeout=30.0)
            m = json.loads(mraw)
            rep["metrics_totals"] = m.get("totals")
            rep["metrics_requests"] = m.get("requests")
        except Exception as e:  # noqa: BLE001
            rep["metrics_error"] = str(e)

        rep["pass"] = bool(rep["phase_0_solo_dspark"]["ok"] and rep["phase_a_batch4"]["ok"]
                           and rep["phase_b_c3_interleave"]["ok"] and rep["phase_c_prefix_cancel"]["ok"])
    finally:
        if srv.p.poll() is None:
            srv.p.terminate()
            try:
                rep["server_rc"] = srv.p.wait(timeout=600)
            except Exception:  # noqa: BLE001
                srv.p.kill()
                rep["server_rc"] = None
        rep["chips_free_s"] = E.free_within(300)
        rep["pass"] = bool(rep["pass"] and rep.get("chips_free_s") is not None)
        out.write_text(json.dumps(rep, indent=1) + "\n")
    print(f"VERDICT ds41_track_a_serve: {'PASS' if rep['pass'] else 'FAIL'}", flush=True)
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
