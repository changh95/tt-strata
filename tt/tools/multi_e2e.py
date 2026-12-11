#!/usr/bin/env python3
"""Several users at once through Strata's real, unmodified server (Q-L C1, gates C1-5 and C1-6): N concurrent HTTP clients.

    multi_e2e.py --port 18080 --out report.json [--clients 8] [--prompt-tokens 1024] [--max-tokens 256]
                 [--phases throughput,cancel,queue] [--queue-requests 12] [--cancel-after 8]

The server must already run (`python -m serve.server --engine strata --config cfg.json`) with a config whose `"parallel": N` made the
engine answer READY ... multi=N; the report keeps the server's own figure (/v1/status concurrency.serving). Standard library only.
`--serve-config CFG` starts that server itself (tt/tools/server_e2e.py's Server, on --port), waits for it to load, runs the phases,
then stops it the graceful way (SIGTERM: the server sends QUIT) and checks that the engine exits and the chips are free (needs psutil).
  throughput  N streamed greedy requests sent together, each its own prompt of about --prompt-tokens tokens (sized with the server's
              /v1/messages/count_tokens; 0: a short question). Per request: TTFT (the send to the first content or reasoning chunk),
              output tokens (the last chunk's usage), output tok/s from the first to the last chunk ((tokens - 1) / time), the server's
              own timings. In all: output tokens / wall time from the first send to the last end, and TTFT min / median / max.
  cancel      N streamed requests together; the first client disconnects after --cancel-after chunks. The others must end normally
              (stop or length, tokens > 0) and a request after them must be answered: the engine still serves.
  queue       --queue-requests (more than N) streamed requests together: every one must be answered (they wait for a slot).
Run it on the device host with nothing else on the chips; the device run's thermal_log covers the server's engine.
"""
from __future__ import annotations

import argparse
import http.client
import json
import random
import socket
import statistics
import sys
import threading
import time
from pathlib import Path

MODEL = "qwen3.8-flash-next"
WORDS = ("amber", "basalt", "cedar", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "juniper", "kelp", "lagoon", "meadow",
         "nickel", "orchid", "prairie", "quartz", "river", "saffron", "tundra", "umber", "valley", "willow", "xenon", "yarrow", "zephyr")
TASK = "Write a long, detailed account of everything listed above, one paragraph per note."


# ---------------------------------------------------------------------------------------------------- pure parts
def filler(client: int, notes: int, seed: int = 0) -> str:
    """Client `client`'s prompt text: a header of its own (so no two clients share a cached prefix) and `notes` generated notes."""
    rng = random.Random(seed * 1000003 + client)
    lines = [f"Client {client}, run {seed}: the notes below are this client's own."]
    for k in range(notes):
        a, b, c, d = (rng.choice(WORDS) for _ in range(4))
        lines.append(f"Note {k + 1}: the {a} {b} sits beside the {c} near the {d}, {rng.randint(2, 999)} steps away.")
    return "\n".join(lines + [TASK])


def fit_notes(count, target: int, hi: int = 1 << 14) -> int:
    """The largest note count whose prompt `count(notes)` tokens stay at or below `target` (binary search; count is monotone)."""
    if count(1) > target:
        return 1
    lo = 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count(mid) <= target:
            lo = mid
        else:
            hi = mid - 1
    return lo


def sse_events(lines):
    """`data:` payloads of an SSE stream as dicts, `[DONE]` as None; comments and blank lines skipped."""
    for raw in lines:
        line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else raw.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            yield None
            return
        yield json.loads(payload)


def chat_body(prompt: str, max_tokens: int, stream: bool = True) -> dict:
    """A greedy chat request (the server refuses penalties with temperature 0, and its non-thinking defaults carry presence_penalty 1.5)."""
    return {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "stream": stream,
            "reasoning_effort": "none", "temperature": 0, "presence_penalty": 0, "frequency_penalty": 0}


def stream_result(events, t_send: float, clock=time.monotonic, stop_after: int | None = None) -> dict:
    """Read one streamed reply: the first visible chunk's time, the last chunk's, the usage and finish reason. `stop_after`: stop
    reading after that many visible chunks (the caller then drops the connection)."""
    r = {"chunks": 0, "ttft_s": None, "t_first": None, "t_last": None, "finish": None, "usage": None, "timings": None, "text": "",
         "done_marker": False, "stopped_early": False}
    for ev in events:
        if ev is None:
            r["done_marker"] = True
            break
        if "error" in ev:
            r["error"] = ev["error"]
            break
        choice = (ev.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}
        piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
        now = clock()
        if piece:
            r["chunks"] += 1
            r["text"] += delta.get("content") or ""
            if r["t_first"] is None:
                r["t_first"], r["ttft_s"] = now, now - t_send
            r["t_last"] = now
        if choice.get("finish_reason"):
            r["finish"] = choice["finish_reason"]
        if ev.get("usage"):
            r["usage"] = ev["usage"]
        if ev.get("timings"):
            r["timings"] = ev["timings"]
        if stop_after is not None and r["chunks"] >= stop_after:
            r["stopped_early"] = True
            break
    return r


def request_figures(r: dict) -> dict:
    """One request's figures for the report: TTFT, output tokens, its output tok/s ((tokens - 1) over first to last chunk)."""
    usage = r.get("usage") or {}
    out = int(usage.get("completion_tokens") or 0)
    span = (r["t_last"] - r["t_first"]) if r.get("t_first") is not None and r.get("t_last") is not None else 0.0
    return {"status": r.get("status"), "finish": r.get("finish"), "ttft_s": round(r["ttft_s"], 3) if r.get("ttft_s") is not None else None,
            "prompt_tokens": usage.get("prompt_tokens"), "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "output_tokens": out, "chunks": r.get("chunks", 0), "wall_s": round(r["t_end"] - r["t_send"], 3) if "t_end" in r else None,
            "output_tok_s": round((out - 1) / span, 2) if out > 1 and span > 0 else None,
            "server_tok_s": (r.get("timings") or {}).get("predicted_per_second"), "error": r.get("error")}


def summarize(results: list[dict]) -> dict:
    """The phase's totals: output tokens over the wall time from the first send to the last end; TTFT and per-request rate spread."""
    figs = [request_figures(r) for r in results]
    done = [r for r in results if "t_end" in r]
    wall = (max(r["t_end"] for r in done) - min(r["t_send"] for r in done)) if done else 0.0
    total = sum(f["output_tokens"] for f in figs)

    def spread(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return None
        return {"min": round(min(vals), 3), "median": round(statistics.median(vals), 3), "max": round(max(vals), 3),
                "mean": round(statistics.fmean(vals), 3)}

    return {"requests": len(results), "output_tokens": total, "wall_s": round(wall, 3),
            "total_output_tok_s": round(total / wall, 2) if wall > 0 else None,
            "ttft_s": spread([f["ttft_s"] for f in figs]), "per_request_output_tok_s": spread([f["output_tok_s"] for f in figs])}


def answered(r: dict) -> bool:
    """A normal end: HTTP 200, a finish reason of stop or length, at least one output token."""
    f = request_figures(r)
    return f["status"] == 200 and f["finish"] in ("stop", "length") and f["output_tokens"] > 0 and not f["error"]


# ---------------------------------------------------------------------------------------------------- HTTP
class Client:
    def __init__(self, host: str, port: int, timeout: float):
        self.host, self.port, self.timeout = host, port, timeout

    def get(self, path: str) -> dict:
        c = http.client.HTTPConnection(self.host, self.port, timeout=30)
        try:
            c.request("GET", path)
            r = c.getresponse()
            return json.loads(r.read() or b"{}")
        finally:
            c.close()

    def post(self, path: str, body: dict) -> tuple[int, dict]:
        c = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            c.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read() or b"{}")
        finally:
            c.close()

    def count_tokens(self, prompt: str) -> int:
        status, d = self.post("/v1/messages/count_tokens", {"model": MODEL, "max_tokens": 1, "messages": [{"role": "user", "content": prompt}]})
        if status != 200:
            raise RuntimeError(f"count_tokens: HTTP {status}: {d}")
        return int(d["input_tokens"])

    def stream(self, body: dict, stop_after: int | None = None) -> dict:
        """One streamed chat request. stop_after: the client hangs up after that many visible chunks (the server's watcher sees it)."""
        c = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        t_send = time.monotonic()
        r: dict = {"t_send": t_send}
        sock, resp = None, None
        try:
            c.request("POST", "/v1/chat/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
            sock = c.sock                                 # (getresponse hands it to the response on a closing reply)
            resp = c.getresponse()
            r["status"] = resp.status
            if resp.status != 200:
                r["error"] = resp.read().decode("utf-8", "replace")[:400]
            else:
                r.update(stream_result(sse_events(resp), t_send, stop_after=stop_after))
        except (OSError, http.client.HTTPException, ValueError) as e:
            r["error"] = f"{type(e).__name__}: {e}"
        finally:
            if r.get("stopped_early") and sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)       # the hang-up the server's watcher sees (EOF on its socket)
                except OSError:
                    pass
            if resp is not None:
                resp.close()
            c.close()
            r["t_end"] = time.monotonic()
        return r


def together(fns) -> list:
    """Run the callables at once (one thread each, released together); their results in order."""
    out: list = [None] * len(fns)
    gate = threading.Barrier(len(fns))

    def run(i, fn):
        gate.wait()
        out[i] = fn()

    threads = [threading.Thread(target=run, args=(i, fn), daemon=True) for i, fn in enumerate(fns)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def prompts_for(cl: Client, n: int, target: int, seed: int) -> list[str]:
    if target <= 0:
        return [f"Client {i}: {TASK.replace('above', 'about rivers')}" for i in range(n)]
    notes = fit_notes(lambda k: cl.count_tokens(filler(0, k, seed)), target)
    return [filler(i, notes, seed) for i in range(n)]


# ---------------------------------------------------------------------------------------------------- phases
def phase_throughput(cl: Client, ns) -> dict:
    prompts = prompts_for(cl, ns.clients, ns.prompt_tokens, ns.seed)
    results = together([lambda p=p: cl.stream(chat_body(p, ns.max_tokens)) for p in prompts])
    ok = all(answered(r) for r in results)
    return {"ok": ok, "summary": summarize(results), "requests": [request_figures(r) for r in results]}


def phase_cancel(cl: Client, ns) -> dict:
    prompts = prompts_for(cl, ns.clients, ns.prompt_tokens, ns.seed + 1)
    fns = [lambda p=prompts[0]: cl.stream(chat_body(p, ns.max_tokens), stop_after=ns.cancel_after)]
    fns += [lambda p=p: cl.stream(chat_body(p, ns.max_tokens)) for p in prompts[1:]]
    results = together(fns)
    left = results[0]
    others_ok = all(answered(r) for r in results[1:])
    after = cl.stream(chat_body("Say hello in one word.", 8))
    ok = left.get("stopped_early", False) and others_ok and answered(after)
    return {"ok": ok, "left_after_chunks": left.get("chunks"), "others_ok": others_ok, "after": request_figures(after),
            "summary": summarize(results[1:]), "requests": [request_figures(r) for r in results]}


def phase_queue(cl: Client, ns) -> dict:
    n = ns.queue_requests or ns.clients + max(1, ns.clients // 2)
    prompts = prompts_for(cl, n, min(ns.prompt_tokens, 256), ns.seed + 2)
    results = together([lambda p=p: cl.stream(chat_body(p, min(ns.max_tokens, 64))) for p in prompts])
    ok = all(answered(r) for r in results)
    return {"ok": ok, "sent": n, "answered": sum(answered(r) for r in results), "summary": summarize(results),
            "requests": [request_figures(r) for r in results]}


def parse_sweep(text: str) -> list[tuple[int, int]]:
    """`--sweep 1:1024,8:4096` -> [(1, 1024), (8, 4096)]: (clients, prompt tokens) pairs."""
    out = []
    for part in (p for p in text.split(",") if p.strip()):
        c, _, t = part.partition(":")
        if not c.strip().isdigit() or not t.strip().isdigit() or int(c) < 1:
            raise ValueError(f"--sweep wants CLIENTS:PROMPT_TOKENS pairs, got {part!r}")
        out.append((int(c), int(t)))
    return out


def phase_sweep(cl: Client, ns) -> dict:
    """The throughput phase once per --sweep pair, on the one server (a fresh seed each, so no run reuses another's prefix)."""
    runs, ok = [], True
    for k, (clients, tokens) in enumerate(parse_sweep(ns.sweep)):
        sub = argparse.Namespace(**{**vars(ns), "clients": clients, "prompt_tokens": tokens, "seed": ns.seed + 100 + k})
        res = phase_throughput(cl, sub)
        runs.append({"clients": clients, "prompt_tokens": tokens, "ok": res["ok"], "summary": res["summary"], "requests": res["requests"]})
        ok = ok and res["ok"]
        print(f"[multi_e2e] sweep {clients} x {tokens}: {'ok' if res['ok'] else 'FAIL'} {json.dumps(res['summary'])}", flush=True)
    return {"ok": ok and bool(runs), "runs": runs, "summary": [{"clients": r["clients"], "prompt_tokens": r["prompt_tokens"], **r["summary"]}
                                                              for r in runs]}


PHASES = {"throughput": phase_throughput, "cancel": phase_cancel, "queue": phase_queue, "sweep": phase_sweep}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clients", type=int, default=8, help="concurrent clients (the config's \"parallel\")")
    ap.add_argument("--prompt-tokens", type=int, default=1024, help="about this many prompt tokens a request (0: a short question)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--phases", default="throughput,cancel,queue")
    ap.add_argument("--queue-requests", type=int, default=0, help="the queue phase's requests (default: 1.5 x clients)")
    ap.add_argument("--cancel-after", type=int, default=8, help="the cancel phase: chunks the first client reads before it hangs up")
    ap.add_argument("--seed", type=int, default=0, help="the prompts' notes")
    ap.add_argument("--timeout", type=float, default=1800.0, help="seconds a request may take")
    ap.add_argument("--serve-config", default=None, help="start the server with this run-config, and stop it at the end")
    ap.add_argument("--sweep", default="", help="the sweep phase's CLIENTS:PROMPT_TOKENS pairs, e.g. 1:1024,2:1024,4:1024,8:1024")
    ap.add_argument("--load-timeout", type=float, default=1800.0)
    ns = ap.parse_args(argv)
    phases = [p for p in ns.phases.split(",") if p]
    bad = [p for p in phases if p not in PHASES]
    if bad:
        ap.error(f"unknown phases {bad}; known: {', '.join(PHASES)}")
    if "sweep" in phases:
        try:
            if not parse_sweep(ns.sweep):
                ap.error("the sweep phase needs --sweep CLIENTS:PROMPT_TOKENS,...")
        except ValueError as e:
            ap.error(str(e))
    if ns.serve_config:
        return serve_and_run(ns, phases)
    return run(ns, phases)


def serve_and_run(ns, phases: list[str]) -> int:
    """--serve-config: the server's whole life around run(); the report gains `serve` (load time, the graceful stop)."""
    import signal
    import subprocess

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import server_e2e as SE  # noqa: E402 - psutil, only for this mode

    out = Path(ns.out)
    with socket.socket() as s:
        if s.connect_ex((ns.host, ns.port)) == 0:
            print(f"multi_e2e: port {ns.port} is in use", file=sys.stderr)
            return 2
    if not SE.chips_free():
        print("multi_e2e: the chips are not free", file=sys.stderr)
        return 2
    server = SE.Server(ns.serve_config, ns.port, out.with_suffix(".server.log"))
    serve: dict = {"config": ns.serve_config}
    rc = 1
    try:
        loaded = server.wait_loaded(ns.load_timeout)
        serve["loaded_after_s"] = round(loaded, 1) if loaded is not None else None
        engines = server.engine_pids()
        serve["engine_pids"] = engines
        if loaded is None or len(engines) != 1:
            print(f"multi_e2e: the server did not load one engine ({serve})", file=sys.stderr)
        else:
            rc = run(ns, phases)
    finally:
        engines = server.engine_pids()
        if server.p.poll() is None:
            server.p.send_signal(signal.SIGTERM)                  # the server's graceful stop: it sends QUIT to the engine
            try:
                serve["server_exit"] = server.p.wait(timeout=180)
            except subprocess.TimeoutExpired:
                serve["server_exit"] = None
        took = [SE.gone(pid, 120) for pid in engines]
        serve["engine_gone_after_s"] = [round(t, 1) if t is not None else None for t in took]
        serve["chips_free_after_s"] = SE.free_within(60)
    serve["ok"] = (rc == 0 and serve.get("server_exit") is not None and all(t is not None for t in took)
                   and serve["chips_free_after_s"] is not None)
    print(f"[multi_e2e] serve: {'ok' if serve['ok'] else 'FAIL'} {json.dumps(serve)}", flush=True)
    doc = json.loads(out.read_text()) if out.exists() else {"phases": {}, "ok": False}
    doc["serve"] = serve
    doc["ok"] = bool(doc.get("ok")) and serve["ok"]
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return 0 if doc["ok"] else 1


def run(ns, phases: list[str]) -> int:
    cl = Client(ns.host, ns.port, ns.timeout)
    report: dict = {"clients": ns.clients, "prompt_tokens": ns.prompt_tokens, "max_tokens": ns.max_tokens, "phases": {}, "ok": True}
    try:
        status = cl.get("/v1/status")
    except (OSError, ValueError) as e:
        print(f"multi_e2e: no server on {ns.host}:{ns.port}: {e}", file=sys.stderr)
        return 2
    report["server"] = {"engine": status.get("engine"), "concurrency": status.get("concurrency"), "loaded": status.get("loaded")}
    serving = (status.get("concurrency") or {}).get("serving")
    if serving != ns.clients:
        print(f"multi_e2e: the server runs {serving} requests at once, not {ns.clients}", file=sys.stderr)
    for name in phases:
        t0 = time.monotonic()
        res = PHASES[name](cl, ns)
        res["phase_s"] = round(time.monotonic() - t0, 1)
        report["phases"][name] = res
        report["ok"] = report["ok"] and res["ok"]
        print(f"[multi_e2e] {name}: {'ok' if res['ok'] else 'FAIL'} {json.dumps(res.get('summary'))}", flush=True)
    Path(ns.out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
