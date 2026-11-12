#!/usr/bin/env python3
"""Stage E: Strata's real, unmodified server (`python -m serve.server --engine strata --config cfg.json`) in front of our engine on the device, over HTTP.

Standard library plus psutil (the repo's .venv-tt has it). The server starts the engine; the engine leases the four chips. One engine start takes about 105 s, so each run is long.
  serve      start the server, wait for `loaded`, a chat request (greedy, answer checked), the same again (identical), a streamed one (chunks, time to first token), `/v1/models`;
             then stop the server the graceful way (SIGTERM: the server sends QUIT) and check that the engine exits 0 and the chips are free
  kill       start the server, one request, `kill -9` the server: the engine must close its mesh and exit by itself (engine_lifeline.py; the server's own lifeline would have sent SIGKILL)
  idle       start the server with --idle-unload: after a request and the idle time the engine is gone and the chips are free; the next request loads it again and is answered
    tt/tools/server_e2e.py --config cfg.json --out report.json [--phases serve,kill,idle] [--port 18080]
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "tools"))
from engine_smoke import chips_free  # noqa: E402

QUESTION = "What is the capital of France? Answer with one word."


def http(port: int, path: str, body: dict | None = None, timeout: float = 300.0):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code} on {path}: {e.read().decode(errors='replace')[:400]}") from e


def chat_body(stream: bool = False, content: str = QUESTION, max_tokens: int = 24, greedy: bool = True) -> dict:
    body = {"model": "qwen3.8-flash-next", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "reasoning_effort": "none", "stream": stream}
    if greedy:       # greedy is plain argmax: the server refuses penalties with temperature 0, and its non-thinking defaults carry presence_penalty 1.5
        body.update(temperature=0, presence_penalty=0, frequency_penalty=0)
    return body                                  # greedy=False: the server's own non-thinking defaults (temperature 0.7, top_p 0.8, top_k 20, presence penalty 1.5)


def chat(port: int, **kw) -> dict:
    t0 = time.monotonic()
    status, raw = http(port, "/v1/chat/completions", chat_body(**kw))
    d = json.loads(raw)
    return {"status": status, "content": d["choices"][0]["message"]["content"], "finish": d["choices"][0]["finish_reason"], "usage": d.get("usage"), "wall_s": round(time.monotonic() - t0, 2)}


def chat_stream(port: int) -> dict:
    t0 = time.monotonic()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(chat_body(stream=True)).encode(), headers={"Content-Type": "application/json"})
    text, chunks, first, done = "", 0, None, False
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            line = raw.decode().strip()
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
                if first is None:
                    first = time.monotonic() - t0
    return {"content": text, "chunks": chunks, "first_content_s": round(first, 3) if first else None, "done_marker": done, "wall_s": round(time.monotonic() - t0, 2)}


class Server:
    def __init__(self, cfg: str, port: int, log: Path, *extra: str):
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        self.p = subprocess.Popen([str(ROOT / ".venv-tt" / "bin" / "python"), "-m", "serve.server", "--engine", "strata", "--config", cfg, "--port", str(port), *extra],
                                  cwd=str(ROOT), stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
        self.port = port

    def health(self):
        try:
            return json.loads(http(self.port, "/health", timeout=5)[1])
        except (urllib.error.URLError, OSError, ValueError):
            return None

    def wait_loaded(self, timeout: float) -> float | None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.p.poll() is not None:
                return None
            h = self.health()
            if h and h.get("loaded"):
                return time.monotonic() - t0
            time.sleep(1.0)
        return None

    def engine_pids(self) -> list[int]:
        try:
            return [c.pid for c in psutil.Process(self.p.pid).children(recursive=True) if any(k in " ".join(c.cmdline()) for k in ("strata-tt-engine", "engine_main"))]
        except psutil.NoSuchProcess:
            return []


def gone(pid: int, timeout: float) -> float | None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            p = psutil.Process(pid)
            if p.status() == psutil.STATUS_ZOMBIE:
                return time.monotonic() - t0
        except psutil.NoSuchProcess:
            return time.monotonic() - t0
        time.sleep(0.2)
    return None


def free_within(bdfs: list[str], timeout: float) -> float | None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if chips_free(bdfs):
            return round(time.monotonic() - t0, 1)
        time.sleep(0.5)
    return None


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--phases", default="serve,kill,idle")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--load-timeout", type=float, default=1800.0)
    ns = ap.parse_args(argv)
    cfg = json.load(open(ns.config))
    bdfs = cfg["args"][cfg["args"].index("--lease-chips") + 1].split(",") if "--lease-chips" in cfg["args"] else []      # none for the fake backend (tests)
    engine_log = Path(cfg["log"])
    out_dir = Path(ns.out).parent
    report: dict = {"config": ns.config, "phases": {}, "ok": True}

    def check(phase: str, ok: bool, **info):
        report["phases"].setdefault(phase, {"ok": True, "checks": []})
        report["phases"][phase]["checks"].append({"ok": bool(ok), **info})
        if not ok:
            report["phases"][phase]["ok"] = False
            report["ok"] = False
        print(f"[e2e] {phase}: {'ok  ' if ok else 'FAIL'} {json.dumps(info, default=str)[:320]}", flush=True)

    def finish() -> int:
        Path(ns.out).write_text(json.dumps(report, indent=1, default=str, sort_keys=True) + "\n")
        return 0 if report["ok"] else 1

    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", ns.port)) == 0:
            check("setup", False, why=f"port {ns.port} is in use")
            return finish()
    if not chips_free(bdfs):
        check("setup", False, why="the chips are not free")
        return finish()
    phases = [p for p in ns.phases.split(",") if p]
    server = None
    try:
        for phase in phases:
            extra = ("--idle-unload", "20") if phase == "idle" else ()
            offset = engine_log.stat().st_size if engine_log.exists() else 0
            server = Server(ns.config, ns.port, out_dir / f"server-{phase}.log", *extra)
            loaded_after = server.wait_loaded(ns.load_timeout)
            check(phase, loaded_after is not None, loaded_after_s=round(loaded_after, 1) if loaded_after else None, health=server.health())
            if loaded_after is None:
                break
            engines = server.engine_pids()
            check(phase, len(engines) == 1, engine_pids=engines)
            engine_pid = engines[0] if engines else None
            first = chat(ns.port)
            check(phase, first["status"] == 200 and "paris" in first["content"].lower(), request=first)
            if phase == "serve":
                second = chat(ns.port)
                check(phase, second["content"] == first["content"], identical_to_first=second["content"] == first["content"], wall_s=second["wall_s"])
                st = chat_stream(ns.port)
                check(phase, st["done_marker"] and "paris" in st["content"].lower() and st["chunks"] > 0, stream=st)
                sampled = chat(ns.port, greedy=False, max_tokens=32)                  # the server's defaults: temperature, top_p, top_k and the presence penalty reach the device sampler
                check(phase, sampled["status"] == 200 and len(sampled["content"].strip()) > 0, server_default_sampling=sampled)
                st_models = json.loads(http(ns.port, "/v1/models")[1])
                check(phase, bool(st_models.get("data")), models=[m.get("id") for m in st_models.get("data", [])])
                server.p.send_signal(signal.SIGTERM)                                  # the server's graceful stop: it sends QUIT to the engine
                try:
                    rc = server.p.wait(timeout=180)
                except subprocess.TimeoutExpired:
                    rc = None
                took = gone(engine_pid, 120) if engine_pid else None
                check(phase, rc is not None and took is not None, server_exit=rc, engine_gone_after_s=round(took, 1) if took is not None else None, chips_free_after_s=free_within(bdfs, 60))
            elif phase == "kill":
                t0 = time.monotonic()
                server.p.kill()                                                       # kill -9: the server's lifeline would have killed the engine with SIGKILL
                took = gone(engine_pid, 150) if engine_pid else None
                tail = engine_log.read_text(errors="replace")[offset:] if engine_log.exists() else ""
                check(phase, took is not None, engine_gone_after_s=round(took, 1) if took is not None else None)
                check(phase, "shutting down: closing the backend" in tail and "killing this process" not in tail, graceful_end_logged="shutting down: closing the backend" in tail,
                      deadline_fired="killing this process" in tail)
                check(phase, free_within(bdfs, 60) is not None, chips_free_after_s=free_within(bdfs, 1))
            elif phase == "idle":
                went = None
                t0 = time.monotonic()
                while time.monotonic() - t0 < 240:
                    h = server.health()
                    if h and not h.get("loaded"):
                        went = round(time.monotonic() - t0, 1)
                        break
                    time.sleep(2.0)
                took = gone(engine_pid, 60) if engine_pid else None
                check(phase, went is not None and took is not None, unloaded_after_s=went, engine_gone=took is not None, chips_free_after_s=free_within(bdfs, 60))
                t1 = time.monotonic()
                again = chat(ns.port)                                                 # the server loads the engine again for this request
                check(phase, again["status"] == 200 and "paris" in again["content"].lower(), reloaded_request=again, wall_s=round(time.monotonic() - t1, 1))
                server.p.send_signal(signal.SIGTERM)
                try:
                    rc = server.p.wait(timeout=180)
                except subprocess.TimeoutExpired:
                    rc = None
                check(phase, rc is not None, server_exit=rc, chips_free_after_s=free_within(bdfs, 60))
            server = None
    except BaseException as e:                                                       # noqa: BLE001
        check("driver", False, error=f"{type(e).__name__}: {e}")
    finally:
        if server is not None and server.p.poll() is None:
            server.p.send_signal(signal.SIGTERM)                                      # the graceful way; the server asks the engine to quit
            try:
                server.p.wait(timeout=240)
            except subprocess.TimeoutExpired:
                print("[e2e] the server did not exit 240 s after SIGTERM: leaving it; report", flush=True)
    return finish()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
