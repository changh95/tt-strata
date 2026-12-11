#!/usr/bin/env python3
"""Strata's slot save / restore API through the real, unmodified server (Q-L C2-3): a conversation saved by one engine process is
restored by a fresh one and continued.

    session_e2e.py --config CFG --slot-dir DIR --out report.json [--port 18080] [--notes 400]

- CFG: a one-user run-config with the prefix cache on (the server sends SAVE / RESTORE only to a one-user engine).
- The server is started with `--slot-save-path DIR` (tt/tools/server_e2e.py's Server). Turn 1: a chat request whose prompt has
  --notes generated notes (thousands of tokens), greedy. `POST /slots/0?action=save {"filename": "c23.bin"}`: 200 with the server's
  numbers. The server stops the graceful way (SIGTERM), and a new one starts (a fresh engine).
- `POST /slots/0?action=restore` on the new server: 200. Turn 2 continues the conversation (turn 1, its answer, a new question), and the
  server's answer must show that request reused tokens (usage.prompt_tokens_details.cached_tokens: the restored prefix); the same
  turn 2 on a third, fresh server without a restore reuses none (the comparison's time is reported).
Every check is recorded in the report; exit 0 when all pass. Needs psutil (the repo's .venv-tt).
"""
from __future__ import annotations

import argparse
import json
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "tools"))
import server_e2e as SE  # noqa: E402

WORDS = ("amber", "basalt", "cedar", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "juniper", "kelp", "lagoon")


def notes_text(n: int) -> str:
    rng = random.Random(23)
    return "\n".join(f"Note {k + 1}: the {rng.choice(WORDS)} {rng.choice(WORDS)} is {rng.randint(2, 999)} steps from the "
                     f"{rng.choice(WORDS)}." for k in range(n)) + "\nSummarize the notes above in one sentence."


def chat(port: int, messages: list[dict], max_tokens: int = 32) -> dict:
    t0 = time.monotonic()
    status, raw = SE.http(port, "/v1/chat/completions", {"model": "qwen3.8-flash-next", "messages": messages, "max_tokens": max_tokens,
                                                         "reasoning_effort": "none", "stream": False, "temperature": 0,
                                                         "presence_penalty": 0, "frequency_penalty": 0})
    d = json.loads(raw)
    return {"status": status, "content": d["choices"][0]["message"]["content"], "usage": d.get("usage"),
            "wall_s": round(time.monotonic() - t0, 3)}


def find_key(doc, key: str):
    """The first value of `key` anywhere in a JSON document (the server's /v1/status nests its conversation-cache view)."""
    if isinstance(doc, dict):
        if key in doc:
            return doc[key]
        for v in doc.values():
            r = find_key(v, key)
            if r is not None:
                return r
    elif isinstance(doc, list):
        for v in doc:
            r = find_key(v, key)
            if r is not None:
                return r
    return None


def cached(answer: dict):
    """The prompt tokens the server reports as reused (OpenAI's usage.prompt_tokens_details.cached_tokens)."""
    return find_key(answer.get("usage") or {}, "cached_tokens")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--slot-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--notes", type=int, default=400)
    ap.add_argument("--load-timeout", type=float, default=1800.0)
    ns = ap.parse_args(argv)
    out = Path(ns.out)
    slot_dir = Path(ns.slot_dir).resolve()
    slot_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"config": ns.config, "checks": [], "ok": True}

    def check(name: str, ok: bool, **info):
        report["checks"].append({"name": name, "ok": bool(ok), **info})
        report["ok"] = report["ok"] and bool(ok)
        print(f"[session_e2e] {name}: {'ok' if ok else 'FAIL'} {json.dumps(info, default=str)[:300]}", flush=True)

    def start(tag: str):
        s = SE.Server(ns.config, ns.port, out.with_suffix(f".{tag}.server.log"), "--slot-save-path", str(slot_dir))
        took = s.wait_loaded(ns.load_timeout)
        check(f"{tag}: loaded", took is not None, after_s=took)
        return s if took is not None else None

    def stop(s, tag: str):
        if s is None or s.p.poll() is not None:
            return
        engines = s.engine_pids()
        s.p.send_signal(signal.SIGTERM)
        try:
            rc = s.p.wait(timeout=180)
        except subprocess.TimeoutExpired:
            rc = None
        gone = [SE.gone(pid, 120) for pid in engines]
        check(f"{tag}: graceful stop", rc is not None and all(g is not None for g in gone), server_exit=rc,
              chips_free_after_s=SE.free_within(60))

    turn1 = [{"role": "user", "content": notes_text(ns.notes)}]
    server = None
    try:
        if not SE.chips_free():
            check("setup", False, why="the chips are not free")
            return 2
        server = start("first")
        if server is None:
            return 1
        a1 = chat(ns.port, turn1)
        check("first: turn 1", a1["status"] == 200 and bool(a1["content"].strip()), usage=a1["usage"], wall_s=a1["wall_s"])
        status, raw = SE.http(ns.port, "/slots/0?action=save", {"filename": "c23.bin"})
        saved = json.loads(raw)
        check("first: save", status == 200 and (slot_dir / "c23.bin").exists(), body=saved,
              file_bytes=(slot_dir / "c23.bin").stat().st_size if (slot_dir / "c23.bin").exists() else None)
        stop(server, "first")
        turn2 = turn1 + [{"role": "assistant", "content": a1["content"]}, {"role": "user", "content": "Now name the first note's place."}]

        server = start("second")
        if server is None:
            return 1
        status, raw = SE.http(ns.port, "/slots/0?action=restore", {"filename": "c23.bin"})
        check("second: restore", status == 200, body=json.loads(raw))
        a2 = chat(ns.port, turn2)
        r2 = cached(a2)
        check("second: turn 2 reuses the restored conversation", a2["status"] == 200 and isinstance(r2, int) and r2 > 0, reused=r2,
              wall_s=a2["wall_s"], usage=a2["usage"])
        stop(server, "second")

        server = start("third")
        if server is None:
            return 1
        a3 = chat(ns.port, turn2)
        r3 = cached(a3)
        check("third: turn 2 without a restore (comparison)", a3["status"] == 200 and not r3, reused=r3, wall_s=a3["wall_s"],
              same_answer=a3["content"] == a2["content"])
        stop(server, "third")
        server = None
    except (RuntimeError, OSError, ValueError, KeyError) as e:
        check("error", False, why=f"{type(e).__name__}: {e}")
    finally:
        if server is not None and server.p.poll() is None:
            stop(server, "cleanup")
        out.write_text(json.dumps(report, indent=1, default=str) + "\n")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
