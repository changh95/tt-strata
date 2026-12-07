#!/usr/bin/env python3
"""Stage E smoke test of the engine on the device: start it the way Strata's server does (`[exe, "--serve", *args]` from a run-config), speak the line protocol, check the rules.

Standard library only; it holds no chip itself (the engine opens the chips of its profile, as in production; no lease, ADR-017). Phases, in one engine process:
  start      INFO / READY (`READY <allocated context - 64> stop`, 32704 at the 32K default), time to READY
  greedy     the demo's `json` record: the 96 tokens equal the CPU record (the start-up replay's own gate, through the protocol)
  repeat     the same request again: identical tokens, `RESUME n` before the first PP, DONE `reused` = n
  records    the other records the device matched in the demo's acceptance replay (code), same comparison
  sampled    temperature/top_p/top_k with a seed twice: identical tokens; another seed: a different stream
  stop       STOP after 5 tokens of a long request: DONE `cancel` within the limit, no token after DONE, the next request works
  errors     ids outside the vocabulary, prompt + max_new above the context READY announced: one ERR each, the engine stays usable
  long       (--long-tokens N) a prompt of N tokens: PP cadence, prefill time, STOP during the prefill
  quit       QUIT: exit code 0 and no process holds a /dev/tenstorrent node any more
    tt/tools/engine_smoke.py --config cfg.json --out report.json [--long-tokens 8192] [--phases start,greedy,...]
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "tools"))
import paths  # noqa: E402

RECORDS = paths.DATA / "ref" / "records.jsonl"
def ready_context(line: str | None) -> int | None:
    """The context of a `READY <n> stop` line, else None."""
    parts = (line or "").split()
    return int(parts[1]) if len(parts) == 3 and parts[0] == "READY" and parts[1].isdigit() and parts[2] == "stop" else None


LAB_DEFAULT_CONTEXT = 131072          # tt/engine/engine_lab.py DEFAULT_CONTEXT


def expected_ready_context(args: list[str]) -> int:
    """What READY must announce for these engine args: the demo's allocated context less its 64-token reserve (32,768 -> 32,704);
    the lab backend's --context (tt-lab's max_seq_len, all of it: no reserve), default 131,072; the fake backend's 32,704 otherwise
    (tt/engine/engine_fake.py)."""
    backend = args[args.index("--backend") + 1] if "--backend" in args[:-1] else None
    if backend == "lab":
        return int(args[args.index("--context") + 1]) if "--context" in args[:-1] else LAB_DEFAULT_CONTEXT
    if "--allocated-context" in args and backend == "demo":
        return int(args[args.index("--allocated-context") + 1]) - 64
    return 32704


ALL_PHASES = ("start", "greedy", "repeat", "records", "bitexact", "sampled", "stop", "errors", "long", "sigterm", "quit")      # the default run has neither long nor sigterm


class Engine:
    def __init__(self, exe: str, args: list[str], cwd: str, stderr_path: Path, env: dict | None = None):
        # the run-config's `env` reaches the engine as Strata's server passes it (serve/server.py:4431-4432)
        full_env = {**os.environ, **{str(k): str(v) for k, v in (env or {}).items()}}
        self.p = subprocess.Popen([exe, "--serve", *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(stderr_path, "w"), text=True, bufsize=1,
                                  cwd=cwd, env=full_env)
        self.q: queue.Queue = queue.Queue()
        self.lines: list[tuple[float, str]] = []
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            item = (time.monotonic(), line.rstrip("\n"))
            self.lines.append(item)
            self.q.put(item)
        self.q.put(None)

    def send(self, text: str):
        self.p.stdin.write(text + "\n")
        self.p.stdin.flush()

    def get(self, timeout: float):
        try:
            item = self.q.get(timeout=timeout)
        except queue.Empty:
            return "timeout"
        return item                                              # None = stdout closed

    def gen(self, ids: list[int], max_new: int, keys: str = "", timeout: float = 600.0, stop_after_tokens: int | None = None, stop_after_pp: int | None = None,
            sigterm_after_tokens: int | None = None):
        """One GEN; returns a dict with tokens, pp lines, resume, done, err and timings. Optionally sends STOP after N tokens / N PP lines."""
        self.send(f"GEN {max_new}{(' ' + keys) if keys else ''} {','.join(map(str, ids))}")
        t0 = time.monotonic()
        r = {"tokens": [], "pp": [], "resume": None, "done": None, "err": None, "t_first_token": None, "stop_sent_at": None, "done_at": None, "t_start": t0, "pp_times": []}
        deadline = t0 + timeout
        while True:
            item = self.get(max(0.1, deadline - time.monotonic()))
            if item == "timeout" or time.monotonic() > deadline:
                r["err"] = "timeout"
                return r
            if item is None:
                r["err"] = "engine closed stdout"
                return r
            t, line = item
            if line.startswith("T "):
                r["tokens"].append(int(line.split()[1]))
                if r["t_first_token"] is None:
                    r["t_first_token"] = t - t0
                if stop_after_tokens is not None and len(r["tokens"]) == stop_after_tokens and r["stop_sent_at"] is None:
                    self.send("STOP"); r["stop_sent_at"] = time.monotonic()
                if sigterm_after_tokens is not None and len(r["tokens"]) == sigterm_after_tokens and r["stop_sent_at"] is None:
                    os.kill(self.p.pid, signal.SIGTERM); r["stop_sent_at"] = time.monotonic()      # what the engine gets when the server dies (engine_lifeline.py)
            elif line.startswith("PP "):
                r["pp"].append(line); r["pp_times"].append(t - t0)
                if stop_after_pp is not None and len(r["pp"]) == stop_after_pp and r["stop_sent_at"] is None:
                    self.send("STOP"); r["stop_sent_at"] = time.monotonic()
            elif line.startswith("RESUME "):
                r["resume"] = int(line.split()[1])
            elif line.startswith("DONE"):
                r["done"] = line.split(); r["done_at"] = t
                return r
            elif line.startswith("ERR"):
                r["err"] = line; r["done_at"] = t
                return r


def load_record(name: str) -> tuple[list[int], list[int]]:
    for line in open(RECORDS):                                   # RECORDS may be replaced by --records
        item = json.loads(line)
        if item["name"] == name:
            n = item["prompt_tokens"]
            return item["ids"][:n], item["ids"][n:]
    raise SystemExit(f"no record {name!r} in {RECORDS}")


def device_holders(dev_dir: str = "/dev/tenstorrent", proc: Path = Path("/proc")) -> list[int]:
    """pids that hold a node of dev_dir open (read from /proc/<pid>/fd; nothing is opened). Without a lease this is how a run shows the chips are free again."""
    holders = []
    for d in proc.iterdir():
        if not d.name.isdigit():
            continue
        try:
            if any(os.readlink(f).startswith(dev_dir + "/") for f in (d / "fd").iterdir()):
                holders.append(int(d.name))
        except OSError:                                           # another user's process, or one that just ended
            continue
    return holders


def chips_free(before: frozenset = frozenset()) -> bool:
    """no process holds a node that did not hold one before the engine started (`before`: device_holders() then). A device run starts on free
    chips (its script checks), so there it means no holder at all; a fake-engine run beside a device job is not failed by that job."""
    return not set(device_holders()) - set(before)


def main(argv: list[str]) -> int:
    global RECORDS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ready-timeout", type=float, default=3600.0)
    ap.add_argument("--phases", default=",".join(p for p in ALL_PHASES if p not in ("long", "sigterm")))
    ap.add_argument("--long-tokens", type=int, default=0, help="enables the long phase with a prompt of this many tokens")
    ap.add_argument("--stop-limit-s", type=float, default=5.0)
    ap.add_argument("--records", default=str(RECORDS), help="the CPU greedy records (JSONL: name, prompt_tokens, ids); default: Ref A's records in strata-data")
    ns = ap.parse_args(argv)
    RECORDS = Path(ns.records)
    cfg = json.load(open(ns.config))
    phases = [p for p in ns.phases.split(",") if p]
    if ns.long_tokens and "long" not in phases:
        phases.insert(phases.index("quit") if "quit" in phases else len(phases), "long")
    held_before = frozenset(device_holders())                 # (other processes' holds: not the engine's to release)
    report: dict = {"config": ns.config, "phases": {}, "ok": True, "device_holders_before": sorted(held_before)}
    stderr_path = Path(ns.out).with_suffix(".engine.err")
    t_launch = time.monotonic()
    eng = Engine(cfg["exe"], cfg["args"], cfg.get("cwd") or ".", stderr_path, cfg.get("env"))

    def check(phase: str, ok: bool, **info):
        report["phases"].setdefault(phase, {"ok": True, "checks": []})
        report["phases"][phase]["checks"].append({"ok": bool(ok), **info})
        if not ok:
            report["phases"][phase]["ok"] = False; report["ok"] = False
        print(f"[smoke] {phase}: {'ok  ' if ok else 'FAIL'} {json.dumps(info, default=str)[:300]}", flush=True)

    def finish(rc: int) -> int:
        Path(ns.out).write_text(json.dumps(report, indent=1, default=str, sort_keys=True) + "\n")
        return rc

    try:
        # start
        info_lines, ready = [], None
        deadline = t_launch + ns.ready_timeout
        while ready is None:
            item = eng.get(max(0.1, deadline - time.monotonic()))
            if item == "timeout" or item is None or time.monotonic() > deadline:
                check("start", False, why="no READY", last=[l for _, l in eng.lines][-3:], rc=eng.p.poll())
                raise SystemExit(finish(1))
            line = item[1]
            if line.startswith("INFO"):
                info_lines.append(line)
            elif line.startswith("READY"):
                ready = line
        ready_ctx = ready_context(ready)
        want_ctx = expected_ready_context(cfg["args"])
        check("start", ready_ctx is not None and ready_ctx == want_ctx, ready=ready, expected=f"READY {want_ctx} stop",
              ready_s=round(time.monotonic() - t_launch, 1), info=info_lines)

        def run(name, ids, max_new, **kw):
            r = eng.gen(ids, max_new, **kw)
            return r

        if "greedy" in phases:
            ids, expected = load_record("acceptance-json")
            r = run("greedy", ids, len(expected))
            check("greedy", r["tokens"] == expected and r["done"] is not None and r["done"][5] in ("length", "stop"), tokens=len(r["tokens"]), equal=r["tokens"] == expected,
                  done=r["done"], first_token_s=r["t_first_token"], pp=len(r["pp"]))
            first = r
        if "repeat" in phases and "greedy" in phases:
            r = run("repeat", ids, len(expected))
            check("repeat", r["tokens"] == first["tokens"], identical=r["tokens"] == first["tokens"], resume=r["resume"], reused=(r["done"] or [None] * 9)[8] if r["done"] else None,
                  first_token_s=r["t_first_token"])
        if "records" in phases:
            for name in ("acceptance-code",):
                ids2, expected2 = load_record(name)
                r = run("records", ids2, len(expected2))
                check("records", r["tokens"] == expected2, record=name, tokens=len(r["tokens"]), equal=r["tokens"] == expected2, done=r["done"])
        if "bitexact" in phases:                                  # gate G8: the same greedy request, each time from a fresh prefill, gives the same tokens
            idsj, expj = load_record("acceptance-json")
            idsc, expc = load_record("acceptance-chat")
            js, cs, resumes = [], [], []
            for _ in range(3):
                a = run("bitexact", idsj, len(expj))
                b = run("bitexact", idsc, len(expc))                 # a different prompt replaces the cached prefix: the next json run prefills again
                js.append(a["tokens"]); cs.append(b["tokens"]); resumes.append(a["resume"])
            check("bitexact", js[0] == js[1] == js[2] and len(js[0]) == len(expj), json_runs_identical=js[0] == js[1] == js[2], tokens=len(js[0]), equals_cpu_record=js[0] == expj)
            check("bitexact", cs[0] == cs[1] == cs[2] and len(cs[0]) > 0, chat_runs_identical=cs[0] == cs[1] == cs[2], tokens=len(cs[0]))
            check("bitexact", all(r is None for r in resumes), fresh_prefill_each_time=all(r is None for r in resumes), resume_lines=resumes)
        if "sampled" in phases:
            ids3, _ = load_record("acceptance-chat")
            k = "temperature=0.7 top_p=0.8 top_k=20"
            a = run("sampled", ids3, 48, keys=f"{k} seed=1234")
            b = run("sampled", ids3, 48, keys=f"{k} seed=1234")
            c = run("sampled", ids3, 48, keys=f"{k} seed=4321")
            check("sampled", a["tokens"] == b["tokens"] and len(a["tokens"]) > 0, same_seed_identical=a["tokens"] == b["tokens"], n=len(a["tokens"]), done=a["done"])
            check("sampled", a["tokens"] != c["tokens"], other_seed_differs=a["tokens"] != c["tokens"])
        if "stop" in phases:
            ids4, _ = load_record("acceptance-json")
            r = run("stop", ids4, 400, stop_after_tokens=5)
            lat = (r["done_at"] - r["stop_sent_at"]) if r["done_at"] and r["stop_sent_at"] else None
            check("stop", r["done"] is not None and r["done"][5] == "cancel" and lat is not None and lat < ns.stop_limit_s, tokens=len(r["tokens"]), finish=(r["done"] or [None] * 6)[5], stop_to_done_s=lat)
            time.sleep(0.5)
            extra = [l for t, l in eng.lines if t > (r["done_at"] or 0) and l.startswith(("T ", "PP "))]
            check("stop", not extra, lines_after_done=extra[:3])
            r2 = run("stop", ids4, 16)
            check("stop", len(r2["tokens"]) == 16 and r2["done"] is not None, next_request_tokens=len(r2["tokens"]), done=r2["done"])
        if "errors" in phases:
            r = run("errors", [999999999, 1, 2], 4)
            check("errors", r["err"] is not None and str(r["err"]).startswith("ERR"), err=r["err"])
            r = run("errors", [1] * 10, (ready_ctx or 32704) + 100)          # above the context the engine announced
            check("errors", r["err"] is not None and str(r["err"]).startswith("ERR"), err=r["err"])
            r = run("errors", load_record("acceptance-json")[0], 8)
            check("errors", len(r["tokens"]) == 8 and r["done"] is not None, usable_after=len(r["tokens"]))
        if "long" in phases and ns.long_tokens:
            base = load_record("acceptance-document")[0]
            ids5 = (base * (ns.long_tokens // len(base) + 1))[:ns.long_tokens]
            t0 = time.monotonic()
            r = run("long", ids5, 8, timeout=3 * 3600)
            gaps = [b - a for a, b in zip(r["pp_times"], r["pp_times"][1:])]
            check("long", r["done"] is not None and len(r["tokens"]) == 8, prompt_tokens=ns.long_tokens, wall_s=round(time.monotonic() - t0, 1), pp_lines=len(r["pp"]),
                  max_pp_gap_s=round(max(gaps), 1) if gaps else None, first_token_s=r["t_first_token"], last_pp=r["pp"][-1] if r["pp"] else None, done=r["done"])
            # STOP inside a prefill needs a prompt that shares no prefix with the previous one (the session reuses a common prefix: no prefill, no PP lines)
            ids6 = ids5[1000:] + ids5[:1000]
            assert ids6[0] != ids5[0]
            r = run("long", ids6, 64, timeout=3 * 3600, stop_after_pp=3)
            lat = (r["done_at"] - r["stop_sent_at"]) if r["done_at"] and r["stop_sent_at"] else None
            check("long", r["done"] is not None and r["done"][5] == "cancel" and lat is not None and lat < 3 * ns.stop_limit_s, stop_in_prefill_to_done_s=lat, finish=(r["done"] or [None] * 6)[5],
                  tokens=len(r["tokens"]), pp_lines_before_done=len(r["pp"]), resume=r["resume"])
            r = run("long", ids6[:64], 8)                                      # the engine is usable after a stopped prefill
            check("long", len(r["tokens"]) == 8 and r["done"] is not None, usable_after_stopped_prefill=len(r["tokens"]), done=r["done"])
        if "sigterm" in phases:                                   # an alternative to quit: the engine ends here
            ids7, _ = load_record("acceptance-json")
            r = run("sigterm", ids7, 400, sigterm_after_tokens=5, timeout=120)
            try:
                rc = eng.p.wait(timeout=300)
            except subprocess.TimeoutExpired:
                rc = None
            took = round(time.monotonic() - r["stop_sent_at"], 2) if r["stop_sent_at"] else None
            t_exit = time.monotonic()
            free_after = None
            for _ in range(120):
                if chips_free(held_before):
                    free_after = round(time.monotonic() - t_exit, 1)
                    break
                time.sleep(0.5)
            check("sigterm", rc == 0 and took is not None and took < 60, exit_code=rc, signal_to_exit_s=took, tokens_before=len(r["tokens"]), done=r["done"])
            check("sigterm", free_after is not None, chips_free_after_s=free_after)
        if "quit" in phases:
            eng.send("QUIT")
            try:
                rc = eng.p.wait(timeout=300)
            except subprocess.TimeoutExpired:
                rc = None
            t_exit = time.monotonic()
            free_after = None
            for _ in range(120):                                  # the chips must be free again soon after the exit: poll, and say how soon
                if chips_free(held_before):
                    free_after = round(time.monotonic() - t_exit, 1)
                    break
                time.sleep(0.5)
            check("quit", rc == 0, exit_code=rc)
            check("quit", free_after is not None, chips_free_after_s=free_after)
    except SystemExit as e:
        return int(e.code or 0)
    except BaseException as e:                                    # noqa: BLE001
        check("driver", False, error=f"{type(e).__name__}: {e}")
    finally:
        if eng.p.poll() is None:
            eng.p.send_signal(signal.SIGTERM)                     # the engine closes the mesh on SIGTERM; never SIGKILL a process that holds the chips
            try:
                eng.p.wait(timeout=300)
            except subprocess.TimeoutExpired:
                print("[smoke] the engine did not exit 300 s after SIGTERM: leaving it; stop and report", flush=True)
    return finish(0 if report["ok"] else 1)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
