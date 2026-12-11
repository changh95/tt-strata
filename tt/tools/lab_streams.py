#!/usr/bin/env python3
"""Greedy streams of the records' prompts from an engine run-config, through the engine protocol (milestone Q-L; for the lab
backend, whose engine has no in-process records step as tt/tools/pack_records.py `device` has for the demo).

    lab_streams.py --config RUN_CONFIG.json --out streams.json [--prompts FILE] [--repeat N] [--concurrent B]

- Starts the engine as Strata's server does ([exe, "--serve", *args], the config's env and cwd), waits for READY.
- Sends every prompt of FILE (default: the demo's greedy records, tools/acceptance/greedy-prompts.jsonl; any JSONL of objects with
  `prompt` and `prompt_token_ids`) as a greedy `GEN 97`, and keeps the `T` tokens, the stop token included.
- `--repeat N` sends them all N times in the one engine process; a round with other tokens marks the stream and the file
  (`repeat_identical`, `deterministic`), as pack_records' `device` does.
- Writes pack_records' streams format, for `pack_records.py items` and `check` (Ref A'): engine_args, info (the INFO pairs), decode,
  close_errors, repeat, deterministic, streams [{prompt, prompt_token_ids, device_token_ids, finish}].
- `--concurrent B` (Q-L C1, gate C1-2): the engine runs B users (`--batch B` replaces the config's `--batch` / `--lab-users`) and
  answers READY ... multi=B; the prompts go in waves of B requests sent together (`GEN 97 rid=K ...`), each wave's streams read by
  rid, the next wave after the last DONE. The same schedule every round, so `--repeat` checks determinism under concurrency. The file
  is the same format (plus `concurrent` and every stream's `wave`), so Ref A' scores it as it scores a solo run.
The engine stops at EOS (the protocol has no stops-off request); pack_records cuts every stream at its first EOS anyway (cut_at_eos),
so the checked tokens are the same. Run it with nothing else on the chips, on cores 1-7 and 9-15, under tt/tools/thermal_log.py.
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
import paths  # noqa: E402

CONTINUATION = 97                     # pack_records.CONTINUATION


def read_prompts(path: Path) -> list[dict]:
    out = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        doc = json.loads(line)
        ids = doc.get("prompt_token_ids")
        if not isinstance(doc.get("prompt"), str) or not isinstance(ids, list) or not ids or not all(type(t) is int for t in ids):
            raise SystemExit(f"{path.name}:{number}: not an object with a prompt name and prompt_token_ids")
        out.append({"prompt": doc["prompt"], "prompt_token_ids": ids})
    if not out:
        raise SystemExit(f"no prompts in {path}")
    return out


def wait_ready(eng, timeout: float) -> tuple[dict, str | None]:
    """INFO pairs until READY; (info, None) on READY, else (info, why). A READY's `multi=N` is kept as info["_multi"]."""
    info: dict = {}
    deadline = time.monotonic() + timeout
    while True:
        item = eng.get(max(0.1, deadline - time.monotonic()))
        if item == "timeout" or time.monotonic() > deadline:
            return info, "no READY before the timeout"
        if item is None:
            return info, f"the engine closed stdout (rc {eng.p.poll()})"
        line = item[1]
        if line.startswith("INFO "):
            for pair in line[5:].split():
                k, _, v = pair.partition("=")
                info[k] = v
        elif line.startswith("READY"):
            info["_multi"] = next((int(w[6:]) for w in line.split()[2:] if w.startswith("multi=") and w[6:].isdigit()), 0)
            return info, None


def stream_of(eng, ids: list[int], timeout: float) -> tuple[list[int], str]:
    r = eng.gen(ids, CONTINUATION, timeout=timeout)
    if r["err"] is not None or r["done"] is None:
        raise RuntimeError(f"GEN failed: {r['err']}")
    return r["tokens"], r["done"][5]


def concurrent_args(args: list[str], b: int) -> list[str]:
    """The config's engine args with `--batch b` in place of any `--batch` / `--lab-users` (the engine's user slots)."""
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
            continue
        if a in ("--batch", "--lab-users"):
            skip = True
            continue
        if a.startswith(("--batch=", "--lab-users=")):
            continue
        out.append(a)
    return out + ["--batch", str(b)]


def waves(n: int, b: int) -> list[list[int]]:
    """Prompt indexes in waves of b, in file order."""
    return [list(range(i, min(i + b, n))) for i in range(0, n, b)]


class RidStreams:
    """Reads a multi-mode engine's lines (T|PP|DONE|ERR <rid> ...) into per-rid streams."""

    def __init__(self, eng):
        self.eng = eng
        self.next_rid = 1                             # never reused, as the server's rid_n

    def wave(self, prompts: list[list[int]], max_new: int, timeout: float) -> list[tuple[list[int], str]]:
        rids = []
        for ids in prompts:
            rids.append(self.next_rid)
            self.eng.send(f"GEN {max_new} rid={self.next_rid} {','.join(map(str, ids))}")
            self.next_rid += 1
        toks: dict[int, list[int]] = {r: [] for r in rids}
        ends: dict[int, list[str]] = {}
        deadline = time.monotonic() + timeout
        while len(ends) < len(rids):
            item = self.eng.get(max(0.1, deadline - time.monotonic()))
            if item == "timeout" or time.monotonic() > deadline:
                raise RuntimeError(f"wave {rids}: no DONE before the timeout ({len(ends)} of {len(rids)} ended)")
            if item is None:
                raise RuntimeError(f"the engine closed stdout (rc {self.eng.p.poll()})")
            head, _, rest = item[1].partition(" ")
            f = rest.split()
            if not f or not f[0].isdigit() or int(f[0]) not in toks:
                continue
            rid = int(f[0])
            if head == "T":
                toks[rid].append(int(f[1]))
            elif head == "DONE":
                ends[rid] = f
            elif head == "ERR":
                raise RuntimeError(f"GEN rid={rid} failed: {item[1]}")
        return [(toks[r], ends[r][5]) for r in rids]              # DONE <rid> <generated> <prompt> <ms> <ms> <finish> ...


def mark_repeats(streams: list[dict], rounds: list[list[list[int]]]) -> bool:
    ok = True
    for k, s in enumerate(streams):
        s["repeat_identical"] = all(r[k] == s["device_token_ids"] for r in rounds)
        ok = ok and s["repeat_identical"]
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, help="the engine's run-config (tt/serve/make_run_config.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default=str(paths.ACCEPTANCE_RECORDS))
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--concurrent", type=int, default=0, metavar="B",
                    help="run the prompts in waves of B concurrent requests on an engine with B users (2..8; 0 = one at a time)")
    ap.add_argument("--ready-timeout", type=float, default=1800.0)
    ap.add_argument("--gen-timeout", type=float, default=600.0)
    ns = ap.parse_args(argv)
    cfg = json.loads(Path(ns.config).read_text())
    prompts = read_prompts(Path(ns.prompts))
    out = Path(ns.out)
    if ns.concurrent and not 2 <= ns.concurrent <= 8:
        ap.error("--concurrent B needs 2..8 users")
    args = concurrent_args(cfg.get("args", []), ns.concurrent) if ns.concurrent else cfg.get("args", [])
    eng = S.Engine(cfg["exe"], args, cfg.get("cwd") or ".", out.with_suffix(".engine.err"), cfg.get("env"))
    streams: list[dict] = []
    rounds: list[list[list[int]]] = []
    info: dict = {}
    errors: list[str] = []
    deterministic = None
    try:
        info, why = wait_ready(eng, ns.ready_timeout)
        if why is None and ns.concurrent and info.get("_multi") != ns.concurrent:
            why = f"the engine answered READY with multi={info.get('_multi')}, not {ns.concurrent}"
        info.pop("_multi", None)
        if why is not None:
            errors.append(why)
            return 1
        if ns.concurrent:
            reader = RidStreams(eng)

            def one_round() -> list[tuple[list[int], str, int]]:
                got: list = [None] * len(prompts)
                for w, idx in enumerate(waves(len(prompts), ns.concurrent)):
                    for i, (toks, finish) in zip(idx, reader.wave([prompts[i]["prompt_token_ids"] for i in idx], CONTINUATION, ns.gen_timeout)):
                        got[i] = (toks, finish, w)
                return got

            for p, (toks, finish, w) in zip(prompts, one_round()):
                streams.append({"prompt": p["prompt"], "prompt_token_ids": p["prompt_token_ids"], "device_token_ids": toks, "finish": finish,
                                "wave": w})
                print(f"{p['prompt']}: {len(toks)} tokens ({finish}, wave {w})", flush=True)
            for k in range(1, ns.repeat):
                rounds.append([g[0] for g in one_round()])
                same = sum(a == s["device_token_ids"] for a, s in zip(rounds[-1], streams))
                print(f"repeat round {k}: {same}/{len(streams)} streams identical", flush=True)
        else:
            for p in prompts:
                toks, finish = stream_of(eng, p["prompt_token_ids"], ns.gen_timeout)
                streams.append({"prompt": p["prompt"], "prompt_token_ids": p["prompt_token_ids"], "device_token_ids": toks, "finish": finish})
                print(f"{p['prompt']}: {len(toks)} tokens ({finish})", flush=True)
            for k in range(1, ns.repeat):
                rounds.append([stream_of(eng, p["prompt_token_ids"], ns.gen_timeout)[0] for p in prompts])
                same = sum(a == s["device_token_ids"] for a, s in zip(rounds[-1], streams))
                print(f"repeat round {k}: {same}/{len(streams)} streams identical", flush=True)
        deterministic = mark_repeats(streams, rounds) if rounds else None
    except RuntimeError as e:
        errors.append(str(e))
    finally:
        try:
            eng.send("QUIT")
            rc = eng.p.wait(timeout=300)
            if rc != 0:
                errors.append(f"engine exit code {rc}")
        except Exception as e:                        # noqa: BLE001
            try:
                eng.p.terminate()
                eng.p.wait(timeout=60)
            except Exception:                         # noqa: BLE001
                eng.p.kill()
                eng.p.wait()
            errors.append(f"QUIT: {type(e).__name__}: {e}")
        backend = cfg.get("args", [])
        decode = backend[backend.index("--backend") + 1] if "--backend" in backend[:-1] else "demo"
        doc = {"engine_args": args, "info": info, "decode": decode, "close_errors": errors, "repeat": ns.repeat,
               "deterministic": deterministic, "streams": streams}
        if ns.concurrent:
            doc["concurrent"] = ns.concurrent
        out.write_text(json.dumps(doc, indent=1) + "\n")
    return 0 if not errors and deterministic is not False and len(streams) == len(prompts) else 1


if __name__ == "__main__":
    sys.exit(main())
