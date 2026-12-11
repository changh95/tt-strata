#!/usr/bin/env python3
"""Prefix reuse through the engine protocol (milestone Q-L C1, gate C1-4): a warm request that restores a cached prefix against the
same request read cold.

    prefix_check.py warm --config PREFIX_ON.json  --out warm.json [--lens 4096,8192,32768,126976] [--suffix 200] [--gen 64]
    prefix_check.py cold --config PREFIX_OFF.json --warm warm.json --out cold.json

For every length L the prompt P is L tokens (record prompts tiled), S is --suffix other tokens, and each request is a greedy GEN.
- warm (one engine, prefix cache on): R1 = P (gen G), then R2 = P + S (gen G), then R3 = P + reply(R1) + S (gen G).
  `--evict N` (Q-L C2-1) sends N filler requests between R1 and R2 (each its own --filler-len-token prompt), so that a small GDDR6 cache
  (e.g. --lab-prefix-slots 4) evicts P's entries before R2: with the host-RAM tier on, R2 and R3 then restore from RAM.
  R2 restores the snapshot tt-lab saved at the end of R1's prompt; R3 the one it saved at R1's end (prompt and reply).
- cold (one engine, prefix cache off): R2 and R3 again, read from position 0.
Checks (cold writes them into its --out, and exits 1 if one fails):
- prompt_prefix (R2): warm == cold token for token, and warm reused == L (RESUME and DONE). The chunks line up when L is a multiple of
  4,096 and S is longer than 96 tokens (both sides then read S with Track 3 from L): a lossless restore gives the same tokens.
- conversation (R3): reported, not gated - the reply's KV came from decode rounds in the warm run and from the prefill in the cold one,
  so the two differ by rounding; the number of equal leading tokens and the reuse are recorded.
TTFT (time to the first T line) of each request is recorded. Run it with nothing else on the chips, under tt/tools/thermal_log.py.

Session files (Q-L C2-3; one user, prefix cache on):
    prefix_check.py save    --config CFG --session-dir DIR --out save.json
    prefix_check.py restore --config CFG --saved save.json --out restore.json
- save: per length, R1 = P, then `SAVE DIR/sess-L.q38pfx`, then R3 = P + reply(R1) + S in the same process.
- restore (a fresh engine): `RESTORE` each file, then R3 again. Gate: R3's tokens and reuse equal the saving process's, the restored
  token count equals the saved one, and the reuse is > 0.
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
import paths  # noqa: E402

DEFAULT_LENS = (4096, 8192, 32768, 126976)


def tile(src: list[int], n: int) -> list[int]:
    if not src:
        raise ValueError("no tokens to tile")
    return [src[i % len(src)] for i in range(n)]


def build_case(prompts: list[dict], length: int, suffix: int) -> tuple[list[int], list[int]]:
    """P (length tokens: the first record's prompt tiled) and S (suffix tokens: the second record's prompt tiled)."""
    if len(prompts) < 2:
        raise ValueError("need two prompts")
    return tile(prompts[0]["prompt_token_ids"], length), tile(prompts[1]["prompt_token_ids"], suffix)


def filler(prompts: list[dict], k: int, n: int) -> list[int]:
    """Filler request k (0 <= k < 100,000): n tokens of the third record's prompt (else the second's), shifted by k, after a token of
    its own (1,000 + k, inside the vocabulary)."""
    if not 0 <= k < 100000:
        raise ValueError(f"filler number {k} out of range")
    src = prompts[2 if len(prompts) > 2 else 1]["prompt_token_ids"]
    return [1000 + k] + [src[(i + k) % len(src)] for i in range(n - 1)]


def leading_equal(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def one(eng, ids: list[int], gen: int, timeout: float) -> dict:
    r = eng.gen(ids, gen, timeout=timeout)
    if r["err"] is not None or r["done"] is None:
        raise RuntimeError(f"GEN of {len(ids)} tokens failed: {r['err']}")
    done = r["done"]
    reused = int(done[8]) if len(done) > 8 and done[8].lstrip("-").isdigit() else None
    return {"n_prompt": len(ids), "tokens": r["tokens"], "finish": done[5] if len(done) > 5 else None, "resume": r["resume"],
            "reused": reused, "ttft_s": r["t_first_token"], "done": done}


def session_cmd(eng, cmd: str, path: str, timeout: float = 600.0) -> dict:
    """SAVE / RESTORE <path>: {"ok", "line", "tokens", "bytes", "ms"} from the SAVED / RESTORED line, or the SERR / FATAL line."""
    eng.send(f"{cmd} {path}")
    want = "SAVED" if cmd == "SAVE" else "RESTORED"
    deadline = time.monotonic() + timeout
    while True:
        item = eng.get(max(0.1, deadline - time.monotonic()))
        if item == "timeout" or time.monotonic() > deadline:
            return {"ok": False, "line": "timeout"}
        if item is None:
            return {"ok": False, "line": "the engine closed stdout"}
        f = item[1].split()
        if not f:
            continue
        if f[0] == want and len(f) == 4:
            return {"ok": True, "line": item[1], "tokens": int(f[1]), "bytes": int(f[2]), "ms": float(f[3])}
        if f[0] in ("SERR", "FATAL", "ERR"):
            return {"ok": False, "line": item[1]}


def check_session(saved: dict, restored: dict) -> dict:
    out = {"lengths": [], "pass": bool(saved.get("cases")) and len(saved.get("cases", [])) == len(restored.get("cases", []))}
    for sc, rc in zip(saved.get("cases", []), restored.get("cases", [])):
        a, b = sc["r3"], rc["r3"]
        row = {"length": sc["length"], "saved_tokens": sc["saved"].get("tokens"), "restored_tokens": rc["restored"].get("tokens"),
               "file_bytes": sc["saved"].get("bytes"), "save_ms": sc["saved"].get("ms"), "restore_ms": rc["restored"].get("ms"),
               "equal": a["tokens"] == b["tokens"] and len(a["tokens"]) > 0, "leading_equal": leading_equal(a["tokens"], b["tokens"]),
               "n": len(a["tokens"]), "reused_saving": a["reused"], "reused_restored": b["reused"],
               "ttft_saving_s": a["ttft_s"], "ttft_restored_s": b["ttft_s"]}
        row["pass"] = (bool(sc["saved"].get("ok")) and bool(rc["restored"].get("ok")) and row["equal"] and row["saved_tokens"] == row["restored_tokens"]
                       and (row["reused_restored"] or 0) > 0 and row["reused_restored"] == row["reused_saving"])
        out["lengths"].append(row)
        out["pass"] = out["pass"] and row["pass"]
    return out


def check(warm: dict, cold: dict) -> dict:
    """The gate's verdict over every length: prompt_prefix exact and reused == L; conversation reported."""
    out = {"lengths": [], "pass": True}
    for w, c in zip(warm["cases"], cold["cases"]):
        L = w["length"]
        w2, c2 = w["r2"], c["r2"]
        exact = w2["tokens"] == c2["tokens"] and len(w2["tokens"]) > 0
        reuse_ok = w2["reused"] == L and (w2["resume"] in (None, L))
        w3, c3 = w["r3"], c["r3"]
        row = {"length": L, "prompt_prefix_exact": exact, "prompt_prefix_reused": w2["reused"], "prompt_prefix_resume": w2["resume"],
               "prompt_prefix_leading_equal": leading_equal(w2["tokens"], c2["tokens"]), "prompt_prefix_n": len(c2["tokens"]),
               "ttft_warm_s": w2["ttft_s"], "ttft_cold_s": c2["ttft_s"],
               "conversation_leading_equal": leading_equal(w3["tokens"], c3["tokens"]), "conversation_n": len(c3["tokens"]),
               "conversation_reused": w3["reused"], "conversation_ttft_warm_s": w3["ttft_s"], "conversation_ttft_cold_s": c3["ttft_s"],
               "pass": exact and reuse_ok}
        out["lengths"].append(row)
        out["pass"] = out["pass"] and row["pass"]
    if len(warm["cases"]) != len(cold["cases"]) or not warm["cases"]:
        out["pass"] = False
    return out


def run(cfg: dict, out: Path, work) -> tuple[dict, list[str]]:
    eng = S.Engine(cfg["exe"], cfg.get("args", []), cfg.get("cwd") or ".", out.with_suffix(".engine.err"), cfg.get("env"))
    errors: list[str] = []
    info: dict = {}
    result: dict = {}
    try:
        info, why = LS.wait_ready(eng, 1800.0)
        if why is not None:
            errors.append(why)
        else:
            result = work(eng)
    except (RuntimeError, ValueError) as e:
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
    return {"engine_args": cfg.get("args", []), "info": info, **result}, errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("phase", choices=("warm", "cold", "save", "restore"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--warm", help="cold: the warm phase's --out")
    ap.add_argument("--session-dir", help="save: where the session files go")
    ap.add_argument("--saved", help="restore: the save phase's --out")
    ap.add_argument("--prompts", default=str(paths.ACCEPTANCE_RECORDS))
    ap.add_argument("--lens", default=",".join(map(str, DEFAULT_LENS)))
    ap.add_argument("--suffix", type=int, default=200)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--gen-timeout", type=float, default=900.0)
    ap.add_argument("--evict", type=int, default=0, help="warm: filler requests between R1 and R2 (Q-L C2-1)")
    ap.add_argument("--filler-len", type=int, default=300)
    ns = ap.parse_args(argv)
    cfg = json.loads(Path(ns.config).read_text())
    out = Path(ns.out)
    prompts = LS.read_prompts(Path(ns.prompts))
    if ns.phase == "warm":
        lens = [int(x) for x in ns.lens.split(",") if x]

        def work(eng) -> dict:
            cases = []
            for L in lens:
                p, s = build_case(prompts, L, ns.suffix)
                r1 = one(eng, p, ns.gen, ns.gen_timeout)
                for k in range(ns.evict):
                    one(eng, filler(prompts, 16 * len(cases) + k, ns.filler_len), 8, ns.gen_timeout)
                r2 = one(eng, p + s, ns.gen, ns.gen_timeout)
                r3 = one(eng, p + r1["tokens"] + s, ns.gen, ns.gen_timeout)
                cases.append({"length": L, "suffix": ns.suffix, "r1": r1, "r2": r2, "r3": r3})
                print(f"warm L={L}: R1 {len(r1['tokens'])} tok ttft {r1['ttft_s']:.2f}s | R2 reused {r2['reused']} ttft "
                      f"{r2['ttft_s']:.3f}s | R3 reused {r3['reused']} ttft {r3['ttft_s']:.3f}s", flush=True)
            return {"phase": "warm", "suffix": ns.suffix, "gen": ns.gen, "evict": ns.evict, "cases": cases}

        doc, errors = run(cfg, out, work)
        doc["errors"] = errors
        out.write_text(json.dumps(doc, indent=1) + "\n")
        return 0 if not errors and len(doc.get("cases", [])) == len(lens) else 1

    if ns.phase == "save":
        if not ns.session_dir:
            raise SystemExit("save needs --session-dir")
        lens = [int(x) for x in ns.lens.split(",") if x]

        def work_save(eng) -> dict:
            cases = []
            for L in lens:
                p, s = build_case(prompts, L, ns.suffix)
                r1 = one(eng, p, ns.gen, ns.gen_timeout)
                path = str(Path(ns.session_dir).resolve() / f"sess-{L}.q38pfx")
                saved = session_cmd(eng, "SAVE", path)
                r3 = one(eng, p + r1["tokens"] + s, ns.gen, ns.gen_timeout)
                cases.append({"length": L, "suffix": ns.suffix, "r1": r1, "path": path, "saved": saved, "r3": r3})
                print(f"save L={L}: {saved['line']} | R3 reused {r3['reused']} ttft {r3['ttft_s']:.3f}s", flush=True)
            return {"phase": "save", "suffix": ns.suffix, "gen": ns.gen, "cases": cases}

        doc, errors = run(cfg, out, work_save)
        doc["errors"] = errors
        out.write_text(json.dumps(doc, indent=1) + "\n")
        return 0 if not errors and len(doc.get("cases", [])) == len(lens) and all(c["saved"]["ok"] for c in doc["cases"]) else 1

    if ns.phase == "restore":
        if not ns.saved:
            raise SystemExit("restore needs --saved")
        saved_doc = json.loads(Path(ns.saved).read_text())

        def work_restore(eng) -> dict:
            cases = []
            for sc in saved_doc["cases"]:
                p, s = build_case(prompts, sc["length"], sc["suffix"])
                restored = session_cmd(eng, "RESTORE", sc["path"])
                r3 = one(eng, p + sc["r1"]["tokens"] + s, saved_doc["gen"], ns.gen_timeout)
                cases.append({"length": sc["length"], "restored": restored, "r3": r3})
                print(f"restore L={sc['length']}: {restored['line']} | R3 reused {r3['reused']} ttft {r3['ttft_s']:.3f}s", flush=True)
            return {"phase": "restore", "cases": cases}

        doc, errors = run(cfg, out, work_restore)
        doc["errors"] = errors
        verdict = check_session(saved_doc, doc) if not errors else {"pass": False, "lengths": []}
        doc["check"] = verdict
        out.write_text(json.dumps(doc, indent=1) + "\n")
        for row in verdict["lengths"]:
            print(f"L={row['length']}: {'EQUAL' if row['equal'] else 'DIFF'} ({row['leading_equal']}/{row['n']}), saved {row['saved_tokens']} tokens "
                  f"({row['file_bytes']} B, {row['save_ms']} ms), restored {row['restored_tokens']} ({row['restore_ms']} ms), reused "
                  f"{row['reused_saving']} / {row['reused_restored']}, first token {row['ttft_saving_s']:.3f} / {row['ttft_restored_s']:.3f} s",
                  flush=True)
        print(f"prefix_check sessions: {'PASS' if verdict['pass'] and not errors else 'FAIL'}", flush=True)
        return 0 if verdict["pass"] and not errors else 1

    if not ns.warm:
        raise SystemExit("cold needs --warm")
    warm = json.loads(Path(ns.warm).read_text())

    def work_cold(eng) -> dict:
        cases = []
        for w in warm["cases"]:
            p, s = build_case(prompts, w["length"], w["suffix"])
            r2 = one(eng, p + s, warm["gen"], ns.gen_timeout)
            r3 = one(eng, p + w["r1"]["tokens"] + s, warm["gen"], ns.gen_timeout)
            cases.append({"length": w["length"], "r2": r2, "r3": r3})
            print(f"cold L={w['length']}: R2 ttft {r2['ttft_s']:.3f}s | R3 ttft {r3['ttft_s']:.3f}s", flush=True)
        return {"phase": "cold", "cases": cases}

    doc, errors = run(cfg, out, work_cold)
    doc["errors"] = errors
    verdict = check(warm, doc) if not errors else {"pass": False, "lengths": []}
    doc["check"] = verdict
    out.write_text(json.dumps(doc, indent=1) + "\n")
    for row in verdict["lengths"]:
        print(f"L={row['length']}: prompt_prefix {'EXACT' if row['prompt_prefix_exact'] else 'DIFF'} "
              f"({row['prompt_prefix_leading_equal']}/{row['prompt_prefix_n']}, reused {row['prompt_prefix_reused']}, "
              f"resume {row['prompt_prefix_resume']}), ttft warm {row['ttft_warm_s']:.3f}s cold {row['ttft_cold_s']:.3f}s | "
              f"conversation {row['conversation_leading_equal']}/{row['conversation_n']} equal, reused {row['conversation_reused']}",
              flush=True)
    print(f"prefix_check: {'PASS' if verdict['pass'] and not errors else 'FAIL'}", flush=True)
    return 0 if verdict["pass"] and not errors else 1


if __name__ == "__main__":
    sys.exit(main())
