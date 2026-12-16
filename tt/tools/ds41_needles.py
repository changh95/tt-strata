#!/usr/bin/env python3
"""Q-D D4a: needle prompts for DeepSeek-V4.1-Flash's long context and their check through the serving engine (the protocol).

    ds41_needles.py make --out needles.jsonl [--specs 32768:0.1,32768:0.5,32768:0.9,131040:0.5]
        Strata's standard-v1 haystack (bench/prompts/standard-v1: "record{:06d}: alpha beta ..." lines) with one line
        "The secret passkey is NNNNN." at the given depth, then the question; ds_ref's chat form without thinking; as many records as
        fit the target in DeepSeek tokens (within 2%). Rows: {name, prompt_ids, passkey, target, depth}.
    ds41_needles.py run --config cfg.json --prompts needles.jsonl --out report.json
        each prompt through the engine (greedy, 24 new tokens); the answer is right when the passkey's digits appear in its text.

Run with the tt-metal Python (tokenizers), no chips for `make`.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ds41_ttft_prompts as TP  # noqa: E402

QUESTION = "What is the secret passkey stated somewhere in the records above? Answer with the number only."


def text_for(n: int, depth: float, passkey: int, fmt: str) -> str:
    at = int(round(n * depth))
    lines = ["[case needle]"]
    for i in range(1, n + 1):
        if i == at + 1:
            lines.append(f"The secret passkey is {passkey}.")
        lines.append(fmt.format(i))
    if at >= n:
        lines.append(f"The secret passkey is {passkey}.")
    lines.append(QUESTION)
    return "\n".join(lines)


def cmd_make(ns) -> int:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(ns.tokenizer)
    fmt = json.loads(TP.BUILD.read_text())["record_format"]
    rng = random.Random(1214)
    rows = []
    for spec in ns.specs.split(","):
        target_s, depth_s = spec.split(":")
        target, depth = int(target_s), float(depth_s)
        passkey = rng.randrange(10000, 99999)
        lo, hi = 1, 1
        while len(TP.ids_for(tok, text_for(hi, depth, passkey, fmt))) <= target:
            lo, hi = hi, hi * 2
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if len(TP.ids_for(tok, text_for(mid, depth, passkey, fmt))) <= target:
                lo = mid
            else:
                hi = mid
        ids = TP.ids_for(tok, text_for(lo, depth, passkey, fmt))
        if abs(len(ids) - target) > 0.02 * target:
            raise SystemExit(f"{spec}: {len(ids)} tokens is not within 2% of {target}")
        name = f"needle-{round(target / 1024)}k-{int(depth * 100)}"
        rows.append({"name": name, "prompt_ids": ids, "passkey": passkey, "target": target, "depth": depth})
        print(f"{name}: {lo} records, {len(ids)} tokens, passkey {passkey}")
    with open(ns.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return 0


def cmd_run(ns) -> int:
    sys.path.insert(0, str(HERE))
    import engine_smoke as S
    import lab_streams as LS
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(ns.tokenizer)
    cfg = json.loads(Path(ns.config).read_text())
    prompts = [json.loads(x) for x in Path(ns.prompts).read_text().splitlines() if x.strip()]
    out = Path(ns.out)
    eng = S.Engine(cfg["exe"], cfg["args"], cfg["cwd"], out.with_suffix(".engine.err"), cfg.get("env"))
    rep: dict = {"config": ns.config, "rows": []}
    t0 = time.monotonic()
    info, why = LS.wait_ready(eng, 1800.0)
    rep["ready_s"] = round(time.monotonic() - t0, 1)
    if why:
        rep["error"] = why
        out.write_text(json.dumps(rep, indent=1))
        return 1
    for p in prompts:
        r = eng.gen(p["prompt_ids"], 24, timeout=float(ns.gen_timeout))
        text = tok.decode(r["tokens"], skip_special_tokens=True) if r["tokens"] else ""
        ok = r["err"] is None and str(p["passkey"]) in text.replace(",", "").replace(" ", "")
        row = {"name": p["name"], "tokens": len(p["prompt_ids"]), "passkey": p["passkey"], "answer": text, "ok": ok, "err": r["err"],
               "prompt_ms": float(r["done"][3]) if r["done"] else None, "t_first_token_s": r["t_first_token"], "done": r["done"]}
        if r["done"] and float(r["done"][4]) > 0 and int(r["done"][1]) > 1:   # decode steps after the prompt's own token
            row["decode_tok_s"] = round((int(r["done"][1]) - 1) / (float(r["done"][4]) / 1000.0), 3)
        rep["rows"].append(row)
        out.write_text(json.dumps(rep, indent=1))
        print(f"{p['name']}: {len(p['prompt_ids'])} tokens, passkey {p['passkey']}, answer {text!r} {'ok' if ok else 'WRONG'}, "
              f"prompt {row['prompt_ms']} ms, decode {row.get('decode_tok_s')} tok/s", flush=True)
    eng.send("QUIT")
    try:
        rep["rc"] = eng.p.wait(timeout=300)
    except Exception:                                    # noqa: BLE001
        rep["rc"] = None
    rep["correct"] = sum(1 for x in rep["rows"] if x["ok"])
    out.write_text(json.dumps(rep, indent=1))
    print(f"needles: {rep['correct']} of {len(rep['rows'])}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--out", required=True)
    m.add_argument("--specs", default="32768:0.1,32768:0.5,32768:0.9,131040:0.5")   # 131,040 + 24 new tokens fit a 131,072 context
    m.add_argument("--tokenizer", default=str(TP.ORIG_TOKENIZER))
    r = sub.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument("--prompts", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--tokenizer", default=str(TP.ORIG_TOKENIZER))
    r.add_argument("--gen-timeout", type=float, default=36000.0)
    ns = ap.parse_args(argv)
    return {"make": cmd_make, "run": cmd_run}[ns.cmd](ns)


if __name__ == "__main__":
    sys.exit(main())
