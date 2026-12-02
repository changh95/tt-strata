#!/usr/bin/env python3
"""Start-up replay records (gate G5) for a Strata pack: the device's greedy streams, checked token by token against Ref A'.

The demo's records (`tools/acceptance/greedy-prompts.jsonl`) are CPU greedy streams of the original checkpoint, so a pack's device stream
leaves them early (P1 stage 2.4). A pack needs its own records. They are made in four steps; only `device` opens the chips:

    pack_records.py device --out streams.json [-- ENGINE OPTIONS]      demo python, cores 1-7 and 9-15, thermal log: the engine's demo backend
                                                                       in this process, every record's prompt greedy (97 tokens or EOS, no drafts)
    pack_records.py items  --streams streams.json --out items.jsonl    prompt + device stream per record, for tt/ref/ref_a.py --pack DIR
    pack_records.py check  --streams streams.json --tsv ref.tsv --out check.json [--max-margin 0.25]
    pack_records.py write  --streams streams.json --check check.json --out records.jsonl

`check` reads Ref A''s quality TSV (teacher-forced on prompt + device stream; tt/ref/strata_tsv.py: argmax and top-64 log-probabilities per
position) and compares, for every generated token, the device token with Ref A''s argmax. A mismatch is accepted only as a near-tie: the
device token is in Ref A''s top 64 within `--max-margin` nats of the argmax (the demo's own records agree with Ref A to 98.4%, every miss a
near-tie of at most 0.32 nat: docs/tt/gates.md G3). The device's BF4 experts are not the pack's values, so hard misses elsewhere are expected
and reported, as the demo reports its 10 non-gate records today. `write` refuses unless the gate record (`json`) has no hard miss over its
96 compared tokens. The records are the device streams themselves, so every later start must reproduce them token for token (a regression
gate); the check file says how far each stream follows Ref A'. It writes the demo's record format
(`qwen38_chat_server.py:1624-1670`: mode greedy, prompt, prompt ids, generated ids cut after the first EOS, stop_reason, a sha256), which
the engine reads with `--replay-records FILE`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "engine"))
sys.path.insert(0, str(ROOT / "tt" / "tools"))

CONTINUATION = 97                    # the demo's records hold 97 generated tokens unless EOS came first; its replay compares 96
COMPARED = 96                        # qwen38_chat_server.py:107 ACCEPTANCE_CONTINUATION
GATE = "json"                        # qwen38_chat_server.py ACCEPTANCE_GATE_PROMPT
EOS = (248046, 248044)               # engine_demo.EOS_IDS


def cut_at_eos(ids: list[int]) -> tuple[list[int], str]:
    for i, t in enumerate(ids):
        if t in EOS:
            return ids[: i + 1], "eos"
    return ids, "max_continuation"


def items_lines(streams: list[dict]) -> list[str]:
    return [json.dumps({"name": s["prompt"], "ids": s["prompt_token_ids"] + s["device_token_ids"]}) for s in streams]


def read_tsv(path: str) -> dict[str, list[tuple[int, int, list[tuple[int, float]]]]]:
    """Per segment (item name): rows (pos, target, top-64 as (id, logp))."""
    seg = json.loads(Path(path + ".seg.json").read_text())
    lines = Path(path).read_text().splitlines()
    out = {}
    for s in seg["segments"] if isinstance(seg, dict) and "segments" in seg else seg:
        rows = []
        for line in lines[s["first_line"]: s["end_line"]]:
            f = line.split("\t")
            top = [(int(a), float(b)) for a, b in (x.split(":") for x in f[8:])]
            rows.append((int(f[0]), int(f[1]), top))
        out[s["name"]] = rows
    return out


def check(streams: list[dict], tsv: dict, max_margin: float) -> dict:
    """Per record: compared tokens, exact matches, near-ties (device token within max_margin nats of Ref A''s argmax), hard mismatches."""
    out = {"max_margin": max_margin, "records": []}
    for s in streams:
        rows = {pos: (target, top) for pos, target, top in tsv[s["prompt"]]}
        p = len(s["prompt_token_ids"])
        gen, _ = cut_at_eos(s["device_token_ids"])
        gen = gen[:COMPARED]
        rec = {"prompt": s["prompt"], "compared": len(gen), "exact": 0, "near_ties": [], "mismatches": []}
        for j, tok in enumerate(gen):
            target, top = rows[p - 1 + j]                       # position q predicts the token at q + 1
            if target != tok:
                raise ValueError(f"{s['prompt']}: the TSV's target at {p - 1 + j} is {target}, the device token is {tok}: wrong items file")
            best_id, best_lp = top[0]
            if best_id == tok:
                rec["exact"] += 1
                continue
            lp = next((x for i, x in top if i == tok), None)
            margin = None if lp is None else round(best_lp - lp, 6)
            entry = {"index": j, "device": tok, "ref_argmax": best_id, "margin_nats": margin}
            (rec["near_ties"] if margin is not None and margin <= max_margin else rec["mismatches"]).append(entry)
        out["records"].append(rec)
    gate = next((r for r in out["records"] if r["prompt"] == GATE), None)
    out["gate_ok"] = gate is not None and gate["compared"] == COMPARED and not gate["mismatches"]
    out["gate_exact"] = out["gate_ok"] and gate["exact"] == COMPARED
    out["hard_mismatches"] = sum(len(r["mismatches"]) for r in out["records"])
    out["first_hard_mismatch"] = {r["prompt"]: r["mismatches"][0]["index"] for r in out["records"] if r["mismatches"]}
    out["pass"] = out["gate_ok"]
    return out


def record_line(s: dict) -> str:
    gen, stop = cut_at_eos(s["device_token_ids"][:CONTINUATION])
    digest = hashlib.sha256(json.dumps({"prompt_token_ids": s["prompt_token_ids"], "generated_token_ids": gen}, separators=(",", ":")).encode()).hexdigest()
    return json.dumps({"prompt": s["prompt"], "mode": "greedy", "prompt_length": len(s["prompt_token_ids"]), "prompt_token_ids": s["prompt_token_ids"],
                       "generated_token_ids": gen, "stop_reason": stop, "sha256": digest}, separators=(",", ":"))


def device(out: Path, engine_argv: list[str]) -> int:
    import engine_main as M
    import host_profiles as H
    import paths
    ens = M.build_parser().parse_args(["--serve", *engine_argv])
    ens.hardware_profile = ens.hardware_profile or H.detect().name
    ens.checkpoint = ens.checkpoint or str(M.paths.CHECKPOINT)
    M.pin_cpus(ens)
    M.demo_environment(ens)
    from engine_demo import DemoBackend
    records = [json.loads(line) for line in Path(paths.ACCEPTANCE_RECORDS).read_text().splitlines() if line.strip()]
    backend = DemoBackend(ens)
    info = backend.start(lambda m: print(m, flush=True))
    streams = []
    try:
        for r in records:
            backend.session.reset()
            c = backend.session.complete(r["prompt_token_ids"], CONTINUATION, stop_ids=())    # stops off, as the replay (qwen38_chat_server.py:1720)
            streams.append({"prompt": r["prompt"], "prompt_token_ids": r["prompt_token_ids"], "device_token_ids": list(c.token_ids),
                            "finish": c.finish_reason})
            print(f"{r['prompt']}: {len(c.token_ids)} tokens", flush=True)
    finally:
        errors = backend.close()
        out.write_text(json.dumps({"engine_args": engine_argv, "info": info, "close_errors": errors, "streams": streams}, indent=1) + "\n")
    return 0 if not errors else 1


def main(argv: list[str]) -> int:
    own, engine_argv = (argv[: argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("device")
    d.add_argument("--out", required=True)
    i = sub.add_parser("items")
    i.add_argument("--streams", required=True)
    i.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--streams", required=True)
    c.add_argument("--tsv", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--max-margin", type=float, default=0.25)
    w = sub.add_parser("write")
    w.add_argument("--streams", required=True)
    w.add_argument("--check", required=True)
    w.add_argument("--out", required=True)
    ns = ap.parse_args(own)
    if ns.cmd == "device":
        return device(Path(ns.out), engine_argv)
    streams = json.loads(Path(ns.streams).read_text())["streams"]
    if ns.cmd == "items":
        Path(ns.out).write_text("\n".join(items_lines(streams)) + "\n")
        return 0
    if ns.cmd == "check":
        res = check(streams, read_tsv(ns.tsv), ns.max_margin)
        Path(ns.out).write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps({"pass": res["pass"], "gate_exact": res["gate_exact"], "hard_mismatches": res["hard_mismatches"],
                          "first_hard_mismatch": res["first_hard_mismatch"],
                          "near_ties": sum(len(r["near_ties"]) for r in res["records"])}))
        return 0 if res["pass"] else 1
    res = json.loads(Path(ns.check).read_text())
    if not res.get("pass"):
        print("pack_records: the check did not pass; no records written", file=sys.stderr)
        return 1
    Path(ns.out).write_text("\n".join(record_line(s) for s in streams) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
