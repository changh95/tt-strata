#!/usr/bin/env python3
"""Q-D D4a-3: DeepSeek-V4.1-Flash's serving records, the same records format as Qwen's (tt/engine/records_replay.py), from greedy streams
of the serving engine itself (tt/tools/lab_streams.py through the protocol).

    ds41_records.py prompts --in <data>/ref/ds/d3ref/prompts13.jsonl --out prompts13-lab.jsonl
        the 13 prompts ({name, prompt_ids}) in lab_streams' input form ({prompt, prompt_token_ids})
    ds41_records.py to-ds --streams streams.json --out streams13.jsonl
        lab_streams' output -> ds_compare's streams ({name, prompt_ids, ids, eos}; ids cut after the first EOS) for the judge
    ds41_records.py write --streams streams.json --check check.json --out records.jsonl [--max-hard 15]
        the records (prompt, mode greedy, prompt ids, the first 97 generated ids cut after EOS, stop_reason, sha256), written only when
        the judge's check (ds_compare check against ds_ref --weights device) has at most --max-hard hard mismatches

DeepSeek's end token is 1 (the pack's tokenizer.ggml.eos_token_id). Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

EOS = (1,)
CONTINUATION = 97                    # as Qwen's records: 97 generated tokens unless EOS came first; the replay compares 96


def read_jsonl(path: str) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def cut_at_eos(ids: list[int]) -> tuple[list[int], str]:
    for i, t in enumerate(ids):
        if t in EOS:
            return ids[: i + 1], "eos"
    return ids, "max_continuation"


def record_line(s: dict) -> str:
    gen, stop = cut_at_eos(list(s["device_token_ids"])[:CONTINUATION])
    digest = hashlib.sha256(json.dumps({"prompt_token_ids": s["prompt_token_ids"], "generated_token_ids": gen},
                                       separators=(",", ":")).encode()).hexdigest()
    return json.dumps({"prompt": s["prompt"], "mode": "greedy", "prompt_length": len(s["prompt_token_ids"]),
                       "prompt_token_ids": s["prompt_token_ids"], "generated_token_ids": gen, "stop_reason": stop, "sha256": digest},
                      separators=(",", ":"))


def cmd_prompts(ns) -> int:
    rows = read_jsonl(ns.inp)
    with open(ns.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"prompt": r["name"], "prompt_token_ids": r["prompt_ids"]}) + "\n")
    print(f"wrote {len(rows)} prompts to {ns.out}")
    return 0


def streams_of(path: str) -> list[dict]:
    doc = json.loads(Path(path).read_text())
    return doc["streams"]


def cmd_to_ds(ns) -> int:
    streams = streams_of(ns.streams)
    with open(ns.out, "w", encoding="utf-8") as f:
        for s in streams:
            gen, stop = cut_at_eos(list(s["device_token_ids"]))
            f.write(json.dumps({"name": s["prompt"], "prompt_ids": s["prompt_token_ids"], "ids": gen, "eos": stop == "eos"}) + "\n")
    print(f"wrote {len(streams)} streams to {ns.out}")
    return 0


def cmd_write(ns) -> int:
    check = json.loads(Path(ns.check).read_text())
    hard = int(check["hard"])
    if hard > ns.max_hard:
        print(f"the judge counted {hard} hard mismatches (> {ns.max_hard}): no records written", file=sys.stderr)
        return 1
    streams = streams_of(ns.streams)
    with open(ns.out, "w", encoding="utf-8") as f:
        for s in streams:
            f.write(record_line(s) + "\n")
    print(f"wrote {len(streams)} records to {ns.out} (judge: {hard} hard)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    t = sub.add_parser("to-ds")
    t.add_argument("--streams", required=True)
    t.add_argument("--out", required=True)
    w = sub.add_parser("write")
    w.add_argument("--streams", required=True)
    w.add_argument("--check", required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--max-hard", type=int, default=15)
    ns = ap.parse_args(argv)
    return {"prompts": cmd_prompts, "to-ds": cmd_to_ds, "write": cmd_write}[ns.cmd](ns)


if __name__ == "__main__":
    sys.exit(main())
