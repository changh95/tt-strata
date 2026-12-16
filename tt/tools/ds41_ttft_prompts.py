#!/usr/bin/env python3
"""Q-D D3-5b-7: TTFT prompts for DeepSeek-V4.1-Flash in the form of Strata's standard-v1 bench (bench/prompts/standard-v1/build.json):
"[case NAME]", N records "record{:06d}: alpha beta gamma delta epsilon zeta eta theta." and the summary question, one per line, as one
chat turn in ds_ref's chat form (no thinking). N is the largest record count whose prompt has at most the target number of DeepSeek
tokens; the result must be within 2% of the target (build.json's length_tolerance).

    ds41_ttft_prompts.py --out prompts-ttft.jsonl [--targets 1024,4096,32768] [--tokenizer PATH]

Rows: {"name": "ttft-1k", "prompt_ids": [...], "records": N, "target": 1024} (what tt-lab ds41-run reads). Run with the tt-metal Python
(tokenizers), no chips.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths  # noqa: E402

BUILD = HERE.parent.parent / "bench" / "prompts" / "standard-v1" / "build.json"
ORIG_TOKENIZER = paths.DATA / "packs" / "deepseek-dsv41-flash-1017-orig" / "tokenizer.json"
BOS, USER, ASSISTANT_NO_THINK = "<｜begin▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜></think>"   # ds_ref.chat_prompt(think=False)


def text_for(name: str, n: int, record_format: str, question: str) -> str:
    lines = [f"[case {name}]"] + [record_format.format(i) for i in range(1, n + 1)] + [question]
    return "\n".join(lines)


def ids_for(tok, text: str) -> list:
    return tok.encode(BOS + USER + text + ASSISTANT_NO_THINK, add_special_tokens=False).ids


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--targets", default="1024,4096,32768")
    ap.add_argument("--tokenizer", default=str(ORIG_TOKENIZER))
    ns = ap.parse_args(argv)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(ns.tokenizer)
    build = json.loads(BUILD.read_text())
    fmt, question, tol = build["record_format"], build["summary_question"], float(build["length_tolerance"])
    rows = []
    for target in (int(x) for x in ns.targets.split(",")):
        name = f"ttft-{target // 1024}k"
        lo, hi = 1, 1
        while len(ids_for(tok, text_for(name, hi, fmt, question))) <= target:   # grow hi past the target
            lo, hi = hi, hi * 2
        while hi - lo > 1:                                                    # largest n with len <= target
            mid = (lo + hi) // 2
            if len(ids_for(tok, text_for(name, mid, fmt, question))) <= target:
                lo = mid
            else:
                hi = mid
        ids = ids_for(tok, text_for(name, lo, fmt, question))
        if abs(len(ids) - target) > tol * target:
            print(f"{name}: {len(ids)} tokens is not within {tol:.0%} of {target}", file=sys.stderr)
            return 1
        rows.append({"name": name, "prompt_ids": ids, "records": lo, "target": target})
        print(f"{name}: {lo} records, {len(ids)} tokens")
    with open(ns.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
