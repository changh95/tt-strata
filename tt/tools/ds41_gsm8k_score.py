#!/usr/bin/env python3
"""Q-D D3-4: score the DeepSeek engine's GSM8K answers.

    ds41_gsm8k_score.py --streams DEVICE.jsonl --ref GSM8K.jsonl [--tokenizer tokenizer.json] [--out FILE.json]

DEVICE.jsonl: `tt-lab ds41-run` rows ({name, prompt_ids, ids, eos}); GSM8K.jsonl: ds_ref's `gsm8k` rows (name, gold, ...), whose
prompt_ids the device run was given. Each device answer is decoded with DeepSeek's tokenizer (special tokens skipped) and graded by
tt/ref/gsm8k.py's extract / correct against the row's gold. Prints and writes {run, correct, rows: [{name, gold, answer, correct,
eos, new_tokens}]}. Run with the tt-metal Python (tokenizers), no chips.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ref"))
sys.path.insert(0, str(HERE))
import gsm8k  # noqa: E402
import paths  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--streams", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--tokenizer", default=str(paths.DATA / "packs" / "deepseek-dsv41-flash-1017-orig" / "tokenizer.json"))
    ap.add_argument("--out")
    ns = ap.parse_args(argv)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(ns.tokenizer)
    gold = {}
    for line in Path(ns.ref).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["name"]] = r["gold"]
    rows = []
    for line in Path(ns.streams).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        text = tok.decode(r["ids"], skip_special_tokens=True)
        g = gold[r["name"]]
        rows.append({"name": r["name"], "gold": g, "answer": gsm8k.extract(text), "correct": gsm8k.correct(text, g),
                     "eos": r.get("eos"), "new_tokens": len(r["ids"])})
        print(json.dumps(rows[-1]))
    res = {"run": len(rows), "correct": sum(r["correct"] for r in rows), "rows": rows}
    print(json.dumps({"run": res["run"], "correct": res["correct"]}))
    if ns.out:
        Path(ns.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
