#!/usr/bin/env python3
"""Q-D D2-b: how far one form of DeepSeek-V4.1-Flash (ds_ref.py `--experts bfp4`, later the device) follows another on greedy streams.

    ds_compare.py prompts --qwen-prompts greedy-prompts.jsonl --qwen-tokenizer tokenizer.json --out prompts13.jsonl
    ds_compare.py items   --streams STREAMS.jsonl --out ITEMS.jsonl          prompt + stream ids, for `ds_ref.py logits --ids ITEMS.jsonl`
    ds_compare.py check   --streams STREAMS.jsonl --logits LOGITS.jsonl [--max-margin 0.25] [--out CHECK.json]

`prompts` recovers the user text of the Qwen replay prompts (the demo's tools/acceptance/greedy-prompts.jsonl: chat, code, document, ...;
token ids only) by decoding them with the Qwen tokenizer and cutting the text between `<|im_start|>user\\n` and `<|im_end|>`; the system
line ("You are a helpful assistant.") is dropped, since ds_ref's chat form has none. `ds_ref.py streams` then makes DeepSeek's greedy
streams for them.

`check` is pack_records.py's rule (gate G5 / Ref A' on Qwen): for every generated token of a stream (up to and including EOS) the judge's
teacher-forced argmax on the same prefix is compared with the stream's token. Equal: exact. Else a near-tie if the judge's log-prob of the
stream token is within --max-margin nats of its argmax, otherwise a hard mismatch. The stream comes from one form and the logits from the
other: streams of the BFP4 form judged by the pack form give Qwen's "Ref A' hard" direction; the pack form's streams judged by itself must
come out all exact (a prefill-vs-decode check of ds_ref).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def read_jsonl(path: str) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def cmd_prompts(ns) -> int:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(ns.qwen_tokenizer)
    head, tail = "<|im_start|>user\n", "<|im_end|>"
    with open(ns.out, "w", encoding="utf-8") as f:
        for r in read_jsonl(ns.qwen_prompts):
            t = tok.decode(r["prompt_token_ids"], skip_special_tokens=False)
            a = t.index(head) + len(head)
            text = t[a:t.index(tail, a)]
            f.write(json.dumps({"name": r["prompt"], "text": text}, ensure_ascii=False) + "\n")
    return 0


def cmd_items(ns) -> int:
    with open(ns.out, "w") as f:
        for s in read_jsonl(ns.streams):
            f.write(json.dumps({"name": s["name"], "ids": s["prompt_ids"] + s["ids"]}) + "\n")
    return 0


def check(streams: list[dict], logits: list[dict], max_margin: float) -> dict:
    by_item: dict[str, dict[int, dict]] = {}
    for r in logits:
        by_item.setdefault(r["item"], {})[r["pos"]] = r
    out = {"max_margin": max_margin, "items": [], "compared": 0, "exact": 0, "near": 0, "hard": 0}
    for s in streams:
        rows = by_item.get(s["name"])
        if rows is None:
            raise ValueError(f"no logits for {s['name']}")
        p = len(s["prompt_ids"])
        it = {"name": s["name"], "compared": 0, "exact": 0, "near": 0, "hard": 0, "first_hard": None, "mismatches": []}
        for j, tokn in enumerate(s["ids"]):
            r = rows[p + j - 1]
            if r["target"] != tokn:
                raise ValueError(f"{s['name']}: logits row {p + j - 1} targets {r['target']}, the stream has {tokn}")
            top_id, top_lp = r["top"][0]
            it["compared"] += 1
            if top_id == tokn:
                it["exact"] += 1
                continue
            margin = top_lp - r["target_logp"]
            kind = "near" if margin <= max_margin else "hard"
            it[kind] += 1
            it["mismatches"].append({"index": j, "token": tokn, "judge_top": top_id, "margin": round(margin, 4), "kind": kind})
            if kind == "hard" and it["first_hard"] is None:
                it["first_hard"] = j
        for k in ("compared", "exact", "near", "hard"):
            out[k] += it[k]
        out["items"].append(it)
    return out


def cmd_check(ns) -> int:
    res = check(read_jsonl(ns.streams), read_jsonl(ns.logits), ns.max_margin)
    text = json.dumps(res, indent=1)
    if ns.out:
        Path(ns.out).write_text(text)
    print(json.dumps({k: res[k] for k in ("compared", "exact", "near", "hard")}
                     | {"first_hard": {i["name"]: i["first_hard"] for i in res["items"] if i["first_hard"] is not None}}))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prompts")
    a.add_argument("--qwen-prompts", required=True)
    a.add_argument("--qwen-tokenizer", required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("items")
    b.add_argument("--streams", required=True)
    b.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--streams", required=True)
    c.add_argument("--logits", required=True)
    c.add_argument("--max-margin", type=float, default=0.25)
    c.add_argument("--out")
    ns = p.parse_args(argv)
    return {"prompts": cmd_prompts, "items": cmd_items, "check": cmd_check}[ns.cmd](ns)


if __name__ == "__main__":
    sys.exit(main())
