#!/usr/bin/env python3
"""GSM8K-50 for the M1 gate G7 (docs/tt/gates.md): the same token ids go to Ref A and to the engine, and the answers are scored with one extractor.

    build  --test test.jsonl --checkpoint DIR --out items.jsonl [--n 50] [--thinking]    prompts as token ids (the demo's official chat template; non-thinking unless --thinking)
    score  --items items.jsonl --answers answers.jsonl [--tokenizer-checkpoint DIR]       accuracy of a generation file (rows: name, token_ids; the text is decoded here)

The data is the public test split of openai/grade-school-math (1,319 problems, sha256 3730d312...; the file stays outside the repo). The first 50 problems are the gate's set.
Prompt: the question plus one fixed instruction that asks for the final answer after `####`; the model's own style is not constrained beyond that. Both sides use token ids, so the
server's tokenizer and template are not part of this comparison (the server path is gate G9). `build` needs the demo's interpreter (transformers); `score` and the extractor need only
the standard library, except for decoding token ids, which uses the tokenizer of the checkpoint.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

INSTRUCTION = "Solve the problem step by step. Finish with the final numeric answer on its own line in the form `#### <number>`."
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tt" / "tools"))
import paths  # noqa: E402

DEMO_ROOT = paths.TT_METAL
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def gold(answer: str) -> str:
    """The reference answer of a GSM8K row: the number after `####`, commas removed."""
    return normalize(answer.split("####")[-1])


def normalize(text: str) -> str:
    """A number as a canonical string: no commas, no `$`, no trailing `.0` or `.00`."""
    t = text.strip().replace(",", "").replace("$", "").rstrip(".")
    m = NUMBER.search(t)
    if not m:
        return t
    s = m.group(0).replace(",", "")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def extract(text: str) -> str | None:
    """The model's final answer: the number after the last `####`, else the last `\\boxed{}`, else after `answer is`, else the last number of the text."""
    for pattern in (r"####\s*\$?\s*(-?[\d,]*\.?\d+)", r"\\boxed\{\s*\$?\s*(-?[\d,]*\.?\d+)", r"answer is[:\s]*\$?\s*(-?[\d,]*\.?\d+)"):
        found = re.findall(pattern, text)
        if found:
            return normalize(found[-1])
    numbers = NUMBER.findall(text)
    return normalize(numbers[-1]) if numbers else None


def correct(text: str, reference: str) -> bool:
    got = extract(text)
    if got is None:
        return False
    try:
        return abs(float(got) - float(reference)) < 1e-6
    except ValueError:
        return got == reference


def cmd_build(ns) -> int:
    sys.path.insert(0, str(DEMO_ROOT))
    from models.demos.blackhole.qwen38_flash_next.chat import Qwen38OfficialChatTemplate
    template = Qwen38OfficialChatTemplate(ns.checkpoint)
    rows = [json.loads(line) for line in Path(ns.test).read_text().splitlines() if line.strip()][: ns.n]
    with Path(ns.out).open("w") as f:
        for i, r in enumerate(rows):
            rendered = template.render([{"role": "user", "content": f"{r['question']}\n\n{INSTRUCTION}"}], enable_thinking=ns.thinking)
            ids = [int(x) for x in rendered.input_ids[0].tolist()]
            f.write(json.dumps({"name": f"gsm8k-{i:03d}", "ids": ids, "prompt_tokens": len(ids), "gold": gold(r["answer"]), "thinking": ns.thinking}) + "\n")
    print(f"{len(rows)} prompts written to {ns.out} (thinking={ns.thinking})")
    return 0


def decode(token_ids: list[int], checkpoint: str) -> str:
    sys.path.insert(0, str(DEMO_ROOT))
    from models.demos.blackhole.qwen38_flash_next.chat import Qwen38OfficialChatTemplate
    return Qwen38OfficialChatTemplate(checkpoint).tokenizer.decode(token_ids, skip_special_tokens=True)


def cmd_score(ns) -> int:
    items = {r["name"]: r for r in map(json.loads, Path(ns.items).read_text().splitlines()) if r}
    answers = {r["name"]: r for r in map(json.loads, Path(ns.answers).read_text().splitlines()) if r}
    missing = sorted(set(items) - set(answers))
    if missing:
        print(f"{len(missing)} items have no answer: {missing[:5]}...", file=sys.stderr)
    hits, rows = 0, []
    for name in sorted(items):
        if name not in answers:
            continue
        a = answers[name]
        text = a["text"] if "text" in a else decode(a["token_ids"], ns.tokenizer_checkpoint)
        ok = correct(text, items[name]["gold"])
        hits += ok
        rows.append((name, ok, extract(text), items[name]["gold"], len(a.get("token_ids", [])), a.get("finish")))
    for name, ok, got, want, n, finish in rows:
        print(f"{name}  {'ok ' if ok else 'BAD'}  answer {got}  gold {want}  tokens {n}  finish {finish}")
    print(f"accuracy {hits}/{len(rows)}" + (f"  ({len(missing)} unanswered)" if missing else ""))
    return 0 if not missing else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--test", required=True)
    b.add_argument("--checkpoint", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--n", type=int, default=50)
    b.add_argument("--thinking", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--items", required=True)
    s.add_argument("--answers", required=True)
    s.add_argument("--tokenizer-checkpoint", default=str(paths.CHECKPOINT))
    ns = p.parse_args(argv)
    return {"build": cmd_build, "score": cmd_score}[ns.cmd](ns)


if __name__ == "__main__":
    sys.exit(main())
