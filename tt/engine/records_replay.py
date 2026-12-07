"""The start-up replay of greedy records (gate G5), for a backend that is not the demo's: the demo server's semantics
(models/demos/blackhole/qwen38_flash_next/tools/qwen38_chat_server.py:1624-1751 in the pinned tree) without importing the demo.

- The records file: one JSON object a line, each a greedy record (mode "greedy", prompt, prompt_length, prompt_token_ids,
  generated_token_ids, stop_reason "eos" or "max_continuation", a sha256 hex digest), every id in the vocabulary.
  tt/tools/pack_records.py `write` makes them.
- The gate record (`json`) runs first, then the others by prompt name.
- Per record: the backend starts from a reset and generates greedily, stops off, as many tokens as the record compares (its first 96
  generated ids); the result is the first index where the two differ.
- The gate passes when the json record matches over all its compared tokens. `--replay-gate require` refuses to serve otherwise.
Standard library only.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

GATE = "json"                         # qwen38_chat_server.py ACCEPTANCE_GATE_PROMPT
CONTINUATION = 96                     # qwen38_chat_server.py:107 ACCEPTANCE_CONTINUATION
VOCAB = 248320
HEX = set("0123456789abcdef")


def load_records(path: Path, vocab: int = VOCAB) -> list[dict]:
    """The greedy records of `path`, checked as the demo checks them, the gate record first."""
    path = Path(path).resolve(strict=True)
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            doc = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path.name}:{number} is not JSON: {e}") from e
        if not isinstance(doc, dict):
            raise ValueError(f"{path.name}:{number} is not a JSON object, got {type(doc).__name__}")
        ids, gen, digest = doc.get("prompt_token_ids"), doc.get("generated_token_ids"), doc.get("sha256")
        ok = (doc.get("mode") == "greedy" and isinstance(doc.get("prompt"), str) and isinstance(ids, list) and isinstance(gen, list)
              and ids and gen and all(type(v) is int and 0 <= v < vocab for v in ids + gen) and doc.get("prompt_length") == len(ids)
              and doc.get("stop_reason") in ("eos", "max_continuation") and isinstance(digest, str) and len(digest) == 64
              and set(digest) <= HEX)
        if not ok:
            raise ValueError(f"{path.name}:{number} is not a greedy prompt record with vocabulary-ranged token lists and a sha256 hex digest")
        records.append({"prompt": doc["prompt"], "prompt_token_ids": ids, "generated_token_ids": gen, "stop_reason": doc["stop_reason"],
                        "sha256": digest})
    if not records:
        raise ValueError(f"no greedy prompt records in {path}")
    records.sort(key=lambda r: (r["prompt"] != GATE, r["prompt"]))
    return records


def divergence(actual: list[int], expected: list[int]) -> int | None:
    """The first index where the two streams differ (a shorter stream differs at its end), or None."""
    d = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b), None)
    if d is None and len(actual) != len(expected):
        d = min(len(actual), len(expected))
    return d


def replay(run: Callable[[list[int], int], tuple], records: list[dict], continuation: int = CONTINUATION,
           log: Callable[[str], None] | None = None) -> dict:
    """`run(prompt_ids, n)` -> (tokens, ...): a fresh greedy stream of n tokens with stops off. Returns the per-record results, the
    gate's verdict and a summary."""
    results = []
    for r in records:
        expected = r["generated_token_ids"][:continuation]
        t0 = time.monotonic()
        got = run(list(r["prompt_token_ids"]), len(expected))
        actual = list(got[0] if isinstance(got, tuple) else got)
        d = divergence(actual, expected)
        res = {"prompt": r["prompt"], "prompt_tokens": len(r["prompt_token_ids"]), "compared_tokens": len(expected),
               "divergence_index": d, "matched_tokens": len(expected) if d is None else d,
               "first_token_device": actual[0] if actual else None, "first_token_cpu": expected[0], "seconds": round(time.monotonic() - t0, 3)}
        results.append(res)
        if log is not None:
            log(f"replay {r['prompt']}: {res['matched_tokens']}/{res['compared_tokens']}" + ("" if d is None else f" (differs at {d})"))
    gate = next((x for x in results if x["prompt"] == GATE), None)
    gate_pass = gate is not None and gate["divergence_index"] is None
    identical = sum(1 for x in results if x["divergence_index"] is None)
    return {"prompts": results, "gate_pass": gate_pass, "gate": GATE, "identical": identical,
            "summary": f"{identical}/{len(results)} records identical"}


def info_pairs(result: dict) -> dict[str, str]:
    """The INFO pairs the demo backend sends for its replay (engine_demo: replay=pass|FAIL, replay_records=<summary>)."""
    return {"replay": "pass" if result["gate_pass"] else "FAIL", "replay_records": result["summary"]}
