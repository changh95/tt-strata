#!/usr/bin/env python3
"""Reference speed of the engine: prompt and output tokens/s at a few prompt lengths, the numbers Strata's speed tables give.

Strata's tables (`bench/results/2026-09-29-speed-0126`) are the server's `timings`. The server computes them from the engine's own DONE
(`prompt_per_second` = prompt tokens read / prompt_ms, `predicted_per_second` = generated / decode_ms; `serve/server.py:6900-6921`). This
driver reads the same DONE fields straight from the engine (`DONE tokens prompt prompt_ms decode_ms finish 0 0 reused`,
`tt/engine/engine_protocol.py:338`), started the way Strata's server starts it (`[exe, "--serve", *args]` from the run-config).
Greedy, 256 generated tokens, as in Strata's runs; no speculative decoding (MTP is off on this engine).

    build  --checkpoint DIR --out prompts.jsonl [--lengths 1000,4000,32000] [--reps 2]     the demo's interpreter (its tokenizer and chat template)
    run    --config cfg.json --prompts prompts.jsonl --out speed.json [--gen 256]          standard library only

Prompts: Strata's own code-agent prompts (`bench/prompts/*/...-code-agent.ids`, named in `2026-09-28-speed-0114`) are not in this tree, so `build`
makes prompts of the same kind: a slice of this repository's C++ sources (`src/`, every run a different slice) and a request to review it, in the
model's chat template (non-thinking), fitted to the length within 1%. A review request makes the model write past 256 tokens; a raw document
cut at an arbitrary token made it stop after 1-8 tokens in the first attempt (2026-12-02). No prompt shares a prefix with an earlier one
beyond the template's head (a run whose DONE reports more reused tokens than that is flagged).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine_smoke as S  # noqa: E402
import paths  # noqa: E402

INSTRUCTION = ("Review the C++ code above as a senior engineer: explain what it does, then list every bug, risk and improvement you see, "
               "with the line it concerns. Be thorough and detailed.")
MAX_TEMPLATE_REUSE = 64                    # the chat template's head is the same in every prompt: a reuse up to this is not a shared body


def corpus_text(repo: Path = paths.REPO) -> str:
    """This repository's C++ sources under src/, in path order, each behind a header line."""
    files = subprocess.run(["git", "-C", str(repo), "ls-files", "src"], capture_output=True, text=True, check=True).stdout.split()
    parts = [f"// file: {f}\n{(repo / f).read_text(errors='replace')}" for f in sorted(files) if f.endswith((".cpp", ".h", ".hpp", ".cu", ".cuh"))]
    return "\n".join(parts)


def fit_prompt(body_ids: list[int], offset: int, target: int, decode: Callable[[list[int]], str],
               render: Callable[[str], list[int]], tolerance: float = 0.01) -> tuple[list[int], int]:
    """Chat-prompt ids of about `target` tokens: a slice of `body_ids` starting at `offset`, decoded, put in the user message.
    Returns (ids, body tokens used). The slice is resized until the rendered prompt is within `tolerance` of the target."""
    if offset < 0 or offset >= len(body_ids):
        raise ValueError(f"offset {offset} outside the corpus of {len(body_ids)} tokens")
    n = target
    for _ in range(8):
        n = max(1, min(n, len(body_ids) - offset))
        ids = render(decode(body_ids[offset:offset + n]))
        if abs(len(ids) - target) <= max(1, int(target * tolerance)):
            return ids, n
        if n == len(body_ids) - offset and len(ids) < target:
            raise ValueError(f"the corpus from offset {offset} is too short for {target} tokens")
        n += target - len(ids)
    raise ValueError(f"no slice fits {target} tokens within {tolerance:.0%} (last {len(ids)})")


def parse_done(done: list[str]) -> dict:
    """DONE tokens prompt prompt_ms decode_ms finish 0 0 reused -> the server's timings (llama.cpp's names)."""
    tokens, prompt, prompt_ms, decode_ms, finish, reused = int(done[1]), int(done[2]), float(done[3]), float(done[4]), done[5], int(done[8])
    prompt_n = prompt - reused
    return {"prompt_n": prompt_n, "prompt_ms": prompt_ms, "reused": reused, "predicted_n": tokens, "predicted_ms": decode_ms, "finish": finish,
            "drafts_accepted": int(done[6]), "drafts_offered": int(done[7]),                # MTP (ADR-018); the server's draft_n_accepted / draft_n
            "prompt_per_second": round(prompt_n / (prompt_ms / 1000), 1) if prompt_n and prompt_ms > 0 else None,
            "predicted_per_second": round(tokens / (decode_ms / 1000), 2) if tokens and decode_ms > 0 else None}


def cmd_build(ns) -> int:
    sys.path.insert(0, str(paths.TT_METAL))
    from models.demos.blackhole.qwen38_flash_next.chat import Qwen38OfficialChatTemplate
    template = Qwen38OfficialChatTemplate(ns.checkpoint)
    tok = template.tokenizer
    body_ids = tok.encode(corpus_text(), add_special_tokens=False)

    def render(code: str) -> list[int]:
        out = template.render([{"role": "user", "content": f"```cpp\n{code}\n```\n\n{INSTRUCTION}"}], enable_thinking=False)
        return [int(x) for x in out.input_ids[0].tolist()]

    lengths = [int(x) for x in ns.lengths.split(",") if x]
    stride = len(body_ids) // (len(lengths) * ns.reps + 1)           # every run starts in another part of the corpus
    rows, k = [], 0
    for length in lengths:
        for rep in range(ns.reps):
            k += 1
            ids, used = fit_prompt(body_ids, k * stride - stride // 2, length, lambda t: tok.decode(t), render)
            rows.append({"name": f"code-review-{length}-r{rep}", "length": length, "rep": rep, "ids": ids, "body_offset": k * stride - stride // 2, "body_tokens": used})
            print(f"{rows[-1]['name']}: {len(ids)} tokens (body {used} from offset {rows[-1]['body_offset']})")
    with Path(ns.out).open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} prompts written to {ns.out}; corpus {len(body_ids)} tokens")
    return 0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def cmd_run(ns) -> int:
    prompts = [json.loads(line) for line in Path(ns.prompts).read_text().splitlines() if line.strip()]
    cfg = json.loads(Path(ns.config).read_text())
    out = Path(ns.out)
    eng = S.Engine(cfg["exe"], cfg.get("args", []), cfg.get("cwd") or ".", out.with_suffix(".engine.err"), cfg.get("env"))
    report: dict = {"config": ns.config, "prompts": ns.prompts, "gen": ns.gen, "runs": [], "ok": True}
    t_launch = time.monotonic()
    try:
        info, ready = [], None
        while ready is None:
            item = eng.get(max(0.1, t_launch + ns.ready_timeout - time.monotonic()))
            if item in ("timeout", None):
                report.update(ok=False, why="no READY", last=[l for _, l in eng.lines][-3:])
                return 1
            if item[1].startswith("INFO"):
                info.append(item[1])
            elif item[1].startswith("READY"):
                ready = item[1]
        report.update(ready=ready, ready_s=round(time.monotonic() - t_launch, 1), info=info)
        for p in prompts:
            t_start = utc_now()
            r = eng.gen(p["ids"], ns.gen, timeout=3 * 3600)
            # wall-clock window (for the thermal log, tt/tools/thermal_log.py) and the token ids (greedy agreement between modes, ADR-018)
            row = {"name": p["name"], "length": len(p["ids"]), "first_token_s": r["t_first_token"], "err": r["err"], "t_start": t_start, "t_end": utc_now(),
                   "tokens": r["tokens"]}
            if r["done"] is not None:
                row.update(parse_done(r["done"]))
                row["body_reused"] = row["reused"] > MAX_TEMPLATE_REUSE
                row["full_output"] = row["predicted_n"] == ns.gen
            ok = r["done"] is not None and not row.get("body_reused")
            report["ok"] &= ok
            report["runs"].append(row)
            print(f"[speed] {p['name']}: {row['length']} tokens, prompt {row.get('prompt_per_second')} tok/s, output {row.get('predicted_per_second')} tok/s, "
                  f"{row.get('predicted_n')} tokens ({row.get('finish')}), reused {row.get('reused')}, first token {row['first_token_s']}", flush=True)
        eng.send("QUIT")
        report["exit_code"] = eng.p.wait(timeout=300)
        return 0 if report["ok"] and report["exit_code"] == 0 else 1
    finally:
        if eng.p.poll() is None:
            eng.p.terminate()
            eng.p.wait(timeout=300)
        out.write_text(json.dumps(report, indent=1, default=str) + "\n")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--checkpoint", default=str(paths.CHECKPOINT))
    b.add_argument("--out", required=True)
    b.add_argument("--lengths", default="1000,4000,32000")
    b.add_argument("--reps", type=int, default=2)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument("--prompts", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--gen", type=int, default=256)
    r.add_argument("--ready-timeout", type=float, default=3600.0)
    ns = ap.parse_args(argv)
    return cmd_build(ns) if ns.cmd == "build" else cmd_run(ns)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
