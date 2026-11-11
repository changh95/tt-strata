#!/usr/bin/env python3
"""Write a Strata run-config (JSON) that starts our engine as the `exe` (ADR-015). Device-free, standard library only.

    python3 tt/serve/make_run_config.py --line tray2-41-45-46-47 --tokenizer DIR --checkpoint DIR --cache-root DIR --out cfg.json [--backend fake] [--port 8080]

`serve/server.py --engine strata --config cfg.json` then starts `[exe, "--serve", *args]` (docs/tt/protocol.md section 1). What the file fixes:
speculative decoding off (`drafting: off`, `mtp: false`), no `vision`, no `parallel` (the protocol notes list all three as wedges), a long READY
deadline (the first start builds caches and compiles kernels: the demo reports 486 s with warm BF4 caches and cold JIT), a log file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tt" / "engine"))
import engine_profiles as P  # noqa: E402

DATA = Path("/home/ttuser/experiments/strata-data")


def build(line: str, tokenizer: str, checkpoint: str, cache_root: str, backend: str = "demo", port: int = 8080,
          allocated_context: int = 32768, log: str | None = None, ready_s: int = 3600) -> dict:
    lines = {P.line_name(o): o for o in P.candidate_lines()}
    if line not in lines:
        raise SystemExit(f"unknown line {line!r}; induced 4-chip lines: {', '.join(sorted(lines))}")
    chips = ",".join(sorted(lines[line]))
    args = ["--backend", backend, "--lease-chips", chips]
    if backend == "demo":
        args += ["--hardware-profile", line, "--checkpoint", checkpoint, "--cache-root", cache_root, "--allocated-context", str(allocated_context)]
    return {
        "engine": "strata",
        "exe": str(REPO / "tt" / "engine" / "strata-tt-engine"),
        "args": args,
        "cwd": str(DATA / "run-cwd"),
        "log": log or str(DATA / "logs" / "engine-tt.log"),
        "tokenizer": tokenizer,
        "model_name": "qwen3.8-flash-next",
        "arch": "qwen4exp",
        "drafting": "off",
        "mtp": False,
        "engine_ready_s": ready_s,
        "engine_silence_s": 300,
        "host": "127.0.0.1",
        "port": port,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--line", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--checkpoint", default=str(DATA / "checkpoint" / "f5d08274bafd"))
    p.add_argument("--cache-root", default=str(DATA / "tt-cache"))
    p.add_argument("--backend", choices=("demo", "fake"), default="demo")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--allocated-context", type=int, default=32768)
    p.add_argument("--log")
    p.add_argument("--out", required=True)
    ns = p.parse_args(argv)
    cfg = build(ns.line, ns.tokenizer, ns.checkpoint, ns.cache_root, ns.backend, ns.port, ns.allocated_context, ns.log)
    Path(ns.out).write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"wrote {ns.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
