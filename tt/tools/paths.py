"""Where the pinned tt-metal checkout and the data directory live (ADR-017). Standard library only; importing it touches nothing.

Layout on every host: the repository, the dependencies and the data are siblings,

    <parent>/tt-strata        this repository
    <parent>/strata-deps/tt-metal   the pinned tt-metal checkout (PINS.md) with its python_env
    <parent>/strata-data      checkpoint, caches, logs, reference outputs (never in git)

`STRATA_TT_METAL` and `STRATA_DATA` override the two defaults. `TT_METAL_HOME` is deliberately not read: a shell may carry it for another
tt-metal tree on the same host, and the demo must run from the pinned one.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEMO_PKG = "models.demos.blackhole.qwen38_flash_next"
DEMO_REL = Path("models/demos/blackhole/qwen38_flash_next")
CHECKPOINT_REVISION = "f5d08274bafd"          # the demo pins this HF revision (checkpoint.py:24-30, PINS.md)


def tt_metal() -> Path:
    return Path(os.environ.get("STRATA_TT_METAL") or REPO.parent / "strata-deps" / "tt-metal")


def data() -> Path:
    return Path(os.environ.get("STRATA_DATA") or REPO.parent / "strata-data")


TT_METAL = tt_metal()
DATA = data()
DEMO_DIR = TT_METAL / DEMO_REL
DEMO_PYTHON = TT_METAL / "python_env" / "bin" / "python"
CHECKPOINT = DATA / "checkpoint" / CHECKPOINT_REVISION
CACHE_ROOT = DATA / "tt-cache"
ACCEPTANCE_RECORDS = DEMO_DIR / "tools" / "acceptance" / "greedy-prompts.jsonl"     # the demo's greedy records (the json record must match 96/96)
