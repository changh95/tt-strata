#!/usr/bin/env python3
"""Environment and command lines for running the upstream demo's own entry points on a leased line (M1 stage D; docs/tt/bringup.md). Device-free.

The demo's launcher script is never used (R14: it exports tray 1 by default and only knows numeric device nodes). This module does what the launcher
does for the environment (`run_qwen38_chat_server.sh:169-178`) and nothing else; the lease, TT_VISIBLE_DEVICES, CPU pinning and the sandbox come
from `tt/tools/chip`. Print a ready command with:

    python3 tt/serve/demo_env.py --line tray2-41-45-46-47 --mode validate|prepare|acceptance [--stage-limit N] [--checkpoint DIR] [--cache-root DIR] [--quant-store DIR]
    python3 tt/serve/demo_env.py --line tray2-41-45-46-47 --mode pytest --tests test_gr_device.py [test_x.py::test_y ...] [--pytest-args "-k rows"]   # the demo's device tests (D3, D4)

With `--quant-store DIR` (ADR-016) the demo's server runs through `tt/engine/engine_quant_server.py`, which installs the quantized expert store, and the BF4 expert cache goes to its own root named by the
store's id (`caches/bf4-experts-<id>`, id = the store directory's name): the demo's cache key does not contain the weights, so two quantizers must never share a cache.
"""
from __future__ import annotations

import argparse
import re
import shlex
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tt" / "engine"))
import engine_profiles as P  # noqa: E402
from engine_demo import bf4_root  # noqa: E402                         # the one definition of the cache root of a quantizer id (the engine uses the same)

TT_METAL = Path("/home/ttuser/experiments/strata-deps/tt-metal")
DATA = Path("/home/ttuser/experiments/strata-data")
DESCRIPTOR = REPO / "tt" / "serve" / "line-1x4-2links.textproto"
SERVER = "models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_server"
DEMO_TESTS = "models/demos/blackhole/qwen38_flash_next/tests"
ACCEPTANCE_RECORDS = TT_METAL / "models/demos/blackhole/qwen38_flash_next/tools/acceptance/greedy-prompts.jsonl"      # the CPU study's greedy records (the json record must match 96/96)


def env(cache_root: Path, run_dir: Path, threads: int = 4, op_timeout_s: int = 600) -> dict[str, str]:
    """What the demo needs in its environment. TT_VISIBLE_DEVICES is deliberately absent: `chip run|exec` sets it from the lease."""
    return {
        "TT_METAL_HOME": str(TT_METAL),
        "TT_MESH_GRAPH_DESC_PATH": str(DESCRIPTOR),
        "TT_METAL_TRACE_ALLOC_TRACKING": "1",                       # the server refuses to start without it (qwen38_chat_server.py:2339)
        "TT_METAL_CACHE": str(cache_root / "jit-cache"),
        "TT_METAL_LOGS_PATH": str(run_dir / "metal-logs"),
        "TMPDIR": str(run_dir / "tmp"),
        "TT_METAL_OPERATION_TIMEOUT_SECONDS": str(op_timeout_s),    # a hung device operation raises instead of blocking for ever (ttnn device.cpp:474-494)
        "QWEN38_HARDWARE_PROFILE_TABLE": "engine_profiles",         # our tray-2 line profiles (tt/engine/engine_profiles.py)
        "PYTHONPATH": f"{TT_METAL}:{REPO / 'tt' / 'engine'}",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": str(threads),
    }


def server_args(profile: str, checkpoint: Path, cache_root: Path, run_dir: Path, mode: str, allocated_context: int = 32768,
                stage_limit: int | None = None, quant_store: Path | None = None) -> list[str]:
    label = f"c{allocated_context}-{profile}"
    caches = cache_root / "caches" / label
    args = ["--hardware-profile", profile, "--checkpoint", str(checkpoint),
            "--component-cache-root", str(caches / "components"),
            "--routed-bf4-scratch-root", str(bf4_root(cache_root, quant_store)),
            "--model-io-cache-root", str(caches / "model-io"),
            "--phase-log", str(run_dir / "phase-markers.jsonl"), "--evidence", str(run_dir),
            "--allocated-context", str(allocated_context)]
    if mode == "validate":
        args += ["--validate-only"]
    elif mode == "prepare":
        args += ["--prepare-only"] + (["--bf4-stage-limit", str(stage_limit)] if stage_limit is not None else [])
    elif mode == "acceptance":
        args += ["--acceptance-prompts", str(ACCEPTANCE_RECORDS), "--require-json-96", "--acceptance-only"]      # the demo's names (_parser, qwen38_chat_server.py:2094-2100); found by the first run, which the demo's parser refused
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return args


def make_dirs(cache_root: Path, run_dir: Path, profile: str, allocated_context: int, quant_store: Path | None = None) -> None:
    caches = cache_root / "caches" / f"c{allocated_context}-{profile}"
    for d in (caches / "components", caches / "model-io", bf4_root(cache_root, quant_store), cache_root / "jit-cache", run_dir / "tmp", run_dir / "metal-logs"):
        d.mkdir(parents=True, exist_ok=True)


def command(line: str, mode: str, checkpoint: Path, cache_root: Path, stage_limit: int | None = None, allocated_context: int = 32768,
            run_dir: Path | None = None, quant_store: Path | None = None) -> tuple[list[str], dict[str, str], Path]:
    """(argv for `chip run ... --`, environment, run dir): `env K=V ... python -m <server> <args>`."""
    lines = {P.line_name(o) for o in P.candidate_lines()}
    if line not in lines:
        raise ValueError(f"unknown line {line!r}")
    run_dir = run_dir or cache_root / "runs" / f"demo-{mode}-{line}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    e = env(cache_root, run_dir)
    if quant_store is not None:
        if not (mode in ("prepare", "acceptance")):
            raise ValueError("--quant-store applies to the modes that read the routed experts: prepare and acceptance")
        e["STRATA_QUANT_STORE"] = str(quant_store)
    entry = SERVER if quant_store is None else "engine_quant_server"
    argv = ["env", *[f"{k}={v}" for k, v in e.items()], str(TT_METAL / "python_env" / "bin" / "python"), "-m", entry,
            *server_args(line, checkpoint, cache_root, run_dir, mode, allocated_context, stage_limit, quant_store)]
    return argv, e, run_dir


def pytest_command(line: str, tests: list[str], checkpoint: Path, cache_root: Path, run_dir: Path | None = None,
                   extra: list[str] | None = None) -> tuple[list[str], dict[str, str], Path]:
    """The demo's own device tests (bring-up D3, D4): `env K=V ... python -m pytest <demo tests dir>/<file>[::test] ...`. The tests need the mesh and the checkpoint variables."""
    lines = {P.line_name(o) for o in P.candidate_lines()}
    if line not in lines:
        raise ValueError(f"unknown line {line!r}")
    bad = [t for t in tests if not re.fullmatch(r"test_[a-z0-9_]+\.py(::[A-Za-z0-9_\[\]\-.,]+)?", t)]
    if not tests or bad:
        raise ValueError(f"tests must be demo test files like test_gr_device.py or test_gr_device.py::test_name, got {bad or tests}")
    run_dir = run_dir or cache_root / "runs" / f"demo-pytest-{line}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    e = env(cache_root, run_dir)
    e["QWEN38_FUSED_DEVICE_TEST"] = "1"                         # the tests skip without it ("requires held four-die mesh")
    e["QWEN38_CHECKPOINT"] = str(checkpoint)
    e["QWEN38_CACHE_ROOT"] = str(cache_root)                    # the harness reads the routed experts from <root>/caches/bf4-experts: the engine's cache (layer and MoE tests skip until D5 built the layers)
    argv = ["env", *[f"{k}={v}" for k, v in e.items()], str(TT_METAL / "python_env" / "bin" / "python"), "-m", "pytest",
            *[str(TT_METAL / DEMO_TESTS / t) for t in tests], "-q", "-x", "-p", "no:cacheprovider", "--durations=15", *(extra or [])]
    return argv, e, run_dir


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--line", required=True)
    p.add_argument("--mode", choices=("validate", "prepare", "acceptance", "pytest"), required=True)
    p.add_argument("--tests", nargs="+", help="mode pytest: demo test files (test_gr_device.py) or test ids (test_gr_device.py::test_name)")
    p.add_argument("--pytest-args", default="", help="mode pytest: more pytest arguments, one quoted string")
    p.add_argument("--checkpoint", default=str(DATA / "checkpoint" / "f5d08274bafd"))
    p.add_argument("--cache-root", default=str(DATA / "tt-cache"))
    p.add_argument("--stage-limit", type=int)
    p.add_argument("--allocated-context", type=int, default=32768)
    p.add_argument("--quant-store", help="the quantized expert store (ADR-016): the demo's server runs through engine_quant_server and the BF4 cache gets its own root")
    p.add_argument("--mkdirs", action="store_true", help="create the cache and run directories")
    ns = p.parse_args(argv)
    store = Path(ns.quant_store) if ns.quant_store else None
    if ns.mode == "pytest":
        if store is not None or ns.stage_limit is not None:
            p.error("--quant-store and --stage-limit do not apply to --mode pytest")
        cmd, _env, run_dir = pytest_command(ns.line, ns.tests or [], Path(ns.checkpoint), Path(ns.cache_root), extra=shlex.split(ns.pytest_args))
        if ns.mkdirs:
            for d in (run_dir / "tmp", run_dir / "metal-logs", Path(ns.cache_root) / "jit-cache"):
                d.mkdir(parents=True, exist_ok=True)
        print(" ".join(shlex.quote(c) for c in cmd))
        return 0
    cmd, _env, run_dir = command(ns.line, ns.mode, Path(ns.checkpoint), Path(ns.cache_root), ns.stage_limit, ns.allocated_context, quant_store=store)
    if ns.mkdirs:
        make_dirs(Path(ns.cache_root), run_dir, ns.line, ns.allocated_context, store)
    print(" ".join(shlex.quote(c) for c in cmd))
    return 0


if __name__ == "__main__":
    sys.exit(main())
