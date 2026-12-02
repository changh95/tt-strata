#!/usr/bin/env python3
"""Environment and command lines for running the upstream demo's own entry points on this host's chips (docs/tt/bringup.md, ADR-017). Device-free.

The demo's launcher script is not used: this module does what the launcher does for the environment (`run_qwen38_chat_server.sh:169-178`),
with the profile's `TT_VISIBLE_DEVICES` and mesh graph descriptor (`tt/engine/host_profiles.py`), and pins the CPUs with `taskset`. There is no
lease (ADR-017): run one device process at a time. Print a ready command with:

    python3 tt/serve/demo_env.py --mode validate|prepare|acceptance [--profile tt-quietbox-2] [--stage-limit N] [--checkpoint DIR] [--cache-root DIR] [--quant-store DIR]
    python3 tt/serve/demo_env.py --mode pytest --tests test_gr_device.py [test_x.py::test_y ...] [--pytest-args "-k rows"]   # the demo's device tests

The profile defaults to the one sysfs identifies (`host_profiles.detect`). With `--quant-store DIR` (ADR-016, shelved) the demo's server runs through
`tt/engine/engine_quant_server.py` and the BF4 expert cache goes to its own root named by the store's id.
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
sys.path.insert(0, str(REPO / "tt" / "tools"))
import host_profiles as H  # noqa: E402
import paths  # noqa: E402
from engine_demo import bf4_root  # noqa: E402                         # the one definition of the cache root of a quantizer id (the engine uses the same)

TT_METAL = paths.TT_METAL
DATA = paths.DATA
SERVER = f"{paths.DEMO_PKG}.tools.qwen38_chat_server"
DEMO_TESTS = str(paths.DEMO_REL / "tests")
ACCEPTANCE_RECORDS = paths.ACCEPTANCE_RECORDS
PIN_LIMIT_VAR = "TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES"            # rtoptions.cpp:671-695, default 4 GiB (rtoptions.hpp:284)


def env(cache_root: Path, run_dir: Path, profile: H.HostProfile, threads: int = 4, op_timeout_s: int = 600,
        mesh_descriptor: Path | None = None) -> dict[str, str]:
    """What the demo needs in its environment, set before ttnn is imported (it reads TT_METAL_* once, at import)."""
    return {
        "TT_METAL_HOME": str(TT_METAL),
        "TT_METAL_RUNTIME_ROOT": str(TT_METAL),                     # read before TT_METAL_HOME by the runtime (rtoptions.cpp:357); a shell may carry another tree
        "TT_VISIBLE_DEVICES": profile.visible_devices,              # the demo compares it with the profile (qwen38_chat_server.py:2336-2341)
        "TT_MESH_GRAPH_DESC_PATH": str(mesh_descriptor or H.descriptor_path(profile, TT_METAL)),
        "TT_METAL_TRACE_ALLOC_TRACKING": "1",                       # the server refuses to start without it (qwen38_chat_server.py:2339)
        "TT_METAL_CACHE": str(cache_root / "jit-cache"),
        "TT_METAL_LOGS_PATH": str(run_dir / "metal-logs"),
        "TMPDIR": str(run_dir / "tmp"),
        "TT_METAL_OPERATION_TIMEOUT_SECONDS": str(op_timeout_s),    # a hung device operation raises instead of blocking for ever (ttnn device.cpp:474-494)
        # No pinned host memory for tensor uploads (docs/incidents/2026-12-02.md). With a translating IOMMU, uploads over 32 MB pin the host
        # buffer read-only (tensor_apis.cpp:38-44, 169-199); the demo's checkpoint tensors borrow safetensors' private file mapping, and the
        # long-term pin of that copy-on-write mapping looped in the kernel for 40 min (pin_user_pages -> __split_huge_pmd). A limit of 0 makes
        # every pin attempt return null before the ioctl (pinned_memory_cache.cpp:115-122, 264-266), so uploads take the copy path, as on the Galaxy.
        PIN_LIMIT_VAR: "0",
        # the tree's own ttnn package ahead of the venv's editable install, which points at the tree the venv was made for: with
        # STRATA_TT_METAL naming another build of the pin (tt/patches/), `import ttnn` must load that build's package and _ttnn
        "PYTHONPATH": f"{TT_METAL}:{TT_METAL / 'ttnn'}:{REPO / 'tt' / 'engine'}",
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
        args += ["--acceptance-prompts", str(ACCEPTANCE_RECORDS), "--require-json-96", "--acceptance-only"]      # the demo's names (_parser, qwen38_chat_server.py:2094-2100)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return args


def make_dirs(cache_root: Path, run_dir: Path, profile: str, allocated_context: int, quant_store: Path | None = None) -> None:
    caches = cache_root / "caches" / f"c{allocated_context}-{profile}"
    for d in (caches / "components", caches / "model-io", bf4_root(cache_root, quant_store), cache_root / "jit-cache", run_dir / "tmp", run_dir / "metal-logs"):
        d.mkdir(parents=True, exist_ok=True)


def _prefix(e: dict[str, str], cpus: list[int] | None) -> list[str]:
    pin = ["taskset", "-c", ",".join(str(c) for c in cpus)] if cpus else []
    return [*pin, "env", *[f"{k}={v}" for k, v in e.items()]]


def command(profile: str, mode: str, checkpoint: Path, cache_root: Path, stage_limit: int | None = None, allocated_context: int = 32768,
            run_dir: Path | None = None, quant_store: Path | None = None, cpus: list[int] | None = None) -> tuple[list[str], dict[str, str], Path]:
    """(argv, environment, run dir): `[taskset -c CPUS] env K=V ... python -m <server> <args>`."""
    hp = H.get(profile)
    run_dir = run_dir or cache_root / "runs" / f"demo-{mode}-{profile}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    e = env(cache_root, run_dir, hp)
    if quant_store is not None:
        if mode not in ("prepare", "acceptance"):
            raise ValueError("--quant-store applies to the modes that read the routed experts: prepare and acceptance")
        e["STRATA_QUANT_STORE"] = str(quant_store)
    entry = SERVER if quant_store is None else "engine_quant_server"
    argv = [*_prefix(e, cpus), str(paths.DEMO_PYTHON), "-m", entry,
            *server_args(profile, checkpoint, cache_root, run_dir, mode, allocated_context, stage_limit, quant_store)]
    return argv, e, run_dir


def pytest_command(profile: str, tests: list[str], checkpoint: Path, cache_root: Path, run_dir: Path | None = None,
                   extra: list[str] | None = None, cpus: list[int] | None = None) -> tuple[list[str], dict[str, str], Path]:
    """The demo's own device tests (bring-up C2, C3): `env K=V ... python -m pytest <demo tests dir>/<file>[::test] ...`."""
    hp = H.get(profile)
    bad = [t for t in tests if not re.fullmatch(r"test_[a-z0-9_]+\.py(::[A-Za-z0-9_\[\]\-.,]+)?", t)]
    if not tests or bad:
        raise ValueError(f"tests must be demo test files like test_gr_device.py or test_gr_device.py::test_name, got {bad or tests}")
    run_dir = run_dir or cache_root / "runs" / f"demo-pytest-{profile}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    e = env(cache_root, run_dir, hp)
    e["QWEN38_FUSED_DEVICE_TEST"] = "1"                         # the tests skip without it ("requires held four-die mesh")
    e["QWEN38_CHECKPOINT"] = str(checkpoint)
    e["QWEN38_CACHE_ROOT"] = str(cache_root)                    # the harness reads the routed experts from <root>/caches/bf4-experts
    argv = [*_prefix(e, cpus), str(paths.DEMO_PYTHON), "-m", "pytest",
            *[str(TT_METAL / DEMO_TESTS / t) for t in tests], "-q", "-x", "-p", "no:cacheprovider", "--durations=15", *(extra or [])]
    return argv, e, run_dir


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--profile", help="the demo's hardware profile (default: the one sysfs identifies)")
    p.add_argument("--mode", choices=("validate", "prepare", "acceptance", "pytest"), required=True)
    p.add_argument("--tests", nargs="+", help="mode pytest: demo test files (test_gr_device.py) or test ids (test_gr_device.py::test_name)")
    p.add_argument("--pytest-args", default="", help="mode pytest: more pytest arguments, one quoted string")
    p.add_argument("--checkpoint", default=str(paths.CHECKPOINT))
    p.add_argument("--cache-root", default=str(paths.CACHE_ROOT))
    p.add_argument("--stage-limit", type=int)
    p.add_argument("--allocated-context", type=int, default=32768)
    p.add_argument("--quant-store", help="the quantized expert store (ADR-016, shelved)")
    p.add_argument("--cpus", help="CPUs to pin to, e.g. 1-7,9-15 (default: all but core 0)")
    p.add_argument("--mkdirs", action="store_true", help="create the cache and run directories")
    ns = p.parse_args(argv)
    profile = ns.profile or H.detect().name
    cpus = H.parse_cpus(ns.cpus) if ns.cpus else H.default_cpus()
    store = Path(ns.quant_store) if ns.quant_store else None
    if ns.mode == "pytest":
        if store is not None or ns.stage_limit is not None:
            p.error("--quant-store and --stage-limit do not apply to --mode pytest")
        cmd, _env, run_dir = pytest_command(profile, ns.tests or [], Path(ns.checkpoint), Path(ns.cache_root), extra=shlex.split(ns.pytest_args), cpus=cpus)
        if ns.mkdirs:
            for d in (run_dir / "tmp", run_dir / "metal-logs", Path(ns.cache_root) / "jit-cache"):
                d.mkdir(parents=True, exist_ok=True)
        print(" ".join(shlex.quote(c) for c in cmd))
        return 0
    cmd, _env, run_dir = command(profile, ns.mode, Path(ns.checkpoint), Path(ns.cache_root), ns.stage_limit, ns.allocated_context,
                                 quant_store=store, cpus=cpus)
    if ns.mkdirs:
        make_dirs(Path(ns.cache_root), run_dir, profile, ns.allocated_context, store)
    print(" ".join(shlex.quote(c) for c in cmd))
    return 0


if __name__ == "__main__":
    sys.exit(main())
