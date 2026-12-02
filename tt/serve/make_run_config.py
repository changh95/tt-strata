#!/usr/bin/env python3
"""Write a Strata run-config (JSON) that starts our engine as the `exe` (ADR-015, ADR-017). Device-free, standard library only.

    python3 tt/serve/make_run_config.py --tokenizer DIR --out cfg.json [--profile tt-quietbox-2] [--checkpoint DIR] [--cache-root DIR] [--cpus 1-7,9-15] [--backend fake] [--port 8080]

`serve/server.py --engine strata --config cfg.json` then starts `[exe, "--serve", *args]` (docs/tt/protocol.md section 1). What the file fixes:
speculative decoding off (`drafting: off`, `mtp: false`), no `vision`, no `parallel` (the protocol notes list all three as wedges), a long READY
deadline (the first start builds caches and compiles kernels: the demo reports 486 s with warm BF4 caches and cold JIT), a log file, and
`STRATA_ENGINE_NICE=0`: the server starts every engine at nice +5 on a host with built-in Radeon graphics (`serve/server.py:4186-4201`), which
would slow our host thread for nothing. The profile defaults to the one sysfs identifies (`tt/engine/host_profiles.py`).
Engine defaults written here (owner decisions of 2026-12-02): Strata's recommended pack as the weights when it is on disk (`--pack none`: the
original checkpoint) with its own start-up records, the engine's MTP with 4 drafts (`--mtp 0`: off; the server's own drafting stays off),
prefill slabs of 2,048 rows, and the packed-routing build of the pin when it is built (`--tt-metal pinned`: the pinned tree).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tt" / "engine"))
sys.path.insert(0, str(REPO / "tt" / "tools"))
import host_profiles as H  # noqa: E402
import paths  # noqa: E402

DATA = paths.DATA


DEFAULT_PACK = DATA / "packs" / "ista-qwen3.8-flash-next-gsq-rco"     # ISTA-DASLab GSQ-RCO GGUF (docs/tt/weights.md)
PATCHED_TT_METAL = paths.TT_METAL.parent / "tt-metal-p1"                 # the pin + tt/patches/p1-packed-routing, built (PINS.md)


def patched_tree_default(tree: Path | None = None) -> Path | None:
    """The packed-routing build of the pin when it is on disk and built (its _ttnn.so exists); else None (the pinned tree)."""
    tree = tree or PATCHED_TT_METAL
    return tree if (tree / "ttnn" / "ttnn" / "_ttnn.so").exists() and (tree / "python_env").exists() else None


def pack_records_default(tier: str, data: Path | None = None) -> Path | None:
    """`<data>/ref/pack-<tier>-greedy-records.jsonl`, the pack's start-up replay records, if made (G5 for a pack)."""
    path = Path(data or DATA) / "ref" / f"pack-{tier.lower()}-greedy-records.jsonl"
    return path if path.is_file() else None


def build(profile: str, tokenizer: str, checkpoint: str, cache_root: str, backend: str = "demo", port: int = 8080,
          allocated_context: int = 32768, log: str | None = None, ready_s: int = 3600, cpus: str | None = None,
          mtp: int | None = None, prefill_slab: int | None = 2048, prefill_event_rows: int | None = None, pack: str | None = None,
          pack_tier: str = "Q2_0", replay_gate: str | None = None, replay_records: str | None = None, tt_metal: str | None = None) -> dict:
    try:
        H.get(profile)                                        # the same table the engine resolves (tt/engine/host_profiles.py)
    except H.HostError as e:
        raise SystemExit(str(e)) from None
    args = ["--backend", backend]
    if cpus:
        H.parse_cpus(cpus)
        args += ["--cpus", cpus]
    if backend == "demo":
        args += ["--hardware-profile", profile, "--checkpoint", checkpoint, "--cache-root", cache_root, "--allocated-context", str(allocated_context)]
        # the engine's own speculative decoding and prefill options (ADR-018): the server's `drafting`/`mtp` below stay off, they are Strata's
        # GPU-engine settings and the engine drafts internally; DONE carries the draft counts
        if pack:                                               # Strata's pack as the weights (tt/quant/pack_source.py); the checkpoint stays for MTP
            args += ["--pack", pack, "--pack-tier", pack_tier]
        for flag, value in (("--mtp", mtp), ("--prefill-slab", prefill_slab), ("--prefill-event-rows", prefill_event_rows), ("--replay-gate", replay_gate),
                            ("--replay-records", replay_records)):
            if value is not None:
                args += [flag, str(value)]
    return {
        "engine": "strata",
        "exe": str(REPO / "tt" / "engine" / "strata-tt-engine"),
        "args": args,
        "cwd": str(DATA / "run-cwd"),
        "log": log or str(DATA / "logs" / "engine-tt.log"),
        "tokenizer": tokenizer,
        "env": {"STRATA_ENGINE_NICE": "0", **({"STRATA_TT_METAL": tt_metal} if tt_metal else {})},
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
    p.add_argument("--profile", help="the demo's hardware profile (default: the one sysfs identifies)")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--checkpoint", default=str(paths.CHECKPOINT))
    p.add_argument("--cache-root", default=str(paths.CACHE_ROOT))
    p.add_argument("--cpus", help="CPUs the engine pins itself to (default: the engine's, all but core 0)")
    p.add_argument("--backend", choices=("demo", "fake"), default="demo")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--allocated-context", type=int, default=32768)
    p.add_argument("--log")
    p.add_argument("--mtp", type=int, choices=(0, 3, 4, 5), default=4,
                   help="the engine drafts with the MTP layer, K drafts per pass (ADR-018); default 4 (owner 2026-12-02, after G7 and the server end to end "
                        "passed with the Q2_0 pack); 0 = off")
    p.add_argument("--prefill-slab", type=int, choices=(0, 512, 1024, 1536, 2048), default=2048,
                   help="prefill slab rows (the demo's --prefill-slab); default 2048: +70%% prompt speed at 32K, identical greedy output (P1 stage 1); 0 = off")
    p.add_argument("--prefill-event-rows", type=int, help="prefill rows between host syncs (engine default 32; 0 = the demo's cadence)")
    p.add_argument("--pack", default=str(DEFAULT_PACK) if DEFAULT_PACK.is_dir() else None,
                   help="directory of a Strata pack's GGUF shards (the weights; the checkpoint stays for MTP); default: Strata's recommended pack "
                        "(owner 2026-12-02) when it is on disk; 'none' = the original checkpoint")
    p.add_argument("--pack-tier", default="Q2_0", choices=("Q2_0", "IQ2_XS", "IQ3_XXS", "IQ3_S"))
    p.add_argument("--replay-gate", choices=("require", "report"), help="the start-up replay: require 96/96 (engine default) or only report it")
    p.add_argument("--replay-records", help="the start-up replay's records (a pack's own, tt/tools/pack_records.py); default the demo's")
    p.add_argument("--tt-metal", help="tt-metal tree the engine runs (STRATA_TT_METAL); default: the packed-routing build of the pin "
                                     "(strata-deps/tt-metal-p1, tt/patches/p1-packed-routing) when built, else the pinned tree; 'pinned' = the pinned tree")
    p.add_argument("--out", required=True)
    ns = p.parse_args(argv)
    if ns.pack == "none":
        ns.pack = None
    if ns.pack and not ns.replay_records:                        # a pack's own start-up records when they exist (tt/tools/pack_records.py)
        own = pack_records_default(ns.pack_tier)
        if own is not None:
            ns.replay_records = str(own)
    if ns.tt_metal is None:
        tree = patched_tree_default()
        ns.tt_metal = str(tree) if tree else None
    elif ns.tt_metal == "pinned":
        ns.tt_metal = None
    profile = ns.profile or H.detect().name
    # absolute paths: the server opens `tokenizer` relative to its own cwd (serve/server.py:10182-10188), the engine runs in `cwd`
    absolute = lambda s: str(Path(s).expanduser().resolve())  # noqa: E731
    cfg = build(profile, absolute(ns.tokenizer), absolute(ns.checkpoint), absolute(ns.cache_root), ns.backend, ns.port, ns.allocated_context,
                absolute(ns.log) if ns.log else None, cpus=ns.cpus, mtp=ns.mtp or None, prefill_slab=ns.prefill_slab or None, prefill_event_rows=ns.prefill_event_rows,
                pack=absolute(ns.pack) if ns.pack else None, pack_tier=ns.pack_tier, replay_gate=ns.replay_gate,
                replay_records=absolute(ns.replay_records) if ns.replay_records else None, tt_metal=absolute(ns.tt_metal) if ns.tt_metal else None)
    for d in (Path(cfg["cwd"]), Path(cfg["log"]).parent):  # the server starts the engine in cwd (serve/server.py:1212): it must exist
        d.mkdir(parents=True, exist_ok=True)
    Path(ns.out).write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"wrote {ns.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
