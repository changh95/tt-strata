#!/usr/bin/env python3
"""Q-D D4a-3: a Strata run-config (JSON) that serves DeepSeek-V4.1-Flash with our engine (one user). Device-free, standard library only.

    python3 tt/serve/make_ds41_run_config.py --tokenizer DIR --weights DIR --pack DIR --out cfg.json [--context 131072]
        [--prefill-min N] [--replay-records FILE] [--replay-gate require|report] [--lab-lib PATH] [--cpus 1-7,9-15] [--port 8080]

`serve/server.py --engine strata --config cfg.json` (our pin, 0.2.13: the last Strata that serves `arch: deepseek41`) starts
`[exe, "--serve", *args]`: tt/engine/strata-tt-engine with the lab backend on the DeepSeek weights (`--lab-model`, the converted
ds41-bfp4e-bfp8d.ttq) and the 2.00 pack (`--lab-pack`). `arch: deepseek41` makes the server tokenize with the tokenizer directory's
`deepseek3` rule (tt/serve/make_ds41_tokenizer_dir.py), stop at its EOS and parse DSML tool calls. No "parallel" (D4a serves one user),
no drafting. A long READY deadline: the load fills and pins a 20.4 GB-a-chip cold-expert arena. `STRATA_ENGINE_NICE=0` as for Qwen
(make_run_config.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "tt" / "tools"))
import paths  # noqa: E402

DATA = paths.DATA
READY_S = 3600


def build(tokenizer: str, weights: str, pack: str, context: int = 131072, prefill_min: int | None = None, replay_records: str | None = None,
          replay_gate: str | None = None, lab_lib: str | None = None, cpus: str | None = None, port: int = 8080, log: str | None = None,
          ready_s: int = READY_S, dspark: str | None = None, dspark_conf: float | None = None, dspark_cum: float | None = None,
          dspark_block: int | None = None, adapt_every: int | None = None, adapt_swaps: int | None = None,
          parallel: int | None = None, prefix_ram_mib: int | None = None, prefix_spill_min: int | None = None,
          prefix_ssd_mib: int | None = None, prefix_ssd_dir: str | None = None,
          prefill_segment: int | None = None, interleave_rounds: int | None = None) -> dict:
    if not 4096 <= context <= 1048576:
        raise SystemExit(f"--context {context}: DeepSeek serves 4,096 .. 1,048,576")
    if parallel is not None and not 1 <= parallel <= 4:
        raise SystemExit(f"--parallel {parallel}: DeepSeek D4b serves 1..4 users")
    if prefix_ssd_mib and not prefix_ram_mib:
        raise SystemExit("--prefix-ssd-mib needs --prefix-ram-mib")
    if prefill_segment and prefill_segment < 2048:
        raise SystemExit("--prefill-segment must be 0 or >= 2048")
    if not (Path(weights) / "ds41-bfp4e-bfp8d.ttq").is_file():
        raise SystemExit(f"{weights}: no ds41-bfp4e-bfp8d.ttq")
    args = ["--backend", "lab", "--lab-model", str(weights), "--lab-pack", str(pack), "--context", str(context)]
    if prefill_min is not None:
        args += ["--lab-prefill-min", str(prefill_min)]
    if dspark:
        args += ["--lab-dspark", str(dspark)]
    if dspark_conf is not None:
        args += ["--lab-dspark-conf", str(dspark_conf)]
    if dspark_cum is not None:
        args += ["--lab-dspark-cum", str(dspark_cum)]
    if dspark_block is not None:
        args += ["--lab-dspark-block", str(dspark_block)]
    if adapt_every is not None:
        args += ["--lab-adapt-every", str(adapt_every)]
    if adapt_swaps is not None:
        args += ["--lab-adapt-swaps", str(adapt_swaps)]
    if prefix_ram_mib is not None:
        args += ["--lab-prefix-ram-mib", str(prefix_ram_mib)]
    if prefix_spill_min is not None:
        args += ["--lab-prefix-spill-min", str(prefix_spill_min)]
    if prefix_ssd_mib is not None:
        args += ["--lab-prefix-ssd-mib", str(prefix_ssd_mib)]
    if prefix_ssd_dir is not None:
        args += ["--lab-prefix-ssd-dir", str(prefix_ssd_dir)]
    if prefill_segment is not None:
        args += ["--lab-prefill-segment", str(prefill_segment)]
    if interleave_rounds is not None:
        args += ["--lab-interleave-rounds", str(interleave_rounds)]
    if lab_lib:
        args += ["--lab-lib", str(lab_lib)]
    if cpus:
        args += ["--cpus", cpus]
    for flag, value in (("--replay-records", replay_records), ("--replay-gate", replay_gate)):
        if value is not None:
            args += [flag, str(value)]
    cfg = {
        "engine": "strata",
        "exe": str(REPO / "tt" / "engine" / "strata-tt-engine"),
        "args": args,
        "cwd": str(DATA / "run-cwd"),
        "log": log or str(DATA / "logs" / "engine-ds41.log"),
        "tokenizer": tokenizer,
        "env": {"STRATA_ENGINE_NICE": "0"},
        "model_name": "deepseek-v4.1-flash",
        "arch": "deepseek41",
        "drafting": "off",
        "mtp": False,
        "engine_ready_s": ready_s,
        "engine_silence_s": 300,
        "host": "127.0.0.1",
        "port": port,
    }
    if parallel is not None and parallel > 1:
        cfg["parallel"] = int(parallel)
    return cfg


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tokenizer", required=True, help="the tokenizer directory (make_ds41_tokenizer_dir.py)")
    p.add_argument("--weights", required=True, help="the directory holding ds41-bfp4e-bfp8d.ttq")
    p.add_argument("--pack", required=True, help="the 2.00 pack's directory (its shards and the Engram GGUF)")
    p.add_argument("--out", required=True)
    p.add_argument("--context", type=int, default=131072)
    p.add_argument("--prefill-min", type=int, default=None, help="the engine's --lab-prefill-min (default: the library's)")
    p.add_argument("--dspark", default=None, help="optional DSpark speculative drafter GGUF (--lab-dspark)")
    p.add_argument("--dspark-conf", type=float, default=None, help="DSpark per-draft confidence floor (--lab-dspark-conf)")
    p.add_argument("--dspark-cum", type=float, default=None, help="DSpark cumulative confidence floor (--lab-dspark-cum)")
    p.add_argument("--dspark-block", type=int, default=None, help="DSpark max draft block size 1..5 (--lab-dspark-block)")
    p.add_argument("--adapt-every", type=int, default=None, help="LFU-decay expert swap period (--lab-adapt-every; 0 = static)")
    p.add_argument("--adapt-swaps", type=int, default=None, help="LFU-decay max swaps per layer (--lab-adapt-swaps)")
    p.add_argument("--parallel", type=int, default=None, help="Q-D D4b: concurrent user slots 1..4 (writes \"parallel\": N)")
    p.add_argument("--prefix-ram-mib", type=int, default=None, help="Q-D D4c: host-RAM prefix cache budget in MiB (--lab-prefix-ram-mib)")
    p.add_argument("--prefix-spill-min", type=int, default=None, help="Q-D D4c: minimum cached prefix tokens (--lab-prefix-spill-min)")
    p.add_argument("--prefix-ssd-mib", type=int, default=None, help="Q-D D4c: SSD prefix cache budget in MiB (--lab-prefix-ssd-mib)")
    p.add_argument("--prefix-ssd-dir", default=None, help="Q-D D4c: SSD prefix cache directory (--lab-prefix-ssd-dir)")
    p.add_argument("--prefill-segment", type=int, default=None, help="Q-D C3: interleaved prefill segment in tokens (--lab-prefill-segment)")
    p.add_argument("--interleave-rounds", type=int, default=None, help="Q-D C3: decode rounds between segments (--lab-interleave-rounds)")
    p.add_argument("--replay-records", default=None)
    p.add_argument("--replay-gate", choices=("require", "report"), default=None)
    p.add_argument("--lab-lib", default=None)
    p.add_argument("--cpus", default=None)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--log", default=None)
    p.add_argument("--ready-s", type=int, default=READY_S)
    ns = p.parse_args(argv)
    cfg = build(ns.tokenizer, ns.weights, ns.pack, ns.context, ns.prefill_min, ns.replay_records, ns.replay_gate, ns.lab_lib, ns.cpus,
                ns.port, ns.log, ns.ready_s, ns.dspark, ns.dspark_conf, ns.dspark_cum, ns.dspark_block, ns.adapt_every, ns.adapt_swaps,
                ns.parallel, ns.prefix_ram_mib, ns.prefix_spill_min, ns.prefix_ssd_mib, ns.prefix_ssd_dir,
                ns.prefill_segment, ns.interleave_rounds)
    Path(ns.out).write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"wrote {ns.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
