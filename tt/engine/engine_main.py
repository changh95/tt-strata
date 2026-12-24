"""Entry point of the engine process: `strata-tt-engine --serve [options]` (the `exe` of a Strata run-config, ADR-015).

The process the server starts must itself be the engine (the server's lifeline signals only that pid, docs/tt/protocol.md section 1).
For the demo backend the process replaces itself (exec, the pid stays) with the demo's interpreter when it was started by
another one, pins itself to its CPUs and sets the demo's environment before ttnn is imported. There is no lease and no sandbox
(ADR-017): every chip of the box belongs to this engine, and one device process runs at a time.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tools"))

import engine_fabric  # noqa: E402
import host_profiles as H  # noqa: E402
import paths  # noqa: E402


MAX_USERS = 8                        # Q-L C1: the lab C API's user slots (tt/lab/capi/strata_lab.h opts.users)
MAX_PREFIX_SLOTS = 48                # ... and its prefix cache's snapshot slots (opts.prefix_slots)
SLAB_ROWS = (512, 1024, 1536, 2048)  # the slab row counts the demo's MoE serves (multiples of its 512-row reduce block)
# --prefill-moe slab (P1 RP1): every prefill slab's routed experts by tt-strata's slab MoE (tt/slab/moe.py routed_partial) through the
# demo's hook (tt/patches/p1-slab-moe: ttnn/moe.py slab_moe_hook reads QWEN38_SLAB_MOE=module:function at each slab's MoE call)
SLAB_MOE_ENV = "QWEN38_SLAB_MOE"
SLAB_MOE_ENTRY = "slab.moe:routed_partial"
# with the column-split expert layout (docs/tt/moe-balance-plan.md; `expert_layout` "column", the switch of its item e) no form may run
# moe_compute: the column-split slab MoE takes every form of 32 rows or more (tt/patches/p1-slab-moe 0002: QWEN38_SLAB_MOE_CHUNKS=1 sends
# the 32- and 128-row forms to the hook too)
SLAB_MOE_CS_ENTRY = "slab.moe:routed_partial_cs"
EXPERT_LAYOUTS = ("packed", "column")
SLAB_MOE_CHUNKS_ENV = "QWEN38_SLAB_MOE_CHUNKS"
# --prefill-moe-store KB (B'1, docs/tt/prefill-rp1-slab-moe.md §21): the slab MoE's L1 contribution store, KB a bank (tt/slab/moe.py
# STORE_ENV; read when the drop-in builds its forms). The same bytes and summation order: the partials are bit-equal, the records hold.
SLAB_MOE_STORE_ENV = "STRATA_SLAB_MOE_STORE_KB"
DEMO_MOE_PY = Path("models/demos/blackhole/qwen38_flash_next/ttnn/moe.py")
# --prefill-qsa slab (P1 RP3a): every prefill slab's local QSA attention rows by tt-strata's union-tile kernel (tt/slab/qsa.py attention_rows)
# through the demo's hook (tt/patches/p1-slab-qsa: ttnn/qsa.py slab_qsa_hook reads QWEN38_SLAB_QSA=module:function for a slab's rows)
SLAB_QSA_ENV = "QWEN38_SLAB_QSA"
SLAB_QSA_ENTRY = "slab.qsa:attention_rows"
# --qsa-split on (qsa.slab option 2, docs/tt/prefill-rp3-qsa.md §9): that kernel's chunks spread over the whole grid (tt/slab/qsa_split.py, read as
# STRATA_QSA_SPLIT=1); not bit-equal: served with its own records only (make_run_config's -qsasplit)
QSA_SPLIT_ENV = "STRATA_QSA_SPLIT"
DEMO_QSA_PY = Path("models/demos/blackhole/qwen38_flash_next/ttnn/qsa.py")
# --prefill-ple slab (P1 PLE one-pass): the PLE layer's slab injection in one branch-major pass by tt/slab/ple.py inject_slab through the
# demo's hook (tt/patches/p1-slab-ple: ttnn/layer.py slab_ple_hook reads QWEN38_SLAB_PLE=module:function at each slab's PLE pass)
SLAB_PLE_ENV = "QWEN38_SLAB_PLE"
SLAB_PLE_ENTRY = "slab.ple:inject_slab"
# --prefill-ple every: the 32- and 128-row chunk forms' PLE too, by tt/slab/ple.py inject_chunk through the demo's chunk hook
# (tt/patches/p1-slab-ple 0002: ttnn/layer.py slab_ple_chunk_hook reads QWEN38_SLAB_PLE_CHUNK=module:function)
SLAB_PLE_CHUNK_ENV = "QWEN38_SLAB_PLE_CHUNK"
GR_PARTIALS_ENV = "STRATA_GR_PARTIALS"             # --gr-partials: tt/slab/gr.py PARTIALS
SLAB_PLE_CHUNK_ENTRY = "slab.ple:inject_chunk"
DEMO_LAYER_PY = Path("models/demos/blackhole/qwen38_flash_next/ttnn/layer.py")
# --prefill-costs / --prefill-tail (docs/tt/prefill-tail-fold.md; tt/patches/p1-prefill-tail): the plan's cost table and the tail fold.
# Both move rows between forms whose kernels differ, so the prompt state moves: their records name them (-costs, -tail).
PREFILL_COSTS_ENV = "QWEN38_PREFILL_COSTS"
# queue210's replays that start below 4,096 (probes/p1/costrun/cost-run.log, cost1): the remainders the plan weighs sit at a prompt's end
MEASURED_COSTS = "2048=0.38431,1024=0.25592,512=0.19027,128=0.1486,32=0.06647"
SLAB_TAIL_ENV = "QWEN38_SLAB_TAIL"
DEMO_DRIVER_PY = Path("models/demos/blackhole/qwen38_flash_next/tools/qwen38_prefill_driver.py")
DEMO_MODEL_PY = Path("models/demos/blackhole/qwen38_flash_next/ttnn/model.py")
# --prefill-gr slab (P1 RP2a-1): every prefill slab's gated-residual read and write by tt-strata's kernels (tt/slab/gr.py HOOK) through the
# demo's hook (tt/patches/p1-slab-gr: ttnn/gr.py slab_gr_hook reads QWEN38_SLAB_GR=module:object for a slab's rows)
SLAB_GR_ENV = "QWEN38_SLAB_GR"
SLAB_GR_ENTRY = "slab.gr:HOOK"
DEMO_GR_PY = Path("models/demos/blackhole/qwen38_flash_next/ttnn/gr.py")
# --prefill-gdn slab (P1 RP2b): every prefill slab's GDN body between the projections by tt-strata's pre / post_norm programs around the
# demo's chunk kernel (tt/slab/gdn.py HOOK; the chain's bits) through the demo's hook (tt/patches/p1-slab-gdn: ttnn/gdn.py slab_gdn_hook
# reads QWEN38_SLAB_GDN=module:object for a slab rows state)
SLAB_GDN_ENV = "QWEN38_SLAB_GDN"
SLAB_GDN_ENTRY = "slab.gdn:HOOK"
DEMO_GDN_PY = Path("models/demos/blackhole/qwen38_flash_next/ttnn/gdn.py")
# --gdn-softplus tree (records change): the demo's fused GDN programs (gdn_pre_rows through the 32-row prefill chunk's wrap, gdn_rows_scan,
# gdn_step) compute g with the tree's softplus_tile, as the chains do, instead of their local polynomial (about 1e-4 relative apart;
# docs/tt/prefill-rp2b-gdn.md §5), through tt/patches/p1-gdn-softplus (ttnn/fused/program.py reads QWEN38_GDN_TREE_SOFTPLUS)
GDN_TREE_SOFTPLUS_ENV = "QWEN38_GDN_TREE_SOFTPLUS"
DEMO_FUSED_PROGRAM_PY = Path("models/demos/blackhole/qwen38_flash_next/ttnn/fused/program.py")
# --prefill-indexer slab (P1 RP3b): every prefill slab's QSA block selection by query rows across the chips (tt/slab/indexer.py
# sparse_indices: the demo's arithmetic op for op, its index rows bit for bit) through the demo's hook (tt/patches/p1-slab-indexer:
# ttnn/qsa.py slab_indexer_hook reads QWEN38_SLAB_INDEXER=module:function for a slab's selection)
SLAB_INDEXER_ENV = "QWEN38_SLAB_INDEXER"
SLAB_INDEXER_ENTRY = "slab.indexer:sparse_indices"
# --prefill-indexer blocks (docs/tt/prefill-rp3-qsa.md §8): the same selection in the demo's compact form, its block ids unexpanded
# (tt/slab/indexer.py sparse_blocks; the demo's SlabSparseBlocks, tt/patches/p1-slab-indexer 0002) for tt-strata's QSA kernel (tt/slab/qsa.py
# attention_rows reads block ids); only with --prefill-qsa slab: the demo's own attention reads token ids
SLAB_INDEXER_BLOCKS_ENTRY = "slab.indexer:sparse_blocks"
SLAB_INDEXER_BLOCKS_MARKER = "class SlabSparseBlocks"


def prefill_slab_arg(text: str) -> int | tuple[int, ...]:
    """`--prefill-slab`: one slab row count (an int, as before) or several comma-separated distinct ones (a tuple, largest first)."""
    try:
        sizes = [int(part) for part in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"slab row counts must be ints, got {text!r}") from None
    if any(size not in SLAB_ROWS for size in sizes) or len(set(sizes)) != len(sizes):
        raise argparse.ArgumentTypeError(f"each slab is one of {SLAB_ROWS} and appears once, got {text!r}")
    return sizes[0] if len(sizes) == 1 else tuple(sorted(sizes, reverse=True))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="strata-tt-engine", description="Strata engine for Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash on "
                                                                      "Tenstorrent Blackhole")
    p.add_argument("--serve", action="store_true", help="the flag Strata's server always passes")
    p.add_argument("--backend", choices=("fake", "demo", "lab"), default="demo",
                   help="demo: the tt-metal demo with tt-strata's programs; lab: tt-lab's engine through tt/lab/capi (milestone Q-L); fake: tests")
    p.add_argument("--context", type=int, default=None, help="tokens per request (prompt + new); default: the backend's")
    p.add_argument("--batch", type=int, default=None, metavar="N",
                   help="the server's \"parallel\": N (serve/server.py parallel_args): the lab and fake backends run N users at once "
                        f"(at most {MAX_USERS}) and answer READY ... multi=N (Q-L C1); the demo backend runs one request at a time")
    p.add_argument("--parallel", type=int, default=None, metavar="N",
                   help="the server's \"parallel\": N for a deepseek41 config (serve/server.py parallel_args): as --batch")
    p.add_argument("--cpus", help="CPUs the engine pins itself to, e.g. 1-7,9-15 (default: all but core 0 and its SMT siblings)")
    p.add_argument("--python", default=os.environ.get("STRATA_TT_PYTHON", str(paths.DEMO_PYTHON)), help="interpreter for the demo backend (it must import ttnn)")
    lab = p.add_argument_group("lab backend (tt/engine/engine_lab.py; docs/tt/ttlab-eval.md §9)")
    lab.add_argument("--lab-lib", help="libstrata_lab.so (default: $STRATA_LAB_LIB, else tt/lab's build output)")
    lab.add_argument("--lab-model", help="tt-lab's weights directory (model-bfp4e-bfp8d-mtp.ttq, ple-table.bin, tokenizer.json); "
                                         "default: the data dir's external/tt-lab/Qwen3.8-Flash-Next-QB2-ttq-f7b1d598")
    lab.add_argument("--lab-pack", default=None, metavar="DIR",
                     help="Q-D D4a: DeepSeek-V4.1-Flash (a --lab-model holding ds41-bfp4e-bfp8d.ttq): the 2.00 pack's directory (its "
                          "shards and the Engram GGUF), which the CPU lane and the cold-expert arena read")
    lab.add_argument("--lab-prefill-min", type=int, default=None, metavar="N",
                     help="Q-D D4a, DeepSeek: prompts with at least N positions before the last take the prefill (default 224); "
                          "-1 = always decode, and no cold-expert arena is pinned")
    lab.add_argument("--lab-dspark", default=None, metavar="GGUF",
                     help="Q-D D5-v2 Wave 2-2, DeepSeek: optional DSpark speculative drafter GGUF (dspark-*.gguf)")
    lab.add_argument("--lab-dspark-conf", type=float, default=None, metavar="F",
                     help="DSpark per-draft sigmoid confidence floor (default 0.50)")
    lab.add_argument("--lab-dspark-cum", type=float, default=None, metavar="F",
                     help="DSpark cumulative confidence product floor (default 0.0 = off)")
    lab.add_argument("--lab-dspark-block", type=int, default=None, metavar="T",
                     help="DSpark max draft block size 1..5 (default 5)")
    lab.add_argument("--lab-mtp", type=int, choices=range(0, 5), default=None, metavar="K",
                     help="MTP drafts a round: 4 (default, tt-lab's B=1 MTP-4 on its batch_mtp image) .. 1; 0 = its Track 1 decode")
    lab.add_argument("--lab-router-fmt", choices=("bfp8", "bf16"), default="bfp8",
                     help="the MoE router's (and shared-expert gate's) device format: bfp8 (default, tt-lab's serving default; LoFi) or bf16 "
                          "(the .ttq's own values; HiFi2), in prefill and decode (C API router_fmt)")
    lab.add_argument("--lab-shexp-fmt", choices=("bfp4", "bfp8"), default="bfp4",
                     help="the shared expert's device format: bfp4 (default, tt-lab's serving default, repacked from the .ttq's bfp8) or "
                          "bfp8 (the .ttq's own values) (C API shexp_fmt)")
    lab.add_argument("--lab-decode-hifi2", action="store_true",
                     help="BFP8 dense matvecs at HiFi2 (two fidelity phases) in batch_mtp and Track 1 decode instead of LoFi "
                          "(C API decode_precision STRATA_LAB_DEC_HIFI2 = 4; default off = tt-lab's LoFi)")
    lab.add_argument("--lab-users", type=int, default=None, metavar="N",
                     help=f"Q-L C1: user slots, 1..{MAX_USERS} (default: --batch, else 1). More than 1: several requests at once over the "
                          "server's multi/rid dialect (READY ... multi=N); this flag wins over --batch")
    lab.add_argument("--lab-prefix-slots", type=int, default=None, metavar="S",
                     help="Q-L C1: tt-lab's GDDR6 prefix cache: 0 = off (default), -1 = auto (snapshot slots and KV pages from the "
                          "GDDR6 left after the users' state), 1..48 = that many snapshot slots. On: RESUME and DONE's reused are real")
    lab.add_argument("--lab-prefix-ram-mib", type=int, default=None, metavar="MIB",
                     help="Q-L C2-1: keep entries the GDDR6 prefix cache evicts in host RAM, up to MIB MiB (0 = off, the default; needs "
                          "--lab-prefix-slots -1 or 1..48)")
    lab.add_argument("--lab-prefix-spill-min", type=int, default=None, metavar="TOKENS",
                     help="Q-L C2-1: evicted entries shorter than this are not kept in RAM (default 2048)")
    lab.add_argument("--lab-prefill-segment", type=int, default=None, metavar="TOKENS",
                     help="Q-L C3: with other users decoding, read a long prompt in segments of TOKENS (a multiple of 4096) with decode "
                          "rounds for them in between (0 = off, the default)")
    lab.add_argument("--lab-interleave-rounds", type=int, default=None, metavar="R",
                     help="Q-L C3: decode rounds for the other users between two segments (default 2)")
    lab.add_argument("--session-min-free-mib", type=int, default=None, metavar="MIB",
                     help="Q-L C2-3: a SAVE keeps this much of the disk free (default 4096; 0 = no check)")
    lab.add_argument("--lab-prefix-ssd-mib", type=int, default=None, metavar="MIB",
                     help="Q-L C2-2: entries the RAM tier lets go go to SSD files, up to MIB MiB (0 = off; needs --lab-prefix-ram-mib)")
    lab.add_argument("--lab-prefix-ssd-dir", default=None, metavar="DIR",
                     help="Q-L C2-2: the SSD tier's directory (default $STRATA_DATA/prefix-cache; its *.q38pfx files are removed at start)")
    lab.add_argument("--lab-expert-budget", type=int, default=None, metavar="PCT",
                     help="Q-L B2: percentage (1..100, default 100 = all resident) of backbone experts held in GDDR6; "
                          "< 100 pins the 48-layer backbone in anonymous host RAM and pulls misses directly to L1")
    lab.add_argument("--lab-expert-profile", default=None, metavar="PATH",
                     help="Q-L B2: STRP v1 ranked expert profile (.bin, e.g. data/expert-profile.bin) for initial hot placement "
                          "('none' disables)")
    lab.add_argument("--lab-expert-spares", type=int, default=None, metavar="N",
                     help="Q-L B2: spare GDDR6 slots per backbone layer for zero-race LFU-decay swaps (default 4 when budgeted)")
    lab.add_argument("--lab-adapt-every", type=int, default=None, metavar="N",
                     help="Q-L B2: rounds between LFU-decay swap cycles (default 4; 0 = static residency, swaps off)")
    lab.add_argument("--lab-adapt-swaps", type=int, default=None, metavar="N",
                     help="Q-L B2: maximum swaps per LFU-decay adapt cycle across all backbone layers (default 96)")
    d = p.add_argument_group("demo backend")
    d.add_argument("--hardware-profile", help=f"the demo's hardware profile, one of {', '.join(sorted(H.PROFILES))} (tt/engine/host_profiles.py)")
    d.add_argument("--checkpoint", help="directory of the 131 shards at the demo's pinned revision")
    d.add_argument("--cache-root", help="the demo's cache root (BF4 expert cache, component caches, JIT cache)")
    d.add_argument("--quant-store", help="the quantized routed-expert store (ADR-016, tt/quant/): the experts come from it and the BF4 cache root is bf4-experts-<its directory name>")
    d.add_argument("--pack", help="directory of a Strata pack's GGUF shards (P1, tt/quant/pack_source.py): every backbone weight and the n-gram rows come from it; MTP stays the checkpoint's")
    d.add_argument("--pack-tier", default="Q2_0", choices=("Q2_0", "IQ2_XS", "IQ3_XXS", "IQ3_S"), help="which pack of the directory")
    d.add_argument("--replay-gate", choices=("require", "report"), default=None,
                   help="require: the start-up replay (the demo's greedy records) must reproduce the json record 96/96 or the engine does not start; report: log the result and serve anyway "
                        "(diagnosis). Default: require; report with --decode resident (its greedy tokens are not the demo's bit for bit)")
    d.add_argument("--replay-records", help="the start-up replay's greedy records (the demo's format); default the demo's own, made from the original checkpoint. A pack needs its own (tt/tools/pack_records.py)")
    d.add_argument("--allocated-context", type=int, default=32768, help="tokens of KV the chain allocates (usable: this minus 64)")
    d.add_argument("--prefill-slab", type=prefill_slab_arg, default=None, metavar="ROWS[,ROWS...]",
                   help="prefill slabs of this many rows ahead of the 128-row chunks (the demo's --prefill-slab, docs/PREFILL.md), each of "
                        f"{', '.join(map(str, SLAB_ROWS))}; several comma-separated sizes (e.g. 2048,1024,512) capture a slab of each and run the "
                        "largest while the rows allow, then the smaller ones (needs a demo with several slab forms)")
    d.add_argument("--prefill-event-rows", type=int, default=32,
                   help="prefill rows between host syncs (progress and STOP are seen at each sync); 0 = the demo's own cadence")
    d.add_argument("--mtp", type=int, choices=(3, 4, 5), default=None,
                   help="speculative decoding with the MTP layer, this many drafts per pass (the demo's --mtp; ADR-018); default off")
    d.add_argument("--decode", choices=("demo", "resident", "resident-idle", "resident-mtp"), default="demo",
                   help="demo: the demo's own decode traces; resident: the demo prefills (prefill_external) and the resident engine (tt/resident) decodes "
                        "on the same mesh (P1 R6, docs/tt/resident-r6-handoff.md section 8); MTP off; needs the patched tree (tt/patches/p1-prefill-levers); "
                        "resident-idle: the resident is built and captured but the demo decodes (bring-up); resident-mtp: the resident decodes with MTP "
                        "speculative decoding, K = 1 (P1 R7, ADR-018; the chain opens with its MTP for the prefill's slab pass)")
    d.add_argument("--resident-kcb-kb", type=int, default=None, metavar="N",
                   help="--decode resident(-idle): N KB more kernel config buffer for the resident (RESIDENT_KCB_EXTRA_KB) and N KB less worker L1 for the demo "
                        "(QWEN38_WORKER_L1_SIZE): one value for both engines; default 32, resident-mtp 48")
    d.add_argument("--prefill-moe", choices=("demo", "slab"), default="demo",
                   help="the routed experts of every prefill slab: the demo's moe_compute stream, or tt-strata's slab MoE (tt/slab/moe.py; P1 RP1, "
                        "docs/tt/prefill-rp1-slab-moe.md §18) through the demo's hook (needs tt/patches/p1-slab-moe and --prefill-slab)")
    d.add_argument("--prefill-moe-store", type=int, default=0, metavar="KB",
                   help="with --prefill-moe slab: the slab MoE's L1 contribution store, KB a bank (B'1, docs/tt/prefill-rp1-slab-moe.md §21: "
                        "the blocks of the first gathered row tiles in L1 between phases B and C, the rest in DRAM; bit-equal, so the records "
                        "hold); 0 off (the default)")
    d.add_argument("--prefill-qsa", choices=("demo", "slab"), default="demo",
                   help="the local sparse attention rows of every prefill slab's QSA layers: the demo's sparse_sdpa, or tt-strata's union-tile "
                        "kernel (tt/slab/qsa.py; P1 RP3a, docs/tt/prefill-rp3-qsa.md) through the demo's hook (needs tt/patches/p1-slab-qsa and "
                        "--prefill-slab)")
    d.add_argument("--prefill-ple", choices=("demo", "slab", "every"), default="demo",
                   help="the PLE layer's injection in every prefill slab: the demo's 128-row passes, or tt-strata's one pass (tt/slab/ple.py; "
                        "docs/tt/prefill-ple-onepass.md) through the demo's hook (needs tt/patches/p1-slab-ple and --prefill-slab); every: "
                        "the 32- and 128-row chunk forms too (its 0002), so no form keeps the demo's chunk gate and its L1 fp32 tensors")
    d.add_argument("--prefill-gr", choices=("demo", "slab"), default="demo",
                   help="the gated residual (hyper-connection read and write) of every prefill slab: the demo's chain, or tt-strata's kernels "
                        "(tt/slab/gr.py; P1 RP2a-1, docs/tt/prefill-rp2-gr.md §4) through the demo's hook (needs tt/patches/p1-slab-gr and "
                        "--prefill-slab)")
    d.add_argument("--prefill-gdn", choices=("demo", "slab"), default="demo",
                   help="the GDN body of every prefill slab's GDN layers between the projections: the demo's chain, or tt-strata's pre / "
                        "post_norm programs around the demo's chunk kernel (tt/slab/gdn.py; P1 RP2b, docs/tt/prefill-rp2b-gdn.md; the chain's "
                        "bits) through the demo's hook (needs tt/patches/p1-slab-gdn and --prefill-slab)")
    d.add_argument("--gdn-softplus", choices=("demo", "tree"), default="demo",
                   help="the demo's fused GDN programs' softplus (the 32-row prefill chunk's gdn_pre_rows, the verify fold, the 1-row step): "
                        "their local polynomial (demo) or the tree's softplus_tile as the chains run it (tree; needs tt/patches/p1-gdn-softplus; "
                        "moves those paths' bits: records of its own, -tsp; docs/tt/prefill-rp2b-gdn.md §5)")
    d.add_argument("--gr-partials", choices=("gather", "allreduce"), default="gather",
                   help="--prefill-gr slab: how the gate's 4 chips' fp32 partials are summed: gather (all-gathered, summed in chip order: "
                        "the default) or allreduce (ttnn.all_reduce: another summation order, about -7 ms a 2,048-row slab; "
                        "docs/tt/prefill-rp2-gr.md §9); tt/slab/gr.py reads it as STRATA_GR_PARTIALS")
    d.add_argument("--qsa-split", choices=("off", "on"), default="off",
                   help="--prefill-qsa slab: on spreads every layer's union chunks over the whole compute grid (three programs: mark, attend, "
                        "merge; tt/slab/qsa_split.py, docs/tt/prefill-rp3-qsa.md §9), not bit-equal to off (the split tiles' flash states "
                        "merged); tt/slab/qsa.py reads it as STRATA_QSA_SPLIT=1; default off")
    d.add_argument("--expert-layout", choices=EXPERT_LAYOUTS, default="packed",
                   help="the routed experts' layout (docs/tt/moe-balance-plan.md): packed, the demo's 128 experts a chip; column, the column split "
                        "(every chip a quarter of every expert's intermediate). Column: every prefill form of 32 rows or more takes tt-strata's "
                        "column-split slab MoE (tt/slab/moe.py routed_partial_cs; needs --prefill-moe slab and tt/patches/p1-slab-moe 0002), and "
                        "nothing may run the demo's moe_compute on the experts, so it needs --decode resident or resident-mtp. The prefill side "
                        "only so far: the cache and the resident's kernels follow with the plan's item e")
    d.add_argument("--prefill-costs", choices=("demo", "measured"), default="demo",
                   help="the prefill plan's cost table: the demo's (PREFILL_COSTS_S) or today's measured replays (queue210; needs "
                        "tt/patches/p1-prefill-tail); it moves rows between forms, so it has records of its own (-costs)")
    d.add_argument("--prefill-tail", choices=("chunk", "fold"), default="chunk",
                   help="the prompt's last rows (fewer than 32): their own 32-row chunk (about 66 ms), or folded into the plan's padded "
                        "slab (docs/tt/prefill-tail-fold.md; needs tt/patches/p1-prefill-tail, the padded slabs, our PLE and, with MTP, "
                        "its one-pass slab rows); records of its own (-tail)")
    d.add_argument("--prefill-indexer", choices=("demo", "slab", "blocks"), default="demo",
                   help="the QSA block selection of every prefill slab: the demo's (each chip one index head over every row, the score rows "
                        "all-gathered), or tt-strata's by query rows across the chips (tt/slab/indexer.py; P1 RP3b, "
                        "docs/tt/prefill-rp3b-indexer.md: the same index rows bit for bit) through the demo's hook (needs "
                        "tt/patches/p1-slab-indexer and --prefill-slab); blocks: tt-strata's in the demo's compact form, the block ids "
                        "without the expansion to index rows, for tt-strata's QSA kernel (docs/tt/prefill-rp3-qsa.md §8, the same "
                        "attention rows bit for bit; needs --prefill-qsa slab and the patch's 0002)")
    d.add_argument("--mesh-descriptor", help="mesh graph descriptor (default: the profile's own, next to the demo's hardware_profiles.py)")
    d.add_argument("--fabric", choices=engine_fabric.FABRICS, default="line",
                   help="line: FABRIC_1D over three of the four links (the demo's own open); ring: FABRIC_1D_RING with "
                        "tt/serve/ring-1x4-2links.textproto on a build with tt/patches/p1-fabric-ring, the demo's all-gathers and the resident's hubs "
                        "over all four links (tt/engine/engine_fabric.py)")
    d.add_argument("--score", help="instead of serving: teacher-force the items of this file (quality set or JSONL, see tt/ref/ref_a.py) and write the quality TSV")
    d.add_argument("--score-out", help="TSV path for --score (Ref A's format: tools/quant_quality.py compare reads it)")
    d.add_argument("--score-max-tokens", type=int, help="cut every item to this many tokens")
    d.add_argument("--score-limit", type=int, help="score only the first N items")
    f = p.add_argument_group("fake backend (tests)")
    f.add_argument("--fake-token-ms", type=float, default=0.0)
    f.add_argument("--fake-prefill-ms", type=float, default=0.0, help="ms per prompt token")
    f.add_argument("--fake-eos-after", type=int, default=None)
    f.add_argument("--fake-fail-at", type=int, default=None)
    f.add_argument("--fake-hang-after-chunks", type=int, default=None)
    f.add_argument("--fake-hang-s", type=float, default=0.0)
    f.add_argument("--fake-noise", action="store_true")
    f.add_argument("--fake-start-s", type=float, default=0.0)
    f.add_argument("--fake-eos-id", type=int, default=248046)
    f.add_argument("--fake-close-error", help="close() reports this error (the engine must then exit non-zero)")
    f.add_argument("--fake-close-hang-s", type=float, default=0.0, help="close() sleeps this long (a mesh that does not close: the engine's deadline must end the process)")
    f.add_argument("--fake-ascii", action="store_true", help="tokens are letters a-z (byte ids), for tests with a byte tokenizer")
    f.add_argument("--fake-start-cleanup-s", type=float, default=0.0, help="an interrupted start() cleans up for this long (a second signal must not cut it)")
    f.add_argument("--fake-plan-fail", action="store_true", help="plan() raises (the request must still get one terminator)")
    return p


def make_backend(ns: argparse.Namespace):
    if ns.backend == "fake":
        from engine_fake import FakeBackend
        kw = {}
        if ns.context is not None:
            kw["context"] = ns.context
        return FakeBackend(token_ms=ns.fake_token_ms, prefill_ms_per_token=ns.fake_prefill_ms, eos_after=ns.fake_eos_after,
                           fail_at=ns.fake_fail_at, hang_after_chunks=ns.fake_hang_after_chunks, hang_s=ns.fake_hang_s,
                           noise=ns.fake_noise, start_s=ns.fake_start_s, eos=ns.fake_eos_id, ascii_tokens=ns.fake_ascii, close_error=ns.fake_close_error,
                           close_hang_s=ns.fake_close_hang_s, start_cleanup_s=ns.fake_start_cleanup_s, plan_fail=ns.fake_plan_fail,
                           users=users_of(ns), **kw)
    if ns.backend == "lab":
        from engine_lab import LabBackend                   # ctypes only; the library loads in start()
        return LabBackend(ns)
    from engine_demo import DemoBackend                     # imports ttnn only when the device runtime opens
    return DemoBackend(ns)


def users_of(ns: argparse.Namespace) -> int:
    """The user slots this engine runs (Q-L C1): --lab-users (lab), else the server's --batch N (a config's "parallel": N; the server
    passes a value above 8 on with a warning, serve/server.py:4046-4050: the engine runs 8), else 1. The demo backend runs one."""
    if ns.backend == "demo":
        return 1
    explicit = getattr(ns, "lab_users", None) if ns.backend == "lab" else None
    if explicit is not None:
        return int(explicit)
    batch = getattr(ns, "batch", None)
    if batch is None:
        batch = getattr(ns, "parallel", None)                    # a deepseek41 config's "parallel": N
    return 1 if batch is None or batch <= 1 else min(int(batch), MAX_USERS)


def pin_cpus(ns: argparse.Namespace) -> list[int]:
    cpus = H.parse_cpus(ns.cpus) if ns.cpus else H.default_cpus()
    os.sched_setaffinity(0, cpus)
    return cpus


REEXEC_MARK = "STRATA_TT_REEXEC"


def runs_under(python: str) -> bool:
    """True when this process is the interpreter of the environment `python` belongs to. Compared by the environment's prefix, not by the
    resolved binary: two virtual environments built on one base CPython resolve to the same binary (found in the review of 2026-12-01)."""
    env_root = Path(os.path.abspath(python)).parent.parent
    return os.path.realpath(sys.prefix) == os.path.realpath(env_root)


def reexec_with(python: str, argv: list[str]) -> int:
    """Replace this process (same pid: the server's signals reach the engine) by the same script under `python`, at most once."""
    if os.environ.get(REEXEC_MARK):
        print(f"strata-tt-engine: started again under {python} but running in {sys.prefix}: refusing to loop "
              "(--python must be the python of the pinned checkout's python_env)", file=sys.stderr)
        return 2
    os.environ[REEXEC_MARK] = "1"
    try:
        os.execv(python, [python, str(Path(__file__).resolve()), *argv])
    except OSError as e:
        print(f"strata-tt-engine: cannot start the demo interpreter {python}: {e}", file=sys.stderr)
        return 2
    return 2                                                  # not reached


def demo_environment(ns: argparse.Namespace) -> None:
    """The demo's environment for this process (what its launcher script exports), without overriding what the run-config already set. Before the device library is imported."""
    if "ttnn" in sys.modules:
        raise SystemExit("strata-tt-engine: ttnn was imported before the demo environment was set (it reads TT_METAL_* once, at import): refusing to continue")
    sys.path.insert(0, str(HERE.parent / "serve"))
    import demo_env
    profile = H.get(ns.hardware_profile)
    cache_root = Path(ns.cache_root or paths.CACHE_ROOT)
    ns.cache_root = str(cache_root)                           # the device runtime reads the same value
    run_dir = cache_root / "runs" / f"engine-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{os.getpid()}"
    fabric = engine_fabric.mode(ns)
    try:
        descriptor = engine_fabric.mesh_descriptor(fabric, getattr(ns, "mesh_descriptor", None))
    except engine_fabric.FabricConfigError as err:
        raise SystemExit(f"strata-tt-engine: {err}") from None
    e = demo_env.env(cache_root, run_dir, profile, mesh_descriptor=Path(descriptor) if descriptor else None)
    if fabric == "ring" and (why := engine_fabric.ring_built(Path(e["TT_METAL_HOME"]))):
        raise SystemExit(f"strata-tt-engine: --fabric ring needs a tt-metal build with tt/patches/p1-fabric-ring: {why}")
    for k, v in e.items():
        if k != "PYTHONPATH":
            os.environ.setdefault(k, v)
    for d in (run_dir / "tmp", run_dir / "metal-logs", cache_root / "jit-cache"):
        d.mkdir(parents=True, exist_ok=True)
    os.environ["STRATA_ENGINE_RUN_DIR"] = str(run_dir)        # TMPDIR and the runtime's evidence files live in one directory
    # the engine owns the chips of its profile: these two are always the profile's, whatever the parent's environment held
    os.environ["TT_VISIBLE_DEVICES"] = e["TT_VISIBLE_DEVICES"]
    os.environ["TT_MESH_GRAPH_DESC_PATH"] = e["TT_MESH_GRAPH_DESC_PATH"]
    ns.mesh_descriptor = e["TT_MESH_GRAPH_DESC_PATH"]
    # and the pinned tree: a shell may carry another tt-metal (this host has one); the runtime reads TT_METAL_RUNTIME_ROOT first (rtoptions.cpp:357)
    os.environ["TT_METAL_HOME"] = e["TT_METAL_HOME"]
    os.environ["TT_METAL_RUNTIME_ROOT"] = e["TT_METAL_HOME"]
    # and this process imports that tree's ttnn and demo, not the tree the venv's editable install names (STRATA_TT_METAL may select
    # a patched build of the pin, tt/patches/): the host library must match the kernel sources the runtime compiles
    for entry in (str(Path(e["TT_METAL_HOME"]) / "ttnn"), e["TT_METAL_HOME"]):
        if entry in sys.path:
            sys.path.remove(entry)
        sys.path.insert(0, entry)
    # and no pinned uploads: a pin of the checkpoint's file mapping can loop in the kernel where no signal but SIGKILL ends it (docs/incidents/2026-12-02.md)
    os.environ[demo_env.PIN_LIMIT_VAR] = e[demo_env.PIN_LIMIT_VAR]
    if getattr(ns, "prefill_moe", "demo") == "slab":
        apply_slab_moe_env(os.environ, ns, Path(e["TT_METAL_HOME"]))
    if getattr(ns, "prefill_qsa", "demo") == "slab":
        apply_slab_qsa_env(os.environ, ns, Path(e["TT_METAL_HOME"]))
    apply_qsa_split_env(os.environ, ns)
    if getattr(ns, "prefill_ple", "demo") in ("slab", "every"):
        apply_slab_ple_env(os.environ, ns, Path(e["TT_METAL_HOME"]))
    if getattr(ns, "prefill_gr", "demo") == "slab":
        apply_slab_gr_env(os.environ, ns, Path(e["TT_METAL_HOME"]))
    if getattr(ns, "prefill_gdn", "demo") == "slab":
        apply_slab_gdn_env(os.environ, ns, Path(e["TT_METAL_HOME"]))
    apply_gdn_softplus_env(os.environ, ns, Path(e["TT_METAL_HOME"]))
    if getattr(ns, "prefill_indexer", "demo") in ("slab", "blocks"):
        apply_slab_indexer_env(os.environ, ns, Path(e["TT_METAL_HOME"]))
    if getattr(ns, "prefill_costs", "demo") != "demo" or getattr(ns, "prefill_tail", "chunk") != "chunk":
        apply_prefill_plan_env(os.environ, ns, Path(e["TT_METAL_HOME"]))
    # and --decode resident's variables from one N, plus RESIDENT_QSA_INPLACE=1 (tt/engine/engine_resident.py): read at import by the resident, at the mesh open by the demo
    if getattr(ns, "decode", "demo") in ("resident", "resident-idle", "resident-mtp"):
        import engine_resident
        try:
            engine_resident.apply_resident_env(os.environ, ns.resident_kcb_kb, ns.decode, fabric=fabric)
        except engine_resident.ResidentConfigError as err:
            raise SystemExit(f"strata-tt-engine: {err}") from None


def apply_slab_moe_env(environ, ns: argparse.Namespace, tt_metal: Path) -> None:
    """--prefill-moe slab: QWEN38_SLAB_MOE names tt/slab/moe.py's routed_partial, and tt/ goes on sys.path (last: nothing of the demo's is
    shadowed) so the demo's hook imports it. Refused without slabs (the hook runs only for a slab), without the hook in the demo tree, or
    when the environment already names another function. With the column-split expert layout (ns.expert_layout "column"): routed_partial_cs
    and QWEN38_SLAB_MOE_CHUNKS=1 (every form of 32 rows or more; the demo's patch 0002 must be in the tree)."""
    if not getattr(ns, "prefill_slab", None):
        raise SystemExit("strata-tt-engine: --prefill-moe slab replaces the MoE of prefill slabs: give --prefill-slab")
    moe_py = tt_metal / DEMO_MOE_PY
    text = moe_py.read_text() if moe_py.is_file() else ""
    if "def slab_moe_hook" not in text:
        raise SystemExit(f"strata-tt-engine: --prefill-moe slab needs the demo hook (tt/patches/p1-slab-moe) in {tt_metal}")
    column = getattr(ns, "expert_layout", "packed") == "column"
    if column and "def slab_moe_chunks" not in text:
        raise SystemExit(f"strata-tt-engine: the column-split layout needs the demo's chunk forms on the hook (tt/patches/p1-slab-moe 0002) "
                         f"in {tt_metal}")
    entry = SLAB_MOE_CS_ENTRY if column else SLAB_MOE_ENTRY
    have = environ.get(SLAB_MOE_ENV)
    if have not in (None, "", entry):
        raise SystemExit(f"strata-tt-engine: --prefill-moe slab sets {SLAB_MOE_ENV}={entry}; the environment already holds {have!r}")
    chunks = environ.get(SLAB_MOE_CHUNKS_ENV)
    if chunks not in (None, "", "1" if column else "0"):
        raise SystemExit(f"strata-tt-engine: {SLAB_MOE_CHUNKS_ENV}={chunks!r} does not match the expert layout "
                         f"({'column' if column else 'packed'})")
    store = int(getattr(ns, "prefill_moe_store", 0) or 0)
    have_store = environ.get(SLAB_MOE_STORE_ENV)
    if store > 0 and have_store not in (None, "", str(store)):
        raise SystemExit(f"strata-tt-engine: --prefill-moe-store {store} sets {SLAB_MOE_STORE_ENV}={store}; the environment already holds "
                         f"{have_store!r}")
    environ[SLAB_MOE_ENV] = entry
    if column:
        environ[SLAB_MOE_CHUNKS_ENV] = "1"
    if store > 0:
        environ[SLAB_MOE_STORE_ENV] = str(store)
    tt_dir = str(HERE.parent)
    if tt_dir not in sys.path:
        sys.path.append(tt_dir)


def apply_slab_qsa_env(environ, ns: argparse.Namespace, tt_metal: Path) -> None:
    """--prefill-qsa slab: QWEN38_SLAB_QSA names tt/slab/qsa.py's attention_rows, and tt/ goes on sys.path (last), as apply_slab_moe_env.
    Refused without slabs, without the hook in the demo tree, or when the environment already names another function."""
    if not getattr(ns, "prefill_slab", None):
        raise SystemExit("strata-tt-engine: --prefill-qsa slab replaces the QSA attention of prefill slabs: give --prefill-slab")
    qsa_py = tt_metal / DEMO_QSA_PY
    if "def slab_qsa_hook" not in (qsa_py.read_text() if qsa_py.is_file() else ""):
        raise SystemExit(f"strata-tt-engine: --prefill-qsa slab needs the demo hook (tt/patches/p1-slab-qsa) in {tt_metal}")
    have = environ.get(SLAB_QSA_ENV)
    if have not in (None, "", SLAB_QSA_ENTRY):
        raise SystemExit(f"strata-tt-engine: --prefill-qsa slab sets {SLAB_QSA_ENV}={SLAB_QSA_ENTRY}; the environment already holds {have!r}")
    environ[SLAB_QSA_ENV] = SLAB_QSA_ENTRY
    tt_dir = str(HERE.parent)
    if tt_dir not in sys.path:
        sys.path.append(tt_dir)


def apply_qsa_split_env(environ, ns: argparse.Namespace) -> None:
    """--qsa-split: STRATA_QSA_SPLIT=1 for on (tt/slab/qsa.py's split, tt/slab/qsa_split.py); refused without --prefill-qsa slab, and against
    a contrary environment (off with STRATA_QSA_SPLIT set to anything but empty or 0)."""
    split = getattr(ns, "qsa_split", "off")
    have = environ.get(QSA_SPLIT_ENV, "")
    if split == "on":
        if getattr(ns, "prefill_qsa", "demo") != "slab":
            raise SystemExit("strata-tt-engine: --qsa-split on spreads tt-strata's QSA kernel over the grid: give --prefill-qsa slab")
        if have not in ("", "1"):
            raise SystemExit(f"strata-tt-engine: --qsa-split on sets {QSA_SPLIT_ENV}=1; the environment holds {have!r}")
        environ[QSA_SPLIT_ENV] = "1"
    elif have not in ("", "0"):
        raise SystemExit(f"strata-tt-engine: --qsa-split off, but the environment holds {QSA_SPLIT_ENV}={have!r}")


def _apply_slab_hook_env(environ, ns: argparse.Namespace, tt_metal: Path, *, flag: str, env: str, entry: str, demo_py: Path, marker: str,
                         patch: str, what: str) -> None:
    """A slab drop-in's switch, as apply_slab_qsa_env: `env` names `entry`, and tt/ goes on sys.path (last). Refused without slabs,
    without the hook (`marker` in the demo tree's `demo_py`), or when the environment already names another function."""
    if not getattr(ns, "prefill_slab", None):
        raise SystemExit(f"strata-tt-engine: {flag} slab replaces {what} of prefill slabs: give --prefill-slab")
    py = tt_metal / demo_py
    if marker not in (py.read_text() if py.is_file() else ""):
        raise SystemExit(f"strata-tt-engine: {flag} slab needs the demo hook (tt/patches/{patch}) in {tt_metal}")
    have = environ.get(env)
    if have not in (None, "", entry):
        raise SystemExit(f"strata-tt-engine: {flag} slab sets {env}={entry}; the environment already holds {have!r}")
    environ[env] = entry
    tt_dir = str(HERE.parent)
    if tt_dir not in sys.path:
        sys.path.append(tt_dir)


def apply_slab_ple_env(environ, ns: argparse.Namespace, tt_metal: Path) -> None:
    """--prefill-ple slab: QWEN38_SLAB_PLE names tt/slab/ple.py's inject_slab (the demo's layer.py hook, tt/patches/p1-slab-ple). every:
    also QWEN38_SLAB_PLE_CHUNK = its inject_chunk for the 32- and 128-row chunk forms (the patch's 0002 must be in the demo tree); slab
    refuses an environment that names a chunk function."""
    _apply_slab_hook_env(environ, ns, tt_metal, flag="--prefill-ple", env=SLAB_PLE_ENV, entry=SLAB_PLE_ENTRY, demo_py=DEMO_LAYER_PY,
                         marker="def slab_ple_hook", patch="p1-slab-ple", what="the PLE injection")
    every = getattr(ns, "prefill_ple", "slab") == "every"
    have = environ.get(SLAB_PLE_CHUNK_ENV)
    if have not in (None, "", SLAB_PLE_CHUNK_ENTRY if every else ""):
        raise SystemExit(f"strata-tt-engine: --prefill-ple {ns.prefill_ple} {'sets' if every else 'leaves unset'} {SLAB_PLE_CHUNK_ENV}; "
                         f"the environment holds {have!r}")
    if every:
        py = tt_metal / DEMO_LAYER_PY
        if "def slab_ple_chunk_hook" not in (py.read_text() if py.is_file() else ""):
            raise SystemExit(f"strata-tt-engine: --prefill-ple every needs the demo's chunk hook (tt/patches/p1-slab-ple 0002) in {tt_metal}")
        environ[SLAB_PLE_CHUNK_ENV] = SLAB_PLE_CHUNK_ENTRY


def apply_slab_indexer_env(environ, ns: argparse.Namespace, tt_metal: Path) -> None:
    """--prefill-indexer slab: QWEN38_SLAB_INDEXER names tt/slab/indexer.py's sparse_indices (the demo's qsa.py hook, tt/patches/p1-slab-indexer).
    blocks: its sparse_blocks (the compact selection), refused unless the QSA hook is ours (--prefill-qsa slab, applied first by
    demo_environment, so QWEN38_SLAB_QSA already names tt/slab/qsa.py's attention_rows) and the tree has the compact form (the patch's
    0002): the demo's own attention reads token ids."""
    blocks = getattr(ns, "prefill_indexer", "slab") == "blocks"
    if blocks:
        qsa = environ.get(SLAB_QSA_ENV)
        if getattr(ns, "prefill_qsa", "demo") != "slab" or qsa != SLAB_QSA_ENTRY:
            raise SystemExit(f"strata-tt-engine: --prefill-indexer blocks gives the selection as block ids, which only tt-strata's QSA kernel "
                             f"({SLAB_QSA_ENTRY}) reads: give --prefill-qsa slab (here --prefill-qsa {getattr(ns, 'prefill_qsa', 'demo')}, "
                             f"{SLAB_QSA_ENV}={qsa!r})")
        py = tt_metal / DEMO_QSA_PY
        if SLAB_INDEXER_BLOCKS_MARKER not in (py.read_text() if py.is_file() else ""):
            raise SystemExit(f"strata-tt-engine: --prefill-indexer blocks needs the demo's compact selection (tt/patches/p1-slab-indexer 0002) "
                             f"in {tt_metal}")
    _apply_slab_hook_env(environ, ns, tt_metal, flag="--prefill-indexer", env=SLAB_INDEXER_ENV,
                         entry=SLAB_INDEXER_BLOCKS_ENTRY if blocks else SLAB_INDEXER_ENTRY, demo_py=DEMO_QSA_PY,
                         marker="def slab_indexer_hook", patch="p1-slab-indexer", what="the QSA block selection")


def apply_gdn_softplus_env(environ, ns: argparse.Namespace, tt_metal: Path) -> None:
    """--gdn-softplus tree: QWEN38_GDN_TREE_SOFTPLUS=1 (refused without tt/patches/p1-gdn-softplus in the tree, or against a contrary
    environment); demo: the variable must not be 1 (refused, so a config without the switch never runs the tree's by accident)."""
    want = "1" if getattr(ns, "gdn_softplus", "demo") == "tree" else ""
    have = (environ.get(GDN_TREE_SOFTPLUS_ENV) or "").strip()
    if have not in ("", "0", want):
        raise SystemExit(f"strata-tt-engine: --gdn-softplus {ns.gdn_softplus} but the environment holds {GDN_TREE_SOFTPLUS_ENV}={have!r}")
    if want:
        py = tt_metal / DEMO_FUSED_PROGRAM_PY
        if "GDN_TREE_SOFTPLUS_ENV" not in (py.read_text() if py.is_file() else ""):
            raise SystemExit(f"strata-tt-engine: --gdn-softplus tree needs the demo switch (tt/patches/p1-gdn-softplus) in {tt_metal}")
        environ[GDN_TREE_SOFTPLUS_ENV] = want


def apply_slab_gdn_env(environ, ns: argparse.Namespace, tt_metal: Path) -> None:
    """--prefill-gdn slab: QWEN38_SLAB_GDN names tt/slab/gdn.py's HOOK (the demo's gdn.py hook, tt/patches/p1-slab-gdn)."""
    _apply_slab_hook_env(environ, ns, tt_metal, flag="--prefill-gdn", env=SLAB_GDN_ENV, entry=SLAB_GDN_ENTRY, demo_py=DEMO_GDN_PY,
                         marker="def slab_gdn_hook", patch="p1-slab-gdn", what="the GDN body")


def apply_prefill_plan_env(environ, ns: argparse.Namespace, tt_metal: Path) -> None:
    """--prefill-costs measured: QWEN38_PREFILL_COSTS = MEASURED_COSTS; --prefill-tail fold: QWEN38_SLAB_TAIL=fold. Both need the demo's
    tt/patches/p1-prefill-tail. The fold also needs what it rests on: the padded slabs (QWEN38_SLAB_PAD=1), our PLE on the slabs (its
    commit picks the history at any row; the demo's names only the 32-aligned ends), and with MTP the one-pass slab rows
    (QWEN38_MTP_SLAB_PASS=1: the open block's MTP keys). A contrary environment is refused."""
    driver = tt_metal / DEMO_DRIVER_PY
    model = tt_metal / DEMO_MODEL_PY
    if "def plan_costs" not in (driver.read_text() if driver.is_file() else "") or \
            "def hand_over_open_block" not in (model.read_text() if model.is_file() else ""):
        raise SystemExit(f"strata-tt-engine: --prefill-costs / --prefill-tail need the demo's tt/patches/p1-prefill-tail in {tt_metal}")
    want = {}
    if getattr(ns, "prefill_costs", "demo") == "measured":
        want[PREFILL_COSTS_ENV] = MEASURED_COSTS
    if getattr(ns, "prefill_tail", "chunk") == "fold":
        if not getattr(ns, "prefill_slab", None):
            raise SystemExit("strata-tt-engine: --prefill-tail fold folds the tail into a padded slab: give --prefill-slab")
        if environ.get("QWEN38_SLAB_PAD") != "1":
            raise SystemExit("strata-tt-engine: --prefill-tail fold needs the padded slabs (QWEN38_SLAB_PAD=1 in the run-config's env)")
        if getattr(ns, "prefill_ple", "demo") not in ("slab", "every") and not getattr(ns, "tail_tap", False):
            # (tail_tap: slab_check ple's tap runs the demo's pass to compare ours on its copies; its own history is not used)
            raise SystemExit("strata-tt-engine: --prefill-tail fold needs --prefill-ple slab or every (our PLE commits the history at any row)")
        if getattr(ns, "decode", "demo") == "resident-mtp" and environ.get("QWEN38_MTP_SLAB_PASS") != "1":
            raise SystemExit("strata-tt-engine: --prefill-tail fold with MTP needs QWEN38_MTP_SLAB_PASS=1 (the slab's one-pass MTP rows)")
        want[SLAB_TAIL_ENV] = "fold"
    for key, value in want.items():
        have = environ.get(key)
        if have not in (None, "", value):
            raise SystemExit(f"strata-tt-engine: {key} would be {value!r}; the environment already holds {have!r}")
        environ[key] = value


def apply_slab_gr_env(environ, ns: argparse.Namespace, tt_metal: Path) -> None:
    """--prefill-gr slab: QWEN38_SLAB_GR names tt/slab/gr.py's HOOK (the demo's gr.py hook, tt/patches/p1-slab-gr), and
    STRATA_GR_PARTIALS its partials' sum (--gr-partials; refused against a contrary environment)."""
    _apply_slab_hook_env(environ, ns, tt_metal, flag="--prefill-gr", env=SLAB_GR_ENV, entry=SLAB_GR_ENTRY, demo_py=DEMO_GR_PY,
                         marker="def slab_gr_hook", patch="p1-slab-gr", what="the gated residual")
    partials = getattr(ns, "gr_partials", "gather")
    have = environ.get(GR_PARTIALS_ENV)
    if have not in (None, "", partials):
        raise SystemExit(f"strata-tt-engine: --gr-partials {partials} needs {GR_PARTIALS_ENV} unset or {partials}; the environment "
                         f"holds {have!r}")
    if partials != "gather":                                    # (gather is gr.py's default: a config without the switch sets nothing)
        environ[GR_PARTIALS_ENV] = partials


def run_score(ns: argparse.Namespace, backend, log) -> int:
    if ns.backend != "demo":
        print("strata-tt-engine: --score needs the demo backend (a session that can teacher-force)", file=sys.stderr)
        return 2
    if not ns.score_out:
        print("strata-tt-engine: --score needs --score-out", file=sys.stderr)
        return 2
    sys.path.insert(0, str(HERE.parent / "ref"))
    import ref_a
    import engine_score
    import strata_tsv
    items = ref_a.load_items(ns.score, ns.score_limit, ns.score_max_tokens)
    backend.start(log)
    try:
        segments = engine_score.score_items(backend.session, items, log)
    finally:
        backend.close()
    counts = strata_tsv.write(ns.score_out, segments)
    log(f"wrote {ns.score_out}: {counts}")
    return 0


def run_serve(ns: argparse.Namespace) -> int:
    import engine_protocol as protocol
    out = protocol.claim_stdout()                             # before anything that may print
    t0 = time.monotonic()

    def log(msg: str) -> None:
        print(f"[tt-engine {time.monotonic() - t0:8.1f}s] {msg}", file=sys.stderr, flush=True)

    if ns.backend in ("demo", "lab"):
        log(f"pinned to CPUs {pin_cpus(ns)}")
    if ns.backend == "demo":
        demo_environment(ns)
    if ns.backend == "lab":
        os.environ.setdefault("TT_Q38_PREFILL_AICLK", "0")  # tt-lab's prefill clock ceiling off (1,150 MHz on p300c otherwise): our clock
    backend = make_backend(ns)
    import engine_lifeline as lifeline
    deadline = lifeline.Deadline(float(os.environ.get("TT_ENGINE_TERM_GRACE_S", lifeline.DEFAULT_GRACE_S)), log)
    if not ns.score and os.environ.get("TT_ENGINE_LIFELINE", "1") != "0":
        # the server's lifeline kills the engine with SIGKILL when the server dies: replace it with SIGTERM (graceful: the mesh is closed) and bound the graceful end with a deadline
        lifeline.parent_death_signal()
        lifeline.watch_parent(deadline, log)
    if ns.score:
        return run_score(ns, backend, log)
    eng = protocol.Engine(backend, sys.stdin, protocol.LineWriter(out), log, deadline=deadline)
    return eng.serve()


def entry(argv: list[str]) -> int:
    ns, _unknown = build_parser().parse_known_args(argv)
    if getattr(ns, "resident_kcb_kb", 0) is None:  # (one N's default by decode: resident-mtp's 2-row streamer kernels need 48)
        ns.resident_kcb_kb = 48 if getattr(ns, "decode", "demo") == "resident-mtp" else 32
    if _unknown:
        print(f"strata-tt-engine: ignoring unknown arguments {_unknown}", file=sys.stderr)
    if ns.batch is not None and ns.batch > 1 and users_of(ns) != ns.batch:
        print(f"strata-tt-engine: --batch {ns.batch}: this engine runs {users_of(ns)} "
              f"{'request at a time (the demo backend)' if ns.backend == 'demo' else 'users at once'}", file=sys.stderr)
    if (ns.lab_prefix_ssd_mib or 0) > 0 and not (ns.lab_prefix_ram_mib or 0):
        print("strata-tt-engine: --lab-prefix-ssd-mib needs --lab-prefix-ram-mib", file=sys.stderr)
        return 2
    if ns.backend != "lab" and (ns.lab_prefix_ssd_mib is not None or ns.lab_prefix_ssd_dir is not None):
        print("strata-tt-engine: --lab-prefix-ssd-mib and --lab-prefix-ssd-dir need the lab backend", file=sys.stderr)
        return 2
    if ns.backend != "lab" and (ns.lab_prefix_ram_mib is not None or ns.lab_prefix_spill_min is not None):
        print("strata-tt-engine: --lab-prefix-ram-mib and --lab-prefix-spill-min need the lab backend", file=sys.stderr)
        return 2
    if (ns.lab_prefix_ram_mib or 0) < 0 or (ns.lab_prefix_spill_min or 0) < 0:
        print("strata-tt-engine: --lab-prefix-ram-mib and --lab-prefix-spill-min are >= 0", file=sys.stderr)
        return 2
    is_ds41 = bool(ns.lab_pack) or bool(ns.lab_model and (Path(ns.lab_model) / "ds41-bfp4e-bfp8d.ttq").is_file())
    if (ns.lab_prefix_ram_mib or 0) > 0 and not ns.lab_prefix_slots and not is_ds41:
        print("strata-tt-engine: --lab-prefix-ram-mib needs the prefix cache (--lab-prefix-slots -1 or 1..48)", file=sys.stderr)
        return 2
    if ns.backend != "lab" and (ns.lab_users is not None or ns.lab_prefix_slots is not None):
        print("strata-tt-engine: --lab-users and --lab-prefix-slots need the lab backend", file=sys.stderr)
        return 2
    if ns.lab_users is not None and not 1 <= ns.lab_users <= MAX_USERS:
        print(f"strata-tt-engine: --lab-users must be in 1..{MAX_USERS}, got {ns.lab_users}", file=sys.stderr)
        return 2
    if ns.lab_prefix_slots is not None and not (ns.lab_prefix_slots == -1 or 0 <= ns.lab_prefix_slots <= MAX_PREFIX_SLOTS):
        print(f"strata-tt-engine: --lab-prefix-slots is -1 (auto), 0 (off) or 1..{MAX_PREFIX_SLOTS}, got {ns.lab_prefix_slots}", file=sys.stderr)
        return 2
    if ns.backend == "demo":
        missing = [flag for flag, value in (("--hardware-profile", ns.hardware_profile), ("--checkpoint", ns.checkpoint)) if not value]
        if missing:
            print(f"strata-tt-engine: the demo backend needs {' and '.join(missing)}", file=sys.stderr)
            return 2
        try:
            H.get(ns.hardware_profile)
        except H.HostError as e:
            print(f"strata-tt-engine: {e}", file=sys.stderr)
            return 2
        if ns.decode in ("resident", "resident-idle", "resident-mtp"):
            bad = [why for why, cond in (("--mtp (resident-mtp opens the chain's MTP itself; resident runs without it)", ns.mtp is not None), ("--score (it teacher-forces on the demo)", bool(ns.score)),
                                          (f"--resident-kcb-kb outside 0..256 ({ns.resident_kcb_kb})", not 0 <= ns.resident_kcb_kb <= 256)) if cond]
            if bad:
                print(f"strata-tt-engine: --decode {ns.decode} does not take {', '.join(bad)}", file=sys.stderr)
                return 2
        if not runs_under(ns.python):
            return reexec_with(ns.python, list(argv))
    elif ns.decode != "demo":
        print(f"strata-tt-engine: --decode {ns.decode} needs the demo backend", file=sys.stderr)
        return 2
    if ns.backend == "lab":
        bad = [flag for flag, cond in (("--score", bool(ns.score)), ("--mtp (use --lab-mtp)", ns.mtp is not None)) if cond]
        if bad:
            print(f"strata-tt-engine: the lab backend does not take {', '.join(bad)}", file=sys.stderr)
            return 2
    if getattr(ns, "gr_partials", "gather") != "gather" and getattr(ns, "prefill_gr", "demo") != "slab":
        print(f"strata-tt-engine: --gr-partials {ns.gr_partials} needs --prefill-gr slab (it sums our gate's partials)", file=sys.stderr)
        return 2
    store = getattr(ns, "prefill_moe_store", 0) or 0
    if store < 0 or (store and getattr(ns, "prefill_moe", "demo") != "slab"):
        print(f"strata-tt-engine: --prefill-moe-store {store} is the slab MoE's store: a whole number of KB with --prefill-moe slab", file=sys.stderr)
        return 2
    why = expert_layout_refusal(ns)
    if why:
        print(f"strata-tt-engine: --expert-layout column {why}", file=sys.stderr)
        return 2
    return run_serve(ns)


def expert_layout_refusal(ns: argparse.Namespace) -> str | None:
    """Why the column-split layout cannot run with these options, or None. With it the demo's moe_compute must never run on the experts
    (it would read the column split as the packed layout): its decode, verifier and lane forms (below 32 rows) keep moe_compute, so the
    decode must be the resident's (resident or resident-mtp; resident-idle still decodes with the demo, --score teacher-forces on it),
    and every prefill form of 32 rows or more takes the column-split slab MoE (--prefill-moe slab)."""
    if getattr(ns, "expert_layout", "packed") != "column":
        return None
    bad = [why for why, cond in (("needs the demo backend", ns.backend != "demo"),
                                 (f"needs --decode resident or resident-mtp, not {ns.decode} (the demo's decode runs moe_compute on the experts)",
                                  ns.decode not in ("resident", "resident-mtp")),
                                 ("needs --prefill-moe slab (every prefill form takes the column-split slab MoE)",
                                  getattr(ns, "prefill_moe", "demo") != "slab"),
                                 ("does not take --score (it teacher-forces on the demo's decode)", bool(getattr(ns, "score", None)))) if cond]
    return "; ".join(bad) or None


if __name__ == "__main__":
    sys.exit(entry(sys.argv[1:]))
