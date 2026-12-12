#!/usr/bin/env python3
"""Write a Strata run-config (JSON) that starts our engine as the `exe` (ADR-015, ADR-017). Device-free, standard library only.

    python3 tt/serve/make_run_config.py --tokenizer DIR --out cfg.json [--profile tt-quietbox-2] [--checkpoint DIR] [--cache-root DIR] [--cpus 1-7,9-15] [--backend fake] [--port 8080]

`serve/server.py --engine strata --config cfg.json` then starts `[exe, "--serve", *args]` (docs/tt/protocol.md section 1). What the file fixes:
speculative decoding off (`drafting: off`, `mtp: false`), no `vision`, no `parallel` unless asked (the protocol notes list all three as wedges;
Q-L C1: `--parallel N` with the lab or fake backend writes `"parallel": N`, the server passes `--batch N` and the engine runs N users over the
multi/rid dialect, READY ... multi=N; `--lab-users N` and `--lab-prefix-slots S` pass the lab engine's own switches through), a long READY
deadline (the first start builds caches and compiles kernels: the demo reports 486 s with warm BF4 caches and cold JIT), a log file, and
`STRATA_ENGINE_NICE=0`: the server starts every engine at nice +5 on a host with built-in Radeon graphics (`serve/server.py:4186-4201`), which
would slow our host thread for nothing. The profile defaults to the one sysfs identifies (`tt/engine/host_profiles.py`).
Engine defaults written here (owner decisions of 2026-12-02): Strata's recommended pack as the weights when it is on disk (`--pack none`: the
original checkpoint) with its own start-up records, the engine's MTP with 4 drafts (`--mtp 0`: off; the server's own drafting stays off),
prefill slabs of 2,048 rows, and the packed-routing build of the pin when it is built (`--tt-metal pinned`: the pinned tree).
Added 2026-12-03 (P1; owner: serve at 131K or 262K like the RTX 5090 runs): 131,072 allocated context, and on the patched tree the demo's
prefill levers (slab sizes 2048/1024/512 and DEMO_LEVERS: tt/patches/p1-prefill-levers, docs/tt/evidence/p1-context-2026-12-03.json):
every lever keeps the greedy output identical on the speed streams; `--demo-levers off` and `--prefill-slab 2048` give the earlier setup.
`--decode resident` (P1 R6): the resident engine decodes after the demo's prefill (the engine's `--decode resident`); MTP is then off by default
and refused when asked for, and the patched tree is required. Since 2026-12-03 it is the default when the patched tree, a pack and the pack's
resident records (`pack-<tier>-resident-greedy-records.jsonl`, then required) are all there: output 118 / 107 / 95 tok/s at 1K / 4K / 32K
against 50-60 for the demo with MTP 4 (docs/tt/evidence/p1-r6-bringup-2026-12-03.json). Otherwise, or with `--decode demo` or an `--mtp N`
of its own, the demo decode with MTP 4 as before. Since 2026-12-03 (owner: serve with MTP on) the resident MTP decode (`--decode
resident-mtp`, K = 1, KCB 40) is the default where its own records (`pack-<tier>-resident-mtp-greedy-records.jsonl`) are there too: output
141 / 130 / 109 tok/s at 1K / 4K / 32K against 127 / 115 / 101 for the resident decode without MTP (prompt -4 to -6%).
`--prefill-moe slab` (P1 RP1, off by default): the engine's switch for tt-strata's slab MoE in every prefill slab (docs/tt/prefill-rp1-slab-moe.md
§18). It changes the prompt state (other summation order, LoFi with a compensation), so the replay uses the slab path's own records
(`pack-<tier>[-<decode>]-slabmoe-greedy-records.jsonl`, then required) when they exist, else the decode path's records, only reported.
`--prefill-qsa slab` (P1 RP3a, off by default): the same for tt-strata's union-tile QSA attention in every prefill slab
(docs/tt/prefill-rp3-qsa.md): its own records are `pack-<tier>[-<decode>][-slabmoe]-slabqsa-greedy-records.jsonl`.
`--fabric ring` (owner 2026-12-05: the ring in serving): the engine opens FABRIC_1D_RING with tt/serve/ring-1x4-2links.textproto, so the
demo's all-gathers and the resident's hubs use all four of T2's links (tt/engine/engine_fabric.py; needs the patched tree with
tt/patches/p1-fabric-ring built). Its own records are the path's records with `-ring` (`pack-<tier>[-<decode>][-slabmoe][-slabqsa]-ring-
greedy-records.jsonl`); without them the line path's, only reported. The default is the ring where its records exist on a tree built
with the patch, else the line (`--fabric line` writes no switch: the engine's default).
`--prefill-ple slab` (the PLE one pass, docs/tt/prefill-ple-onepass.md) and `--prefill-gr slab` (P1 RP2a-1, tt-strata's gated-residual
kernels, docs/tt/prefill-rp2-gr.md §4), each off by default: their records add `-slabple` / `-slabgr` before the fabric's `-ring`. Their
defaults are decided together, after the MoE's, the QSA's and the fabric's: the first of (both, PLE alone, GR alone) whose own records
exist, else neither. With either on, the replay takes the combination's own records (required) when made, else the ring's, the QSA's or
the MoE's path's, only reported. `--prefill-ple every` (only when given): the one pass on the 32- and 128-row chunk forms too (the demo
patch's 0002); its records add `-everyple` where slab's add `-slabple`, and the default takes every before slab where both have
records. `--gr-partials allreduce` (with --prefill-gr slab; docs/tt/prefill-rp2-gr.md §9): the gate's partials all-reduced; its records
add `-grar` after `-slabgr`, and the default takes it where its records exist.
`--expert-layout column` (the MoE balance, docs/tt/moe-balance-plan.md; off by default): the column-split expert layout. So far its prefill
side: every prefill form of 32 rows or more takes the column-split slab MoE (needs --prefill-moe slab, which it then defaults to, and the
resident decode, since the demo's own decode would run moe_compute on the experts). Its records add `-cs` last
(`pack-<tier>[-<decode>]...[-ring]-cs-greedy-records.jsonl`), required when made; without them every replay is only reported (the
packed path's records do not hold for it).
`--prefill-moe-store KB` (B'1, docs/tt/prefill-rp1-slab-moe.md §21): the slab MoE's L1 contribution store, KB a bank. It moves where
phase B writes and phase C reads the contributions, not their bytes or C's summation order, so the run-config keeps the records of the
rest of its combination. The default is STORE_KB_DEFAULT (§21.1: under the room at phase B's entry that decode2's l1edge measured) with
`--prefill-moe slab` on the packed layout (after its serving round: the records replay, the speed prompts' tokens identical, the 32K
prompt faster, the decode unchanged), else 0 (off; the column layout's bound is smaller and takes its own start-up check).
`--prefill-indexer slab` (P1 RP3b, docs/tt/prefill-rp3b-indexer.md): tt-strata's QSA block selection by query rows across the chips in
every prefill slab. It computes the demo's index rows bit for bit (slab_check indexer's verdict_bitequal, queue205), so the prompt state
does not change: the run-config keeps the records of the rest of its combination. The default where the tree has its demo hook
(tt/patches/p1-slab-indexer) and slabs are on (after its serving round: the records replay, the speed prompts' tokens identical, the
32K prompt faster, the decode unchanged), else demo. `--prefill-indexer blocks` (docs/tt/prefill-rp3-qsa.md §8): the
same selection in the demo's compact form (block ids, tt/patches/p1-slab-indexer 0002) for tt-strata's QSA kernel, without the
expansion; the same attention rows bit for bit, so the records too stay the rest of the combination's. It needs --prefill-qsa slab
(refused otherwise, as the engine refuses it). The default instead of slab wherever --prefill-qsa slab is on and the tree has 0002
(after its device round, queue216: verdict_blocks, the records 13/13, the speed prompts' tokens identical, the 32K prompt faster).
`--prefill-gdn slab` (P1 RP2b, docs/tt/prefill-rp2b-gdn.md): tt-strata's pre / post_norm programs around the demo's chunk kernel in every
prefill slab's GDN layers (tt/patches/p1-slab-gdn). They compute the chain's tensors bit for bit (slab_check gdn's verdict_ours_bitequal),
so the run-config keeps the records of the rest of its combination. The default where the tree has its demo hook and slabs are on
(after its serving round, queue226: the records replay, the speed prompts' tokens identical, prompt +6 / +9 / +10% at 1K / 4K / 32K,
the decode and the L1 report unchanged), else demo.
`--qsa-split on` (qsa.slab option 2, docs/tt/prefill-rp3-qsa.md §9; with --prefill-qsa slab): every layer's union chunks spread over the whole
grid. Not bit-equal: its records add `-qsasplit` after `-slabqsa`, required when made; the default where they exist, else off (without them
an explicit on only reports every replay).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tt" / "engine"))
sys.path.insert(0, str(REPO / "tt" / "tools"))
import engine_fabric  # noqa: E402
import host_profiles as H  # noqa: E402
import paths  # noqa: E402

DATA = paths.DATA


DEFAULT_PACK = DATA / "packs" / "ista-qwen3.8-flash-next-gsq-rco"     # ISTA-DASLab GSQ-RCO GGUF (docs/tt/weights.md)
# B'1's L1 contribution store, KB a bank (docs/tt/prefill-rp1-slab-moe.md §21.1: 24 pages, 22.9% under the room at phase B's entry that
# decode2's l1edge v4 measured on the serving config; the packed layout's: the column layout's bound is smaller)
STORE_KB_DEFAULT = 480
DEMO_QSA_REL = Path("models/demos/blackhole/qwen38_flash_next/ttnn/qsa.py")     # the demo file the selection hook lives in
DEMO_GDN_REL = Path("models/demos/blackhole/qwen38_flash_next/ttnn/gdn.py")     # the demo file the slab GDN hook lives in
PATCHED_TT_METAL = paths.TT_METAL.parent / "tt-metal-p1"                 # the pin + tt/patches/p1-packed-routing, built (PINS.md)
# the demo's opt-in prefill switches, all on the patched tree only (tt/patches/p1-prefill-levers): the padded last slab, the
# QSA slab score merge, the MTP layer's slab rows in one pass, the traced seed and hand-off, and QSA scoring of the reachable blocks only
DEMO_LEVERS = {"QWEN38_SLAB_PAD": "1", "QWEN38_FUSED": "qsa_slab_score_merge", "QWEN38_MTP_SLAB_PASS": "1",
               "QWEN38_PREFILL_HANDOFF_TRACE": "1", "QWEN38_QSA_BLOCK_BUCKETS": "1"}
SLAB_ROWS = (512, 1024, 1536, 2048)
# --decode resident-mtp: the fed 2-row main streamer needs >= 39 KB of extra kernel config (107,636 B of text); 40 also leaves the demo's
# 131K + levers warm pass room beside the MTP chain (smoke-mtp-kcb40, docs/tt/evidence/p1-r6-bringup-2026-12-03.json speed_table_s15_mtp)
RESIDENT_MTP_KCB_KB = 40                                       # the engine's (tt/engine/engine_main.py prefill_slab_arg)


def slab_arg(text: str) -> str | None:
    """`--prefill-slab`: '0' (off), one row count, or distinct comma-separated ones (the engine's form); returned as the engine's text."""
    try:
        sizes = [int(part) for part in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"slab row counts must be ints, got {text!r}") from None
    if sizes == [0]:
        return None
    if any(size not in SLAB_ROWS for size in sizes) or len(set(sizes)) != len(sizes):
        raise argparse.ArgumentTypeError(f"each slab is one of {SLAB_ROWS} and appears once (or 0 = off), got {text!r}")
    return ",".join(str(size) for size in sorted(sizes, reverse=True))


def patched_tree_default(tree: Path | None = None) -> Path | None:
    """The packed-routing build of the pin when it is on disk and built (its _ttnn.so exists); else None (the pinned tree)."""
    tree = tree or PATCHED_TT_METAL
    return tree if (tree / "ttnn" / "ttnn" / "_ttnn.so").exists() and (tree / "python_env").exists() else None


def gdn_hook_in(tree) -> bool:
    """The tree's demo has the slab GDN hook (tt/patches/p1-slab-gdn: ttnn/gdn.py slab_gdn_hook)."""
    if not tree:
        return False
    gdn = Path(tree) / DEMO_GDN_REL
    return gdn.is_file() and "def slab_gdn_hook" in gdn.read_text()


def indexer_hook_in(tree) -> bool:
    """The tree's demo has the slab selection hook (tt/patches/p1-slab-indexer: ttnn/qsa.py slab_indexer_hook)."""
    if not tree:
        return False
    qsa = Path(tree) / DEMO_QSA_REL
    return qsa.is_file() and "def slab_indexer_hook" in qsa.read_text()


def compact_in(tree) -> bool:
    """The tree's demo has the compact selection (tt/patches/p1-slab-indexer 0002: ttnn/qsa.py SlabSparseBlocks), which
    --prefill-indexer blocks needs (the engine refuses it otherwise)."""
    if not tree:
        return False
    qsa = Path(tree) / DEMO_QSA_REL
    return qsa.is_file() and "class SlabSparseBlocks" in qsa.read_text()


def pack_records_default(tier: str, data: Path | None = None, decode: str = "demo", prefill_moe: str = "demo",
                         prefill_qsa: str = "demo", fabric: str = "line", prefill_ple: str = "demo", prefill_gr: str = "demo",
                         expert_layout: str = "packed", gr_partials: str = "gather", qsa_split: str = "off", prefill_costs: str = "demo",
                         prefill_tail: str = "chunk", gdn_softplus: str = "demo") -> Path | None:
    """`<data>/ref/pack-<tier>-greedy-records.jsonl`, the pack's start-up replay records, if made (G5 for a pack); with the resident decode
    `pack-<tier>-resident-greedy-records.jsonl`, the resident path's own (tt/tools/pack_records.py with `--decode resident`); with resident-mtp
    (P1 R7, ADR-018: MTP-on has records of its own) `pack-<tier>-resident-mtp-greedy-records.jsonl`."""
    suffix = ({"resident": "-resident", "resident-mtp": "-resident-mtp"}.get(decode, "") + ("-slabmoe" if prefill_moe == "slab" else "")
              + ("-slabqsa" if prefill_qsa == "slab" else "") + ("-qsasplit" if qsa_split == "on" else "")
              + {"slab": "-slabple", "every": "-everyple"}.get(prefill_ple, "")
              + ("-slabgr" if prefill_gr == "slab" else "") + ("-grar" if gr_partials == "allreduce" else "")
              + ("-tsp" if gdn_softplus == "tree" else "")
              + ("-ring" if fabric == "ring" else "") + ("-costs" if prefill_costs == "measured" else "")
              + ("-tail" if prefill_tail == "fold" else "") + ("-cs" if expert_layout == "column" else ""))
    path = Path(data or DATA) / "ref" / f"pack-{tier.lower()}{suffix}-greedy-records.jsonl"
    return path if path.is_file() else None


LAB_READY_S = 1800          # cold load of 28.8 GB PLE + 75 GB .ttq read-ahead (~78 s in queue242; 1,800 s margin)
LAB_CONTEXT_MIN = 8192      # tt/lab/capi/strata_lab.cpp
LAB_CONTEXT_MAX = 262144
PARALLEL_MAX = 8            # the lab C API's user slots (tt/lab/capi/strata_lab.h opts.users); the server's PARALLEL_MAX too
LAB_PREFIX_SLOTS_MAX = 48   # its prefix cache's snapshot slots (opts.prefix_slots)


def lab_model_default(tier: str = "Q2_0", data: Path | None = None) -> Path | None:
    """`<data>/lab-weights/<tier>-*/` holding `model-bfp4e-bfp8d-mtp.ttq` (Q-L A1 converted pack), if present."""
    root = Path(data or DATA) / "lab-weights"
    if not root.is_dir():
        return None
    matches = sorted(p for p in root.glob(f"{tier.lower()}-*") if (p / "model-bfp4e-bfp8d-mtp.ttq").is_file())
    return matches[-1] if matches else None


def lab_records_default(tier: str = "Q2_0", data: Path | None = None, *, lab_mtp: int = 4,
                        lab_router_fmt: str = "bfp8", lab_shexp_fmt: str = "bfp4",
                        lab_decode_hifi2: bool = False) -> Path | None:
    """`<data>/ref/pack-<tier>-lab-<decode>[-bf16rtr][-bfp8sh][-hifi2]-greedy-records.jsonl`, if made (Q-L A3/A4)."""
    dec = f"bm-mtp{lab_mtp}" if lab_mtp > 0 else "t1"
    suffix = (f"-lab-{dec}"
              + ("-bf16rtr" if lab_router_fmt == "bf16" else "")
              + ("-bfp8sh" if lab_shexp_fmt == "bfp8" else "")
              + ("-hifi2" if lab_decode_hifi2 else ""))
    path = Path(data or DATA) / "ref" / f"pack-{tier.lower()}{suffix}-greedy-records.jsonl"
    return path if path.is_file() else None


def build(profile: str, tokenizer: str, checkpoint: str, cache_root: str, backend: str = "demo", port: int = 8080,
          allocated_context: int = 32768, log: str | None = None, ready_s: int | None = None, cpus: str | None = None,
          mtp: int | None = None, prefill_slab: int | str | None = 2048, prefill_event_rows: int | None = None, pack: str | None = None,
          pack_tier: str = "Q2_0", replay_gate: str | None = None, replay_records: str | None = None, tt_metal: str | None = None,
          demo_env: dict[str, str] | None = None, decode: str = "demo", resident_kcb_kb: int | None = None, prefill_moe: str = "demo",
          prefill_qsa: str = "demo", fabric: str = "line", prefill_ple: str = "demo", prefill_gr: str = "demo",
          expert_layout: str = "packed", gr_partials: str = "gather", prefill_indexer: str = "demo", qsa_split: str = "off",
          prefill_gdn: str = "demo", prefill_moe_store: int = 0, prefill_costs: str = "demo", prefill_tail: str = "chunk",
          gdn_softplus: str = "demo", *, lab_lib: str | None = None, lab_model: str | None = None, lab_mtp: int = 4,
          lab_router_fmt: str = "bfp8", lab_shexp_fmt: str = "bfp4", lab_decode_hifi2: bool = False, parallel: int | None = None,
          lab_users: int | None = None, lab_prefix_slots: int | None = None, lab_prefix_ram_mib: int | None = None,
          lab_prefix_spill_min: int | None = None, lab_prefix_ssd_mib: int | None = None,
          lab_prefix_ssd_dir: str | None = None, lab_prefill_segment: int | None = None,
          lab_interleave_rounds: int | None = None) -> dict:
    try:
        H.get(profile)                                        # the same table the engine resolves (tt/engine/host_profiles.py)
    except H.HostError as e:
        raise SystemExit(str(e)) from None
    args = ["--backend", backend]
    if cpus:
        H.parse_cpus(cpus)
        args += ["--cpus", cpus]
    if parallel is not None:                                  # Q-L C1: the server turns it into --batch N (serve/server.py parallel_args)
        if not 1 <= parallel <= PARALLEL_MAX:
            raise SystemExit(f"--parallel is 1..{PARALLEL_MAX} requests at once, got {parallel}")
        if parallel > 1 and backend == "demo":
            raise SystemExit("--parallel needs the lab or fake backend: the demo backend runs one request at a time")
    if backend != "lab" and (lab_users is not None or lab_prefix_slots is not None or lab_prefix_ram_mib is not None):
        raise SystemExit("--lab-users and --lab-prefix-slots need the lab backend")
    if backend == "demo":
        args += ["--hardware-profile", profile, "--checkpoint", checkpoint, "--cache-root", cache_root, "--allocated-context", str(allocated_context)]
        # the engine's own speculative decoding and prefill options (ADR-018): the server's `drafting`/`mtp` below stay off, they are Strata's
        # GPU-engine settings and the engine drafts internally; DONE carries the draft counts
        if pack:                                               # Strata's pack as the weights (tt/quant/pack_source.py); the checkpoint stays for MTP
            args += ["--pack", pack, "--pack-tier", pack_tier]
        if decode in ("resident", "resident-mtp"):
            if mtp is not None:
                raise SystemExit(f"--decode {decode} takes no --mtp (resident runs without MTP; resident-mtp opens the chain's MTP itself): give --mtp 0")
            args += ["--decode", decode]
        for flag, value in (("--mtp", mtp), ("--prefill-slab", prefill_slab), ("--prefill-event-rows", prefill_event_rows), ("--replay-gate", replay_gate),
                            ("--replay-records", replay_records),
                            ("--resident-kcb-kb", resident_kcb_kb if decode in ("resident", "resident-mtp") else None)):
            if value is not None:
                args += [flag, str(value)]
        if prefill_moe != "demo":
            if not prefill_slab:
                raise SystemExit("--prefill-moe slab replaces the MoE of prefill slabs: it needs --prefill-slab")
            args += ["--prefill-moe", prefill_moe]
        if prefill_moe_store:
            if prefill_moe != "slab" or prefill_moe_store < 0:
                raise SystemExit("--prefill-moe-store is the slab MoE's L1 store: a whole number of KB with --prefill-moe slab")
            args += ["--prefill-moe-store", str(prefill_moe_store)]
        if prefill_qsa != "demo":
            if not prefill_slab:
                raise SystemExit("--prefill-qsa slab replaces the QSA attention of prefill slabs: it needs --prefill-slab")
            args += ["--prefill-qsa", prefill_qsa]
        for flag, value, what in (("--prefill-ple", prefill_ple, "the PLE injection"), ("--prefill-gr", prefill_gr, "the gated residual"),
                                  ("--prefill-indexer", prefill_indexer, "the QSA block selection"),
                                  ("--prefill-gdn", prefill_gdn, "the GDN body")):
            if value != "demo":
                if not prefill_slab:
                    raise SystemExit(f"{flag} slab replaces {what} of prefill slabs: it needs --prefill-slab")
                args += [flag, value]
        if gdn_softplus != "demo":
            args += ["--gdn-softplus", gdn_softplus]
        if qsa_split == "on":
            if prefill_qsa != "slab":
                raise SystemExit("--qsa-split on spreads tt-strata's QSA kernel over the grid: it needs --prefill-qsa slab")
            args += ["--qsa-split", "on"]
        if prefill_indexer == "blocks" and prefill_qsa != "slab":
            raise SystemExit("--prefill-indexer blocks gives the selection as block ids for tt-strata's QSA kernel: it needs --prefill-qsa slab")
        if prefill_costs != "demo":
            args += ["--prefill-costs", prefill_costs]
        if prefill_tail != "chunk":
            if not prefill_slab:
                raise SystemExit("--prefill-tail fold folds the tail into a padded slab: it needs --prefill-slab")
            args += ["--prefill-tail", prefill_tail]
        if gr_partials != "gather":
            if prefill_gr != "slab":
                raise SystemExit("--gr-partials allreduce sums our gated residual's partials: it needs --prefill-gr slab")
            args += ["--gr-partials", gr_partials]
        if fabric not in engine_fabric.FABRICS:
            raise SystemExit(f"--fabric is one of {engine_fabric.FABRICS}, got {fabric!r}")
        if fabric != "line":                                   # (the line is the engine's default: a line config names no fabric)
            args += ["--fabric", fabric]
        if expert_layout != "packed":                          # (packed is the engine's default)
            if expert_layout != "column":
                raise SystemExit(f"--expert-layout is packed or column, got {expert_layout!r}")
            if decode not in ("resident", "resident-mtp"):
                raise SystemExit("--expert-layout column needs --decode resident or resident-mtp: the demo's decode runs moe_compute on the experts")
            if prefill_moe != "slab":
                raise SystemExit("--expert-layout column needs --prefill-moe slab: every prefill form takes the column-split slab MoE")
            args += ["--expert-layout", expert_layout]
    elif backend == "lab":
        if not LAB_CONTEXT_MIN <= allocated_context <= LAB_CONTEXT_MAX:
            raise SystemExit(f"--backend lab: context must be in {LAB_CONTEXT_MIN}..{LAB_CONTEXT_MAX}, got {allocated_context}")
        if not 0 <= lab_mtp <= 4:
            raise SystemExit(f"--backend lab: --lab-mtp must be in 0..4, got {lab_mtp}")
        if lab_router_fmt not in ("bfp8", "bf16"):
            raise SystemExit(f"--lab-router-fmt is bfp8 or bf16, got {lab_router_fmt!r}")
        if lab_shexp_fmt not in ("bfp4", "bfp8"):
            raise SystemExit(f"--lab-shexp-fmt is bfp4 or bfp8, got {lab_shexp_fmt!r}")
        if expert_layout != "packed":
            raise SystemExit("--expert-layout column needs the demo backend")
        if lab_lib:
            args += ["--lab-lib", lab_lib]
        if lab_model:
            args += ["--lab-model", lab_model]
        args += ["--context", str(allocated_context), "--lab-mtp", str(lab_mtp)]
        if lab_router_fmt != "bfp8":
            args += ["--lab-router-fmt", lab_router_fmt]
        if lab_shexp_fmt != "bfp4":
            args += ["--lab-shexp-fmt", lab_shexp_fmt]
        if lab_decode_hifi2:
            args += ["--lab-decode-hifi2"]
        if lab_users is not None:
            if not 1 <= lab_users <= PARALLEL_MAX:
                raise SystemExit(f"--lab-users is 1..{PARALLEL_MAX}, got {lab_users}")
            args += ["--lab-users", str(lab_users)]
        if lab_prefix_slots:
            if not (lab_prefix_slots == -1 or 1 <= lab_prefix_slots <= LAB_PREFIX_SLOTS_MAX):
                raise SystemExit(f"--lab-prefix-slots is -1 (auto), 0 (off) or 1..{LAB_PREFIX_SLOTS_MAX}, got {lab_prefix_slots}")
            args += ["--lab-prefix-slots", str(lab_prefix_slots)]
        if lab_prefix_ram_mib:                                # Q-L C2-1: the host-RAM tier under the prefix cache
            if not lab_prefix_slots:
                raise SystemExit("--lab-prefix-ram-mib needs --lab-prefix-slots -1 or 1..48")
            args += ["--lab-prefix-ram-mib", str(lab_prefix_ram_mib)]
            if lab_prefix_spill_min:
                args += ["--lab-prefix-spill-min", str(lab_prefix_spill_min)]
            if lab_prefix_ssd_mib:                            # Q-L C2-2: the SSD tier under the RAM tier
                args += ["--lab-prefix-ssd-mib", str(lab_prefix_ssd_mib)]
                if lab_prefix_ssd_dir:
                    args += ["--lab-prefix-ssd-dir", lab_prefix_ssd_dir]
        elif lab_prefix_ssd_mib:
            raise SystemExit("--lab-prefix-ssd-mib needs --lab-prefix-ram-mib")
        if lab_prefill_segment:                               # Q-L C3: interleave a long prompt's read with the others' decoding
            args += ["--lab-prefill-segment", str(lab_prefill_segment)]
            if lab_interleave_rounds:
                args += ["--lab-interleave-rounds", str(lab_interleave_rounds)]
        for flag, value in (("--replay-records", replay_records), ("--replay-gate", replay_gate)):
            if value is not None:
                args += [flag, str(value)]
    elif expert_layout != "packed":
        raise SystemExit("--expert-layout column needs the demo backend")
    env = ({"STRATA_ENGINE_NICE": "0", "TT_Q38_PREFILL_AICLK": "0"} if backend == "lab"
           else {"STRATA_ENGINE_NICE": "0", **({"STRATA_TT_METAL": tt_metal} if tt_metal else {}), **(demo_env or {})})
    cfg = {
        "engine": "strata",
        "exe": str(REPO / "tt" / "engine" / "strata-tt-engine"),
        "args": args,
        "cwd": str(DATA / "run-cwd"),
        "log": log or str(DATA / "logs" / ("engine-lab.log" if backend == "lab" else "engine-tt.log")),
        "tokenizer": tokenizer,
        "env": env,
        "model_name": "qwen3.8-flash-next",
        "arch": "qwen4exp",
        "drafting": "off",
        "mtp": False,
        "engine_ready_s": (LAB_READY_S if backend == "lab" else 3600) if ready_s is None else ready_s,
        "engine_silence_s": 300,
        "host": "127.0.0.1",
        "port": port,
    }
    if parallel is not None and parallel > 1:
        cfg["parallel"] = parallel
    return cfg


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--profile", help="the demo's hardware profile (default: the one sysfs identifies)")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--checkpoint", default=str(paths.CHECKPOINT))
    p.add_argument("--cache-root", default=str(paths.CACHE_ROOT))
    p.add_argument("--cpus", help="CPUs the engine pins itself to (default: the engine's, all but core 0)")
    p.add_argument("--backend", choices=("demo", "fake", "lab"), default="demo")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--allocated-context", "--context", dest="allocated_context", type=int, default=131072,
                   help="KV tokens allocated / max context; default 131,072 (owner 2026-12-03: like the RTX 5090 bar run); 262144 also runs")
    p.add_argument("--ready-s", type=int, default=None, help="engine_ready_s override (default: 1800 for lab, 3600 for demo/fake)")
    p.add_argument("--log")
    p.add_argument("--parallel", type=int, default=None, metavar="N",
                   help="Q-L C1: \"parallel\": N in the config (lab and fake backends): the server passes --batch N and the engine runs N "
                        "requests at once (READY ... multi=N); 1 or absent: one at a time")
    lab = p.add_argument_group("lab backend (--backend lab; Q-L A4)")
    lab.add_argument("--lab-lib", help="libstrata_lab.so path (omitted if unset: engine falls back to $STRATA_LAB_LIB / build default)")
    lab.add_argument("--lab-model", help="converted .ttq model directory (default: <data>/lab-weights/<tier>-*/ when present)")
    lab.add_argument("--lab-mtp", type=int, choices=range(0, 5), default=4, metavar="K", help="MTP drafts per round (0..4; default 4)")
    lab.add_argument("--lab-users", type=int, default=None, metavar="N",
                     help="Q-L C1: the engine's user slots, 1..8 (default: the server's --batch from --parallel, else 1); wins over --parallel")
    lab.add_argument("--lab-prefix-ram-mib", type=int, default=None, metavar="MIB",
                     help="Q-L C2-1: keep prefix entries the GDDR6 cache evicts in host RAM, up to MIB MiB")
    lab.add_argument("--lab-prefix-spill-min", type=int, default=None, metavar="TOKENS",
                     help="Q-L C2-1: shorter evicted entries are not kept (default 2048)")
    lab.add_argument("--lab-prefix-ssd-mib", type=int, default=None, metavar="MIB",
                     help="Q-L C2-2: entries the RAM tier lets go go to SSD files, up to MIB MiB")
    lab.add_argument("--lab-prefix-ssd-dir", default=None, metavar="DIR", help="Q-L C2-2: the SSD tier's directory")
    lab.add_argument("--lab-prefill-segment", type=int, default=None, metavar="TOKENS",
                     help="Q-L C3: read a long prompt in segments with decode rounds for the other users in between")
    lab.add_argument("--lab-interleave-rounds", type=int, default=None, metavar="R", help="Q-L C3: rounds between segments")
    lab.add_argument("--lab-prefix-slots", type=int, default=None, metavar="S",
                     help="Q-L C1: tt-lab's GDDR6 prefix cache: 0 off (the engine's default), -1 auto, 1..48 snapshot slots")
    lab.add_argument("--lab-router-fmt", choices=("bfp8", "bf16"), default=None,
                     help="MoE router format (default: auto-selected from checked A3 records, else bfp8)")
    lab.add_argument("--lab-shexp-fmt", choices=("bfp4", "bfp8"), default=None,
                     help="shared expert format (default: auto-selected from checked A3 records, else bfp4)")
    lab.add_argument("--lab-decode-hifi2", choices=("on", "off"), default=None,
                     help="dense BFP8 HiFi2 on batch_mtp and Track 1 decode (default: auto-selected from checked A3 records, else off)")
    p.add_argument("--mtp", type=int, choices=(0, 3, 4, 5), default=None,
                   help="the engine drafts with the MTP layer, K drafts per pass (ADR-018); default 4 (owner 2026-12-02, after G7 and the server end to end "
                        "passed with the Q2_0 pack), off with --decode resident; 0 = off")
    p.add_argument("--decode", choices=("demo", "resident", "resident-mtp"),
                   help="the engine's decode: the demo's own traces, or the resident engine after the demo's prefill (P1 R6; needs the patched tree); "
                        "default resident when the patched tree, a pack and the pack's resident records are there and no --mtp is given, else demo; "
                        "resident-mtp: the resident with MTP speculative decoding, K = 1 (P1 R7)")
    p.add_argument("--resident-kcb-kb", type=int, help="--decode resident: the resident's extra kernel config KB = the demo's worker L1 cut (engine default 32)")
    p.add_argument("--prefill-slab", type=slab_arg, default=argparse.SUPPRESS,
                   help="prefill slab rows (the demo's --prefill-slab), one or several comma-separated; default 2048,1024,512 on the patched tree, "
                        "2048 on the pinned tree; 0 = off")
    p.add_argument("--demo-levers", choices=("on", "off"), help="the demo's prefill switches (DEMO_LEVERS); default on with the patched tree, "
                                                                 "off with the pinned tree (it has none of them)")
    p.add_argument("--prefill-event-rows", type=int, help="prefill rows between host syncs (engine default 32; 0 = the demo's cadence)")
    p.add_argument("--prefill-moe", choices=("demo", "slab"), default=None,
                   help="the routed experts of the prefill slabs: the demo's or tt-strata's slab MoE (P1 RP1; needs the patched tree with "
                        "tt/patches/p1-slab-moe); with slab the replay records are the slab path's own when made, else reported only; "
                        "default slab where the slab path's own records exist for the decode in use (2026-12-04: G7 50/50, Ref A' 10 hard "
                        "misses against 11, prompt +23-33%), else demo")
    p.add_argument("--prefill-qsa", choices=("demo", "slab"), default=None,
                   help="the local QSA attention rows of the prefill slabs: the demo's sparse_sdpa or tt-strata's union-tile kernel (P1 RP3a; "
                        "needs the patched tree with tt/patches/p1-slab-qsa); with slab the replay records are the path's own when made, else "
                        "reported only; default slab where that path's own records exist, else demo")
    p.add_argument("--prefill-ple", choices=("demo", "slab", "every"), default=None,
                   help="the PLE layer's injection in the prefill slabs: the demo's 128-row passes or tt-strata's one pass (needs the patched "
                        "tree with tt/patches/p1-slab-ple); default slab where that path's own records exist (decided with --prefill-gr), "
                        "else demo")
    p.add_argument("--prefill-gr", choices=("demo", "slab"), default=None,
                   help="the gated residual of the prefill slabs: the demo's chain or tt-strata's kernels (P1 RP2a-1; needs the patched tree "
                        "with tt/patches/p1-slab-gr); with --prefill-ple, the defaults are the first of (both, PLE alone, GR alone) whose own "
                        "records exist, else demo")
    p.add_argument("--gr-partials", choices=("gather", "allreduce"), default=None,
                   help="--prefill-gr slab's partials' sum: gather or allreduce (-7 ms a slab, docs/tt/prefill-rp2-gr.md §9); default allreduce "
                        "where that combination's own records (-grar) exist, else gather")
    p.add_argument("--prefill-costs", choices=("demo", "measured"), default="demo",
                   help="the prefill plan's cost table (docs/tt/prefill-tail-fold.md; needs the patched tree with tt/patches/p1-prefill-tail): "
                        "it moves rows between forms, so its records add -costs (required when made, else every replay only reported); "
                        "default demo")
    p.add_argument("--prefill-tail", choices=("chunk", "fold"), default="chunk",
                   help="the prompt's last rows (fewer than 32): their own chunk, or folded into the plan's padded slab (the same tree "
                        "and record rule: -tail); default chunk")
    p.add_argument("--qsa-split", choices=("off", "on"), default=None,
                   help="--prefill-qsa slab's union chunks spread over the whole grid (qsa.slab option 2, docs/tt/prefill-rp3-qsa.md §9; not "
                        "bit-equal): its records add -qsasplit after -slabqsa; default on where that combination's own records exist, else off")
    p.add_argument("--prefill-moe-store", type=int, default=None, metavar="KB",
                   help="the slab MoE's L1 contribution store, KB a bank (B'1, docs/tt/prefill-rp1-slab-moe.md §21; bit-equal, so the records "
                        f"stay those of the rest of the combination); default {STORE_KB_DEFAULT} with --prefill-moe slab on the packed layout, "
                        "else 0 (off)")
    p.add_argument("--prefill-indexer", choices=("demo", "slab", "blocks"), default=None,
                   help="the QSA block selection of the prefill slabs: the demo's or tt-strata's by query rows across the chips (P1 RP3b; "
                        "needs the patched tree with tt/patches/p1-slab-indexer); the same index rows bit for bit, so the records stay "
                        "those of the rest of the combination. blocks: tt-strata's in the demo's compact form, block ids for tt-strata's QSA kernel "
                        "(needs --prefill-qsa slab). Default: blocks where the tree has the hook and its 0002, slabs are on and "
                        "--prefill-qsa is slab; else slab where the tree has the hook and slabs are on; else demo")
    p.add_argument("--prefill-gdn", choices=("demo", "slab"), default=None,
                   help="the GDN body of the prefill slabs between the projections: the demo's chain or tt-strata's pre / post_norm programs "
                        "around the demo's chunk kernel (P1 RP2b, docs/tt/prefill-rp2b-gdn.md; needs the patched tree with "
                        "tt/patches/p1-slab-gdn); the chain's bits, so the records stay those of the rest of the combination; default slab "
                        "where the tree has the hook and slabs are on, else demo")
    p.add_argument("--gdn-softplus", choices=("demo", "tree"), default="demo",
                   help="the demo's fused GDN programs' softplus: their local polynomial (demo) or the tree's softplus_tile as the chains "
                        "run it (tree; needs tt/patches/p1-gdn-softplus; docs/tt/prefill-rp2b-gdn.md §5). It moves the 32-row prefill "
                        "chunks' bits: its records add -tsp after -grar, required when made; explicit only, for the records round")
    p.add_argument("--fabric", choices=engine_fabric.FABRICS, default=None,
                   help="line: FABRIC_1D over three of the four links; ring: FABRIC_1D_RING over all four (tt/engine/engine_fabric.py; needs the "
                        "patched tree with tt/patches/p1-fabric-ring built); with ring the replay records are the ring path's own when made, else "
                        "the line path's, reported only; default ring where the ring path's own records exist, else line")
    p.add_argument("--expert-layout", choices=("packed", "column"), default="packed",
                   help="the routed experts' layout: packed (the demo's) or column (the MoE balance's column split; so far the prefill side: "
                        "needs the resident decode, sets --prefill-moe slab; its records are the path's with -cs, required when made, else "
                        "every replay only reported)")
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
    if ns.backend == "lab":
        if ns.mtp is not None:
            p.error("--backend lab uses --lab-mtp, not --mtp")
        for flag, bad in (("--decode", ns.decode is not None), ("--expert-layout column", ns.expert_layout != "packed"),
                          ("--prefill-moe", ns.prefill_moe is not None), ("--prefill-qsa", ns.prefill_qsa is not None),
                          ("--prefill-ple", ns.prefill_ple is not None), ("--prefill-gr", ns.prefill_gr is not None),
                          ("--prefill-indexer", ns.prefill_indexer is not None), ("--prefill-gdn", ns.prefill_gdn is not None),
                          ("--prefill-slab", hasattr(ns, "prefill_slab")), ("--prefill-event-rows", ns.prefill_event_rows is not None),
                          ("--prefill-moe-store", ns.prefill_moe_store is not None), ("--gr-partials", ns.gr_partials is not None),
                          ("--prefill-costs", ns.prefill_costs != "demo"), ("--prefill-tail", ns.prefill_tail != "chunk"),
                          ("--gdn-softplus", ns.gdn_softplus != "demo"), ("--tt-metal", ns.tt_metal is not None),
                          ("--fabric", ns.fabric is not None), ("--qsa-split", ns.qsa_split is not None),
                          ("--demo-levers", ns.demo_levers is not None), ("--resident-kcb-kb", ns.resident_kcb_kb is not None)):
            if bad:
                p.error(f"{flag} needs the demo backend")
        if ns.lab_model is None and ns.pack != "none":
            dm = lab_model_default(ns.pack_tier)
            ns.lab_model = str(dm) if dm is not None else None
        use_pack_records = ns.pack != "none" and ns.lab_model is not None
        rtr, shx = ns.lab_router_fmt, ns.lab_shexp_fmt
        hifi2 = None if ns.lab_decode_hifi2 is None else (ns.lab_decode_hifi2 == "on")
        if use_pack_records and ns.replay_records is None and (rtr is None or shx is None or hifi2 is None):
            for c_rtr, c_shx, c_hi in (("bf16", "bfp8", True), ("bf16", "bfp8", False), ("bfp8", "bfp4", False)):
                if (rtr is not None and rtr != c_rtr) or (shx is not None and shx != c_shx) or (hifi2 is not None and hifi2 != c_hi):
                    continue
                if lab_records_default(ns.pack_tier, lab_mtp=ns.lab_mtp, lab_router_fmt=c_rtr, lab_shexp_fmt=c_shx,
                                       lab_decode_hifi2=c_hi) is not None:
                    rtr, shx, hifi2 = c_rtr, c_shx, c_hi
                    break
        rtr = rtr or "bfp8"
        shx = shx or "bfp4"
        hifi2 = bool(hifi2)
        if ns.replay_records == "none":
            ns.replay_records = None
        elif ns.replay_records is None:
            if use_pack_records:
                own = lab_records_default(ns.pack_tier, lab_mtp=ns.lab_mtp, lab_router_fmt=rtr, lab_shexp_fmt=shx, lab_decode_hifi2=hifi2)
                if own is not None:
                    ns.replay_records, ns.replay_gate = str(own), ns.replay_gate or "require"
        else:
            ns.replay_gate = ns.replay_gate or "require"
        profile = ns.profile or H.detect().name
        absolute = lambda s: str(Path(s).expanduser().resolve())  # noqa: E731
        cfg = build(profile, absolute(ns.tokenizer), "", "", "lab", ns.port, ns.allocated_context,
                    absolute(ns.log) if ns.log else None, ready_s=ns.ready_s, cpus=ns.cpus,
                    replay_gate=ns.replay_gate, replay_records=absolute(ns.replay_records) if ns.replay_records else None,
                    lab_lib=absolute(ns.lab_lib) if ns.lab_lib else None,
                    lab_model=absolute(ns.lab_model) if ns.lab_model else None, lab_mtp=ns.lab_mtp,
                    lab_router_fmt=rtr, lab_shexp_fmt=shx, lab_decode_hifi2=hifi2, parallel=ns.parallel, lab_users=ns.lab_users,
                    lab_prefix_slots=ns.lab_prefix_slots, lab_prefix_ram_mib=ns.lab_prefix_ram_mib,
                    lab_prefix_spill_min=ns.lab_prefix_spill_min, lab_prefix_ssd_mib=ns.lab_prefix_ssd_mib,
                    lab_prefix_ssd_dir=ns.lab_prefix_ssd_dir, lab_prefill_segment=ns.lab_prefill_segment,
                    lab_interleave_rounds=ns.lab_interleave_rounds)
        for d in (Path(cfg["cwd"]), Path(cfg["log"]).parent):
            d.mkdir(parents=True, exist_ok=True)
        Path(ns.out).write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"wrote {ns.out}")
        return 0
    given_records, given_gate = ns.replay_records, ns.replay_gate
    if ns.lab_users is not None or ns.lab_prefix_slots is not None:
        p.error("--lab-users and --lab-prefix-slots need --backend lab")
    if ns.parallel is not None and ns.parallel > 1 and ns.backend == "demo":
        p.error("--parallel needs the lab or fake backend: the demo backend runs one request at a time")
    if ns.pack == "none":
        ns.pack = None
    if ns.tt_metal is None:
        tree = patched_tree_default()
        ns.tt_metal = str(tree) if tree else None
    elif ns.tt_metal == "pinned":
        ns.tt_metal = None
    if ns.decode is None:                     # the resident decode where it has been checked with its own records; an --mtp N asks for the demo's
        base = bool(ns.tt_metal and ns.pack)
        mtp_checked = base and pack_records_default(ns.pack_tier, decode="resident-mtp") is not None
        checked = base and pack_records_default(ns.pack_tier, decode="resident") is not None
        if mtp_checked and ns.mtp is None:    # owner 2026-12-03: serve with MTP on (the resident MTP decode, K = 1) once its records exist
            ns.decode = "resident-mtp"
        else:
            ns.decode = "resident" if ns.resident_kcb_kb is not None or (checked and ns.mtp is None) else "demo"
    if ns.decode == "resident-mtp" and ns.resident_kcb_kb is None:
        ns.resident_kcb_kb = RESIDENT_MTP_KCB_KB
    if ns.expert_layout == "column":
        if ns.prefill_moe not in (None, "slab"):
            p.error("--expert-layout column needs --prefill-moe slab: every prefill form takes the column-split slab MoE")
        ns.prefill_moe = "slab"
    if ns.prefill_moe is None:                # the slab MoE where it has been checked with its own records (the lead, 2026-12-04, delegated by the owner)
        slab_checked = bool(ns.tt_metal and ns.pack) and pack_records_default(ns.pack_tier, decode=ns.decode, prefill_moe="slab") is not None
        ns.prefill_moe = "slab" if slab_checked and not ns.replay_records else "demo"
    if ns.prefill_qsa is None:                # the union-tile QSA where it has been checked with its own records
        qsa_checked = bool(ns.tt_metal and ns.pack) and pack_records_default(ns.pack_tier, decode=ns.decode, prefill_moe=ns.prefill_moe,
                                                                            prefill_qsa="slab") is not None
        ns.prefill_qsa = "slab" if qsa_checked and not ns.replay_records else "demo"
    if ns.fabric is None:                     # the ring where it has been checked with its own records (owner 2026-12-05: the ring in serving)
        ring_checked = (bool(ns.tt_metal and ns.pack) and engine_fabric.ring_built(Path(ns.tt_metal)) is None
                        and pack_records_default(ns.pack_tier, decode=ns.decode, prefill_moe=ns.prefill_moe, prefill_qsa=ns.prefill_qsa,
                                                 fabric="ring") is not None)
        ns.fabric = "ring" if ring_checked and not ns.replay_records else "line"
    if ns.prefill_ple is None or ns.prefill_gr is None or ns.gr_partials is None:
        # PLE and GR together: the first combination with its own records, the PLE on every form before slabs only, the GR's partials
        # all-reduced before gathered, then (both, PLE alone, GR alone)
        pick = None
        if ns.tt_metal and ns.pack and not ns.replay_records:
            for ple in ([ns.prefill_ple] if ns.prefill_ple else ["every", "slab", "demo"]):
                for gr in ([ns.prefill_gr] if ns.prefill_gr else ["slab", "demo"]):
                    for partials in ([ns.gr_partials] if ns.gr_partials else ["allreduce", "gather"]) if gr == "slab" else ["gather"]:
                        if (ple, gr) != ("demo", "demo") and pick is None and pack_records_default(
                                ns.pack_tier, decode=ns.decode, prefill_moe=ns.prefill_moe, prefill_qsa=ns.prefill_qsa, fabric=ns.fabric,
                                prefill_ple=ple, prefill_gr=gr, gr_partials=partials) is not None:
                            pick = (ple, gr, partials)
        ns.prefill_ple = ns.prefill_ple or (pick[0] if pick else "demo")
        ns.prefill_gr = ns.prefill_gr or (pick[1] if pick else "demo")
        ns.gr_partials = ns.gr_partials or (pick[2] if pick and pick[1] == ns.prefill_gr else "gather")
    if ns.prefill_moe_store is None:          # bit-equal: the default wherever the packed slab MoE runs, no records of its own
        ns.prefill_moe_store = STORE_KB_DEFAULT if ns.prefill_moe == "slab" and ns.expert_layout == "packed" else 0
    if ns.prefill_indexer is None:            # bit-equal to the demo's selection: the default wherever it can run, no records of its own
        slabs_on = getattr(ns, "prefill_slab", "default") is not None
        hooked = slabs_on and indexer_hook_in(ns.tt_metal)
        # with our QSA kernel and the tree's compact form the selection reaches it as block ids (queue216: bit-equal, the same records)
        blocks = hooked and ns.prefill_qsa == "slab" and compact_in(ns.tt_metal)
        ns.prefill_indexer = "blocks" if blocks else "slab" if hooked else "demo"
    if ns.prefill_gdn is None:                # bit-equal to the demo's chain: the default wherever it can run, no records of its own
        slabs_on = getattr(ns, "prefill_slab", "default") is not None
        ns.prefill_gdn = "slab" if slabs_on and gdn_hook_in(ns.tt_metal) else "demo"
    if ns.qsa_split is None:                  # the split where the whole combination has records of its own (not bit-equal)
        ns.qsa_split = "on" if (ns.prefill_qsa == "slab" and ns.tt_metal and ns.pack and not ns.replay_records and pack_records_default(
            ns.pack_tier, decode=ns.decode, prefill_moe=ns.prefill_moe, prefill_qsa="slab", fabric=ns.fabric, prefill_ple=ns.prefill_ple,
            prefill_gr=ns.prefill_gr, gr_partials=ns.gr_partials, qsa_split="on") is not None) else "off"
    if ns.qsa_split == "on":
        if ns.prefill_qsa != "slab":
            p.error("--qsa-split on spreads tt-strata's QSA kernel over the grid: it needs --prefill-qsa slab")
        if ns.pack and not ns.replay_records:                    # its own records, required; else every replay only reported
            own = pack_records_default(ns.pack_tier, decode=ns.decode, prefill_moe=ns.prefill_moe, prefill_qsa="slab", fabric=ns.fabric,
                                       prefill_ple=ns.prefill_ple, prefill_gr=ns.prefill_gr, gr_partials=ns.gr_partials, qsa_split="on")
            if own is not None:
                ns.replay_records, ns.replay_gate = str(own), ns.replay_gate or "require"
            else:
                ns.replay_gate = ns.replay_gate or "report"
    if ns.gdn_softplus == "tree" and not ns.tt_metal:          # (its records: the plan's block below, -tsp)
        p.error("--gdn-softplus tree needs the patched tree (the demo switch of tt/patches/p1-gdn-softplus)")
    for flag, value, patch in (("--prefill-ple", ns.prefill_ple, "p1-slab-ple"), ("--prefill-gr", ns.prefill_gr, "p1-slab-gr"),
                               ("--prefill-indexer", ns.prefill_indexer, "p1-slab-indexer"),
                               ("--prefill-gdn", ns.prefill_gdn, "p1-slab-gdn")):
        if value != "demo" and not ns.tt_metal:
            p.error(f"{flag} slab needs the patched tree (the demo hook of tt/patches/{patch})")
    if ns.gr_partials != "gather" and ns.prefill_gr != "slab":
        p.error("--gr-partials allreduce sums our gated residual's partials: it needs --prefill-gr slab")
    if (ns.prefill_ple, ns.prefill_gr) != ("demo", "demo") and ns.pack and not ns.replay_records:
        own = pack_records_default(ns.pack_tier, decode=ns.decode, prefill_moe=ns.prefill_moe, prefill_qsa=ns.prefill_qsa, fabric=ns.fabric,
                                   prefill_ple=ns.prefill_ple, prefill_gr=ns.prefill_gr, gr_partials=ns.gr_partials)
        if own is not None:                                       # the combination's own records, required
            ns.replay_records, ns.replay_gate = str(own), ns.replay_gate or "require"
        else:                                                     # else the ring's / the QSA's / the MoE's path's (below), only reported
            ns.replay_gate = ns.replay_gate or "report"
    if ns.fabric == "ring":
        why = engine_fabric.ring_built(Path(ns.tt_metal)) if ns.tt_metal else "the pinned tree"
        if why:
            p.error(f"--fabric ring needs the patched tree with tt/patches/p1-fabric-ring built: {why}")
        if ns.pack and not ns.replay_records:                    # the ring path's own records, else the line path's (below), only reported
            own = pack_records_default(ns.pack_tier, decode=ns.decode, prefill_moe=ns.prefill_moe, prefill_qsa=ns.prefill_qsa, fabric="ring")
            if own is not None:
                ns.replay_records, ns.replay_gate = str(own), ns.replay_gate or "require"
            else:
                ns.replay_gate = ns.replay_gate or "report"
    if ns.prefill_qsa == "slab":
        if not ns.tt_metal:
            p.error("--prefill-qsa slab needs the patched tree (the demo hook of tt/patches/p1-slab-qsa)")
        if ns.pack and not ns.replay_records:                    # the path's own records, else the next path's (below), only reported
            own = pack_records_default(ns.pack_tier, decode=ns.decode, prefill_moe=ns.prefill_moe, prefill_qsa="slab")
            if own is not None:
                ns.replay_records, ns.replay_gate = str(own), ns.replay_gate or "require"
            else:
                ns.replay_gate = ns.replay_gate or "report"
    if ns.prefill_moe == "slab":
        if not ns.tt_metal:
            p.error("--prefill-moe slab needs the patched tree (the demo hook of tt/patches/p1-slab-moe)")
        if ns.pack and not ns.replay_records:                    # the slab path's own records, else the decode path's, only reported
            own = pack_records_default(ns.pack_tier, decode=ns.decode, prefill_moe="slab")
            if own is not None:
                ns.replay_records, ns.replay_gate = str(own), ns.replay_gate or "require"
            else:
                ns.replay_gate = ns.replay_gate or "report"
    if ns.pack and not ns.replay_records:                        # a pack's own start-up records when they exist (tt/tools/pack_records.py)
        resident = pack_records_default(ns.pack_tier, decode=ns.decode) if ns.decode in ("resident", "resident-mtp") else None
        if resident is not None:                                  # the resident path's records: G5 requires them (determinism + quality)
            ns.replay_records = str(resident)
            ns.replay_gate = ns.replay_gate or "require"
        else:                                                     # the demo path's: with the resident decode only reported (engine default)
            own = pack_records_default(ns.pack_tier)
            if own is not None:
                ns.replay_records = str(own)
    if ns.expert_layout == "column" and ns.pack and not given_records:   # the column path's own records, required; else all reported
        own = pack_records_default(ns.pack_tier, decode=ns.decode, prefill_moe=ns.prefill_moe, prefill_qsa=ns.prefill_qsa, fabric=ns.fabric,
                                   prefill_ple=ns.prefill_ple, prefill_gr=ns.prefill_gr, gr_partials=ns.gr_partials, expert_layout="column")
        if own is not None:
            ns.replay_records, ns.replay_gate = str(own), given_gate or "require"
        else:
            ns.replay_gate = given_gate or "report"
    if (ns.prefill_costs, ns.prefill_tail, ns.gdn_softplus) != ("demo", "chunk", "demo"):
        if (ns.prefill_costs, ns.prefill_tail) != ("demo", "chunk") and not ns.tt_metal:
            p.error("--prefill-costs / --prefill-tail need the patched tree (tt/patches/p1-prefill-tail)")
        if ns.pack and not given_records:         # the plan or the softplus moves the bits: the combination's own records, required; else
            own = pack_records_default(ns.pack_tier, decode=ns.decode, prefill_moe=ns.prefill_moe, prefill_qsa=ns.prefill_qsa, fabric=ns.fabric,
                                       prefill_ple=ns.prefill_ple, prefill_gr=ns.prefill_gr, gr_partials=ns.gr_partials,   # all reported
                                       expert_layout=ns.expert_layout, qsa_split=ns.qsa_split, prefill_costs=ns.prefill_costs,
                                       prefill_tail=ns.prefill_tail, gdn_softplus=ns.gdn_softplus)
            if own is not None:
                ns.replay_records, ns.replay_gate = str(own), given_gate or "require"
            else:
                ns.replay_gate = given_gate or "report"
    resident_decode = ns.decode in ("resident", "resident-mtp")
    if ns.expert_layout == "column" and not resident_decode:
        p.error(f"--expert-layout column needs --decode resident or resident-mtp, not {ns.decode}: the demo's decode runs moe_compute on the "
                "experts")
    if ns.mtp is None:
        ns.mtp = 0 if resident_decode else 4
    if resident_decode and ns.mtp:
        p.error(f"--decode {ns.decode} takes no --mtp (resident runs without MTP; resident-mtp opens the chain's MTP itself)")
    if resident_decode and not ns.tt_metal:
        p.error(f"--decode {ns.decode} needs the patched tree (prefill_external and the worker L1 switch: tt/patches/p1-prefill-levers)")
    if not resident_decode and ns.resident_kcb_kb is not None:
        p.error("--resident-kcb-kb goes with --decode resident or resident-mtp")
    if ns.demo_levers == "on" and not ns.tt_metal:
        p.error("--demo-levers on needs the patched tree (tt/patches/p1-prefill-levers); the pinned tree has none of them")
    levers = ns.demo_levers == "on" or (ns.demo_levers is None and ns.tt_metal is not None)
    if not hasattr(ns, "prefill_slab"):                          # not given: the tree's best (several slab forms need the patched tree)
        ns.prefill_slab = "2048,1024,512" if ns.tt_metal else "2048"
    profile = ns.profile or H.detect().name
    # absolute paths: the server opens `tokenizer` relative to its own cwd (serve/server.py:10182-10188), the engine runs in `cwd`
    absolute = lambda s: str(Path(s).expanduser().resolve())  # noqa: E731
    cfg = build(profile, absolute(ns.tokenizer), absolute(ns.checkpoint), absolute(ns.cache_root), ns.backend, ns.port, ns.allocated_context,
                absolute(ns.log) if ns.log else None, ready_s=ns.ready_s, cpus=ns.cpus, mtp=ns.mtp or None, prefill_slab=ns.prefill_slab, prefill_event_rows=ns.prefill_event_rows,
                pack=absolute(ns.pack) if ns.pack else None, pack_tier=ns.pack_tier, replay_gate=ns.replay_gate,
                replay_records=absolute(ns.replay_records) if ns.replay_records else None, tt_metal=absolute(ns.tt_metal) if ns.tt_metal else None,
                demo_env=dict(DEMO_LEVERS) if levers else None, decode=ns.decode, resident_kcb_kb=ns.resident_kcb_kb, prefill_moe=ns.prefill_moe,
                prefill_qsa=ns.prefill_qsa, fabric=ns.fabric, prefill_ple=ns.prefill_ple, prefill_gr=ns.prefill_gr,
                expert_layout=ns.expert_layout, gr_partials=ns.gr_partials, prefill_indexer=ns.prefill_indexer, qsa_split=ns.qsa_split,
                prefill_gdn=ns.prefill_gdn, prefill_moe_store=ns.prefill_moe_store, prefill_costs=ns.prefill_costs,
                prefill_tail=ns.prefill_tail, gdn_softplus=ns.gdn_softplus, parallel=ns.parallel)
    for d in (Path(cfg["cwd"]), Path(cfg["log"]).parent):  # the server starts the engine in cwd (serve/server.py:1212): it must exist
        d.mkdir(parents=True, exist_ok=True)
    Path(ns.out).write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"wrote {ns.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
