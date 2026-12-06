#!/usr/bin/env python3
"""Device checks of the slab MoE (P1 RP1, docs/tt/prefill-rp1-slab-moe.md §7 and §11; tt/slab/moe.py and tt/slab/kernels/).

    slab_check.py synthetic --out OUT.json [--experts 16] [--rows 2048] [--hot 600] [--reps 10] [--fidelity LoFi] [--dispatch device]
                            [--knobs k=v:k=v] [--variants ...] [-- ENGINE OPTIONS]
    slab_check.py moe       --out OUT.json [--layer 24] [--prompt-name code-review-4000-r0] [--reps 10] [--no-oracle] [--dispatch device]
                            [-- ENGINE OPTIONS]
    slab_check.py qsa       --out OUT.json [--tap-only] [--qsa-layer 23|mtp] [--prompt-name code-review-32000-r0] [--p0-tokens 2560]
                            [--qsa-qh 6] [--qsa-skt 4] [--qsa-also 3:4,6:2] [--qsa-blocks] [--qsa-split] [-- ENGINE OPTIONS]
    slab_check.py qsa-synthetic --out OUT.json [--qsa-qh 6] [--qsa-skt 4] [--qsa-also ...] [--qsa-far 12288] [-- ENGINE OPTIONS]
    slab_check.py gr        --out OUT.json [--gr-layers 0,23,47] [--gr-ours] [--gr-programs] [--gr-variant K=V,...] [--prompt-name code-review-32000-r0] [--p0-tokens 2560] [-- ENGINE OPTIONS]
    slab_check.py ple       --out OUT.json [--prompt-name code-review-32000-r0] [--p0-tokens 2560] [--reps 10] [--ple-chunks] [-- ENGINE OPTIONS]
    slab_check.py cs-g2     --out OUT.json [--rows 2048] [--hot 600] [--reps 10] [--no-cs-variants] [--store-kb K] [-- ENGINE OPTIONS]
                            (tt/tools/slab_check_cs.py)
    slab_check.py moe-cs    --out OUT.json [--cs-layers 0,mtp] [--cs-root DIR] [--cs-oracle-tokens 32] [--reps 10] [-- ENGINE OPTIONS]
    slab_check.py gdn       --out OUT.json [--gdn-layers 0,22,46] [--gdn-fused] [--prompt-name code-review-32000-r0] [--p0-tokens 2560] [--reps 10] [-- ENGINE OPTIONS]   (tt/tools/slab_check_gdn.py)

Run with the demo's python, on cores 1-7 and 9-15, with nothing else on the chips (one device process at a time), under
tt/tools/thermal_log.py. ENGINE OPTIONS are the serving run-config's args: the mesh (and for `moe` the whole engine) opens as the engine
opens it. Hang safety: the first run goes phase by phase, each synchronized under a host watchdog (STEP_BUDGET_S, JIT compiles included),
and so does every timing trace; a step past its budget is named in the log and the process exits with HANG_EXIT (4), before the
script's KILL timeout. The kernels themselves have no bounded waits (the circular-buffer waits of tt-metal's kernel API block).

The tables and lists (--dispatch): built on the device from the routing by phase D (kernels/moe_dispatch.cpp) and compared word for word
with the host builder's (`dispatch` in the report; if they differ the phases do not run, the report says so), or uploaded from the host
(`host`). With the device dispatch, the timing has D in it.

The knobs (moe.py: role_rot, probe, rd_mode, rd_pkt, wr_noc2, c_rd2, c_wr2): --knobs k=v:k=v sets them for the run (the first run, the
checks, the timing); the variants start from them. A variant of C's knobs is timed in phase C too. Each variant's first run is named in
the log before it starts, so a hang in it is named.

Program-cache misses (MissGuard): the serving engine forbids them once its warm pass is done. slab_check allows them while it compiles and
warms its own programs, and runs every timed trace in the forbidden state, as the engine runs its traces.

Accuracy, per chip (§11): the partial against
- the model: tt/slab/moe_work.mirror with the device's arithmetic (LoFi's SrcB truncation, the score compensation, bf16 scratch): the
  kernels compute what we think (verdict_model);
- the float32 oracle on the device's own BF4 values: ours, and in `moe` the demo's partial too (the demo's moe_compute runs LoFi with a
  bf16 DEST). The recommended gate is verdict_accuracy: ours no further from the oracle than the demo's, and PCC(ours, demo) >= 0.999 (a
  wrong row or expert falls far below). verdict_vs_demo is the plan's literal "PCC >= 0.9999, rel <= 1e-2 against the demo", reported.

Timing: the whole layer and each phase, traced (`reps` calls in one trace, the second blocking replay timed); then, unless --variants is
empty, phases A and B again with the role rotation off (rot0), without math (nomath: the data movement alone), without DRAM reads
(noreads: the compute alone) and without both (floor), so a phase's bound is measured, not guessed; the achieved GB/s per phase; and the
schedule rebuilt with the measured compute rates (calibrated: its partial equals the default schedule's bit for bit, and its time).

**synthetic** (no model weights; a minute): the mesh as the engine opens it (the demo's open_partition_b_mesh, as tt/tools/prefill_probe.py),
random experts for `--experts` local experts per chip packed by the demo's own packer (bf4.py ring_shard_maps; moe_compute_utils
prepare_w0_w1/w2_tensor_for_moe_compute) and placed with the demo's memory config (ttnn.experimental.get_weight_mem_configs,
moe_compute_nanobind.cpp:392-405; ShardTensor2dMesh dims (None, 2), bf4.py:1378-1386), a random 2048-row routing over them with one hot
expert of `--hot` rows (row blocks in both phases). Isolates the kernels from the model; timing here is informative only.

**moe** (the RP1 check): the engine opened in this process with the demo hook patch (tt/patches/p1-slab-moe/) set to the tap
(QWEN38_SLAB_MOE=slab.moe_tap:routed_partial, SLAB_TAP_LAYER=L), one request of the prompt (1 token), so the tap holds the last 2048-row slab's
layer-L x, routing and the demo's own partial; the layer's packed experts are the demo's tensors in place (checked against the BF4 owner,
tt/engine/engine_resident.py routed_pairs). Then, eagerly on the idle engine: the demo's stream again on the tapped inputs (bit-equal), the
slab MoE on those inputs with the accuracy above (unless --no-oracle: only against the demo), the score compensation's effect (the partial
again without it, against the oracle), the timing above with the demo's stream (`_routed_partial_stream`) next to ours, against 1.3 ms;
then each `--also-mt-a` (phase A's x row block; 4 needs about 1.32 MB of circular buffers, the margin at KCB 40).

**qsa** (P1 RP3a, docs/tt/prefill-rp3-qsa.md): the engine opened with the demo's QSA hook (tt/patches/p1-slab-qsa) set to the tap
(QWEN38_SLAB_QSA=slab.qsa_tap:attention_rows, SLAB_TAP_QSA_LAYER=L), so the prefill is the demo's; two requests (a 2,560-token cut, whose
2048-row slab starts at 0, and --prompt-name, whose last 2048-row slab is the far one), each followed by the tap's read (about 30 MB a
chip, and the cache rows [0, P + rows) through a slice freed at once) and the CPU analysis: the sparse index contract, the union sizes of
8 / 16 / 32 / 64 / 128-row query tiles, the demo's attention rows against the float64 oracle per chip. The engine's start and every
request run under the watchdog (START_BUDGET_S, STEP_BUDGET_S). Without --tap-only, our union-tile kernel (tt/slab/qsa.py, RP3a (b))
on the same tapped inputs: twice (bit-equal), per chip against the oracle and the demo's rows (qsa_verdicts: RP1's rule), timed in a trace
next to the demo's op; each --qsa-also shape (heads per work item : key tiles per chunk) checked and timed the same way. --qsa-blocks:
also the main shape's blocks select (docs/tt/prefill-rp3-qsa.md §8) on each row's block ids taken from the tapped rows and the slab's
position: the tapped rows must be those ids' expansion (indexer_stats.closed_form), its rows bit for bit the index rows' (and repeat), and
both timed (verdict_blocks). With the served config's --prefill-indexer blocks the tap needs index rows: tap_engine runs `slab` instead.
--qsa-split: also the split (tt/slab/qsa_split.py, docs/tt/prefill-rp3-qsa.md §9; not bit-equal) on the same tapped inputs, as the shape
"split" of --qsa-also (repeat, kernel, accuracy against the oracle and the demo), with its margins against the demo per chip and its time
(verdict_split).

**gr** (P1 RP2a step (a), docs/tt/prefill-rp2-gr.md): the engine opened with the gated residual's slab read and write wrapped in this
process (tt/slab/gr_tap.py, no demo patch) for the --gr-layers backbone layers, both blocks; the same two requests as `qsa`, each followed
by the tap's read (the residual in, the block out, the injection, the block written, the residual out, about 26 MB a chip and block,
and once the layer's device GR weights) and the CPU analysis (tt/slab/gr_stats.py): per chip the demo's read and write against the
float64 oracle on its own inputs and weights, and models of the demo's BF16 roundings (all of them, the outputs only, each alone) to
see which one makes its error, and of ours (gr_stats.ours_read). With --gr-ours (RP2a-1 step (b)): our kernels (tt/slab/gr.py
read_rows, write_rows) on copies of the same tapped inputs, with the layer's own module: twice (bit-equal), per chip the block, the
injection and the written residual against the oracle next to the demo's (verdict_gr: RP1's rule, ours no further from the oracle than
the demo and not broken, PCC >= 0.999, rel <= 0.05), against the demo's and against our model; then ours and the demo's read and write
timed in traces on those copies (each warmed eagerly first, misses allowed; the traces with misses forbidden). Ours (gr.LAYOUT,
gr.PROJECTION) also runs once in gr.REFERENCE_LAYOUT, the layout that served before it: verdict_layouts needs its block, injection and
written residual bit for bit equal to ours'; both are timed, and verdict_speed needs ours' read + write faster on every tapped block.
Ours also runs once with the demo's copying projections (RP2a-3: ours read the decode's width-sharded weights directly): verdict_projections
needs its outputs bit for bit equal, and verdict_speed also needs ours' read faster than that one's. With
--gr-ours or --gr-programs, ours is first built in the engine's warm passes (tt/slab/gr_tap.py WARM: read and write in every layout on
copies of each block's first slab), before its trace captures, as in serving; a block not warmed is not run. --gr-variant sets
tt/slab/gr.py's switches that move bits (gr.SWITCHES) for the whole run: ours then differs from the reference layout's bits by design
(verdict_layouts reports it), and verdict_gr's accuracy against the oracle and verdict_speed are what count. With --gr-programs
(RP2a-1's speed breakdown): each program of one read and the write timed alone in a trace on the same copies (the statistics, their
all-gather, norm, the down projection, the partials' all-gather, mid, the up projection, gate, write), then each of our 4 kernels again
with work left out (tt/slab/gr.py PROBES: 1 no DRAM reads, 2 no arithmetic, 4 no DRAM writes, 7 the CB traffic alone) and on a half
and a quarter of the grid: where each kernel's time goes. Timing only, in no verdict.

**ple** (P1 PLE one-pass, docs/tt/prefill-ple-onepass.md): the engine opened with the PLE layer's slab pass wrapped in this process
(tt/slab/ple_tap.py, no demo patch); the `qsa` mode's two requests, each followed by the tap's read (per slab form, full and padded:
the residual in and out, the n-gram rows, the conv history before and after) and our one-pass (tt/slab/ple.py) on copies of the same
inputs (a scratch history; the padded form with the demo's slab_pad engaged): twice (bit-equal), once more with the demo's gamma (the
control), then both ours and the demo's pass timed in traces on those copies. Per chip, the delta (out - in) and the next history
against the float64 oracle (tt/slab/ple_stats.py) on the device's own inputs and weights: the demo's own prefill output against the
oracle with the demo's gamma (branch 0's for every branch; oracle_is_demo), ours against the oracle with the reference's per-branch
gammas (ours' default, tt/slab/ple.py GAMMA), the control against the demo's. verdict_ple: all three within PCC >= 0.999, rel <= 0.05
(RP1's broken-kernel bound), and our history holding exactly the 9 rows ending at the last committed row, in the token-major layout
(each row matched by position against the reference oracle's: ple_stats.history_positions; the decode hand-off reads it); reported:
ours' rounding against the demo's, ours against the demo (they differ by the gamma's effect).

**qsa-synthetic** (RP3a (b)'s first device step; no model, a few minutes): the mesh as the engine opens it, our kernel alone on random
query and cache rows per chip and index rows under the demo's contract (qsa_stats.synthetic_indices): `p0`, a 2048-row slab at position 0
(the causal prefix), and `far`, one at --qsa-far with 512 random blocks a row (a worst-case union), its last 40 rows padding (sentinels
only: an empty last tile) and one stray id past the cache. Per case: two runs (bit-equal), every row finite (padding included), per chip
against the float64 oracle over the real rows (verdict_kernels, the HiFi4 shapes: a broken kernel is far off; a lower fidelity's shapes
in verdict_kernels_lowfi, reported; QSA_KERNEL_PCC / QSA_KERNEL_REL), the time in a trace (informative). --qsa-probes: the main shape
again with work left out (tt/slab/qsa.py PROBE_*: no gather, no masks, no math, one chunk an item), timed only, in no verdict: where a
chunk's and an item's time goes.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import importlib
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "engine"))
sys.path.insert(0, str(ROOT / "tt" / "tools"))
sys.path.insert(0, str(ROOT / "tt"))

PKG = "models.demos.blackhole.qwen38_flash_next"
HIDDEN, INTER, TOP_K, PER_CHIP, CHIPS = 2560, 640, 10, 128, 4
EXIT_PCC, EXIT_REL, EXIT_MS = 0.9999, 1e-2, 1.3
MODEL_PCC, MODEL_REL = 0.99999, 4e-3   # the kernels against the CPU model of their own arithmetic (bf16 rounding flips, the SFPU's silu)
DEMO_PCC = 0.999                       # ours against the demo's partial: a wrong row, expert or slot falls far below
HANG_EXIT = 4                          # the watchdog's exit code: a device step did not finish in its budget (reset the chips)
STEP_BUDGET_S = 300                    # a first run (JIT compiles included) or one timing trace
START_BUDGET_S = 1800                  # qsa: the engine's start (load, warm passes and slab captures; about 390 s in serving)
KNOBS = ("role_rot", "probe", "rd_mode", "rd_pkt", "wr_noc2", "c_rd2", "c_wr2")   # the SlabMoe attributes a variant may set (moe.py's knobs)
C_KNOBS = ("c_rd2", "c_wr2")          # phase C's: a variant that sets one is timed in phase C too
DISPATCH_KNOBS = ("dsort", "dcost", "dpack", "dlpt")   # the dispatch's speed switches (moe_dispatch.cpp), for --dispatch-variants
DISPATCH_MARKS = {                                     # moe_dispatch.cpp's marks, in step order (AICLK ticks of the core's wall clock)
    "builder": ("start", "reports", "totals", "units", "sorted", "assigned", "pages", "end"),
    "worker": ("start", "routing", "counted", "reported", "reports_in", "bases", "placed", "written"),
}
DISPATCH_BUILDERS = ("A", "B", "C")                    # marks pages 0-2; worker k's page is 3 + k
CS_DISPATCH_MARKS = {                                  # moe_cs_dispatch.cpp's marks: builders pages 0-2, prefix p 3 + p, worker k 11 + k
    "builder": ("start", "totals_in", "units", "sorted", "assigned", "pages", "end"),
    "prefix": ("start", "slices_in", "prefix", "tiles_in", "builders", "sent"),
    "worker": ("start", "routing", "counted", "reported", "bases_in", "placed", "written")}
TICKS_PER_US = 1350.0                                  # AICLK 1350 MHz, the clock of every T2 run so far (thermal logs)
VARIANTS = {                           # name: SlabMoe attributes; phases A and B timed with them (or an inline "k=v:k=v" spec of KNOBS)
    "rot0": {"role_rot": False},
    "nomath": {"probe": 1},
    "noreads": {"probe": 2},
    "floor": {"probe": 3},
}


@contextlib.contextmanager
def bounded(what: str, seconds: float, log):
    """A host-side bound on a device step: if it has not returned after `seconds` (a kernel that never finishes leaves
    synchronize_device waiting forever), log which step it was and leave the process with HANG_EXIT, well before the script's KILL."""
    def fire():
        log(f"HANG: {what} did not finish in {seconds:.0f} s; exiting {HANG_EXIT} (reset the chips: tt-smi -r)")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(HANG_EXIT)
    timer = threading.Timer(seconds, fire)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()


class MissGuard:
    """The serving chain forbids program-cache misses after its warm pass (the demo's tools/qwen38_chat_session.py:3145-3146,
    set_misses_allowed(False); allowed again only by the chain's close, :3580-3582); a miss then throws in
    ttnn/api/ttnn/device_operation.hpp:422-424. The switch is MeshDevice.set_program_cache_misses_allowed
    (ttnn/core/distributed/distributed_nanobind.cpp:386-391). generic_op's cache key hashes the kernels, their compile-time args and
    circular buffers but not runtime-arg values (ttnn/cpp/ttnn/operations/generic/device/generic_op_device_operation.cpp:52-131), so a
    program compiled once is a hit with new tensor addresses.

    Opening the guard allows misses (our programs compile and warm); `timed()` forbids them around a timed trace, as the engine runs its
    traces; `restore()` puts the engine's state back. Serving behaviour does not change: only this tool's process toggles it."""

    def __init__(self, mesh, engine_forbids: bool):
        self.mesh, self.engine_forbids = mesh, bool(engine_forbids)
        self.mesh.set_program_cache_misses_allowed(True)

    @contextlib.contextmanager
    def timed(self):
        self.mesh.set_program_cache_misses_allowed(False)
        try:
            yield
        finally:
            self.mesh.set_program_cache_misses_allowed(True)

    def restore(self) -> None:
        self.mesh.set_program_cache_misses_allowed(not self.engine_forbids)

    @contextlib.contextmanager
    def allowed(self):
        """Misses allowed inside (this tool's own reads and compiles), the engine's state after (its requests run as in serving)."""
        self.mesh.set_program_cache_misses_allowed(True)
        try:
            yield
        finally:
            self.restore()


def first_run(ttnn, mesh, moe, x, w01, w2, log, phases: str = "XABC") -> dict:
    """The first run phase by phase, each synchronized and bounded, so a hang names its phase; seconds per phase (JIT compiles
    included). Also the warm-up of a variant's programs (misses allowed)."""
    out = {}
    for phase in phases:
        t0 = time.perf_counter()
        with bounded(f"phase {phase} of the first run", STEP_BUDGET_S, log):
            moe.run(x, w01, w2, phases=phase)
            ttnn.synchronize_device(mesh)
        out[phase] = round(time.perf_counter() - t0, 2)
        log(f"first run, phase {phase}: {out[phase]} s")
    return out


def stats(got, want) -> dict:
    import torch
    g, w = got.double().flatten(), want.double().flatten()
    finite = bool(torch.isfinite(g).all())
    if not finite:
        return {"finite": False}
    gc, wc = g - g.mean(), w - w.mean()
    pcc = float((gc @ wc) / (gc.norm() * wc.norm() + 1e-300))
    return {"finite": True, "pcc": round(pcc, 7), "rel": float(f"{float((g - w).norm() / (w.norm() + 1e-300)):.4g}"),
            "max_abs": float(f"{float((g - w).abs().max()):.4g}"), "ref_rms": float(f"{float(w.pow(2).mean().sqrt()):.4g}")}


def best_scale(got, want) -> dict:
    """The scale c that brings `got` closest to `want`, and the relative error left after it: how much of an error is a plain bias."""
    import torch
    g, w = got.double().flatten(), want.double().flatten()
    c = float((g @ w) / (g @ g + 1e-300))
    return {"scale": round(c, 5), "rel_after": float(f"{float((c * g - w).norm() / (w.norm() + 1e-300)):.4g}")}


def per_chip(ttnn, t) -> list:
    return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]


def one_chip(ttnn, t, chip: int, dtype=None):
    import torch
    return ttnn.to_torch(ttnn.get_device_tensors(t)[chip]).to(dtype or torch.float32)


def time_trace(ttnn, mesh, call, reps: int, keep: list, log=print, what: str = "a timing trace", guard: MissGuard | None = None) -> float:
    """ms per call: one eager call, then `reps` calls captured in one trace, replayed blocking twice (the second timed). Tensors the calls
    allocate go to `keep` (alive until the trace is released). Bounded by the hang watchdog; with misses forbidden when a guard is given
    (the eager call comes first, so an uncompiled program fails before the capture)."""
    with bounded(what, STEP_BUDGET_S, log), (guard.timed() if guard is not None else contextlib.nullcontext()):
        return _time_trace(ttnn, mesh, call, reps, keep)


def _time_trace(ttnn, mesh, call, reps: int, keep: list) -> float:
    keep.append(call())
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(reps):
        keep.append(call())
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    ms = (time.perf_counter() - t0) * 1e3 / reps
    ttnn.release_trace(mesh, trace)
    return round(ms, 4)


def time_ours(ttnn, mesh, moe, x, w01, w2, reps: int, log=print, guard: MissGuard | None = None, sets=None, routing=None) -> dict:
    """ms per layer: the whole (D + X + A + B + C with the device dispatch on `routing`, else X + A + B + C) and each phase alone, or
    the phase sets given."""
    out = {}
    whole = "DXABC" if routing is not None else "XABC"
    for phases in sets or (whole, *whole):
        keep: list = []

        def call(phases=phases):
            moe.run(x, w01, w2, phases=phases, routing=routing)
            return moe.x_rm
        out["total" if phases == whole else phases] = time_trace(ttnn, mesh, call, reps, keep, log, f"the timing trace of {phases}", guard)
        del keep
    return out


def variant_knobs(name: str) -> dict:
    """A variant's SlabMoe attributes: a VARIANTS name, or an inline spec "k=v:k=v" over KNOBS (integers), e.g. "rd_mode=2:probe=1"."""
    if name in VARIANTS:
        return dict(VARIANTS[name])
    knobs = {}
    for item in name.split(":"):
        k, eq, v = item.partition("=")
        if not eq or k not in KNOBS:
            raise ValueError(f"variant {name!r}: want a name of {sorted(VARIANTS)} or k=v:k=v over {KNOBS}")
        knobs[k] = int(v)
    return knobs


def run_knobs(spec: str) -> dict:
    """--knobs: the run's settings, k=v:k=v over KNOBS (empty: moe.py's defaults); the main run uses them and the variants start from them."""
    if not spec:
        return {}
    if spec in VARIANTS:
        raise ValueError(f"--knobs {spec!r}: want k=v:k=v over {KNOBS}")
    return variant_knobs(spec)


def set_knobs(moe, knobs: dict) -> dict:
    """The knobs on a SlabMoe; returns every knob's value after, for the report."""
    for k, v in knobs.items():
        setattr(moe, k, v)
    return {k: int(getattr(moe, k)) for k in KNOBS}


def time_variants(ttnn, mesh, moe, x, w01, w2, reps: int, names, log=print, guard: MissGuard | None = None, ref: list | None = None) -> dict:
    """Phases A and B (and C, for a variant of C's knobs) with each variant's knobs (variant_knobs): warmed (compiled) with misses allowed,
    then timed. The knobs are put back after each; a variant's error is reported, not raised. The probes leave garbage in the scratch and the partial: run them last. A
    variant without a probe (a read path, the rotation) computes the real partial: with `ref` (the default's partial per chip) its
    partial must be equal bit for bit (equal_default), since a read path or a role order changes no element's arithmetic."""
    import torch
    out = {}
    for name in names:
        knobs = variant_knobs(name)
        saved = {k: getattr(moe, k) for k in knobs}
        real = not knobs.get("probe", 0)
        sets = ("A", "B", "C") if any(k in C_KNOBS for k in knobs) else ("A", "B")
        log(f"variant {name}: first run")                           # a hang in it is named right after this line
        try:
            for k, v in knobs.items():
                setattr(moe, k, v)
            first_run(ttnn, mesh, moe, x, w01, w2, log, phases="ABC" if (real and ref is not None) or "C" in sets else "AB")
            equal = None
            if real and ref is not None:
                equal = all(torch.equal(g, r) for g, r in zip(per_chip(ttnn, moe.partial), ref))
            out[name] = time_ours(ttnn, mesh, moe, x, w01, w2, reps, log, guard, sets=sets)
            if equal is not None:
                out[name]["equal_default"] = equal
        except Exception as e:                                       # noqa: BLE001
            out[name] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
        finally:
            for k, v in saved.items():
                setattr(moe, k, v)
        log(json.dumps({"variant": name, **out[name]}))
    return out


RATE_FIELDS = ("chip_bpns", "core_bpns", "a_tile_ns", "b_tile_ns", "unit_ns")   # moe_work.Rates, for --rates-variants


def rates_knobs(name: str) -> dict:
    knobs = {}
    for item in name.split(":"):
        k, eq, v = item.partition("=")
        if not eq or k not in RATE_FIELDS:
            raise ValueError(f"rates variant {name!r}: want k=v:k=v over {RATE_FIELDS}")
        knobs[k] = int(v)
    return knobs


def time_rates(ttnn, mesh, moe, x, w01, w2, reps: int, ref: list, rates, log=print, guard: MissGuard | None = None, routing=None,
               mode: str = "host") -> dict:
    """The schedule rebuilt with `rates`, then timed. Its partial must equal the default schedule's bit for bit: a schedule only moves whole
    (row tile, role) pieces between cores, the arithmetic of every element stays the same. Phases A, B and C are the same programs (only
    the lists change); with the device dispatch the rates are its compile-time args, so phase D compiles again (misses allowed) and is
    checked against the host's lists. The default rates and lists are put back after."""
    import torch
    from slab import moe_work as W
    saved = moe.rates
    try:
        moe.rates = rates
        out = {"rates": dataclasses.asdict(rates)}
        out["dispatch"] = prepare(ttnn, mesh, moe, moe.indices, moe.scores, routing, mode, log)
        first_run(ttnn, mesh, moe, x, w01, w2, log, phases="ABC")
        got = per_chip(ttnn, moe.partial)
        out["tile_matmuls"] = [W.tile_matmuls(p) for p in moe.plans]
        out["b_slots_max"] = max(max(sum(u.mt * (u.role_hi - u.role_lo) for u in units) for units in p.b) for p in moe.plans)
        out["mb"] = {ph: max(round(sum(u.nbytes() for c in getattr(p, ph.lower()) for u in c) / 1e6, 1) for p in moe.plans) for ph in "AB"}
        out["partial_equal_default"] = all(torch.equal(g, r) for g, r in zip(got, ref))
        out["ms"] = time_ours(ttnn, mesh, moe, x, w01, w2, reps, log, guard, routing=routing if mode == "device" else None)
    except Exception as e:                                           # noqa: BLE001
        out = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    finally:
        moe.rates = saved
        try:
            prepare(ttnn, mesh, moe, moe.indices, moe.scores, routing, mode, log)
        except Exception as e:                                       # noqa: BLE001
            out["restore_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    log(json.dumps({"rates": out.get("rates"), "ms": out.get("ms"), "equal": out.get("partial_equal_default"), "error": out.get("error")}))
    return out


def calibrate(ttnn, mesh, moe, x, w01, w2, reps: int, ref: list, variants: dict, log=print, guard: MissGuard | None = None,
              routing=None, mode: str = "host") -> dict:
    """The schedule with the measured rates: phase A's and B's compute costs from the noreads probe (moe_work.calibrated) and, when the
    nomath probe ran too, the DRAM rates from it (moe_work.calibrated_bytes), timed by time_rates."""
    from slab import moe_work as W
    nr, nm = variants.get("noreads", {}), variants.get("nomath", {})
    if "A" not in nr or "B" not in nr:
        return {"skipped": "no noreads timing"}
    rates = W.calibrated(moe.rates, moe.plans, nr)
    if "A" in nm and "B" in nm:
        rates = W.calibrated_bytes(rates, moe.plans, nm, len(moe.cores))
    return time_rates(ttnn, mesh, moe, x, w01, w2, reps, ref, rates, log, guard, routing, mode)


def rates_variants(ttnn, mesh, moe, x, w01, w2, reps: int, ref: list, names, log=print, guard: MissGuard | None = None, routing=None,
                   mode: str = "host") -> dict:
    """--rates-variants: the schedule with other rates (k=v:k=v over RATE_FIELDS, the rest the default's), each timed by time_rates."""
    return {name: time_rates(ttnn, mesh, moe, x, w01, w2, reps, ref, dataclasses.replace(moe.rates, **rates_knobs(name)), log, guard,
                             routing, mode) for name in names}


def prepare(ttnn, mesh, moe, ind, sc, routing, mode: str, log) -> dict:
    """The tables and lists for the phases: the host's (plan + upload), or the device dispatch's on `routing` (scores, indices tensors),
    compared word for word with the host's (the host plan is built either way: the mirror reads it)."""
    moe.plan(ind, sc)
    if mode == "host":
        moe.upload()
        return {"mode": "host"}
    moe.ensure_tables()
    with bounded("the dispatch (phase D) of the first run", STEP_BUDGET_S, log):
        moe.dispatch(*routing)
        ttnn.synchronize_device(mesh)
    rep = dispatch_report(ttnn, moe)
    log(json.dumps({"dispatch": rep}))
    if not rep["equal"]:
        raise ListsDiffer(rep)
    return rep


class ListsDiffer(RuntimeError):
    """The device dispatch's tables or lists differ from the host's: the phases must not run on them (a wrong list can send a reader to a
    wrong address and hang it)."""

    def __init__(self, rep: dict):
        super().__init__("the device dispatch's tables or lists differ from the host's; the phases were not run")
        self.rep = rep


def dispatch_report(ttnn, moe) -> dict:
    """Per chip: the dispatch's status word and whether its rows entries (real rows), token table and list pages (each page's count and
    units) equal the host builder's."""
    import torch
    from slab import moe_work as W
    out = {"mode": "device", "status": [], "rows_equal": [], "tok_equal": [], "lists_equal": []}
    u32 = lambda t, c: (one_chip(ttnn, t, c, torch.int64) & 0xFFFFFFFF)          # noqa: E731
    for c, plan in enumerate(moe.plans):
        st = u32(moe.tables["status"], c).reshape(-1)
        out["status"].append([int(st[0]), int(st[1]), int(st[4]), int(st[8])])      # A's status and tiles, B's and C's status
        rows = u32(moe.tables["rows"], c).reshape(-1, W.ROW_ENTRY_WORDS)
        want = W.rows_image(plan, moe.tiles_max).reshape(-1, W.ROW_ENTRY_WORDS)
        real = torch.tensor([t != W.PAD for t in plan.row_token] + [False] * (rows.shape[0] - len(plan.row_token)))
        out["rows_equal"].append(bool(torch.equal(rows[real][:, :2], want[real][:, :2])))
        tok = W.tok_image(plan).reshape(-1)                                         # (a form on a larger form's tables: its rows only)
        out["tok_equal"].append(bool(torch.equal(u32(moe.tables["tok"], c).reshape(-1)[: tok.numel()], tok)))
        same = True
        for name, per_core in (("list_a", plan.a), ("list_b", plan.b), ("list_c", plan.c)):
            dev, host = u32(moe.tables[name], c), W.list_image(per_core, moe.cores_padded)
            for i in range(len(moe.cores)):
                n = 1 + (sum(len(u.words()) for u in per_core[i]) if per_core[i] else 0)
                same &= bool(torch.equal(dev[i, :n], host[i, :n]))
        out["lists_equal"].append(same)
    out["equal"] = (all(out["rows_equal"]) and all(out["tok_equal"]) and all(out["lists_equal"])
                    and all(s[0] == 1 and s[2] == 1 and s[3] == 1 for s in out["status"]))
    if "errors" in moe.tables:                       # the sticky overflow counts per chip, phases A B C (all 0 unless a dispatch overflowed)
        out["overflow_counts"] = moe.overflow_counts()
    if "marks" in moe.tables:
        out["marks_us"] = dispatch_marks(ttnn, moe)
    return out


def step_us(row, names) -> dict:
    """One core's marks -> each step's duration in us (from the previous mark) and the total, at TICKS_PER_US."""
    vals = [int(v) & 0xFFFFFFFF for v in row[: len(names)]]
    if not vals or vals[0] == 0 or any(v == 0 for v in vals):
        return {}
    out = {names[i]: round(((vals[i] - vals[i - 1]) & 0xFFFFFFFF) / TICKS_PER_US, 1) for i in range(1, len(names))}
    out["total"] = round(((vals[-1] - vals[0]) & 0xFFFFFFFF) / TICKS_PER_US, 1)
    return out


def dispatch_marks(ttnn, moe) -> list[dict]:
    """Per chip: each builder's steps, and per step the slowest worker's (each core's own clock; a core's `reports` / `reports_in` step
    is its wait for the slowest worker's report). The column-split dispatch (D'): its builders', and per step the slowest prefix core's
    and worker's."""
    import torch
    if hasattr(moe, "cs_plan"):
        return cs_dispatch_marks(ttnn, moe)
    out = []
    workers = moe.rows // 128
    nb = len(DISPATCH_BUILDERS)
    for c in range(moe.chips):
        m = (one_chip(ttnn, moe.tables["marks"], c, torch.int64) & 0xFFFFFFFF).reshape(-1, 32)
        row = {f"builder_{b}": step_us(m[i].tolist(), DISPATCH_MARKS["builder"]) for i, b in enumerate(DISPATCH_BUILDERS)}
        ws = [step_us(m[nb + k].tolist(), DISPATCH_MARKS["worker"]) for k in range(workers)]
        ws = [w for w in ws if w]
        row["worker_max"] = {n: max(w[n] for w in ws) for n in (*DISPATCH_MARKS["worker"][1:], "total")} if ws else {}
        out.append(row)
    return out


def cs_dispatch_marks(ttnn, moe) -> list[dict]:
    import torch
    from slab.moe import CS_DISPATCH_BUILDERS, CS_DISPATCH_PREFIX
    workers = moe.rows // moe.dispatch_tokens()
    out = []
    for c in range(moe.chips):
        m = (one_chip(ttnn, moe.tables["marks"], c, torch.int64) & 0xFFFFFFFF).reshape(-1, 32)
        row = {f"builder_{b}": step_us(m[i].tolist(), CS_DISPATCH_MARKS["builder"]) for i, b in enumerate(DISPATCH_BUILDERS)}
        for role, first, n in (("prefix", CS_DISPATCH_BUILDERS, CS_DISPATCH_PREFIX), ("worker", CS_DISPATCH_BUILDERS + CS_DISPATCH_PREFIX,
                                                                                       workers)):
            rs = [r for r in (step_us(m[first + i].tolist(), CS_DISPATCH_MARKS[role]) for i in range(n)) if r]
            row[f"{role}_max"] = {k: max(r[k] for r in rs) for k in (*CS_DISPATCH_MARKS[role][1:], "total")} if rs else {}
        out.append(row)
    return out


def dispatch_variant_knobs(name: str) -> dict:
    knobs = {}
    for item in name.split(":"):
        k, eq, v = item.partition("=")
        if not eq or k not in DISPATCH_KNOBS:
            raise ValueError(f"dispatch variant {name!r}: want k=v:k=v over {DISPATCH_KNOBS}")
        knobs[k] = int(v)
    return knobs


def overflow_check(ttnn, mesh, moe, x, w01, w2, routing, log=print) -> dict:
    """The dispatch's overflow path on the device (docs §19): with the smallest cap every phase whose units exceed it (the host plan says
    which: at 2048 rows phase C's 512 units do too) writes status 2, adds 1 to its sticky count in the errors page and leaves every list
    page of that phase at 0 units; A, B and C then run to their end (bounded); the drop-in's check_overflows raises on the new count; the
    default cap again gives the host's lists and leaves the counts as they are."""
    from slab import moe as SM
    out: dict = {}
    want = [[2 if sum(len(u) for u in getattr(p, ph)) > SM.DISPATCH_CAP_MIN else 1 for ph in ("a", "b", "c")] for p in moe.plans]
    key = ("slab_check", id(mesh))
    saved_cap, saved_seen = moe.dcap, SM.STATS["overflows"]
    SM._SCRATCH[key] = moe                                   # check_overflows reads every registered scratch: this one alone
    try:
        out["counts_before"] = moe.overflow_counts()
        SM.STATS["overflows"] = sum(map(sum, out["counts_before"]))
        moe.dcap = SM.DISPATCH_CAP_MIN
        try:
            rep = prepare(ttnn, mesh, moe, moe.indices, moe.scores, routing, "device", log)
        except ListsDiffer as e:
            rep = e.rep
        out["status"], out["want_status_abc"] = rep["status"], want
        first_run(ttnn, mesh, moe, x, w01, w2, log, phases="ABC")
        out["counts_after"] = moe.overflow_counts()
        try:
            SM.check_overflows()
            out["check_raised"] = False
        except SM.SlabMoeOverflow as e:
            out["check_raised"], out["check_message"] = True, str(e)[:300]
    finally:
        moe.dcap = saved_cap
        SM._SCRATCH.pop(key, None)
        SM.STATS["overflows"] = saved_seen
    out["default_dispatch"] = {k: v for k, v in prepare(ttnn, mesh, moe, moe.indices, moe.scores, routing, "device", log).items()
                               if k in ("equal", "status")}
    out["counts_final"] = moe.overflow_counts()
    b, a = out["counts_before"], out["counts_after"]
    bumped = [[a[c][p] - b[c][p] for p in range(3)] for c in range(len(b))]
    out["pass"] = (any(w == 2 for chip in want for w in chip)
                   and all([out["status"][c][0], out["status"][c][2], out["status"][c][3]] == want[c] for c in range(len(want)))
                   and bumped == [[int(w == 2) for w in chip] for chip in want]
                   and out["check_raised"] and out["default_dispatch"]["equal"] and out["counts_final"] == a)
    log(json.dumps({"overflow_check": out}))
    return out


def time_dispatch_variants(ttnn, mesh, moe, x, w01, w2, reps: int, names, routing, log=print, guard: MissGuard | None = None) -> dict:
    """Phase D with each variant's switches: run once (compiled, misses allowed) and checked word for word against the host's lists
    (dispatch_report, with its marks), then timed alone. The switches are put back and the default dispatch runs again at the end."""
    out = {}
    for name in names:
        knobs = dispatch_variant_knobs(name)
        saved = {k: getattr(moe, k) for k in knobs}
        try:
            for k, v in knobs.items():
                setattr(moe, k, v)
            rep = prepare(ttnn, mesh, moe, moe.indices, moe.scores, routing, "device", log)
            out[name] = {"equal": rep.get("equal"), "marks_us": rep.get("marks_us"),
                         "D": time_ours(ttnn, mesh, moe, x, w01, w2, reps, log, guard, sets=("D",), routing=routing)["D"]}
        except Exception as e:                                       # noqa: BLE001
            out[name] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
        finally:
            for k, v in saved.items():
                setattr(moe, k, v)
        log(json.dumps({"dispatch_variant": name, **{k: v for k, v in out[name].items() if k != "marks_us"}}))
    if names:
        prepare(ttnn, mesh, moe, moe.indices, moe.scores, routing, "device", log)
    return out


def phase_rates(chips: list[dict], ms: dict) -> dict:
    """Achieved DRAM GB/s per phase: the busiest chip's bytes (moe_work.summary) over the measured time of the whole mesh."""
    out = {}
    for ph in ("X", "A", "B", "C"):                  # (phase D, the dispatch, moves a few MB: not rated)
        mb = max((c["plan"][ph]["mb"] for c in chips if "plan" in c), default=0.0)
        if ms.get(ph):
            out[ph] = {"mb": mb, "ms": ms[ph], "gbps": round(mb / ms[ph], 1)}
    return out


def bounds(ms: dict, variants: dict) -> dict:
    """Per phase A and B: the measured time next to the data movement alone (nomath) and the compute alone (noreads)."""
    out = {}
    for ph in ("A", "B"):
        row = {"full": ms.get(ph)}
        for name in ("rot0", "nomath", "noreads", "floor"):
            if ph in variants.get(name, {}):
                row[name] = variants[name][ph]
        out[ph] = row
    return out


def model_settings(moe) -> dict:
    """The arithmetic the kernels run, for moe_work.mirror: LoFi / HiFi2 truncate SrcB; the score compensation when on."""
    from slab import moe_work as W
    return {"srcb_trunc": moe.fidelity in W.TRUNCATING_FIDELITIES, "score_scale": W.SCORE_COMP if moe.score_comp else 1.0}


def chip_report(ttnn, moe, chip: int, experts: dict | None, x, partial_dev, demo=None) -> tuple[dict, object]:
    """One chip's comparisons and its float32 oracle (None without experts). experts: local expert -> (gate_up, down) on the device's BF4
    values, for the model, the mirror and the oracle."""
    import torch
    from slab import moe_plan as P
    from slab import moe_work as W
    plan = moe.plans[chip]
    rep: dict = {"plan": W.summary(plan, len(moe.cores), moe.rates)}
    got = partial_dev.reshape(moe.rows, HIDDEN)
    dem = demo.reshape(moe.rows, HIDDEN) if demo is not None else None
    if dem is not None:
        rep["vs_demo"] = stats(got, dem)
    if experts is None:
        return rep, None
    rows = plan.tiles * 32
    model = W.mirror(plan, x, experts, **model_settings(moe))
    exact = W.mirror(plan, x, experts)
    real = model["real"]
    a_dev = one_chip(ttnn, moe.a, chip).reshape(-1, INTER)[:rows]
    from slab.moe import contrib_rows
    c_dev = contrib_rows(one_chip(ttnn, moe.contrib, chip), plan.tiles)
    rep["a_vs_model"] = stats(a_dev, model["a"])
    rep["contrib_vs_model"] = stats(c_dev[real], model["contrib"][real])
    rep["partial_vs_model"] = stats(got, model["partial"])
    rep["partial_vs_mirror"] = stats(got, exact["partial"])
    oracle = P.oracle_partial(x.float(), torch.as_tensor(moe.indices), torch.as_tensor(moe.scores).float(), experts, chip)
    rep["partial_vs_oracle"] = stats(got, oracle)
    rep["model_vs_oracle"] = stats(model["partial"], oracle)
    rep["mirror_vs_oracle"] = stats(exact["partial"], oracle)
    rep["scale_to_oracle"] = {"ours": best_scale(got, oracle)}
    if dem is not None:
        rep["demo_vs_oracle"] = stats(dem, oracle)
        rep["scale_to_oracle"]["demo"] = best_scale(dem, oracle)
    return rep, oracle


def device_experts(ttnn, w01, w2, chip: int, used) -> dict:
    """Local expert -> (gate_up [1280, 2560], down [2560, 640]) float32 from the chip's packed tensors as stored (bfloat4_b values)."""
    import torch
    from slab import bf4_layout as L
    t01 = L.as_tiles(one_chip(ttnn, w01, chip, torch.bfloat16))          # bfloat4_b values are exact in bf16
    t2 = L.as_tiles(one_chip(ttnn, w2, chip, torch.bfloat16))
    out = {e: L.unpack_expert(t01, t2, e) for e in used}
    del t01, t2
    return out


def used_experts(moe, chip: int) -> list[int]:
    return [r.expert for r in moe.plans[chip].experts if r.tokens]


def verdict(chips: list[dict], key: str, pcc: float = EXIT_PCC, rel: float = EXIT_REL) -> dict:
    vals = [c[key] for c in chips if key in c]
    if not vals or not all(v.get("finite") for v in vals):
        return {"pass": False, "why": f"{key}: missing or not finite"}
    worst_pcc, worst_rel = min(v["pcc"] for v in vals), max(v["rel"] for v in vals)
    return {"pass": worst_pcc >= pcc and worst_rel <= rel, "worst_pcc": worst_pcc, "worst_rel": worst_rel, "pcc_min": pcc, "rel_max": rel}


def verdict_accuracy(chips: list[dict]) -> dict:
    """The recommended RP1 accuracy gate (docs/tt/prefill-rp1-slab-moe.md §11), per chip: our partial no further from the float32 oracle
    than the demo's (relative error and PCC), and PCC(ours, demo) >= DEMO_PCC."""
    rows, ok = [], True
    for c in chips:
        need = ("partial_vs_oracle", "demo_vs_oracle", "vs_demo")
        if not all(k in c and c[k].get("finite") for k in need):
            return {"pass": False, "why": "missing or not finite: needs the oracle and the demo's partial"}
        o, d, v = c["partial_vs_oracle"], c["demo_vs_oracle"], c["vs_demo"]
        good = o["rel"] <= d["rel"] and o["pcc"] >= d["pcc"] and v["pcc"] >= DEMO_PCC
        ok &= good
        rows.append({"ours_rel": o["rel"], "demo_rel": d["rel"], "ours_pcc": o["pcc"], "demo_pcc": d["pcc"], "vs_demo_pcc": v["pcc"],
                     "pass": good})
    return {"pass": ok and bool(rows), "chips": rows, "vs_demo_pcc_min": DEMO_PCC}


# ---- synthetic --------------------------------------------------------------------------------------------------------------------------
def synthetic_case(rows: int, E: int, hot: int, seed: int):
    """x [rows, 2560] bf16, indices [rows, 10] over the 4 E experts e with e % 128 < E (each token 10 distinct ones; expert 1 of chip 0
    hot: `hot` rows), scores [rows, 10] bf16 summing to about 1, and per chip E random experts (gate_up, down) in float32."""
    import torch
    g = torch.Generator().manual_seed(seed)
    pool = [c * PER_CHIP + e for c in range(CHIPS) for e in range(E)]
    ind = torch.zeros(rows, TOP_K, dtype=torch.long)
    hot_rows = set(torch.randperm(rows, generator=g)[:hot].tolist())
    for t in range(rows):
        picks = [1] if t in hot_rows else []
        for e in torch.randperm(len(pool), generator=g).tolist():
            if len(picks) == TOP_K:
                break
            if pool[e] not in picks:
                picks.append(pool[e])
        ind[t] = torch.tensor(picks)
    sc = torch.rand(rows, TOP_K, generator=g) + 0.05
    sc = (sc / sc.sum(-1, keepdim=True)).bfloat16()
    x = (torch.randn(rows, HIDDEN, generator=g)).bfloat16()
    experts = [{e: (torch.randn(2 * INTER, HIDDEN, generator=g) * 0.03, torch.randn(HIDDEN, INTER, generator=g) * 0.05) for e in range(E)}
               for _ in range(CHIPS)]
    return x, ind, sc, experts


def upload_experts(ttnn, mesh, experts: list[dict], E: int):
    """The demo's packing and placement of E local experts per chip (bf4.py:1378-1386 with experts_per_device E)."""
    import torch
    bf4 = importlib.import_module(f"{PKG}.ttnn.bf4")
    w01_map, w2_map = bf4.ring_shard_maps(HIDDEN, INTER, 8)
    p01, p2 = [], []
    for chip in experts:
        gate = torch.stack([chip[e][0][:INTER].T for e in range(E)])[None]
        up = torch.stack([chip[e][0][INTER:].T for e in range(E)])[None]
        down = torch.stack([chip[e][1].T for e in range(E)])[None]
        p01.append(bf4.prepare_w0_w1_tensor_for_moe_compute(gate, up, 1, E, HIDDEN, INTER, w01_map))
        p2.append(bf4.prepare_w2_tensor_for_moe_compute(down, 1, E, INTER, HIDDEN, w2_map, w01_map))
    mc = ttnn.experimental.get_weight_mem_configs(mesh, num_layers=1, experts_per_device=E, hidden_size=HIDDEN, intermediate_size=INTER,
                                                  has_bias=False)
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=(1, CHIPS), dims=(None, 2))
    w01 = ttnn.from_torch(torch.cat(p01, dim=2), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mc.w0_w1,
                          mesh_mapper=mapper)
    w2 = ttnn.from_torch(torch.cat(p2, dim=2), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mc.w2,
                         mesh_mapper=mapper)
    ttnn.synchronize_device(mesh)
    return w01, w2


def rates_variant_names(ns) -> list[str]:
    names = [v for v in ns.rates_variants.split(",") if v]
    for v in names:
        try:
            rates_knobs(v)
        except ValueError as e:
            raise SystemExit(f"--rates-variants: {e}") from None
    return names


def dispatch_variant_names(ns) -> list[str]:
    names = [v for v in ns.dispatch_variants.split(",") if v]
    for v in names:
        try:
            dispatch_variant_knobs(v)
        except ValueError as e:
            raise SystemExit(f"--dispatch-variants: {e}") from None
    return names


def variant_names(ns) -> list[str]:
    names = [v for v in ns.variants.split(",") if v]
    for v in names:
        try:
            variant_knobs(v)
        except ValueError as e:
            raise SystemExit(f"--variants: {e}") from None
    return names


def run_synthetic(ns, ens, log) -> dict:
    import paths
    import prefill_probe
    import torch
    if str(paths.TT_METAL) not in sys.path:
        sys.path.insert(0, str(paths.TT_METAL))
    from slab.moe import SlabMoe
    ttnn, mesh = prefill_probe.open_mesh(ens, log)
    report: dict = {"mode": "synthetic", "rows": ns.rows, "experts_per_chip": ns.experts, "hot_rows": ns.hot, "fidelity": ns.fidelity}
    guard = None
    try:
        guard = MissGuard(mesh, engine_forbids=False)
        bf4 = importlib.import_module(f"{PKG}.ttnn.bf4")
        ring = bf4.qualify_live_bf4_ring(mesh)
        grid = mesh.compute_with_storage_grid_size()
        report.update(ring_order=list(ring), grid=[grid.x, grid.y])
        x, ind, sc, experts = synthetic_case(ns.rows, ns.experts, ns.hot, ns.seed)
        w01, w2 = upload_experts(ttnn, mesh, experts, ns.experts)
        log("experts uploaded")
        xt = ttnn.from_torch(x.reshape(1, 1, ns.rows, HIDDEN), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        moe = SlabMoe(mesh, ns.rows, ring, fidelity=ns.fidelity, mt_a=ns.mt_a, cores=ns.cores)
        report["cb_bytes"] = dataclasses.asdict(moe.cb)
        report["knobs"] = {**set_knobs(moe, run_knobs(ns.knobs)), "score_comp": moe.score_comp, **model_settings(moe)}
        rep_rm = ttnn.ROW_MAJOR_LAYOUT
        # the routing as the demo hands it over: ROW_MAJOR [1, 1, R, 10], ids UINT16 (typecast on the device as ttnn/moe.py:876-879 does)
        it32 = ttnn.from_torch(ind.reshape(1, 1, ns.rows, 10).to(torch.int32), dtype=ttnn.uint32, layout=rep_rm, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        it = ttnn.typecast(it32, ttnn.uint16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(it32)
        st = ttnn.from_torch(sc.reshape(1, 1, ns.rows, 10), dtype=ttnn.bfloat16, layout=rep_rm, device=mesh,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        routing = (st, it)
        dispatch_routing = routing if ns.dispatch == "device" else None
        try:
            report["dispatch"] = prepare(ttnn, mesh, moe, ind, sc.float(), routing, ns.dispatch, log)
        except ListsDiffer as e:
            report["dispatch"], report["error"] = e.rep, str(e)
            return report
        report["first_run_s"] = first_run(ttnn, mesh, moe, xt, w01, w2, log)
        dev = per_chip(ttnn, moe.partial)
        report["chips"] = []
        for c in range(CHIPS):
            exp = device_experts(ttnn, w01, w2, c, used_experts(moe, c))
            rep, _oracle = chip_report(ttnn, moe, c, exp, x, dev[c])
            report["chips"].append(rep)
            log(json.dumps({k: v for k, v in rep.items() if k != "plan"}))
        # the gate for going on to the engine run: the kernels compute what their exact mirror does (a broken kernel is far off; LoFi's
        # truncation is about 1e-2 of it); the model (the device's own arithmetic) and the plan's thresholds against the oracle, reported
        report["verdict_kernels"] = verdict(report["chips"], "partial_vs_mirror", pcc=0.999, rel=0.05)
        report["verdict_model"] = verdict(report["chips"], "partial_vs_model", pcc=MODEL_PCC, rel=MODEL_REL)
        report["verdict_vs_oracle"] = verdict(report["chips"], "partial_vs_oracle")
        report["ms"] = time_ours(ttnn, mesh, moe, xt, w01, w2, ns.reps, log, guard, routing=dispatch_routing)
        report["gbps"] = phase_rates(report["chips"], report["ms"])
        log(json.dumps({"ms": report["ms"], "gbps": report["gbps"]}))
        if ns.dispatch == "device":
            report["dispatch_variants"] = time_dispatch_variants(ttnn, mesh, moe, xt, w01, w2, ns.reps, dispatch_variant_names(ns), routing,
                                                                 log, guard)
        report["ms_variants"] = time_variants(ttnn, mesh, moe, xt, w01, w2, ns.reps, variant_names(ns), log, guard, dev)
        report["bounds"] = bounds(report["ms"], report["ms_variants"])
        report["calibrated"] = calibrate(ttnn, mesh, moe, xt, w01, w2, ns.reps, dev, report["ms_variants"], log, guard, routing, ns.dispatch)
        report["rates_variants"] = rates_variants(ttnn, mesh, moe, xt, w01, w2, ns.reps, dev, rates_variant_names(ns), log, guard, routing,
                                                  ns.dispatch)
        if ns.overflow_check:
            report["overflow_check"] = overflow_check(ttnn, mesh, moe, xt, w01, w2, routing, log)
        moe.close()
    finally:
        if guard is not None:
            guard.restore()
        report["close_errors"] = prefill_probe.close_mesh(ttnn, mesh)
    return report


# ---- the real layer through the engine ------------------------------------------------------------------------------------------------
# What each engine mode taps, as (the engine's switch, the variables of our drop-in it must not set). A tap reads the demo's own pass:
# with the serving config's switch on, the tapped pass would be ours (queue197: ple's "demo" was our inject_slab; queue195: moe-cs's tap
# was refused against --prefill-moe slab). So each mode puts its own component back on the demo's path; the others stay as served.
TAPPED = {"moe": ("prefill_moe", ("QWEN38_SLAB_MOE_CHUNKS",)), "moe-cs": ("prefill_moe", ("QWEN38_SLAB_MOE_CHUNKS",)),
          "qsa": ("prefill_qsa", ()), "gr": ("prefill_gr", ("QWEN38_SLAB_GR",)),
          "ple": ("prefill_ple", ("QWEN38_SLAB_PLE", "QWEN38_SLAB_PLE_CHUNK")), "gdn": ("prefill_gdn", ("QWEN38_SLAB_GDN",))}


# ---- the tail fold's check (docs/tt/prefill-tail-fold.md §4: the step-2 gate) -------------------------------------------------------
def prefill_items(prompt_tokens: int, forms=(2048, 1024, 512)) -> list[dict]:
    """The demo's plan of a fresh prompt's prefill as the engine runs it (tools/qwen38_prefill_driver.prefill_plan over the slab forms,
    the 128-row chunk and the padded forms, with QWEN38_PREFILL_COSTS / QWEN38_SLAB_TAIL as set): kind, rows, accepted, start."""
    D = importlib.import_module(f"{PKG}.tools.qwen38_prefill_driver")
    kw = dict(slab_rows=tuple(forms), long_chunks=True, padded_rows=tuple(forms), room=None)
    if hasattr(D, "plan_costs"):                                             # (tt/patches/p1-prefill-tail)
        kw.update(costs=D.plan_costs(), fold_tail=D.slab_tail_mode() == "fold")
    items, start = [], 0
    for it in D.prefill_plan(prompt_tokens - 1, **kw):
        items.append({"kind": it.kind, "rows": it.rows, "accepted": it.accepted, "start": start})
        start += it.accepted
    return items


def tail_rows(prompt_tokens: int, rows: int, start: int | None = None, forms=(2048, 1024, 512)) -> tuple[int, int] | None:
    """The prompt's last (prefilled % 32) rows as row indices of the plan's `rows`-row slab at `start` (default its last slab of that
    form), when that slab holds them (the tail fold's padded slab); else None."""
    slabs = [i for i in prefill_items(prompt_tokens, forms) if i["kind"] == "slab" and i["rows"] == rows
             and (start is None or i["start"] == start)]
    prefilled = prompt_tokens - 1
    tail = prefilled % 32
    if not slabs or not tail:
        return None
    it = slabs[-1]
    a, b = prefilled - tail - it["start"], prefilled - it["start"]
    return (a, b) if 0 <= a and b <= it["accepted"] else None


def tail_pair(o: dict, d: dict) -> dict:
    """Ours and the demo's stats against the oracle on the tail rows: pass when ours is no further (rel no larger, PCC no lower)."""
    return {"ours": o, "demo": d, "pass": bool(o.get("finite") and d.get("finite") and o["rel"] <= d["rel"] and o["pcc"] >= d["pcc"])}


def tail_split(got, demo, oracle) -> dict:
    """The tail rows: ours and the demo against the oracle (tail_pair)."""
    return tail_pair(stats(got, oracle), stats(demo, oracle))


def gr_rows(d: dict, a: int, b: int) -> dict:
    """A GR tap's (or our run's) tensors on rows a .. b - 1: res_in / res_out [4, rows, 640], blk_out / blk_in [rows, 640], inj
    [rows, 4] per chip (the keys present)."""
    axis = {"res_in": 1, "res_out": 1, "blk_out": 0, "blk_in": 0, "inj": 0}
    return {k: [x.narrow(axis[k], a, b - a) for x in v] for k, v in d.items() if k in axis}


def tap_engine(mode: str, ens, environ=os.environ) -> dict:
    """The engine namespace for a mode that taps: its component's switch "demo" (the MoE also back on the packed layout), and none of
    our drop-in's variables for it in the environment. Returns what it changed, for the report."""
    switch, variables = TAPPED[mode]
    changed = {switch: getattr(ens, switch, "demo")}
    setattr(ens, switch, "demo")
    if switch == "prefill_qsa" and getattr(ens, "prefill_indexer", "demo") == "blocks":
        changed["prefill_indexer"] = "blocks"                    # blocks needs our QSA hook (refused otherwise): the tap reads index rows
        ens.prefill_indexer = "slab"
    if switch == "prefill_qsa" and getattr(ens, "qsa_split", "off") == "on":
        changed["qsa_split"] = "on"                              # the split is our QSA hook's (refused without it); --qsa-split runs it here
        ens.qsa_split = "off"
    if switch == "prefill_moe":
        changed["expert_layout"] = getattr(ens, "expert_layout", "packed")
        ens.expert_layout = "packed"
    for v in variables:
        if environ.pop(v, None) is not None:
            changed[v] = "unset"
    return changed


def tap_environment(mode: str, ns, ens, environ=os.environ) -> dict:
    """Each engine mode's environment for its tap, before engine_main.demo_environment: the tap's variables and tap_engine."""
    if mode == "moe":
        environ["QWEN38_SLAB_MOE"] = "slab.moe_tap:routed_partial"
        environ["SLAB_TAP_LAYER"] = str(ns.layer)
    elif mode == "qsa":
        environ["QWEN38_SLAB_QSA"] = "slab.qsa_tap:attention_rows"
        environ["SLAB_TAP_QSA_LAYER"] = str(ns.qsa_layer)
    elif mode == "gr":
        environ["SLAB_TAP_GR_LAYERS"] = ",".join(str(x) for x in ns.gr_layers)
    elif mode == "gdn":
        environ["SLAB_TAP_GDN_LAYERS"] = ",".join(str(x) for x in ns.gdn_layers)
        if getattr(ns, "gdn_chunk32", False):
            environ["SLAB_TAP_GDN_CHUNK32"] = "1"
    elif mode != "ple":
        raise ValueError(f"no tap for mode {mode!r}")
    else:
        ens.tail_tap = True          # (the tail fold with the demo's PLE pass tapped: ours runs on its copies; engine_main's refusal)
    environ["SLAB_TAP_ROWS"] = str(ns.rows)
    return tap_engine(mode, ens, environ)


def run_moe(ns, ens, log) -> dict:
    import torch
    served = tap_environment("moe", ns, ens)
    import engine_main as M
    M.pin_cpus(ens)
    M.demo_environment(ens)
    from engine_backend import GenRequest
    from engine_demo import DemoBackend
    by_name = {json.loads(l)["name"]: json.loads(l) for l in Path(ns.prompt_ids).read_text().splitlines() if l.strip()}
    ids = by_name[ns.prompt_name]["ids"]
    report: dict = {"mode": "moe", "layer": ns.layer, "prompt": ns.prompt_name, "prompt_tokens": len(ids), "rows": ns.rows,
                    "fidelity": ns.fidelity, "engine_args": ns.engine_argv, "tap_engine": served}
    backend = DemoBackend(ens)
    t_open = time.monotonic()
    try:
        report["info"] = backend.start(log)
        report["start_s"] = round(time.monotonic() - t_open, 1)

        class Hk:
            def on_progress(self, done, total):
                pass

            def on_token(self, t):
                pass

            def should_stop(self):
                return None
        res = backend.generate(GenRequest(max_new=1, ids=list(ids), sampling=None, keys={}), Hk())
        report["request"] = {"finish": res.finish}
        import ttnn
        from slab import moe_tap
        from slab.moe import SlabMoe, routing_to_host
        tap = moe_tap.TAP
        report["tap"] = {"calls": tap.get("calls", 0), "instances": tap.get("instances", 0), "layer": tap.get("layer")}
        if "x" not in tap:
            report["error"] = ("the tap never ran: the demo hook patch (tt/patches/p1-slab-moe) is not applied on the demo branch, or the "
                               f"prompt had no {ns.rows}-row slab")
            return report
        chain = backend.session.chain
        mesh = chain.mesh
        guard = MissGuard(mesh, getattr(chain, "misses_forbidden", False))
        report["miss_guard"] = {"engine_forbids": guard.engine_forbids}
        try:
            check_tapped_layer(ns, report, ttnn, torch, mesh, chain, tap, guard, SlabMoe, routing_to_host, log)
        finally:
            guard.restore()
    finally:
        report["close_errors"] = backend.close()
    return report


def check_tapped_layer(ns, report, ttnn, torch, mesh, chain, tap, guard, SlabMoe, routing_to_host, log) -> None:
    """Everything after the request, with misses allowed except in the timed traces (MissGuard)."""
    import engine_resident
    pair = engine_resident.routed_pairs(chain.construction.builder.expert_streamer, [ns.layer])[0]
    report["tap"]["layer_matches_bf4_owner"] = (pair[1].buffer_address() == tap["w01"].buffer_address()
                                                and pair[2].buffer_address() == tap["w2"].buffer_address())
    bf4 = importlib.import_module(f"{PKG}.ttnn.bf4")
    demo_moe = importlib.import_module(f"{PKG}.ttnn.moe")
    ring = bf4.qualify_live_bf4_ring(mesh)
    grid = mesh.compute_with_storage_grid_size()
    report.update(ring_order=list(ring), grid=[grid.x, grid.y])
    ind, sc = routing_to_host(tap["scores"], tap["indices"])
    x = one_chip(ttnn, tap["x"], 0).reshape(ns.rows, HIDDEN)
    demo = per_chip(ttnn, tap["demo"])
    # the demo's stream again on the tapped inputs: the same partial (the tap's inputs are the slab's)
    routing = demo_moe.Qwen38TTNNRouting(tap["scores"], tap["indices"], None)
    with bounded("the demo's stream on the tapped inputs", STEP_BUDGET_S, log):
        again = tap["moe"]._routed_partial_stream(tap["x"], routing, tap["w01"], tap["w2"])
        ttnn.synchronize_device(mesh)
    report["demo_repeat_equal"] = all(torch.equal(a, b) for a, b in zip(per_chip(ttnn, again), demo))
    ttnn.deallocate(again)
    moe = SlabMoe(mesh, ns.rows, ring, fidelity=ns.fidelity, mt_a=ns.mt_a, cores=ns.cores)
    report["cb_bytes"] = dataclasses.asdict(moe.cb)
    report["knobs"] = {**set_knobs(moe, run_knobs(ns.knobs)), "score_comp": moe.score_comp, **model_settings(moe)}
    tap_routing = (tap["scores"], tap["indices"])
    dispatch_routing = tap_routing if ns.dispatch == "device" else None
    try:
        report["dispatch"] = prepare(ttnn, mesh, moe, ind, sc, tap_routing, ns.dispatch, log)
    except ListsDiffer as e:
        report["dispatch"], report["error"] = e.rep, str(e)
        return
    report["first_run_s"] = first_run(ttnn, mesh, moe, tap["x"], tap["w01"], tap["w2"], log)
    dev = per_chip(ttnn, moe.partial)
    report["chips"], oracles = [], []
    for c in range(CHIPS):
        exp = None if ns.no_oracle else device_experts(ttnn, tap["w01"], tap["w2"], c, used_experts(moe, c))
        rep, oracle = chip_report(ttnn, moe, c, exp, x, dev[c], demo=demo[c])
        report["chips"].append(rep)
        oracles.append(oracle)
        log(json.dumps({k: v for k, v in rep.items() if k != "plan"}))
        del exp
    report["verdict_vs_demo"] = verdict(report["chips"], "vs_demo")
    if not ns.no_oracle:
        report["verdict_model"] = verdict(report["chips"], "partial_vs_model", pcc=MODEL_PCC, rel=MODEL_REL)
        report["verdict_vs_oracle"] = verdict(report["chips"], "partial_vs_oracle")
        report["verdict_accuracy"] = verdict_accuracy(report["chips"])
        # the score compensation's effect on the device: the partial again without it, against the oracle
        if moe.score_comp:
            moe.score_comp = False
            first_run(ttnn, mesh, moe, tap["x"], tap["w01"], tap["w2"], log, phases="ABC")
            raw = per_chip(ttnn, moe.partial)
            report["without_score_comp"] = [stats(raw[c].reshape(ns.rows, HIDDEN), oracles[c]) for c in range(CHIPS)]
            moe.score_comp = True
            first_run(ttnn, mesh, moe, tap["x"], tap["w01"], tap["w2"], log, phases="ABC")
        if getattr(ns, "tail", False):
            tr = tail_rows(report["prompt_tokens"], ns.rows)
            if tr is None:
                report["tail"] = {"error": f"no tail rows in the prompt's last {ns.rows}-row slab"}
            else:
                a, b = tr
                report["tail"] = {"rows": [a, b], "chips": [tail_split(dev[c].reshape(ns.rows, HIDDEN)[a:b],
                                                                       demo[c].reshape(ns.rows, HIDDEN)[a:b], oracles[c][a:b])
                                                            for c in range(CHIPS)]}
            report["verdict_tail"] = {"pass": "chips" in report["tail"] and all(c["pass"] for c in report["tail"]["chips"])}
    del oracles
    report["ms"] = {"ours": time_ours(ttnn, mesh, moe, tap["x"], tap["w01"], tap["w2"], ns.reps, log, guard, routing=dispatch_routing)}
    keep: list = []
    report["ms"]["demo"] = time_trace(
        ttnn, mesh, lambda: tap["moe"]._routed_partial_stream(tap["x"], routing, tap["w01"], tap["w2"]),
        ns.reps, keep, log, "the demo stream's timing trace", guard)
    for t in keep:
        ttnn.deallocate(t)
    report["verdict_ms"] = {"pass": report["ms"]["ours"]["total"] <= EXIT_MS, "ms": report["ms"]["ours"]["total"], "limit": EXIT_MS}
    report["gbps"] = phase_rates(report["chips"], report["ms"]["ours"])
    log(json.dumps({"ms": report["ms"], "gbps": report["gbps"]}))
    if ns.dispatch == "device":
        report["dispatch_variants"] = time_dispatch_variants(ttnn, mesh, moe, tap["x"], tap["w01"], tap["w2"], ns.reps,
                                                             dispatch_variant_names(ns), tap_routing, log, guard)
    report["ms_variants"] = time_variants(ttnn, mesh, moe, tap["x"], tap["w01"], tap["w2"], ns.reps, variant_names(ns), log, guard,
                                         dev)
    report["bounds"] = bounds(report["ms"]["ours"], report["ms_variants"])
    report["calibrated"] = calibrate(ttnn, mesh, moe, tap["x"], tap["w01"], tap["w2"], ns.reps, dev, report["ms_variants"], log, guard,
                                     tap_routing, ns.dispatch)
    report["rates_variants"] = rates_variants(ttnn, mesh, moe, tap["x"], tap["w01"], tap["w2"], ns.reps, dev, rates_variant_names(ns), log,
                                              guard, tap_routing, ns.dispatch)
    moe.close()
    # other x row-block sizes of phase A (fewer weight re-reads for hot experts, more L1): agreement with the demo and time
    for mt in [int(v) for v in ns.also_mt_a.split(",") if v]:
        other = SlabMoe(mesh, ns.rows, ring, fidelity=ns.fidelity, mt_a=mt, cores=ns.cores)
        set_knobs(other, run_knobs(ns.knobs))
        row: dict = {"cb_bytes": dataclasses.asdict(other.cb)}
        try:
            row["dispatch"] = prepare(ttnn, mesh, other, ind, sc, tap_routing, ns.dispatch, log)
            row["first_run_s"] = first_run(ttnn, mesh, other, tap["x"], tap["w01"], tap["w2"], log)
            got = per_chip(ttnn, other.partial)
            row["vs_demo"] = [stats(g.reshape(ns.rows, HIDDEN), d.reshape(ns.rows, HIDDEN)) for g, d in zip(got, demo)]
            row["ms"] = time_ours(ttnn, mesh, other, tap["x"], tap["w01"], tap["w2"], ns.reps, log, guard, routing=dispatch_routing)
        except Exception as e:                                   # noqa: BLE001  (e.g. the circular buffers do not fit: reported)
            row["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        other.close()
        report.setdefault("also_mt_a", {})[str(mt)] = row
        log(json.dumps({"mt_a": mt, **{k: v for k, v in row.items() if k != "vs_demo"}}))


# ---- the QSA slab attention (P1 RP3a, docs/tt/prefill-rp3-qsa.md) ------------------------------------------------------------------
def gr_layers(spec: str) -> list:
    """--gr-layers: "0,23,47" or "mtp" or both: backbone layer indices 0..47 and `mtp` (the MTP layer's one-pass slab rows), at least
    one, no repeats."""
    try:
        out = [x.strip() if x.strip() == "mtp" else int(x) for x in spec.split(",") if x.strip()]
    except ValueError:
        out = []
    if not out or len(set(out)) != len(out) or any(x != "mtp" and not 0 <= x <= 47 for x in out):
        raise argparse.ArgumentTypeError(f"{spec!r}: backbone layers 0..47 and mtp, comma-separated, each once")
    return out


def gr_variant(spec: str) -> dict:
    """--gr-variant: "PARTIALS=allreduce": tt/slab/gr.py switches (gr.SWITCHES) set for the whole run, ours and its
    warm included; "" none."""
    from slab import gr as GR
    out = {}
    for item in (x.strip() for x in spec.split(",") if x.strip()):
        key, _, value = item.partition("=")
        key = key.strip().upper()
        if key not in GR.SWITCHES or value.strip() not in GR.SWITCHES[key]:
            raise argparse.ArgumentTypeError(f"{item!r}: one of {GR.SWITCHES}")
        out[key] = value.strip()
    return out


def run_gr(ns, ens, log) -> dict:
    """The engine opened in this process with the gated residual's slab read and write wrapped by the tap (tt/slab/gr_tap.py) for the
    --gr-layers backbone layers (both blocks); the `qsa` mode's two requests (`p0`: a 2048-row slab from position 0; `last`: the far
    slab of --prompt-name), each followed by the tap's read and the CPU analysis against the float64 oracle (tt/slab/gr_stats.py).
    The tap is installed after the engine's environment check (it refuses an earlier ttnn import) and before the warm passes, as
    tt/tools/decode_profile.py installs its labels."""
    served = tap_environment("gr", ns, ens)
    from slab import gr as _gr_mod
    variant = dict(getattr(ns, "gr_variant", None) or {})
    for key, value in variant.items():                       # (the switches that move bits: ours, its warm and its timing alike)
        setattr(_gr_mod, key, value)
    import importlib
    import engine_main as M
    M.pin_cpus(ens)
    M.demo_environment(ens)
    from engine_backend import GenRequest
    import engine_demo
    from engine_demo import DemoBackend
    from slab import gr_tap as tap_mod
    installed: dict = {}
    check_env = engine_demo.DeviceRuntime._check_env
    ours_runs = bool(ns.gr_ours or ns.gr_programs)
    warmed: list = []
    late: list = []                                              # a block first seen after the engine's start: never warmed
    started = [False]

    def check_env_then_tap(self):
        check_env(self)
        import ttnn as _ttnn_mod
        installed.update(tap_mod.install(importlib.import_module, _ttnn_mod))
        if ours_runs:                                            # ours built in the engine's warm passes (incident 2026-12-05)
            tap_mod.WARM.append(lambda module, key, entry: late.append(key) if started[0]
                                else warmed.append(warm_ours_gr(_ttnn_mod, entry, key)))
    engine_demo.DeviceRuntime._check_env = check_env_then_tap
    by_name = {json.loads(l)["name"]: json.loads(l) for l in Path(ns.prompt_ids).read_text().splitlines() if l.strip()}
    prompts = [("p0", by_name[ns.p0_prompt_name]["ids"][: ns.p0_tokens]), ("last", by_name[ns.prompt_name]["ids"])]
    report: dict = {"mode": "gr", "layers": list(ns.gr_layers), "rows": ns.rows, "engine_args": ns.engine_argv, "variant": variant,
                    "tap_engine": served,
                    "prompts": {name: {"tokens": len(ids)} for name, ids in prompts}}

    class Hk:
        def on_progress(self, done, total):
            pass

        def on_token(self, t):
            pass

        def should_stop(self):
            return None
    backend = DemoBackend(ens)
    guard = None
    t_open = time.monotonic()
    try:
        with bounded("the engine start (load, warm passes, slab captures)", START_BUDGET_S, log):
            report["info"] = backend.start(log)
        report["start_s"] = round(time.monotonic() - t_open, 1)
        report["installed"] = installed.get("installed", [])
        started[0] = True
        if ours_runs:
            report["warmed"] = sorted(f"{k[0]}:{k[1]}" for k in warmed)
        import ttnn
        chain = backend.session.chain
        guard = MissGuard(chain.mesh, getattr(chain, "misses_forbidden", False))
        guard.restore()
        report["miss_guard"] = {"engine_forbids": guard.engine_forbids}
        weights: dict = {}
        keys = [(layer, block) for layer in ns.gr_layers for block in ("attn", "mlp")]
        for name, ids in prompts:
            with bounded(f"the {name} request ({len(ids)} tokens)", STEP_BUDGET_S, log):
                res = backend.generate(GenRequest(max_new=1, ids=list(ids), sampling=None, keys={}), Hk())
            report["prompts"][name]["finish"] = res.finish
            missing = [k for k in keys if not all(n in tap_mod.TAP.get(k, {}) for n in (*tap_mod.NAMES["read"], *tap_mod.NAMES["write"]))]
            if missing:
                report["error"] = (f"the tap did not see {missing}: not installed ({report['installed']}), a layer index out of range, or "
                                   f"the prompt had no {ns.rows}-row slab")
                return report
            report[name] = {}
            for key in keys:
                tag = f"{key[0]}:{key[1]}"
                with bounded(f"reading the {name} tap of {tag}", STEP_BUDGET_S, log), guard.allowed():
                    dev = read_gr_tap(ttnn, tap_mod.TAP[key])
                    if key not in weights:
                        weights[key] = read_gr_weights(ttnn, tap_mod.TAP[key]["module"])
                t0 = time.monotonic()
                report[name][tag] = analyze_gr(dev, weights[key])
                report[name][tag]["analysis_s"] = round(time.monotonic() - t0, 1)
                if ours_runs and key not in warmed:                  # never built before the captures: not run (owned memory)
                    report[name][tag]["not_warmed"] = True
                elif ns.gr_ours:
                    tail = tail_rows(len(ids), ns.rows) if getattr(ns, "tail", False) and name == "last" else None
                    report[name][tag]["ours"] = check_ours_gr(ttnn, chain.mesh, tap_mod.TAP[key], dev, weights[key], ns, log, guard,
                                                              installed, f"{name} {tag}", tail=tail)
                if ns.gr_programs and key in warmed:
                    report[name][tag]["programs"] = time_gr_programs(ttnn, chain.mesh, tap_mod.TAP[key], ns.reps, log, guard,
                                                                     f"{name} {tag}")
                    log(json.dumps({"programs": {name: {tag: report[name][tag]["programs"]}}}))
                del dev
                log(json.dumps({name: {tag: gr_summary(report[name][tag])}}))
        report["tap"] = {f"{k[0]}:{k[1]}": {"reads": v.get("reads"), "writes": v.get("writes")} for k, v in tap_mod.TAP.items()}
        report["verdict_contract"] = {"pass": all(report[n][t]["contract"]["pass"] for n, _ in prompts for t in report[n])}
        if late:
            report["late"] = sorted(f"{k[0]}:{k[1]}" for k in late)
        if ns.gr_ours:
            recs = [report[n][t]["ours"] for n, _ in prompts for t in report[n] if "ours" in report[n][t]]
            complete = bool(recs) and len(recs) == sum(len(report[n]) for n, _ in prompts)
            report["verdict_repeat"] = {"pass": complete and all(r["repeat_equal"] for r in recs)}
            report["verdict_layouts"] = {"pass": complete and all(r["layouts_equal"] for r in recs)}
            report["verdict_projections"] = {"pass": complete and all(r.get("projections_equal") for r in recs)}
            speed = {f"{n} {t}": speed_gr(report[n][t]["ours"].get("ms") or {}) for n, _ in prompts for t in report[n]
                     if "ours" in report[n][t]}
            report["verdict_speed"] = {"pass": complete and all(v["faster"] for v in speed.values()), "cases": speed}
            contract = all(r["contract"]["shapes"] and r["contract"]["inj_replicated"] for r in recs)
            if getattr(ns, "tail", False):
                tails = [report["last"][t]["ours"].get("tail") for t in report.get("last", {}) if "ours" in report["last"][t]]
                report["verdict_tail"] = {"pass": bool(tails) and all(x is not None and x["verdict"]["accuracy"] for x in tails),
                                          "tapped": len(tails)}
            report["verdict_gr"] = {"pass": complete and contract and all(r["verdict"]["pass"] for r in recs), "contract": contract,
                                    "kernel": all(r["verdict"]["kernel"] for r in recs),
                                    "accuracy": all(r["verdict"]["accuracy"] for r in recs)}
        report["summary"] = {n: {t: gr_summary(report[n][t]) for t in report[n]} for n, _ in prompts}
    finally:
        engine_demo.DeviceRuntime._check_env = check_env
        if guard is not None:
            guard.restore()
        try:
            tap_mod.release()                                    # no slab trace replays after this
        except Exception as e:                                   # noqa: BLE001
            report["release_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        tap_mod.uninstall()
        report["close_errors"] = backend.close()
    return report


def read_gr_tap(ttnn, entry: dict) -> dict:
    """One (layer, block)'s tapped copies per chip as float torch: res_in / res_out [4, rows, 640], blk_out / blk_in [rows, 640], inj
    [rows, 4]."""
    def chips(t, squeeze):
        out = [ttnn.to_torch(d).float()[0] for d in ttnn.get_device_tensors(t)]
        return [x[0] for x in out] if squeeze else out
    return {"res_in": chips(entry["res_in"], False), "res_out": chips(entry["res_out"], False), "blk_out": chips(entry["blk_out"], True),
            "blk_in": chips(entry["blk_in"], True), "inj": chips(entry["inj"], True)}


def read_gr_weights(ttnn, module) -> list:
    """The GR module's device weights per chip (tt/slab/gr_stats.host_weights): norm_scale [1, 4, 1, 640] fp32, down_inject [1, 1, 2560,
    384] and up [1, 1, 384, 2560] BF16 (width-sharded in DRAM for the decode matmuls: moved to an interleaved copy first, freed at once)."""
    from slab import gr_stats as G
    w = module.weights
    host = {}
    for name in ("norm_scale", "down_inject", "up"):
        t = getattr(w, name)
        # only a sharded weight gets a copy (to_memory_config may hand back the tensor itself when nothing changes: never free that)
        copy = t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
        tmp = ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG) if copy else t
        try:
            host[name] = [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(tmp)]
        finally:
            if copy and tmp.buffer_address() != t.buffer_address():
                ttnn.deallocate(tmp)
    return [G.host_weights(host["norm_scale"][c], host["down_inject"][c], host["up"][c]) for c in range(len(host["up"]))]


def analyze_gr(dev: dict, w_chips: list) -> dict:
    """The contract (shapes, finite, the injection replicated) and tt/slab/gr_stats.compare."""
    from slab import gr_stats as G
    rows = int(dev["res_in"][0].shape[1])
    shapes_ok = (all(tuple(x.shape) == (G.B, rows, G.HL) for x in dev["res_in"] + dev["res_out"])
                 and all(tuple(x.shape) == (rows, G.HL) for x in dev["blk_out"] + dev["blk_in"])
                 and all(tuple(x.shape)[-1] == G.B for x in dev["inj"]) and len(w_chips) == len(dev["res_in"]))
    finite = all(bool(x.isfinite().all()) for v in dev.values() for x in v)
    rep = G.compare(dev, w_chips)
    rep["contract"] = {"pass": bool(shapes_ok and finite and rep["inj_replicated"]), "shapes": shapes_ok, "finite": finite,
                       "inj_replicated": rep["inj_replicated"]}
    return rep


def gr_summary(rep: dict) -> dict:
    """The worst chip of each comparison: (PCC, rel)."""
    from slab import gr_stats as G
    w = lambda chips: (lambda x: (x.get("pcc"), x.get("rel")))(G.worst(chips))      # noqa: E731
    d = rep["demo_vs_oracle"]
    out = {"demo_block": w(d["block"]), "demo_inj": (d["inj"].get("pcc"), d["inj"].get("rel")), "demo_res_out": w(d["res_out"]),
           "write_alone": w(rep["write_alone_vs_demo"])}
    for name, m in rep["models"].items():
        out[f"model_{name}_block"] = w(m["block_vs_oracle"])
    out["model_demo_vs_demo_block"] = w(rep["models"]["demo"]["block_vs_demo"])
    if rep.get("not_warmed"):
        out["not_warmed"] = True
    if "ours" in rep:
        o = rep["ours"]
        out["ours"] = {"verdict": o["verdict"]["pass"], "repeat": o["repeat_equal"], "layouts_equal": o.get("layouts_equal"),
                       "projections_equal": o.get("projections_equal"),
                       "ms": o.get("ms"), "speed": speed_gr(o.get("ms") or {}),
                       **{f"{k}": w(o["ours"][k]) for k in ("block", "inj", "res_out")},
                       **{f"demo_{k}": w(o["demo"][k]) for k in ("block", "inj", "res_out")},
                       "vs_demo_block": w(o["ours_vs_demo"]["block"]), "vs_model_block": w(o["ours_vs_model"]["block"])}
    return out


def speed_gr(ms: dict) -> dict:
    """The speed verdict for one tapped (layer, block), ms a call: our read + write (gr.LAYOUT, gr.PROJECTION) faster than the
    reference layout's (`old`, gr.REFERENCE_LAYOUT), and, where timed, our read faster than ours with the copying projections."""
    try:
        new, old = ms["ours_read"] + ms["ours_write"], ms["old_read"] + ms["old_write"]
    except (KeyError, TypeError):
        return {"faster": False, "missing": True}
    out = {"faster": new < old, "ours": round(new, 4), "old": round(old, 4), "saved_ms_a_slab": round((old - new) * 96, 2)}
    if isinstance(ms.get("copy_read"), (int, float)):
        out["projections_faster"] = ms["ours_read"] < ms["copy_read"]
        out["projections_saved_ms_a_slab"] = round((ms["copy_read"] - ms["ours_read"]) * 96, 2)
        out["faster"] = out["faster"] and out["projections_faster"]
    return out


def check_ours_gr(ttnn, mesh, entry: dict, dev: dict, w_chips: list, ns, log, guard, installed: dict, what: str,
                  tail: tuple[int, int] | None = None) -> dict:
    """RP2a-1 step (b) and RP2a-2 for one tapped (layer, block): our read and write (tt/slab/gr.py) on copies of the tapped residual
    and block written, with the layer's module: twice in gr.LAYOUT and once in gr.REFERENCE_LAYOUT (their outputs must be the same bits),
    the CPU comparison (gr_stats.compare_ours, verdict_ours), then the timing of both layouts and the demo's (time_gr)."""
    from slab import gr as GR
    from slab import gr_stats as G
    with bounded(f"our GR read and write on the {what} tap (first runs)", STEP_BUDGET_S, log), guard.allowed():
        ours = run_ours_gr(ttnn, entry)
        again = run_ours_gr(ttnn, entry)
        old = run_ours_gr(ttnn, entry, layout=gr_reference_layout(), **GR.defaults())
        copied = run_ours_gr(ttnn, entry, projections="copy")
    rec = G.compare_ours(dev, ours, w_chips)
    rec["repeat_equal"] = all(bool((a == b).all()) for k in ("blk_out", "inj", "res_out") for a, b in zip(ours[k], again[k]))
    rec["layouts_equal"] = all(a.shape == b.shape and bool(torch_equal(a, b)) for k in ("blk_out", "inj", "res_out")
                               for a, b in zip(ours[k], old[k]))
    rec["projections_equal"] = all(a.shape == b.shape and bool(torch_equal(a, b)) for k in ("blk_out", "inj", "res_out")
                                   for a, b in zip(ours[k], copied[k]))
    rec["verdict"] = G.verdict_ours(rec)
    if tail is not None:                                     # the tail fold's rows of the slab (docs/tt/prefill-tail-fold.md §4)
        rec["tail"] = G.compare_ours(gr_rows(dev, *tail), gr_rows(ours, *tail), w_chips)
        rec["tail"]["rows"] = list(tail)
        rec["tail"]["verdict"] = G.verdict_ours(rec["tail"])
    rec["contract"] = {"shapes": (all(tuple(x.shape) == tuple(y.shape) for k in ("blk_out", "res_out") for x, y in zip(ours[k], dev[k]))
                                  and all(tuple(x.shape) == tuple(y.shape) for x, y in zip(ours["inj"], dev["inj"]))),
                       "inj_replicated": all(bool((x == ours["inj"][0]).all()) for x in ours["inj"][1:])}
    rec["ms"] = time_gr(ttnn, mesh, entry, ns.reps, log, guard, installed, what)
    del ours, again, old, copied
    log(json.dumps({"ours": {what: {"verdict": rec["verdict"]["pass"], "repeat": rec["repeat_equal"], "layouts_equal": rec["layouts_equal"],
                                    "projections_equal": rec["projections_equal"], "ms": rec["ms"]}}}))
    return rec


def torch_equal(a, b) -> bool:
    """Bit for bit (the values as float: BF16 and fp32 convert exactly; NaN equal to NaN in the same place)."""
    import torch
    return bool(torch.equal(torch.nan_to_num(a, nan=7.0), torch.nan_to_num(b, nan=7.0)) and torch.equal(a.isnan(), b.isnan()))


def warm_ours_gr(ttnn, entry: dict, key):
    """Our read and write in every layout on copies of a (layer, block)'s first tapped slab, inside the engine's eager warm pass
    (gr_tap.WARM), everything they make freed: their programs, and the device memory some own (our fp32 statistics' all-gather and its
    semaphores), exist before the engine's trace captures, as in serving (incident 2026-12-05). Returns the key."""
    from slab import gr as GR
    module = entry["module"]
    variant = any(getattr(GR, key) != values[0] for key, values in GR.SWITCHES.items())
    for layout in sorted({GR.LAYOUT, GR.REFERENCE_LAYOUT}):
        for projections, switches in ((p, s) for p in GR.PROJECTIONS for s in ([{}, GR.defaults()] if variant else [{}])):
            res, y = _gr_copies(ttnn, entry)
            block, state = GR.read_rows(module, res, layout=layout, projections=projections, **switches)
            out = GR.write_rows(module, y, state, layout=layout)
            for t in (block, state.injection, out, res, y):
                ttnn.deallocate(t)
    return key


def _gr_copies(ttnn, entry: dict):
    dram = ttnn.DRAM_MEMORY_CONFIG
    return ttnn.clone(entry["res_in"], memory_config=dram), ttnn.clone(entry["blk_in"], memory_config=dram)


def gr_reference_layout() -> int:
    """What ours is compared with: gr.REFERENCE_LAYOUT with the switches' bit-keeping values; with a --gr-variant on, gr.LAYOUT with
    them, so the comparison isolates the switches."""
    from slab import gr as GR
    variant = any(getattr(GR, key) != values[0] for key, values in GR.SWITCHES.items())
    return GR.LAYOUT if variant else GR.REFERENCE_LAYOUT


def run_ours_gr(ttnn, entry: dict, layout: int | None = None, projections: str | None = None, **switches) -> dict:
    """Our read then write (gr.LAYOUT and gr.PROJECTION, or those named) on fresh copies of the tapped residual and block written; per chip
    blk_out [rows, 640], inj [rows, 4] (the branches' coefficients, columns 0..3 of our [rows, 32]) and res_out [4, rows, 640], as float
    torch. Everything is freed."""
    from slab import gr as GR
    module = entry["module"]
    res, y = _gr_copies(ttnn, entry)
    block, state = GR.read_rows(module, res, layout=layout, projections=projections, **switches)
    out = GR.write_rows(module, y, state, layout=layout)

    def chips(t):
        return [ttnn.to_torch(d).float()[0] for d in ttnn.get_device_tensors(t)]
    try:
        return {"blk_out": [x[0] for x in chips(block)], "inj": [x[0][:, :4] for x in chips(state.injection)], "res_out": chips(out)}
    finally:
        for t in (block, state.injection, out, res, y):
            ttnn.deallocate(t)


def time_gr(ttnn, mesh, entry: dict, reps: int, log, guard, installed: dict, what: str) -> dict:
    """Our read and write (gr.LAYOUT and gr.PROJECTION: `ours`; the same layout with the demo's copying projections: `copy`; RP2a-1's
    gr.REFERENCE_LAYOUT: `old`), the demo's read and the demo's write, each timed in a trace
    (time_trace) on copies of the tapped inputs with the layer's module; every call warmed eagerly first with misses allowed (the
    demo's calls on a copy may be programs the engine never ran). A write takes a state made by a read of the same side, outside the
    trace. Each read's injection is kept with its block until the trace is released."""
    from slab import gr as GR
    module = entry["module"]
    res, y = _gr_copies(ttnn, entry)
    demo_read, demo_write = installed["read_rows"], installed["write_rows"]
    sides = {"ours": (lambda r: GR.read_rows(module, r), lambda b, st: GR.write_rows(module, b, st)),
             "copy": (lambda r: GR.read_rows(module, r, projections="copy"), lambda b, st: GR.write_rows(module, b, st)),
             "old": (lambda r: GR.read_rows(module, r, layout=gr_reference_layout(), **GR.defaults()),
                     lambda b, st: GR.write_rows(module, b, st, layout=gr_reference_layout())),
             "demo": (lambda r: demo_read(module, r), lambda b, st: demo_write(module, b, st))}
    out: dict = {}
    extra: list = []
    states: list = []
    try:
        for side, (read, write) in sides.items():
            with bounded(f"the {side} GR read for the write's state ({what})", STEP_BUDGET_S, log), guard.allowed():
                blk0, st0 = read(res)
                ttnn.deallocate(blk0)
                states.append(st0)

            def read_call(read=read):
                b, st = read(res)
                extra.append(st.injection)
                return b

            def write_call(write=write, st0=st0):
                return write(y, st0)
            for op, call in (("read", read_call), ("write", write_call)):
                with bounded(f"the {side} GR {op} warm call ({what})", STEP_BUDGET_S, log), guard.allowed():
                    ttnn.deallocate(call())
                    ttnn.synchronize_device(mesh)
                keep: list = []
                out[f"{side}_{op}"] = time_trace(ttnn, mesh, call, reps, keep, log, f"the timing trace of the {side} GR {op} ({what})",
                                                 guard)
                for t in keep:
                    ttnn.deallocate(t)
                for t in extra:
                    ttnn.deallocate(t)
                extra.clear()
    finally:
        for st in states:
            ttnn.deallocate(st.injection)
        for t in (res, y):
            ttnn.deallocate(t)
    return out


def run_ple(ns, ens, log) -> dict:
    """The engine opened in this process with the PLE layer's slab pass wrapped by the tap (tt/slab/ple_tap.py); the `qsa` mode's two
    requests, each followed per slab form (full, padded) by the tap's read, our one-pass (tt/slab/ple.py) on copies of the same inputs
    (twice, then timed next to the demo's own pass on the same copies) and the CPU analysis (tt/slab/ple_stats.py). The tap goes in
    after the engine's environment check, as in `gr`."""
    served = tap_environment("ple", ns, ens)
    import importlib
    import engine_main as M
    M.pin_cpus(ens)
    M.demo_environment(ens)
    from engine_backend import GenRequest
    import engine_demo
    from engine_demo import DemoBackend
    from slab import ple_stats as PS
    from slab import ple_tap as tap_mod
    installed: dict = {}
    check_env = engine_demo.DeviceRuntime._check_env

    warmed: list = []

    def check_env_then_tap(self):
        check_env(self)
        import ttnn as _ttnn_mod
        installed.update(tap_mod.install(importlib.import_module, _ttnn_mod))
        tap_mod.WARM.append(lambda layer, form, entry: warmed.append(warm_ours_ple(_ttnn_mod, entry, form)))
    engine_demo.DeviceRuntime._check_env = check_env_then_tap
    by_name = {json.loads(l)["name"]: json.loads(l) for l in Path(ns.prompt_ids).read_text().splitlines() if l.strip()}
    prompts = [("p0", by_name[ns.p0_prompt_name]["ids"][: ns.p0_tokens]), ("last", by_name[ns.prompt_name]["ids"])]
    report: dict = {"mode": "ple", "rows": ns.rows, "engine_args": ns.engine_argv, "tap_engine": served,
                    "prompts": {name: {"tokens": len(ids)} for name, ids in prompts}}

    class Hk:
        def on_progress(self, done, total):
            pass

        def on_token(self, t):
            pass

        def should_stop(self):
            return None
    backend = DemoBackend(ens)
    guard = None
    t_open = time.monotonic()
    try:
        with bounded("the engine start (load, warm passes, slab captures)", START_BUDGET_S, log):
            report["info"] = backend.start(log)
        report["start_s"] = round(time.monotonic() - t_open, 1)
        report["installed"] = installed.get("installed", [])
        report["warmed"] = sorted(warmed)                            # the forms whose programs of ours were built before the captures
        import ttnn
        chain = backend.session.chain
        guard = MissGuard(chain.mesh, getattr(chain, "misses_forbidden", False))
        guard.restore()
        report["miss_guard"] = {"engine_forbids": guard.engine_forbids}
        w = None
        for name, ids in prompts:
            with bounded(f"the {name} request ({len(ids)} tokens)", STEP_BUDGET_S, log):
                res = backend.generate(GenRequest(max_new=1, ids=list(ids), sampling=None, keys={}), Hk())
            report["prompts"][name]["finish"] = res.finish
            report[name] = {}
            for form in ("full", "padded"):
                entry = tap_mod.TAP.get(form, {})
                if not all(n in entry for n in tap_mod.NAMES):
                    report[name][form] = {"missing": True}
                    continue
                if form not in warmed:                               # ours built after the captures could read corrupt owned memory
                    report[name][form] = {"missing": True, "not_warmed": True}
                    continue
                with bounded(f"reading the {name} {form} PLE tap", STEP_BUDGET_S, log), guard.allowed():
                    dev = read_ple_tap(ttnn, entry, form)
                    if w is None:
                        w = PS.full_weights(read_ple_weights(ttnn, entry["layer"].ple))
                with bounded(f"our PLE one-pass on the {name} {form} slab (first runs)", STEP_BUDGET_S, log), guard.allowed():
                    ours = run_ours_ple(ttnn, entry, form)
                    again = run_ours_ple(ttnn, entry, form)
                    control = run_ours_ple(ttnn, entry, form, gamma="demo")
                tail = tail_rows(len(ids), ns.rows) if getattr(ns, "tail", False) and name == "last" and form == "padded" else None
                rec = PS.compare(dev, ours, w, control, tail=tail)
                rec["repeat_equal"] = all(bool((a == b).all()) for k in ("res_out", "hist_out") for a, b in zip(ours[k], again[k]))
                rec["fingerprint"] = round(float(sum(x.double().abs().sum() for x in dev["res_in"])), 3)
                fold = bool(dev.get("accepted")) and dev["accepted"] % 32 != 0
                rec["verdict"] = PS.verdict(rec, fold=fold)
                if tail is not None:                             # each side on the tail rows within the bounds (PS.tail_verdict)
                    rec["tail"] = {"rows": list(tail), **PS.tail_verdict(rec, fold=fold)}
                rec["contract"] = {"pass": ple_contract(dev, ours, ns.rows)}
                with guard.allowed():
                    rec["ms"] = time_ple(ttnn, chain.mesh, entry, form, ns.reps, log, guard, installed["inject"], f"{name} {form}")
                report[name][form] = rec
                del dev, ours, again, control
                log(json.dumps({name: {form: ple_summary(rec)}}))
        if ns.ple_chunks:                                        # after the last request: no slab trace replays after these builds
            entry = tap_mod.TAP.get("full", {})
            if not all(n in entry for n in tap_mod.NAMES):
                report["chunks"] = {"missing": True}
            else:
                with guard.allowed():
                    if w is None:
                        w = PS.full_weights(read_ple_weights(ttnn, entry["layer"].ple))
                    report["chunks"] = check_ple_chunks(ttnn, chain.mesh, entry, w, ns.reps, log, guard)
            chunk_recs = {k: v for k, v in report["chunks"].items() if isinstance(v, dict) and "verdict" in v}
            report["verdict_ple_chunks"] = {"pass": set(chunk_recs) == {str(r) for r in PLE_CHUNK_ROWS}
                                            and all(v["verdict"]["pass"] and v["repeat_equal"] for v in chunk_recs.values()),
                                            "forms": sorted(chunk_recs)}
            log(json.dumps({"chunks": {k: ple_chunk_summary(v) for k, v in chunk_recs.items()}}))
        report["tap"] = {f: {"calls": v.get("calls")} for f, v in tap_mod.TAP.items()}
        recs = [report[n][f] for n, _ in prompts for f in ("full", "padded") if not report[n][f].get("missing")]
        forms = {f for n, _ in prompts for f in ("full", "padded") if not report[n][f].get("missing")}
        report["verdict_contract"] = {"pass": (bool(recs) and all(r["contract"]["pass"] for r in recs)
                                               and set(warmed) == {"full", "padded"}),
                                      "forms": sorted(forms), "warmed": sorted(warmed)}
        report["verdict_repeat"] = {"pass": bool(recs) and all(r["repeat_equal"] for r in recs)}
        report["verdict_ple"] = {"pass": bool(recs) and all(r["verdict"]["pass"] for r in recs) and forms == {"full", "padded"},
                                 "forms": sorted(forms)}
        if getattr(ns, "tail", False):
            t = report.get("last", {}).get("padded", {}).get("tail", {})
            report["verdict_tail"] = {"pass": bool(t.get("chips")) and bool(t.get("pass")), "chips": len(t.get("chips", [])),
                                      "rounding": t.get("rounding"), **({"demo_history": t["demo_history"]} if "demo_history" in t else {})}
        report["summary"] = {n: {f: ple_summary(report[n][f]) for f in report[n]} for n, _ in prompts}
    finally:
        engine_demo.DeviceRuntime._check_env = check_env
        if guard is not None:
            guard.restore()
        try:
            tap_mod.release()                                    # no slab trace replays after this
        except Exception as e:                                   # noqa: BLE001
            report["release_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        tap_mod.uninstall()
        report["close_errors"] = backend.close()
    return report


PLE_CHUNK_ROWS = (128, 32)            # the PLE layer's chunk forms (tt/slab/ple.py inject_chunk, --prefill-ple every)


def check_ple_chunks(ttnn, mesh, entry: dict, w: dict, reps: int, log, guard) -> dict:
    """The chunk forms on real inputs: the first 128 and 32 rows of a tapped full slab (its residual rows, prepared rows and incoming
    history). Per form, each on fresh rows states of the form's rows (the history copied in): the demo's chunk pass (ple.inject_rows),
    ours (tt/slab/ple.py inject_chunk_with, the reference's gammas; twice: repeat_equal) and the control (ours with the demo's gamma);
    per chip the output and rows_state.normalized (the conv input rows the chunk's own commit reads) against the float64 oracle
    (ple_stats.compare_chunk / verdict_chunk); both passes timed (ms, each call on a clone of the residual rows, which both consume)."""
    import types
    from slab import ple as P
    from slab import ple_stats as PS
    dram = ttnn.DRAM_MEMORY_CONFIG
    layer = entry["layer"]
    Prepared = importlib.import_module(f"{PKG}.ttnn.ple").Qwen38TTNNPLERowsPreparedInput

    def chips(t, first=True):
        return [ttnn.to_torch(d).float()[0] if first else ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]
    out: dict = {}
    for rows in PLE_CHUNK_ROWS:
        res = ttnn.slice(entry["res_in"], (0, 0, 0, 0), (1, 4, rows, 640), memory_config=dram)
        res.update_tensor_topology(entry["res_in"].tensor_topology())
        emb = ttnn.slice(entry["emb"], (0, 0, 0, 0), (1, 1, rows, 640), memory_config=dram)
        emb.update_tensor_topology(entry["emb"].tensor_topology())
        made: list = []
        prep = None

        def state():
            s = layer.ple.allocate_rows_state(rows)
            ttnn.copy(entry["hist_in"], s.history)
            made.append(s)
            return s

        def clone(t):
            c = ttnn.clone(t, memory_config=dram)
            c.update_tensor_topology(t.tensor_topology())
            return c
        try:
            prep = Prepared(clone(emb), (), ())
            ours_prep = types.SimpleNamespace(embedding_rows=prep.embedding_rows)
            runs = {}
            for name, call in (("demo", lambda s: layer.ple.inject_rows(clone(res), prep, s)),
                               ("ours", lambda s: P.inject_chunk_with(layer, clone(res), ours_prep, s, P.GAMMA)),
                               ("again", lambda s: P.inject_chunk_with(layer, clone(res), ours_prep, s, P.GAMMA)),
                               ("control", lambda s: P.inject_chunk_with(layer, clone(res), ours_prep, s, "demo"))):
                s = state()
                with bounded(f"the {name} PLE chunk pass on {rows} rows (first run)", STEP_BUDGET_S, log):
                    o = call(s)
                    ttnn.synchronize_device(mesh)
                runs[name] = {"res_out": chips(o), "norm": chips(s.normalized)}
                ttnn.deallocate(o)
            dev = {"res_in": [x[:, :rows] for x in chips(entry["res_in"])], "emb": [x[0][:rows] for x in chips(entry["emb"])],
                   "hist_in": chips(entry["hist_in"]), **runs["demo"]}
            rec = PS.compare_chunk(dev, runs["ours"], w, runs["control"])
            rec["verdict"] = PS.verdict_chunk(rec)
            rec["repeat_equal"] = all(bool((a == b).all()) for k in ("res_out", "norm") for a, b in zip(runs["ours"][k], runs["again"][k]))
            rec["ms"] = {}
            for name, call in (("ours", lambda s: P.inject_chunk(layer, clone(res), ours_prep, s)),
                               ("demo", lambda s: layer.ple.inject_rows(clone(res), prep, s))):
                s = state()
                keep: list = []
                rec["ms"][name] = time_trace(ttnn, mesh, lambda s=s, call=call: call(s), reps, keep, log,
                                             f"the {name} PLE chunk pass on {rows} rows, timed", guard)
                for t in keep:
                    ttnn.deallocate(t)
            out[str(rows)] = rec
        finally:
            for s in made:
                s.deallocate()
            ttnn.deallocate(res)
            ttnn.deallocate(emb)
            if prep is not None and prep.active:
                prep.release()
    return out


def ple_chunk_summary(rec: dict) -> dict:
    def w(chips):
        ok = [c for c in chips if c.get("finite")]
        return (min(c["pcc"] for c in ok), max(c["rel"] for c in ok)) if ok and len(ok) == len(chips) else None
    return {"verdict": rec["verdict"], "repeat": rec.get("repeat_equal"), "ms": rec.get("ms"),
            "ours_delta": w(rec["ours"]["delta_vs_oracle"]), "ours_norm": w(rec["ours"]["norm_vs_oracle"]),
            "demo_delta": w(rec["demo"]["delta_vs_oracle"]), "demo_norm": w(rec["demo"]["norm_vs_oracle"]),
            "control_delta": w(rec["control"]["delta_vs_oracle"]) if "control" in rec else None}


def read_ple_tap(ttnn, entry: dict, form: str) -> dict:
    """One form's tapped copies per chip as float torch: res_in / res_out [4, rows, 640], emb [rows, 640], hist_in / hist_out [9, 4,
    640]; accepted (the padded form's committed rows, its slab_pad's host bookkeeping: the last padded replay's), else None."""
    def chips(t):
        return [ttnn.to_torch(d).float()[0] for d in ttnn.get_device_tensors(t)]
    pad = getattr(entry["rows_state"], "slab_pad", None)
    return {"res_in": chips(entry["res_in"]), "res_out": chips(entry["res_out"]), "emb": [x[0] for x in chips(entry["emb"])],
            "hist_in": chips(entry["hist_in"]), "hist_out": chips(entry["hist_out"]),
            "accepted": int(pad.accepted) if form == "padded" and pad is not None and pad.accepted is not None else None}


def read_ple_weights(ttnn, ple) -> list:
    """The PLE's device weights per chip (DRAM interleaved TILE, demo ttnn/ple.py:177-217): key [2560, 2560], value [2560, 640], the
    gammas and the 4 conv taps [4, 640]."""
    w = ple.weights

    def chips(t):
        return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]
    key, value = chips(w.key), chips(w.value)
    g = {n: chips(getattr(w, n)) for n in ("norm_key", "norm_query", "norm_conv")}
    taps = [chips(t) for t in w.conv_taps]
    return [{"key": key[c], "value": value[c], **{n: g[n][c] for n in g}, "taps": [taps[k][c] for k in range(len(taps))]}
            for c in range(len(key))]


def _ple_scratch(ttnn, entry: dict):
    """Copies of a tapped form's inputs: the residual rows, the prepared rows (an object with embedding_rows), a rows state with its own
    history and the demo's slab_pad (only engaged by the caller, for the padded form)."""
    import types
    dram = ttnn.DRAM_MEMORY_CONFIG
    res = ttnn.clone(entry["res_in"], memory_config=dram)
    prep = types.SimpleNamespace(embedding_rows=ttnn.clone(entry["emb"], memory_config=dram))
    state = types.SimpleNamespace(history=ttnn.clone(entry["hist_in"], memory_config=dram),
                                  slab_pad=getattr(entry["rows_state"], "slab_pad", None), rows=getattr(entry["rows_state"], "rows", None))
    return res, prep, state


def warm_ours_ple(ttnn, entry: dict, form: str) -> str:
    """Our one pass with each gamma on copies of a form's first tapped inputs, inside the engine's eager warm pass (ple_tap.WARM; the
    demo's slab pad still engaged for the padded form), everything it makes freed: its programs, and the device memory some of them own
    (the tiled reshape's mapping table, an all-gather's semaphores), exist before the engine's trace captures, as in serving. Returns
    the form."""
    from slab import ple as P
    for gamma in P.GAMMAS:
        res, prep, state = _ple_scratch(ttnn, entry)
        out = P.inject_slab_with(entry["layer"], res, prep, state, gamma)
        for t in (out, res, prep.embedding_rows, state.history):
            ttnn.deallocate(t)
    return form


def run_ours_ple(ttnn, entry: dict, form: str, gamma: str | None = None) -> dict:
    """tt/slab/ple.py inject_slab on copies of the tapped inputs (the padded form with the demo's slab_pad engaged), with ple.GAMMA's
    gammas or the named ones ("demo": the control); per chip res_out and the advanced history, as float torch. The copies are freed."""
    import contextlib
    from slab import ple as P
    res, prep, state = _ple_scratch(ttnn, entry)
    ctx = state.slab_pad.engaged() if form == "padded" else contextlib.nullcontext()
    with ctx:
        out = P.inject_slab_with(entry["layer"], res, prep, state, gamma or P.GAMMA)
    try:
        return {"res_out": [ttnn.to_torch(d).float()[0] for d in ttnn.get_device_tensors(out)],
                "hist_out": [ttnn.to_torch(d).float()[0] for d in ttnn.get_device_tensors(state.history)]}
    finally:
        for t in (out, res, prep.embedding_rows, state.history):
            ttnn.deallocate(t)


def time_ple(ttnn, mesh, entry: dict, form: str, reps: int, log, guard, demo_inject, what: str) -> dict:
    """Ours and the demo's slab pass timed in traces (time_trace) on copies of the tapped inputs; each call clones the residual rows
    (the demo's pass frees them) and the copy is in both times. The demo's pass runs on a fresh 128-row rows state (its own history,
    the demo's slab_pad), warmed once first."""
    import contextlib
    from slab import ple as P
    dram = ttnn.DRAM_MEMORY_CONFIG
    res, prep, state = _ple_scratch(ttnn, entry)
    layer = entry["layer"]
    demo_state = layer.ple.allocate_rows_state(int(entry["rows_state"].rows))
    demo_state.slab_pad = state.slab_pad
    ttnn.copy(entry["hist_in"], demo_state.history)
    out: dict = {}
    try:
        ctx = state.slab_pad.engaged() if form == "padded" else contextlib.nullcontext()
        with ctx:
            def ours():
                r = ttnn.clone(res, memory_config=dram)
                o = P.inject_slab(layer, r, prep, state)
                ttnn.deallocate(r)
                return o

            def demo():
                return demo_inject(layer, ttnn.clone(res, memory_config=dram), prep, demo_state)
            for name, call in (("ours", ours), ("demo", demo)):
                with guard.allowed():
                    ttnn.deallocate(call())                      # warm (the clone, and anything not yet compiled)
                    ttnn.synchronize_device(mesh)
                keep: list = []
                out[name] = time_trace(ttnn, mesh, call, reps, keep, log, f"the timing trace of the {name} PLE pass ({what})", guard)
                for t in keep:
                    ttnn.deallocate(t)
    finally:
        demo_state.deallocate()
        for t in (res, prep.embedding_rows, state.history):
            ttnn.deallocate(t)
    return out


def time_gr_programs(ttnn, mesh, entry: dict, reps: int, log, guard, what: str) -> dict:
    """The GR speed breakdown on copies of one tapped read and write: every program of the read (the statistics, their all-gather,
    norm, the down projection, the partials' all-gather, mid, the up projection, gate) and the write, each timed alone in a trace
    (time_trace) on inputs made once by an eager read, in gr.LAYOUT with gr.PROJECTION; next to them the kernels in
    gr.REFERENCE_LAYOUT (`norm_ref` ...) and the projections with the demo's weight copy (`mm_down_copy`, `mm_up_copy`); then our 4
    kernels (gr.LAYOUT)
    with work left out (gr.PROBES: 1 no DRAM reads, 2 no arithmetic, 4 no DRAM writes, 7 the CB traffic alone) and on a half and a
    quarter of the grid. Each call warmed eagerly first with misses allowed (the variants compile there); a call's extra outputs
    (norm's inv, mid's injection) stay alive with its main output until the trace is released. Returns ms per call."""
    from slab import gr as GR
    module = entry["module"]
    dram = ttnn.DRAM_MEMORY_CONFIG
    res, y = _gr_copies(ttnn, entry)
    rows = int(res.shape[2])
    gamma = module.weights.norm_scale_rows
    cc = module.compute_config
    base = GR.programs(mesh, rows)
    base0 = GR.programs(mesh, rows, GR.REFERENCE_LAYOUT)
    held: list = []
    extra: list = []

    def first(outs):
        extra.extend(outs[1:])
        return outs[0]

    def down(n, projections=GR.PROJECTION):
        return GR.project(ttnn, module, n, module.weights.down_inject, rows, GR.B * GR.HL, GR.PW, "down", projections, dtype=ttnn.float32)

    def up_proj(low, projections=GR.PROJECTION):
        return GR.project(ttnn, module, low, module.weights.up, rows, GR.PW, GR.B * GR.HL, "up", projections)
    out: dict = {"rows": rows, "grid": base.cores_max, "layout": base.layout, "projections": GR.PROJECTION, "ms": {}, "probes": {},
                 "cores": {}}
    try:
        with bounded(f"the GR intermediates on the {what} tap", STEP_BUDGET_S, log), guard.allowed():
            stats = ttnn.rms_norm_pre_all_gather(res, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=cc)
            gathered = ttnn.all_gather(stats, dim=3, cluster_axis=1, memory_config=dram)
            n, inv = base.norm(res, gathered, gamma)
            n0, inv0 = base0.norm(res, gathered, gamma)                  # (the reference layout's 1 / rms, for its gate)
            partial = down(n)
            parts = ttnn.all_gather(partial, dim=0, cluster_axis=1, memory_config=dram)
            low, inj = base.mid(parts)
            up = up_proj(low)
            held.extend([stats, gathered, n, inv, n0, inv0, partial, parts, low, inj, up])

        def kernels(g, inv_g=inv):
            return {"norm": lambda: first(g.norm(res, gathered, gamma)), "mid": lambda: first(g.mid(parts)),
                    "gate": lambda: g.gate(up, res, inv_g, gamma), "write": lambda: g.write(res, y, inj)}
        steps = {"stats": lambda: ttnn.rms_norm_pre_all_gather(res, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=cc),
                 "ag_stats": lambda: ttnn.all_gather(stats, dim=3, cluster_axis=1, memory_config=dram),
                 "mm_down": lambda: down(n), "ag_partial": lambda: ttnn.all_gather(partial, dim=0, cluster_axis=1, memory_config=dram),
                 "mm_up": lambda: up_proj(low), **kernels(base),
                 "mm_down_copy": lambda: down(n, "copy"), "mm_up_copy": lambda: up_proj(low, "copy"),
                 **{f"{k}_ref": call for k, call in kernels(base0, inv0).items()}}

        def timed(call, label):
            with bounded(f"the {label} warm call ({what})", STEP_BUDGET_S, log), guard.allowed():
                ttnn.deallocate(call())
                ttnn.synchronize_device(mesh)
            keep: list = []
            try:
                return time_trace(ttnn, mesh, call, reps, keep, log, f"the timing trace of {label} ({what})", guard)
            finally:
                for t in keep + extra:
                    ttnn.deallocate(t)
                extra.clear()
        for label, call in steps.items():
            out["ms"][label] = timed(call, label)
        out["ms"]["read_sum"] = round(sum(out["ms"][k] for k in ("stats", "ag_stats", "norm", "mm_down", "ag_partial", "mid", "mm_up",
                                                                  "gate")), 4)
        for probe in [p for p in GR.PROBES if p]:
            g = GR.SlabGr(mesh, rows, probe=probe)
            out["probes"][probe] = {k: timed(call, f"{k} probe {probe}") for k, call in kernels(g).items()}
        for cores in (base.cores_max // 2, base.cores_max // 4):
            g = GR.SlabGr(mesh, rows, cores=cores)
            out["cores"][cores] = {k: timed(call, f"{k} on {cores} cores") for k, call in kernels(g).items()}
    finally:
        for t in held + extra + [res, y]:
            ttnn.deallocate(t)
    return out


def ple_contract(dev: dict, ours: dict, rows: int) -> bool:
    shapes = (all(tuple(x.shape) == (4, rows, 640) for x in dev["res_in"] + dev["res_out"] + ours["res_out"])
              and all(tuple(x.shape) == (9, 4, 640) for x in dev["hist_in"] + dev["hist_out"] + ours["hist_out"])
              and all(tuple(x.shape) == (rows, 640) for x in dev["emb"]))
    finite = all(bool(x.isfinite().all()) for v in (*dev.values(), *ours.values()) if isinstance(v, list) for x in v)
    return bool(shapes and finite)


def ple_summary(rec: dict) -> dict:
    """Worst chip (PCC, rel) of each comparison, the times, the verdicts."""
    if rec.get("missing"):
        return {"missing": True, **({"not_warmed": True} if rec.get("not_warmed") else {})}

    def w(chips):
        ok = [c for c in chips if c.get("finite")]
        return (min(c["pcc"] for c in ok), max(c["rel"] for c in ok)) if ok and len(ok) == len(chips) else None
    return {"accepted": rec.get("accepted"), "ms": rec.get("ms"), "repeat": rec.get("repeat_equal"), "contract": rec["contract"]["pass"],
            "verdict": rec["verdict"]["pass"], "oracle_is_demo": rec["verdict"].get("oracle_is_demo"),
            "control": rec["verdict"].get("control"), "rounding": rec["verdict"].get("rounding"), "inputs": rec.get("inputs"),
            "demo_vs_reference": w(rec["demo"]["delta_vs_reference"]), "ours_vs_demo_oracle": w(rec["ours"]["delta_vs_demo"]),
            "control_delta": w(rec["control"]["delta_vs_oracle"]) if "control" in rec else None,
            "ours_delta": w(rec["ours"]["delta_vs_oracle"]), "demo_delta": w(rec["demo"]["delta_vs_oracle"]),
            "ours_history": w(rec["ours"]["history_vs_oracle"]), "demo_history": w(rec["demo"]["history_vs_oracle"]),
            "ours_vs_demo": {k: w(rec["ours_vs_demo"][k]) for k in ("delta", "history", "res_out")}, "fingerprint": rec.get("fingerprint"),
            "history_rows": {side: {"pass": rec[side]["history_positions"]["pass"], "worst_rel": rec[side]["history_positions"]["worst_rel"],
                                    "closest_distinct_rel": rec[side]["history_positions"]["closest_distinct_rel"]}
                             for side in ("ours", "demo")}}


def run_qsa(ns, ens, log) -> dict:
    """The engine opened in this process with the demo's QSA hook (tt/patches/p1-slab-qsa) set to the tap (tt/slab/qsa_tap.py) for one
    layer; two requests, each followed by the tap's read and the CPU analysis (tt/slab/qsa_stats.py): `p0` (the --p0-prompt-name prompt
    cut to --p0-tokens, so its only 2048-row slab starts at position 0: every complete block selected, a dense causal slab) and `last`
    (--prompt-name, whose last 2048-row slab is the far one, near 30K for code-review-32000-r0). Per request: the sparse index contract,
    the union sizes of 8 / 16 / 32 / 64 / 128-row query tiles, and per chip the demo's attention rows against the float64 oracle on the
    device's own inputs (the baseline of the accuracy gate). Without --tap-only also our kernel (tt/slab/qsa.py) on the same tapped
    inputs: run twice (bit-equal), per chip against the oracle and the demo (verdict_vs_demo, verdict_accuracy as RP1's, verdict_vs_oracle),
    and both timed in traces (MissGuard as `moe`)."""
    served = tap_environment("qsa", ns, ens)
    import engine_main as M
    M.pin_cpus(ens)
    M.demo_environment(ens)
    from engine_backend import GenRequest
    from engine_demo import DemoBackend
    by_name = {json.loads(l)["name"]: json.loads(l) for l in Path(ns.prompt_ids).read_text().splitlines() if l.strip()}
    prompts = [("p0", by_name[ns.p0_prompt_name]["ids"][: ns.p0_tokens]), ("last", by_name[ns.prompt_name]["ids"])]
    report: dict = {"mode": "qsa", "layer": ns.qsa_layer, "rows": ns.rows, "engine_args": ns.engine_argv, "tap_engine": served,
                    "prompts": {name: {"tokens": len(ids)} for name, ids in prompts}}

    class Hk:
        def on_progress(self, done, total):
            pass

        def on_token(self, t):
            pass

        def should_stop(self):
            return None
    backend = DemoBackend(ens)
    tap_mod = guard = None
    t_open = time.monotonic()
    try:
        with bounded("the engine start (load, warm passes, slab captures)", START_BUDGET_S, log):
            report["info"] = backend.start(log)
        report["start_s"] = round(time.monotonic() - t_open, 1)
        import ttnn
        from slab import qsa_tap as tap_mod
        # The session forbids program-cache misses after its warm pass (MissGuard): the requests run in that state; the tap's reads (a
        # slice of the cache, programs the engine never compiled) run with misses allowed, then the engine's state comes back.
        chain = backend.session.chain
        guard = MissGuard(chain.mesh, getattr(chain, "misses_forbidden", False))
        guard.restore()
        report["miss_guard"] = {"engine_forbids": guard.engine_forbids}
        for name, ids in prompts:
            with bounded(f"the {name} request ({len(ids)} tokens)", STEP_BUDGET_S, log):
                res = backend.generate(GenRequest(max_new=1, ids=list(ids), sampling=None, keys={}), Hk())
            report["prompts"][name]["finish"] = res.finish
            if "query" not in tap_mod.TAP:
                report["error"] = ("the tap never ran: the demo hook patch (tt/patches/p1-slab-qsa) is not applied, the layer "
                                   f"{ns.qsa_layer!r} is not a QSA layer, or the prompt had no {ns.rows}-row slab")
                return report
            with bounded(f"reading the {name} tap", STEP_BUDGET_S, log), guard.allowed():
                dev = read_qsa_tap(ttnn, tap_mod.TAP, len(ids) - 1)
            ours = None
            if not ns.tap_only:
                with guard.allowed():                            # our programs compile; the timed traces forbid misses (guard.timed)
                    ours = run_ours_qsa(ttnn, chain.mesh, tap_mod.TAP, ns, report.setdefault("ours", {}), name, log, guard, dev)
            t0 = time.monotonic()
            tail = tail_rows(len(ids), ns.rows, start=dev["P"]) if getattr(ns, "tail", False) and name == "last" else None
            report[name] = analyze_qsa(dev, ours, tail=tail)
            report[name]["analysis_s"] = round(time.monotonic() - t0, 1)
            del dev, ours
            log(json.dumps({name: {k: v for k, v in report[name].items() if k != "unions"}}, default=str))
        report["tap"] = {"calls": tap_mod.TAP.get("calls"), "layer": tap_mod.TAP.get("layer"), "caches": len(tap_mod.TAP.get("caches", ()))}
        report["verdict_contract"] = {"pass": all(report[n]["contract"]["pass"] and report[n]["indices_replicated"] for n, _ in prompts)}
        if not ns.tap_only:
            report.update(qsa_verdicts(report, [n for n, _ in prompts]))
            if getattr(ns, "qsa_blocks", False):
                report["verdict_blocks"] = verdict_blocks({n: report["ours"].get(n, {}).get("blocks") for n, _ in prompts})
            if getattr(ns, "qsa_split", False):
                report["verdict_split"] = verdict_split(report, [n for n, _ in prompts])
            if getattr(ns, "tail", False):
                rows = report.get("last", {}).get("tail", [])
                report["verdict_tail"] = {"pass": bool(rows) and all(r["pass"] for r in rows), "chips": len(rows)}
    finally:
        if guard is not None:
            guard.restore()
        if tap_mod is not None:
            try:
                tap_mod.release()                                # no slab trace replays after this
            except Exception as e:                               # noqa: BLE001
                report["release_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        report["close_errors"] = backend.close()
    return report


def read_qsa_tap(ttnn, tap: dict, prefill_rows: int) -> dict:
    """The tap's copies per chip (query [6, rows, 256], indices [rows, 2080] as int64, the demo's rows [6, rows, 256]) and the layer's
    cache rows [0, P + rows) ([V | K]; P from the rows' own positions, qsa_stats.slab_position), read through a temporary slice freed at
    once."""
    import torch
    from slab import qsa_stats as Q
    q = [ttnn.to_torch(d).float()[0] for d in ttnn.get_device_tensors(tap["query"])]
    idx = []
    for d in ttnn.get_device_tensors(tap["indices"]):
        t = ttnn.to_torch(d).to(torch.int64) & 0xFFFFFFFF
        idx.append(t.reshape(-1, t.shape[-1]))
    out = [ttnn.to_torch(d).float()[0] for d in ttnn.get_device_tensors(tap["out"])]
    rows = int(idx[0].shape[0])
    P = Q.slab_position(idx[0], rows)
    cache_t = tap["state"].packed_kv_cache
    end = min(P + rows, int(cache_t.shape[2]))
    part = ttnn.slice(cache_t, (0, 0, 0, 0), (1, 1, end, 2 * Q.HEAD_DIM))
    try:
        cache = [ttnn.to_torch(d).float().reshape(end, 2 * Q.HEAD_DIM) for d in ttnn.get_device_tensors(part)]
    finally:
        ttnn.deallocate(part)
    return {"q": q, "idx": idx, "out": out, "cache": cache, "P": P, "rows": rows, "real_rows": max(0, min(rows, prefill_rows - P))}


def verdict_accuracy_oracle(chips: list[dict]) -> dict:
    """The QSA accuracy gate, per chip: our rows no further from the float64 oracle than the demo's (rel and PCC). Not RP1's second
    condition (PCC(ours, demo) >= DEMO_PCC): on the QSA rows the demo's own error dominates that number (rp3b-3, 2026-12-04: demo
    against the oracle PCC 0.9958-0.9994, ours 0.99994-0.99997, so PCC(ours, demo) is the demo's 0.996), and the oracle on the device's
    own inputs is the reference. PCC(ours, demo) is reported."""
    rows, ok = [], True
    for c in chips:
        if not all(k in c and c[k].get("finite") for k in ("partial_vs_oracle", "demo_vs_oracle", "vs_demo")):
            return {"pass": False, "why": "missing or not finite: needs the oracle and the demo's rows"}
        o, d, v = c["partial_vs_oracle"], c["demo_vs_oracle"], c["vs_demo"]
        good = o["rel"] <= d["rel"] and o["pcc"] >= d["pcc"]
        ok &= good
        rows.append({"ours_rel": o["rel"], "demo_rel": d["rel"], "ours_pcc": o["pcc"], "demo_pcc": d["pcc"], "vs_demo_pcc": v["pcc"],
                     "pass": good})
    return {"pass": ok and bool(rows), "chips": rows}


def verdict_kernel_qsa(chips: list[dict]) -> dict:
    """The QSA stop (a broken kernel), per chip: our rows within the broken-kernel bar against the float64 oracle (PCC >= QSA_KERNEL_PCC,
    rel <= QSA_KERNEL_REL), or the same bar against the demo's rows (PCC(ours, demo) >= DEMO_PCC, rel <= QSA_KERNEL_REL). A wrong row,
    head, tile or key tile fails both. `via_demo` names a pass through the demo branch only: the bf16 scores' error on a layer whose
    scores run large (rp3c-mtp, 2026-12-04: the MTP layer's zero-centred q / k norms are 2.7 above 1 where the backbone's are 0.3-0.5,
    its scores about 6x larger; ours and the demo rel 0.045-0.082 against the oracle, 0.023-0.032 against each other), reported."""
    rows, ok = [], True
    for c in chips:
        if not all(k in c and c[k].get("finite") for k in ("partial_vs_oracle", "vs_demo")):
            return {"pass": False, "why": "missing or not finite: needs the oracle and the demo's rows"}
        o, v = c["partial_vs_oracle"], c["vs_demo"]
        near_oracle = o["pcc"] >= QSA_KERNEL_PCC and o["rel"] <= QSA_KERNEL_REL
        near_demo = v["pcc"] >= DEMO_PCC and v["rel"] <= QSA_KERNEL_REL
        ok &= near_oracle or near_demo
        rows.append({"near_oracle": near_oracle, "near_demo": near_demo, "oracle_pcc": o["pcc"], "oracle_rel": o["rel"],
                     "vs_demo_pcc": v["pcc"], "vs_demo_rel": v["rel"]})
    return {"pass": ok and bool(rows), "via_demo": bool(rows) and any(not r["near_oracle"] for r in rows), "chips": rows,
            "pcc_min": QSA_KERNEL_PCC, "rel_max": QSA_KERNEL_REL, "vs_demo_pcc_min": DEMO_PCC}


def qsa_verdicts(report: dict, names: list) -> dict:
    """The gates on the QSA rows, per chip and request, for our main shape: verdict_kernel (the stop: verdict_kernel_qsa, a broken
    kernel is far from both the float64 oracle and the demo); verdict_repeat our two runs bit-equal and
    finite, for the main shape and every --qsa-also shape that ran (a kernel that does not repeat is broken at any fidelity);
    verdict_accuracy (the decision: verdict_accuracy_oracle); verdict_vs_demo (PCC(ours, demo) >= DEMO_PCC) and verdict_vs_oracle
    (EXIT_PCC, EXIT_REL) reported. A request without our rows on every chip fails them all. The --qsa-also shapes: the same verdicts per
    shape under also_verdicts (reported, not a gate: the main shape is HiFi4)."""
    def chips_of(fields) -> list | None:
        out = []
        for n in names:
            o, d, v = fields(report[n])
            if not d or len(o) != len(d) or len(v) != len(d):
                return None
            out += [{"partial_vs_oracle": a, "demo_vs_oracle": b, "vs_demo": c} for a, b, c in zip(o, d, v)]
        return out

    def gate(chips, recs) -> dict:
        if chips is None:
            no = {"pass": False, "why": "our rows are missing for a request (see ours.*.error)"}
            return {"verdict_kernel": no, "verdict_vs_demo": no, "verdict_accuracy": no, "verdict_vs_oracle": no, "verdict_repeat": no}
        return {"verdict_kernel": verdict_kernel_qsa(chips),
                "verdict_vs_demo": verdict(chips, "vs_demo", pcc=DEMO_PCC, rel=1.0), "verdict_accuracy": verdict_accuracy_oracle(chips),
                "verdict_vs_oracle": verdict(chips, "partial_vs_oracle"),
                "verdict_repeat": {"pass": all(r.get("repeat_equal") and r.get("finite") for r in recs)}}
    ours = report.get("ours", {})
    out = gate(chips_of(lambda r: (r.get("ours_vs_oracle", []), r["demo_vs_oracle"], r.get("ours_vs_demo", []))),
               [ours.get(n, {}) for n in names])
    also_ran = [r for n in names for r in ours.get(n, {}).get("also", {}).values() if "error" not in r]
    out["verdict_repeat"] = {"pass": out["verdict_repeat"]["pass"] and all(r.get("repeat_equal") and r.get("finite") for r in also_ran),
                             "also_shapes_ran": len(also_ran)}
    keys = sorted({k for n in names for k in report[n].get("also", {})})
    if keys:
        out["also_verdicts"] = {}
        for k in keys:
            g = gate(chips_of(lambda r, k=k: (r.get("also", {}).get(k, {}).get("vs_oracle", []), r["demo_vs_oracle"],
                                              r.get("also", {}).get(k, {}).get("vs_demo", []))),
                     [ours.get(n, {}).get("also", {}).get(k, {}) for n in names])
            out["also_verdicts"][k] = {name: v["pass"] for name, v in g.items()}
    return out


def run_ours_qsa(ttnn, mesh, tap: dict, ns, ours_rep: dict, name: str, log, guard, dev: dict | None = None) -> dict:
    """Our kernel (tt/slab/qsa.py) on the tapped query, indices and the layer's cache (the caller allows misses: our programs compile),
    the main shape (--qsa-qh, --qsa-skt) and each --qsa-also shape through run_qsa_shape; with --qsa-blocks the main shape's blocks
    select on block ids from the tapped rows (`dev`, read_qsa_tap; run_blocks_select); then the demo's op (its rows on a fresh copy
    of the query, which it releases; one warm call first, as the copy may be a program the engine never ran) timed in a trace with
    misses forbidden. Returns {"qh:skt": per chip [6, rows, 256]}, the main shape first."""
    from slab import qsa as SQ
    cache = tap["state"].packed_kv_cache
    rows, allocated = int(tap["query"].shape[2]), int(cache.shape[-2])
    outs: dict = {}
    rec: dict = {}
    for i, (qh, skt, fid, kvd) in enumerate([(ns.qsa_qh, ns.qsa_skt, "HiFi4", 2), *qsa_shapes(ns.qsa_also)]):
        shape = SQ.QsaShape(rows=rows, allocated=allocated, qh=qh, skt=skt, fidelity=fid, kvd=kvd)
        key = shape.key
        r, got = run_qsa_shape(ttnn, mesh, tap["query"], tap["indices"], cache, shape, ns.reps, log, guard, f"{name} {key}")
        if i == 0:
            rec = r
        else:
            rec.setdefault("also", {})[key] = r
        if got:
            outs[key] = got
        if i == 0 and getattr(ns, "qsa_blocks", False) and dev is not None:
            rec["blocks"] = run_blocks_select(ttnn, mesh, tap["query"], cache, dev, shape, got, ns.reps, log, guard, f"{name} {key}")
        if i == 0 and getattr(ns, "qsa_split", False):
            r_split, got_split = run_split_qsa(ttnn, mesh, tap["query"], tap["indices"], cache, shape, ns.reps, log, guard, f"{name} split",
                                               poison=getattr(ns, "qsa_split_poison", False))
            rec.setdefault("also", {})["split"] = r_split
            if got_split:
                outs["split"] = got_split
    keep: list = []

    def demo_call():
        q = ttnn.clone(tap["query"], memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return tap["attention"]._sparse_attention_local_rows(q, tap["indices"], tap["state"], tap["constants"])
    with bounded(f"the demo's QSA call on the {name} tap (warm)", STEP_BUDGET_S, log):
        w = demo_call()
        ttnn.synchronize_device(mesh)
        ttnn.deallocate(w)
    rec["demo_ms"] = time_trace(ttnn, mesh, demo_call, ns.reps, keep, log, f"the timing trace of the demo's QSA ({name})", guard)
    for t in keep:
        ttnn.deallocate(t)
    ours_rep[name] = rec
    log(json.dumps({"ours": {name: rec}}))
    return outs


def qsa_shapes(spec: str) -> list[tuple[int, int, str, int]]:
    """--qsa-also: "qh:skt[:fidelity][:dN],..." (heads per work item 6 or 3, key tiles per chunk, the compute's fidelity, HiFi4 if
    left out, and the chunks in flight, tt/slab/qsa.py KV_DEPTHS, 2 if left out)."""
    from slab.qsa import FIDELITIES, KV_DEPTHS
    out = []
    for part in (p for p in spec.split(",") if p):
        f = part.split(":")
        fid, kvd = "HiFi4", 2
        ok = len(f) in (2, 3, 4) and f[0].isdigit() and f[1].isdigit() and int(f[0]) in (6, 3) and int(f[1]) >= 1
        for tok in f[2:]:
            if tok in FIDELITIES:
                fid = tok
            elif tok[:1] == "d" and tok[1:].isdigit() and int(tok[1:]) in KV_DEPTHS:
                kvd = int(tok[1:])
            else:
                ok = False
        if not ok:
            raise ValueError(f"{part!r}: qh 6 or 3, skt >= 1, then a fidelity of {FIDELITIES} and / or a depth d2 / d3")
        out.append((int(f[0]), int(f[1]), fid, kvd))
    return out


def blocks_inputs(idx, P: int):
    """The blocks select's inputs from index rows [rows, 2080] (int64 of uint32 words) of a slab at P: each row's block ids [rows, 512]
    (slot 4 k's id / 4 for its first min(complete, 512) slots; the rest 0, which the reader never reads) and whether the rows are those
    ids' expansion (indexer_stats.closed_form: the demo's chain, what the blocks select assumes)."""
    import torch
    from slab import indexer_stats as S
    rows = int(idx.shape[0])
    pos = S.positions(P, rows)
    n = torch.clamp((pos + 1) >> 2, max=S.TOPK)
    ids = (idx[:, : S.BUDGET: S.RATIO] & S.U32) >> 2
    ids = torch.where(torch.arange(S.TOPK)[None, :] < n[:, None], ids, torch.zeros_like(ids))
    return ids, bool(torch.equal(S.closed_form(ids, pos), idx & S.U32))


def run_blocks_select(ttnn, mesh, query, cache, dev: dict, rows_shape, rows_got: list, reps: int, log, guard, what: str) -> dict:
    """The blocks select of `rows_shape` on the same query and cache, its block ids from the tapped rows (blocks_inputs) and the slab's
    position uploaded (replicated, DRAM; used at once, no replay between): twice and timed as run_qsa_shape, against the index rows' run
    (`rows_got`) bit for bit per chip."""
    import torch
    from slab import qsa as SQ
    ids, closed = blocks_inputs(dev["idx"][0], dev["P"])
    rows = int(ids.shape[0])
    rec: dict = {"P": dev["P"], "closed_form": closed,
                 "replicated": all(torch.equal(dev["idx"][0], x) for x in dev["idx"][1:])}
    dram = ttnn.DRAM_MEMORY_CONFIG
    rep_rm = dict(dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=dram,
                  mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    idsd = ttnn.from_torch(ids.reshape(1, 1, rows, SQ.TOPK).to(torch.int32), **rep_rm)
    posd = ttnn.from_torch(torch.full((1, 1, 1, 1), int(dev["P"]), dtype=torch.int32), **rep_rm)
    try:
        SQ.check_blocks(ttnn, idsd, posd, rows)
        shape = dataclasses.replace(rows_shape, select="blocks")
        r, got = run_qsa_shape(ttnn, mesh, query, idsd, cache, shape, reps, log, guard, f"{what} blocks", pos=posd)
    finally:
        ttnn.deallocate(idsd)
        ttnn.deallocate(posd)
    rec.update(r)
    rec["equal_to_rows"] = bool(got) and len(got) == len(rows_got) and all(torch.equal(a, b) for a, b in zip(got, rows_got))
    log(json.dumps({"blocks": what, **{k: v for k, v in rec.items() if k != "shape"}}))
    return rec


def run_split_qsa(ttnn, mesh, query, indices, cache, rows_shape, reps: int, log, guard, what: str,
                  poison: bool = False) -> tuple[dict, list]:
    """The split (tt/slab/qsa_split.py: mark, attend over the whole grid, merge) on the same inputs as `rows_shape`: twice (bit-equal) and
    timed as run_qsa_shape; per chip [6, rows, 256] float. `poison`: both checked runs with NaN in every partial slot first
    (SlabQsaSplit.poison: a slot read unwritten makes NaN rows, caught by `finite` and the oracle; the timing trace runs unpoisoned).
    Errors reported, not raised."""
    import torch
    from slab import qsa_split as SS
    grid = mesh.compute_with_storage_grid_size()
    shape = SS.SplitShape(rows=rows_shape.rows, allocated=rows_shape.allocated, cores=grid.x * grid.y, skt=rows_shape.skt)
    rec: dict = {"shape": dataclasses.asdict(shape), "l1_bytes": shape.l1_bytes(), "cores": shape.cores, "poisoned": bool(poison)}
    try:
        prog = SS.SlabQsaSplit(mesh, shape)
        t0 = time.perf_counter()
        with bounded(f"our QSA split, {what} (first runs)", STEP_BUDGET_S, log):
            a = prog.run(query, indices, cache, poison=poison)
            b = prog.run(query, indices, cache, poison=poison)
            ttnn.synchronize_device(mesh)
        rec["first_runs_s"] = round(time.perf_counter() - t0, 2)
    except Exception as e:                                       # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        return rec, []
    got = [ttnn.to_torch(d).float()[0] for d in ttnn.get_device_tensors(a)]
    again = [ttnn.to_torch(d).float()[0] for d in ttnn.get_device_tensors(b)]
    ttnn.deallocate(a)
    ttnn.deallocate(b)
    rec["repeat_equal"] = all(torch.equal(x, y) for x, y in zip(got, again))
    rec["finite"] = all(bool(torch.isfinite(x).all()) for x in got)
    keep: list = []
    rec["ms"] = time_trace(ttnn, mesh, lambda: prog.run(query, indices, cache), reps, keep, log, f"the timing trace of our QSA split, {what}",
                           guard)
    for t in keep:
        ttnn.deallocate(t)
    log(json.dumps({"ours": what, **{k: v for k, v in rec.items() if k != "shape"}}))
    return rec, got


def verdict_split(report: dict, names: list) -> dict:
    """--qsa-split: the split's gates (its --qsa-also verdicts: kernel, accuracy against the demo per chip, repeat; qsa_verdicts) and, per
    request and chip, its rel and PCC against the float64 oracle next to ours unsplit and the demo's, with the margin to the demo (the
    accuracy rule: split rel <= demo rel, split PCC >= demo PCC); its time a layer against ours unsplit."""
    av = (report.get("also_verdicts") or {}).get("split")
    if not av:
        return {"pass": False, "why": "the split did not run (see ours.*.also.split.error)"}
    chips = []
    for n in names:
        a = report[n].get("also", {}).get("split", {})
        for d, o in enumerate(a.get("vs_oracle", [])):
            demo, ours = report[n]["demo_vs_oracle"][d], report[n]["ours_vs_oracle"][d]
            chips.append({"request": n, "chip": d, "split_rel": o["rel"], "ours_rel": ours["rel"], "demo_rel": demo["rel"],
                          "margin_rel": round(demo["rel"] - o["rel"], 6), "split_pcc": o["pcc"], "demo_pcc": demo["pcc"],
                          "margin_pcc": round(o["pcc"] - demo["pcc"], 7)})
    ms = {n: {"ours": (report.get("ours", {}).get(n) or {}).get("ms"),
              "split": ((report.get("ours", {}).get(n) or {}).get("also", {}).get("split") or {}).get("ms")} for n in names}
    ok = bool(chips) and all(av.get(v) for v in ("verdict_kernel", "verdict_accuracy", "verdict_repeat"))
    return {"pass": ok, "gates": av, "min_margin_rel": min((c["margin_rel"] for c in chips), default=None),
            "min_margin_pcc": min((c["margin_pcc"] for c in chips), default=None), "chips": chips, "ms": ms}


def verdict_blocks(recs: dict) -> dict:
    """--qsa-blocks: per request the tapped rows are their block ids' expansion, and the blocks select's rows equal the index rows' bit
    for bit and repeat; its time against the index rows' (the main shape's ms), reported."""
    out, ok = {}, bool(recs)
    for name, r in recs.items():
        if not r:
            out[name], ok = {"pass": False, "why": "not run"}, False
            continue
        good = bool(r.get("closed_form") and r.get("replicated") and r.get("equal_to_rows") and r.get("repeat_equal") and r.get("finite"))
        ok &= good
        out[name] = {"pass": good, "closed_form": r.get("closed_form"), "equal_to_rows": r.get("equal_to_rows"),
                     "repeat_equal": r.get("repeat_equal"), "ms": r.get("ms"), "error": r.get("error")}
    return {"pass": ok, "requests": out}


def run_qsa_shape(ttnn, mesh, query, indices, cache, shape, reps: int, log, guard, what: str, pos=None) -> tuple[dict, list]:
    """One shape of our kernel on given inputs: two runs (compiled with misses allowed; bit-equal), per chip [6, rows, 256] float, the
    time in a trace. A shape whose circular buffers do not fit is reported, not raised. The blocks select: `indices` the block ids,
    `pos` the position."""
    import torch
    from slab import qsa as SQ
    rec: dict = {"shape": dataclasses.asdict(shape), "l1_bytes": shape.l1_bytes()}
    try:
        prog = SQ.SlabQsa(mesh, shape)
        rec["cores"], rec["max_items"] = len(prog.cores), prog.max_items
        t0 = time.perf_counter()
        with bounded(f"our QSA attention, {what} (first runs)", STEP_BUDGET_S, log):
            a = prog.run(query, indices, cache, pos)
            b = prog.run(query, indices, cache, pos)
            ttnn.synchronize_device(mesh)
        rec["first_runs_s"] = round(time.perf_counter() - t0, 2)
    except Exception as e:                                       # noqa: BLE001  (e.g. the circular buffers do not fit: reported)
        rec["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        return rec, []
    got = [ttnn.to_torch(d).float()[0] for d in ttnn.get_device_tensors(a)]
    again = [ttnn.to_torch(d).float()[0] for d in ttnn.get_device_tensors(b)]
    ttnn.deallocate(a)
    ttnn.deallocate(b)
    rec["repeat_equal"] = all(torch.equal(x, y) for x, y in zip(got, again))
    rec["finite"] = all(bool(torch.isfinite(x).all()) for x in got)
    keep: list = []
    rec["ms"] = time_trace(ttnn, mesh, lambda: prog.run(query, indices, cache, pos), reps, keep, log,
                           f"the timing trace of our QSA, {what}", guard)
    for t in keep:
        ttnn.deallocate(t)
    log(json.dumps({"ours": what, **rec}))
    return rec, got


def qsa_probes(spec: str) -> list[int]:
    """--qsa-probes: "8,4,3": tt/slab/qsa.py PROBE_* bit sets (1 no gather, 2 no masks, 4 no math, 8 one chunk an item, 16 no
    marking, 32 no mask add, 64 no tilize, 128 no matmuls), each nonzero."""
    from slab.qsa import PROBE_ALL
    out = [int(p) for p in spec.split(",") if p]
    if any(not 0 < p <= PROBE_ALL for p in out):
        raise ValueError(f"{spec!r}: probe bit sets 1..{PROBE_ALL}")
    return out


def time_qsa_probe(ttnn, mesh, query, indices, cache, shape, reps: int, log, guard, what: str) -> dict:
    """One probe variant of our kernel (timing only): one run (compiled, bounded), then the time in a trace; errors reported."""
    from slab import qsa as SQ
    rec: dict = {"probe": shape.probe}
    try:
        prog = SQ.SlabQsa(mesh, shape)
        with bounded(f"our QSA attention, {what} (first run)", STEP_BUDGET_S, log):
            ttnn.deallocate(prog.run(query, indices, cache))
            ttnn.synchronize_device(mesh)
    except Exception as e:                                       # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        return rec
    keep: list = []
    rec["ms"] = time_trace(ttnn, mesh, lambda: prog.run(query, indices, cache), reps, keep, log, f"the timing trace of our QSA, {what}",
                           guard)
    for t in keep:
        ttnn.deallocate(t)
    log(json.dumps({"probe": what, **rec}))
    return rec


# qsa-synthetic's gate against the float64 oracle: a broken kernel, not the accuracy (that is verdict_accuracy against the demo on real
# slabs). rp3s (2026-12-04): HiFi4 rel 0.0195-0.020 at p0 (16 chunks), 0.022-0.026 far, growing with the chunk count (3:8 0.0222, 6:4
# 0.0238, 6:2 0.0263: bf16 scores, probabilities and running out / sum between chunks, as sparse_sdpa keeps them), PCC >= 0.99966. A
# structural fault (a wrong head, row, tile or key tile, a tilize offset) is rel >= 0.1 with PCC far lower; the membership's off-by-ones
# are below any device threshold and tested exactly on the host (tt/tests/test_slab_qsa_union.py).
QSA_KERNEL_PCC, QSA_KERNEL_REL = 0.999, 0.05
QSA_PAD_ROWS = 40                       # qsa-synthetic far: padding rows at the slab's end (an empty last tile, a part-padded one)


def run_qsa_synthetic(ns, ens, log) -> dict:
    """Our QSA kernel alone on synthetic inputs (the module docstring's **qsa-synthetic**)."""
    import prefill_probe
    import torch
    from slab import qsa as SQ
    from slab import qsa_stats as Q
    ttnn, mesh = prefill_probe.open_mesh(ens, log)
    shapes = [(ns.qsa_qh, ns.qsa_skt, "HiFi4", 2), *qsa_shapes(ns.qsa_also)]
    report: dict = {"mode": "qsa-synthetic", "rows": ns.rows, "shapes": shapes, "cases": {}}
    guard = None
    try:
        guard = MissGuard(mesh, engine_forbids=False)
        chips = mesh.get_num_devices()
        rows = ns.rows
        g = torch.Generator().manual_seed(ns.seed)
        cases = [("p0", 0, rows, False, 0.0), ("far", ns.qsa_far, rows - QSA_PAD_ROWS, True, 0.0)]
        if ns.qsa_common:                                        # q and K sharing a direction: scores with a large common part
            cases.append(("common", ns.qsa_far, rows, False, ns.qsa_common))
        for case, P, real, stray, common in cases:
            T = (P + rows + 3) // 4 * 4 + 68                     # the cache: the slab's rows and a little more (block words not
            #                                                      a whole number of 64 bytes: the reader's aligned index row)
            idx = Q.synthetic_indices(P, rows, real, blocks=512, seed=ns.seed, stray=T + 4096 if stray else None)
            q = torch.randn(1, SQ.HEADS * chips, rows, SQ.HEAD_DIM, generator=g)
            cache = torch.randn(chips, 1, T, 2 * SQ.HEAD_DIM, generator=g)
            if common:
                u = torch.randn(SQ.HEAD_DIM, generator=g)
                u = u / u.norm()
                q += common * u
                cache[..., SQ.HEAD_DIM:] += common * u            # the K half of a [V | K] row
            q, cache = q.bfloat16(), cache.bfloat16()
            dram = ttnn.DRAM_MEMORY_CONFIG
            qd = ttnn.from_torch(q, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=dram,
                                 mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=1))
            idxd = ttnn.from_torch(idx.reshape(1, 1, rows, SQ.IDX_CAP), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                   memory_config=dram, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            cd = ttnn.from_torch(cache, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=dram,
                                 mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
            SQ.check_inputs(ttnn, qd, idxd, cd, rows)
            rep: dict = {"P": P, "real_rows": real, "cache_tokens": T, "common": common, "contract": Q.index_contract(idx, real),
                         "unions_32": Q.union_sizes(idx, real, 32), "shapes": {}}
            outs = {}
            for qh, skt, fid, kvd in shapes:
                shape = SQ.QsaShape(rows=rows, allocated=T, qh=qh, skt=skt, fidelity=fid, kvd=kvd)
                key = shape.key
                rec, got = run_qsa_shape(ttnn, mesh, qd, idxd, cd, shape, ns.reps, log, guard, f"{case} {key}")
                rep["shapes"][key] = rec
                if got:
                    outs[key] = got
            t0 = time.perf_counter()
            for key, got in outs.items():
                rep["shapes"][key]["vs_oracle"] = []
            rep["bf16_model_vs_oracle"] = []
            for c in range(chips):
                qc, cc = q[0, c * SQ.HEADS:(c + 1) * SQ.HEADS].float(), cache[c, 0].float()
                ref = Q.oracle(qc, idx, cc, real)
                model = Q.oracle(qc, idx, cc, real, bf16_scores=True)      # what the bf16 scores alone cost here
                rep["bf16_model_vs_oracle"].append(Q.stats(model, ref))
                for key, got in outs.items():
                    rep["shapes"][key]["vs_oracle"].append(Q.stats(got[c][:, :real], ref))
                    rep["shapes"][key].setdefault("vs_bf16_model", []).append(Q.stats(got[c][:, :real], model))
                del ref, model
            rep["oracle_s"] = round(time.perf_counter() - t0, 1)
            if ns.qsa_l1_query and case == "p0" and outs:              # the same query in L1 (as serving hands it over)
                ql1 = ttnn.from_torch(q, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG,
                                      mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=1))
                main = SQ.QsaShape(rows=rows, allocated=T, qh=ns.qsa_qh, skt=ns.qsa_skt)
                rec, got = run_qsa_shape(ttnn, mesh, ql1, idxd, cd, main, ns.reps, log, guard, f"{case} {main.key} L1 query")
                rec["equal_to_dram_query"] = bool(got) and all(torch.equal(a, b) for a, b in zip(got, outs.get(main.key, [])))
                rec["dram_query_ms"] = rep["shapes"].get(main.key, {}).get("ms")
                keep: list = []                                  # rp3e2's way: the L1 query copied to DRAM first (the copy alone)
                with bounded("the L1 query's copy to DRAM (first run, compiled)", STEP_BUDGET_S, log):
                    ttnn.deallocate(ttnn.to_memory_config(ql1, ttnn.DRAM_MEMORY_CONFIG))     # its program compiled outside the timed trace
                    ttnn.synchronize_device(mesh)
                rec["copy_to_dram_ms"] = time_trace(ttnn, mesh, lambda: ttnn.to_memory_config(ql1, ttnn.DRAM_MEMORY_CONFIG), ns.reps, keep,
                                                    log, "the timing trace of the L1 query's copy to DRAM", guard)
                for x in keep:
                    ttnn.deallocate(x)
                ttnn.deallocate(ql1)
                report["l1_query"] = rec
                log(json.dumps({"l1_query": rec}))
            if getattr(ns, "qsa_split", False):                  # the split on the same inputs (tt/slab/qsa_split.py)
                main = SQ.QsaShape(rows=rows, allocated=T, qh=ns.qsa_qh, skt=ns.qsa_skt)
                rec, got = run_split_qsa(ttnn, mesh, qd, idxd, cd, main, ns.reps, log, guard, f"{case} split",
                                         poison=getattr(ns, "qsa_split_poison", False))
                rec["vs_oracle"] = []
                for c in range(chips) if got else ():
                    ref = Q.oracle(q[0, c * SQ.HEADS:(c + 1) * SQ.HEADS].float(), idx, cache[c, 0].float(), real)
                    rec["vs_oracle"].append(Q.stats(got[c][:, :real], ref))
                    del ref
                rec["main_ms"] = rep["shapes"].get(main.key, {}).get("ms")
                rep["split"] = rec
                log(json.dumps({"split": case, **{k: v for k, v in rec.items() if k != "shape"}}, default=str))
            for probe in qsa_probes(ns.qsa_probes):              # timing only: work left out (the values are wrong; in no verdict)
                shape = SQ.QsaShape(rows=rows, allocated=T, qh=ns.qsa_qh, skt=ns.qsa_skt, probe=probe)
                rep.setdefault("probes", {})[shape.key] = time_qsa_probe(ttnn, mesh, qd, idxd, cd, shape, ns.reps, log, guard,
                                                                         f"{case} {shape.key}")
            for t in (qd, idxd, cd):
                ttnn.deallocate(t)
            report["cases"][case] = rep
            log(json.dumps({case: {k: v for k, v in rep.items() if k not in ("contract",)}}, default=str))
        # the gate (verdict_kernels) is the HiFi4 shapes' accuracy on p0 and far and every shape having run; a lower fidelity's accuracy is
        # what this measures (verdict_kernels_lowfi, the same thresholds, reported); every shape must repeat bit for bit and stay finite.
        # The case `common` is outside the gate: its scores' large common part costs bf16 scores alone about rel 0.04 at 20 (rp3j, queue160:
        # the bf16 model against the oracle PCC 0.9991, rel 0.042); verdict_common reports each shape against the oracle and that model.
        recs = [r for c in report["cases"].values() for r in c["shapes"].values()]
        gated = [r for case, c in report["cases"].items() if case != "common" for r in c["shapes"].values()]

        def rows_of(rs, key="vs_oracle"):
            return [{"vs_oracle": s} for r in rs for s in r.get(key, [])]
        hifi4 = [r for r in gated if r["shape"]["fidelity"] == "HiFi4"]
        lowfi = [r for r in gated if r["shape"]["fidelity"] != "HiFi4"]
        report["verdict_kernels"] = {**verdict(rows_of(hifi4), "vs_oracle", pcc=QSA_KERNEL_PCC, rel=QSA_KERNEL_REL),
                                     "every_shape_ran": all("error" not in r for r in recs)}
        report["verdict_kernels"]["pass"] = report["verdict_kernels"]["pass"] and report["verdict_kernels"]["every_shape_ran"]
        if lowfi:
            report["verdict_kernels_lowfi"] = verdict(rows_of(lowfi), "vs_oracle", pcc=QSA_KERNEL_PCC, rel=QSA_KERNEL_REL)
        report["verdict_repeat"] = {"pass": all(r.get("repeat_equal") and r.get("finite") for r in recs)}
        if ns.qsa_l1_query:                                      # the L1 query's rows bit for bit the DRAM query's (the same program but q_dram)
            l1 = report.get("l1_query") or {}
            report["verdict_l1_query"] = {"pass": bool(l1.get("equal_to_dram_query") and l1.get("repeat_equal")), "l1_query_ms": l1.get("ms"),
                                          "dram_query_ms": l1.get("dram_query_ms"), "copy_to_dram_ms": l1.get("copy_to_dram_ms")}
        report["verdict_contract"] = {"pass": all(c["contract"]["pass"] for c in report["cases"].values())}
        if getattr(ns, "qsa_split", False):                      # the split: the broken-kernel bar against the oracle, repeat, its time
            sp = {case: c.get("split") or {} for case, c in report["cases"].items() if case != "common"}
            k = verdict([{"vs_oracle": x} for r in sp.values() for x in r.get("vs_oracle", [])], "vs_oracle", pcc=QSA_KERNEL_PCC,
                        rel=QSA_KERNEL_REL)
            report["verdict_split"] = {"pass": bool(k["pass"] and sp and all(r.get("repeat_equal") and r.get("finite") for r in sp.values())),
                                       "kernel": k, "ms": {case: (r.get("main_ms"), r.get("ms")) for case, r in sp.items()},
                                       "errors": {case: r["error"] for case, r in sp.items() if "error" in r}}
        if "common" in report["cases"]:                          # reported: the MTP layer's hypothesis (docs/tt/prefill-rp3-qsa.md §7)
            c = report["cases"]["common"]
            m = verdict([{"vs_oracle": s} for s in c.get("bf16_model_vs_oracle", [])], "vs_oracle", pcc=QSA_KERNEL_PCC, rel=QSA_KERNEL_REL)
            report["verdict_common"] = {"common": c["common"], "bf16_model_vs_oracle": [m.get("worst_pcc"), m.get("worst_rel")], "shapes": {}}
            for key, r in c["shapes"].items():
                o = verdict(rows_of([r]), "vs_oracle", pcc=QSA_KERNEL_PCC, rel=QSA_KERNEL_REL)
                b = verdict(rows_of([r], "vs_bf16_model"), "vs_oracle", pcc=QSA_KERNEL_PCC, rel=QSA_KERNEL_REL)
                report["verdict_common"]["shapes"][key] = {"vs_oracle": [o.get("worst_pcc"), o.get("worst_rel")],
                                                           "vs_bf16_model": [b.get("worst_pcc"), b.get("worst_rel")]}
    finally:
        if guard is not None:
            guard.restore()
        report["close_errors"] = prefill_probe.close_mesh(ttnn, mesh)
    return report


INDEXER_GATED = ("q512", "q32")        # tt/slab/indexer.py BIT_EQUAL: the forms that serve when bit-equal to the demo (first wins)
QSA_LAYERS_A_SLAB = 13                 # 12 backbone QSA layers + the MTP layer's, each a selection per slab


def run_indexer(ns, ens, log) -> dict:
    """P1 RP3b step (a) (docs/tt/prefill-rp3b-indexer.md): the engine opened with the demo's selection hook (tt/patches/p1-slab-indexer)
    set to the tap (tt/slab/indexer_tap.py) for one layer, so the prefill is the demo's and our selection (tt/slab/indexer.py) runs next
    to it on the same inputs in every warm pass and slab trace; the `qsa` mode's two requests, each followed by the tap's read (no device
    program that owns memory: to_torch of the copies and of the layer's compressed keys) and the CPU analysis
    (tt/slab/indexer_stats.py): per tapped slab form (2048, 1024, 512 rows) ours against the demo's index rows bit for bit, per form;
    on the 2048-row slab the index contract, the demo's selection against the float64 oracle and the ties at the top-k's boundary in the
    masked scores. Then, on the tap's copies with misses forbidden (every program was built in the warm pass, tt/slab/indexer_tap.py
    WARM): our forms twice (repeat) and against the replayed rows, and the demo's selection, ours and the demo's stages timed in traces."""
    os.environ["QWEN38_SLAB_INDEXER"] = "slab.indexer_tap:sparse_indices"
    os.environ["SLAB_TAP_INDEXER_LAYER"] = str(ns.qsa_layer)
    if ns.indexer_forms:
        os.environ["SLAB_TAP_INDEXER_FORMS"] = ns.indexer_forms
    # the tap is the selection hook: a served config's own (--prefill-indexer slab / blocks) would refuse its variable, and the tapped
    # pass must be the demo's selection (TAPPED's rule); the compact form has no index rows to compare
    served = {"prefill_indexer": getattr(ens, "prefill_indexer", "demo")}
    ens.prefill_indexer = "demo"
    import engine_main as M
    M.pin_cpus(ens)
    M.demo_environment(ens)
    from engine_backend import GenRequest
    from engine_demo import DemoBackend
    by_name = {json.loads(l)["name"]: json.loads(l) for l in Path(ns.prompt_ids).read_text().splitlines() if l.strip()}
    prompts = [("p0", by_name[ns.p0_prompt_name]["ids"][: ns.p0_tokens]), ("last", by_name[ns.prompt_name]["ids"])]
    report: dict = {"mode": "indexer", "layer": ns.qsa_layer, "engine_args": ns.engine_argv, "tap_engine": served,
                    "prompts": {name: {"tokens": len(ids)} for name, ids in prompts}}

    class Hk:
        def on_progress(self, done, total):
            pass

        def on_token(self, t):
            pass

        def should_stop(self):
            return None
    backend = DemoBackend(ens)
    tap_mod = guard = None
    t_open = time.monotonic()
    try:
        with bounded("the engine start (load, warm passes, slab captures)", START_BUDGET_S, log):
            report["info"] = backend.start(log)
        report["start_s"] = round(time.monotonic() - t_open, 1)
        import ttnn
        from slab import indexer_tap as tap_mod
        chain = backend.session.chain
        guard = MissGuard(chain.mesh, getattr(chain, "misses_forbidden", False))
        guard.restore()
        report["miss_guard"] = {"engine_forbids": guard.engine_forbids}
        full = tap_mod.TAP.get(tap_mod.FULL, {})
        report["warmed"] = list(full.get("warmed", []))
        report["late"] = list(tap_mod.LATE)
        report["form_errors"] = {str(r): dict(e.get("errors", {})) for r, e in tap_mod.TAP.items()}
        for name, ids in prompts:
            with bounded(f"the {name} request ({len(ids)} tokens)", STEP_BUDGET_S, log):
                res = backend.generate(GenRequest(max_new=1, ids=list(ids), sampling=None, keys={}), Hk())
            report["prompts"][name]["finish"] = res.finish
            if not tap_mod.TAP.get(tap_mod.FULL, {}).get("calls"):
                report["error"] = ("the tap never ran on a 2048-row slab: the demo hook patch (tt/patches/p1-slab-indexer) is not applied, "
                                   f"the layer {ns.qsa_layer!r} is not a QSA layer, or the fused slab score merge is off")
                return report
            with bounded(f"reading the {name} tap", STEP_BUDGET_S, log), guard.allowed():     # (to_torch only: no program owns memory)
                dev = read_indexer_tap(ttnn, tap_mod.TAP, len(ids) - 1)
            t0 = time.monotonic()
            rec = analyze_indexer(dev)
            rec["analysis_s"] = round(time.monotonic() - t0, 1)
            with bounded(f"our selection again on the {name} tap (repeat)", STEP_BUDGET_S, log), guard.timed():
                rec["repeat"] = repeat_indexer(ttnn, tap_mod, dev[tap_mod.FULL])
            rec["ms"] = time_indexer(ttnn, chain.mesh, tap_mod, ns.reps, log, guard, name)
            report[name] = rec
            del dev
            log(json.dumps({name: indexer_summary(rec)}, default=str))
        report.update(indexer_verdicts(report, [n for n, _ in prompts]))
    finally:
        if guard is not None:
            guard.restore()
        if tap_mod is not None:
            try:
                tap_mod.release()                                # no slab trace replays after this
            except Exception as e:                               # noqa: BLE001
                report["release_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        report["close_errors"] = backend.close()
    return report


def _u32_rows(ttnn, t) -> list:
    import torch
    out = []
    for d in ttnn.get_device_tensors(t):
        x = ttnn.to_torch(d).to(torch.int64) & 0xFFFFFFFF
        out.append(x.reshape(-1, x.shape[-1]))
    return out


def read_indexer_tap(ttnn, tap: dict, prefill_rows: int) -> dict:
    """The tap's copies per slab form and chip (index rows as int64 words; on the 2048-row form also the index queries [rows, 128], the
    masked scores [512, blocks], the first hoisted block mask as raw bf16, and the layer's compressed keys, every row of the cache, of
    each chip: chip h scores head h on its own copy in the demo), through to_torch only."""
    import torch
    from slab import qsa_stats as QS
    out = {}
    for rows, e in tap.items():
        d = {"rows": rows, "calls": e.get("calls"), "errors": dict(e.get("errors", {})), "demo": _u32_rows(ttnn, e["demo"]),
             "ours": {f: _u32_rows(ttnn, t) for f, t in e.get("ours", {}).items()}}
        d["P"] = QS.slab_position(d["demo"][0], rows)
        d["real_rows"] = max(0, min(rows, prefill_rows - d["P"]))
        if "masked" in e:
            d["iq"] = [ttnn.to_torch(x).float().reshape(rows, -1) for x in ttnn.get_device_tensors(e["iq"])]
            d["masked"] = [ttnn.to_torch(x).float().reshape(-1, x.shape[-1]) for x in ttnn.get_device_tensors(e["masked"])]
            keys = [ttnn.to_torch(k).float().reshape(-1, k.shape[-1]) for k in ttnn.get_device_tensors(e["state"].compressed_index_cache)]
            d["keys"], d["keys_chips"] = keys[0], keys
            if e.get("masks"):
                d["mask0"] = ttnn.to_torch(ttnn.get_device_tensors(e["masks"][0])[0]).to(torch.bfloat16).reshape(-1, e["masks"][0].shape[-1])
        out[rows] = d
    return out


def mask_bits(mask0, P: int) -> dict:
    """The bit patterns of the demo's first hoisted block mask (rows 0..511 of the slab): the values its hidden blocks and its valid blocks
    hold, as bf16 words (step (b)'s in-kernel mask must write the same ones)."""
    import torch
    bits = mask0.view(torch.int16).to(torch.int64) & 0xFFFF
    blocks = torch.arange(bits.shape[1])[None, :]
    complete = ((torch.arange(bits.shape[0]) + P + 1) >> 2)[:, None]
    hidden = blocks >= complete
    return {"hidden": sorted({f"0x{int(v):04x}" for v in torch.unique(bits[hidden])}),
            "valid": sorted({f"0x{int(v):04x}" for v in torch.unique(bits[~hidden])})}


def analyze_indexer(dev: dict) -> dict:
    """Per slab form: ours against the demo bit for bit (indexer_stats.bitequal; every form that ran, h4 included: it is not meant to
    match), the demo's rows the same on every chip, a fingerprint (whether the form's copies changed since the last read); on the
    2048-row form the index contract on the real rows, the demo's (and h4's) selection against the float64 oracle, the boundary ties of
    the masked bf16 scores per chip, and the demo mask's bit patterns."""
    import torch
    from slab import indexer_stats as XS
    from slab import qsa_stats as QS
    out = {"slabs": {}}
    for rows, d in sorted(dev.items()):
        rr = d["real_rows"]
        rec = {"P": d["P"], "rows": rows, "real_rows": rr, "calls": d["calls"], "errors": d["errors"],
               "demo_replicated": all(torch.equal(d["demo"][0], x) for x in d["demo"][1:]),
               "fingerprint": int(sum(int(x[x != XS.MASKED].sum()) for x in d["demo"][:1])),
               "bitequal": {f: XS.bitequal(o, d["demo"], rr) for f, o in d["ours"].items()}}
        if "keys" in d:
            rec["contract"] = QS.index_contract(d["demo"][0], rr)
            q = torch.stack(d["iq"])                                    # [4 heads, rows, 128]: chip h holds index head h
            blocks = int(d["masked"][0].shape[1])
            rec["blocks"] = blocks
            seen = (d["P"] + rr) >> 2                                   # the blocks the real rows can select (the decode writes later ones)
            rec["keys_replicated"] = all(torch.equal(d["keys"][:seen], k[:seen]) for k in d.get("keys_chips", [])[1:])
            rec["oracle"] = {"demo": XS.oracle(q, d["keys"], d["demo"][0], d["P"], rr, blocks)}
            if "h4" in d["ours"]:
                rec["oracle"]["h4"] = XS.oracle(q, d["keys"], d["ours"]["h4"][0], d["P"], rr, blocks)
            rec["ties"] = [XS.boundary_ties(m, d["P"], 512 * c, rr) for c, m in enumerate(d["masked"])]
            if "mask0" in d:
                rec["mask_bits"] = mask_bits(d["mask0"], d["P"])
        out["slabs"][str(rows)] = rec
    return out


def repeat_indexer(ttnn, tap_mod, full: dict) -> dict:
    """On the tap's copies (the last replay's inputs), eagerly: each form of ours twice (the two must be equal: verdict_repeat) and
    against the rows the replay made (reported: the cache rows the replay read past the slab may have moved since), and the demo's
    selection against its replayed rows (reported)."""
    import torch
    entry = tap_mod.TAP[tap_mod.FULL]
    fns, made = tap_mod.calls(ttnn, entry)
    rec: dict = {}
    try:
        for form in list(entry["ours"]):
            a = fns[f"ours:{form}"]()
            b = fns[f"ours:{form}"]()
            A, B = _u32_rows(ttnn, a), _u32_rows(ttnn, b)
            ttnn.deallocate(a)
            ttnn.deallocate(b)
            rec[form] = {"equal": all(torch.equal(x, y) for x, y in zip(A, B)),
                         "vs_replayed": all(torch.equal(x, y) for x, y in zip(A, full["ours"][form]))}
        dm = fns["demo"]()
        rec["demo"] = {"vs_replayed": all(torch.equal(x, y) for x, y in zip(_u32_rows(ttnn, dm), full["demo"]))}
        ttnn.deallocate(dm)
    finally:
        tap_mod.release_stages(ttnn, made)
    return rec


def time_indexer(ttnn, mesh, tap_mod, reps: int, log, guard, name: str) -> dict:
    """ms per call in a trace (time_trace, misses forbidden) of every tap call: the demo's selection, each form of ours, the demo's stages
    (one 512-row block each but expand); then per 2048-row slab (x 13 QSA layers) the demo's and each form's, and the demo's split."""
    entry = tap_mod.TAP[tap_mod.FULL]
    fns, made = tap_mod.calls(ttnn, entry)
    ms: dict = {}
    try:
        for key, fn in fns.items():
            keep: list = []
            try:
                ms[key] = time_trace(ttnn, mesh, fn, reps, keep, log, f"the timing trace of {key} ({name})", guard)
            except Exception as e:                                   # noqa: BLE001
                ms[key] = None
                ms.setdefault("errors", {})[key] = f"{type(e).__name__}: {str(e)[:300]}"
            for t in keep:
                for x in (t if isinstance(t, (list, tuple)) else [t]):
                    ttnn.deallocate(x)
    finally:
        tap_mod.release_stages(ttnn, made)
    blocks4 = {k: (ms.get(f"demo:{k}") or 0.0) * (4 if k != "expand" else 1) for k in tap_mod.STAGES}
    ms["demo_split_a_layer"] = {k: round(v, 4) for k, v in blocks4.items()}
    ms["demo_split_sum_a_layer"] = round(sum(blocks4.values()), 4)
    ms["a_slab"] = {k: round(v * QSA_LAYERS_A_SLAB, 2) for k, v in ms.items()
                    if isinstance(v, float) and (k == "demo" or k.startswith("ours:"))}
    ms["a_slab"]["demo_split_sum"] = round(ms["demo_split_sum_a_layer"] * QSA_LAYERS_A_SLAB, 2)
    return ms


def indexer_summary(rec: dict) -> dict:
    out = {}
    for rows, s in rec["slabs"].items():
        out[rows] = {"P": s["P"], "real_rows": s["real_rows"], "replicated": s["demo_replicated"],
                     "bitequal": {f: v["pass"] for f, v in s["bitequal"].items()},
                     **({"contract": s["contract"]["pass"], "oracle": s.get("oracle"), "ties": s.get("ties"), "mask_bits": s.get("mask_bits")}
                        if "contract" in s else {})}
    out["repeat"] = rec.get("repeat")
    out["ms"] = {k: v for k, v in (rec.get("ms") or {}).items() if k in ("demo", "a_slab", "demo_split_a_layer") or k.startswith("ours:")}
    return out


def indexer_verdicts(report: dict, names: list) -> dict:
    """verdict_contract: the 2048-row form tapped and read in every request, every tap call warmed before the captures, no form first
    met in a capture, the startup replay passed (the tap returns the demo's rows), the demo's rows the same on every chip and the index
    contract on the real rows, and both gated forms ran on every tapped slab. verdict_repeat: each gated form's two eager runs equal.
    verdict_bitequal: per form, ours equal to the demo's rows on every chip, every tapped slab form and request; `serving_form` the first
    of INDEXER_GATED that holds (none: fail). verdict_speed: reported (a slab's ms, the demo's and ours)."""
    recs = [report.get(n) for n in names]
    if not all(recs):
        no = {"pass": False, "why": "a request has no record"}
        return {"verdict_contract": no, "verdict_repeat": no, "verdict_bitequal": no}
    slabs = [s for r in recs for s in r["slabs"].values()]
    fulls = [r["slabs"].get("2048") for r in recs]
    warmed = set(report.get("warmed", []))
    need = {"demo", *(f"ours:{f}" for f in INDEXER_GATED)}
    contract = (all(fulls) and all(f.get("contract", {}).get("pass") for f in fulls) and all(s["demo_replicated"] for s in slabs)
                and need <= warmed and not report.get("late") and (report.get("info") or {}).get("replay") == "pass"
                and all(set(INDEXER_GATED) <= set(s["bitequal"]) for s in slabs))
    repeat = all(r.get("repeat", {}).get(f, {}).get("equal") for r in recs for f in INDEXER_GATED)
    forms = sorted({f for s in slabs for f in s["bitequal"]})
    per_form = {f: all(s["bitequal"].get(f, {}).get("pass", False) for s in slabs if f in s["bitequal"]) for f in forms}
    serving = next((f for f in INDEXER_GATED if per_form.get(f)), None)
    speed = {n: {k: v for k, v in (report[n].get("ms") or {}).get("a_slab", {}).items()} for n in names}
    return {"verdict_contract": {"pass": bool(contract), "warmed": sorted(warmed), "late": report.get("late"),
                                 "replay": (report.get("info") or {}).get("replay")},
            "verdict_repeat": {"pass": bool(repeat)},
            "verdict_bitequal": {"pass": serving is not None, "serving_form": serving, "forms": per_form,
                                 "slab_forms": sorted({s["rows"] for s in slabs})},
            "verdict_speed": {"reported": True, "a_slab_ms": speed}}


def analyze_qsa(dev: dict, ours: dict | None = None, tail: tuple[int, int] | None = None) -> dict:
    """The CPU side of one tapped slab (tt/slab/qsa_stats.py): contract, unions, and the demo's rows (and ours when given: {"qh:skt": per
    chip rows}, the main shape first, the others under "also") against the float64 oracle per chip over the real rows (a padded slab's
    rows past the prompt are left out: decode may have rewritten the cache rows they read)."""
    import torch
    from slab import qsa_stats as Q
    rr = dev["real_rows"]
    out = {"P": dev["P"], "rows": dev["rows"], "real_rows": rr,
           "indices_replicated": all(torch.equal(dev["idx"][0], x) for x in dev["idx"][1:]),
           "contract": Q.index_contract(dev["idx"][0], rr),
           "unions": {str(t): Q.union_sizes(dev["idx"][0], rr, t) for t in (8, 16, 32, 64, 128)},
           "demo_vs_oracle": [], "bf16_model_vs_oracle": []}
    keys = list(ours or {})
    if keys:
        out["ours_shape"], out["ours_vs_oracle"], out["ours_vs_demo"] = keys[0], [], []
        out["also"] = {k: {"vs_oracle": [], "vs_demo": []} for k in keys[1:]}
    for d in range(len(dev["q"])):
        ref = Q.oracle(dev["q"][d], dev["idx"][d], dev["cache"][d], rr)
        demo = dev["out"][d][:, :rr]
        out["demo_vs_oracle"].append(Q.stats(demo, ref))
        model = Q.oracle(dev["q"][d], dev["idx"][d], dev["cache"][d], rr, bf16_scores=True)    # what bf16 scores alone cost
        out["bf16_model_vs_oracle"].append(Q.stats(model, ref))
        if keys:
            out.setdefault("ours_vs_bf16_model", []).append(Q.stats(ours[keys[0]][d][:, :rr], model))
        del model
        if keys and tail is not None:                       # the tail fold's rows (docs/tt/prefill-tail-fold.md §4)
            a, b = tail
            out.setdefault("tail", []).append(tail_pair(Q.stats(ours[keys[0]][d][:, a:b], ref[:, a:b]), Q.stats(demo[:, a:b], ref[:, a:b])))
        for i, k in enumerate(keys):
            o, v = Q.stats(ours[k][d][:, :rr], ref), Q.stats(ours[k][d][:, :rr], demo)
            if i == 0:
                out["ours_vs_oracle"].append(o)
                out["ours_vs_demo"].append(v)
            else:
                out["also"][k]["vs_oracle"].append(o)
                out["also"][k]["vs_demo"].append(v)
        del ref
    return out


def main(argv: list[str]) -> int:
    own, engine_argv = (argv[: argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("synthetic", "moe", "qsa", "qsa-synthetic", "gr", "ple", "cs-g2", "moe-cs", "indexer", "gdn"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--fidelity", default="LoFi", choices=("LoFi", "HiFi2", "HiFi3", "HiFi4"))
    ap.add_argument("--mt-a", type=int, default=3, help="row tiles of x a gate/up unit holds in L1 (3: about 1.15 MB of circular buffers)")
    ap.add_argument("--cores", type=int, default=None, help="cores used (default the whole compute grid)")
    ap.add_argument("--experts", type=int, default=16, help="synthetic: local experts per chip")
    ap.add_argument("--hot", type=int, default=600, help="synthetic: rows of the hot expert")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--layer", type=int, default=24, help="moe: the backbone layer tapped")
    ap.add_argument("--prompt-ids", default=str(Path(os.environ.get("STRATA_DATA", ROOT.parent / "strata-data")) / "ref" / "speed-prompts-code-review.jsonl"))
    ap.add_argument("--prompt-name", default="code-review-4000-r0")
    ap.add_argument("--qsa-layer", default="23", help="qsa, indexer: the QSA layer tapped (3, 7, .., 47, or mtp)")
    ap.add_argument("--indexer-forms", default="",
                    help="indexer: the forms of tt/slab/indexer.py run on the 2048-row slab (default tt/slab/indexer_tap.py FORMS: "
                         "q512,q32,q512:all,h4)")
    ap.add_argument("--gr-layers", type=gr_layers, default=gr_layers("0,23,47"),
                    help="gr: the layers whose gated residual (attn and mlp) the tap keeps, comma-separated (0..47, mtp)")
    ap.add_argument("--gr-ours", action="store_true", help="gr: also our kernels (tt/slab/gr.py) on the tapped inputs (RP2a-1 step (b))")
    ap.add_argument("--gr-variant", type=gr_variant, default={},
                    help="gr: tt/slab/gr.py switches that move bits, for the whole run (PARTIALS=allreduce)")
    ap.add_argument("--gr-programs", action="store_true",
                    help="gr: each program of one read and the write timed alone on the tapped inputs, our kernels with work left out and "
                         "on fewer cores (RP2a-1's speed breakdown; timing only)")
    import slab_check_gdn
    ap.add_argument("--gdn-layers", type=slab_check_gdn.gdn_layers, default=slab_check_gdn.gdn_layers("0,22,46"),
                    help="gdn: the backbone GDN layers tapped (0..47, not 3 mod 4)")
    ap.add_argument("--gdn-ours", action="store_true",
                    help="gdn: also our pre / post_norm (tt/slab/gdn.py) on the tapped tensors, bit for bit against the chain and timed")
    ap.add_argument("--gdn-b-columns", type=int, default=None, help="gdn --gdn-ours: grid columns of our pre's group B (default gdn.GROUP_B_COLUMNS)")
    ap.add_argument("--gdn-chunk32", action="store_true",
                    help="gdn: also the 32-row chunk form's log decay (the demo's verify-rows wrap) against the chain's ops on the same rows, "
                         "bit for bit: the fused kernels' softplus switch (--gdn-softplus tree in the engine args)")
    ap.add_argument("--gdn-fused", action="store_true",
                    help="gdn: also the demo's fused gdn_pre_rows / gdn_post_rows at the slab's NC on the tapped tensors, bit for bit and timed")
    ap.add_argument("--p0-prompt-name", default="code-review-4000-r0", help="qsa: the prompt of the position-0 slab, cut to --p0-tokens")
    ap.add_argument("--p0-tokens", type=int, default=2560, help="qsa: one 2048-row slab at position 0 and a short tail")
    ap.add_argument("--tap-only", action="store_true", help="qsa: the demo's op against the oracle only (RP3a (a))")
    ap.add_argument("--qsa-qh", type=int, default=6, choices=(6, 3), help="qsa: heads per work item of our kernel (3: two items a tile)")
    ap.add_argument("--qsa-skt", type=int, default=4, help="qsa: key tiles (32 keys) per chunk of our kernel")
    ap.add_argument("--qsa-also", default="",
                    help="qsa, qsa-synthetic: other shapes of our kernel, qh:skt[:fidelity][:dN],..., checked and timed too")
    ap.add_argument("--qsa-far", type=int, default=12288, help="qsa-synthetic: the far slab's position (512 random blocks a row)")
    ap.add_argument("--qsa-split", action="store_true",
                    help="qsa: also the split (tt/slab/qsa_split.py, docs/tt/prefill-rp3-qsa.md §9) on the tapped inputs: repeat, kernel, "
                         "accuracy against the oracle and the demo with the margins per chip, its time (verdict_split); qsa-synthetic: on "
                         "p0 and far against the oracle (the broken-kernel bar), repeat, its time")
    ap.add_argument("--qsa-split-poison", action="store_true",
                    help="qsa, qsa-synthetic with --qsa-split: the split's two checked runs with NaN in every partial slot first "
                         "(SlabQsaSplit.poison), so a merge that read a slot no core wrote fails `finite` and the oracle")
    ap.add_argument("--qsa-blocks", action="store_true",
                    help="qsa: also the main shape's blocks select (block ids from the tapped rows and the position; docs/tt/prefill-rp3-qsa.md "
                         "§8): bit-equal to the index rows' run, timed (verdict_blocks)")
    ap.add_argument("--qsa-l1-query", action="store_true",
                    help="qsa-synthetic: also run the main shape on p0 with the query in L1 interleaved (as serving hands it over): its rows "
                         "must equal the DRAM query's bit for bit (verdict_l1_query); and time the query's copy to DRAM (rp3e2's way)")
    ap.add_argument("--qsa-common", type=float, default=0.0,
                    help="qsa-synthetic: also a case `common` at --qsa-far whose q and K share a direction of this size (scores with a "
                         "large common part: about its square; the bf16 scores' error grows with it, docs/tt/prefill-rp3-qsa.md §7); 0 = none")
    ap.add_argument("--qsa-probes", default="",
                    help="qsa-synthetic: timing-only variants of the main shape, probe bit sets 1..255 (1 no gather, 2 no masks, 4 no "
                         "math, 8 one chunk an item, 16 no marking, 32 no mask add, 64 no tilize, 128 no matmuls), e.g. 8,24,6,4,3,32,64,128")
    ap.add_argument("--no-oracle", action="store_true", help="moe: skip the float32 oracle and the model (reads back the layer's experts)")
    ap.add_argument("--also-mt-a", default="4", help="moe: other --mt-a values to check against the demo and time after the main check")
    ap.add_argument("--ple-chunks", action="store_true",
                    help="ple: after the requests, the chunk forms (128 and 32 rows) of the PLE one pass on the last full slab's first rows: "
                         "ours (inject_chunk), the demo's chunk pass and the control against the oracle, and both timed")
    ap.add_argument("--cs-layers", type=gr_layers, default=gr_layers("0,mtp"),
                    help="moe-cs: the layers whose slab MoE the tap keeps and the column-split drop-in reruns on their column-split tensors "
                         "(0..47, mtp)")
    ap.add_argument("--cs-root", default=None, help="moe-cs: the column-split cache root (default decode2's of the Q2_0 pack)")
    ap.add_argument("--cs-oracle-tokens", type=int, default=32, help="moe-cs: tokens the float32 oracle covers (from the first)")
    ap.add_argument("--no-cs-variants", action="store_true",
                    help="cs-g2: skip step 3 (the variants and probes on the first window; for a D' change, which leaves A' / B' as they are)")
    ap.add_argument("--store-kb", type=int, default=0,
                    help="cs-g2: step 4, both layouts with the L1 contribution store of this many KB a bank (docs/tt/prefill-rp1-slab-moe.md "
                         "§21) against step 2's runs without it on every window: bit-equal partials, B / C / total timed; B's probes on the "
                         "first window at N = 0 and N = budget (0: no step 4)")
    ap.add_argument("--tail", action="store_true",
                    help="moe, gr (with --gr-ours), qsa, ple: the tail fold's check (docs/tt/prefill-tail-fold.md §4): the prompt's last "
                         "(prefilled %% 32) rows split out of the tapped slab that holds them (with --prefill-tail fold, the plan's padded "
                         "slab, last): ours and the demo against the oracle on those rows, verdict_tail (ours no further)")
    ap.add_argument("--dispatch", default="device", choices=("device", "host"),
                    help="the tables and lists: built on the device from the routing (compared with the host's), or uploaded from the host")
    ap.add_argument("--knobs", default="",
                    help=f"the run's settings, k=v:k=v over {', '.join(KNOBS)} (empty: moe.py's defaults); the variants start from them")
    ap.add_argument("--variants", default=",".join(VARIANTS),
                    help=f"phase A and B timing variants after the main timing (C too for {', '.join(C_KNOBS)}): names "
                         f"({', '.join(VARIANTS)}) or inline specs k=v:k=v over {', '.join(KNOBS)}; empty: none")
    ap.add_argument("--dispatch-variants", default="",
                    help=f"with --dispatch device: phase D again with switches k=v:k=v over {', '.join(DISPATCH_KNOBS)} (1 = the default), "
                         "each checked against the host's lists and timed")
    ap.add_argument("--overflow-check", action="store_true",
                    help="synthetic, with --dispatch device: the dispatch's overflow path at its smallest cap (status, sticky counts, empty "
                         "lists, the drop-in's check), then the default again")
    ap.add_argument("--rates-variants", default="",
                    help=f"after the timing variants: the schedule with other rates, k=v:k=v over {', '.join(RATE_FIELDS)} (moe_work.Rates), "
                         "each bit-equal to the default and timed")
    ns = ap.parse_args(own)
    ns.engine_argv = engine_argv
    try:
        run_knobs(ns.knobs)
    except ValueError as e:
        raise SystemExit(f"--knobs: {e}") from None
    if ns.store_kb < 0 or (ns.store_kb and ns.mode != "cs-g2"):
        raise SystemExit("--store-kb takes a whole number of KB a bank, in cs-g2 mode")
    if ns.overflow_check and (ns.mode != "synthetic" or ns.dispatch != "device"):
        raise SystemExit("--overflow-check runs in synthetic mode with --dispatch device")
    try:
        qsa_shapes(ns.qsa_also)
        qsa_probes(ns.qsa_probes)
    except ValueError as e:
        raise SystemExit(f"--qsa-also / --qsa-probes: {e}") from None
    variant_names(ns)
    dispatch_variant_names(ns)
    rates_variant_names(ns)
    import engine_main as M
    import host_profiles as H
    ens = M.build_parser().parse_args(["--serve", *engine_argv])
    ens.hardware_profile = ens.hardware_profile or H.detect().name
    ens.checkpoint = ens.checkpoint or str(M.paths.CHECKPOINT)

    def log(m: str) -> None:
        print(m, flush=True)
    if ns.mode == "synthetic":
        M.pin_cpus(ens)
        M.demo_environment(ens)
        report = run_synthetic(ns, ens, log)
    elif ns.mode == "qsa":
        report = run_qsa(ns, ens, log)
    elif ns.mode == "qsa-synthetic":
        M.pin_cpus(ens)
        M.demo_environment(ens)
        report = run_qsa_synthetic(ns, ens, log)
    elif ns.mode == "gr":
        report = run_gr(ns, ens, log)
    elif ns.mode == "ple":
        report = run_ple(ns, ens, log)
    elif ns.mode == "cs-g2":
        import slab_check_cs
        M.pin_cpus(ens)
        M.demo_environment(ens)
        report = slab_check_cs.run_cs_g2(ns, ens, log)
    elif ns.mode == "gdn":
        report = slab_check_gdn.run_gdn(ns, ens, log)
    elif ns.mode == "moe-cs":
        import slab_check_cs
        ns.cs_root = ns.cs_root or str(slab_check_cs.CS_ROOT)
        report = slab_check_cs.run_moe_cs(ns, ens, log)
    elif ns.mode == "indexer":
        report = run_indexer(ns, ens, log)
    else:
        report = run_moe(ns, ens, log)
    Path(ns.out).write_text(json.dumps(report, indent=1, default=str) + "\n")
    summary = {k: report.get(k) for k in ("dispatch", "overflow_check", "dispatch_variants", "rates_variants", "verdict_kernels",
                                          "verdict_kernel", "verdict_kernels_lowfi", "verdict_l1_query", "also_verdicts", "verdict_model", "verdict_vs_oracle", "verdict_vs_demo", "verdict_accuracy",
                                          "verdict_ms", "ms", "gbps", "bounds", "calibrated", "tap", "miss_guard", "verdict_contract", "verdict_repeat", "verdict_ple", "verdict_gr",
                                          "verdict_layouts", "verdict_projections", "verdict_speed", "warmed", "ours", "summary", "verdict_g2", "verdict_variants", "verdict_cs",
                                          "verdict_ple_chunks", "verdict_bitequal", "late", "form_errors", "verdict_blocks", "verdict_split", "verdict_tail",
                                          "verdict_fused_bitequal", "fused_ms_a_slab", "l1", "cb_regions", "verdict_ours_bitequal", "ours_ms_a_slab", "verdict_chunk32_g",
                                          "sums_vs_oracle", "error", "close_errors")
               if k in report}
    print(json.dumps(summary, indent=1, default=str), flush=True)
    ok = not report.get("error") and not report.get("close_errors")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
