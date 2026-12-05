# P1 RP2a: the gated residual (hyper-connection read and write) as a slab drop-in

Part of the prefill redesign (`docs/tt/prefill-redesign-plan.md` RP2, the order in `docs/tt/prefill-redesign.md`). The d1s profile
(`docs/tt/evidence/p1-prefill-rp0-d1s-2026-12-04.json`) puts the gated residual (`hc`) at 119.2 ms of a 2048-row slab, P 0 and near
30K alike: 2,880 ops, 60 a layer. All-gather 27.2, binary ops 25.1, the two projections 14.9, slices 12.4, concats 10.6, unary 7.6,
reduces 6.9, the RMS pre / post 9.5.

## 1. The math

The demo's reference (`reference.py:42-80`, its TP4 form `tt/gr.py:209-254`), per token. B = 4 branches, H = 2560 (640 a chip at TP4),
rank 320:

- read: `inv[b] = rsqrt(sum over the chips of sum_h r[b, h]^2 / H + 1e-6)`; `n = r * inv * (1 + gamma) / 4`;
  `p = sum over the chips of flat(n) @ down_inject` (320 rank columns, 4 inject columns, 60 zero); `low = silu(p)`;
  `gate = sigmoid(low @ up)`; `block = sum_b gate * n`; `inj = 2 * sigmoid(p[320:324])`.
- write: `out[b] = r[b] + inj[b] * y` (y: the attention's or the MoE's output).

The device holds the residual branch-major, `[1, 4, rows, 640]` BF16 per chip, the 1/4 branch mean folded into `norm_scale`
(`ttnn/gr.py:202-262`). The read's two collectives: the RMS statistics' all-gather and the partial row's all-gather (fp32), each
followed by a local sum. The write is local.

## 2. The drop-in (design, 2026-12-04)

- **Hook:** `read_rows` (demo `ttnn/gr.py:766`), after its rows check (:777), for `is_slab_rows(rows)` (the slab chain is :779-1046);
  `write_rows` (:1048), after its block and residual checks (:1052-1053), before the injection's shape check (:1054-1058), so the state
  can carry our injection's layout. The callers: `layer.py:1442`, `:1473`, `:1481`, `:1490` (the backbone slab path, 48 layers x attn
  and mlp). The MTP layer's GR runs at 128 rows (`mtp_v2.py:1104-1164`) and is not touched. gr_write's per-instance `write_rows` hands
  a slab back to the class method (`ttnn/fused/gr_write/__init__.py:139-147`). A patch `tt/patches/p1-slab-gr/0001`
  (`QWEN38_SLAB_GR=module:object` with `read_rows` / `write_rows`, off by default), as RP1's and RP3a's.
- **What it takes over** (per read, today 26 ops; per write 3): K-stats (rms_norm_pre_all_gather and its reshape), K-norm
  (rms_norm_post_all_gather, 4 slices and a concat, the gamma multiply), K-mid (fast_reduce_nc, typecast, slice, silu, the sigmoid
  multiply for the injection), K-gate (sigmoid, multiply, 4 slices and a concat, fast_reduce_nc), K-write (permute, multiply, add). It
  keeps the TP layout, the 2 all-gathers and the 2 `prefill_linear` projections per read: 50 of about 58 ops a layer; 2,880 ops a slab
  become 864.
- **Programs a layer:** a read is K-stats, all-gather, K-norm, matmul, all-gather, K-mid, matmul, K-gate (8); a write K-write (1); 18 a
  layer against 58. Later: the write also emits the next read's sums of squares (16 a layer, one residual read less): attn's write
  and mlp's read are back to back (`layer.py:1473`, `:1481`).
- **Estimate near 30K:** of hc's 119.2 ms, the all-gathers (27.2) and the projections (14.9) stay; the 77 ms of the rest become about
  25-35 (about 93 MB of DRAM traffic a read and write per chip, 8.9 GB a slab, about 23 ms at 384 GB/s, plus program overhead): -42
  to -52 ms a slab; with the two projections on tuned configs (RP0 D3b: 177 TFLOPS, today about 52), -52 to -62.
- **dtype and accumulation:** the residual BF16 in and out (the demo's contract). The sums of squares in fp32 (the demo's stats tile
  is BF16), their all-gather in fp32, rsqrt in fp32. `n` in fp32, one rounding to BF16 (the demo rounds the RMS unit, then the gamma
  product). The projections are the demo's (HiFi4, fp32 accumulation, fp32 partial out); the 4-chip sum in fp32, chip order 0..3
  (as fast_reduce_nc); silu and 2 sigmoid in fp32 on the SFPU, approx off; `low` to BF16 for the up projection; the injection kept in
  fp32. The gate's sum over the branches accumulated in fp32, the block rounded once (the demo: three times). The write in fp32,
  rounded once (the demo: twice). The FPU where both operands are BF16, the SFPU for fp32 operands and the transcendentals; HiFi4,
  fp32 DEST. Not bit-equal to the demo by design; the gate is RP1's and RP3a's: per chip, ours no further from the float64 oracle than
  the demo; records, Ref A' and G7 at the serving change.
- **DeepSeek V4.1-Flash's mHC** (4 streams of 5,120, 1,280 a chip at TP4; F32 parameters; 20 Sinkhorn iterations): K-stats, the
  all-gather and K-norm carry, twice the width. The projections become H_pre (4), H_post (4) and H_res (16) a token: one small
  matmul; Qwen's rank-320 gate has no counterpart. K-mid gains Sinkhorn-Knopp on a 4 x 4 a token (new). K-gate becomes a weighted
  stream sum (a scalar H_pre a stream instead of a gate per element); K-write goes from diagonal (`r[b] + inj[b] * y`) to a mix
  (`sum_c H_res[b, c] * r[c] + H_post[b] * y`): the same data flow, 4 residual tiles read per output tile.

## 3. Step (a): the tap (before any kernel)

`tt/tools/slab_check.py gr` (`tt/slab/gr_tap.py`, `tt/slab/gr_stats.py`):
- The engine opens with the serving config's args; the tap wraps the demo's `read_rows` / `write_rows` in the process (no demo patch;
  after the engine's environment check, before the warm passes, as `prefill_blocks.install`) for the `--gr-layers` backbone layers,
  attn and mlp, and keeps device copies of the 2048-row slab's residual in, block out, injection, block written and residual out
  (about 26 MB a chip and block; refreshed by every slab replay, as the QSA tap's).
- Two requests (`qsa`'s): a 2,560-token cut (a 2048-row slab from position 0) and code-review-32000-r0 (its last 2048-row slab).
- After each, per (layer, block): the tapped tensors and, once, the layer's device GR weights (norm_scale, down_inject, up, read back
  per chip) to the host; then the float64 oracle on those inputs and weights (`gr_stats.read` / `write`, checked against the demo's
  reference in `tt/tests/test_slab_gr_tap.py`), per chip: the demo's block, injection and written residual against it; the write
  alone (the demo's injection, float64) against the demo's; and models of the demo's BF16 roundings (`gr_stats.ROUNDINGS`, each with
  its gr.py line): all of them (`demo`: it should land on the demo), the outputs only (`floor`: what any BF16 kernel has, our
  target), and each alone, to see which one makes the demo's error.
- Reporting only (verdict_contract: shapes, finite, the injection the same on every chip; the replay passes). The numbers set the
  accuracy gate for step (b), our kernels on the same tapped inputs.

**Readout** (queue166, 2026-12-04, `probes/p1/rp2a/rp2a-tap.log`; worst chip, rel against the oracle; layers 0, 23, 47, attn and mlp,
both prompts; contract and replay pass):
- The demo's block: 0.0035 to 0.0046. The outputs-only floor (what any BF16 kernel has): 0.00166 in every case.
- Which of the demo's roundings make it (each alone, with the outputs): unit (0.0020-0.0024), norm (0.0019-0.0024), gated
  (0.0019-0.0023) and gate (0.0018-0.0022); stats and partial about 0.0018; low and up add almost nothing (0.0017): the up
  projection's BF16 output costs nothing, so ours keeps it.
- The injection: worst at layer 0 attn of the far slab, 0.0067 (and the written residual there 0.0069; elsewhere 0.0017-0.0031).
- The demo model is not the demo: 0.0039-0.0049 apart (the device's own roundings, the SFPU's transcendentals and the matmuls'
  accumulation order). So step (b) reports ours against our model too, and judges ours against the oracle, not the model.
- Plan from it: fp32 for the statistics, the unit, the norm, the gate and the gated sum; one BF16 rounding per output. Target: block
  rel near 0.0017 against the demo's 0.004.

## 4. RP2a-1: the kernels (step (b))

`tt/slab/gr.py` (`read_rows`, `write_rows`, the hook object `HOOK`), `tt/slab/kernels/gr_reader.cpp`, `gr_compute.cpp`,
`gr_writer.cpp`, `gr_cbs.hpp`. The TP layout, the demo's 2 all-gathers and 2 `prefill_linear` projections per read stay; the rest is
4 programs of ours, one per mode (a named compile-time arg), all on the whole compute grid, each core a contiguous run of units:

| Program | Unit | Reads | Computes (fp32 DEST, the SFPU) | Writes |
|---|---|---|---|---|
| `rms_norm_pre_all_gather` (ttnn, fp32 out) + `all_gather` dim 3 | | residual | each chip's sum of squares | stats [1, 4, rows, 128] fp32 |
| norm | (branch, row tile) | stats (4 tiles), gamma rows (20, kept per branch), residual (20) | inv = rsqrt(sum over the chips / 2560 + 1e-6); n = (r * inv) * gamma | n [1, 1, rows, 2560] BF16 (the flat row), inv [1, 4, rows, 32] fp32 |
| `prefill_linear` (n, down_inject), fp32 + `all_gather` dim 0 | | | | partials [4, 1, rows, 384] fp32 |
| mid | row tile | partial tiles 0..10 of the 4 chips | the chips' sum; silu of tiles 0..9; 2 sigmoid of tile 10 | low [1, 1, rows, 384] BF16 (tiles 10, 11 zero), inj [1, 1, rows, 32] fp32 |
| `prefill_linear` (low, up), BF16 | | | | up [1, 1, rows, 2560] BF16 |
| gate | (group of 5 hidden tiles, row tile) | up and residual (4 branches a hidden tile), inv (4), gamma (20, kept per group) | n again as norm makes it; sum over the branches of sigmoid(up) * n | block [1, 1, rows, 640] BF16 |
| write | (branch, row tile) | inj (its column b moved to column 0 in L1 by the reader), residual and block (20 each) | r + y * inj[b] | residual [1, 4, rows, 640] BF16 |

18 programs a layer (the demo's slab chain: 58). The write could later also emit the next read's sums of squares (16 a layer).

**Arithmetic.** The FPU only copies BF16 tiles into DEST (exact); every operation is an SFPU op on fp32 DEST; fp32 inputs (stats,
gamma, inv, partials, inj, the gate's running sum) are unpacked straight to DEST (`UnpackToDestFp32`, per mode in `gr.py`), never
through SrcA (which would cut them to TF32). The column broadcasts (inv over a row; inj over a row) are `sfpu_mul_bcast_col`
(`sfpu_binary_bcast.h:107`): column 0 of the vector tile, masked bitwise, so the other columns never enter (they hold the
statistics tile's other columns, or 2 sigmoid of the zero pad). One BF16 rounding per output: n (into the down projection only),
low, the up projection's output (the demo's), the block, the written residual. The gate does not read the BF16 n: it makes n again
from the residual, inv and gamma with the same instructions as norm, so its n is the fp32 value norm rounded (a CPU model: block rel
0.00178 with it, 0.00243 with the BF16 n, floor 0.00166, demo model 0.0039). The injection stays fp32 (the demo's: BF16).
Compute API calls are cited with file:line in `gr_compute.cpp`'s header.

**Determinism.** Every fp32 sum runs in a fixed order on one core: the 4 chips' terms 0..3 (norm's statistics, mid's partials), the
branches 0..3 (the gate, its running sum in a fp32 CB between branches). No sum is split over cores, so the result does not depend on
the grid or the core count: the host harness gives the same bytes on 1, 3 and 5 cores; step (b) runs everything twice.

**Pad columns.** The partial row is 384 columns: 320 rank, 4 injection, 60 zero. mid reads tiles 0..10 only (columns 0..351; tile 11
never); silu sees tiles 0..9 (the 320 rank columns), and low's tiles 10 and 11 are the writer's zeros (the up weight's rows 320..383
are zero too). Tile 10's columns 4..31 (partial columns 324..351) reach only the injection tile's columns 4..31, which the write's
broadcast never reads. The host harness puts NaN in all of them and in the statistics' and inv's unused columns: the outputs are those
of the clean inputs.

**State between read and write.** The demo's `Qwen38TTNNGatedResidualState(residual, injection)`, the injection ours: [1, 1, rows, 32]
fp32, 128 bytes a row (64 / 128 / 256 KB a chip for the 512 / 1024 / 2048-row forms), allocated by the read, freed by the demo's layer
after the write (layer.py:1474-1478, :1491). Inside a read: stats (fp32, 1 MB gathered 4 MB at 2048 rows), n (10.5 MB), inv (1 MB),
the partials (3 MB, gathered 12.6 MB), low (1.5 MB), up (10.5 MB): each freed in the read as soon as used; the block (2.6 MB) is the
demo's to free. At most about 17 MB of these alive at once a chip at 2048 rows (the partials' gather), nothing held across
slabs or layers (no DRAM growth after the captures).

**Scope.** The demo patch `tt/patches/p1-slab-gr/0001` (`QWEN38_SLAB_GR=slab.gr:HOOK`, off by default) routes only `is_slab_rows`
(multiples of 128 in 256..2048): the slab forms 512 / 1024 / 2048, padded or not. Decode (1..32 rows) and the 128-row chunks keep the
demo's chain (its no-device test: 512 / 1024 / 2048 take the hook, 32 and 128 do not). The MTP layer's GR (`mtp_v2.py:1104-1164`)
takes the hook too in serving: with the one-pass lever (`QWEN38_MTP_SLAB_PASS=1`, a DEMO_LEVERS switch) its slab rows run in one pass
(`forward_slab_rows`, `mtp_v2.py:3144-3175`), so its read and write see the slab's rows, with the MTP layer's own GR weights (the same
layout, `gr.py:290-347`); its 128-row slices (without the lever), verify and decode keep the demo's chain. Step (b) taps backbone
layers; `--gr-layers mtp` taps the MTP layer's one-pass slab GR the same way (the serving round checks it first).

**Programs and warm-up.** A program depends on the mode and the row tiles only (addresses are runtime args): 4 programs a form, 12
for the 3 forms; P 0 and later slabs share them. In serving they compile in the demo's eager warm pass of every form, before any
capture and before the session forbids misses (as the slab MoE's and QSA's). In slab_check, the first runs and each timing call's warm
call run with misses allowed, outside `guard.timed()`; the traces with misses forbidden.

**L1.** Circular buffers per core: norm 140 KB, mid 50 KB, gate 160 KB (the group's 20 gamma tiles 80 KB), write 32 KB; within the
room beside the resident at KCB 40 (about 1.39 MB).

**Checks before the device** (`tt/tests/test_slab_gr.py`, device-free): the real reader, compute and writer kernels of each mode
compiled on the host (`tt/tests/gr_host/`: the dataflow API and the compute API's float32 arithmetic, with the kernel's rules
enforced: the DEST cycle and 4 tiles, every SFPU op after its own init, fp32 CBs only unpacked to DEST, no FPU copy onto a tile the
SFPU touched in the same acquire, packs into reserved slots) and run on 3 threads through ring CBs of `gr.py`'s sizes
(`slab_gr_harness.cpp`: no hang, no CB overrun, every CB drained, every output page written exactly once, AddressSanitizer). Each
mode against a float32 mirror (norm and write bit for bit), the same bytes on 1, 3 and 5 cores; the pad columns above; the 4 modes
chained with the projections against `gr_stats.ours_read`; `read_rows` / `write_rows` on a stand-in ttnn (the wiring, what stays
alive, one program set per form). Offline: all 4 modes compile and link with the pinned tree's JIT flags at 512, 1024 and 2048 rows.

**The first device run** (queue170, 2026-12-05, `probes/p1/rp2k/run.err`; reversed, no hang) stopped before any kernel ran:
`ttnn.VectorUnpackToDestMode` does not exist at ttnn's top level (the bindings register the vector type,
ttnn-nanobind/program_descriptors.cpp:629, but ttnn does not export it), and the CPU stand-in had it. `gr.py` now takes the vector
type from a fresh descriptor's field, `type(ttnn.ComputeConfigDescriptor().unpack_to_dest_mode)`, with one entry per CB (64,
circular_buffer_constants.h:31), as the resident does (tt/resident/qwen36_resident/model.py:2918). The guard against the next such miss,
`tt/tests/test_ttnn_real.py` (device-free, the real ttnn imported in a child process with the tree's python): every `ttnn.X.Y` the
drop-ins' sources use (gr, ple, qsa, moe) resolves on the real module; the GR programs (4 modes x 3 forms) and the QSA programs (3
forms) are built with the real descriptor classes on a stand-in mesh; the tests' stand-in ttnn modules offer only names the real one
has (the GR stand-in now has one class per descriptor and a ComputeConfigDescriptor whose unpack_to_dest_mode is a vector of its own).

**Step (b) on the device** (`slab_check.py gr --gr-ours`, `probes/p1/rp2a/rp2a-k.sh`): step (a)'s run (serving config, layers 0, 23,
47, attn and mlp, the P 0 and the far slab), then per tapped (layer, block) our read and write on copies of the tapped residual and
block written with the layer's own module: twice (bit-equal); per chip the block, the injection and the written residual against the
oracle next to the demo's (verdict_gr: ours no further from the oracle than the demo, and not broken: PCC >= 0.999, rel <= 0.05),
against the demo's and against our model; ours and the demo's read and write timed in traces on the same copies. The script stops on
a broken kernel, a repeat or contract failure, a hang; the accuracy verdict is the lead's gate.

**Serving** (the shared round with the PLE one-pass and rp3k4, the L1 query read in place): the engine's `--prefill-gr slab` sets
`QWEN38_SLAB_GR=slab.gr:HOOK` and puts `tt/` last on `sys.path` (`engine_main.apply_slab_gr_env`; refused without `--prefill-slab`,
without the hook in the demo tree, or with another object named); INFO `prefill_gr=slab.gr:HOOK`, `prefill_gr_reads`,
`prefill_gr_writes`, `prefill_gr_forms` (`tt/slab/gr.py` STATS; our read and write refuse a graph capture). `make_run_config.py
--prefill-gr slab` passes it; the records add `-slabgr` (with the PLE's `-slabple`, before the fabric's `-ring`); the default is decided
with the PLE's, after the MoE's, the QSA's and the fabric's: the first of (both, PLE alone, GR alone) whose own records exist. The
round (`probes/p1/serve-ple-gr.sh`, then `records-serve-ple-gr.sh` and G7) starts from make_run_config's default config (the line, or
the ring once its own round has passed): rp3k4's L1-query check and its smoke on the serving config (its records must replay), the MTP
layer's GR on its tapped slab, the smoke with the switches (INFO, bit-exact), the speed table with a same-build baseline, then the
records twice with Ref A', and G7. With the PLE on, the records, Ref A' and G7 also carry the PLE's gamma change (the reference's
per-branch gammas in place of the demo's branch 0 for all four branches, `docs/tt/prefill-ple-onepass.md` §4); the records script's
Ref A' line names it.

## 5. Speed: step (b)'s numbers and the breakdown

**Step (b)** (queue172, 2026-12-05, `probes/p1/rp2k/gr.json`; serving config, P 0 and the far slab, layers 0, 23, 47, attn and mlp;
committed 6709a450): accuracy as planned (block rel 0.0017-0.0021 against the demo's 0.0035-0.0046, floor 0.00166; the injection
0.0003-0.0006 against 0.0016-0.0067; the written residual at the floor). Speed, ms a call (10 calls a trace), the same in every case:

| | read | write | a slab (96 reads and writes) |
|---|---|---|---|
| ours | 0.91-0.93 | 0.109 | about 98 ms |
| demo | 1.09-1.10 | 0.152 | about 119 ms |

-22 ms a slab, half the estimate (§2: -42 to -52). Without the read's two all-gathers (about 0.28 ms, the d1s profile's 27.2 ms a slab
/ 96) and two projections (about 0.155 ms), our three read kernels and the statistics take about 0.47 ms a read; the write's one
kernel 0.109 ms. §2's DRAM bytes give about 0.24 ms for read and write together.

**The breakdown** (`slab_check.py gr --gr-programs`, `probes/p1/rp2a/rp2a-p.sh`; one engine start, layer 23, both blocks, both
prompts): each program of a read alone in a trace on copies of the tapped inputs (the statistics, their all-gather, norm, the down
projection, the partials' all-gather, mid, the up projection, gate) and the write; our 4 kernels again with work left out
(`gr.PROBES`, named compile-time arg `probe`: 1 no DRAM reads, 2 no arithmetic, 4 no DRAM writes, 7 the CB traffic alone; each an
`if constexpr`, so probe 0 is the serving kernel: the host harness gives the same bytes) and on a half and a quarter of the grid. A
kernel whose time barely moves without its arithmetic is bound by its data movement; one that scales with the cores is bound by its
per-core work; probe 7 is the floor of the CB handshakes and the program's launch.

What the kernels do per core at 2048 rows, on the whole grid (the units are contiguous runs: norm, gate, write 256 units, 2 to 3 a
core; mid 64 units, one a core on 64 cores; 16 on 16 cores at 512 rows):
- **write:** 60 output tiles; its reader reads the residual and the block one tile at a time, each read followed by its own barrier
  (`read_tiles(..., 1, ...)`): 120 DRAM round trips in series. At about 0.7 µs a round trip that alone is about 85 µs of the 109.
  The first suspect.
- **norm:** 60 output tiles, 33 read batches (stats 4 tiles, the residual 2 at a time); per tile 2 copies, a column broadcast, a
  multiply, 2 fp32 unpacks.
- **gate:** 60 branch tiles (5 hidden tiles x 4 branches x 3 units), 33 read batches; per branch tile 2 BF16 copies, 3 fp32 unpacks,
  the broadcast, 2 multiplies, a sigmoid, an add, and an fp32 pack and unpack of the running sum (3 of 4 branches). Likely bound by
  its SFPU work.
- **mid:** one unit a core on 64 of the cores, 11 batches of 4 fp32 tiles; per tile 4 fp32 unpacks, 3 adds, a silu or a sigmoid.

**The breakdown's numbers** (queue179, 2026-12-05, `probes/p1/rp2a/rp2a-p.log`; committed 8bffc71e; layer 23, 2048 rows, 110 cores;
P 0 and the far slab, attn and mlp alike within 1-2 µs). A read's programs alone: the statistics 40 µs, their all-gather 48, norm 131,
the down projection 102, the partials' all-gather 127, mid 63, the up projection 85, gate 211: 807 µs (the chained read is 0.91 ms:
about 0.1 ms of gaps between its 8 programs). The write 109. Our kernels, µs a call:

| kernel | serving | no reads (1) | no math (2) | no writes (4) | CB only (7) | 55 cores | 27 cores |
|---|---|---|---|---|---|---|---|
| norm | 131 | 91 | 112 | 120 | 8 | 127 | 157 |
| mid | 63 | 27 | 59 | 64 | 6 | 84 | 95 |
| gate | 211 | 133 | 158 | 209 | 13 | 256 | 454 |
| write | 109 | 83 | 109 | 108 | 11 | 147 | 192 |

The write waits on its reads (without them 83; without its math or its writes unchanged), a core at a time (slower on fewer cores):
the one-tile reads in series. Mid waits on its reads (64 cores, 11 batches each). Gate is bound by both its reads (-78) and its
arithmetic (-53) and by the cores (twice as slow on a quarter of the grid); of its about 37 MB of DRAM reads 8.8 MB are gamma read
again by every core (80 KB each) and 4.2 MB 1 / rms tiles of which only column 0 is used. Norm does not speed up on more cores: its
about 35 MB of DRAM traffic (about 270 GB/s) bounds it.

**Changes that keep the bits** (the same fp32 operations in the same order for every output element; only where and when they run):
the readers' batches (a unit's tiles with one barrier, double-buffered CBs, so reads overlap the compute), the writers flushing per
batch instead of per tile, finer units where the grid is not full (mid by (row tile, partial tile): 11 x RT units; gate by (row tile,
hidden tile) with the unit's 1 / rms kept and all 80 gamma tiles resident), the gate's running sum kept in DEST for three branches
(full-sync DEST, 8 fp32 tiles) instead of a pack and unpack per branch, and one column broadcast per unit materialized as a full tile
(then plain SFPU multiplies; bit-equal if the SFPU's multiply is the broadcast's own, to check on the device). None needs new records:
slab_check's repeat and a bit-equality against today's outputs gate each.

**Changes that move bits** (new records with the serving change they ride on): the write also summing the next read's squares (16
programs a layer, the statistics program and one residual read less; another summation order than rms_norm_pre_all_gather's), the
projections' program configs (RP0 D3b: tuned configs reach 177 TFLOPS against about 52 now; another accumulation order), a 352-column
down projection and partial gather (tile 11 is never read; the same columns, another matmul config), approximate sigmoid / silu.

## 6. RP2a-2: the same bits, faster (layout 1)

The changes of §5 that keep the bits, as `tt/slab/gr.py` LAYOUT 1 (named compile-time arg `layout`; LAYOUTS keeps RP2a-1's layout 0
next to it for one round, so the device check can compare the two):
- **gate** by (hidden tile, row tile): 1280 units at 2048 rows instead of 256, in contiguous runs, so a core covers a run of row tiles
  of one or two hidden tiles and reads their 4 branches' gamma tiles once (16 KB, against 80 KB a core: about 1.8 MB against 8.8).
  1 / rms comes compact (below): the reader reads the 4 branches' 128-byte pages of a row tile and copies each into column 0 of its
  own CB tile (the compute's column broadcast reads only column 0). The branch sum stays in DEST: full-sync DEST (8 fp32 tiles), two
  branches an acquire (the BF16 copies of up and r for both first, then 1 / rms and gamma unpacked per branch), the running sum packed
  and unpacked in fp32 once an output tile instead of three times. Every output element: n_b = (r_b * 1 / rms_b) * gamma_b,
  t_b = sigmoid(up_b) * n_b, ((t_0 + t_1) + t_2) + t_3 with the running sum the first operand of each addition, as layout 0.
- **norm** writes 1 / rms compact: [1, 4, rows / 32, 32] fp32 row-major, one 128-byte page per (branch, row tile) (32 KB a 2048-row
  slab against 1 MB), the inv tile's column 0 gathered by the writer; n's tiles two a flush.
- **mid** by (row tile, partial tile): 704 units on the whole grid instead of 64, each one batch of the 4 chips' tiles.
- **write** reads the residual and the block 4 tiles a barrier (double-buffered CBs of 8) instead of one, writes 4 tiles a flush, and
  copies both BF16 tiles under one SrcA format.

On the host harness (`tt/tests/test_slab_gr.py`) both layouts give the same bytes for every output (the CPU stand-in's float32), and
each matches its float32 mirror as before; the stand-in enforces 8 DEST tiles for the full-sync gate. The device check
(`probes/p1/rp2a2/rp2a-2.sh`): `slab_check.py gr --gr-ours` on layers 0, 23, 47 runs ours twice in layout 1 and once in layout 0 on
copies of each tapped block; verdict_layouts needs the block, the injection and the written residual bit for bit equal; both layouts
and the demo's read and write are timed, and verdict_speed needs layout 1's read + write faster on every block. Ours is first built in
the engine's warm passes (`tt/slab/gr_tap.py` WARM, both layouts), so our fp32 statistics' all-gather and its semaphores exist before
the captures (incident 2026-12-05's rule). Then, where the serving round's PLE + GR config and its records exist, an engine smoke on
it with layout 1 serving: the startup replay of records made with layout 0 is the end-to-end check. Estimated (§5): gate 211 to about
130-150 µs, write 109 to 55-65, mid 63 to about 20, norm about 5 µs less: about -15 to -19 ms a slab.

## 7. RP2a-3: the projections without the weight copy

**C1** (queue182, 2026-12-05, `tt/tools/gr_mm_probe.py`, e3b17254; `probes/p1/c1-grmm/grmm.json`; 2048 rows, the GR's compute config:
HiFi4, fp32 accumulation; random operands on all four chips). The demo's prefill call (`prefill_linear`, demo decode_matmul.py:359-375)
copies the decode's DRAM width-sharded weight to an interleaved tensor before every linear, with the note that the 2D multicast
program "admits a sharded in1 but reads it wrong". Every case the probe ran gave today's bits, the direct reads of the width-sharded
weight included: for down (per_core_N 2 on 2-tile bank shards) and for up (per_core_N 8 on 10-tile bank shards: a core's columns
cross a bank boundary), with today's configs and with the swept ones. The demo's warning does not show for these shapes and configs;
the bitwise gate stays. ms a call:

| | served (copy + linear) | the copy alone | resident, today's config | direct, today's config | direct, best |
|---|---|---|---|---|---|
| down 2560 -> 384 | 0.103 | 0.014 | 0.091 | 0.093 | 0.082 (in0_block_w 16) |
| up 384 -> 2560 | 0.085 | 0.014 | 0.075 | 0.073 | 0.0665 (in0_block_w 12) |

The best direct configs keep the demo's grid and blocks (down 6 x 10 cores, 7 x 2 tiles a core, subblock 1 x 2; up 10 x 10, 7 x 8,
1 x 4) and widen the K block. In0_block_w changes the K blocks' count, not the order of the fp32 sums: every swept K block gave the
same bits. Their circular buffers, as the probe estimates them: 704 KB (down) and 1.08 MB (up) a core, against today's 410 and 713 KB.
The engine's L1 allocator reports about 1.24 MB a bank free at startup (the resident's buffers and the demo's); whether up's buffers
fit beside the engine's L1 during a slab is what the serving smoke checks: tt-metal checks every launch's circular buffers against
the lowest occupied L1 address and throws on a clash (tt_metal/impl/program/program.cpp:2575-2679, :3525-3539), so a clash fails the
engine's warm pass instead of hanging.

**RP2a-3** (`tt/slab/gr.py` PROJECTIONS, PROJECTION = "direct"): the read's two projections are `ttnn.linear` on the module's
width-sharded weights with those configs (`direct_config`: the demo's config for the slab form with IN0_BLOCK_W's K block) instead of
`prefill_linear`. No copy, no extra DRAM (a resident interleaved copy would have cost about 385 MB a chip), the same bits. Expected
about -40 µs a read, -4 ms a slab. slab_check gr runs ours once more with the copying projections in the same layout:
verdict_projections needs the same bits, and verdict_speed also needs our read faster than that one.

## 8. RP2a-4: the write by row tile and hidden group (layout 2)

**The layout-1 breakdown** (queue186, 86408120; layer 23, P 0 and the far slab, attn and mlp alike within about 1 µs), µs a call, the
reference layout 0 against layout 1, then layout 1 with work left out and on fewer cores:

| kernel | layout 0 | layout 1 | no reads | no math | no writes | CB only | 55 cores | 27 cores |
|---|---|---|---|---|---|---|---|---|
| norm | 131.8 | 130.2 | 85 | 111 | 119 | 8 | 128 | 157 |
| mid | 63.2 | 59.0 | 18 | 54 | 59 | 6 | 66 | 77 |
| gate | 210.5 | 133.6 | 109 | 108 | 133 | 27 | 221 | 421 |
| write | 109.0 | 105.2 | 84 | 98 | 106 | 11 | 138 | 154 |

The projections: down 101.9 -> 81.8, up 84.6 -> 65.7 (RP2a-3). The statistics 40, their all-gather 48 and the partials' all-gather 128
did not change. A read's programs alone: 807 -> 686 µs.
- **Gate** (B1) delivered: -77 µs. It is now bound per core (twice as slow on half the grid); its reads and its arithmetic each take
  about 108 µs alone.
- **Mid** (B3) and **the write** (B2) did not: -4 µs each against about -43 and -50 estimated. Both wait on DRAM reads shared by all the
  cores, not on a core's round trips: mid reads the 4 chips' fp32 partials (11.3 MB), the write the residual and the block (21 MB, the
  block read again by each of the 4 branch units). More units and batches move the same bytes.
- **Norm** (B4) as expected: its about 34 MB of traffic did not change.

**Layout 2** (`tt/slab/gr.py` LAYOUT = 2, REFERENCE_LAYOUT = 1): norm, mid and gate as layout 1; the write by (row tile, group of 5
hidden tiles), 256 units at 2048 rows. A unit reads the row tile's injection tile once (kept while the row tile stays: the reader copies
column b into column 0 of branch b's own CB tile), then per hidden tile the 4 branches' residual tiles and the block tile once, and
writes the 4 branches' output tiles with one flush. Every output tile gets layout 1's instructions (r, y and the injection copied, the
column broadcast multiply, the add): the same bits. The write's reads fall from about 21 to 13 MB; its time without reads (84 µs)
bounds the gain: about -15 to -20 µs a write, -1.5 to -2 ms a slab. slab_check gr compares LAYOUT with REFERENCE_LAYOUT bit for bit and
times both.

## 9. RP2a-4b / 4c: switches that move bits (off by default)

Each is measured alone first (`slab_check.py gr --gr-ours --gr-variant KEY=VALUE`: ours with the switch against the same layout
without it, the accuracy against the float64 oracle next to the demo's, the read and write timed), and turned on only with a records
round. µs and ms a slab (96 reads and writes) are estimates from §8's numbers.
- **PARTIALS = "allreduce"** (`tt/slab/gr.py`): `ttnn.all_reduce(partial, cluster_axis=1)` (ttnn/cpp/ttnn/operations/ccl/all_reduce/
  all_reduce_nanobind.cpp:55-65; a reduce-scatter and an all-gather where the shape allows, experimental/ccl/all_reduce_async/
  all_reduce_async.cpp:272-310) sums the 4 chips' fp32 partials instead of the all-gather and mid's chip-order sum; mid (named arg
  `summed`) then reads one tile a unit, 3 MB instead of 11.3. Estimated: the partials' collective 128 -> about 75 µs, mid 59 -> about
  20: about -90 µs a read, about -8.5 ms a slab. The binding's documentation says FLOAT32 takes "a dedicated reduction path": the
  measurement shows which path runs and the sum's precision (the injection's and the block's error against the oracle).
  **Measured** (queue188, rp2e-partials: layers 0 / 23 / 47 on P 0 and the far slab of code-review-32000-r0, 12 blocks): every verdict
  passes. The read takes 0.596-0.604 ms against 0.668-0.686 without the switch: -6.6 to -7.8 ms a slab. The block's error against the
  oracle is rel 0.0019-0.0021, against the demo's 0.0035-0.0046. The write is unchanged. It waits for the next records round.
  - **The path all_reduce takes:** reduce-scatter + all-gather, not the composite all-gather + local sum.
    - `ttnn.all_reduce` calls the experimental all_reduce_async with Sum (ttnn/cpp/ttnn/operations/ccl/all_reduce/
      all_reduce.cpp:36-49).
    - That falls back to all-gather + local sum only for a ROW_MAJOR tensor or one padded on the gather or scatter dim
      (experimental/ccl/composite_common.cpp:33-62, :286-306; the choice at all_reduce_async/all_reduce_async.cpp:391-396).
    - Our partial is [1, 1, 2048, 384] fp32 TILE, 64 x 12 tiles. Both tiled dims divide by the 4 chips in whole tiles, so it takes the
      reduce-scatter + all-gather branch (:437 on).
    - The timing agrees: the read fell by 70-80 µs, out of the about 128 + 59 µs the gather's collective and mid's chip sum took before
      (§8). A composite all-gather of the same fp32 partials would have been no faster than ours.
  - **Precision:** the binding says FLOAT32 "takes a dedicated reduction path" (all_reduce_nanobind.cpp:46).
    - The injection's error against the oracle went from rel 0.0003-0.0006 to 0.0004-0.0009. The block's is unchanged. Both stay 4-8x
      better than the demo's.
    - That fits another fp32 summation order. The reduce kernel's own arithmetic was not traced, so no more is claimed.
  - **The switch** (the records round, 2026-12-05): the engine's `--gr-partials allreduce` (with `--prefill-gr slab`) sets
    `STRATA_GR_PARTIALS`, which `tt/slab/gr.py` takes at import; gather stays the default and sets nothing. make_run_config writes it,
    names its records `-grar` after `-slabgr`, and turns it on by default where those records exist, as the other switches. A switch,
    not a flipped default, so the round's base run keeps today's bits and today's records keep replaying until the new ones exist.
    INFO `prefill_gr_partials` names the path that served.
- **SIGMOID = "approx"** (gate's sigmoid in its fast, approximate mode, `sigmoid_tile_init<true>`, `sigmoid_tile<VectorMode::RC,
  true>`, compute_kernel_api.h:126-175): **measured and dropped** (queue188, rp2e-sigmoid). The block's error against the oracle was
  rel 0.041-0.066, 10-15x the demo's 0.0035-0.0046, for -0.8 to +1.4 ms a slab. RP2a-4c removes it; the kernels keep the exact
  sigmoid only.
- **NORM_STATS = "fused"** (RP2a-5, c8ced06a; built, measured, **dropped**). The write also summed the squares of the BF16 values it
  wrote, per row and group of 5 hidden tiles. The next read of that very output took them in place of rms_norm_pre_all_gather and its
  1 MB gather, with 128 KB gathered instead.
  - **How:** the squares and an SFPU row sum in a full-sync acquire per branch, then a 128-byte page per (branch, row tile, group).
    Norm summed the 4 chips' 4 groups by rows. An identity check let only the last write's own output take them.
  - **queue192** (rp2g-stats, layers 0 / 23 / 47 on P 0 and the far slab, 12 blocks): the fused statistics were taken on every block
    and repeated bit for bit. Against the separate read, the block's rel was 0.0006-0.0013 and the injection's 8.7e-5 to 1.6e-4: within
    fp32 summation order, though 8 blocks were above the 1e-4 bound set for the injection.
  - **It is slower on every block:** the write + read pair took 0.776-0.794 ms fused against 0.756-0.769 separate. That is +7 to +34
    µs, or +0.7 to +3.2 ms a slab, against the -6 to -7 ms estimated.
  - **Why:** the squaring and row sums added to the write (a second pack of every tile, a full-sync acquire per branch and unit, the
    reduce) cost more than the statistics program and the gather they replace. The write is already close to its compute and DRAM
    bounds (§8).
  - The diff was reversed (lead, 2026-12-05). The next records round's GR item is PARTIALS alone.
