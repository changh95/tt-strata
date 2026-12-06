# P1 RP2b: the GDN block of the slab as a drop-in

Part of the prefill redesign (`docs/tt/prefill-redesign-plan.md` RP2, the order in `docs/tt/prefill-redesign.md`: "the conv window, the
layout ops and the chunk kernel in one kernel writing the demo's state layout; the projections and collectives stay"). Pinned demo:
`strata-deps/tt-metal-p1` at d98dbd5621d; demo paths below are under `models/demos/blackhole/qwen38_flash_next/`. Design agreed with the
lead on 2026-12-06 (option A below; prefill3's earlier note reached the same design and is merged here).

## 1. Where the time goes

- **queue202** (2026-12-05, the serving prefill with PLE every, GR slab + all-reduce, ring; `probes/p1/prof2/slab-profile2.log`,
  `probes/p1/d2-dev-32k/blocks.json`): gdn is 89.8 ms of a 2048-row slab at P 0 and 90.8 near 30K (the padded far slab), 36 GDN
  layers. Near 30K by category: layout 39.7, matmul 17.3, eltwise 13.9, collective 11.4, the chunk kernel 7.6. By op: matmul 17.3
  (3 a layer), slice 11.0 (25 a layer), tilize 10.9 (3), the chunk kernel 7.6, reduce-scatter 7.5, copy 6.4 (7), mac 5.9 (3),
  concat 5.5 (3), binary 4.9 (7), all-gather 3.8.
- **One layer in call order** (queue202's profile near 30K, layer 0, the padded far slab with 1,824 rows committed; prefill2's per-op
  analysis of `probes/p1/d2-dev-32k`; 67 ops, about 2.55 ms; prefill3's d1s list, line fabric, agrees within a few us but for the
  all-gather, 184 there):

| Piece | Code | us |
|---|---|---|
| all-gather of the hidden rows | `ttnn/gdn.py:2450-2482` | 107 (kept) |
| in-projection: the weight's interleaved copy, the matmul | `gdn.py:2503-2510`, `ttnn/decode_matmul.py:359-375` | 61 + 306 (kept; the copy: A3) |
| landing (qkv into `rows_state.qkv`: slice + copy) and the z / a / b slices | `gdn.py:2530-2559` | 130 |
| FIR taps by row shifts: 2 untilizes, then per tap 2 slices, a concat, a tilize (101-103) | `gdn.py:2594-2621` | about 690 |
| conv: multiply 40, 3 mac 46 / 45 / 76, silu 42 | `gdn.py:2623-2648` | 248 |
| chunk inputs: flat q / k slices, v x row mask, the b / a typecasts, sigmoid, softplus, the g multiply (x the pad mask) | `gdn.py:2650-2744` | about 135 |
| the chunk kernel | `gdn.py:2746-2810` | 216 (kept) |
| post: typecast 37, rms_norm 22, z typecast / sigmoid / typecast 21 + 37 + 15, 12 head slices 32, concat 27, gate multiply 39, copy 22 | `gdn.py:2829-2894` | about 251 (the copy 22 is the out-projection's weight copy: A3) |
| out-projection matmul; reduce-scatter; copy into `rows_state.output` | `gdn.py:2895-2918` | 135; 209; 15 (kept) |
| commit: the final state's copy 5 (kept), the padded slab's history select matmul 42 (at P 0: untilize, slices, pad, tilize, copy) | `gdn.py:3216-3272` | 47 |

The pieces A replaces (landing, taps, conv, chunk inputs, post, the history) are about 1.45 ms a layer, about 52 ms a slab; A3's two
weight copies 83 us a layer, 3 ms a slab.

## 2. What exists: the demo's fused GDN programs (checked in the pinned tree)

`ttnn/fused/gdn_pre_rows` (the landing, the FIR row shifts by exact 0/1 select matmuls, the conv, silu, q / k norm and scale with the GQA
copy, v's row mask, beta / log decay and the z sigmoid; two core groups, a 16-bit and an fp32 DEST) and `ttnn/fused/gdn_post_rows`
(`post_cast` fp32 -> bf16; `post_norm`: the weighted RMSNorm, the head fold, the gate and the next history tile). Their contract: each
step is the chain op's own LLK sequence in its DEST width, one pack per op, so they give the chain's bits; their bitwise oracles are
transcriptions of the slab chain itself (`gdn_pre_rows/__init__.py:731-854`: `_shifted_rows_slab`'s row-major shifts;
`gdn_post_rows/__init__.py:376-416`: `_gate_and_project_rows`' slab branch and `commit_rows_full`'s slab history); the demo's device test
checks them bit for bit, also under a trace, at 32 and 128 rows only (`tests/test_gdn_rows_device.py:21`, `:78-84`). The slab never uses
them (it runs the composed chain, `ttnn/fused/gdn_rows_wrap.py:173-181`; the wrap admits the 32-row form only, `:89-100`).

The lead's four claims, checked (2026-12-06):
1. **They accept NC = 64.** pre: NC from the projection's rows (`gdn_pre_rows/__init__.py:571`), the work split for any NC (`:480`,
   `:591`), NC a writer compile-time arg (`:607`), page maps in NC (`:183-200`); the kernels compute pages from (group, tile row), no
   array bounded by NC. The longest runtime-arg list at NC 64 is group B's reader, about 87 words (832 units on 20 cores), under
   tt-metal's 341 (`tt_metal/api/tt-metalium/kernel_types.hpp:50`). post: unit = head x NC + tile row computed in the kernels
   (`kernels/reader_norm.cpp:79`, `writer_norm.cpp:79`), a fixed runtime-arg count per core (`gdn_post_rows/__init__.py:325`, `:331`),
   768 units over the grid (`:229`, `:303`), the history from tile row NC - 1 (`reader_norm.cpp:104`, `writer_norm.cpp:107`). On the
   device only 32 and 128 rows were run: step 1 runs NC 64.
2. **L1.** The CB region a core: pre group A 186 KB (156 without the q / k norm buffers a flat-form pre drops), group B 60 KB, post_norm
   136 KB, post_cast 48 KB; none persistent. From the allocator base (153,536 at KCB 40, decode2) that ends at most about base + 190 KB,
   against the resident's lowest buffer at base + 1,306,240. What binds is the prefill's own L1 tensors alive at the launch (tt-metal
   checks a launch's CB region against the lowest occupied L1 address and throws, `tt_metal/impl/program/program.cpp:2575-2580`,
   `:3525-3531`): step 1 records the allocator's view at the GDN block's entry; queue204's l1edge summary is still to come.
3. **The flat q / k path is pure data movement.** The slab lands the conv's q | k columns with `ttnn.slice(..., output_tensor=)`
   (`gdn.py:2664-2671`; slice has dataflow kernels only, `ttnn/cpp/ttnn/operations/data_movement/slice/device/kernels/`); the chunk op
   passes bf16 flat q / k through (`chunk_gated_delta_rule.cpp:204-207`, `:263`) and the rank-3 reshapes are views (`gdn.py:2775-2786`).
   A slab pre that writes silu's q | k bits keeps the chain's bits.
4. **The masks and the sign of zero.** v: the chain multiplies by `row_mask_bf16_col` (`gdn.py:2707`), all ones for a slab
   (`gdn.py:885`, rows == tile_rows, padded too); gdn_pre_rows runs the same FPU multiply with the mask tile its reader builds
   (`kernels/reader_qkv.cpp:197-198`), which also turns a silu -0.0 into +0.0 as the chain's does. q / k: no mask in the slab. **beta /
   g of a padded slab: not reproduced by gdn_pre_rows.** The chain multiplies them by `pad.mask_fp32` (`gdn.py:2717`, `:2734`; an fp32
   SFPU multiply, so a negative g times 0.0 may be -0.0), while gdn_pre_rows zeroes masked rows in its writer (+0.0). RP2b's pre must
   run the chain's multiply (`mul_binary_tile` on the mask tile, as `kernels/compute_gates.cpp` runs the chain's other fp32 multiply),
   not a writer zero. Step 1 reports the padded rows' zero signs.

## 3. The design (option A)

Three `generic_op` programs a layer in place of about 58 ops; the demo's in-projection, chunk kernel, out-projection, reduce-scatter,
final-state copy and collectives stay:
- **pre** (from gdn_pre_rows): reads `projected` [T, 4160] and the history tile; writes the flat q and k (silu's bits), v (x the row-mask
  tile, the chain's multiply), beta and g token-major (one tile per tile row, columns 0..11; the padded form x `pad.mask_fp32` by the
  chain's multiply) into the rows state's buffers, and the z sigmoid (bf16).
- **post_cast** and **post_norm** (gdn_post_rows): the chunk kernel's fp32 output to bf16; the weighted RMSNorm, the token-major fold, the
  gate into `gated` [T, 1536] in DRAM; the next history into a scratch tile. The padded form takes the history from the last committed
  tile row (the committed rows are a multiple of 32, `ttnn/slab_pad.py:66-77`), found in-kernel from `pad.mask_fp32`.
- The commit copies the scratch history into `rows_state.history` (one 160 KB copy) instead of its 6 ops or the select matmul.
  `rows_state.qkv` is no longer written: only the slab chain reads it (the taps and conv, `gdn.py:2601`, `:2634`; the commit,
  `:3237-3249`); the decode hand-off reads `history` and `state.recurrent` (`tt/engine/engine_resident.py:202`), which get the same
  bits (decode2: the hand-off does not change).
- **Exactness:** bit-exact by construction, to be proven at 2048 rows (step 1 for the demo's programs, step 3 for ours). Open: whether
  the chain's slab `rms_norm` takes the same kernel as at 128 rows (the layernorm factory switches to its large-tensor kernel when its
  CBs do not fit the free L1, `ttnn/cpp/ttnn/operations/normalization/layernorm/device/layernorm_op_multi_core.cpp:322-349`).
- **Time:** pre + post move about 72 MB a layer and chip through DRAM (about 83 MB with gdn_pre_rows' re-read of the previous tile row,
  `kernels/reader_qkv.cpp:164-166`, which a slab version can keep in L1): 6.8-9.6 ms a slab at 270-380 GB/s; pre's conv (6 select
  matmuls, a multiply, 3 mac and silu per tile) is likely compute bound. Estimate: pre 6-9 ms, post 3-5, the history copies 0.3:
  **8-14 ms in place of about 52: -38 to -44 ms a slab** (P 0 about the same). Step 1 times the demo's programs at NC 64.
- **A3** (same bits): the projections read the width-sharded weights directly (GR's RP2a-3, `docs/tt/prefill-rp2-gr.md` §7): the two
  weight copies, 61 + 22 us a layer, about -3 ms a slab; a probe of the two shapes first (the demo's "reads it wrong" warning).
- **Hook** (step 2-4: `tt/patches/p1-slab-gdn/0001`, `QWEN38_SLAB_GDN=module:object`, off by default, the GR patch's form): in
  `forward_rows` (`gdn.py:3007-3024`) a slab rows state takes `hook.rows_body(gdn, full_hidden, rows_state, state) -> (output,
  final_state)` in place of `body(...)` (`:3022-3023`); in `commit_rows_full` (`:3216`) a slab rows state takes `hook.commit_history(gdn,
  rows_state)` in place of the history branches (`:3233-3271`); the final-state copy (`:3226-3232`) stays. The 32- and 128-row forms,
  verify and decode never take it.
- **Programs:** 3 a form plus a padded variant of pre and post_norm (a compile-time flag), all built in the demo's warm passes before
  any capture; per-core runtime args (first unit, count), a fixed count per form (the generic_op cache-key lesson of 2026-12-05).
- **Option B** (our own WY recurrence with the conv in its producers, writing `state.recurrent`): about -4 to -8 ms beyond A (the chunk
  kernel is 0.21 ms a layer, near its serial bound), bit-exact only by reproducing `chunk_gated_delta_rule`'s fused path op for op;
  3-5 weeks. Not now.

## 4. Steps

| Step | What | Size |
|---|---|---|
| 1 | The tap and the early facts (below) | CPU 1 d, 1 device run |
| 2 | Our programs: `tt/slab/gdn.py` (HOOK), `tt/slab/kernels/gdn_pre_*.cpp`, `gdn_post_*.cpp` from the demo's (Apache-2.0, attribution kept) with §3's changes; a host harness as GR's (`tt/tests/gr_host/`) | CPU 3-4 d |
| 3 | `slab_check.py gdn --gdn-ours`: ours on the tapped inputs against the demo's tensors bit for bit, twice, full and padded; timed per layer | 1-2 runs |
| 4 | The demo patch and its no-device test; `--prefill-gdn slab`; the smoke on the serving config with `--replay-gate require` on today's records; the speed table | CPU 1 d, 1-2 runs |
| 5 | make_run_config's default if steps 3-4 are bit-exact and faster (the lead decides); else a records round | - |
| 6 | A3; bits-preserving tuning from step 3's numbers | CPU 1-2 d, 1-2 runs |

**Results (2026-12-06).**
- Step 1 (queue221, 5dce3007): the demo's fused programs at NC 64 bit-equal to the chain but for g (the softplus, §5); 15.3-15.4 ms
  a slab against about 52 ms of chain ops.
- Step 2 v2 + step 3 (queue223, b1aa15db; v1, queue222, differed only in g): ours bit-equal to the chain on every tensor of both forms
  (q, k, v, beta, g, the z sigmoid, gated, the history; the padded rows' zero signs too); a layer 0.437-0.511 ms (pre 0.323, post_cast
  0.045, post_norm 0.069 full / 0.115-0.135 padded): 15.7-18.4 ms a slab.
- Step 4 (queue226, 099ef3da; queue224 stopped on the rows state's placement contract, fixed in 4a v3: the hook's outputs keep the
  chain's placements, a CPU test models the device ops' stamping): the smoke replayed 13/13 records; the speed table, the serving
  config against the same plus `--prefill-gdn slab`, back to back: prompt 1K 2,828 -> 3,004 tok/s (+6.2%), 4K 4,494 -> 4,884 (+8.7%,
  over the 4,825 stop line), 32K 4,845-4,856 -> 5,309-5,322 (+9.6%); TTFT 0.362 -> 0.341 / 0.906 -> 0.836 / 6.62 -> 6.04 s; the
  tokens identical, the decode 6.966 against 6.963 ms a token, the L1 report identical.
- Step 5: make_run_config's default is `--prefill-gdn slab` where the tree has the hook and slabs are on (no records of its own).

### Step 1: the tap (`slab_check.py gdn`, `tt/tools/slab_check_gdn.py`, `tt/slab/gdn_tap.py`, `tt/slab/gdn_stats.py`)

- **The tap** wraps the demo's `Qwen38TTNNGDN.forward_rows`, `_project_rows_linear`, `_chunk_rows`, `commit_rows_full` and the gdn
  module's `prefill_linear` in the process (no demo patch), for `--gdn-layers` (default 0, 22, 46) on the 2048-row slab, one set of
  device copies per form (full, padded): the history and state in, the projection, the chunk kernel's inputs (q, k, v, beta, g) and
  outputs (o, the final state), the gated rows, the output rows, the history and state out, the padded form's mask (about 52 MB a chip,
  layer and form). Cloned at the first eager call (a first call under a capture keeps nothing), refreshed by every replay. A stamp
  tile per (layer, form), zeroed before each request, says which forms the request refreshed. At the first eager call it records the
  L1 allocator's view (base, lowest allocated block, largest free).
- **The analysis** (`gdn_stats`, CPU, per chip): the demo's q, k, v, beta, g, o, final state and gated rows against the float64 oracle
  on its own projection, history, state and weights (conv, silu, normalized q / k, the gated delta rule of `reference.py:128-170`, the
  gate); the contract: shapes, finite, the history exactly rows A - 3 .. A - 1, the committed state the final state.
- **`--gdn-fused`** (the lead's early fact): the demo's gdn_pre_rows and gdn_post_rows at NC 64 on the tapped tensors, all built in the
  engine's warm passes (`gdn_tap.WARM`); bit for bit: pre's v, beta / g (committed rows) and z sigmoid (against the chain's own 4 ops on
  the tapped projection), post's gated rows (with the chain's sigmoid and with pre's) and history (full form); twice; then pre,
  post_cast and post_norm each timed in a trace. Outcome: NC 64 on the device, the rms_norm kernel question at serving size, the L1 room
  at the GDN block, and a first time for pre / post at slab size.
- Device script `probes/p1/rp2b/rp2b-tap.sh` (one engine start, below 50 C, about 15-25 minutes).

### Step 2: our programs (`tt/slab/gdn.py`, `tt/slab/kernels/gdn_*`), as built

- **Kernels:** copies of the demo's gdn_pre_rows and gdn_post_rows kernels (pinned tree d98dbd5621d, Apache-2.0, each file's header
  names its source) with these changes, nothing else:
  - `gdn_pre_compute_qkv.cpp`: q / k groups send silu's tiles straight to the writer (no rms_norm mirror, no scales); v keeps silu
    and the row-mask multiply. `gdn_pre_reader_qkv.cpp`: the norm's scalar tiles are no longer read.
  - `gdn_pre_writer_qkv.cpp`: q / k token-major flat, page c * 16 + 4 kh + d of `rows_state.q` / `k` [1, 1, T, 512] (no GQA copy,
    no head-major layout); v unchanged.
  - `gdn_pre_reader_gates.cpp` / `gdn_pre_compute_gates.cpp` (named arg `padded`): the padded form reads tile c of `pad.mask_fp32`,
    broadcasts its column 0 across the tile in L1, and multiplies beta and g by it with `mul_binary_tile` in the fp32 DEST (the chain's
    binary_ng fp32 multiply, `gdn.py:2717`, `:2734`); the full form runs the demo's sequence unchanged.
  - `gdn_pre_writer_gates.cpp`: beta and g tiles written as they are, page c of `rows_state.beta` / `g` [1, 1, T, 12] fp32 (the flat
    path's token-major gates) instead of the head-major column transposes.
  - `gdn_post_reader_norm.cpp` / `gdn_post_writer_norm.cpp` (named arg `padded`): the history is rows A - 3 .. A - 1 with A the
    committed rows (`gdn_history.hpp`): T for a full slab; for a padded one the mask's count of ones, found by a binary search on the
    first word of each mask tile and the last committed tile's column 0 counted (about log2 NC + 1 dependent reads, once a kernel). Any
    A from 3 works, so the tail fold's accepted counts (any count in [33, rows), `docs/tt/prefill-tail-fold.md` §3) are covered: the
    three rows come from one tile row or straddle two (the history units read both blocks of their eight column tiles, a fixed
    16-page push). `tt/tests/test_slab_gdn.py` mirrors the search and the copy on host tiles for A in {33, 34, 64, 65, 66, 1000,
    1847, 2047, T}.
  - post_cast is the demo's own program, unchanged (`gdn_post_rows.post_cast`).
- **Builders:** `run_pre` and `run_post_norm` through the demo's `ttnn/fused/program.py` helpers and gdn_pre_rows' host helpers
  (selection tiles, constant tiles, the weighted work split; group B takes `GROUP_B_COLUMNS` = 3 grid columns at first, tuned in step 3).
  Every per-core runtime-arg count is fixed by the form; `padded` is a named compile-time arg, so the full and padded programs have
  their own cache entries.
- **Hook** (`HOOK.rows_body`, `HOOK.commit_history`): the demo's projection, our pre, the demo's chunk kernel, post_cast, our
  post_norm, then the demo's slab out-projection / reduce-scatter / landing call for call; the layer's constants and each form's
  history scratch are made at its first eager call (a first call under a trace capture refuses), the rest per call like the chain's.
- **CPU checks:** `tt/tests/test_slab_gdn.py` (every kernel's runtime-arg layout and CB indices against the builder, the named arg,
  the io order, the CB regions), `test_slab_gdn_tap.py` (check_ours on stand-ins), `test_ttnn_real.py` (every ttnn name gdn.py uses).
  The kernels themselves are first compiled on the device, in the engine's warm pass, where an error is caught and reported.

### Step 3: ours on real slabs (`slab_check.py gdn --gdn-ours`, `probes/p1/rp2b/rp2b-ours.sh`)

On the step-1 tap: our pre, the demo's post_cast and our post_norm on each tapped (layer, form), built in the warm pass, bit for bit
against the chain on every row of both forms (q, k, v, beta, g, the z sigmoid against the chain's own ops, gated, the next history),
twice, then timed. The gate for step 4: bit-equal on every case, both forms; the speed against about 52 ms a slab. A warm failure
reports the exception's head and, for a JIT build failure, the compiler's error lines (file and line).
With prefill2's tail fold on (`--prefill-tail fold`), the same run on code-review-32000-r0 checks a padded slab that accepts 1,847 rows:
the tail-rows GDN gate of the fold's records round.
