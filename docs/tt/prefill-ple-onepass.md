# P1 PLE one-pass: layer 1's per-layer embedding over a whole slab

Part of the prefill redesign (`docs/tt/prefill-redesign.md`: PLE first, -28 to -32 ms a slab). The d1s profile
(`docs/tt/evidence/p1-prefill-rp0-d1s-2026-12-04.json`) puts the PLE at 36.0 ms of a 2048-row slab at P 0 and 37.2 near 30K: 939 ops,
96 all-gathers (13.1 ms), on layer 1 only.

## 1. Why the demo runs 16 passes

`_inject_ple_slab` (demo `ttnn/layer.py:1319-1363`) runs the 128-row chunk pass once per 128-row block of the slab (:1329-1357), with
a full history commit after each (`ttnn/ple.py:1723-1738`). Its docstring says why (:1320-1322): "The PLE's gate keeps token-major
`[rows, 4, 2560]` fp32 intermediates whose branch dim pads to a tile: at 2048 rows they would be 670 MB." The rows path is token-major
`[1, rows, 4, 640]` (`ttnn/ple.py:1514-1534` permutes the branch-major residual in and the delta out), so the 4-branch dim pads to a
32-row tile (8x the bytes), and the gate (`ttnn/ple.py:1405-1446`) all-gathers the normed key and query to the full width
(`[1, rows, 4, 2560]`, :1409-1410) and typecasts both to fp32 in L1 (:1417-1418) before one dot product: 2048 x 32 x 2560 x 4 B = 671
MB a tensor at 2048 rows. A pass is 59 ops with 6 all-gathers.

## 2. The one pass (`tt/slab/ple.py`)

The math is the demo's reference (`tt/ple.py:195-237`; the conv `reference.py:172-211`). Every `[4, rows, 640]` tensor stays
branch-major, the residual's own layout (10.5 MB a chip at 2048 rows, no padding):
- the n-gram rows tilized and all-gathered once; the key and value projections as the demo's `ttnn.linear`; the key's (branch, local
  hidden) columns split into `[1, 4, rows, 640]` by 4 slices and a concat;
- the key, query and conv norms: `rms_norm_pre_all_gather`, the statistics' all-gather, `rms_norm_post_all_gather` without a weight
  (an fp32 unit), then the per-branch gamma as a `[1, 4, 1, 640]` fp32 multiply (the demo's tensors hold 1 + w, demo
  `ttnn/ple.py:194-210`; the norm kernel broadcasts one row of a weight, so the demo's own norms scale every branch by branch 0's:
  §4, the second device run);
- the gate as a partial dot product: each chip's fp32 sum over its 640 columns, the 4 partials all-gathered on dim 0 and summed by
  `fast_reduce_nc` in chip order 0..3: no full-width gather and no 671 MB tensors;
- the coefficient (sign, square root, sigmoid) on `[1, 4, rows, 1]`, gated = value x coefficient, the conv norm;
- the dilated conv over the rows: the 9-row history (the demo's state stays token-major `[1, 9, 4, 640]`, so the decode hand-off
  is unchanged) permuted to branch-major and concatenated with the normalized rows in ROW_MAJOR (offsets 3, 6, 9 are not tile rows),
  4 row-offset slices tilized, multiplied by the taps (`[1, 4, 1, 640]`) and summed, then silu;
- delta = gated + conv, injected = residual + delta;
- the commit: a full slab's last 9 normalized rows into the token-major history; a padded slab (`QWEN38_SLAB_PAD`) the demo's own
  one-hot picks: the 128-row block holding row accepted - 1 blended from the 16 blocks (`ple_block_pick`), then the demo's
  `_commit_ple_padded_history` (`ttnn/layer.py:1365-1393`).
About 63 programs a full slab (the padded form 50 more for the pick blend), 5 all-gathers, against the demo's 939 ops and 96
all-gathers. The slab trace's DRAM peak is about 150 MB a chip (a handful of 10.5-21 MB tensors live at once). Estimate 5-8 ms a
slab, -28 to -32.

Not bit-equal to the demo: the gate's sum runs per chip then over the chips (the demo sums the gathered 2560 in one reduce), and the
norms round once (the demo's post kernel applies gamma in BF16 output). Every op is a deterministic ttnn program with a fixed order of
reduction (the chips 0..3 in `fast_reduce_nc`, the columns within a chip in the op's own order), independent of the grid; slab_check
runs it twice and requires the same bits. Only the slab forms take it (`_inject_ple_slab` is the slab path's PLE); the chunk, verify
and decode forms keep the demo's.

## 3. The switch

`tt/patches/p1-slab-ple/0001` adds `QWEN38_SLAB_PLE=module:function` to `_inject_ple_slab` (off by default; the demo's no-device test
`tests/test_slab_ple_hook_no_device.py`, 6 tests). The function is `slab.ple:inject_slab(layer, residual_rows, prepared, rows_state)`;
the hook checks its result (the residual rows' shape, BF16 TILE) and frees the residual rows as the demo's path does. The engine's
`--prefill-ple slab` sets `QWEN38_SLAB_PLE=slab.ple:inject_slab` and puts `tt/` last on `sys.path` (`engine_main.apply_slab_ple_env`;
refused without `--prefill-slab`, without the hook in the demo tree, or with another function named); INFO `prefill_ple`,
`prefill_ple_calls`, `prefill_ple_forms`, `prefill_ple_gamma` (`tt/slab/ple.py` STATS; serving's is `reference`, §4; the pass refuses a
graph capture). `make_run_config.py --prefill-ple
slab` passes it; its records add `-slabple`; its default is decided with RP2a-1's `--prefill-gr` (the first of both, PLE alone, GR
alone whose own records exist). One records round with RP2a-1 and rp3k4 (`docs/tt/prefill-rp2-gr.md` §4, Serving); if RP2a-1 is not
ready, the same scripts with `GR=0` make the PLE's alone. Those records, their Ref A' and G7 are the first with the reference's
per-branch gammas in the prompt's PLE (§4, the second device run): the smoke requires `prefill_ple_gamma=reference`, and the records
script's Ref A' line names the change next to the serving config's own numbers.

## 4. The check on real slabs (`tt/tools/slab_check.py ple`)

The engine opens with the serving config's args; a tap (`tt/slab/ple_tap.py`, in the process, no patch) keeps the demo's slab pass's
inputs and outputs per form (full, padded): the residual rows in and out, the n-gram rows, the history before and after. After each
of the `qsa` mode's two requests, per form: our one pass on copies of the same inputs (a scratch history; the padded form with the
demo's `slab_pad` engaged), twice (the same bits), both passes timed in traces on those copies, and per chip the delta (out - in) and
the next history of ours and of the demo against the float64 oracle (`tt/slab/ple_stats.py`, checked against the demo's reference in
`tt/tests/test_slab_ple.py`) on the device's own inputs and weights; and ours against the demo's (the delta, the history, the output),
printed next to them: the oracle reads the same device weights as ours, so a weight ours used wrongly would show only there.
verdict_ple: per chip and per output ours no further from the
oracle than the demo, and not broken (PCC >= 0.999, rel <= 0.05); both forms must be seen. The history's rows too (the decode
hand-off reads them, so which rows are committed and in which layout must be exact, even where the values differ by rounding):
`ple_stats.history_positions` takes each of its 9 rows (token-major `[9, 4, 640]` per chip, joined to `[4, 2560]`) against the oracle's
normalized row at the expected position (the 9 ending at the last committed row: all rows for a full slab, `accepted` for the padded
one) and against every distinct row within 16 of it; each must be within rel 0.05 of its own row and at most a quarter as far from
it as from any distinct neighbour (a repeated n-gram gives two equal rows, which a hand-off reading them cannot tell apart either).
Ours must pass; the demo's is reported. A shift by one row, a swapped branch or another block's rows fail it (`tt/tests/test_slab_ple.py`).

The gate's 4-chip sum runs in a fixed order: the partials all-gathered on dim 0 (chip c's at index c, the mesh's order) and summed by
`fast_reduce_nc` over that dim, chip 0 first; no op's result depends on the grid it runs on. slab_check runs the pass twice and
requires the same bits, and the serving change's records are made with `--repeat 2`.

The CPU tests run the one pass's whole op sequence on a torch-backed stand-in for the ttnn calls (per chip, use-after-free checked)
against the oracle, for a full slab and padded ones (accepted 1824, 1952 and 32): equal to 1e-12.

**The first device run** (queue168, 2026-12-05, `probes/p1/ple1/run.err`; reversed, no hang) stopped at the first form, at the
coefficient's multiply (`ple.py`'s `gated = value_b * coefficient`): "Invalid subtile broadcast type" (binary_ng_device_operation.cpp
:246). The cause: `fast_reduce_nc` reports its input's padded shape as its output's logical shape (fast_reduce_nc_device_operation.cpp
:121-127), so the summed gate was `[1, 4, rows, 32]`, not `[1, 4, rows, 1]`, and binary_ng has no broadcast between `(rows, 640)` and
`(rows, 32)` (`get_subtile_broadcast_type`, :217-246: equal, a scalar, a row or a column of one side, nothing else). The fix relabels
the reduced tiles `[1, 4, rows, 1]` (`ttnn.reshape` with the padded shape, as the demo's GR does after its own `fast_reduce_nc`,
gr.py:931): a column broadcast. The stand-in accepted it because its tensors had no padded shape. It now has one (TILE: the last two
dims rounded up to 32), its `fast_reduce_nc` reports the padded shape as the device does (the extra columns NaN), its reshape takes
the padded form, and its multiply and add apply binary_ng's rule and refuse what the device refuses. Every tensor-tensor multiply and
add in the pass is now one of NONE, ROW_B (the gammas and taps), COL_B (the coefficient), SCALAR_B (the padded slab's picks), checked
in the stand-in's log; `test_the_stand_in_refuses_what_binary_ng_refuses` replays queue168's failure and the fix. And
`tt/tests/test_ttnn_real.py` (RP2a-1's guard) checks every `ttnn.X.Y` that `ple.py` uses, and every name the PLE stand-in offers,
against the real ttnn (imported in a child process, no device).

**The second device run** (queue173, 2026-12-05, `probes/p1/ple1/ple.json`; ple-onepass4; reversed): no throw, no hang, the replay
passed, ours ran twice bit-equal, and ours took 3.84 / 4.20 ms against the demo's 36.2 / 37.4 ms (full / padded form): -32 ms a slab.
Two findings stopped it.
- **The demo is not the reference** (the demo's own prefill output against the oracle: delta rel 0.33-0.77, PCC 0.88-0.94, at every
  slab, P 0 included). Why, read in the code (the next run checks it: `oracle_is_demo` below): the demo's rows path hands each PLE norm
  its `[1, 1, 4, 640]` gamma (1 + w per branch) as the weight of `rms_norm_post_all_gather` (demo ttnn/ple.py:1336-1361), which
  multiplies by the gamma tile's row 0 broadcast down the rows (rmsnorm_post_allgather.cpp:118-133, `BroadcastDim::Row`; its reader
  fetches the gamma's first tile row, reader_unary_interleaved_ln_rm_gb_post_allgather.cpp:143-161). On the token-major
  `[1, rows, 4, 640]` rows a tile holds one token's 4 branches, so all four branches are scaled by branch 0's gamma. The checkpoint's
  per-branch gammas differ from branch 0's by 12-19 % (norm_key, norm_query) and 7-21 % (norm_conv). A consequence: the conv input is
  the same in every branch (the RMS norm takes out each branch's gate scale), only the taps differ. The demo's own decode-time PLE has
  the same deviation: its 1-row path (`_distributed_group_norm`, ple.py:989-1016) hands the same weights to the same op on the
  token-major `[1, 1, 4, 640]` row, and its 32- / 128-row verify and MTP rows go through `_distributed_group_norm_rows`. We do not
  serve the demo's decode; anyone using it gets the deviation there too.
  **Ours implements the reference** (per-branch gammas; `tt/slab/ple.py` `GAMMA = "reference"`; the lead's decision under the owner's
  standing rule that numerics may change when the evals pass). The reason is consistency: the resident decode already applies them per
  branch (`tt/resident/fn_hc.py:314-315` loads nk / nq / nc as `[4, 2560]`, `:328` and `:334` apply `1 + nk`, `1 + nq`, `1 + nc` per
  branch; the resident kernels are checked bit-exact against that spec), so with the demo's prefill the prompt's layer-1 PLE and the
  generated tokens' PLE disagree, and so does the conv history the prefill hands to the decode. With ours the prefill, the decode and
  the CPU reference agree. The prompt state changes: the serving round's records, Ref A' and G7 carry it, as for any numerics change.
  "demo" stays as an option for slab_check's control only. The check: the demo's own prefill output against
  `oracle(gamma="demo")` (`oracle_is_demo`, confirming the reading of the demo), ours against `oracle(gamma="reference")` (the
  broken-kernel bound; its rel reported, expected near the rounding floor), ours run with the demo's gamma against
  `oracle(gamma="demo")` (the control: the rest of ours right on the demo's own semantics), ours against the demo (reported; they differ
  by the gamma's effect); the history rows by position against the reference oracle.
- **Ours broke on every slab after the first** (the far slab of the 32K prompt: delta not finite, history rel 4-6, rows not at their
  positions; P 0 right). The one thing in ours that depended on what ran before: its branch-major gammas and taps were made once and
  kept for the module (`_BM`). In slab_check that first
  pass ran after the engine's trace captures, so the kept tensors sat where those traces' own intermediates had been, and the next
  request's replays wrote over them. Now they are made in every pass and freed at its end (10 small programs a pass, never a weight's
  own buffer, `_free_own`); nothing of ours outlives a pass.
- The check itself: verdict_ple needs all three within PCC >= 0.999, rel <= 0.05 on the delta and the history (the demo against its
  oracle: else the oracle does not compute what the demo does and no comparison with it means anything; ours; the control), and the
  history rows. The inputs' sanity (finite, largest magnitude) is in the report.

**The third device run** (queue176, 2026-12-05, `probes/p1/ple1/run.out`; ple-onepass6; reversed; a hang, the chips reset). P 0
passed everything, both forms: oracle_is_demo; ours against the reference oracle delta PCC 0.99998, rel 0.0068 (full) / 0.0057
(padded); the control against the demo's oracle rel 0.0059 / 0.0056; the history rows at their positions; the repeat bit-equal; ours
against the demo rel 0.52 / 0.41 on the delta (the gammas); ours 3.72 / 4.07 ms against the demo's 30.7 / 32.0 ms. Then our first
run on the far slab hung. The inspector's dump (the run's `metal-logs/generated/inspector`, read offline) shows the host enqueued the
whole pass, the same 67 programs as P 0's first run, and waited on its output.
- **The cause** (the same mechanism as the second run's broken slabs): ours' gamma reshape (`[1, 1, 4, 640]` fp32 to `[1, 4, 1,
  640]`, a tiled reshape) has a cached program that owns a device tensor: the page-mapping table it uploads to DRAM when the program
  is first built and reuses on every cache hit (ttnn `reshape_tiled_program_factory.hpp:14-17`, `.cpp:300-320`). In slab_check that
  program was first built in P 0's first run, after the engine's trace captures, so the table could lie where a capture's
  intermediates had been. The far request's slab replays wrote over it, and the next reshape read a corrupt table. v4 had made these
  tensors once (wrong data, no hang); v6 runs the reshape every pass.
- **Serving does not have it:** there our pass runs in the demo's warm passes, which all come before its captures
  (`tools/qwen38_chat_session.py:3035-3046`, captures from `:3193`), so every program of ours and the memory it owns (that table, an
  all-gather's semaphores, `all_gather_unicast_factory.cpp:640-645`) exist before any capture; a later program-cache miss is refused.
- **The fix is in the check:** `tt/slab/ple_tap.py` WARM runs a callable once per slab form, at the form's first call (an eager warm
  pass, never under a trace capture: `ttnn.is_trace_capture_active`), right after the demo's pass with its pad still engaged.
  slab_check's (`warm_ours_ple`) runs our pass with both gammas on copies there and frees what it made, so the check builds ours where
  serving does. slab_check runs ours on a form only if it was warmed (`warmed` in the report; verdict_contract needs both forms).
  Our GR and QSA kernels are generic_op programs, which own no device memory.

## 5. The chunk forms (`--prefill-ple every`, 2026-12-05)

**Why.** With the one pass on the slabs, only the 32- and 128-row chunks (the prefill's chunks and padded tail) still run the demo's
chunk pass, `ple.inject_rows`. Its gate (demo ttnn/ple.py:1417-1420) keeps key, query and their product in L1 interleaved, all three
alive at once, as token-major `[1, rows, 4, 2560]` fp32 tensors whose branch dim pads to a tile. At 128 rows that is 3 x 41.9 MB, about
1.1 MB per L1 bank over 110 banks; at 32 rows about 0.29 MB. decode2 measured that this 128-row multiply sets resident-mtp's persistent-L1
edge (about 21.8 KB). The MoE balance's decode buffers want that edge wider.

**What.**
- **The demo patch** `tt/patches/p1-slab-ple/0002`: `QWEN38_SLAB_PLE_CHUNK=module:function` sends the PLE layer's 32- and 128-row chunk
  injection (demo ttnn/layer.py forward_chunk_generic) to the function in place of `ple.inject_rows`. The function consumes the
  residual rows, returns residual + delta and writes `rows_state.normalized`, as inject_rows does. The chunk's own history commit follows
  unchanged: `commit_rows` with the selectors at 32 rows (the padded tail's committed count), `commit_rows_full` at 128. Slabs keep their
  path.
- **The function** is `slab.ple:inject_chunk`: the slab's one pass (`_one_pass`, branch-major, every intermediate in DRAM), then its
  normalized rows permuted to token-major and copied into `rows_state.normalized`. The history is left alone. The gammas are the
  reference's (GAMMA), as on the slabs, so a prompt's slab and chunk rows now agree (the demo's chunk pass gives every branch branch 0's
  gamma, §1).
- **The switch:** the engine's `--prefill-ple every` sets both variables (it needs the patch's 0002 in the demo tree; `slab` refuses an
  environment that names a chunk function). INFO adds `prefill_ple_chunks`. `make_run_config --prefill-ple every` names its records
  `-everyple`. It moves bits on the chunk forms, so it goes into a records round. make_run_config's default takes every before slab once
  every's own records exist (with `--gr-partials allreduce`, the records round of 2026-12-05).
- **Serving builds it where the demo builds its own:** the demo's warm passes run each chunk form before any capture
  (warm_long_chunk, warm_chunk_body), so every program of ours exists before the captures (incident 2026-12-05's rule).

**The check:** `slab_check.py ple --ple-chunks`. After the requests (no slab trace replays after it), it takes the last full slab's
tapped inputs and runs the first 128 and the first 32 rows on fresh rows states of those sizes, with the slab's incoming history copied
in:
- the demo's chunk pass (inject_rows);
- ours twice (`repeat_equal`);
- the control (ours with the demo's gamma).
Per chip, the output's delta and `rows_state.normalized` are compared against the float64 oracle (`ple_stats.compare_chunk` /
`verdict_chunk`: oracle_is_demo, kernel, control, at the slab check's bounds; rounding reported). Both passes are timed per form
(`verdict_ple_chunks`). The commit is the demo's own code reading the conv input rows, so the rows' check covers the history it writes.
After the change lands, decode2 re-measures the L1 edge.

**A tap reads the demo's pass, never ours (queue197).** The serving config now turns the PLE one pass on (`--prefill-ple slab`), so
slab_check ple's tap, which wraps the demo's `_inject_ple_slab`, wrapped the method that hands the slab to our hook: its "demo" was ours
(3.706 against 3.706 ms; 0.0069 from the reference oracle, 0.516 from the demo's), and oracle_is_demo failed by construction. Every
engine mode of slab_check now puts its own component back on the demo's path before the engine starts (`slab_check.tap_engine`: moe and
moe-cs `--prefill-moe demo` and the packed layout, qsa `--prefill-qsa demo`, gr `--prefill-gr demo`, ple `--prefill-ple demo`, and
none of that component's drop-in variables); the other drop-ins stay as served. `test_no_tap_wraps_our_own_drop_in` runs each mode's
environment through `engine_main.demo_environment` on the serving switches (the PLE on slab and on every).
The chunk forms passed every verdict in that run: 128 rows ours 0.569 ms against the demo's 1.907, 32 rows 0.389 against 0.729.
