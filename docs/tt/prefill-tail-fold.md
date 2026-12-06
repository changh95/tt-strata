# The prefill plan's measured costs and the tail fold (design, 2026-12-06)

Two plan levers in one records round (the lead, 2026-12-06), with prefill3's QSA option 2 when it is ready: both move rows between forms
whose kernels differ, so the prompt state moves and the records are made again.

## 1. Where the time goes (queue210, `probes/p1/costrun/cost-run.log`; the 32-row chunk in queue202's device profile)

- **Replay costs on the serving config** (blocking, ms): 2048 slab 383 at P 0 rising to 432 near 27K; 1024: 256 at P 0, 307 at 28.7K;
  512: 189-192 low, 232 at 29.7K; the 128-row chunk 149; the 32-row chunk 57-69 at every position.
- **The demo's cost table** (`qwen38_prefill_driver.py:104` PREFILL_COSTS_S: 2048 0.95, 1024 0.51, 512 0.30, 128 0.155, 32 0.068) is an
  older engine's: today's small forms cost relatively more (the MoE reads every used expert's weights once per call, whatever the rows).
- **The 32-row tail chunk** costs 65.5 ms whatever it carries (7 or 31 rows): 5,547 ops over 49 layers (a 2048 slab: 8,976).
  moe.compute 16.0 (the demo's moe_compute, 332 µs a layer: the used experts' weights, DRAM-bound), hc 13.8 (2,016 ops), gdn 13.4
  (1,368 ops; already the demo's fused gdn_pre_rows / post_rows), the rest 22. None of our slab drop-ins runs on it. Every prompt whose
  prefilled rows are not a multiple of 32 pays it: at 1K it is 66 of 322 ms of replays, at 4K 66 of 843.

## 2. Lever 1: the measured cost table (`--prefill-costs measured`)

- `prefill_plan` (`qwen38_prefill_driver.py:117-193`) already takes `costs=`; the driver passes none (:581-587).
- The table: the replays that start below 4,096 (2048 0.384, 1024 0.256, 512 0.190, 128 0.149, 32 0.066). A prompt's remainder sits
  at its end, which for short prompts is a low position; the all-positions table (2048 0.410) changes the plan at fewer lengths
  (323 against 371 of 1,030) and gains less (18.6 against 24.6 ms a request on average).
- Gain with the low table (the demo's own prefill_plan over 64..33K tokens in steps of 32): the plan changes at 371 of 1,030 lengths,
  mean -24.6 ms a request, max -195; 200 tokens -91, 1,600 -128, 1K and 4K unchanged, 32K -65.
- Records: the plan changes for 4 of the 13 serving records (chat 177, summary 221, math 99, document 2,228 tokens).

## 3. Lever 2: the tail folded into the padded slab (`--prefill-tail fold`)

A padded slab costs its form's replay whatever it accepts (`ttnn/slab_pad.py:1-25`), and it accepts at most rows - 32
(`qwen38_prefill_driver.py:176`), so it always has room for a tail of at most 31 rows. With the fold, every plan with a padded slab
drops its 32-row tail chunk: about -66 ms a request (1K: 322 -> 256 ms of replays, TTFT about 0.43 -> 0.37 s, +18%; 4K about
0.98 -> 0.92 s, +7%; 32K +1%). With the measured table nearly every plan past 512 rows ends in a padded slab.

Why the demo keeps the accept 32-aligned (`ttnn/slab_pad.py:7-10`): "the last r - accepted (< 32) rows of the prompt run through the
padded 32-row tail chunk, which owns the open QSA block and the hand-off's kept rows as it does today". What the slab must take over:

| Piece | Today | With the fold |
| --- | --- | --- |
| The plan | the tail is a 32-row chunk after everything (`qwen38_prefill_driver.py:186-193`); a padded slab commits `committed * 32` rows (:173-190) | a padded slab absorbs the tail: its candidates cost `best[units - committed] + costs[rows]`, the plan without one adds the tail chunk's cost; accepted = committed * 32 + tail |
| The accept check | `require_slab_accept`: a multiple of 32 in [32, rows) (`ttnn/slab_pad.py:58-70`); `write_slab_accept` (`ttnn/model.py:2725-2732`) | any count in [33, rows) with the switch |
| GDN | `mask_fp32` (rows < accepted) and the 0/1 `gdn_history_select` of rows accepted - 3 .. accepted - 1 (`ttnn/slab_pad.py:80-91`), the commit's select (`ttnn/gdn.py:3233-3241`) | already per row: nothing to change |
| GDN conv history, PLE history | shared with the layer's 32-row chunk state (`ttnn/layer.py:1259-1272`, `base=`), so the hand-off reads the slab's commit | unchanged |
| PLE history (ours: `tt/slab/ple.py:151-189`) | the 128-row block holding row accepted - 1 (`ple_block_pick`) and one of four 32-aligned ends in it (`ple_offset_pick`, `ttnn/slab_pad.py:48, 92-93`; the demo's `_commit_ple_padded_history`, `ttnn/layer.py:1440-1468`) | one exact 0/1 select [32, rows] of normalized rows accepted - 9 .. accepted - 1 (host-written per accept, as the GDN select), then the permute to token-major; accepted >= 33 keeps all nine inside the slab. Needs our PLE (--prefill-ple slab or every): the fold refuses the demo's PLE |
| QSA open block | each form's chunk state keeps its own `[v|k]` and raw index keys (`ttnn/qsa.py:2558-2569`, written whole by every chunk: `_write_compressed_index_chunk` :5564, `_write_packed_kv_chunk` :6019); the hand-off reads the 32-row state's (`handoff_chunk_state` :6312-6346, "a prompt ending inside a block always ends in a 32-row chunk"; its ring select `chunk_handoff_ring_select_rows` :1790), and so does the resident (`tt/engine/engine_resident.py:180-181`, `rows[L].attention.kept_raw` of `chain.chunk_state`) | after a padded slab, per QSA layer: the open 32-row block of the slab's kept `[v|k]` and raw keys copied into the 32-row chunk state's by one exact 0/1 select matmul each (host-written per accept: rows (accepted & ~31) .. +31 of the slab). Every reader (the demo's hand-off, its traced form, the resident's `_demo_host`) stays as it is |
| The open block's compressed rows | rows past the prompt are never gathered, and the open block's compressed row is rewritten from the ring before it is scored (`ttnn/qsa.py:6319-6322`) | unchanged; the rows below accepted are row-causal (`ttnn/slab_pad.py:22-24`) |
| MTP | the slab pass (`ttnn/mtp_v2.py:2918-2926`, QWEN38_MTP_SLAB_PASS) has its own chunk state; the 32-row extension (:2929-2945) owns the hand-off; the resident reads its kept raw keys (`tt/engine/engine_resident.py:202-208`) | the same open-block copy from the slab pass's state into the 32-row extension's; the tokens ahead are already padded per row (`qwen38_prefill_driver.py:718-740`) |
| The indexer (prefill3's) | selects for the slab's rows from complete blocks | unchanged (prefill3, 2026-12-06, below) |
| The position | the driver writes P + accepted after a padded replay (:760-763) | unchanged (any count) |

**Where the copies run.** The open-block select inputs and the PLE select are host-written per accept with the padded slab's own inputs:
`Qwen38TTNNSlabPad.write` (`ttnn/slab_pad.py:158-176`) gains a list of extra images (name, host function of (rows, accepted), device
tensor), so our code registers its selects and the driver's one `write_slab_accept` writes them all. The QSA and MTP copies are one
model method (`hand_over_open_block`) the driver calls right after a padded replay when the fold is on: 2 x (12 + 1) small matmuls
with `optional_output_tensor` (no allocation), warmed in the warm passes (no program built after the captures, incident 2026-12-05).

**The indexer and the open block** (prefill3, 2026-12-06). tt/slab/indexer.py is the demo's selection, bit-equal (queue205), so its
mask is the demo's: a row at position p scores every 4-token block but hides each block j >= (p + 1) >> 2 (`slab_block_mask` from
`chunk.complete_blocks_col`; the kernel form writes the same from the same column, `kernels/idx_merge_reader.cpp`). A row selects only
blocks whose four tokens are all at or before p; its own incomplete 4-token block never comes from the compressed cache (the expansion
adds the raw tokens 4 complete .. p directly, `indexer_stats.closed_form`). So no committed row selects a compressed row that holds a
position past it: neither the open block's rows nor the padding's. Nothing depends on the accepted count (it runs over the form's rows,
each by its own position; the padding rows get selections nobody reads). The slab QSA kernel (slab.qsa) marks each row's own ids and
has no such assumption. One shared caveat: hidden blocks are still scored and then pushed down by adding the mask value, so a
non-finite compressed row past p would stay NaN through the add; that needs NaN in the padding's keys, which the fold does not make.
**The condition:** a slab's start stays 32-aligned (step (b)'s expansion kernel and option 1's block select read `chunk.kv_block_start`
as the slab's start P with row j at P + j; the demo sets it to position & ~31, `ttnn/qsa.py:1604`). The fold changes only the padded
slab's committed count, and the padded slab runs last, so no slab starts past it.

## 4. Switches, records, checks

- `--prefill-costs demo|measured` (QWEN38_PREFILL_COSTS: the table as `rows=s,...`) and `--prefill-tail chunk|fold` (QWEN38_SLAB_TAIL),
  both off by default; INFO names them. A demo patch `tt/patches/p1-prefill-tail` (the planner's costs and fold, the accept check, the
  pad's extra images, `hand_over_open_block` and the driver's call); our PLE select and the engine / make_run_config switches.
  make_run_config's records add `-costs` and `-tail` (the round's records name the switches they carry).
- Exactness: the rows below the old tail are computed as today (the same slab, the same rows); the tail rows move from the chunk
  form's ops to the slab form's (our slab MoE, GR, QSA, PLE against the demo's moe_compute, hc, ...), so they are not bit-equal to
  today's. The hand-over copies are exact (0/1 selects, fp32 accumulation).
- CPU: the planner's plans (both levers, every length, the fold's accepted counts), the selects' host images, the switches.
- The step-2 gate (the lead, 2026-12-06): the chunk path's tail rows run the demo's chunk-form ops (moe_compute, its hc, sparse_sdpa;
  the PLE on chunks is ours already), which are row-wise, so a row's error does not depend on how many rows the call carries.
  slab_check's moe, gr, qsa and ple modes, run on a prompt whose padded slab ends mid-block with the fold on, split the tail rows
  [committed x 32, accepted) out of each report; each block passes when ours <= the demo's against the float64 oracle on those rows.
- GDN is not row-wise: its chunked recurrence is sequential, and the tail rows' state comes from a separate 32-row chunk on one path
  and from inside the slab on the other. It is the demo's GDN on both (no drop-in error), but the numerics can differ: the end-to-end
  logits and tokens cover it now, and **before the records round** a tail-rows GDN check against gdn's float64 oracle (`slab_check gdn`,
  gdn's step 1, when it lands) is added.
- Device, before the records round: (1) the hand-over: after a padded slab the 32-row state's kept rows equal the slab's open block
  word for word, every QSA layer and the MTP layer; (2) the fold against the chunk path on prompts with tails (lengths with each of the
  four 128-row offsets and a 1- and a 31-row tail): the first decode step's logits close (PCC) and the greedy tokens compared; (3) a
  speed A/B at 1K / 4K / 32K (TTFT -66 ms at 1K and 4K expected). Then the records round: records, Ref A', G7.
- Size: the demo patch about 1.5 days, ours about 1 day, the device checks 1-2 days; the records round in the lead's queue.
- As built: the demo patch `tt/patches/p1-prefill-tail/0001`; the engine's `--prefill-costs` / `--prefill-tail`
  (`apply_prefill_plan_env`), INFO `prefill_costs` / `prefill_tail`, make_run_config's `-costs` / `-tail` records; our PLE's
  `commit_by_select`; the checks: `tt/tools/tail_check.py` (step 1's hand-over word for word, the greedy tokens per prompt) and
  `slab_check {moe,gr,qsa,ple} --tail` (step 2: `tail_rows` from the plan, `verdict_tail`), run by `probes/p1/tail/tail-check.sh` with
  the speed table.
