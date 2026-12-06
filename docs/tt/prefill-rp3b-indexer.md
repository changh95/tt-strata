# P1 prefill RP3b: the slab's QSA block selection by query rows (2026-12-05)

Part of the prefill redesign (`docs/tt/prefill-redesign-plan.md`, RP3: "indexer by query rows across chips"). Step (a) is ttnn ops
only and is meant to be bit-equal to the demo, so it can serve with today's records. Step (b) replaces the layout glue with two small
kernels.

## 1. What the demo does per slab

Demo `ttnn/qsa.py`, the slab path of `forward_chunk_generic` (:6228) -> `_sparse_indices_slab` (:5719-5817). Per-op times from the
RP0 d1s profile on the line fabric (`strata-data/probes/p1/d1s-dev-32k/prefill-ops/dev0-trace{18,21}.csv`, layer 7; every backbone
layer and the MTP layer the same: 222 ops, 5.95 ms at P 0 and at P 30,208):

| Step | Ops a layer | ms a layer | Bytes a chip |
| --- | --- | --- | --- |
| Index query: one index head a chip (qsa.py:81-82) for all 2048 rows; keys: the replicated compressed cache cut to the bucket (8192 blocks up to 32K tokens, :176-224, `_indexer_keys_of` :235) | 1 slice | 0.006 | 2.1 MB copied |
| Per 512-row block (4 a slab): 16 x (q tile slice, `indexer_score_dsa` Sq 32 Hi 1, score slice), concat, reshape to 2 KB pages | 4 x 35 | 1.67 | keys read 64 x 2.1 MB |
| all_gather of the head's partial score rows (:5701) | 4 | 2.31 (0.577 each) | 8.4 MB out, 25 MB in, each |
| Fused merge (`fused/qsa_block` score_merge_rows: the 4 heads in device order, moreh's 16-bit-dest add_tiles, then the mask by the SFPU's NearestEven add) | 4 | 0.52 | 50 MB each |
| `topk_large_indices` [512, 8192], k 512 | 4 | 0.41 | 8.4 MB each |
| Expansion of all 2048 rows on every chip: concat, shift, repeat_interleave (0.47), add, concat, and, or | 9 | 1.03 | about 200 MB |
| **Total** | **222** | **5.95** | **~800 MB DRAM, 100 MB received** |

Times 13 layers (12 + MTP): 77.4 ms a 2048-row slab. The profile ran on the line; serving runs the ring since 2026-12-05 (c4b3820b),
where prefill-sized all_gathers took 0.525x (`docs/tt/evidence/p1-fabric-ring-2026-12-04.json`, phase2a): about 4.85 ms a layer, 63 ms a
slab (an estimate; step (a) times the demo's selection and its stages on the ring).

## 2. The design (`tt/slab/indexer.py`)

Chip c takes the rows of score block c (block c mod nb for a slab of nb = rows / 512 blocks: the 1024- and 512-row slabs repeat
blocks, so every top-k call keeps the demo's [512, blocks] shape) with all four heads:

1. `all_gather` of the index query ([1, 1, rows, 128] a chip -> [1, 4, rows, 128]); `mesh_partition` gives chip c its rows.
2. Each head's scores with the demo's op and arguments (Hi 1, the 128^-0.5 gate, chunk_start = the scored blocks): `q512` one call of
   512 rows a head, or `q32` the demo's 16 calls of 32 rows.
3. The demo's merge program on the four heads' rows laid out as its gathered pages (head h where device h's rows land), with the mask
   from the demo's `slab_block_mask` on chip c's rows of the complete-block column.
4. `topk_large_indices` on [512, blocks].
5. `chip` (default): the demo's expansion on chip c's 512 rows, then one `all_gather` of the [512, 2080] index rows. `all`: gather the
   [512, 512] block ids, then the demo's expansion on every row.

The hook: `QWEN38_SLAB_INDEXER=module:function` (tt/patches/p1-slab-indexer) at `_sparse_indices_slab`; the demo's body moves unchanged
into `_sparse_indices_slab_demo`. The engine's `--prefill-indexer slab` sets it (`slab.indexer:sparse_indices`, form `indexer.FORM`);
`make_run_config --prefill-indexer slab` writes it and keeps the records of the rest of the combination; after the serving round (§9) it
is the default wherever the tree has the hook and slabs are on.
Moving the body broke one demo test: `test_qsa_slab_selection_never_frees_its_block_ids_before_use`
(`tests/test_ttnn_prefill_slab_no_device.py`, all 6 parametrizations; found by prefill2 on `777d56de66d`), whose fake owner calls
`_sparse_indices_slab` without the new method. The patch's 0003 (test only) binds `_sparse_indices_slab_demo` on the fake and unsets
the variable. With 0001-0003 the demo's whole no-device suite (`tests/*_no_device.py`, a copied package) passes as it did at
`d98dbd5621d`, before 0001, and at the worktree's `405006abed1` + 0003 (1,557 passed, 105 skipped). One test fails at every point, so
before our patches: `test_embedding_device_token_no_device.py::test_embedding_output_shape_rule_matches_the_cpp_wrapper` (the demo's
own; recorded here only).

## 3. Numerics: the demo's index rows bit for bit

- Per-head scores: the same op on the same bytes (the gather moves the query; the keys and the gate are replicated), so chip c gets the
  bytes chip h made. `q512` changes the op's work split (Sq 512): the tap checks it; `q32` is the demo's own call form.
- The merge: the demo's program, the same four values in the same order; the mask: the demo's function on the same column rows.
- The top-k: the same op on the same bytes and shape, so the same rows, ties included. The shape matters: with 256 or 128 rows a call
  halves leftover rows across core pairs (`topk_large_indices_program_factory.hpp:71-74`), a different tie order is possible.
- The expansion: integer ops; `tt/slab/indexer_stats.py` models the demo's chain and the closed form step (b)'s kernel computes; they
  agree at every position of a 262,144-token context (`tt/tests/test_slab_indexer.py`) and with the demo's own host form
  (`emulate_sparse_row`, `tt/tests/test_ttnn_real.py`).
- So the prompt state does not change and today's records must replay unchanged. The slab QSA kernel reads a row's ids as a set; the
  gate is the stronger bit-equality.
- `h4` (one call with Hi 4: the op sums the heads in its 16-bit DEST) is not the demo's arithmetic. The tap reports its selection
  against the demo's and the float64 oracle: data for a later, records-changing step.

## 4. Programs that own device memory, and where they are built

| Program | Owns | Built |
| --- | --- | --- |
| `all_gather` (the query, the index rows or ids) | global semaphores in L1_SMALL (`all_gather_unicast_factory.cpp:640-643`, `ccl_common.cpp:160-163`) | the engine's eager warm passes: the demo calls the hook for every slab form and bucket before its captures |
| `mesh_partition` | none in this pin (a per-device slice, `mesh_partition_program_factory.cpp:13-32`) | the same warm passes |
| The gate tensors [1, 1, 512, 1] and [1, 1, 512, 4] (BF16, 32 KB) | their buffers (`ttnn.from_torch`, kept for the process) | the first eager call; under a capture `indexer.gate` refuses (`GateUnderCapture`) |
| Everything else (slice, concat, reshape, score, merge, top-k, the integer ops) | no memory of their own | the warm passes |

The check tool follows the same rule: `tt/slab/indexer_tap.py` runs, at the tapped layer's first eager 2048-row call, every call
slab_check repeats or times after a request (WARM), in the tapped bucket, so they are all built before the captures; slab_check runs
them later with program-cache misses forbidden and reads the tap with `to_torch` only.

## 5. Step (a) on the device (`slab_check.py indexer`, `probes/p1/rp3b/rp3b-a.sh`)

- The engine with the serving config and the tap (`QWEN38_SLAB_INDEXER=slab.indexer_tap:sparse_indices`, one layer: 3, 23, 47, mtp;
  bucket 8192); the `qsa` mode's two requests (the 2,560-token cut: its 2048-row slab at P 512; code-review-32000-r0: its last
  2048-row slab near 30K). The prefill stays the demo's; ours runs next to it on the same inputs in every warm pass and slab trace.
- Copies per tapped slab form (2048, 1024, 512): the demo's rows, ours per form, the index query; on 2048 also q512's masked scores and
  the chunk's inputs. About 170 MB a chip.
- verdict_contract (the stop): the 2048-row form read in both requests, every tap call warmed, no form first met in a capture, the
  startup replay passed, the demo's rows equal on the 4 chips and the index contract on the real rows, both gated forms ran.
- verdict_repeat (the stop): each gated form twice on the copies, equal.
- verdict_bitequal (the stop, the ship criterion): ours equal to the demo's rows on every chip, slab form and request; `serving_form` the
  first of q512, q32 that holds.
- Reported: per form the rows and sets that differ; the float64 oracle (exact sum_h relu(q_h . k), the exact top-512 per row with more
  than 512 complete blocks: overlap and score mass of the demo's set, and of h4's); the masked scores' ties at the 512th value; the demo
  mask's bit patterns (step (b)'s in-kernel mask writes the same); ms in traces: the demo's selection, each form, the demo's stages
  (scores, gather, merge, top-k on one block; the expansion), and a slab's (x 13).

## 6. Expected time (2048-row slab, 8192 blocks, from the measured rates)

| Step | Today (line, measured) | Step (a), q512 (estimate) | Step (b) (estimate) |
| --- | --- | --- | --- |
| Scores | 1.67 | 0.16-0.32 + 0.4 layout (slices, head concat, page reshape) | 0.16-0.32 |
| Collectives | 2.31 (ring ~1.2) | query 0.03-0.05 + rows 0.15-0.3 | query 0.03-0.05 + ids 0.05-0.08 |
| Mask | in the merge | 0.2 (4 ops on [512, 8192]) | in the merge |
| Merge + top-k | 0.93 | 0.13 + 0.10 | 0.11 + 0.10 |
| Expansion | 1.03 | 0.26 (512 rows) | 0.05-0.10 |
| **A layer / a slab (x 13)** | **5.95 / 77 (ring ~63)** | **~1.5-2 / 20-26** | **0.55-0.75 / 7-10** |

## 7. Step (b): the merge reads and the expansion as kernels (form `q512:kern`, `tt/slab/indexer.py` merge_rows / expand_rows)

- **The merge** (one generic_op a chip, on the whole grid, a (row, chunk of 1024 blocks) unit a step): our reader
  (`kernels/idx_merge_reader.cpp`) reads the four heads' score rows in place (q512's [512, blocks + 32] op outputs, uncut; q32's cut
  rows) into the CB pages in head order, and writes the chunk's mask itself from this chip's rows of the complete-block column (hidden
  0xFF7F; valid `MASK_VALID_BITS`, which must be the demo mask's own bits: step (a)'s `mask_bits` read 0x0000, +0.0, queue205); the
  compute is the demo's
  `score_merge_compute.cpp` by its path, configured as the demo's `score_merge_rows` configures it (HiFi4, 16-bit DEST, approx off), so
  the arithmetic is the demo's; our writer (`kernels/idx_merge_writer.cpp`) writes the rows. Gone against step (a): the four score cuts,
  the head concat, the page reshape and the mask's four ops.
- **The expansion** (`kernels/idx_expand.cpp`, data movement only, both RISCs of every core on their own row ranges): the gathered
  [>= rows, 512] block ids (one all_gather of 1 MB a chip; a two-block slab reads the first 1024 of [b0, b1, b0, b1]) and P from the
  slab's `kv_block_start` give the [rows, 2080] rows by `indexer_stats.closed_form`. Gone against step (a): the per-chip chain, the two
  keep / fill partitions, the offset and sentinel slices and the 12.8 MB gather of expanded rows.
- **Checks:** the kernels compile on the host and run against the closed form at the context's start, across the 512-block turn and at
  its end, and against the demo's mask, for both score widths (`tt/tests/test_slab_indexer_kernels.py`, AddressSanitizer and guard
  pages); the descriptors are built with the real classes on the demo's helper module (`tt/tests/test_ttnn_real.py`); the kernels
  compile and link offline with the device toolchain (`tt/resident/kernel_size.build`). On the device: `probes/p1/rp3b/rp3b-b.sh`,
  the tap with every form, q512:kern bit-equal to the demo's rows and repeating, and its time against the demo's and step (a)'s.
- **Serving** (`probes/p1/rp3b/rp3b-kern-serve.sh`, after rp3b-b.sh passed): the hook serves `FORM = "q512:kern"`;
  `STRATA_INDEXER_FORM` (a run-config's env) picks another of the forms checked bit-equal (`SERVING_FORMS`: q512, q32, q512:kern,
  q32:kern) for the round's base or as a fallback, anything else is refused. The round: the serving config with
  `STRATA_INDEXER_FORM=q512` (step (a)'s form, the base) against the serving config as it is (kern); the smoke on kern (13/13 records,
  INFO prefill_indexer_form=q512:kern), the speed prompts' tokens identical, the 32K prompt faster, the decode the same work, the
  resident's L1 report identical. The same records (bit-equal).

## 8. What carries to DeepSeek V4.1-Flash

The structure: rows by chip, all index heads local, one gather of the top-512 lists (rows x 512 x 4 B) instead of score rows
(rows x blocks x 2 B; at 1M context score rows are out of reach). The pinned tree's DeepSeek-V4 indexer gathers top-k ids the same way
(`models/demos/deepseek_v3_d_p/tt/mla/indexer.py:525-549`). `indexer_score_dsa` is the DSA op (per-token, per-head gates [B, 1, Sq, Hi]);
there all heads go in one call. `mesh_partition`, the top-k's `valid_length_tensor` and an in-kernel causal mask carry as they are.
Not carried: the 4-head merge order (bit-equality with this demo), the 4-token expansion (V4.1 selects compressed rows), and the index
query gather (64 heads: 16 KB a row; there it is produced row-split).

## 9. The serving round (`probes/p1/rp3b/rp3b-serve.sh`, after step (a) passed)

Bit-equal, so no records of its own: the serving config's records must replay with the switch on.
1. The form: the one bit-equal on every tapped layer in step (a) (q512 first, else q32) must be `tt/slab/indexer.py` FORM.
2. The run-config: make_run_config's default with `--prefill-indexer demo` must equal today's serving config (args and env); the new
   one is the same plus `--prefill-indexer slab` and nothing else (the records and the replay gate unchanged: required).
3. ix-smoke (below 53 C): engine_smoke start, bitexact, stop, quit on it: READY with the records replayed (one record is a 2,228-token
   prompt: slabs), INFO prefill_indexer=slab.indexer:sparse_indices with calls > 0, forms 512/1024/2048, the form, no fallbacks.
4. ix-base, ix-speed (below 50 C, back to back on the same build): engine_speed on today's config, then on the new one (1K / 4K / 32K,
   two runs each, 256 tokens).
5. The gate: every speed prompt's 256 tokens identical on both (the prompt state did not move); the 32K prompt faster on both runs
   (min new > max old); the decode the same work (identical tokens and drafts), so its mean ms per token over the six runs may not
   exceed today's by more than today's own run-to-run spread (records-round2.sh's rule; two runs of one config spread about 3.8%), and
   the resident's L1 report is identical. 1K and 4K prompt tok/s are reported. On a pass the make_run_config default flips (this diff)
   and the serving config is written again from it.

## 10. The block ids to our QSA kernel (`--prefill-indexer blocks`, `sparse_blocks`, demo patch 0002)
With our QSA kernel serving (`--prefill-qsa slab`) the expansion is not needed: `sparse_blocks` runs FORM's selection, gathers the
chips' top-k block ids as kern does and returns them in the demo's compact form (`SlabSparseBlocks`, tt/patches/p1-slab-indexer 0002:
the ids, the slab's kv_block_start, the rows), which the demo checks, passes to tt/slab/qsa.py unchanged and releases after the
attention; the QSA kernel marks each row from its block ids (the same union as from the expanded row, bit for bit). Wherever our QSA
kernel is not the demo's QSA hook, sparse_blocks returns the index rows as sparse_indices does; the engine refuses the switch without
--prefill-qsa slab or without 0002. The design, the checks and the device steps are in docs/tt/prefill-rp3-qsa.md §8. The taps' checks
above stay on index rows: slab_check's `indexer` and `qsa` taps run the demo's or `slab` selection.
