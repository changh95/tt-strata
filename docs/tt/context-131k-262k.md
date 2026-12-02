# The demo at 131,072 and 262,144 tokens of allocated context (P1, 2026-12-03)

This note covers what changes when the engine runs with `--allocated-context` 131,072 or 262,144 instead of 32,768:
- DRAM;
- what costs more at every prompt length;
- estimated prefill and decode times;
- the lever that removes the dependence on the allocated context.

Sizes come from the code. Times are estimates scaled from the 32K device profile (`docs/tt/prefill-outlook.md`), to be checked
against the context tables. Demo code: `strata-deps/tt-metal-p1`, `models/demos/blackhole/qwen38_flash_next/`, worktree HEAD
`d43b1033903`.

## 1. Summary

- **DRAM:** not a limit on T2. The 262K build needs about 3.2 GiB more per device than the 32K build. The 32K build
  has about 12-13 GiB free after every capture.
- **Every prompt length gets slower, not only long prompts.** The QSA indexer scores every allocated compressed block
  at every position, in decode and in every prefill form. So do its mask, its score merge and its top-k. A 1K prompt
  on a 262K build pays for 65,536 blocks per QSA layer, where a 32K build pays for 8,192.
- **Estimates (MTP off, checkpoint weights, profile basis):**
  - A 2048-row slab costs about 0.85 s on a 32K build, about 1.1 s on 131K and about 1.4 s on 262K.
  - The 4K prompt goes from 1.94 s to about 2.5 s (131K build) and 3.1 s (262K build). The 32K prompt goes from about
    14 s to about 18 s and 23 s.
  - Decode costs an estimated 0.5-1 ms more per token at 131K and 1-2.5 ms more at 262K.
- **The lever** (`QWEN38_QSA_BLOCK_BUCKETS=1`, section 5): score only the blocks that can be valid, from per-bucket
  traces. It is Python-level, with no tt-metal change, and is expected to be bitwise. It gives back the 32K-build cost
  to every prompt of 32K tokens or less, and cuts the extra cost of long prompts by about a third.

## 2. Sizes and DRAM (per device)

| | 32,768 | 131,072 | 262,144 |
| --- | --- | --- | --- |
| Compressed blocks the indexer scores (C/4) | 8,192 | 32,768 | 65,536 |
| One QSA layer's state (KV `[C,512]` bf16 + compressed `[C/4+32,128]` + staging + ring) | 34.0 MiB | 136.0 MiB | 272.0 MiB |
| Context state the admission counts (12 QSA layers + RoPE tables, `ttnn/builder.py:170-202`) | 416.6 MiB | 1,664.6 MiB | 3,328.6 MiB |
| MTP QSA layer (not in that term) | 34 MiB | 136 MiB | 272 MiB |
| Mask bytes per slab: 2048 / 1024 / 512 rows (`ttnn/qsa.py:1114-1117`; 64 MiB cap at `:1107`) | 32 / 16 / 8 MiB | 128 / 64 / 32 | 256 / 128 / 64 |
| Masks shared across QSA layers for | all forms | 1024, 512 (2048 derives per layer) | 512 only |
| Score gather per 512-row score block (`[4, 512, C/4]` bf16) | 32 MiB | 128 MiB | 256 MiB |
| Compressed keys the indexer reads per decode token (12 layers) | 24 MiB | 96 MiB | 192 MiB |

- **Free DRAM at 32K:** 13,075 MiB per device when the 2048 slab was admitted (`prof-pf-p1-pad-32k/run.err`, the line from
  `qsa.py:1203`). `mtp_admission_live` logged 1,662,125,888 B per bank after captures, about 13.3 GB per device.
- **Free DRAM at 262K:** about 3.2 GiB less, so roughly 9-10 GB.
- **The admission check passes easily** (`ttnn/prefill_dense.py:292-330`): the prefill weights + the context state + 988.5 MiB
  working set (`:49-55`) + 512 MiB margin.
- **The builder comment is out of date for this build.** It says 262,144 "leaves only about 1 GB" (`ttnn/builder.py:109-110`);
  this T2 pack build has more.
- **One gap:** the context term leaves out the MTP layer.
- **First start per context is slow.** The engine keys the component and model-io caches by the context label
  (`tt/engine/engine_demo.py:56`, `c32768-...`). The first start at a new context rebuilds about 31 GB of caches (24 GB
  components + 7.3 GB model-io; 2.1 TB of disk free).

## 3. What scales with the allocated context

- **Indexer:** `indexer_score_dsa` scores the query tile against the whole compressed cache. `indexer_chunk_start` is the
  allocated block count (`qsa.py:3122`), so every resident block is causally visible, and the cache is passed whole:
  - decode: `qsa.py:4666-4711`;
  - the 32/128-row chunks: `:5462-5524`;
  - the slab: `:5574-5625`, with 16 calls per 512-row score block.
- **Merge:** the score row's all-gather and fused merge are `C/4` wide (`qsa.py:4693-4708`).
- **Top-k:** `topk_large_indices` runs over `C/4` values (`qsa.py:4719`).
- **Mask:** the decode mask is `[1, C/4]` from the position constants. The slab masks are `[512, C/4]` per score block
  (`qsa.py:1404-1424`). Past the 64 MiB cap they are built again in every QSA layer, 4 ops per block.
- **Not affected:**
  - `sparse_sdpa` reads only the 2,080 selected rows.
  - `topk_large_indices` and my c2 merge kernel use fixed-size chunks.
  - The GDN layers, MoE and dense linears do not depend on the context.

## 4. Estimated times

**Prefill per slab** (MTP off, checkpoint weights; on top of the 32K-build costs measured in `prefill-outlook.md`):

| | 32,768 build | 131,072 | 262,144 |
| --- | --- | --- | --- |
| Indexer path per QSA layer per 2048 slab (score, merge, mask add, top-k; ~5 ms at 32K, scaled by C/4) | ~60 ms per slab | ~240 ms | ~480 ms |
| Masks rebuilt per layer when past the cap (13 QSA layers, 4 blocks) | 0 | ~+60 ms (2048) | ~+125 ms (2048), ~+60 ms (1024) |
| 2048 slab, average | ~0.85 s | ~1.1 s | ~1.4 s |
| 1024 slab | ~0.51 s | ~0.60 s | ~0.78 s |
| 32-row tail chunk (68 ms at 32K) | 68 ms | ~+40 ms | ~+90 ms |

| Prompt (prefill seconds, profile basis) | 32,768 build | 131,072 | 262,144 |
| --- | --- | --- | --- |
| 1K (1024 padded slab + tail chunk) | 0.61 s (1,646 tok/s) | ~0.74 s | ~0.97 s |
| 4K (2048 + padded 2048 + tail) | 1.94 s (2,060) | ~2.5 s | ~3.1 s |
| 32K | 13.8-14.4 s (2,300) | ~18 s | ~23 s |
| 128K | - | ~70 s (~1,870 tok/s) | ~90 s |
| 256K | - | - | ~180 s (~1,460 tok/s) |

The speed table (pack, MTP 4, through the server) adds 10-20% on top, as measured at 32K (s7-pad against the profile).

**Decode:** in the 4K profile, IndexerScore was 12 calls of about 13 µs per token at 8,192 blocks; the profiler dropped
most other decode ops. Scaled, that is +0.5 ms per token at 131K and +1.1 ms at 262K. The top-k, mask and merge over
`C/4` were not measured. My estimate is +0.5-1 ms per token at 131K and +1-2.5 ms at 262K. That is about 5-15% at the
current 15-18 ms per token with MTP 4. MTP verify passes score the same width once per pass.

## 5. The lever: score only the blocks that can be valid (`QWEN38_QSA_BLOCK_BUCKETS=1`, off by default)

**Why buckets, and not a runtime length:**
- Every QSA program runs inside a trace, so the scored width must be fixed per trace.
- The indexer has a runtime `kv_len`, but it does not make the work smaller. The work split stays keyed on the tensor's
  own T (`indexer_score_work_split.hpp`; `WorkUnitSpan` in `indexer_score_common.hpp:95-120`). Cells past `kv_len` sit idle
  while each cell inside keeps its full band.
- The device-side chunk start (`chunk_start_idx_tensor`) exists only on the fused ring path
  (`indexer_score_device_operation.cpp:297-315`).
- So the lever captures one trace per **bucket** of scored blocks and picks the trace by position.

**Buckets:** `B = 8,192 × 2^k` blocks (32K tokens × 2^k) up to C/4:
- 262K build: 8,192 / 16,384 / 32,768 / 65,536;
- 131K build: 8,192 / 16,384 / 32,768;
- 32K build: one bucket, so the switch changes nothing.

**What a bucket-B program does:**
- It scores a copy of the compressed cache's first B + 32 rows: one `ttnn.slice` per QSA layer and chunk, taken after the
  chunk's own compressed rows are written and freed after scoring (at most 8 MiB, at B = 32,768).
  - The first version used a zero-copy `ttnn.experimental.view` at that size. It failed at engine start (2026-12-03, s11-qb-131k):
    from Python, every overload of the view goes through `infer_dims_for_reshape`, which refuses a smaller volume
    (`reshape_common.cpp:58`). The fake ttnn in the no-device tests now refuses it too.
- It sets `chunk_start_idx = B`, so query row 0 sees blocks `[0, B)`. The scores the window rows B..B+31 produce are cut
  off with the rest.
- It slices the scores to `[0, B)`. The merge, mask and top-k then run at width B, using the bucket's position and chunk
  constants: `arange` rows `[1, B]`, slab masks `[512, B]` (the 2048 slab's masks are shared across layers again up to
  16,384).
- The cache writes are unchanged; they still use the full cache.

**Which bucket each replay uses:** the smallest B with B ≥ the blocks its rows can reach.

| Replay | Needs |
| --- | --- |
| Decode at P | `(P + 1) // 4` |
| MTP verify of R rows | `(P + R) // 4` |
| Chunk or slab of R rows from P0 | `(P0 + R) // 4 + 1` |

**Numerics:**
- Each block's score is the same dot product, the merge the same per-column sum, the mask the same on the prefix.
- Blocks at or past the complete count are masked or unused in both forms.
- So the selected blocks are the same. I expect the output to be bitwise identical, unless `topk_large_indices` orders
  equal scores differently at another width.
- A device test compares the sparse indices of bucketed and full replays at the same P; it must be bitwise before the
  switch is used.

**Python-level only:**
- New QSA attribute `scored_blocks` (default the allocated count), replacing `allocated_compressed_blocks` on the scoring
  paths only (cache shapes and writes keep the allocated count).
- Per-bucket position and chunk constants.
- `model.qsa_block_bucket(B)` sets the QSA modules (backbone and MTP) and constants during warm passes and captures.
- Per-bucket trace ids, and the replay picks by position.
- The lanes paths refuse the switch.

**Stages:**
1. The prefill bodies (slab forms and their padded forms, 128-row and 32-row chunks, the MTP slab and chunk extensions
   inside them). This is the larger gain, and it stays useful once the resident decode replaces the demo's decode.
2. The decode TAIL traces (4 residues × buckets) and the MTP verify traces per bucket, with the decode loop and the pass
   loop picking by P.

**Costs:**
- The QSA-bearing traces multiply by the number of buckets (×4 at 262K, ×3 at 131K).
- Start time grows by the extra warm passes and captures, and trace DRAM grows. Both are to be measured.

**Expected gain:**

| Prompt | 131K build: now → bucketed | 262K build: now → bucketed |
| --- | --- | --- |
| 1K | ~0.74 → ~0.61 s | ~0.97 → ~0.61 s |
| 4K | ~2.5 → ~1.94 s | ~3.1 → ~1.94 s |
| 32K | ~18 → ~14 s | ~23 → ~14 s |
| 128K | ~70 → ~64 s | ~90 → ~70 s |
| 256K | - | ~180 → ~155 s |
| Decode at P ≤ 32K (stage 2) | 32K-build speed | 32K-build speed |

## 6. Checks

- **Context tables:**
  - Compare 1K and 4K on the 131K and 262K builds with the 32K build; the difference is the context cost of section 3.
  - The start-up log should say `prefill slab QSA block masks ... derived per layer` for the 2048 slab at 131K, and for
    2048 and 1024 at 262K.
  - Read `free_bytes_per_bank_after_captures` in `mtp_admission_live`.
- **The lever:**
  1. A device test: for P in {100, 2,047, 8,190, 40,000} on a 262K build, the bucketed and full sparse indices and QSA
     outputs must be bitwise equal.
  2. Start-up replay and greedy agreement with the switch on and off.
  3. The context tables again with the switch on.
