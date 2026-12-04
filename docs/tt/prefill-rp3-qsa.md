# P1 prefill RP3a: the slab's QSA attention (2026-12-04)

Part of the prefill redesign (`docs/tt/prefill-redesign-plan.md`, RP3). Order agreed with the lead (2026-12-04): RP3a (this, the
attention), then RP3b (the indexer), then RP2 into RP4, RP1's last 0.55 ms after that.

## 1. What it replaces

RP0 D1d (`strata-data/probes/p1/rp0-d1d-32k/`, the profiler per op, labelled by the demo call; P0 = the slab at position 0, trace 18;
near 30K = the slab at 30,208, trace 21; 12 backbone QSA layers, the MTP layer's QSA is in its own block):

| Block, ms a slab | P0 | near 30K | Its ops |
| --- | --- | --- | --- |
| qsa.attention | 89.0 | 135.7 | SparseSDPAOperation 80.7 / 127.4 (one a layer: 6.7 / 10.6 ms); Pad 4.0; concat, slice, untilize, tilize, sigmoid, mul 4.3 |
| qsa.indexer | 71.5 | 71.4 | AllGather 27.9 (4 a layer), IndexerScore 11.6 (64 a layer), the fused score merge 6.1, BinaryNg 5.2, TopkLargeIndices 4.9, Permute 4.6, Slice 4.1 (129 a layer), concat and reshape 6.9 |
| qsa.proj | 21.8 | 20.9 | matmul 7.5, reduce-scatter 6.2 / 5.3, all-gather 2.2 |
| qsa.cache_write | 1.4 | 1.4 | |

## 2. Why sparse_sdpa takes 6.7-10.6 ms a layer

- `ttnn.transformer.sparse_sdpa` is DeepSeek's MLA sparse attention (`ttnn/cpp/ttnn/operations/transformer/sdpa/sparse_sdpa.hpp`).
  The demo fits QSA into it (demo `ttnn/qsa.py:5951-6002`): the query row is [zeros(256) | Q(256)], padded from 6 to 32 heads; a cache
  row is [V(256) | K(256)]; v_dim 256; scale 256^-0.5; HiFi4, fp32 DEST.
- The op works per query token: it gathers that token's own list of K rows in 32-key chunks for all 32 (padded) heads
  (`device/sparse_sdpa_program_factory.cpp:20-51`). Each layer reads rows x valid keys x 1 KB: near 30K 2,048 x 2,051 = 4.3 GB in
  10.6 ms (about 405 GB/s); at P0 (causal) 2.15 GB in 6.7 ms (about 320 GB/s). It is bound by these per-row gathers. The head padding
  (5.3x) and the zero half (2x) cost compute, which is not the bound.
- The useful work near 30K: 6 local heads x 2,048 rows x about 2,048 keys x 256 x 4 = about 26 GFLOP a chip a layer.

## 3. The hook (tt/patches/p1-slab-qsa, `QWEN38_SLAB_QSA=module:function`, off by default)

- Where: `Qwen38TTNNQSA._sparse_value_attention_rows` (demo `ttnn/qsa.py`), only for a slab's rows (`is_slab_rows`: 256..2048) with no
  fused query and no verify qg shard: the slab path of `forward_chunk_generic` (`qsa.py:6170`), which the MTP layer's slab pass takes
  too (`mtp_v2.py:3282` -> `layer.py:1458`). The chunk, verify and lane forms keep the demo's op.
- It replaces the padded query, `sparse_sdpa`, the slice to 6 heads and the tilize; the demo's gate and head flatten follow.
- Inputs (DRAM interleaved): `query` [1, 6, rows, 256] BF16 TILE; `sparse_indices` [1, 1, rows, 2080] UINT32 row-major, replicated
  (absolute token ids: 512 top-k blocks x 4 tokens masked by the row's causal limit, then the row's incomplete block up to itself; a
  0xFFFFFFFF tail; `qsa.py:5693-5791`); `state.packed_kv_cache` [1, 1, allocated context, 512] BF16 row-major, 1 KB a token, this
  device's KV head (pair-grouped: devices 0, 1 hold kv0, 2, 3 kv1), this slab's rows written (`qsa.py:6168`).
- Output: [1, 6, rows, 256] BF16 TILE, a tensor of its own.

## 4. The kernel (RP3a (b)): flash attention over a query tile's union

- Unit: 32 query rows x the 6 local heads (one KV head): 64 tiles a 2048-row slab, snake-ordered over the cores (P0's work grows with
  the tile). Version 2 may split a large union over two cores and merge (m, l, O).
- Reader (reads only; the K/V gather over both NOCs on transaction ids, `kernels/moe_read.hpp`'s rule, docs/tt/prefill-rp1-slab-moe.md
  §17): the tile's 32 index rows into a word per 4-token block over the allocated context (bit r: row r picked the block; 128 KB at
  131K), so the union is the blocks with a nonzero word, streamed in order, and row r takes token u when its bit is set and u <= P + r
  (the lists are whole selected blocks plus the row's own block up to itself: step (a) checks it, `blocks_whole`). No L_MAX: a large
  union is only more key chunks. Per key chunk of 128 union tokens: the K and V rows, and the chunk's 4 mask tiles (0 or a large negative finite value;
  none for a chunk that every row selects whole).
- Compute (HiFi4, fp32 DEST, approx off, as the demo): K and V chunks tilized; per head S = Q_h K^T, scale, mask, the online softmax
  (max, exp, sum, correction), O_h += P V; at the end O_h / sum. tt-metal's SDPA compute helpers
  (`ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/compute_common.hpp`; `root/ttnn/cpp` is on the JIT include path,
  `tt_metal/jit_build/build.cpp:531`), each cited file:line in the kernel.
- Writer (writes only): [1, 6, rows, 256] TILE.
- L1 about 0.8-0.9 MB a core (Q 96 KB, K/V row chunks 2 x 128 KB, K and V tiles 128 KB, O 48 fp32 tiles 192 KB, the rest small),
  under the 1.24 MB beside the resident at KCB 40.
- Bytes a layer: at P0 the union is the causal prefix, 66,560 tokens = 68 MB against 2.15 GB (32x less); near 30K 64 x |L| x 1 KB
  (RP0 C1 at 2-4K: a 32-row tile's union is 735 blocks median, 885 p90: about 17x less if 30K is like it; step (a) measures it).
- Estimate (to be measured): about 0.5-1 ms a layer at P0 against 7.2 (sparse_sdpa and the layout ops it replaces), about 1.5-2.5 near
  30K against 11.1: about -75 to -80 ms a slab at P0 and -105 to -115 near 30K, plus the MTP layer's (-6 / -9).

## 5. The accuracy gate (RP1's rule)

Per chip and layer (L3, L23, L47 and the MTP layer), at P0 and near 30K: ours and the demo's rows on the same tapped inputs against the
float64 oracle on the device's own inputs (softmax(Q K_sel^T / 16) V_sel over exactly each row's valid ids;
`tt/slab/qsa_stats.py` `oracle`). verdict_vs_demo: PCC(ours, demo) >= 0.999; verdict_accuracy: rel(ours, oracle) <= rel(demo, oracle)
and PCC(ours, demo) >= 0.999; verdict_vs_oracle reported (PCC >= 0.9999, rel <= 1e-2); ours bit-equal across repeats. Then, as RP1:
the engine smoke, the speed table, records with --repeat 2, Ref A' and G7.

## 6. Step (a): the tap, before any kernel

- The demo patch (section 3) and `tt/slab/qsa_tap.py`: with `QWEN38_SLAB_QSA=slab.qsa_tap:attention_rows` the demo's own rows still
  come; for one layer's 2048-row slab (`SLAB_TAP_QSA_LAYER` = 3 .. 47 or `mtp`) the tap keeps device copies of the query, the indices
  and the demo's rows (cloned in the first eager warm pass, copied in every later call and in the traces' captures, so each replay
  refreshes them): about 30 MB a device. The query is copied before the demo's path releases it.
- `tt/tools/slab_check.py qsa --tap-only`: the engine with that tap, two requests (a 2,560-token cut, whose only 2048-row slab starts at
  position 0; then code-review-32000-r0, whose last 2048-row slab is near 30K); after each, the copies are read with the cache rows
  [0, P + rows) (a slice freed at once; P = max over rows of (largest id - row), `qsa_stats.slab_position`), and the CPU side
  (`tt/slab/qsa_stats.py`) gives: the index contract (the sentinel tail, a key in every row, no repeated id, causal, the own token
  present in the causal tail of a row whose own block is incomplete, every other block whole; a row whose complete own block the top-k
  skipped lacks its own token, which the demo allows: counted as own_block_skipped), the union sizes of 8 / 16 / 32 / 64 / 128-row tiles (tokens and
  blocks, median / p90 / max, the bytes against per-row gathers), and per chip the demo's rows against the oracle over the prompt's rows
  (a padded slab's rows past the prompt are left out: the decode may have rewritten the cache rows they read). The copies are freed at
  the end (no slab trace replays after it). The engine's start and every request run under the watchdog (exit 4). The requests run with
  program-cache misses forbidden as in serving; the tap's reads (the cache slice: a program the engine never compiled) run with misses
  allowed (`MissGuard.allowed`, the first device try, rp3t-23, refused the slice), then the engine's state comes back.
- Device script: `probes/p1/rp3/rp3a-tap.sh` (one engine start per layer).
