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

- Unit: 32 query rows x the 6 local heads (one KV head), or x 3 heads (two items a tile, `qh` 3): 64 or 128 items a 2048-row slab,
  round-robin over the cores (P0's work grows with the tile). Version 2 may split a large union over two cores and merge (m, l, O).
- Reader (reads only; the K/V gather over both NOCs on transaction ids, `kernels/moe_read.hpp`'s rule, docs/tt/prefill-rp1-slab-moe.md
  §17): the tile's 32 index rows into a word per 4-token block over the allocated context (bit r: row r picked the block; 128 KB at
  131K), so the union is the blocks with a nonzero word, streamed in order, and row r takes token u when its bit is set and u <= P + r
  (the lists are whole selected blocks plus the row's own block up to itself: step (a) checks it, `blocks_whole`). No L_MAX: a large
  union is only more key chunks. Per key chunk of 128 union tokens (`skt` 4 key tiles): the K and V rows, and the chunk's 4 mask tiles
  (0 or a large negative finite value; version 1 adds them to every chunk, a later one may skip a chunk that every row takes whole).
- Compute (HiFi4, fp32 DEST, approx off, as the demo): K and V chunks tilized; per head S = Q_h K^T, scale, mask, the online softmax
  (max, exp, sum, correction), O_h += P V; at the end O_h / sum. tt-metal's SDPA compute helpers
  (`ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/compute_common.hpp`; `root/ttnn/cpp` is on the JIT include path,
  `tt_metal/jit_build/build.cpp:531`), each cited file:line in the kernel.
- Writer (writes only): [1, 6, rows, 256] TILE.
- L1 about 0.8-0.9 MB a core (Q 96 KB, K/V row chunks 2 x 128 KB, K and V tiles 128 KB, O 2 x 48 bf16 tiles 192 KB, the rest small),
  under the 1.24 MB beside the resident at KCB 40 (section 7 has the measured sizes).
- Bytes a layer: at P0 the union is the causal prefix, 66,560 tokens = 68 MB against 2.15 GB (32x less); near 30K 64 x |L| x 1 KB
  (RP0 C1 at 2-4K: a 32-row tile's union is 735 blocks median, 885 p90: about 17x less if 30K is like it; step (a) measured 2,702
  near 30K on layer 23: 6x less, section 7).
- Estimate before step (a): about 0.5-1 ms a layer at P0 against 7.2 (sparse_sdpa and the layout ops it replaces), about 1.5-2.5 near
  30K against 11.1. Section 7 revises the 30K figure from step (a)'s unions: the compute, not the gather, bounds the union tile there.

## 5. The accuracy gate

Per chip and layer (L3, L23, L47 and the MTP layer), at P0 and near 30K: ours and the demo's rows on the same tapped inputs against the
float64 oracle on the device's own inputs (softmax(Q K_sel^T / 16) V_sel over exactly each row's valid ids;
`tt/slab/qsa_stats.py` `oracle`). The stop: verdict_kernel (per chip within the broken-kernel bar, PCC >= 0.999 and rel <= 0.05,
against the oracle or against the demo's rows: a broken kernel fails both; a pass through the demo only is flagged, `via_demo`) and
ours bit-equal across repeats. The decision: verdict_accuracy, per chip rel(ours, oracle) <= rel(demo, oracle) and PCC(ours, oracle) >=
PCC(demo, oracle). Reported: verdict_vs_demo (PCC(ours, demo) >= 0.999) and verdict_vs_oracle (PCC >= 0.9999, rel <= 1e-2).
RP1's verdict_accuracy also asked PCC(ours, demo) >= 0.999; it does not here: the demo's own QSA error dominates that number (rp3b-3:
the demo against the oracle PCC 0.9958-0.9994, rel 0.035-0.091; ours PCC 0.99994-0.99997, rel 0.0077-0.0107; PCC(ours, demo) =
0.9959-0.9994, the demo's). Then, as RP1: the engine smoke, the speed table, records with --repeat 2, Ref A' and G7.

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

## 7. Step (b): the kernels, their offline compile, the device steps

- Files: `tt/slab/kernels/qsa_union.hpp` (the union and membership in plain C++, also built on the host under AddressSanitizer by
  `tt/tests/test_slab_qsa_union.py`), `qsa_reader.cpp`, `qsa_compute.cpp` (tt-metal's sparse_sdpa flash loop, `sparse_sdpa_compute.cpp`
  :246-528, with three changes: Q comes tiled, K and V are tilized from the two fields of the gathered [V | K] rows into two CBs, the mask
  is a full tile per key tile added to every head's scores), `qsa_writer.cpp`, `qsa_cbs.hpp`; the program `tt/slab/qsa.py` (one
  generic_op over the 1 x 4 mesh; the drop-in `slab.qsa:attention_rows` for the hook of section 3, not used in serving yet).
- Input guards: an id at or past the allocated context is passed over (no word written past the array, no cache row read outside the
  tensor); a tile none of whose rows has a key (a padded slab's last tile) still gets one chunk (key 0, every slot masked), so the
  compute and the writer see every item and nothing waits forever. Rows without a key give finite values. Not guarded: an id inside the
  cache but past its row's own position (against the contract step (a) checks: causal) would raise the tile's base and let rows take
  later tokens of their own block.
- Skt is at most 8: a chunk's gather puts Skt x 16 reads on each NOC under one transaction id, and tt-metal's own id reads stay at or
  under 128 outstanding (`noc_nonblocking_api.h:1383`; the counter holds 255).
- Not under the watcher: the reader's gather on NOC 0 moves the read counter BRISC checks at its kernel's end
  (`tt_metal/hw/firmware/src/tt-1xx/brisck.cc:90`, an assert only in watcher builds); RP1's phase C is the same.
- Offline compile (no device, nothing written in the tt-metal tree): the JIT's own compile and link commands, logged by queue148
  (`TT_METAL_LOG_KERNELS_COMPILE_COMMANDS`, `tt_metal/llrt/rtoptions.cpp:115`; `tt_metal/jit_build/build.cpp:882`, :974) for the moe_c
  kernels, replayed on the three QSA kernels with their generated headers (named args, CB formats, HiFi4, fp32 DEST, half sync), the
  PCH umbrella included as text (`tt_metal/hw/inc/internal/pch.h`). All five processors compile and link for qh:skt 6:4, 3:4, 6:2 and
  3:8 at 32K-262K contexts (.text: reader 2.6 KB, writer 1.1 KB, TRISCs 8.6-11 KB); injected errors fail it (a negative control).
- L1 (circular buffers a core, `QsaShape.l1_bytes`; the budget beside the resident at KCB 40 is 1,326,336 B): 6:4 0.96 MB at 32K, 1.06 MB
  at 131K, 1.19 MB at 262K (the block words grow with the context: 4 B per 4 tokens); 3:4 0.71-0.94 MB; 3:8 1.15-1.37 MB (262K does not
  fit); 6:8 does not fit.
- Device steps (`probes/p1/rp3/rp3b.sh`):
  1. `slab_check.py qsa-synthetic`: the mesh alone, our kernel on random inputs, `p0` (the causal prefix at 0) and `far` (at 12,288, 512
     random blocks a row: a worst-case union; its last 40 rows padding with one stray id past the cache), shapes 6:4, 3:4, 6:2, 3:8
     and 6:4, 3:4 at HiFi2. Gate: every shape ran, bit-equal over two runs, every row finite; the HiFi4 shapes PCC >= 0.999 and
     rel <= 0.05 per chip against the float64 oracle (a broken-kernel gate, `QSA_KERNEL_PCC` / `QSA_KERNEL_REL`; the first run had
     0.02 and stopped on rel 0.0263, below). The HiFi2 shapes' accuracy is reported (verdict_kernels_lowfi).
  2. `slab_check.py qsa` (no --tap-only) per layer (23, mtp, 3, 47): the tap as step (a), then our kernel on the tapped inputs, the
     main shape and the --qsa-also shapes, each twice, per chip against the oracle and the demo's rows (section 5), both timed in a trace
     (ours and the demo's op on the same inputs). The gates are the main shape's (6:4 HiFi4) and every shape's repeat; the other
     shapes' accuracy is reported (also_verdicts).
- Step (a) on layer 23 (rp3t-23, 2026-12-04; the 2,560-token cut's 2048-row slab starts at 512, not 0: the slab plan puts the 512-row
  remainder first): the contract holds on both slabs (no own block skipped, blocks whole). 32-row tiles: at 512 the union is 384
  blocks median (1,536 tokens; every row lists 513-2,051 ids, mean 1,472), 99 MB of K/V against 3.0 GB per-row (0.033); near 30K
  (P 30,208, 1,846 real rows) 2,702 blocks median, 3,144 p90, 3,566 max (10,808 tokens), 632 MB against 3.8 GB (0.165). Near 30K
  the rows of a tile share far less than RP0 C1 at 2-4K suggested (735 blocks): each row lists 512 blocks, the tile's union is 5.3
  rows' worth. Smaller tiles share more per row but read more (8 rows: 1,402 blocks, 1.33 GB; 16 rows: 1,976, 0.93 GB).
  The demo's own rows against the oracle: PCC 0.9983-0.9992, rel 0.040-0.058 at 512; PCC 0.9974-0.9996, rel 0.027-0.072 near 30K
  (bf16 scores before the exp; the bar ours must meet, verdict_accuracy).
- Estimate per 32-row item: about 100 us of compute per 128-key chunk at HiFi4 (6 heads: 192 tile matmuls for Q K^T and 192 for P V),
  the reader's gather and masks under it. The compute is rows x heads x |union|: at 512 about 12 chunks a tile at most (1,536-2,520
  tokens), so about 1-1.5 ms a layer at 6:4 against 6.7; near 30K about 85 chunks median, 112 max: about 8.5-11 ms at 6:4 HiFi4, no
  better than the demo's 10.6. So the union tile pays near 30K only with fewer matmul passes (HiFi2 halves them, if the accuracy gate
  holds: the demo's own error is 3-7%) or a smaller unit (rows x heads packed into the 32 matmul rows, as the demo packs heads: 16 rows
  x 2 heads cuts the union per row from 10,808 to 7,904 tokens). Step 2 measures 6:4, 3:4, 3:8 and HiFi2 on the tapped slabs.
- First device run (rp3s, queue153, 2026-12-04; qsa-synthetic): no hang, every shape bit-equal and finite, the contract held; it
  stopped on the rel gate (then 0.02). HiFi4 against the oracle: PCC 0.99966-0.99982, rel 0.0195-0.020 at p0 (16 chunks) and
  0.022-0.026 far, growing with the chunk count (3:8 0.0222, 6:4 0.0238, 6:2 0.0263): bf16 scores, probabilities and running out / sum
  between chunks, as sparse_sdpa keeps them. HiFi2: rel 0.023 / 0.027. Times (ms): p0 6:4 3.22, 6:2 3.11, 3:4 3.71, 3:8 3.68, 6:4
  HiFi2 3.21; far (union 3,308 blocks median) 6:4 10.78, 6:2 10.01, 3:4 19.36, 3:8 22.99, 6:4 HiFi2 11.82.
- What the times say (offline): time = X + chunks x c. From p0 (16 chunks) and far (111): c = 80 us per 128 keys, X = 1.95 ms an
  item. 3:4 (half the heads, two items on the busiest core) gives c = 72 us: only about 16 us of a chunk scales with the heads, which
  is why HiFi2 does not help. X is the reader's union build before the first chunk (32 rows x about 2,050 ids, each a read-modify-write
  of a word in L1); the per-chunk part is per key (6:2 and 3:8 alike): the reader's mask fill (4,096 single 16-bit stores a chunk), its
  128 read issues, and the compute's tilize of K and V. Fixes that change no arithmetic: the union by whole blocks (the demo's ids come
  4 to a block, demo `ttnn/qsa.py:276-279`), double-buffered index rows, masks as 32-bit pairs from row bit words. The probe run
  (`--qsa-probes`, rp3p) measures each part first.
- The profile and layer 3 (rp3p, queue154, 2026-12-04). qsa-synthetic 6:4 with probes (ms; far: union 3,308 blocks median, the slowest
  item 111 chunks): full 11.90, one chunk an item 2.18, the reader alone (no math) 11.83, the compute and the union (no gather, no
  masks) 6.18, no masks 6.30, the floor 2.48. So an item's union build is 2.1-2.2 ms; per chunk the reader takes 88 us, of which the
  mask fill is at least 50 us; the compute 36 us; the gather and the rest of the reader at most 37 us. At p0: the same 2.1 ms build,
  compute 22 us a chunk. The kernel is reader-bound. Layer 3 (rp3b-3, 32K prompt): ours against the oracle PCC 0.99994-0.99997, rel
  0.0077-0.0107 per chip; the demo's PCC 0.9958-0.9994, rel 0.035-0.091: ours is 4-9x closer (verdict_accuracy per chip by section 5's
  rule). Times: P 512 ours 3.57 ms against the demo's 9.11; near 30K (union 2,853 blocks median) 10.48 against 11.31. The run stopped on
  RP1's verdict_vs_demo (PCC(ours, demo) >= 0.999), which measures the demo's error here: section 5 now gates on the oracle.
- Reader fixes (no change to the arithmetic, host-tested against the old code): the union by whole blocks (`mark_row`'s fast path:
  the demo's 4 adjacent ids a block, one word update; anything else id by id) with the next index row read while the current one is
  marked; the masks from the key columns transposed into row words (`transpose32`) and written two keys a 32-bit store from a 4-entry
  table (`mask_tile32`, equal to `mask_tile` on every tile of the harness). The ASan harness also takes random breaks of the block
  pattern (partial shuffles, swaps, the tail first, repeated blocks, ids past the cache): the same union.
- The probes' handshakes (`tt/tests/test_slab_qsa_cb_walk.py`): the real reader and writer kernels compile on the host against a
  stand-in for the dataflow API (`tt/tests/qsa_host/`) and run one core's items with counting CBs; the compute is the real
  pass-through (`kernels/qsa_pass.hpp`) for probe bit 4 and the full path's page counts otherwise. For probes 0, 1, 2, 3, 4, 6, 7, 8
  and 15 at 6:4 and 0, 4, 15 at 3:2, on a slab at 0 and a far one with padding and a stray id: no consumer waits for pages never
  pushed, no reserve exceeds its CB, every exchanged CB drains, the chunk counts are the full kernel's (one an item for bit 8), and
  nothing writes past the scratch, a CB or a tensor (guard pages). A reader that drops its mask push under a probe fails it.
- Step (c), the serving drop-in: our rows are closer to the oracle than the demo's, so the prompt state changes; it needs new records
  (--repeat 2), Ref A' and G7, as RP1's drop-in did.
- The reader fixes on the device (rp3c, queue155, 2026-12-04): outputs bit-identical to rp3p's. qsa-synthetic far 11.90 -> 6.86 ms,
  p0 3.22 -> 1.66; an item's fixed cost 2.18 -> 1.04 ms; per chunk at far: full 52.9 us, the reader alone 43.5 (its gather 21.6, so
  the masks still about 22), the compute 36.0: full is above both, the overlap incomplete. Layer 23: ours against the oracle rel
  0.0055-0.0090 (the demo's 0.027-0.072); P 512 ours 1.88 ms against the demo's 9.10, P 30,208 6.06 against 11.28. The MTP layer:
  P 512 1.88 against 9.10, P 30,208 5.11 against 11.30; ours and the demo both 5-8% from the oracle (ours rel 0.045-0.078, the demo
  0.053-0.082; PCC(ours, demo) 0.9995-0.9997), at P 512 as near 30K: not the chunk count but the bf16 scores before the exp on a
  layer whose scores run large (both kernels keep them in bf16). Why the MTP layer's run large: the q and k norms are zero-centred (the
  checkpoint stores weight - 1, the demo adds 1, demo `ttnn/qsa.py:740-748`), and the MTP layer's stored values average 2.68 (3.68
  applied) where layer 3's are 0.28 / 0.27, layer 23's 0.49, layer 47's 0.44 / 0.43: its scores are about 3.68^2 / 1.49^2 = 6x layer
  23's, and a bf16 score's rounding grows with its size (ulp 1 at 128-256: an exp((s - m) / 16) off by up to 3%), as the measured 6-8x
  (layer 23 0.0055-0.009, MTP 0.045-0.078) does. The oracle is right: every layer takes the same sparse_sdpa call, scale 256^-0.5, no
  sink (`ttnn/qsa.py:6059-6068`). verdict_accuracy passed on every chip (ours no further from the oracle than the demo); the run
  stopped on the oracle-only verdict_kernel, now near the oracle or near the demo (section 5). A lever for the MTP layer, not taken
  yet: the scores in fp32 (cb_qk Float32: the exp then sees 10 mantissa bits instead of 7). This is a hypothesis until measured: scaling random q and K by 3.68 (rp3h's `big` case) left plain
  bf16 at rel 0.022, so the size of the scores alone does not make the error; what does is their absolute size against their spread,
  a large common part (`qsa_stats.oracle(bf16_scores=True)`: scores that share a direction of size c lose 0.004 at c = 0, 0.023 at
  c = 14, 0.033 at 20, 0.066 at 30, `tt/tests/test_slab_qsa_tap.py`). slab_check qsa now reports that model on the tapped inputs
  (`bf16_model_vs_oracle`, `ours_vs_bf16_model`): if it lands at 5-8% on the MTP layer and near ours, the hypothesis holds. It does
  (rp3i2, below): the model lands at 0.076-0.079 on the MTP layer, as ours and the demo do. Confirmed.
- The compute options on the device (rp3h, queue159, 2026-12-04; qsa-synthetic). Far, ms / rel: 6:4 5.08 / 0.024; o3 (one tilize init
  a chunk, the batched mask add) 4.99, bit-equal to 6:4; HiFi2:o3 4.59 / 0.027; o4 (fp32 scores) 5.33 / 0.030; HiFi2:o7 4.57 / 0.090.
  `big` (q and K x 3.68): 6:4 0.022, HiFi2:o3 0.026, o4 / o7 / HiFi2:o7 0.374 (PCC 0.929). o3 is now the only path (the same
  arithmetic, 2% faster). HiFi2 gives -10% (4.59 against 5.08), not half the matmuls' 20 us: what the matmuls cost is more than their
  fidelity passes. o4 was broken, not imprecise: tt-metal's streaming row-max (`compute_streaming.hpp:549-551`) copies the previous
  chunk's max into DEST with `llk_unpack_A_init` and no format reconfig, so with cb_qk in fp32 the bf16 max tiles were unpacked as fp32
  (the non-streaming one reconfigures srcA around the copy, `compute_common.hpp:214-219`): a wrong running max on every chunk after the
  first, an error that grows with the scores. Not on the device again until each format switch is checked.
- The folded compute and the bf16 model on the device (rp3j, queue160, 2026-12-04; qsa-synthetic, stopped before the layers): 6:4's
  oracle stats equal rp3g's (the fold is bit-equal); far 4.98 ms (rp3g 5.07), p0 1.52; HiFi2 far 4.59 / rel 0.027, p0 1.46 / 0.024.
  The case `common` (q and K sharing a direction of size 20): the bf16 model alone lands at rel 0.042 (PCC 0.9991) against the
  oracle; ours at 0.048 (PCC 0.9989), 0.030 from the model; HiFi2 0.051, 0.075 from the model. So a large common part of the scores
  costs bf16 scores alone about what the MTP layer shows (0.045-0.078): the hypothesis holds on synthetic inputs; the layers' own
  model numbers wait for rp3i. The run stopped there: the gate took the case `common` in, whose error is the bf16 scores' by
  construction. It is now outside verdict_kernels; verdict_common reports each shape against the oracle and the model.
- HiFi2 and the bf16 model on the layers (rp3i2, queue163, 2026-12-04; rp3j2 committed fc8ef6bb). Ours 6:4 / 6:4:HiFi2 in ms, then
  the worst rel against the oracle over the chips, at P 512 and P 30,208; the demo and the bf16 model on the same inputs:

  | Layer | P | 6:4 ms | HiFi2 ms | 6:4 rel | HiFi2 rel | demo rel | model rel |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | 3 | 512 | 1.70 | 1.63 | 0.0103 | 0.0140 | 0.081 | 0.0055 |
  | 3 | 30,208 | 4.92 | 4.54 | 0.0106 | 0.0136 | 0.091 | 0.0052 |
  | 23 | 512 | 1.70 | 1.63 | 0.0069 | 0.0091 | 0.058 | 0.0037 |
  | 23 | 30,208 | 5.06 | 4.66 | 0.0090 | 0.0111 | 0.072 | 0.0040 |
  | MTP | 512 | 1.70 | 1.63 | 0.0785 | 0.0796 | 0.082 | 0.0789 |
  | MTP | 30,208 | 4.30 | 3.97 | 0.0750 | 0.0763 | 0.081 | 0.0761 |

  The MTP layer's hypothesis holds on its own data: bf16 scores alone cost what ours and the demo show there. The size, not the same
  rows: ours is 0.035-0.048 from the model (two roundings of the same large scores, each about as far from the oracle). On the
  backbone layers the model is at 0.004-0.0055, so ours carries about 0.005 more from the rest of its bf16 path (the probabilities,
  the running output and sums in bf16). HiFi2 passes verdict_accuracy on all three layers (on the MTP layer it misses the oracle bar
  by the bf16 limit both kernels share, as 6:4 does). It saves about 0.07 ms a layer at P 512 and 0.3-0.4 ms near 30K: about 1-5 ms
  a slab over the 13 QSA layers, under 1% of the prompt. Not a records round on its own: an option, for the serving change that
  brings the next compute change. At 32K the prompt runs 3,461 tok/s, about 580 ms a 2048-row slab; the QSA attention is about
  13 x 5 = 65 ms of it near 30K, so the next step is a new per-block profile of the serving slab (docs/tt/prefill-redesign-plan.md
  §1), not more QSA work.
- The next paragraph's reader and writer on the device (rp3d, queue157, 2026-12-04; committed 0a2d8bd1): outputs bit-identical to
  rp3c's. qsa-synthetic far 6.86 -> 5.07 ms, p0 1.66 -> 1.53; depth 3 the same (5.07: the compute bounds it now). Per chunk at far:
  full 36.6 us, the compute alone 36.0, the reader and the writer alone 31.3 (the gather 22.5); an item's fixed cost 1.04 ms, the
  marking 0.73 of it (probe 24). Per layer, ours / the demo's (ms), at P 512 and P 30,208; ours' largest rel against the oracle / the
  demo's: MTP 1.72 / 9.09, 4.37 / 11.30, 0.079 / 0.082 (verdict_kernel through the demo branch); 47 1.71 / 9.10, 5.00 / 11.29, 0.016 /
  0.041; 3 1.71 / 9.11, 5.02 / 11.31, 0.011 / 0.091; 23 1.72 / 9.12, 5.15 / 11.28, 0.009 / 0.072: about -7.4 ms a layer early and -6.3
  near 30K, about -95 / -80 ms a slab over the 12 QSA layers and the MTP layer's. Next: the compute's 36 us a chunk (probes 32 no mask
  add, 64 no tilize, 128 no matmuls split it) and the marking's 0.7 ms an item.
- The next reader and writer (the gather's slack, the masks' cost, the overlap): the writer, idle but for its output tiles, fills the
  mask tiles from the reader's per-chunk key columns (cb_cols: the key count, a last-chunk flag, the columns; the writer stays NOC
  write-only, the masks are local stores); the reader puts each 32-row group of a chunk under its own transaction id (ids 4 ..
  4 + Skt - 1) and pushes the group as soon as both NOCs have delivered it, so the compute's tilize starts while the rest is in
  flight; a depth of 3 chunks in flight (kvd 3: + Skt x 32 KB of rows, 1.21 MB at 6:4 at 131K, not 262K) as an option; probe 16
  (no marking) splits the item's fixed cost between the union build and the rest. The CB walk now runs the three kernels on threads
  through ring CBs of the program's sizes with tt-metal's rules (a reserve or a wait never straddles the ring's end), and names a
  hang when every thread waits.
- Step (c), the switch (drafted; after step (b)'s verdicts): the engine's `--prefill-qsa slab` sets `QWEN38_SLAB_QSA=
  slab.qsa:attention_rows` for the demo's hook (refused without `--prefill-slab`, without the hook in the tree, or with another function
  named), INFO `prefill_qsa`, `prefill_qsa_calls`, `prefill_qsa_forms`; `tt/serve/make_run_config.py --prefill-qsa slab` with its own
  records `pack-<tier>[-<decode>][-slabmoe]-slabqsa-greedy-records.jsonl` (required when made; until then the slab MoE's records, only
  reported), the default where they exist. The device steps as RP1's drop-in: the engine smoke (start, bitexact, stop, quit: the forms
  512 / 1024 / 2048 and calls > 0), the speed table against today's serving config, the path's own records (`--repeat 2`, Ref A'), G7.
  The first smoke (rp3x-smoke, queue158, 2026-12-04) stopped in the warm pass: in serving the query comes in L1 INTERLEAVED (slab_check's
  tap had cloned it to DRAM), which check_inputs refused. Where the inputs live: the query always in L1 for a slab (the demo's partial
  RoPE places a prefill activation of at most 2048 rows there, models/demos/blackhole/qwen36/tt/attention/rope_tp.py:351-359,
  tp_common.py:46-51: 512, 1024, 2048 and the warm passes' qsa-{blocks} forms alike), the index rows in DRAM (demo
  `ttnn/qsa.py:5719-5800`), the cache in DRAM (:3542). rp3e2 copied a non-DRAM query to DRAM first (ttnn.to_memory_config, as the demo
  does, :4034; queue159: the drop-in passed, prompt +15% at 4K and 32K). The reader now takes the query and the index rows from DRAM or
  L1 interleaved in place (named args q_dram, idx_dram: InterleavedAddrGen<DRAM>, a program each; check_inputs: DRAM or L1 interleaved
  for those two, DRAM for the cache): no copy. qsa-synthetic `--qsa-l1-query` runs p0's main shape on the same query in L1 (its rows
  must equal the DRAM query's bit for bit, verdict_l1_query) and times the copy rp3e2 makes; INFO prefill_qsa_l1_queries counts the L1
  queries.

## 8. Growth with position; option 1, the union from block ids (`--prefill-indexer blocks`)
- **The growth.** Our slab QSA (the 12 backbone layers of a slab; ring; d2-dev-32k's per-block profile, the MTP layer's QSA in its own
  block) takes 18.4 ms at P 0 and 57.6 near 30K (2K 25.0, 8K 35.9, 16K 44.8, 24K 60.9): 39 of the slab's 44 ms growth. An item (a 32-row
  query tile, all 6 heads) costs a fixed ~1.04 ms plus ~36 us per 128-key chunk (rp3d, queue157's probes); the 64 items of a 2048-row
  slab run in one wave on 110 cores, so a layer takes its slowest item: near 30K the union of a tile is 2,702 blocks at the median and
  3,566 at most (layer 23, rp3t-23), about 110 chunks. The fixed part is mostly the marking: per item 32 index rows of 2,080 ids (8 KB
  each) read and marked, 0.73 of the 1.04 ms (probe 24). The options: 1 (this section) the marking from the block ids; 2 the heaviest
  items' union split over the 46 idle cores with a flash merge (not bit-equal: the next records round, behind a switch); 3 the chunk's
  cost (queue208's probes first); 4 parked.
- **What changes.** The selection's rows are the expansion of its top-k block ids (tt/slab/indexer_stats.py closed_form: the first
  min(complete, 512) ids' whole blocks, then the row's own incomplete block up to the row, then sentinels; the demo's chain op for op,
  equal to it at every position, tt/tests/test_slab_indexer.py, and to the demo's emulate_sparse_row, tt/tests/test_ttnn_real.py). So
  the reader can mark a row from its 512 block ids (2 KB) and its position instead of its 2,080 ids: `mark_blocks`
  (kernels/qsa_union.hpp) sets the same block words, the same range and the same largest id as `mark_row` on the expanded row (a whole
  block when 4 b is inside the cache, the own block when its first token is, the top the largest id kept), so the union, the tile's
  base, the masks, the chunks and the compute are unchanged: the output is bit for bit the index rows'. The reader's `idx_blocks` select
  reads the position once (chunk.kv_block_start, the demo's [1, 1, 1, 1] UINT32 in DRAM, ttnn/qsa.py:1604) and the id rows as 2 KB
  pages; its scratch is 12 KB smaller (QsaShape.select "blocks", key suffix ":blocks"). The expansion (step (b)'s idx_expand, or the
  ttnn chain) is not run at all.
- **The compact selection (demo patch 0002).** The demo carries the selection from its selection hook to its QSA hook (ttnn/qsa.py
  forward_chunk_generic: `_sparse_indices_slab` :6292, then `_sparse_value_attention_rows` :6303 -> `_slab_qsa_hook_rows` :6056; the
  only caller, nothing between reads it; the demo releases it after the attention). tt/patches/p1-slab-indexer 0002 lets the selection
  hook return it in compact form, the demo's `SlabSparseBlocks`: the top-k block ids [1, 1, >= rows, 512] UINT32 ROW_MAJOR, the slab's
  own chunk.kv_block_start and the rows. The demo's wrapper checks that form in place of the token ids' (a QWEN38_SLAB_QSA function set,
  the rows, the ids' shape, dtype and layout, the kv_block_start the chunk's own; the replicated placement stamped and validated),
  passes it to the QSA hook unchanged, refuses it on every path that would give it to its own attention (no QSA function, the verify
  form), and releases its ids after the attention (`_selection_tensor`), as it releases the token ids. `slab.indexer:sparse_blocks` (the
  hook of `--prefill-indexer blocks`) runs FORM's selection and gathers the chips' block ids as kern does (rows [0, rows) the slab's);
  it returns the compact form when the demo's QSA hook is our attention_rows and the tree has the form (`qsa.serves_blocks`), and FORM's
  index rows otherwise, exactly as sparse_indices. Our attention_rows reads a compact selection with the blocks select and leaves its
  ids to the demo. Lifetime: the ids are an intermediate of the same forward_chunk_generic (created by the selection, read by the
  attention, released before the output projection), in the warm pass or in the slab trace's capture; the position is the chunk's own
  tensor (rewritten by each replay); nothing new owns device memory (the demo test
  forward_chunk_generic_releases_the_selection_after_the_attention pins the release, tt/tests/test_slab_qsa_program.py that our hook
  releases nothing but the query).
- **Guards.** The engine refuses `--prefill-indexer blocks` at start-up without `--prefill-qsa slab`, when QWEN38_SLAB_QSA names another
  function, or on a tree without 0002 (apply_slab_indexer_env; demo_environment applies the QSA switch first;
  tt/tests/test_engine_prefill_qsa.py), and so does make_run_config without --prefill-qsa slab. At run time sparse_blocks gives index
  rows wherever our QSA hook is not the demo's (slab_check's tap, an unset QWEN38_SLAB_QSA); the demo refuses a compact form that
  reaches anything but a QSA function; attention_rows refuses ids or a position it cannot read (check_blocks) and a row count other than
  the slab's. A slab the chain leaves to the demo's selection gets index rows. slab_check: the `qsa` tap reads index rows, so tap_engine
  turns blocks into slab there; the `indexer` tap sets the demo's selection (its own hook variable; a served --prefill-indexer slab
  would have refused it).
- **The trace rule.** New programs: the blocks select's QSA program (generic_op, owns nothing) and, for 1024- and 2048-row slabs, the
  all_gather of the [512, 512] ids (global semaphores; kern's own). Both are built where the hooks first run, the engine's eager warm
  passes, before any capture. The compact form allocates nothing.
- **Checks without a device.** tt/tests/test_slab_qsa_union.py: mark_blocks against mark_row on the expanded rows (the host harness
  slab_qsa_blocks_harness.cpp under AddressSanitizer): words, range, tops and tile base, for P at every residue mod 4 and 32, complete
  below and above 512, a cache that cuts selected blocks and one that cuts the own blocks, and arbitrary ids (repeats, the own block
  picked, ids past the cache). tt/tests/test_slab_qsa_cb_walk.py: the real reader on block ids gives the compute the same chunk counts,
  the same gathered rows and the same mask tiles (a hash of both streams) as on the expanded rows, at P 0, 1000 and 4032, 6:4 and 3:2;
  its scratch layout against qsa.py's (64 bytes short faults); a changed block changes the hash. tt/tests/test_slab_indexer.py: the
  compact ids' expansion is the demo's rows on every chip (q512, q512:kern, q32; 512-, 1024- and 2048-row slabs), the kv_block_start the
  chunk's, nothing leaks but the ids; without our QSA hook or the form, the index rows. tt/tests/test_slab_qsa_program.py: the program's
  arguments, the ids left to the demo, the refusals. The demo's own no-device tests on a copied tree with 0001 and 0002 (the patch's
  README).
- **Device steps** (probes/p1/rp3/qsa-blocks.sh): slab_check qsa `--qsa-blocks` on the p0 and far slabs of layer 23 (the tapped rows
  must be their block ids' expansion; the blocks select's rows bit for bit the index rows' and repeat: verdict_blocks; both timed), then
  the serving A/B against the current config with `--prefill-indexer blocks`: the records replay as the base's, the speed prompts'
  tokens identical, the prompt time per slab, the decode unchanged.
- **Expected.** Per item the marking reads 32 x 2 KB instead of 32 x 8 KB and walks min(complete, 512) ids instead of up to 2,051: about
  -0.55 to -0.65 ms an item from the 0.73, so about -0.6 ms a layer and -7 to -8 ms a slab at every position (12 layers and the MTP
  layer's), plus the expansion (0.05 to 0.1 ms a layer with step (b)'s kernel, more with the ttnn chain).

## 9. Option 2: the split, a layer's chunks over every core (`--qsa-split on`, default off; on the device: queue217, queue235b)
- **Why.** A layer's 64 items (32-row query tiles, all 6 heads) run in one wave on 110 cores, and the layer waits for its heaviest tile:
  near 30K about 111 chunks of 128 keys against a median of 84, while 46 cores idle. Which tiles are heavy depends on the data, so a
  static split (46 fixed tiles on two cores each) still waits for the heaviest of the other 18 (about 100 chunks: -0.4 ms a layer). The
  split instead spreads the layer's chunks evenly over every core: about 64 x 84 / 110 = 49 chunks a core.
- **Three programs a layer** (tt/slab/qsa_split.py; all generic_op: they own nothing). **Mark** (kernels/qsa_mark.cpp, a core a tile):
  the tile's union from its index rows or, with --prefill-indexer blocks, its block ids (the slab reader's marking, §8), written chunk
  by chunk as a key list (page t x cmax + c: the chunk's keys, then their row columns; cmax = 32 x 2,080 / 128 = 520 pages bound any
  tile) and its key count (word 0 of a 64-byte counts page). **Attend** (kernels/qsa_split_reader.cpp, qsa_compute.cpp with split 1,
  qsa_split_writer.cpp, every core): each core reads the 64 counts and takes the positions [k T / N, (k + 1) T / N) of the layer's T
  chunks in tile order (kernels/qsa_split.hpp): 1 to a few segments (tile t, chunks c0 .. c1 - 1), each run through the slab kernel's
  flash loop unchanged (the reader takes the keys and columns from the list page instead of marking). A tile one core holds whole is
  normalized and written to the output as now; any other segment hands its unnormalized output, running max and running sum, as the
  compute keeps them, to the writer, which stores them in slot k + t (unique: along the positions k and t never both stay the same).
  **Merge** (kernels/qsa_merge_*.cpp, a core a tile): for a tile in 2 or more segments (tile_cores: the cores whose ranges meet it), m =
  max m_s, c_s = exp((m_s - m) x scale), l = sum l_s c_s, O = sum O_s c_s, out = O / rowsum(l): the flash combine the attend compute
  applies between chunks (sub_exp_first_col_blocks, salad_correct_fused with the packer's L1 accumulation from the second segment,
  normalize_row_streaming), every segment corrected once against the tile's overall max. Intermediates per call (freed once the merge is
  enqueued): the key lists (33 MB a chip at 2048 rows, only the used pages written), the counts, the partial outputs and statistics (173
  slots, 20 MB).
- **The partition is the same on every core.** Every kernel that needs it (the attend reader and the merge reader; the attend writer and
  compute get the segment count from the reader's first pages) computes it from the same 64 counts with integer arithmetic only
  (qsa_split.hpp tile_chunks, core_range, core_segments, tile_cores); the counts are the mark program's output, read after it ended
  (programs run in order). Host check (tt/tests/test_slab_qsa_split.py, the header compiled under AddressSanitizer): every core computes
  its segments on its own; together they cover every chunk of every tile exactly once, in core order; the ranges differ by at most one
  chunk; each tile's cores as the merge reads them are exactly the cores holding its segments; a tile held whole is never merged; the
  slots are unique and inside cores + tiles - 1; for tiles of 16, 32, 64, 1 to 140 cores, padding-only tiles, one giant tile, random
  counts. A negative control shows the checker refuses a partition that drops or doubles a chunk.
- **Fewer chunks than cores (fixed 2026-12-06).** As first built, core k took [k T / N, (k + 1) T / N) of all N = 110 cores even when
  the layer had fewer chunks T than cores. Some ranges were then empty, and an idle core could sit between two cores of one tile. The
  merge reads slot k + t of every core from the tile's first to its last (qsa_merge_reader.cpp), so it read the idle cores' slots, which
  no core wrote. The partial buffers are allocated per call and not zeroed, so inside a trace a stale max entered the combine: wrong
  rows that change from run to run. It happens on 512-row slabs at low positions (dense unions: T = 40 at P 0, about 104 at P 512),
  and on 256 and 768 rows at P 0 (T = 12 and 84) where those forms run; never on 1024 or 2048 rows (T >= 144 and >= 544). The measured
  cost table with the tail fold puts short prompts on one padded 512-row slab at P 0 (chat 177 and summary 221 tokens), and the
  leave-one-out records round's full configuration gave different streams in chat, summary, document and refactor across two passes;
  this defect accounts for chat and summary. queue217 checked only 2048-row slabs, and the host tests had no layer with fewer chunks than
  cores and tiles of more than one chunk.
- **The fix.** The partition takes U = min(N, T) cores (qsa_split.hpp core_range): with T >= N the division by the compile-time N as
  before, so 1024- and 2048-row slabs run the same instructions and the same segments; with T < N core k < T takes position k, no
  division, and the rest idle. No used core's range is empty, so a tile's cores are consecutive and each wrote its slot. Host checks
  (test_slab_qsa_split.py): every slab form at P 0 and two short ones higher over 110 cores; every T from 1 to N - 1 over 24 and 110
  cores; 80 random layers with fewer chunks than cores; no idle core inside any tile's range in every case; a negative control with an
  idle core between a tile's cores; the three programs' walk on a 14-chunk layer over 24 cores. With the old header they fail (the walk:
  "a segment's pages from different writes"). Zeroing the partial slots at serving would cost a DRAM write of every slot a layer (174
  slots x 60 tiles, about 21 MB a chip), so serving does not; a check can instead fill them with NaN before the attend (`slab_check
  --qsa-split-poison`, SlabQsaSplit.poison, a host write, eager runs only): a slot read unwritten then gives NaN rows, which fail
  `finite` and the oracle (in a fresh process the stale slots are likely zero, which cancel in the combine and hide the fault). Device
  gate: probes/p1/rp3/qsa-split-short.sh (qsa-synthetic poisoned at 256, 512 and 768 rows and the 2048 control against the float64
  oracle, twice bit-equal; the tap on two short requests under the full configuration).
- **The three programs' data movement on the host** (tt/tests/slab_qsa_split_walk.cpp): the real mark kernel per tile, the real split
  reader and writer per attend core next to the attend compute's page traffic, the real merge reader and writer per tile next to the
  merge compute's, through ring CBs of qsa_split.py's sizes with tt-metal's rules and every buffer below a PROT_NONE page. For the
  index-row and block-id selects at P 0, 1000 and 4032 (padding rows and ids past the cache included) and 3, 5 and 9 attend cores: the
  attend cores together read exactly the one-program kernel's chunks (the same gathered rows and mask tiles, hashed per tile and chunk,
  against tt/tests/slab_qsa_cb_harness.cpp on the same rows), each once; every tile's output is written once, by the core that held it
  whole or by the merge; each merged tile reads every segment's statistics and output from slot k + t, written by core k; nothing hangs
  and every CB drains.
- **Numerics** (not bit-equal: the split tiles' accumulation changes). A model of the kernel's arithmetic (tt/slab/qsa_stats.py
  flash_split_model: scores, probabilities, the running max, sum and output in bf16 between chunks; the merge's corrections in bf16 and
  its accumulation as the packer's, in bf16) against the float64 oracle, 6 heads, max over 3 seeds, unsplit / 2 / 3 / 4 segments:
  synthetic (q and K bf16 randn) 16 chunks 0.0078 / 0.0065 / 0.0064 / 0.0064, 56 chunks 0.0128 / 0.0091 / 0.0082 / 0.0078, 110 chunks
  0.0171 / 0.0115 / 0.0098 / 0.0092; small scores (q x 0.3, the backbone's) 110 chunks 0.0163 / 0.0108 / 0.0092 / 0.0082; a common
  direction of 20 in q and K (the MTP layer's large scores, dominated by the bf16 scores) 16 chunks 0.0395 / 0.0398 / 0.0392 / 0.0396,
  110 chunks 0.0494 / 0.0469 / 0.0470 / 0.0468. Each segment accumulates fewer bf16 corrections, so the split is no further from the
  oracle than the one-program kernel, and closer on long unions (tt/tests/test_slab_qsa_split.py holds it to within 5% of the unsplit
  rel). The device gate in GR's and PLE's terms: per chip and layer (23, 3, 47 and mtp), p0 and far, the split's rel and PCC against the
  float64 oracle on the tapped slab no worse than the demo's (verdict_accuracy), with the margin reported; today the backbone has ours
  0.009-0.016 against the demo's 0.041-0.091, and MTP ours 0.079 against the demo's 0.082 (the bf16 scores: the tight case, run on two
  far requests).
- **The switch and its records.** The engine's `--qsa-split off|on` (default off; only with --prefill-qsa slab, refused otherwise and
  against a contrary STRATA_QSA_SPLIT) sets STRATA_QSA_SPLIT=1, which tt/slab/qsa.py's attention_rows reads (INFO prefill_qsa_split: the
  calls that took it). make_run_config's `--qsa-split`: records `...-slabqsa-qsasplit-...`, required when made, the default where they
  exist; an explicit on without them reports every replay. slab_check qsa `--qsa-split` runs it on the tapped inputs next to the
  one-program kernel (verdict_split: kernel, accuracy and repeat gates, the margins per chip, both times); the tap turns the switch off
  for the engine it opens.
- **Device steps** (probes/p1/rp3/qsa-split.sh; nothing serves it): first slab_check qsa-synthetic --qsa-split (no engine: the new
  programs' first run, under the watchdog; the broken-kernel bar against the oracle on p0 and far, repeat, the time); then slab_check
  qsa --qsa-split on the tapped slabs of mtp (two far requests: code-review-32000-r0 and -r1), 23 and 3 (verdict_split: the gates and,
  per chip, the split's rel and PCC next to ours and the demo's with the margin; SPEED lines); then the serving speed with --qsa-split
  on, the replay only reported (no records yet). Exit 6 when the kernels are right but an accuracy gate fails or the 32K prompt is not
  faster.
- **Offline device compile** (tt/resident/kernel_size.build, the JIT's flags, includes and link): the mark kernel (index rows and block
  ids), the split reader (the query in L1 and DRAM), the split writer, the merge reader and writer, qsa_compute with split 1 and 0, and
  the merge compute all build and link at 2048 rows, 131,072 tokens and 110 cores (text 0.96-2.9 KB a data-movement RISC; the merge
  compute 4.6 / 4.1 / 7.4 KB, qsa_compute split 1 10.9 / 10.1 / 11.4 KB against 9.3 / 8.8 / 10.6).
- **Expected** (per layer after option 1; estimates): 30K about 4.35 -> 2.2-2.4 ms; 16K about 2.9 -> 1.6 ms; 2K unchanged. Per slab (12
  layers and the MTP layer's): about 0 / -16 / -25 ms at 2K / 16K / 30K. The mark program adds a short wave (the marking, about 0.3 ms,
  and the list writes) before the attend, the merge a short one after (a few split tiles a core).
- **Parked (2026-12-06, the owner: Qwen speed work stops for DeepSeek V4.1-Flash).** queue217 measured the split at +0.07..+0.14 ms a
  layer on p0 slabs and -0.26..-0.58 ms near 30K, against about -2 ms estimated. A follow-up was built and not run:
  - What it does: the whole-tile bound SPLIT_MIN (tt/slab/qsa_split.py, kernels/qsa_split.hpp `spread`). When no tile of a layer
    holds more than SPLIT_MIN chunks, every tile is held whole by core t mod N, with no partials and no merge. Also the knob
    `slab_check --qsa-split-min` and STRATA_QSA_SPLIT_MIN, a Python mirror of the partition (`partition`, `partition_stats`), and
    `slab_check --qsa-split-parts`, which times the mark, the attend, the attend without its K/V gather (reader probe bit 1) and the
    merge, each alone.
  - Its default is SPLIT_MIN 0: every layer spreads (each tile has at least one chunk), so the rows are this section's split (8adf8f64)
    bit for bit by code, and the -qsasplit records stay valid. A nonzero bound changes rows: a tile held whole computes as the
    one-program kernel does, not as a merge of segments, and which layers it holds whole depends on the data. A bound therefore needs
    its own records round.
  - The parts probe's purpose: explain the gap to the estimate. The hypothesis is that the mark runs on index rows at 0.73 ms, and that
    the attend is bound by the K/V gather (about 630 MB a layer near 30K would need about 300 GB/s across the chip, where the one
    program drew about 130). The probe also maps the gain against the longest tile at five far positions, spread (0) against a bound
    of 40, and prints the bound to set.
  - State: 277 guarded host tests passed on 8adf8f64 with the diff. The three programs' 14 kernel builds (among them the attend reader
    at split_min 0 and 40, probe 0 and 1, the query in DRAM and in L1) build and link offline, with no software divide. Nothing ran on
    the device.
  - Files in strata-data/probes/p1/parked/prefill3/:
    - `qsa-split-followup0-282496ad.diff` (md5 282496ad9f01bc8c5df6ee6b767a773b): the follow-up, applies on 8adf8f64;
    - `qsa-split-fu-smoke.sh` (md5 4eb97474c785c67228cc2ba9d6534556): its queue step, the CPU tests and an engine_smoke on the
      installed full configuration with its -qsasplit records required (the device proof of the bit-identity);
    - `qsa-split-parts.sh` (md5 44b5f064dd84aa64079351bc0cb2ca2f): the parts probe (`BOUND`, default 40);
    - `qsa-split-short.sh` (md5 1a0da754406f82002f8fde3b78f92bc7): the short-slab gate of the partition fix with the tap gate
      corrected (queue235b ran its earlier e3f727ca; the MTP layer's bf16-scores gap is reported there, not gated). After the follow-up
      it needs `--qsa-split-min 0` to exercise the spread partition on short slabs.
