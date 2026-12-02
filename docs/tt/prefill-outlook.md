# Prefill outlook on T2 (P1, 2026-12-03)

This note gives the prefill state after the demo-level levers, where a 2048-row slab spends its time, and what is left to reach the stop
line (`speed-bar.md` "Stop line": prompt >= 1,578 / 4,825 / 5,692 tok/s at 1K / 4K / 32K). Hardware: T2 QuietBox 2, 4 Blackhole chips,
1x4 mesh, batch 1. Every run cited here started below 50 C, ran at AICLK 1250-1350 MHz under load (mostly 1350), peaked at 69 C
and had no thermal trip (`thermal.jsonl` of each run).
Demo code: `strata-deps/tt-metal-p1` at `d8f102d6c07`, in `models/demos/blackhole/qwen38_flash_next/` (paths below are relative to it).
Probe paths are under `strata-data/probes/p1/`.

## 1. State (measured)

`tt/tools/decode_profile.py --tokens 1`: original checkpoint weights (the n-gram rows are BF16, read without dequantization), MTP off.
`prefill_seconds` of the two requests. Start-up replay: 2/13 records identical in every row (the same as before any lever).

| Config | 1K | 4K | 32K | Evidence |
| --- | --- | --- | --- | --- |
| Pinned tree, one slab size (2048) | - | 3.94-4.01 s | 23.05-23.11 s | `prof-pf-host-{4k,32k}` |
| p1 branch baseline (packed routing, one 2048 slab size) | ~1.4 s | 3.45 s | 15.89-15.99 s | `prof-pf-p1-host-{4k,32k}` |
| (a) slab sizes 2048/1024/512, (c1) off | - | 2.54-2.59 s | 15.17 s | `prof-pf-p1-slabs3-heads-*` |
| (a) + (c1) GDN flat q/k (default) | 1.03 s | 2.29-2.35 s | 14.16-14.31 s | `prof-pf-p1-slabs3-*` |
| + (c2) QSA score merge (`QWEN38_FUSED=qsa_slab_score_merge`) | - | 2.21 s | 13.80 s | `prof-pf-p1-merge-*` |
| (a) + (c1) + (e1) padded slab (`QWEN38_SLAB_PAD=1`), no (c2) | 0.608-0.646 s | 1.94-1.95 s | 14.19-14.42 s | `prof-pf-p1-pad-*` |

Best so far with MTP off: 1K 1,646 tok/s, 4K 2,060, 32K 2,322. (c1) quality was checked against Ref A' and does not move the streams
away from the model (`docs/tt/evidence/p1-prefill-levers-2026-12-03.json`). (e1) + (c2) together has not been run (expected 4K ~1.89 s).
The hand-off's eager finish is ~25-35 ms. The rest of `prefill_handoff_ms` is queued device work draining (`prefill_handoff_wait_ms`).

Speed tables (`tt/tools/engine_speed.py`: Q2_0 pack, MTP 4, through the engine protocol; prompt / output tok/s, 2 runs per length):

| Table | 1K | 4K | 32K | Replay |
| --- | --- | --- | --- | --- |
| s5 p1 default (one 2048 slab size) | 682-687 / 62-69 | 1,031-1,046 / 57-69 | 1,816-1,822 / 59-63 | - |
| s6 (a) + (c1) | 765-832 / 61-62 | 1,458-1,494 / 53-55 | 1,994-2,024 / 62 | - |
| s7-pad (a) + (c1) + (e1) | 1,287-1,359 / 55-63 | 1,767-1,771 / 64-67 | 2,030-2,041 / 62-65 | 12/13 identical |

The speed table is 10-20% slower than the profile with the same levers (s7-pad vs `prof-pf-p1-pad-*`: +0.13 s at 1K, +0.32 s at 4K,
+1.4 s at 32K). Part of it is the MTP layer's prefill, the pack's n-gram lookup and the hand-off. Each has a lever queued:
- (b) `QWEN38_MTP_SLAB_PASS`: the MTP layer takes a slab's rows in one pass.
- (e3) tt-strata `pack_source.py`: one dequantize call per batch of n-gram rows. On the CPU the first slab's lookup goes from 87 to 12 ms
  (1K) and from 176 to 28 ms (4K). Bytes are identical.
- (e2) `QWEN38_PREFILL_HANDOFF_TRACE`: the seed and the hand-off as traces.

## 2. Where a 2048-row slab's time goes

Source: device profiler, 4K prompt, first 2048 slab (context 0-2048), p1 branch before (c1)/(c2): 12,897 ops, 889.6 ms kernel time,
5.2 ms between ops, the same on all 4 chips (`prof-pf-p1-dev-4k/profiler/.logs/cpp_device_perf_report.csv`; one complete replay per
trace in `prof-pf-p1-dev-4k/prefill-ops/dev*-trace10.csv`). A slab is kernel-bound. "Now" subtracts the measured (c1) and (c2) gains
(about -60 and -25 ms per slab). The total is ~805 ms at context 0. At 32K the average 2048 slab is ~0.85 s (13.80 s run).

| Block | Now (est.) | What it is | Code |
| --- | --- | --- | --- |
| MoE expert compute | 164 ms (20%) | `MoECompute` 3.3 ms/layer, ~15 TFLOPS per chip; reading a chip's 128 experts (354 MB) alone is ~0.7 ms at ~512 GB/s | `ttnn/moe.py:887-891` |
| MoE combine | 156 ms (19%) | per 512-row block: Slice 133 + Tilize 179 + `DeepseekMoEFastReduceNCFused` 332 us, 4 per layer; then the output reduce-scatter (~0.5 ms) | `ttnn/moe.py:1150-1190`, block size `:60-63` |
| Gated residual (hyper-connections) + norms | ~143 ms (18%) | 2 blocks per layer, ~3.0 ms, including 6 all-gathers (~1.0 ms) | `ttnn/gr.py:766` `read_rows`, `:1048` `write_rows` |
| QSA attention (12 layers) | ~182 ms (23%) | `SparseSDPA` 6.8 ms/layer (81 ms) + its 331 us pad; indexer ~25 ms after (c2); projections, layout, reduce-scatter | `ttnn/qsa.py:5853`, `:5842`, `:5574-5625` |
| GDN attention (36 layers) | ~88 ms (11%) | `ChunkGdn` is only 0.21 ms/layer; the conv window is 3 x (Slice + Concat + Tilize) ~0.63 ms/layer | `ttnn/gdn.py:2623`, `:2792` |
| Router + shared expert | ~31 ms (4%) | matmul, softmax, top-k, the shared expert's three matmuls | `ttnn/moe.py` |
| PLE (layer 1), over a GDN layer | 36 ms (4%) | 16 passes of 128 rows: 96 extra all-gathers (13 ms) | `ttnn/layer.py:1319-1329` |

What grows with the position: `SparseSDPA` attends the full 2,048-token budget past 2K, about twice its causal cost (estimate). The
indexer does not: it scores all `allocated_compressed_blocks` at every position (`ttnn/qsa.py:5574`). The step-0 runs show +5% per
slab on average from 4K to 32K (0.89 s vs 0.94 s, derived from `prof-pf-p1-host-{4k,32k}`).

## 3. What is left per length

| Length | Stop line (time for the prompt) | Profile best | Speed table (s7-pad) | Factor left (speed table) |
| --- | --- | --- | --- | --- |
| 1K | 1,578 tok/s (0.634 s) | 0.608 s | 0.736-0.777 s | 1.16-1.23 |
| 4K | 4,825 tok/s (0.829 s) | 1.94 s | 2.26 s | 2.73 |
| 32K | 5,692 tok/s (5.63 s) | 13.80 s | 15.71-15.79 s | 2.79 |

1K can close with the queued levers ((e3) alone should cut ~75 ms) plus a faster 1024 slab. The Python-level levers still open are
small. Dropping the 32-row tail chunk (~68 ms on the device) needs a hand-off from the slab state (`model.py:2805` reads the 32-row
state). The QSA layout ops are ~10-15 ms per slab. Together they are 5-8% at 32K. 4K and 32K need slabs of about 0.33-0.35 s, which
only op- and kernel-level work can give.

## 4. Candidates, ranked by expected gain per 2048 slab

| # | Candidate | Gain (est.) | Effort | Numerics |
| --- | --- | --- | --- | --- |
| 1 | MoE combine in the routed op's output (weighted top-k sum in tile layout, no per-block slice/tilize/reduce). First step: the reduce reads the row-major pages (no tilize), ~-60 ms | -100 to -125 ms | L (M for the first step); `moe_compute` is in open upstream PR #60469 | summation order changes: Ref A' agreement and replay recheck |
| 2 | One fused gated-residual prefill op per block, local rows, no 2560-wide all-gathers | -90 to -110 ms | L; the resident decode HC kernels are related (`resident-r2-hc.md`) | order changes: recheck |
| 3 | `MoECompute` efficiency, 3.3 ms/layer toward the ~0.8 ms weight-read floor | -80 to -120 ms | XL (kernel internals of the upstream op) | possibly bitwise |
| 4 | `SparseSDPA` at the full budget (and the pad before it) | -40 (4K) to -80 ms (32K) | L (kernel internals) | order changes: recheck |
| 5 | PLE as one 2048-row pass: a fused gate op, or a layout without the tile-padded branch dim (the reason for 128-row passes, `layer.py:1319-1322`) | -25 to -30 ms | M | bitwise possible |
| 6 | Dense matmul program configs (632 matmuls, 63 ms, ~50 TFLOPS per chip; e.g. `qsa.py:5289`) | -15 to -30 ms | S-M, Python-level | bitwise or ulp |
| 7 | GDN causal conv window as one op (`gdn.py:2623`) | ~-20 ms | M | bitwise possible |
| 8 | QSA indexer: one `indexer_score_dsa` call per 512-row block instead of 16 (`qsa.py:5576-5590`); Python-level if the op takes more than 32 query rows | -15 to -25 ms | S-M | bitwise |

Effort (rough): S = days, M = about a week, L = several weeks, XL = upstream-scale kernel work. The gains are estimates from the profile above,
not measurements.

## 5. Best case: about 85-90% of the stop line

If 1-8 all land at their midpoints, the first slab goes from ~805 to ~345 ms, and the 32K average from ~0.85 to ~0.37 s. The estimate:

- **32K:** profile ~6.2 s (~5,200 tok/s, 91%). The speed table runs 5-10% slower: 4,750-4,970 tok/s (83-87%).
- **4K:** profile ~0.83 s (~4,800, 100%). Speed table 0.90-0.96 s: 4,160-4,450 (86-92%).
- **1K:** passes.

Assumptions: the gains add up and none regresses another. The context growth stays as measured. The fusions cut the op count of the
32- and 128-row chunks by 30-40% (those are op-bound: 14,292 ops in 155 ms for 128 rows). The plan stays as it is (slab sizes
2048/1024/512 + the padded slab). The speed table's overhead over the profile drops from 10-20% to 5-10% with (b), (e2), (e3).

Clearing the line at 32K likely needs a different split for prefill. Dense layers would split by the slab's rows, with each chip
holding all dense weights, and the MoE by expert with an all-to-all exchange. That removes most all-gathers and the per-block MoE
reduce-scatter. It is a rewrite, and replicating the dense weights per chip must fit the DRAM budget DeepSeek V4.1-Flash needs later.

## 6. Next

- One device-profiler run at 32K on the best configuration ((a) + (c1) + (c2), pad off). Its per-session kernel totals size the growth
  terms of candidate 4.
- Read the (b), (e2) and (e3) speed tables (queues 20-22) before choosing.
- If C++ work starts: 1 and 2 first. They are the largest and each stays within one op. Then 3 and 4.
