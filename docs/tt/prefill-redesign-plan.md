# Prefill redesign plan (P1, 2026-12-03, for plan mode)

**Goal.** Reach the prompt stop line on T2 (`speed-bar.md` "Stop line": >= 1,578 / 4,825 / 5,692 tok/s at 1K / 4K / 32K) with the
serving configuration: the resident decode, 131,072 allocated, Q2_0 pack. Correctness comes first. Contexts of 131K and 262K must keep
working. Nothing here may block DeepSeek V4.1-Flash later, and it uses the pinned tt-metal plus patches only.

**Today** (prompt tok/s, `engine_speed.py`, 2 runs per length; `docs/tt/evidence/p1-r6-bringup-2026-12-03.json`):

| Length | Serving with resident MTP (s15, KCB 40) | Resident without MTP (s12/s14) | Stop line | Gap (s15) |
| --- | --- | --- | --- | --- |
| 1K | 1,616-1,623 | 1,721-1,734 | 1,578 | passes |
| 4K | 2,062 | 2,158-2,167 | 4,825 | x2.34 |
| 32K | 2,254-2,259 | 2,343-2,348 | 5,692 | x2.52 |

In time per 2048-row slab, the stop line needs about 0.33-0.36 s on average at 32K. Today a slab takes about 0.8 s at context 0 and
about 0.87 s on average over a 32K prompt (`prefill-outlook.md` §2-3).

## 1. Where a slab's time goes, and what to measure first

The last full device profile is from before (c1)/(c2), the pad and the buckets (`prefill-outlook.md` §2; 4K prompt, first slab, 12,897 ops).
It is about 805 ms at context 0 after subtracting the measured lever gains:

| Block | ms per slab | Note |
| --- | --- | --- |
| MoE expert compute (`moe_compute`, `ttnn/moe.py:894`) | 164 | 3.3 ms/layer, about 15 TFLOPS per chip |
| MoE combine (slice, tilize and `deepseek_moe_fast_reduce_nc_fused`, `moe.py:1117-1178`; reduce-scatter) | 156 | 4 blocks of 512 rows per layer |
| Gated residual / hyper-connections and norms (`gr.py:766` `read_rows`, `:1048` `write_rows`) | ~143 | 6 all-gathers per layer |
| QSA attention (`sparse_sdpa`, `qsa.py:4476`; indexer `:4280`; projections, layout) | ~182 | `sparse_sdpa` alone is 6.8 ms/layer |
| GDN (conv window `gdn.py:2561-2613`, chunk kernel, projections) | ~88 | the chunk kernel is only 0.21 ms/layer |
| Router and shared expert | ~31 | |
| PLE in 16 passes of 128 rows (`layer.py:1320-1340`) | ~36 | 96 extra all-gathers |

**Measured (RP0 D1, 2026-12-04;** `docs/tt/evidence/p1-prefill-rp0-2026-12-04.json` `d1_per_block_device_time`**).** The serving prefill (MTP 4,
slab forms 2048/1024/512, 131K allocated) on code-review-32000-r0, the profiler drained before every slab replay (`decode_profile.py
--drain-each-replay`; rp0-d1d, queue133). All 15 slabs of the measured request are complete (12,811 and 12,745 ops). Device
kernel time per slab in ms, by the demo call that dispatched each op (labelled share 99.5%):

| Block | P 0 | P 30208 (the last slab, padded form) | Change |
| --- | --- | --- | --- |
| moe.compute | 157.6 | 159.0 | +1.5 |
| moe.combine | 131.4 | 131.5 | +0.1 |
| moe.reduce | 49.8 | 43.6 | -6.2 |
| moe.router_shared | 28.6 | 28.6 | 0.0 |
| hc | 119.6 | 119.6 | -0.1 |
| qsa.attention | 90.3 | 136.5 | +46.3 |
| qsa.indexer | 72.3 | 72.4 | +0.1 |
| qsa.proj | 20.4 | 20.4 | 0.0 |
| qsa.cache_write | 1.4 | 1.4 | 0.0 |
| gdn | 92.7 | 94.0 | +1.3 |
| ple | 36.0 | 37.3 | +1.3 |
| mtp | 29.5 | 33.9 | +4.4 |
| outside | 4.6 | 4.5 | 0.0 |
| **Slab** | **834.1** | **882.7** | **+48.7** |

- Every slab from P 2048 to P 30208 takes 877-883 ms (mean over the 15: 877.5 ms).
- The context adds about 49 ms per slab, nearly all in the sparse attention (qsa.attention +46 ms) and the MTP layer (+4); moe.reduce is
  6 ms lower. Everything else stays within 1.5 ms.
- QSA near 30K: attention + indexer + projections = 229 ms per slab, against RP3's target of 80 ms at 32K.
- By op category near 30K: layout 186, moe_compute 162, attention 160, collective 138, reduce 83, eltwise 72, matmul 59, norm 16, generic 7 ms.

**Floor estimate** (per chip, one 2048-row slab):
- Routed experts:
  - Weight read: a chip's 128 experts are 354 MB per layer. At the resident's measured stream rate of about 48 GB/s per bank × 8 banks,
    that is about 0.92 ms/layer, or 44 ms per slab.
  - Compute: about 50 GFLOP per layer per chip, which fits under the read.
- Dense matmuls: about 3.0 B dense parameters, 12.3 TFLOP per slab, 3.1 TFLOP per chip.
  - The owner's 27B prefill measured 195-290 TFLOPS with tuned `ttnn.matmul` configs (`qwen36_resident/prefill/pp_prefill.py:97-125`); at
    that rate this is 11-16 ms.
  - The demo runs these matmuls at about 50 TFLOPS: 632 matmuls, 63 ms.
- Attention: about 0.6 GFLOP per token at the full 2,048-token budget. The compute is a few ms per slab, so the cost is in moving data.
- Total: a floor of about 100-150 ms per slab, plus communication.

So the stop line, at about 330 ms per slab, sits 2.5-3x above the floor. Today's slab is 5-8x above it. The excess is in the op structure
(about 270 ops per layer, layout ops, a per-512-row combine, full-width all-gathers), not in FLOPs.

**Reachability.** Another Flash-Next engine for QB2, apbernalTT's bare-metal engine with its own firmware (not tt-metal), reports about
183 ms per 2048 prompt tokens at 32K. That number is its own, not measured by us. We cite it only to show that a slab near the floor
estimate is reachable on this hardware. We do not port or copy it. Every choice below comes from our own measurements.

**Measurement plan (one batched device queue; I write the CPU-side tools first):**

| # | What | How | Device time |
| --- | --- | --- | --- |
| D1 | Per-block device time per slab, at context 0 and near 30K, with the serving prefill: slab sizes 2048/1024/512, pad, (c2), buckets, the MTP slab pass | `decode_profile.py --device-profiler --tokens 1` on code-review-4000-r0 and code-review-32000-r0 with the serving run-config's options. Then a new `tt/tools/prefill_blocks.py` (CPU) sorts the per-op dumps into the blocks of the table above, plus layout and collectives, per slab and per trace | about 40 min |
| D2 | Host split of `prompt_ms`: slab replays, host prepare / upload / wait, the R6/R7 hand-off, the 32-row tail | `decode_profile.py` without the profiler at 1K / 4K / 32K. The driver's `Qwen38PrefillTiming` fields already hold most of it; the hand-off adds about 50 ms at 1K and 4K (resident `prefill_s` 0.568 vs demo 0.518, and 1.842 vs 1.788) | about 10 min |
| D3 | Building-block rates for Option 2: (a) all-gather and reduce-scatter of [2048, 2560] and [4096, 2560] in bf16 and in bfp8_b on the 1×4 line, i.e. the sequence-parallel ↔ tensor-parallel switches, which decide the collective time per slab; (b) `ttnn.matmul` TFLOPS for the per-chip TP shapes at M = 2048 and 4096 with bfp8_b activations over a small program-config sweep, as `pp_prefill.py:97-125` did | new `tt/tools/prefill_probe.py` (opens the mesh the way the demo does, ttnn ops only) | about 15 min |
| D4 | Expert load over 2,048-row windows of a 32K speed stream, for the slab-MoE schedule | Ref A' `--routing` on one 32K speed item on the CPU (long: run only when no speed run is open), or the demo router's top-k dumped from one slab on the device | 0 or a few min |
| C1 | QSA selection overlap: the size of the union of the per-row top-512 block sets over 32 / 64 / 128 consecutive rows, at about 4K, 16K and 32K | CPU, with the demo's oracle indexer on Ref A''s per-layer inputs for one 32K item (nice 19, cores 1-7,9-15, only when no speed run is open). This decides the attention design of RP3 | 0 |

## 2. Design options

Every estimate below is per 2048-row slab at context 0. The model behind the tok/s columns:
- **A slab's time** = a fixed MoE weight read (about 55-60 ms once the MoE streams each expert once per slab, whatever the slab's rows) + the
  rest in proportion to its rows.
- **4K** = 2 slabs (a full one and a padded one) + fixed time: about 0.12 s with the R6/R7 hand-off, about 0.07 s without.
- **32K** = 16 slabs, with the measured growth over the prompt (+9%) and a 5% speed-table overhead.
- **Slab plan:** with that fixed read, fewer and larger slabs win, so the redesign pads to 2048 instead of stepping down to 1024 / 512.

| Option | Slab | 4K tok/s | 32K tok/s | Effort | Main risk |
| --- | --- | --- | --- | --- | --- |
| **0. Keep tuning the demo's ops** (`prefill-outlook.md` §4) | ~345 ms at best | 4,200-4,500 | 4,700-5,000 | L-XL | the largest items live inside upstream ops; below the line at 32K |
| **1. Our kernels for the heavy blocks inside the demo's slab** | 300-330 ms (+ second round: ~250) | 4,800-5,500 | 5,400-6,000 (with the second round 6,800-7,100, unproven) | 12-16 weeks | after the four blocks about 300 ms of demo ops remain (dense matmuls 60, GDN projections and gates 60, QSA layout 40, router/shared 30, other 80). They are the op count and the layout changes that Option 1 keeps by design |
| **2a. Our own slab program** (tensor-parallel matmuls as `ttnn.matmul` on the demo's weights + our kernels for everything else; it writes the resident's state; no hand-off) | 200-270 ms | 6,500-8,000 | 6,500-8,000 | 12-16 weeks | collective rates (D3a); our kernels' L1 beside the resident's arena |
| **2b. 2a folded into persistent programs** (per layer, then per chunk; bfp8 activations end to end) | 150-200 ms | 8,500-11,000 | 8,500-11,500 | +6-8 weeks | a long-running generic_op program per chunk; dispatch of the weights inside it |
| PP prefill like the owner's 27B | - | - | - | - | rejected, see §2.4 |

**Our decision: Option 2, in two stages.**
- **Option 1 is not enough.** It cuts the four heaviest blocks but keeps the demo's slab as about 270 ops per layer. By our own
  profile, the ~300 ms that remain are op count and layout changes spread over many small ops. Option 1 cannot remove them without
  becoming Option 2. With M1-M4 it lands at 5,400-6,000 tok/s at 32K, at the line with no margin.
- **Option 2a changes the structure without new firmware.** One slab is our own trace of few, large programs. They are tensor-parallel
  `ttnn.matmul` calls on the demo's existing weights, which reach 195-290 TFLOPS with tuned configs in the owner's 27B prefill, plus
  `ttnn.generic_op` kernels for the MoE, hyper-connections, GDN, QSA and PLE.
- **2a's slab estimate, in ms at context 0** (200-270 in all):

  | Part | ms |
  | --- | --- |
  | MoE, including its reduce-scatter (§2.3) | 72-86 |
  | Matmuls at 150-250 TFLOPS | 15-25 |
  | SP ↔ TP switches (D3a decides) | 17-35 |
  | Hyper-connections and norms | 15-25 |
  | GDN | about 20 |
  | QSA (more at 32K) | 30-50 |
  | PLE | about 5 |
  | Router and shared expert | 10-15 |
- **The state lands where the resident reads it.** GDN `state_t` / `hist_t`, the PLE ring, and the QSA caches in place. So the R6/R7
  hand-off and its ~50 ms per request go away.
- **Option 2b** goes further on the same principle: persistent programs per layer, then per chunk. It is only needed if 2a lands below
  the line or the owner wants margin; P1's stop rule moves on to DeepSeek once the line is reached.
- **Option 1 is still useful as a stepping stone.** 2a's first kernel, the slab MoE, also works as a drop-in inside the demo's slab. That
  gives an early serving gain while the rest is built.

### 2.1 Design principles, from our measured costs

Our constraints: the pinned tt-metal plus patches, `ttnn` ops and `ttnn.generic_op` kernels (no firmware of our own); Strata's pack
weights; the demo's QSA caches and the resident's layouts; the experts in the expert-parallel BF4 layout shared with the resident decode
(17 GB per chip, so a second copy does not fit).

The last column is about DeepSeek V4.1-Flash. Its facts are in `docs/recon/2026-11-11-models.md`:
- 40 MoE layers, hidden 5120, 384 routed experts (top-6) + 1 shared, expert intermediate 2304, MXFP4 experts in a host tier;
- attention: 64 heads, 1 KV head of dim 512, a 128-token sliding window plus top-512 compressed sparse attention;
- mHC with 4 streams, and an Engram host gather;
- no linear attention.

| Principle | Our measured cost it addresses | Our design choice | Carries to DeepSeek V4.1-Flash? |
| --- | --- | --- | --- |
| Op count and layout changes dominate the slab, not FLOPs: use few, large, fused programs in one native layout | about 270 ops per layer (12,897 per slab), layout ops about 220 ms of a slab, the 128-row chunk op-bound (14,292 ops in 155 ms); the floor is 100-150 ms per slab against about 805 | 2a: one trace per slab of few, large programs; 2b: per-layer, then per-chunk programs. Activations in bfp8_b TILE from the embedding to the head, with no row-major round trips | yes, model-independent |
| Read each expert's weights once per slab and reuse them for all its tokens | `moe_compute` + combine 320 ms per slab (it streamed the experts per 128-token call before packed routing: 605 ms); the weight floor is 44 ms | the slab MoE (§2.3): expert-major, a balanced per-layer schedule that splits hot experts by columns, a combine with no slices or tilize | yes, and it matters more: its host-tier experts come over PCIe, far slower than DRAM, so one read per chunk and large chunks are required. The kernel takes hidden, intermediate, top-k and the weight format as parameters; the reader of host-tier memory is new |
| The MoE weight read is fixed per slab, so fewer and larger slabs win | today's 2048 / 1024 / 512 + pad plan runs 4 slab passes for a 4K prompt | pad to 2048 slabs | yes, more so with the host tier |
| Keep each token's residual local: no full-width all-gathers for the hyper-connections and norms | gated residual and norms about 143 ms per slab, with 6 all-gathers per layer; collectives 112-134 ms per slab in all | sequence-parallel residual in L1: each chip owns 512 of the 2,048 rows with all 4 × 2,560 columns, 5.6 MB bfp8 per chip, about 47 KB per core. An all-gather before each column-parallel matmul and a reduce-scatter after each row-parallel one, with bfp8 payloads; D3a measures their rate | yes, with mHC (4 streams of 5,120: twice the width, about 94 KB per core in bfp8). Its Sinkhorn normalisation is new compute |
| Dense matmuls need large, well-shaped calls | 632 matmuls at about 50 TFLOPS (63 ms per slab); the owner's 27B prefill reaches 195-290 TFLOPS with tuned `ttnn.matmul` configs | 2a: the projections as a few `ttnn.matmul` calls per layer at M = 2048 with tuned program configs (D3b) | yes |
| Prefill writes the decode's state layout directly | the R6 hand-off adds about 50 ms per request (resident 0.568 vs demo 0.518 s at 1K) | GDN `state_t` / `hist_t` and the PLE ring written by the prefill kernels; the QSA caches shared in place as now | yes: its KV and compressed caches (no GDN state) |
| QSA: dense attention where it is exact; sparse attention reading each selected block once per row tile and once for all heads of a KV head | `sparse_sdpa` 6.8 ms per layer (81 ms per slab) even below 2,048 tokens, where all blocks are selected; the indexer called per 32 rows | dense flash attention below 2,048 tokens; above, a union-masked tile of rows (C1 measures the unions); 6 query heads per chip share one KV head; the indexer split by query rows across chips, with one all-gather of the top-512 lists | yes: its top-512 compressed sparse attention is the same family, and its single KV head serves all 64 heads (more sharing). The 128-token sliding window is plain dense attention |
| GDN: one chunked kernel, conv window included | conv window 0.63 ms per layer (three slice + concat + tilize), the chunk kernel only 0.21 ms | the GDN prefill kernel from the owner's chunked WY kernel and the demo's `ChunkGdn`, with the conv in the kernel | no: V4.1-Flash has no linear attention |
| PLE in one pass per slab | 16 passes of 128 rows, 96 extra all-gathers, about 36 ms per slab | one pass; the n-gram rows gathered on the host once per slab (e3 already batches them) | the host-gather-once principle carries to Engram (48 lookups per token, 110.6 GB on the host) |

### 2.2 The expert layout: expert-parallel (today) or split by intermediate columns

**Prefill: either works.** A 2048-row slab touches every expert, so every chip reads its 354 MB per layer in both layouts.
- The expert-parallel imbalance is in compute only: the busiest chip holds 29% of the token-expert pairs at the median and 47% at worst (§2.3).
- That is 0.4-0.65 ms per layer at 150 TFLOPS, under the 0.92 ms read. It would show at 4096-row chunks; at 2048 it does not.

**Decode: the intermediate split is better.** Each chip computes a quarter of all 10 experts, 2.5 expert-equivalents. Expert-parallel puts
on average 4.19 of a token's 10 experts on the busiest chip (`resident-r3-moe.md`), so the slowest chip does 1.7× the even share.
- That could save about 0.6 ms of the ~8 ms per token.
- It needs a re-laid BF4 cache. That is a one-time job, the same 17 GB per chip, and no second copy.
- It needs a new MoE in the resident decode.
- It is possible only once nothing at serving calls the demo's `moe_compute`, i.e. after 2a.

This is a decode decision for the resident side and not part of this plan. The slab MoE takes the layout as a parameter so it can follow.

### 2.3 Slab MoE on paper: the L1 budget at KCB 40, and the load per expert

**L1 per core with the serving KCB (40, with the resident MTP decode):**
- Worker L1 is 1,460,288 − 40 × 1,024 = 1,419,328 B.
- Less `l1_small` (24,576 B) leaves 1,394,752 B for the allocator per bank. Check: at KCB 24 the open logged 1,411,136 B per bank for
  1,435,712 B of worker L1, `queue24.log`.
- Less R7's persistent L1 of 68,416 B per bank (`p1-r6-bringup-2026-12-03.json` "r7_engine_bringup") leaves **about 1.33 MB per core**.
  The kernel's circular buffers share this with whatever demo L1 tensors are alive at the MoE call. The routing indices and scores are a few KB.
- The demo's own peak op nearly fills this: KCB 48 with the 59.7 KB arena was about 3 KB short in the 131K + levers warm pass. So L1 binds
  the demo's ops, not this kernel, which runs as its own program.

**This kernel's per-core plan** (64-token row blocks; bf4 tiles are 576 B, bf16 tiles 2 KB):

| Buffer | Size | Bytes |
| --- | --- | --- |
| x rows, gathered by token id, K blocks of 8 tiles, double-buffered | 2 × 16 tiles × 2 KB | 64 KB |
| w0_w1 blocks of 8 × 10 tiles (bf4), double-buffered | 2 × 80 × 576 B | 92 KB |
| `silu(gate) × up` for the block, [64, 640] bf16 | 40 tiles × 2 KB | 80 KB |
| w2 blocks of 10 × 10 tiles (bf4), double-buffered | 2 × 100 × 576 B | 115 KB |
| fp32 partial of an output block [64, 320] and its bf16 copy for the write, double-buffered | 2 × (10 × 4 KB + 20 × 2 KB) | 160 KB |
| token ids, scores, work list | | 4 KB |
| **Total** | | **about 515 KB**: about 0.8 MB under the budget, and still about 0.8 MB at KCB 48 |

**Load per expert.** Measured from Ref A''s routing trace (`strata-data/ref/ref-a-quality.routing.pt`: 5 items of 1,000 tokens, 48 layers;
1,000-token windows, the longest the trace has):
- The busiest expert of a layer takes a median of 368 tokens per 1,000 (p90 606, max 836). 4 experts per layer take more than 200 (p90 10).
- The busiest chip holds 29% of a window's token-expert pairs at the median and 47% at the worst. Uniform would be 25%.
- Over 2,048 rows that means hot experts with about 700-1,700 tokens. Such an expert computes about 7-17 GFLOP: 3-8 ms on one core at
  about 2.1 TFLOPS per core (the owner's 250-290 TFLOPS over a 13 × 10 grid).
- So a hot expert must be split over many cores. Split it by output columns, not by token rows, so its weights are still read once:
  - gate/up columns over k cores, then `silu × up` to a shared buffer;
  - down columns over k cores, each reading the whole [T, 640].
  - A per-layer schedule assigns these work units so that every core does about the same FLOPs.

**Time per layer:**
- Weight read: 354 MB at about 384 GB/s, about 0.92 ms. Gathering x reads about 26 MB, and the contribution buffer is written and read
  once (about 2 × 26 MB at the busiest chip's median load), about 0.25 ms in all.
- Compute: the busiest chip's median of about 5,900 pairs is about 58 GFLOP, 0.4-0.6 ms at 100-150 TFLOPS. It overlaps the read.
- Together about 1.0-1.3 ms. Add the existing reduce-scatter (about 0.5 ms) for **about 72-86 ms per slab against 320 ms**.
- The contribution buffer is at most 2,048 × 10 × 2,560 bf16 = 105 MB per chip (about 50 MB at the worst measured chip load).

**Still to measure (RP0, D4):** the per-expert load over 2,048-row windows of the speed prompts. That needs a routing trace of a 32K stream, from
Ref A' with `--routing` on the CPU or from the demo's router on the device.

### 2.4 Why not the owner's pipeline-parallel (PP) prefill
 `pp_prefill.py:1-26` gives each chip the full weights of a quarter of the layers.
- That fits a dense model. For Flash-Next a quarter of the layers is 12 layers × 512 experts = 17 GB per chip. That is a second copy next to
  the expert-parallel layout the decode needs: 34 GB, more than a chip holds.
- Moving decode to the PP layout would read 10 experts × 12 layers per token on one chip at a time: 4× the MoE time per token.
- PP's gain is removing tensor-parallel communication from a compute-bound dense prefill. Here communication is about 112 ms of 805; the
  rest is op structure.
- Its ideas carry over: tuned matmul configs, a chunk program that is the same every tick, state export to the decode's layout.

## 3. Recommendation: Option 2a, its first kernel usable as an Option 1 drop-in

| Milestone | Content | Exit criterion |
| --- | --- | --- |
| **RP0** (1-2 weeks) | **The first measurable step:** D1-D4 and C1; `tt/tools/prefill_blocks.py`, `tt/tools/prefill_probe.py` | the per-block baseline at context 0 and near 30K; the collective rates (D3a) put the SP ↔ TP switches at ≤ 35 ms per slab, and the matmul rates (D3b) at ≥ 150 TFLOPS for our shapes; otherwise re-plan before RP2 |
| **RP1** (3-4 weeks) | Slab MoE kernel (§2.3), first standalone on the device (`tt/tools/slab_check.py moe`: one layer, the demo's BF4 experts in place, a slab's real routing), then optionally as a demo drop-in (`QWEN38_SLAB_MOE=strata`) for an early serving gain | ≤ 1.3 ms per layer plus the reduce-scatter; output against the demo's: PCC ≥ 0.9999, relative error ≤ 1e-2. **Go / no-go for 2a**: with RP0, it shows the slab budget holds |
| **RP2** (4-5 weeks) | Sequence-parallel hyper-connection and norm kernel with the residual in L1; GDN WY prefill kernel writing `state_t` / `hist_t`; PLE in one pass writing the PLE ring | each block against the demo's on the device (tolerance as RP1); the GDN state and PLE ring images against `r6_handoff` applied to the demo's (as R6 step 2) |
| **RP3** (4-5 weeks) | QSA prefill: indexer by query rows across chips; dense flash attention below 2,048 tokens; union-masked attention above; the KV and compressed rows written in place | dense part within 1 ulp of the demo's; sparse part within tolerance; ≤ 80 ms per slab at 32K |
| **RP4** (3-4 weeks) | Our slab program: one trace per slab form (2048 and the padded 2048), `ttnn.matmul` for the projections, the MTP layer's prefill, the engine's prefill path (`--prefill strata`), no R6/R7 hand-off; the demo keeps only its weights and the QSA caches | the acceptance below |
| RP5 (6-8 weeks, only if needed) | 2b: per-layer, then per-chunk persistent programs; bfp8 activations and payloads | ≥ 8,500 tok/s at 32K |

**Order and overlap.** RP2 and RP3 can run in parallel once RP1 has fixed the kernel conventions (L1 arena, circular buffers, trace
capture). RP4 starts with whatever blocks exist and falls back to the demo's ops for the rest, so it measures progress throughout.
2a ends after RP4: about 12-16 weeks.

**Acceptance for the redesign** (the same method as the levers, `docs/tt/evidence/p1-prefill-levers-2026-12-03.json`):
- **Speed:** speed table with the serving run-config at 1K / 4K / 32K reaches the prompt stop line, with the thermal log (start below
  50 C, AICLK window reported). 131K and 262K are not slower than today.
- **Quality:** on the six speed streams, teacher-forced argmax agreement with Ref A' is at least today's (92.2-96.5% demo, 94.9-96.5%
  resident), and the near-tie misses stay within 0.25 nat. G7 GSM8K first 50 stays at least 49/50.
- **Start-up records:** every prefill change changes the prompt state, so the records are made again with `--repeat 2` (the rule in
  `resident-r6-handoff.md` 8.9 applies to prefill changes too). `require` passes.
- **Resources:** no CB clash and no program-cache miss at the serving KCB (40) and at 48, with the resident's arena. Free DRAM after
  captures is reported and not lower by more than 0.5 GB per chip.
- **Switches:** every switch is off by default until its milestone passes. The serving path without the switches stays as today.

**Files:**
- **tt-strata:**
  - New `tt/slab/`: `moe.py`, `hc.py`, `gdn.py`, `qsa.py`, `ple.py`, `program.py` (the slab trace), `kernels/*.cpp`.
  - Tests: `tt/tests/test_slab_*.py` (CPU oracles and fakes) and device tests marked `device`.
  - Tools: `tt/tools/prefill_blocks.py`, `tt/tools/prefill_probe.py`, `tt/tools/slab_check.py`.
  - The engine's prefill path in `tt/engine/engine_resident.py` / `engine_demo.py`. The resident's state formats come from r3-moe
    (`tt/resident/r6_handoff.py`); the resident's own files stay theirs.
  - `docs/tt/prefill-redesign.md` (the as-built record) and evidence JSONs.
- **Demo patches:** only the optional RP1 drop-in hook (`ttnn/moe.py:894`, `:1117-1178`) and the option to skip the demo's slab captures
  once our slab program serves.
- **Not touched:** the pinned tree, `~/tt-metal`, the resident's files, Strata's server.

**DeepSeek V4.1-Flash later.** Nothing here blocks it: new files with the model's sizes as parameters, no tt-metal C++ change, the fabric
configuration (FABRIC_1D) kept, no new weight copy.

What carries over is in the last column of §2.1:
- all the structural principles: few, large programs; one native layout; the local residual; the state written directly;
- the slab MoE with large chunks. The host tier makes one read per chunk necessary, not optional; its reader of host memory is new;
- the QSA attention: its compressed sparse attention is the same family, and its single KV head serves all 64 heads;
- the host-gather-once rule of the PLE, for Engram.

What does not carry: the GDN kernel (no linear attention there). mHC's Sinkhorn normalisation and V4.1's attention projections are new
work in that phase.

**Owner answers (2026-12-04; the plan was approved in plan mode the same day):**
1. A tolerance-level change of the prompt state is accepted, as long as the evals pass (Ref A' agreement, G7, the start-up records
   made again with `--repeat 2`).
2. The RP1 drop-in goes into serving early if the lead judges it right: the rule is that RP1's exit criterion passes and the speed
   table with the drop-in shows a gain, with new records and G7.
3. The decode's expert layout (§2.2) is reviewed later, at a separate review; it is out of this plan.

**Form of the code (owner, 2026-12-04):** the redesign is Python code, like the rest of our engine: `tt/slab/*.py` drives ttnn and
`ttnn.generic_op`, and the device kernels are C++ sources (`tt/slab/kernels/*.cpp`) that tt-metal compiles at run time, as the resident
decode's are. There is no host binary or firmware of our own. The engine keeps Strata's engine rules: started by the server as
`[exe, "--serve", *args]` from the run-config, the line protocol on stdin/stdout, one process, start-up records (ADR-002, ADR-015).

**Amendment, RP1 exit (2026-12-04, after the first device run):** the demo's own slab MoE partial (moe_compute at LoFi, no fp32
accumulation) is 0.020-0.026 (relative) from the fp32 oracle, so "PCC >= 0.9999, rel <= 1e-2 against the demo's output" cannot pass
for any kernel more exact than the demo's. The RP1 accuracy gate is instead, per chip on a real slab: ours no further from the fp32
oracle than the demo's partial (rel and PCC), PCC(ours, demo) >= 0.999, and the kernels against the CPU model of their own arithmetic
(rel <= 4e-3); then, when it serves, Ref A' agreement, G7 and new records as the acceptance says (owner 2026-12-04: the prompt state may
differ if the evals pass). The time gate (<= 1.3 ms per layer) is unchanged. Details: `docs/tt/prefill-rp1-slab-moe.md` §10-11.
