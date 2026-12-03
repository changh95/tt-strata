# Lessons from a bare-metal QB2 engine

2026-12-03, reviewed by the lead. A read-only study: nothing from the source was run, and no device was touched. The prefill side is
also in `docs/tt/prefill-redesign-plan.md` §2.1; this file adds the decode and DeepSeek lessons.

## 1. Source, license, and how to read this

- **Source.** `huggingface.co/apbernalTT/qwen3.8-flash-next-qb2-regen`, commit `7e96a76c` (2026-12-03). It is a bare-metal C++20
  engine (`tt-lab`) with its own BRISC/TRISC/ERISC firmware, for Qwen3.8-Flash-Next on a QuietBox 2. It does not use tt-metal.
- **License.** Apache-2.0, copyright Tenstorrent USA, Inc. (`LICENSE`, `NOTICE`). Its weights are a separate repo under the Qwen license.
- **We take ideas only.** We design our own solutions in our own stack: the pinned tt-metal, `ttnn` ops, our `ttnn.generic_op`
  kernels, and Strata's packs. We do not run or adopt tt-lab, and no file, function or table from it goes into our tree (owner
  decision, 2026-12-03).
- **Its numbers are self-reported.** We reproduced none. Some contradict each other (§4). Here they only show that a mechanism
  exists on the same hardware with a claimed effect. Where we name their mechanism, it is one possible design among others.
- **Each lesson leads with a principle.** Our own measurement must confirm a principle before it drives a design.
- **Paths.**
  - `apb/` = the source's `extra_code/qwen38_flash_next_regen/`. `README` = the source repo's top-level README.
  - `tt-metal/` = `strata-deps/tt-metal` at the pin `v0.83.0-dev20261107` (`0652853d`). Citations marked "verified" were opened.
  - `ev/` = `docs/tt/evidence/`. `plan` = `docs/tt/prefill-redesign-plan.md`. `recon` = `docs/recon/2026-11-11-models.md`.
- **Scale, for orientation only.**
  - Their claims:
    - prompt 8K in 0.78 s, 32K in 2.93 s and 128K in 13.04 s, about 10.0-11.2K tok/s (README:126-134);
    - decode 213 tok/s without drafting (a code comment with no context length, `apb/src/qwen38_engine_decode.h:5`);
    - 270-360 tok/s with MTP-3/4 (README:28).
  - Ours (P1 status, 2026-12-03):
    - prompt 2,062 / 2,254 tok/s at 4K / 32K;
    - a 1-row decode step of 7.5 / 9.6 / 11.2 ms at 1K / 32K / 131K;
    - MTP output 141 / 130 / 109 tok/s at 1K / 4K / 32K.

## 2. Lessons

### L1. Decode time on QB2 is set by synchronous cross-chip rounds, not by bytes

**Principle.**
- A tensor-parallel decode step is a chain of rounds. In each round, every chip waits for the others before it can go on.
- The payloads are a few KB. So a round costs its latency, and a layer costs rounds × latency. The bytes hardly matter.

**Evidence (existence proof).**
- Their decode has 8 rounds per layer:
  - 2 for each of the two gated-residual blocks (`apb/src/qwen38_dec_gr.h:257, 268`);
  - 2 for the mixer (`apb/src/qwen38_dec_gdn.h:260-262`, `apb/src/qwen38_dec_qsa_step.h:667-669`);
  - 2 for the MoE (`apb/src/qwen38_dec_moe.h:199-203`).
- Each round moves 0.2-3.5 KB per chip.
- They claim about 1.6 µs per round over PCIe, against 4.03 µs on their Ethernet ring, for 1.5 KB (`apb/src/qwen38_bm_eth.h:226`).
- They run more rounds per layer than we do. Their gain is a shorter round, not fewer rounds.

**What it explains in our Qwen engine.**
- Decode: one hub round is 5-6.5 µs (`ev/p1-r2-d0-rounds-2026-12-02.json`):
  - send 0.25-0.43 µs;
  - waiting for the 3 peer hubs 2.7-4.4 µs;
  - sum 0.35 µs;
  - multicast 1.5-1.6 µs.
- The hyper-connections alone take 4 rounds per layer at ~5.8 µs, ~23 µs per layer, ~1.1 ms of the 7.5 ms step. The mixer and MoE
  routing add more rounds.
- Each µs cut from a round that runs R times per layer saves R × 48 µs per step. For the 4 hyper-connection rounds, 1 µs off saves
  0.19 ms per step.
- Prefill: not this lesson. Its collectives move MB and are bandwidth-bound (L9).

**What it implies.**
- For every decode design, write down the rounds per layer and their latency. Treat a round like a fixed-cost DRAM read.
- There are three levers in our stack:
  - shorter rounds (L2);
  - fewer rounds: fuse two exchanges into one, or replicate small weights to drop a round, as R2's layout G does (`ev/p1-r2-d0-rounds-2026-12-02.json`, "reading");
  - work that overlaps a round (L11).
- One design option is theirs: each chip computes its own output rows, and a round is a plain all-gather with no sum. It removes the
  hub's sum (~0.35 µs) but not the wait. The wait is the cost to attack.

**Expected gain (estimate).** If rounds fall from ~5.8 to ~2-3 µs at 5-6 rounds per layer: about 0.8-1.1 ms per step, 11-15% at 1K.
This depends on L2.

**DeepSeek V4.1-Flash: high.** Its 40 layers carry the same chain: mHC with 4 streams, tensor-parallel attention, and MoE (`recon:53-57`).
At hidden 5,120 a round still moves only a few KB, so it stays latency-bound.

### L2. A small collective should take the shortest physical path

**Principle.**
- A small round's latency is mostly path length and per-hop forwarding.
- On a 1x4 line, chips 0 and 3 are three hops apart. On QB2, shorter paths exist:
  - the four chips form a ring;
  - every chip also sits on PCIe.

**Evidence.**
- Their small collectives (≤ 4 KB) are one-shot writes from each chip into the other three chips' L1 over PCIe peer-to-peer. A
  sequence word written after the payload marks arrival (`apb/src/qwen38_dec_noc.h:26, 348-418`).
- The peer windows come from the driver's `MAP_PEER_BAR` ioctl (`apb/src/tt_backend.cpp:1342-1368`).
- Larger payloads go over Ethernet. Their measured crossover is 4 KB (`apb/src/qwen38_bm_fw.h:87`).
- Their Ethernet code requires a 4-chip ring with 2 links per neighbour and uses both directions, so the worst case is 2 hops
  (`apb/src/tt_backend.cpp:2222-2303`, `apb/src/qb2_eth.h:4-12`).

**What it explains in our Qwen engine.**
- T2 is that ring: 2 links on each of 0-1, 1-2, 2-3 and 3-0 (`ev/t2-c1-2026-12-01.json:25-30`).
- We open it as the line 0-1-2-3 (`ev/t2-c5-2026-12-02.json:4`). The 3-0 links carry nothing.
- The "peers" part of our hub round (2.7-4.4 µs) is the fabric path.
- Prefill collectives use the line too, so the ring would also add bandwidth there.

**Options in our stack.** Measure all of them with one round microbenchmark (payload 64 B-4 KB, line vs ring vs PCIe) before choosing.
1. **Ring fabric.**
   - Available in the pin:
     - `FabricConfig::FABRIC_1D_RING` exists (verified: `tt-metal/tt_metal/api/tt-metalium/experimental/fabric/fabric_types.hpp:23`);
     - mesh descriptors can mark a dimension `RING` (verified syntax: `tt-metal/tt_metal/fabric/mesh_graph_descriptors/16x8_quad_bh_galaxy_torus_xy_graph_descriptor.textproto:6`);
     - the pin's `p300_x2` descriptor is a 2x2 mesh (verified: `p300_x2_mesh_graph_descriptor.textproto:6`).
   - To verify:
     - a 1x4 ring descriptor on T2;
     - the demo's fixed `FABRIC_1D` (`docs/tt/tt-metal-pin.md:25`);
     - the resident hub's routes on a ring.
2. **PCIe peer-to-peer writes from a kernel.**
   - Available in the pin:
     - the ioctl is declared in the driver header (verified: `tt-metal/tt_metal/third_party/umd/tt-kmd-lib/src/ioctl.h:27, 235-250`), but nothing in UMD calls it (verified by search);
     - kernels can address the PCIe tile with `NOC_XY_PCIE_ENCODING` (verified: `tt-metal/tt_metal/hw/inc/internal/tt-1xx/blackhole/noc/noc_parameters.h:362`; used in `tt-metal/tt_metal/impl/dispatch/kernels/cq_dispatch.cpp:138`);
     - our host-read bench already reads host memory from Tensix cores (`docs/tt/host-t2.md`, E2).
   - To verify:
     - a fixed TLB window on each destination chip that maps a hub core's L1 and that UMD never reuses;
     - peer-to-peer through this host's translating IOMMU (`DMA-FQ`, `host-t2.md:3`);
     - that a flag written after the payload is never seen before it;
     - the latency.
3. **Fewer hops on the line.** Place the exchange so the farthest pair is not on the critical path. This is the weakest option.

**Expected gain.** Unknown until measured. If a round drops from ~5.8 to ~2-3 µs, see L1.

**DeepSeek: high.** It has the same rounds, over 40 layers. There is one caveat for PCIe:
- the host tier streams experts over the same x4 links (7.2 GB/s per chip, `host-t2.md:32`);
- small peer writes may queue behind that stream;
- so measure round latency under host-tier load before rounds go over PCIe.

The ring does not compete with the host tier.

### L3. Selection work on the serial path must not grow with context

**Principle.**
- In sparse-attention decode, scoring the blocks is wide parallel work.
- Picking the top-k is easily left on one core per row, and its cost grows with the number of blocks.
- That serial part decides how the step grows with context.

**Evidence.**
- Their decode scores blocks as an FPU matmul over transposed 16-block BF16 strips.
- It then runs an exact radix select across workers: 64 bins of 144 B, with an early exit when a digit is uniform. They claim
  12-18 µs per layer at 32K-128K (`apb/src/qwen38_dec_qsa_idx.h:4-6, 94`).
- For several verify rows, different cores select different rows in parallel (`apb/src/qwen38_bm_qsa_idx.h:260, 441, 1182`).
- Their decode speed is about flat from 1K to 128K, with MTP (README:126-134).

**What it explains in our Qwen engine.**
- At 32K our scores are done at 12.7 µs. The top-512 selection then takes ~104 µs more, per row (`ev/p1-r6-bringup-2026-12-03.json:931`).
  Scoring is already fast; selection is the cost.
- With 2 verify rows, the QSA layer adds ~152 µs at 32K, ~1.8 ms per step, mostly the per-row selection (`:932`).
- R4.3e measured selection at 25 / 78 / 139 µs per layer at 2K / 131K / 262K (`ev/p1-r4-qsa-2026-12-03.json:1204`).
  - The chip split is on at 131K but not at 32K: 8,013 blocks, under the 8,192-block switch (`ev/p1-r6-bringup-2026-12-03.json:359`).
- The 1-row step grows from 7.5 ms at 1K to 9.6 ms at 32K.

**Options.** All must give exactly the reference block set.
- A histogram (radix) select spread over many workers by block range and merged by prefix. Per worker, the cost is about
  blocks / workers + passes × bins.
- Lower the chip-split threshold so that 32K is split too. This is cheap to measure.
- One selection pass for all verify rows, each row with its own counts.
- Start from the previous token's cutoff, because top-512 sets change little between tokens. This is our idea, not theirs, and needs a
  proof of exactness.

**Expected gain (estimate).** Selection from ~104 to ~20 µs per layer at 32K would save ~1.0 ms per 1-row step (9.6 → ~8.6 ms) and
~1.8 ms per 2-row step.

**DeepSeek: high.** V4.1-Flash has top-512 compressed sparse attention in all 40 layers, and contexts up to 1M (`recon:56`). A serial
selection would grow with context in every layer.

### L4. Expert work should be balanced by construction

**Principle.**
- With expert-parallel MoE, a token's experts land unevenly on the chips, and the step waits for the busiest one.
- If every chip holds a fixed share of every expert, every chip reads the same bytes for every token.

**Evidence.**
- Each of their chips holds 160 of every expert's 640 intermediate columns (`apb/src/qwen38_fw.h:55`).
- In decode, gate/up are split by columns and down by output rows. Each chip reads 10 strip pairs per selected expert, spread over its
  8 banks (`apb/src/qwen38_dec_weights_moe.h:21-22`; "zero-imbalance", `apb/src/qwen38_dec_moe.h:6`).
- Prefill and decode read the same single copy (`apb/src/qwen38_pf_weights.h:6`).
- The price is two small all-gathers per layer: SwiGLU outputs at 3.5 KB per chip and output rows at 1.3 KB per chip
  (`apb/src/qwen38_dec_moe.h:199-203`).

**What it explains in our Qwen engine.**
- We are expert-parallel: 128 whole experts per chip, in the demo's BF4 layout, read in place by the resident's MoE cores
  (`docs/tt/resident-r3-moe.md`).
- Decode: the busiest chip gets on average 4.19 of a token's 10 experts, against 2.5 for an even split (plan §2.2). Its MoE cores
  have all their blocks 27.8 µs after the routing record (`resident-r3-moe.md:36`).
- Prefill: the busiest chip holds 29% of the token-expert pairs at the median and 47% at worst (plan:170). At 2048-row slabs this stays
  under the weight read (plan §2.2).

**Options.**
- Split every expert by intermediate columns. This needs:
  - a re-laid BF4 cache: the same 17 GB per chip, because a second copy does not fit (plan:191);
  - a new resident MoE;
  - no serving path that still calls the demo's `moe_compute` (plan §2.2).
- Keep expert-parallel and replicate the hottest experts on a second chip. This costs memory, and routing is skewed (plan:169).
- Keep expert-parallel in prefill only, where the read dominates.

**Expected gain (estimate).** About 0.6 ms of a ~8 ms decode step (plan §2.2). In prefill: none at 2048-row slabs, some at 4096.

**DeepSeek: high.**
- Top-6 of 384 experts on 4 chips puts 2.81 experts on the busiest chip against 1.5 even, 1.87×. This is our Monte Carlo with uniform
  routing; real routing is more skewed.
- With a host tier, a split expert is pulled over all four x4 links at once: 5.0 MB per chip of a 19.9 MB bfp4 expert (`recon:66`).
  An expert-parallel miss puts all of it on one chip's 7.2 GB/s link: ~2.8 ms against ~0.7 ms. This holds only if the four links
  add up, which is not measured (`host-t2.md:33-34`).
- The intermediate size 2,304 splits cleanly into 4 × 576 = 4 × 18 tiles.

### L5. Weight-stream rate is set by reads in flight per bank and by the distance to the bank

**Principle.**
- Decode at batch 1 is a weight stream from 8 GDDR6 banks.
- A bank reaches its peak only with enough reads in flight.
- Short NoC paths make each read in flight cheaper to keep.

**Evidence.**
- Their decode uses 112 of 120 cores as readers, 14 per bank. Each reader:
  - sits near its bank;
  - reads through the bank's nearest of its three NoC endpoints;
  - double-buffers;
  - computes on what it reads.
  
  Sources: `apb/src/qwen38_dec_rt.h:137-160`, `apb/src/tt_backend.cpp:3926-3941`.
- They claim 466-476 GB/s per chip, 58-60 GB/s per bank (`apb/src/qwen38_runtime.h:102`, `apb/src/qwen38_dec_head.h:4`).

**What it explains in our Qwen engine.**
- Our 32 streamers (4 per bank) reach about 48-53 GB/s per bank, about 384 GB/s per chip (`resident-r3-moe.md:36-37`).
- One 2-row MoE test ran at 42.6 GB/s per bank (`ev/p1-r6-bringup-2026-12-03.json:489`).
- Bank priority already showed the effect of ordering: 31.5 → 27.8 µs (`resident-r3-moe.md:36-37`).

**Constraint in tt-metal.**
- Each bank has three NoC endpoints (verified: `tt-metal/tt_metal/soc_descriptors/blackhole_140_arch.yaml:11-21`).
- tt-metal reaches DRAM through one fixed endpoint per bank and NoC, its "views" (verified: `:23-36` and the views after it).
- The source states that tt-metal's DRAM firmware turns the other endpoints off for DRAM access (`apb/src/tt_backend.cpp:1373-1379`).
  To verify on our firmware.
- So "the nearest of three endpoints" is not open to us.

**What is open:**
- readers placed close to the view endpoint;
- more reads in flight per bank;
- more readers per bank;
- larger contiguous reads;
- no other traffic on a bank's path during its stream.

**Expected gain (estimate).** 53 → 58 GB/s per bank is ~9% of the streaming time, perhaps 0.3-0.5 ms per step. First measure: a
bank-rate sweep over readers per bank × reads in flight × read size × reader position.

**DeepSeek: high.** It has 16.13B active parameters per token (`recon:53`), so its batch-1 decode is even more a weight stream. Any
expert that comes from the host tier makes the on-chip share more precious.

### L6. Verify rows must share weight reads and serial passes

**Principle.**
- A weight block read once can serve every row.
- The Tensix matmul handles a group of 8 rows in about the time of one.
- So, up to 8 rows, a verify step should cost about one step plus the truly per-row parts: the expert union, attention and
  selection.

**Evidence.**
- Their multi-row engine reads each weight strip once for up to 32 rows, in groups of 8 (`apb/src/qwen38_bm_mvmul.h:4-7`).
- The MoE builds the union of the rows' experts and reads each unique expert once (`apb/src/qwen38_bm_moe.h:4-6`).
- A GDN state slice is loaded once for all of a user's rows (`apb/src/qwen38_bm_gdn_sfpu.h:5-6`).
- Claimed effect: 213 → 270-360 tok/s with MTP-3/4, on greedy, low-entropy prompts (`apb/src/qwen38_engine_decode.h:5`, README:28).

**What it explains in our Qwen engine.**
- Our 2-row step costs ~1.45× the 1-row step (P1 status).
- At 1.70×, the K=1 loop gained only ~1.03× (`ev/p1-r6-bringup-2026-12-03.json:432`). The added time per layer came from:
  - the 2-row hyper-connection paths;
  - the GDN recurrence;
  - the per-row selection (`:432`).
- The per-row selection alone is ~1.8 ms per step at 32K (`:932`, L3).
- MTP output is 141 / 130 / 109 tok/s at 1K / 4K / 32K, against 127 / 115 / 101 tok/s without MTP (`ev/p1-r6-bringup-2026-12-03.json:838`).

**What it implies.**
- Target a 2-row step of ≤ 1.2×. Only the expert union (~1.9× the routed bytes for two tokens) and per-row attention should grow.
- With a cheap verify, longer drafts (K = 2-3) become worth measuring. At K = 1 the gain is capped at 2 tokens per step.

**Expected gain (estimate).** 1.45 → 1.2× gives about +15% MTP output at alpha ~0.77 (`ev/p1-r6-bringup-2026-12-03.json:611`).
For example, 141 → ~160 tok/s at 1K.

**DeepSeek: high.** Its drafter is DSpark, not MTP (`recon:58`). Verification is still a multi-row backbone step, and each verify row
adds up to 6 experts to the union.

### L7. Prefill time is set by op count and layout conversions, not FLOPs

**Principle.** A slab made of many small ops spends its time in per-op fixed costs, in layout conversions between ops, and in DRAM
round trips between them. FLOPs are a small part.

**Evidence.**
- They run one device command per 4,096-token chunk, covering all 48 layers, the head and the MTP layer
  (`apb/src/brisc_qwen38_prefill.cpp:322-430`, `apb/src/qwen38_engine_ops.h:76-86`).
- Matmuls read and write activations in one blocked BFP8 format (`apb/src/qwen38_pf_mm.h:4-10`).
- QSA prep has no transposes between steps (`apb/src/qwen38_pf_qsa_prep.h:80`).
- Their 32K prompt takes 2.93 s (README:131), about 183 ms per 2,048 tokens.

**What it explains in our Qwen engine.**
- A slab is ~805 ms at context 0 and ~0.85 s on average over 32K (plan:24-46, `prefill-outlook.md` §2):
  - 12,897 ops per slab, ~270 per layer;
  - layout ops ~220 ms;
  - the floor is 100-150 ms.
- Two examples (`prefill-outlook.md:53, 56`):
  - the MoE combine runs in 4 blocks of 512 rows per layer, each a Slice + Tilize + reduce: 156 ms per slab;
  - the GDN conv window is 3 × (Slice + Concat + Tilize) at 0.63 ms per layer, while the chunk kernel itself takes 0.21 ms.

**What it implies.**
- Their ~183 ms per 2,048 tokens falls inside our own estimates for Option 2a (200-270 ms per slab) and 2b (150-200 ms, plan:75-76, 88-97).
  It shows the floor is reachable on this hardware. It is not a promise for our stack.
- The plan already holds this principle (plan:119). One rule follows for every new kernel: consume and produce the layout its
  neighbours use.

**DeepSeek: high.** tt-metal's V4 prefill (`deepseek_v3_d_p`) runs eagerly, with no trace (`recon:71-72`). Op count will dominate in
the same way. Plan the DeepSeek prefill as few large programs from the start.

### L8. Keep the residual stream local: shard row-wise work by sequence

**Principle.**
- Hyper-connection mixing and norms work row by row.
- Replicating them on all chips multiplies their work and DRAM traffic by 4, and all-gathering full-width rows costs bandwidth.
- Owning a quarter of the rows per chip divides both.

**Evidence.**
- Their prefill reduce-scatters after each row-parallel matmul and runs the gated residual on T/4 rows per chip
  (`apb/src/qwen38_pf_gr.h:134-138, 291`).
- The 4-stream residual of those rows stays in L1, 192 KB per core, through the block. They claim this removes 5.55 GB of DRAM
  traffic per chunk (`apb/src/qwen38_pf_gr_fused.h:4-6`).

**What it explains in our Qwen engine.** Hyper-connections and norms take ~143 ms per slab, with 6 full-width all-gathers per layer.
Collectives take 112-134 ms per slab (plan:27, 122).

**Options.**
- Keep a sequence-parallel residual in L1: all-gather before each column-parallel matmul, reduce-scatter after each row-parallel one.
  This is the plan's choice (plan:122).
- Keep tensor-parallel columns and all-reduce small per-row statistics instead of rows (the plan's earlier Option 1 item).
- D3a measures the collective rates that decide between them.

**DeepSeek: high.** mHC has 4 streams of 5,120 and 20 Sinkhorn iterations per mixing (`recon:57`). That is more row-wise work, at
twice the width.

### L9. Data that crosses chips or DRAM should be in the smallest format the math allows

**Principle.** When collectives and DRAM round trips are bandwidth-bound, halving the bytes halves their time.

**Evidence.**
- BFP8 activations into and out of prefill matmuls, "1.88× less DRAM write" (`apb/src/qwen38_pf_mm.h:8-9`).
- FP8-E4M3 SwiGLU values before the MoE all-gather, on layers ≥ 1 (`apb/src/brisc_qwen38_prefill.cpp:381`, `apb/src/qwen38_pf_sfpu.h:319-331`).
- A reduce-scatter that sends each chip only its own T/4 slice, claimed 6.0 → 1.5 ms per chunk (`apb/src/qwen38_pf_moe_full.h:142`).
- A BFP8 KV cache in 4-token blocks of 2,176 B (`apb/src/qwen38_fw.h:47`).

**What it explains in our Qwen engine.**
- Collectives take 112-134 ms per slab, and the MoE reduce-scatter ~24 ms per slab (plan).
- The plan already uses bfp8_b TILE activations end to end (plan:119).

**Caution.**
- Their accuracy evidence is thin (§4). Every format cut must pass our per-block gates (relative error, PCC) and Ref A'.
- ttnn collectives on `bfloat8_b`: to verify.

**Expected gain (estimate).** Up to half of the bandwidth-bound collective time, ~30-50 ms per slab.

**DeepSeek: medium.** The bytes argument holds at hidden 5,120. Its low-rank (MLA-style) attention and its Sinkhorn mixing may be more
sensitive to activation precision; this needs measuring.

### L10. A cost that is fixed per chunk favours fewer, larger chunks

**Principle.** If every chunk reads every expert once, that read is a fixed cost per chunk. Larger chunks spread it over more tokens.

**Evidence.**
- They prefill in 4,096-token chunks (`apb/src/qwen38_engine_ops.h:17`, `apb/src/qwen38_pf_fw.h:23`).
- They reuse each BFP4 expert strip across 128 tokens inside the grouped MoE, "~1.85× fewer weight reads" (`apb/src/trisc_moe.h:5`).
- They also pad every prompt to a multiple of 2,048, so a 1K prompt costs 2,048 rows (`apb/src/qwen38_engine_ops.h:17`).

**What it explains in our Qwen engine.**
- The plan's slab model has a fixed MoE read of 55-60 ms per slab and already pads to 2,048 (plan:65, 69).
- At 4,096 rows, the read per 2,048 tokens would halve, about −28 ms (estimate), if L1 and DRAM allow it at 131K allocated.

**DeepSeek: high.**
- Its routed experts are 384 × 19.9 MB per layer in bfp4 (192 per layer in the Coder pack; `recon:60, 66-68`), partly in a host tier at
  7.2 GB/s per chip.
- Each chunk reads them again, so the chunk size sets the host-tier traffic.

### L11. Hide fixed latencies behind independent work

**Principle.** A round or a serial step leaves the DRAM banks idle unless the next reads were issued before it. Idle bank time during
rounds is the budget for overlap.

**Evidence.**
- Their decode issues the next phase's weight reads before it waits on a round (`apb/src/qwen38_dec_gr.h:139`; the layer loop
  `apb/src/brisc_qwen38_decode.cpp:568-613`).
- It computes the top-10 softmax while helpers already stream gate/up (`apb/src/qwen38_dec_moe.h:96, 186`).
- Prefill starts layer 0 before the host has uploaded the n-gram rows (`apb/src/qwen38_pf_dev.cpp:364`).

**What it explains in our Qwen engine.**
- A 5.8 µs round with 8 idle banks at ~53 GB/s leaves ~2.5 MB of reads unissued.
- Our MoE routing chain (`resident-r3-moe.md:34-35`): the router matmul ends at 1.64 µs after the x multicast, the record reaches the
  MoE cores at 8.56 µs, and the weights at 10.65 µs.
- Routed experts cannot be fetched before routing, but dense weights and the next layer's first blocks can.

**What to do.**
- Draw a per-layer timeline of bank busy time against rounds.
- Issue each phase's first blocks before the round in front of it, where L1 allows.

**DeepSeek: high.** The host-tier stream must run without gaps. Link time left idle is bandwidth that DRAM cannot make up.

### L12. State that every step reads and writes should live where it is used

**Principle.** State that every step reads and writes in full costs DRAM bandwidth and puts latency on the critical path. If it fits
in L1 next to its users, it costs neither.

**Evidence.** Their decode keeps the GDN state of all 36 layers (28 MB per chip) and the conv history in L1: 248 KB on each of 112
cores (`apb/src/qwen38_dec_gdn.h:5-6`).

**What it explains in our Qwen engine.**
- Our GDN state is 28.3M fp32 elements (`ev/p1-r6-bringup-2026-12-03.json:133`), ~28 MB per chip.
- If each step reads and writes it in DRAM, that is ~57 MB per chip per step: ~0.15 ms at 384 GB/s, plus its latency.
- L1 already holds the streamer rings, KCB 40 and R7's arena (plan §2.3, L1 budget).
- To verify: how much of the state access is on the critical path today.

**Expected gain (estimate).** At most ~0.15 ms per step (~2%). Low priority.

**DeepSeek: low.** V4.1-Flash has no linear attention (plan §2.1). Its per-step state is the KV and compressed caches, which grow with
context and stay in DRAM.

### L13. Prefill should leave every state in the decode's layout

**Principle.** A hand-off that converts or copies state costs time on every request. If prefill writes the decode's layout, the
hand-off is a pointer.

**Evidence.**
- Their prefill packs the KV blocks and index keys straight into the decode layout (`apb/src/qwen38_pf_qsa_prep.h:6-8, 24`).
- It switches to decode in ~1 ms with no state copy (`apb/src/qwen38_pf_handoff.h:4-8`).

**What it explains in our Qwen engine.** The R6 hand-off adds ~50 ms per request. Option 2a removes it (plan:98, 124).

**DeepSeek: medium.** tt-metal's V4 prefill has its own cache layouts. Choose the decode layout first, then make the prefill write it.

### L14. Lookups that depend only on token ids should run ahead of the device

**Principle.** An n-gram embedding lookup needs only token ids. The host can do it before the device needs it, so it should never sit
on the device's path.

**Evidence.**
- Their 26.8 GiB n-gram table lives in host RAM (README:96, 155).
- In prefill, a host thread looks up a chunk's rows while the device switches image and runs layer 0 (`apb/src/qwen38_engine_ops.h:45-53`).
- In decode, the lookup overlaps layer 0 (`apb/src/qwen38_engine_decode.h:52-59`).

**What it explains in our Qwen engine.**
- The PLE runs in 16 passes of 128 rows, with 96 extra all-gathers, ~36 ms per slab (`prefill-outlook.md:58`).
- The plan moves to one pass, with the host gather done once per slab (plan:127).

**DeepSeek: high.**
- Engram does 48 lookups per token on layers 1 and 14, into a 110.6 GB table on the host (`recon:57-58, 61`).
- Its gather must run ahead of the device and overlap with it.
- It shares host memory and PCIe with the expert tier.

### L15. Fast kernels come from a fast check loop

**Principle.**
- Speed work is many small changes.
- Each change is cheap to check only if it has two things:
  - a microbenchmark of its primitive;
  - a host model that is bit-exact on the device's arithmetic.

**Evidence.**
- Every firmware primitive has a bit-exact host proxy (`apb/src/qwen38_check_ops.h:4-5`), compiled with `-ffp-contract=off`
  (`apb/rules.py:41-47`).
- There are micro-gates for round latency and DRAM rate (`apb/src/qwen38_dec_check.cpp:63-105`, `apb/src/brisc_qwen38_decode.cpp:162-230`).
- A static model checks the cross-core protocols for deadlocks and races (`apb/tools/collectives.py:5-28`).

**What it explains in our Qwen engine.**
- R3's `fn_moe.py`, with bit-level mirrors and 15 tests (`resident-r3-moe.md`), is this practice.
- What we lack: standing microbenchmarks for the round latency (L2), the bank rate (L5) and the selection time (L3).

**DeepSeek: high.** Every DeepSeek kernel is new: MLA-style attention, mHC with Sinkhorn, Engram, and DSpark.

## 3. Summary

Priority: P1 = do or measure next; P2 = after the P1 results; P3 = only if timelines show it.

| Lesson | Qwen decode | Qwen prefill | DeepSeek | Priority | Prerequisite |
| --- | --- | --- | --- | --- | --- |
| L1 rounds, not bytes | yes: ~1.1 ms/step in HC rounds alone | no (bandwidth-bound) | high | P1 | round count per layer per design |
| L2 shortest path for small rounds | yes: the "peers" 2.7-4.4 µs of each round | yes (ring bandwidth) | high (PCIe shares links with the host tier) | P1 | microbench line / ring / PCIe; 1x4 ring descriptor; MAP_PEER_BAR + TLB window |
| L3 selection off the serial path | yes: ~104 µs/row/layer at 32K | yes (indexer per row block) | high | P1 | exactness test against the oracle indexer |
| L4 experts balanced by construction | yes: ~0.6 ms/step | small at 2048 | high (also the host tier) | P2 | after Option 2a; re-laid BF4 cache |
| L5 reads in flight per bank | yes: 53 → ~58 GB/s per bank | yes (MoE read) | high | P2 | bank-rate sweep |
| L6 verify rows share reads | yes: 1.45× → ≤ 1.2× | no | high (DSpark verify) | P1 | per-phase 1-row vs 2-row timeline |
| L7 op count, not FLOPs | no | yes: the main gap | high | P1 (the plan) | plan RP0 D1 |
| L8 residual local, sequence-sharded | no | yes: ~143 ms of HC + norms | high (mHC) | P1 (the plan) | D3a collective rates |
| L9 smallest format across chips / DRAM | small | yes: CCL 112-134 ms | medium | P2 | per-block numerics gates |
| L10 fewer, larger chunks | no | yes: ~−28 ms per 2K tokens at 4096 | high | P3 Qwen / P1 DeepSeek | L1/DRAM budget at 131K |
| L11 hide latencies | yes | yes | high | P2 | per-layer bank timeline |
| L12 state where it is used | small (≤ 2%) | no | low | P3 | timeline of state access |
| L13 prefill writes the decode layout | no | yes: ~50 ms/request | medium | P1 (the plan) | Option 2a |
| L14 token-id lookups run ahead | small | yes: PLE ~36 ms | high (Engram) | P2 | one-pass PLE |
| L15 fast check loop | yes | yes | high | P1 | standing microbenchmarks |

## 4. Mechanisms we do not adopt, and why

- **Bare-metal firmware and their own driver layer.**
  - We would lose tt-metal's profiler, traces, collectives, the demo's prefill and upstream fixes.
  - It cannot share the chips with tt-metal: it takes UMD's chip lock (`apb/src/tt_backend.cpp:1072-1078`), and switching back needs a
    chip reset (`:2246-2250`).
  - Owner decision: our stack only.
- **Their own Ethernet firmware on the second ERISC instead of tt-metal's fabric.** It refuses to run beside the fabric router, and
  Ethernet-core handling is a known risk area for us (`docs/tt/ethernet-r15.md`). Use tt-metal's fabric, its ring configuration
  included, and measure.
- **Re-enabling all DRAM endpoints behind tt-metal** (`apb/src/tt_backend.cpp:1373-1410`). It conflicts with the endpoint views
  tt-metal's DRAM firmware sets up (`tt-metal/tt_metal/soc_descriptors/blackhole_140_arch.yaml:23-36`).
- **Programming PCIe iATU regions from user space** (their legacy-driver path, `apb/src/tt_backend.cpp:1301-1340`). If we use
  peer-to-peer at all, it goes only through the driver's `MAP_PEER_BAR`.
- **The data-movement core issuing Tensix instructions directly** (`apb/src/fw.h:64-73`). This is outside tt-metal's kernel model;
  our compute runs on the TRISCs.
- **Their weight format and quantization** (TTQ, round-to-nearest from the HF BF16 checkpoint; README:88-99). We use Strata's packs
  through our own converter, and the weight pipeline stays source-agnostic (`docs/agent-memory/model-scope.md`).
- **Their precision shortcuts, unless our gates pass them:**
  - BFP8 dense weights at LoFi fidelity in decode (`apb/src/qwen38_dec_mvmul.h:5`);
  - FP8 MoE activations (`apb/src/brisc_qwen38_prefill.cpp:381`);
  - a BF16 residual stream in prefill (`apb/src/qwen38_pf_gr_p1.h:26`).
  
  Their quality evidence is GSM8K 10/10, STEM 6/6 and tool calls 3/3 (README:138-141). No perplexity or KL figure is published.
- **Their numbers as our targets or predictions.** They contradict each other:
  - the headline is 10.3-15.0K tok/s (README:27), while the table gives 9.5-11.2K tok/s for ≥ 8K and ~4.5K at 1K;
  - a code comment says "B=8 900+ t/s" (`apb/src/qwen38_engine_decode.h:5`), while the README gives 359-439;
  - MTP rates come from greedy, low-entropy prompts.
  
  The prebuilt binary is not tied to the published source. Our stop line stays ours.
- **Their code.** Apache-2.0 would allow reuse with notice, but the owner chose ideas only. We write our own.
