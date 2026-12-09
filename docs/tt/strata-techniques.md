# Strata's system techniques: a catalog for a Tenstorrent engine (draft, 2026-12-06)

**Purpose.** The owner wants an engine on the tt-lab base (a bare-metal engine by a Tenstorrent colleague, used with permission) that
applies Strata's system techniques. Its order (owner, 2026-12-06): **Qwen3.8-Flash-Next first** (tt-lab already runs it), on T2 and then
on T1; **DeepSeek V4.1-Flash after**. It runs Strata's models: the ISTA-DASLab packs and the expert-pruned Coders (§8). This note lists
Strata's techniques, ranks each for the three targets, and states what each needs from the device engine underneath. It is the
requirement list for judging tt-lab as a base (prefill3 evaluates tt-lab itself).

**Sources and conventions.** Strata's docs and source in this repository (`docs/`, `src/`, `serve/`), read only; file:line throughout.
Every Strata number was measured on a CUDA or HIP GPU, named with it; none comes from Tenstorrent. T2 / T1 lines are measured facts with
their source, or our arithmetic marked "estimate". Strata runs DeepSeek in its own engine (`src/dsv41`, "ds4") and Qwen in the main
engine (`src/core`, `src/program`, `src/prefill`); the two share ideas, not code. A bare `ds4_*` file name is in `src/dsv41/`.

## 0. The targets and the models, the facts used

- **T2** (QuietBox 2): 4 Blackhole chips (2 p300c cards), 32 GB DRAM each (128 GB), an Ethernet ring between them. Each chip on PCIe Gen4
  x4: a chip's Tensix cores read pinned anonymous host memory at **7.16-7.2 GB/s** (91% of the link), and all four chips at once reach
  **28.65 GB/s** (measured in Q-L B0, `docs/tt/expert-tier-lab.md` §1; 1 core saturates each chip). Host: Ryzen 7 9700X (8 cores, Zen 5),
  **249 GB RAM** as 4 x 64 GB DDR5 at 3,600 MT/s, two DIMMs a channel: 57.6 GB/s peak, ~40 GB/s read with 14 processes (lower bound) and
  ~48 GB/s aggregate under concurrent 4-chip device pulls + Qwen Q2_0 CPU lane (B3-0, `docs/tt/expert-tier-lab.md` §4.3); NVMe not
  measured. IOMMU translating (DMA-FQ): read-only pins of anonymous `MADV_HUGEPAGE` memory work up to **16 GiB a chip** and
  **4 x 16 GiB (64 GiB total)** at once, including IOVAs above 4 GiB and across 4 GiB multiples, verified at **28.64 GB/s** with 0 AER
  (Q-L §1.7, `docs/tt/expert-tier-lab.md` §1.7); a pin of a private file mapping livelocked the kernel (`docs/incidents/2026-12-02.md`),
  so a host tier must be anonymous (or shared) memory the process wrote; tt-metal's pinned-upload cache stays off in serving. Core 0 is the
  OS's and the server's: 7 cores (+ siblings) for the engine.
- **T1:** one p150a, 32 GB DRAM, PCIe Gen5 x16 in a desktop with an RTX 5090 (`docs/phases.md`). Not brought up: its host read rate is
  predicted at ~57 GB/s from the two links measured so far (`docs/tt/host-t2.md`, "For T1"; a prediction), its RAM is not known.
- **Qwen3.8-Flash-Next** (`CLAUDE.md` model facts): 48 layers (36 GDN, 12 QSA), 512 experts top-10 + shared, MTP layer. One expert is
  2,764,800 B in bfp4_b whatever the pack (the device re-encodes it): all experts 67.95 GB (69.36 GB with MTP). tt-lab's set is 70 GiB on
  the device plus a 26.82 GiB (28.8 GB) IQ4_NL n-gram (PLE) table loaded into resident anonymous RAM at open by Q-L A1 (`PleTableMemory`,
  `docs/tt/lab-convert.md`). KV: 13 attention layers (12 + MTP) x 2,048 B a token in
  bf16 = 26.6 KB a token (7.0 GB a user at 262K); Strata's int8 KV is 13 x 1,056 B = 13.7 KB a token (3.6 GB at 262K). GDN state 113 MB a
  user (fp32).
- **DeepSeek V4.1-Flash** (`docs/recon/2026-11-11-models.md:47-75`): 40 layers, hidden 5120, 384 experts top-6 + shared, intermediate
  2304. 15,360 experts: 8.85 MB each in the 2.00 bpw pack (136 GB), 19.91 MB in bfp4_b (305.8 GB). Dense ~8.2 GiB bfp8_b. Engram 111 GB
  (IQ4_NL). DSpark drafter 8 GB. KV ~890 B a token. Blackhole has no tile format that holds the packs' IQ codes.
- **Budgets (estimates):**
  - *Qwen on T2:* 70 GiB of weights leave ~45-50 GB of device DRAM for KV, state and work: about 7 users at 262K in bf16, about 13 in
    int8 (14 / 26 at 131K).
  - *Qwen on T1:* ~7 GiB of non-expert weights and ~2 GiB of work leave ~22 GiB for experts and KV: about 8,000 of 24,576 experts
    (33%) with a short KV; the Coder (12,288 experts, 34 GB in bfp4) about 65-70%.
  - *DeepSeek on T2:* ~105-110 GB holds ~5,300-5,500 bfp4 experts (35%); 240 expert uses a token; the cold rest is 88 GB at 2.00 bpw or
    200 GB in bfp4, and with Engram (111 GB) the bfp4 form fits 249 GB only if Engram stays on the SSD (as Strata keeps it).

## 1. Value by target

H = high, M = medium, L = low, n/a = does not apply. The section number points to the entry.

| Technique (§) | Qwen T2 | Qwen T1 | DeepSeek T2 | Why, in one line |
| --- | --- | --- | --- | --- |
| Conversation checkpoints, prompt-cache tail, message boundary, parking, SAVE / RESTORE (4.3) | **H** | **H** | M (4.2) | agent turns re-read their whole prompt today: our resident engine reuses nothing (`tt/engine/engine_resident.py:412`, prefix_reused 0) |
| Paged KV, int8 KV, KV streaming over a host copy, elastic KV (4.3) | **H** | **H** | L | 131K-262K for several users; on T1 KV competes with expert slots |
| Batching: one row a user, weights read once (6.3) | **H** | M | M | aggregate throughput for several users |
| Drafting: MTP + suffix / prompt lookup + a cost-model controller (5.1) | M-H | M | L-M (5.2) | lookup drafts +11-14% on file rewrites; deep windows pay only where an extra row is cheap |
| Hot-expert profile, placement, swaps (2.1, 2.2) | L | **H** | **H** | weights fit T2 for Qwen; they do not fit T1 or DeepSeek |
| Device pulls cold experts from pinned host memory (2.4) | n/a | **H** | **H** | the cold path that keeps compute on Blackhole |
| Prompt-path expert streaming (2.8) | n/a | **H** | M-H | prefill touches nearly every expert a chunk |
| n-gram / Engram host rows, early issue, row cache (3) | M (done today) | M-H | **H** | correctness; host RAM on T1 is unknown |
| RAM store, copy-in, never a private file pin (2.6) | L | M-H | **H** | where the cold experts live |
| CPU lane with a cost-model split (2.3, 2.5) | n/a | M | M-H | allowed since 2026-12-06 (owner) where measurements choose it |
| KVA: state-only last layers on cold long prompts (4.3) | M | M | n/a | prompt +12-28%, decode -11% |
| DSpark drafter (5.2) | n/a | n/a | L (M with the Coder) | verify rows multiply cold reads while most experts are on the host |
| "Faster" mode, top 5 of 6 (2.9) | n/a | n/a | M | a quality change the owner decides |
| Router lookahead (2.7) | n/a | L | L | helps an SSD tier only |
| Split serving, prefill and decode apart (6.4) | L | n/a | L | T2's weights need 3+ of its 4 chips |
| Layer split, TP over host memory, batched DMA, disjoint cache, EXPERTDEC (6.1, 6.2, 6.6-6.8) | L | L | L | T2's chips exchange over the Ethernet fabric |

**Qwen on T2, ranked:** (1) prefix reuse: checkpoints at the turn token, the tail and the message boundary, parking and session files;
(2) the multi-tier KV: paged int8 KV with a device window over a host copy, for 131K-262K and several users; (3) batching; (4) drafting
with prompt / suffix lookup under a cost-model controller (its worth depends on the engine's cost per extra verify row: ours is
2.7-3.2 ms, `docs/tt/decode-output-parked.md` §2); (5) KVA; then the rest. Split serving does not fit: the weights need 3+ chips.

**Qwen on T1, ranked:** (1) the expert tier: profile, placement and swaps with device pulls from pinned host memory over Gen5 x16;
(2) KV streaming and int8 KV, sharing the 32 GB with expert slots (elastic KV); (3) prompt-path expert streaming; (4) prefix reuse;
(5) the n-gram rows (host RAM unknown); (6) MTP drafting. The Coder (§8) halves the expert tier.

**DeepSeek on T2, ranked:** (1) profile, placement and swaps; (2) device pulls from pinned host memory; (3) the CPU lane (allowed since
2026-12-06 where measurements choose it); (4) the RAM store; (5) Engram rows; (6) its KV formats, restore points and slots; (7) prompt-path
expert streaming; (8) the faster mode; then lookahead, DSpark and the multi-device items. At a 70% hit rate a token reads ~72 cold experts,
1.4 GB in bfp4: ~50 ms over four x4 links (28.65 GB/s measured in B0, `docs/tt/expert-tier-lab.md` §1; estimate), against ~10-15 ms of
device work; so the cold path sets the speed.

## 2. Expert tiering

### 2.1 Hot-expert profile
- **What, why:** a hit count per (layer, expert), the drafter's rows included. It ranks which experts go to device memory first and which
  the RAM store preloads (`src/dsv41/ds4_model.cu:14802-14811`). Made by `--profile-run IDS.json` (calibration segments, saved every 10;
  `ds4_main.cpp:2160-2190`); a live run adds its hits and writes back unless `--profile-readonly` (`ds4_main.cpp:2528`); a file that
  does not fit the model is refused (`ds4_model.cu:3497-3508`). Shipped per pack (`data/dsv41/profile-2.00.bin`, `-2.25.bin`;
  `docs/DEEPSEEK41.md:75-76`; the Coder's from 519,422 tokens, `:85`). Qwen: a ranked (layer, expert) list + frequencies (`STRP`,
  `include/strata/core/expert_cache.hpp:38-67`), from `--dump-routing` traces (`tools/make_profile.py`).
- **Numbers:** Qwen, 4,105 slots of 24,576 experts (17%) give a hit rate of 0.645 (`include/strata/core/expert_cache.hpp:4-12`, hardware not named).
- **Models:** both. **Engine needs:** host bookkeeping only; the router's picks per layer must reach the host (or a device-side counter).
- **T2:** directly applicable. The hit rate of a 35% resident set is the first number to compute (CPU, from routing traces of the pack).

### 2.2 Device placement and the expert cache (swaps)
- **What:** budget = free device memory less a reserve; the drafter's experts first; every layer the same fraction; within a layer
  hottest first (`ds4_model.cu:5401-5465, 5546-5560`). One spare slot a layer for swaps (`:5553-5559`). The swap rule: a CPU-lane expert
  comes in when its heat passes the coldest resident one's x 1.25 + 1; heat x 0.9 every 256 tokens; at most 8 swaps in flight, each on
  its own thread with staging buffers and copy streams, switched between windows (`:1342-1355, 9252-9280`). After a chunked prompt,
  `cache_settle` spends up to 800 ms on swaps (`:8640-8705`). Streamed experts can stay ("recent", 32 a layer by default, `:2799-2800`).
  Slots are lent to the prompt path and the vision tower (`:5541-5543`). Qwen: swaps every 4 rounds, up to 96, decay 0.7, gain >= 1.5
  (`src/program/generate.cpp:885-893, 923`).
- **Numbers:** 4x R9700 holds 6,197 experts (116.5 GB) on the cards and 9,163 (172.3 GB) on the CPU (`docs/DEEPSEEK41.md:19`). Qwen
  `STRATA_ADAPT_FETCH`: hit rate 54-61% -> 71-78%, decode +10.2% (RTX PRO 5000, `docs/DETAILS.md:1076`).
- **Models:** both. **Engine needs:** per-layer slot tables the step reads (no recompile on a swap); async host->device fills of a
  whole expert blob (8.85 MB at 2.00 bpw, 19.9 MB bfp4) beside decode; a quiet point between steps to switch.
- **T2:** maps onto an expert-slot table in each chip's DRAM, read by the MoE readers each step (our resident engine's records already
  carry expert addresses a layer). A swap is a 19.9 MB bfp4 write over a 7.2 GB/s link: ~2.8 ms a swap a chip (estimate).

### 2.3 The CPU lane (DeepSeek; Qwen's CPU pool)
- **What:** the device publishes each layer's routing to host-mapped request slots; a service thread computes the experts the device
  does not hold and writes the partial sums back; the device waits only just before the expert sum (`ds4_model.cu:1303-1305,
  9415-9596`). Windows up to 8 tokens use it async (`:1323`). Experts already in RAM first, cold ones as their reads land (`:8360-8395`).
  Kernels: MXFP4 int8-dot rows chosen at run time (AVX2 / AVX-VNNI / AVX-512 BW / AVX-512 VNNI, `src/dsv41/ds4_gguf_cpu.cpp:34-147, 215-250`);
  IQ / K-quants via ggml-cpu `vec_dot` plus Strata's multi-token rows (bit-exact, 1.7-2.9x at 2-4 tokens; IQ1_M at 33 GB/s against 1.8
  on an EPYC 7452, `src/dsv41/ds4_gg_cpu.cpp:1-3, 80-90`). Threads claim jobs with one CAS ticket (`src/dsv41/ds4_pool.hpp:1-5`), spin 20 ms
  (`ds4_model.cu:6844`), leave two cores free (28.3 -> 55.5 tok/s on a 20-core PC, `:6824-6840`), split rows by NUMA node (`:7990-7996`).
  Qwen: the expert pool splits each layer's picks four ways (device hit, PCIe-staged miss, a helper GPU, the CPU pool;
  `src/core/expert_source.cpp:4888-5160`); the device waits on host flags (`src/core/verify.cpp:2395-2440`).
- **Numbers:** Qwen CPU pool, RTX PRO 6000 with 4 workers 56 -> 79 tok/s (`DETAILS.md:1051`); a Ryzen AI MAX+ 395 read 146 GB/s with 15
  workers (`:1551`). DeepSeek: the async lane cost a Strix Halo 31% on code, so setup turns it off there (`DEEPSEEK41.md:56-58`).
- **Models:** both (it is how Strata runs DeepSeek on one or four consumer cards).
- **Engine needs:** a device that waits mid-step on flags in memory the host writes, publishes routing to host memory every layer, and
  reads partial sums (~window x 5120 x 4 B a layer).
- **T2:** CPU expert compute is allowed where measurements choose it (owner, 2026-12-06; `CLAUDE.md` "Goal"). The numbers (estimates, settled with
  gdn): at one token Strata's IQ rows are compute-bound, about 2.75-3.3 GB/s of weights a core (Zen 5 Strix Halo, 16 threads: IQ2_XXS 44,
  IQ1_M 36 GB/s; Zen 4, 6 threads: IQ2_XXS 19.7; `src/dsv41/ds4_gg_cpu.cpp:189-192`), so the 9700X's 7-8 cores give ~19-26 GB/s, below
  the ~40 GB/s its DDR5 delivers. A 2.00-set expert averages 8.60 MB: ~0.39 ms on the CPU (IQ1 types slower). With 5,300-5,800 bfp4
  experts resident the shipped profile's in-sample hit rate is 0.64-0.675 (`strata-data/drafts/gdn/profile_hits.json`): 78-86 cold picks
  a token, ~30-34 ms of CPU work (a ~29-33 tok/s ceiling), against 1.55-1.71 GB of bfp4 over PCIe, 54-60 ms across four links (28.65 GB/s
  measured in B0, `docs/tt/expert-tier-lab.md` §1). Per cold expert the CPU lane is ~1.8x four aggregated links. Both lanes together are
  capped by DDR5 (~44 tok/s estimate; confirmed in B3-0, `docs/tt/expert-tier-lab.md` §4.3: 4-chip pulls + Qwen Q2_0 CPU lane reached
  ~48 GB/s total, cutting the CPU lane by 33% and pulls by 7-11%). Real hit rates will be lower than in-sample; the ceilings leave out the
  device step and the per-layer hand-offs. The mailbox pattern itself (the device waits on a host flag, the host reads the routing) carries
  over either way.

### 2.4 The PCIe stream lane (the device pulls)
- **What:** some cold picks are read into pinned memory; a device fetch kernel polls host flags and pulls them into up to 16 staging
  slots, then computes them like resident experts; the host only writes flags and never calls the GPU API while the device waits
  (`src/dsv41/ds4_pcie.cuh:1-36, 63-120`). Which picks stream is an exhaustive search over measured per-expert costs (CPU, stream, GPU,
  disk; `src/dsv41/ds4_pcie.hpp:1-60`); the lane stays on only if it is 3% faster twice running, the verdict kept in `lane-times.txt`
  (`ds4_model.cu:10116-10125`). Qwen: modes dma / direct (zero-copy alias) / kernel (`src/program/generate.cpp:884, 11877`; `src/core/verify.cpp:2411,
  3757-3780`); share rule L/(L + kR), clamped 0.10-0.95 (`include/strata/core/pcie_share_rule.hpp:12-28`); low-rank misses skipped (x1.156 on an RTX 3060,
  `DETAILS.md:1050, 1517`).
- **Numbers:** a Strix Halo MXFP4 expert cost 5.9 ms from the SSD, 0.14 ms warm (`ds4_model.cu:9906`). Qwen pinned copies 7.7-9.2 GB/s
  with the IOMMU translating against 12.3 with `iommu=pt` (`DETAILS.md:1549`).
- **Models:** both. **Engine needs:** device kernels that read pinned host memory without host involvement; staging slots (16 x blob);
  flags; per-expert cost timing.
- **T2:** the native cold path. Tensix cores read pinned anonymous host memory at **7.16 GB/s a chip and 28.65 GB/s across all four chips
  at once** (measured in Q-L B0, `docs/tt/expert-tier-lab.md` §1; 1 core with >= 2 in-flight reads of >= 2 KiB saturates T2's Gen4 x4 link).
  With tt-lab's TP4 expert split each cold expert's four quarters come over four links at once (measured quarter-expert fetch: 108-109 us
  host wall across 4 chips, `docs/tt/expert-tier-lab.md` §1.7). Read-only anonymous `MADV_HUGEPAGE` pins were verified up to **4 x 16 GiB
  (64 GiB total)** above 4 GiB IOVA at **28.64 GB/s** with 0 AER (§1.7), holding Qwen's full 68 GB host copy or DeepSeek Path B (16-33 GB)
  without a staging ring; only full DeepSeek Path A (~190 GB) remains unmeasured.

### 2.5 The lane split by cost
Covered in 2.3-2.4: per request, the cold picks are divided between the CPU, the PCIe stream and the disk by measured costs
(`src/dsv41/ds4_pcie.hpp:1-60`; Qwen `include/strata/core/pcie_share_rule.hpp:12-28`). **T2:** needed only if more than one cold path exists (the CPU lane allowed, or
a 2-bit on-device decode beside bfp4 streaming).

### 2.6 The RAM store, copy-in and the file tier
- **What:** a fixed arena of blob-sized slots filled by unbuffered 4096-aligned reads on 8 threads, LRU or LFU (decay 0.97 every 240
  hits), 192 slots kept free, an 8 GB RAM floor (`src/dsv41/ds4_store.hpp:1-16, 54-73, 461-506, 543-566`); sized to free RAM less 12 GB
  (`ds4_model.cu:6493-6510`); preloaded hottest-per-byte before the first token (`:6651-6705`). If every CPU-lane expert fits, they are
  copied into anonymous huge pages split by NUMA node, not pinned: decode +10-15% (`:6464-6467, 5832-5845`); otherwise read in place
  from the mapping with cold pages asked ahead (`:8009-8017`). The GPU may read the store zero-copy (24 GB/s on a 5070), but that measured
  slower than the CPU lane, so it is opt-in; registration happens before the first kernel (registering during decode hung an H100;
  `ds4_store.hpp:7, 98-101`; `ds4_model.cu:6568-6611`). Qwen: `--mmap-experts`, `--resident-experts`, `--resident-budget-gib`,
  `STRATA_RAM_ADAPT`, a Linux file tier with `pread` prefetch (`DETAILS.md:242-309`).
- **Numbers:** a 251 GB R9700 box with every expert resident: 12.6 -> 21.4 tok/s, misses 15.4 -> 1.5 a token (`ds4_model.cu:6460-6463`).
  Qwen `STRATA_RAM_ADAPT` 43.26 -> 50.40 tok/s (RTX 3060, `DETAILS.md:1482`); the file tier 1.70-2.88x decode (`:1480`).
- **Models:** both. **Engine needs:** host-side only, plus (for the device's pulls) the arena pinned and mapped, registered before the
  first step.
- **T2:** an anonymous arena (never a pinned private file mapping: our incident). 249 GB holds 10,000 cold experts at 2.00 bpw (88 GB)
  with Engram in RAM (111 GB), or in bfp4 (200 GB) with Engram on the SSD.

### 2.7 Router lookahead
- **What:** while layer L runs, the device guesses layer L+1's picks; the host prefetches their file pages. Hits by rank 97 / 91 / 81 / 70
  / 57 / 41% (`ds4_model.cu:1324-1329`). Off with the RAM store (4.5 against 4.7 tok/s, 62% right; `:6619-6621`).
- **T2:** worth it only for an SSD tier; low priority with the RAM store.

### 2.8 Prompt-path expert streaming
- **What:** in a chunked prompt, experts stream through a device ring sized in bytes; likely experts (q >= 0.9) are read early, and early
  reads stop once more than 20% go unused (`ds4_model.cu:4652-4690`). Qwen: the ring sets the chunk size (`DETAILS.md:1380-1382`); chunks
  under 1K tokens give some experts to the CPU (prompt -28 to -34% at 512 tokens, `:1049, 1514`).
- **Numbers:** a V100 at 64 tokens wasted 7 GB of 84 read; a Radeon 8065S gained 9-12% (`ds4_model.cu:4675-4679`).
- **T2:** a long chunk uses nearly every expert, so the cold set (~200 GB bfp4 or 88 GB 2-bit) crosses the links once a chunk: ~7 s or
  ~3 s at 28.65 GB/s (measured across four links in B0, `docs/tt/expert-tier-lab.md` §1; estimate). Big chunks amortize it; this caps
  prompt speed.

### 2.9 "Faster" mode: top 5 of 6 experts
- **What:** keep the router's top 5 and renormalise; the default at <= 16 GiB of device memory, integrated GPUs and RDNA4
  (`src/dsv41/ds4_experts_rule.hpp:3-6, 30, 48`).
- **Numbers:** 1x R9700 decode +16% (13.08 -> 15.24 tok/s); 4x R9700 +4% decode, +6% prompt, KL 0.10833 -> 0.10987
  (`ds4_experts_rule.hpp:37-42`).
- **T2:** a sixth fewer cold reads; a quality change the owner must accept (our rule: quality is reported, not tuned).

## 3. Engram and n-gram rows
- **What:** DeepSeek's Engram (layers 1 and 14, 24 rows each a token, `ds4_model.cu:6`) is issued as soon as the token ids are known on
  reader threads (min(16, max(4, hw/2)), `:3405-3406`) with a clock-evicting row cache of 16-256 MB (`:3416-3420`), and collected just
  before the consuming layer (`src/dsv41/ds4_engram_io.hpp:1-10`); in prefill pinned double buffers keep two chunks in flight (`ds4_model.cu:739-742`).
  Formats MXFP8, Q6_K, IQ4_NL (`:3451-3470`). Qwen's n-gram (PLE): the host hashes the last three ids into 16 rows (no int64 xor on the
  device, `include/strata/kernels/ngram.hpp:5-7, 35-38`), unbuffered 4 KiB reads from the SSD, collected before layer 1 into a mapped buffer of
  10 KiB a token, the device waiting on a host flag (`include/strata/ngram/ple_reader.hpp:1-16`, `src/core/verify.cpp:964, 3521-3530`); a 1M-row
  cache serves ~82% (`src/ngram/ple_reader.cpp:33-40`); an SSD keep-alive stops 50-150 ms idle stalls (`include/strata/ngram/ple_reader.hpp:66-73`).
- **Numbers:** ~255K rows/s through the Windows page cache (`ds4_model.cu:3425`); a warning under 15K rows/s (`DETAILS.md:1060`).
- **Models:** both. **Engine needs:** host gather + a small upload a token; a device wait before the consuming layer.
- **T2:** our PLE path already does this for Qwen (host gather; in Q-L A1, `PleTableMemory` loads the 26.82 GiB IQ4_NL table into
  resident anonymous RAM at open so cold page-cache reads cannot occur, `docs/tt/lab-convert.md`); Engram is 48 rows a token into two
  layers. 111 GB IQ4_NL fits RAM only if the cold experts use the 2-bit form; otherwise the SSD with Strata's row cache.

## 4. KV and conversation state

### 4.1 DeepSeek KV formats
- **What:** rows packed as DeepSeek stores them (`src/dsv41/ds4_kernels.cuh:20-33`): a 128-token window ring per layer in FP8 E4M3 with
  UE8M0 scales per 32 (about 528 B a row at head dim 512), compressed KV on the KV-source layers in FP4 E2M1 with E4M3 scales per 16
  (about 288 B a row, one row per `ratio` tokens), indexer keys in FP4 (about 80 B a row); capacity `max_context / ratio + 1` rows
  (`ds4_model.cu:2903-2907`). All KV stays in device memory: DeepSeek has no host KV tier (`DEEPSEEK41.md:115`).
- **Engine needs:** these formats, or an exact emulation (Blackhole's bfp formats differ).
- **T2:** KV is small (~890 B a token, 0.87 GiB at 1M tokens): it fits device DRAM. "Multi-tier KV" for DeepSeek means conversation
  state (4.2), not a KV window.

### 4.2 DeepSeek restore points, slots and shared starts
- **What:** restore points copy only the window rings and the compressors' partial groups; compressed KV is append-only and cut by
  position (`ds4_model.cu:7138-7160, 7241-7245`). Three are kept, plus up to 4 (at most 16) the server requests on the GEN line as
  `marks=`, `tail=`, `shared=` (`src/dsv41/ds4_marks.hpp:1-20`; `serve/server.py:769-810, 1733-1745`); the server adds the shared start (system
  prompt and tools) itself (`server.py:6099-6102`). When another conversation takes the model, `slot_save` writes the whole state
  (`ds4_model.cu:7282-7300`); 4 slots in RAM, then least-recently-used to a `ds4-slots` folder (engine cap 16 GB, server 2 GB, 7 days;
  `src/dsv41/ds4_main.cpp:545-567, 692-720`; `serve/server.py:4382-4396`); 2 shared starts (`ds4_main.cpp:793-800`). DONE's 8th field is
  `reused` (`ds4_main.cpp:10, 1475`).
- **Numbers:** a slot is ~17 MB per 6.5K tokens (`DEEPSEEK41.md:131`); without slots, switching between a 70K and a 185K conversation cost
  75-200 s a switch at ~930 tok/s (`ds4_main.cpp:548-549`); with 4 sessions on 4 R9700 the median first token is 0.9 s against 8.0 s
  (`DEEPSEEK41.md:170-171`).
- **Engine needs:** device->host dumps of a few MB fixed state plus KV rows; restore; the ds4 protocol fields.
- **T2:** cheap over PCIe (a 1M-token conversation ~0.9 GiB, ~0.13 s at 7.2 GB/s, estimate). High value for real use; the speed table
  (fresh prompts) does not see it.

### 4.3 Qwen's KV and checkpoints (the first target's core)
- **Paged int8 KV:** 4-cell pages behind a page table; int8 with an fp16 scale per 64 (1,056 B a cell a layer; q4_0 576 B with a
  Hadamard rotation; K8V4 816 B) (`include/strata/core/layer.hpp:209-231`; `include/strata/kernels/kv_q4.hpp:3-9`). q4_0: ~4% faster at 128K, perplexity +8-12%
  (`DETAILS.md:234, 1430`); K8V4 99 against 85 tok/s at 198K (RTX 3090, `:1433`).
- **KV streaming:** the full KV in pinned host RAM, a device window of pages with on-device miss / CLOCK eviction / zero-copy fill inside
  the captured graph; writers write the host copy always (`include/strata/kernels/kv_stream.hpp:1-20, 59-80`). RTX 5070, Q2_0, 262K: 50.9 -> 62.6 tok/s, experts
  in VRAM 1,589 -> 3,872 (`DETAILS.md:1429`). Prefill prefetch of the next layer's prefix: -4 to -5% at 32-64K (2x RTX 3080,
  `docs/KV_PREFETCH.md:40-47`).
- **Elastic KV** (`--kv-grow`): virtual reservation, physical chunks traded with the expert cache (`layer.hpp:286-301`); R9700 expert
  slots 6,213 -> 7,968 (`DETAILS.md:1439`).
- **Conversation checkpoints:** state only (GDN, indexer tails, n-gram history, ~118 MB), at the turn token, the system prompt's end
  (>= 2,048 tokens) and every 16,384 tokens, at most 6, a chain with the root pinned (`src/program/generate.cpp:925-955, 17944-17957`;
  `include/strata/program/conv_cache.hpp:1-43`); a tail checkpoint (`docs/PROMPT_CACHE_TAIL.md`) and a message-boundary checkpoint (first edit 17.2 -> 11.5 s,
  cold 8K requests ~0.2 s slower; 2x RTX 3080, `docs/MESSAGE_BOUNDARY_CACHE.md:41-50`); parking to host RAM (40% of free RAM, <= 8 GiB, 4 slots) and SAVE / RESTORE files
  (63K tokens: 1.20 GB, save 0.65 s, restore 1.05 s against a 25.5 s cold turn, RTX 4070 Ti, `DETAILS.md:1553`).
- **KVA:** on cold long prompts, layers 36-47 build only their state: prompt +12% / +20% at 14K / 30K (Tesla P100), +28% with decode -11% (R9700) (`docs/KVA.md:31-35`).
- **Engine needs:** KV pages of 4 cells (one indexer block) behind a page table, appended a step and gathered by the QSA selection;
  int8 with a scale per 64 (an exact match on Blackhole needs our own tile layout: bfp8 shares one exponent per 16 values, not a scale
  per 64); a device window over a host copy with on-device miss, CLOCK eviction and fill from pinned host memory; async prefix staging
  in prefill; state snapshots (~118 MB) device -> host at prefill cut points and back; prefill that can stop at a given position; exact
  token-prefix matching on the host; the protocol's `RESUME <n>` and DONE's `reused` / `prompt_read` fields
  (`serve/server.py:1568-1580, 2865-2869`).
- **Qwen on T2:** the KV of several users at 131K-262K fits DRAM only in part (§0 budget); the window over a host copy (PCIe Gen4 x4,
  7.2 GB/s a chip) extends it. A checkpoint is ~118 MB spread over the 4 chips: ~4 ms a chip to save at 7.2 GB/s (estimate). Prefix
  reuse is the largest single gain for agent use (Strata measured ~96% of each Codex turn reused, RTX 5070, `DETAILS.md:1559`), and our
  resident engine has none (`tt/engine/engine_resident.py:412`).
- **Qwen on T1:** KV competes with expert slots in 32 GB, so the window over host RAM and elastic KV matter more there (Strata's KV
  streaming moved 1,589 -> 3,872 experts into a 12 GB card, `DETAILS.md:1429`).

## 5. Speculative decoding
- **5.1 Qwen MTP + verify:** 2.4-3.2 tokens a pass, 1.6-1.8x (`docs/HOW_IT_WORKS.md:39-46`); `--spec 4` default (`DETAILS.md:339`);
  acceptance 0.61 English, 0.77 code (RTX 5090, `:1437`). Windows up to 8 or 16 rows (`include/strata/kernels/window_limits.hpp:1-26`); commit replays the GDN
  recurrence over the accepted rows only (`src/core/verify.cpp:2918-2960`). A cost-model controller picks MTP, a lookup (trigram suffix)
  draft or none per round (`src/spec/controller.cpp:8-55`; code edits +6-11%, `HOW_IT_WORKS.md:44-46`).
- **5.2 DeepSeek DSpark:** a block drafter seeded from the layer 37-39 taps, with a confidence head (threshold 0.5)
  (`ds4_model.cu:10748-10754`); auto-off when the routed experts exceed 1.5x free device memory, "where its verify rounds read 3.3x a
  token's bytes and gain nothing" (`:2838-2847`). 4x R9700 about 31 -> 55-69 tok/s; no gain on an RTX 5070 (`docs/MODELS.md:105, 109`).
- **5.3 Lookup and block drafters (Qwen):** a trigram suffix drafter proposes the continuation of an earlier copy
  (`src/spec/suffix_drafter.cpp:33-86`); `--lookup-max-t 12`: +11-14% on file rewrites, within 1% on prose (RTX A6000, IQ3_S,
  `DETAILS.md:1091`); the controller learns each window size's cost (`src/spec/draft_policy.cpp:16-24`) and drafts only when it beats
  plain decode. DFlash2 (a 5-layer block drafter, opt-in): +5-14% on greedy code and JSON (`docs/SPLIT_ENGINE.md:85`).
- **Engine needs:** verify windows of 2-16 rows with one compiled program per size; the recurrent (GDN) state committed over the
  accepted rows only; per-size timing for the controller.
- **Qwen on T2:** the frozen tt-metal stack served MTP K = 1 (2.7-3.2 ms per extra row, `docs/tt/decode-output-parked.md` §2). Q-L
  (`--backend lab`) passed gate A3 with **MTP-4** (233.2 / 268.8 / 228.9 tok/s at 1K / 4K / 32K, 11.40 / 11.83 / 12.10 ms per R = 5
  round with dense HiFi2; `docs/tt/qwen-lab-precision.md`), and B3-0 measured tt-lab's verify at 9.24-9.83 ms for R = 5 against 6.34 ms
  for R = 1 (`docs/tt/expert-tier-lab.md` §4.2, ~0.8 ms per extra verify row).
- **DeepSeek on T2:** Strata's rule counts the pack's bytes (the 2.00 set's experts against ~110 GB: ~1.2x, so a GPU would load it), but
  on T2 the bytes that cross the links are bfp4 (305.8 GB, ~2.8x the room), so verify rows would read mostly cold experts. Low until
  the hit rate is high (the Coder, §8).

## 6. Multi-device, batching and serving
- **6.1 Layer split / pipeline:** contiguous layers per card, a few hundred KB a window through pinned RAM, early launch on a ready flag
  (`docs/MULTI_GPU.md:95-113, 292-293`). DeepSeek layer groups with TP inside a group, summed through host-mapped memory
  (`src/dsv41/ds4_model.hpp:59-62`; `ds4_model.cu:641-650, 733-737`). **T2:** our chips exchange over the Ethernet ring (hub rounds), not host memory.
- **6.2 Tensor-parallel split engine (Qwen):** two sums a layer through page-locked host memory (`src/split/src/model.hpp:1-3`); 2x A6000
  code edits 195 -> 377-394 tok/s (`docs/SPLIT_ENGINE.md:12-23`). **T2:** our resident engine is this design on the fabric.
- **6.3 Batching / `--parallel`:** one row per conversation a window, the weights read once for all (`include/strata/core/verify.hpp:232-243`);
  on a split, slot groups pipeline across stages (`:259-264`). Qwen3.6 on an R9700: 83.9 / 173.5 / 252 / 325.4 tok/s in total at 1 / 2 / 4 /
  8 requests, 45 KB of KV a token a slot (`docs/QWEN36.md:74-76, 185-188`); Qwen3.8 on a 4 x 16 GB layer split, IQ3_S, 8 requests: 360 tok/s in total, 45 a request
  (`docs/BATCHING.md:665-674`); DeepSeek 41 / 53 / 73 tok/s at 1 / 2 / 4 on 4x R9700 (`DEEPSEEK41.md:169-171`). **Engine needs:** per-user
  state (GDN 113 MB a user for Qwen), per-user KV pages, rows with mixed positions in one window. **Qwen on T2:** our 2-row step is 10.05
  ms against 7.39 ms for one row at 1K, so two users would give ~199 tok/s in total against ~135 for one (estimate; separate KV per user
  changes the attention part). Batch 1 was our scope until now; several users are in the new goal.
- **6.4 Split serving:** prefill on one card, decode on another, a session file between (`docs/SPLIT_SERVE.md:132-151`); a hand-over only
  from 2,048 new tokens (`:46`); the file is 225 MiB + 14.7 MiB per 1K tokens, 0.35 / 0.39 s to save / restore at 32K (`:104-105`); slower
  than the layer split on 2x A6000 (1.04-1.48x, `:92-94`). **T2:** Qwen's 70 GiB of weights need 3 of the 4 chips, so a prefill group
  and a decode group cannot each hold them; it would need two machines (a T2 and a T1, say) and a session hand-over. Low.
- **6.5 DeepSeek prefill chunk rule:** 1024 tokens when the cards hold most experts (370 against 214 tok/s), 8192 when experts stream;
  the attention's dense projections dequantized once a slab (+9% at 1024 rows on 4x R9700) (`ds4_experts_rule.hpp:65-77, 118-131`).
- **6.6 Batched DMA:** up to 128 pinned uploads in one call; submission 0.094 -> 0.016 ms, no tok/s gain, off by default
  (`docs/BATCHED_DMA.md:47-86`). **6.7 Disjoint expert cache:** a helper GPU's experts are not duplicated (2x RTX 3080 81.5 -> 94.1 tok/s,
  `docs/DISJOINT_EXPERT_CACHE.md:23-44`); on T2 the chips' sets are disjoint by design. **6.8 EXPERTDEC:** a verify window's activations
  staged in shared memory, +1.1% end to end (RTX 2080 Ti, `docs/EXPERTDEC.md:100-106`); the Tensix analogue is activations held in L1 across rows.


## 7. Requirements for the engine underneath (the tt-lab checklist)

**For every target:**
1. **Prefix reuse:** state snapshots device -> host at prefill cut points (Qwen ~118 MB: GDN state, indexer tails, n-gram history;
   DeepSeek a few MB of window rings and partial groups) and restores; prefill that stops at a given position; exact token-prefix matching
   on the host; the protocol's `RESUME <n>` and DONE's `reused` (4.2, 4.3).
2. **Verify windows** of 2-16 rows with one program per size, the recurrent state committed over the accepted rows only, and a per-size
   timing the drafting controller reads (5).
3. **Host flags:** the device can wait mid-step on a flag the host writes, and publish small results (routing, picks) to host memory (3,
   2.3, 2.4).

**Qwen on T2, also:**
4. **Paged KV:** 4-cell pages behind a page table; int8 with a scale per 64 or a measured Blackhole equivalent; per-user pages (4.3).
5. **KV over a host copy:** a device window of pages, on-device miss / CLOCK eviction, fills from pinned host memory, writers keeping the
   host copy current; async prefix staging in prefill (4.3).
6. **Batching:** per-user state and KV pages, rows with mixed positions in one window (6.3).
7. **The n-gram (PLE) rows** gathered on the host into the step's input (3; Q-L A1 holds the 26.82 GiB IQ4_NL table in resident anonymous
   RAM via `PleTableMemory`, `docs/tt/lab-convert.md`).

**Qwen on T1, also:** 4-7, and
8. **Expert slot tables** rewritable between steps; **async fills** of a 2.76 MB expert blob beside decode; **device pulls** of cold
   experts from pinned host memory at the Gen5 x16 rate; an **expert ring** for chunked prefill (2.2, 2.4, 2.8).
9. **Elastic memory** between KV pages and expert slots (4.3).

**DeepSeek on T2, also:** 8 at 19.9 MB blobs (8.85 MB if the pack form is decoded on the device), on all four chips at once, and
10. **A pinned arena of anonymous memory** of 88-200 GB, registered before the first step, or a pinned staging ring (2.6).
11. **The Engram upload** before layers 1 and 14 (3).
12. **DeepSeek's KV formats** (FP8 window rings, FP4 compressed rows and index keys) or an exact emulation (4.1).
13. **The ds4 protocol:** GEN keys `marks= tail= shared= rid=`, DONE's 11 fields (`docs/recon/2026-11-11-models.md:73-75`).
14. **A runtime expert top-k** (2.9). The CPU-lane mailbox (CPU expert compute allowed, owner 2026-12-06) with partial sums written back (2.3).

## 8. Strata's model variants, and how they change the techniques

The engine runs Strata's models, not the originals: the ISTA-DASLab packs and the expert-pruned Coders. Three facts decide most of it:
on Blackhole every pack's experts are re-encoded into one device format (bfp4_b: 2,764,800 B a Qwen expert, 19.91 MB a DeepSeek one), so
the pack's size sets the host tier's size only where the host keeps the pack's own form; a pruned model has its own hot-expert profile
(Strata refuses a profile counted on the full expert count: `ds4_model.cu:3497-3508`, `docs/DEEPSEEK41.md:85`); and pruning trades
quality away (below).

| Model | Experts (layers x kept) | Strata's sizes | On Blackhole (bfp4, estimate) | Quality (Strata's report) |
| --- | --- | --- | --- | --- |
| Qwen Q2_0 / IQ2_XS / IQ3_XXS / IQ3_S | 48 x 512 = 24,576 | experts 34 / 35.5 / 43 / 50 GB in shard 1 (`docs/MODELS.md:125-131`); RAM + VRAM 37.6-54.8 GB (`:39-43`) | 68 GB of experts whichever pack: T2 holds all; T1 ~33% | IQ3_S "matches the full model on the published tests" (`:43`) |
| Qwen Coder (IQ1_M; experts stored like IQ3_S) | 48 x 256 = 12,288 (10 still active a token) | shard 1 29.6 GB, 23 GB of experts (`docs/MODELS.md:164-172`; `DETAILS.md:105-110`) | 34 GB of experts: T2 with ~94 GB to spare; T1 ~65-70% resident | 91% of SWE-bench Verified, 99% of LiveCodeBench; weaker outside code and in non-English text (`MODELS.md:166-172`) |
| DeepSeek 1.75 / 2.00 / 2.25 bpw | 40 x 384 = 15,360 | download 239 / 257 / 274 GB; backbone 120.7 / 138.2 / 155.2 GB (`MODELS.md:60-62`; `docs/recon/2026-11-11-models.md:61`) | 305.8 GB of experts: ~35% on T2 | perplexity +21% / +16% / +7.7-8.3% against the original (`MODELS.md:60-62`) |
| DeepSeek ISTA-DAS Coder | 40 x 192 = 7,680 | 72 GB of model, plus Engram 111 GB and the drafter 8 GB (`DEEPSEEK41.md:80-84`) | 153 GB of experts: ~70% on T2 (~2,400 cold, 48 GB) | KL 0.397 against 0.171 for 2.00; top-1 76.4% against 83.7%; multilingual KL 0.777 (`DEEPSEEK41.md:90-91`) |

How the variants move the ranking:
- **Qwen on T2:** every variant fits; the Coder frees ~34 GB more for KV and users. The ranking does not change.
- **Qwen on T1:** the Coder makes the expert tier much smaller: about two thirds resident, about 11 GB cold, so the host tier, the swaps and
  prompt-path streaming matter less; its own profile is required. With a full pack T1 keeps about a third resident and the host tier
  carries the rest. Which pack T1 runs is the owner's call; it decides how much of 2.x T1 needs.
- **DeepSeek on T2:** the Coder brings the resident share from ~35% to ~70% and the cold store from 88-200 GB to ~48 GB (bfp4), which fits
  the host with Engram in RAM; Strata's 4x R9700 holds all 7,680 Coder experts on the cards (59 tok/s decode, `DEEPSEEK41.md:88`). With
  the cold path smaller, DSpark may pay again (in bfp4 the Coder's experts are 153 GB against ~110 GB of room, 1.4x). The quality cost is the largest of all the
  variants (above).
- **Profiles:** each variant needs its own profile, from routing traces of that variant (Strata ships one per DeepSeek set and one for the
  Coder; `DEEPSEEK41.md:75-76, 85`).

## 9. Open questions to measure before choosing

**Qwen on T2:** (1) the per-row cost of a verify window on the chosen engine (decides drafting depth and batching); (2) the cost of a
~118 MB state snapshot and restore over the 4 links; (3) KV page gather speed for the QSA selection with int8 pages.
**Qwen on T1:** (4) T1's host read rate (Gen5 x16, predicted ~57 GB/s) and its RAM; (5) the hit rate of a 33% (full pack) or 65-70%
(Coder) resident set from routing traces (CPU).
**DeepSeek on T2:** (6) *measured in Q-L B0 (`docs/tt/expert-tier-lab.md` §1):* all four x4 links add up to **28.65 GB/s** (7.16 GB/s a
chip); (7) *measured to 64 GiB in Q-L §1.7 (`docs/tt/expert-tier-lab.md` §1.7):* **4 x 16 GiB** read-only anonymous pins verified above
4 GiB IOVA at **28.64 GB/s**, 0 AER (190 GB for full Path A still open); (8) the hit rate of a 35% (full) or 70% (Coder) resident set;
(9) Strata's CPU lane per expert on this host (allowed since 2026-12-06; B3-0 measured Qwen Q2_0 CPU lane at 32.3 GB/s alone and
21.8 GB/s alongside 4-chip pulls at ~48 GB/s aggregate DDR5, `docs/tt/expert-tier-lab.md` §4.3; DeepSeek IQ2_XXS/IQ2_XS rate still
open); (10) NVMe
random reads for Engram rows (Strata warns under 15K rows/s); (11) whether a 2-bit host form can be decoded on Blackhole fast enough
to halve the link bytes.
