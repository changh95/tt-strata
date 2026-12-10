# The expert tier on the tt-lab base (milestone Q-L, phase B)

This document collects what phase B of milestone Q-L measured and built:
- B0: device pulls of pinned host memory (§1);
- B1: expert slot tables;
- B1b: runtime routed-expert count and top-k (§3);
- B2: host fills with Strata's policies (§2);
- B3: the CPU expert lane;
- B4: the Coder pack.

The plan is in [progress.md](../progress.md) (2026-12-07). The engine base is in
[ttlab-eval.md](ttlab-eval.md), and the technique catalog is [strata-techniques.md](strata-techniques.md). Sections are added as the
items land.

Labels: **measured** = our runs on T2; **estimate** = arithmetic from measured numbers, not a run.

## 1. Device pull: Tensix cores read pinned host memory (B0)

**Question:** how fast can each Blackhole chip of T2 read an expert out of pinned host RAM with its own NoC reads? One chip, and all
four chips at once from one process. The four-chip case was never measured before ([host-t2.md](host-t2.md):33-34).

### 1.1 What was run
- **Tool:** `tt-lab bench-hostread` (tt/lab, 834c3d50 + b55e23e9). BRISC firmware on up to 8 Tensix cores a chip
  (`src/brisc_hostread.cpp`) issues NoC reads to the PCIe tile into L1, up to 15 in flight. The host side is `src/hostread_bench.h`,
  built into the tt-lab binary only; libstrata_lab.so stays byte-identical.
- **Host memory:**
  - Anonymous memory, 2 MiB aligned, MADV_HUGEPAGE (or 4 KiB pages), written with a pattern before the pin.
  - Pinned read-only with the KMD's PIN_PAGES: no FOLL_WRITE, DMA_TO_DEVICE, so the IOMMU refuses device writes
    (`/usr/src/tenstorrent-2.11.0/memory.c`:636-642).
  - 64 MiB to 1 GiB a chip.
- **Two address paths:**
  - **low window:** the IOVA itself as the NoC address, as tt-metal's pins and tt-lab's P2P use it;
  - **iATU:** the KMD's outbound iATU region (PIN_PAGES_NOC_DMA), NoC address 4 << 58 + base.
- **Correctness:** every word of every arena (4 x 1 GiB included) and two expert-sized blocks were compared with the pattern on the device
  before any timing. 0 errors.
- **Timing:**
  - Device time is the RISC-V wall clock at AICLK, 1,350 MHz in every case (sysfs `tt_aiclk`).
  - Host wall time runs from posting `go` to the last core's done, and agrees with the device time within 0.3% on streams.
  - 5 repeats on the 256 MiB steps, 3 at 1 GiB, 1 on the one-chip 64 MiB step; best and median within 0.1%.
- **Runs:** queue244 (B0b, 2026-12-07 02:18-02:23Z; `probes/p1/ql/b0b/` in the data directory). AER counters and the kernel log were
  checked after every step: no AER, IOMMU fault or KMD error line. `tt-smi -r` was clean before and after, and our engine smoke passed
  after it.
- **Superseded:** queue243 (`ql/b0/`) ran the first version. That version wrote each core's config block with `go` = 0, so every case
  after the first ran twice. Its host wall times and its multi-core rows are void. Its single-core device times match B0b within 0.1%.
  The fix (b55e23e9) posts `go` alone after the block lands; the firmware ignores `go` 0 and refuses any region outside the pin's bounds.

### 1.2 Rates (measured, B0b; GB = 10^9 bytes)

Streaming, 16 KiB reads, 8 in flight a core:

| what | 1 chip | 4 chips at once |
| --- | ---: | ---: |
| 1 core a chip, 256 MiB a chip | 7.16 GB/s | 7.16 a chip, **28.65 total** (host wall 28.64) |
| 2 / 4 / 8 cores a chip, 256 MiB | 7.16 / 7.16 / 7.16 | 28.65 / 28.65 / 28.65 |
| 1 core a chip, 1 GiB a chip | 7.16 | 28.65 (host wall 28.65) |

- **The link is the limit:** 7.16 GB/s is 91% of a Gen4 x4 link's 7.88 GB/s, as E2 measured through tt-metal (7.2, host-t2.md:32).
  One core saturates its chip's link; more cores neither help nor hurt.
- **The four links add up:** four chips read at once at 7.16 GB/s each, 28.65 GB/s in total. The host's root ports and memory do not
  cap them at this load. This is the first measurement of it.

Reads in flight (one core, one chip, 16 KiB reads):

| in flight | 1 | 2 | 4 | 8 | 15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 MiB pages | 5.24 GB/s | 7.20 | 7.20 | 7.16 | 7.16 |
| 4 KiB pages | 5.06 | 7.20 | 7.20 | 7.16 | 7.16 |

- One read at a time takes 3.13 µs for 16 KiB, of which 2.28 µs is the wire time at 7.2 GB/s. Two in flight hide the rest.

Read size (four cores, one chip, 8 in flight): 2 KiB 7.19, 4 KiB 7.20, 8 KiB 7.16, 16 KiB 7.16 GB/s.
- On T2's x4 link the read size does not matter from 2 KiB up. On the Galaxy's x8 chip, 1 KiB reads lost half the rate (host-read.md:35).

### 1.3 Expert fetches (measured, B0b)

One routed expert in bfp4_b, read whole into L1 by one chip (16 KiB reads, 8 in flight):

| expert | bytes | 1 chip, 1 core | 1 chip, 8 cores | 4 chips at once, 1 core each | host wall, 4 chips |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 | 2,764,800 | 386.7 µs | 383.4 µs | 386.8 µs a chip | 0.399 ms |
| DeepSeek V4.1 | 19,906,560 | 2,779.6 µs | 2,775.7 µs | 2,779.8 µs a chip | 2.791 ms |

- A whole-expert fetch runs at the link rate. Splitting it over more cores of one chip saves under 1%.
- The host's post-and-poll costs about 12 µs on top.

### 1.4 Variants (measured, B0b)

| | stream 1 core | Qwen expert | 1 in flight | pin time |
| --- | ---: | ---: | ---: | ---: |
| low window, 2 MiB pages | 7.16 GB/s | 386.6 µs | 5.24 GB/s | 0.06-0.44 ms (64 MiB-1 GiB) |
| KMD iATU, 2 MiB pages | 7.16 | 386.6 | 5.24 | 0.12-0.15 ms (256 MiB) |
| low window, 4 KiB pages | 7.16 | 391.2 | 5.06 | 3.6-4.4 ms (256 MiB) |

- **Low window or iATU:** the same rate. The low window needs no iATU region. The KMD has 16 per device, shared by every process on
  it (`memory.h`:66). So the host tier uses the low window.
- **2 MiB or 4 KiB pages:** the same streaming rate. A latency-bound read (one in flight) is 3.4% slower on 4 KiB pages, an expert
  fetch 1.2% slower, and a pin takes about 10x longer. So the host tier's arena uses MADV_HUGEPAGE.
- **IOVAs:**
  - Every pin got an IOVA below 4 GiB, e.g. 0x40000000 for 1 GiB.
  - Each chip has its own IOMMU domain: chips 1-3 all got 0x90000000.
  - Pins larger than 1 GiB were not tried; that is outside the approved range.

### 1.5 What it means for B2 (estimates)

tt-lab splits every routed expert four ways (TP4: 160 of the 640 rows a chip; `qwen38_fw.h`:52-55). So a missed expert is a quarter on
each chip:
- Qwen: 691,200 B a chip, about **97 µs** when the four quarters come over the four links at once. B0 shows the four links run at
  full rate together.
- DeepSeek, if laid out the same way: 4,976,640 B a chip, about 0.70 ms. That is the split-expert figure of qb2-regen-lessons.md:198-200,
  now with four links measured.

Misses served inside the step, one after another, against tt-lab's warm B=1 decode (209 tok/s = 4.79 ms a token, 1K, ttlab-eval.md
§2). A token uses 48 x 10 = 480 expert picks:

| misses a token | share of picks | ms a token | tok/s |
| ---: | ---: | ---: | ---: |
| 0 | 0% | 4.79 | 209 |
| 1 | 0.2% | 4.89 | 205 |
| 5 | 1.0% | 5.29 | 189 |
| 10 | 2.1% | 5.79 | 173 |
| 24 | 5.0% | 7.19 | 139 |
| 48 | 10% | 9.59 | 104 |
| 120 | 25% | 16.8 | 60 |

What follows for B2:
- **Overlap.** In-step misses are expensive: each costs about 2% of a token. B2's numbers will come from hiding the pulls behind
  compute, not from the pulls themselves:
  - router lookahead issues the pull a layer ahead (Strata `expert_source.hpp:307-374`);
  - swaps happen between steps.
  - **The per-chip pull budget of a decode step.** The link is otherwise idle in a B=1 decode (t1 sends only commands and the 5 KB PLE
    vector). So each chip can move up to 4.79 ms x 7.16 GB/s = 34 MB in one step. That is about **49 quarter-experts a token** (Qwen) or
    about 7 DeepSeek quarters, without slowing the step, as long as the pulls do not stall it.
  - The batched MTP path also uses the PCIe links for its P2P all-gather (`qwen38_bm_eth.h`:134-170). Pulls beside it were not measured.
- **One mover core a chip.** One core with 2 or more reads in flight saturates the link. The pull needs one data-mover RISC a chip,
  not a grid of cores. Any read size from 2 KiB up works, so a slot can be filled in pieces of any size.
- **Host memory.**
  - A full Qwen host copy is 68 GB in bfp4 (strata-techniques.md §8): 17 GB of quarters a chip.
  - That needs pins well over today's 1 GiB, or many 1 GiB pins a chip. Neither the KMD nor tt-metal reports a limit on pin count or
    size, and KMD pins do not count against `ulimit -l` (host-t2.md:19, E3).
  - Larger pins need the owner's approval and a probe of their own.
- **DeepSeek.**
  - The fit study's path-A bound of 18.5 tok/s assumed the four links add up (deepseek-t2-fit.md:41). B0 measured that they do
    (28.65 GB/s), so the 4.6 tok/s case does not apply.
  - Path A stays link-bound: about 0.70 ms a missed expert over the four links.

### 1.6 Not measured
- **Pulls beside P2P.** The plan's B0 criterion "no trouble running beside P2P" was not tested.
  - **Why it matters:** tt-lab's batched-MTP decode sends its all-gathers of up to 4 KB a chip as PCIe P2P writes (`bm_p2p_use`,
    `qwen38_bm_eth.h`:135-142; `TT_BM_P2P_MAX_STRIDE` 4096, `qwen38_bm_fw.h`:90). These writes arrive on each chip's downstream link,
    the direction that pull completions also use. The risk is the latency of these small P2P rounds under a 7 GB/s pull stream, not the
    bandwidth.
  - **Constraint:** tt-lab locks each device to one process (`tt_backend.cpp`:1168), so the test has to run inside one process.
  - **Smallest test, folded into B2's first device run.** Run the batched-MTP decode with its P2P path on, twice: without pulls, and with
    a mover core a chip pulling at full rate (or with B2's real misses). Compare four things:
    - tok/s;
    - the all-gather time in tt-lab's SUB breakdown;
    - the tokens, which must be identical;
    - AER and IOMMU lines.
  - **Standalone alternative, about a day:** a `--p2p` case for `bench-hostread`.
    - One core a chip runs a loop of 4 KB P2P all-gather rounds, in the pattern of `bm_p2p_ag_root` (`qwen38_bm_eth.h`:144-170).
    - It uses the peer windows the runtime maps at open (`tt_backend.cpp`:1546).
    - It reports the round time with and without pulls on the other cores, and verifies the delivered data.
    - It needs a firmware mode and a receive region in each peer's L1.
- Reads into DRAM slots: B0 read into L1 only. A slot fill writes the data on to DRAM over the NoC.
- Pulls beside a running decode in general (the t1 path has no P2P, but shares the NoC).
- The latency of a single quarter-expert fetch: estimated above from the measured rate (measured since: §1.7).
- Pins over 1 GiB (measured since: §1.7).

### 1.7 Large pins (measured, queue248, 2026-12-07)

Pins over 1 GiB a chip were approved by the owner for B2's host copy after a stepwise probe (CLAUDE.md). The probe
(`tt-lab bench-hostread --pin-mib N`, 95891b74; `probes/p1/ql/b2pin/`) pinned anonymous MADV_HUGEPAGE memory
read-only as one pin a chip: 1 GiB, 4 GiB and 16 GiB on one chip, then 16 GiB on each of the four chips at once (64 GiB pinned).

| step | IOVA | pin time | every word | stream over the pin | MemAvailable after |
| --- | --- | ---: | --- | ---: | --- |
| 1 GiB, 1 chip | 0x40000000, below 4 GiB | 0.47 ms | matched | 7.16 GB/s | back (228.2 of 228.3 GiB) |
| 4 GiB, 1 chip | above 4 GiB | 1.88 ms | matched | 7.16 GB/s | back |
| 16 GiB, 1 chip | above 4 GiB, across a 4 GiB multiple | 7.58 ms | matched | 7.16 GB/s | back |
| 16 GiB x 4 chips | above 4 GiB, across 4 GiB multiples | 106-108 ms each | matched | **28.64 GB/s** | back (228.0 of 228.2) |

- No AER, IOMMU, soft-lockup, hung-task or KMD error line in any step; unpinning 64 GiB returned the memory; our engine smoke passed
  after it. No pin was refused, so B2 can hold a Qwen host copy (16.99 GB of TP4 quarters a chip) as one pin a chip.
- Pins above 4 GiB (the first non-zero high NoC address bits) read at the same rate, also across a 4 GiB IOVA multiple.
- **A quarter-expert fetch, measured:** 691,200 B a chip, all four chips at once, 108-109 us by host wall (25.4-25.7 GB/s in all);
  one chip alone 109-113 us. That is §1.5's 97 us estimate plus the host's post-and-poll (about 12 us). A whole Qwen expert a chip:
  0.40 ms (6.9 GB/s), 27.1-27.8 GB/s over four chips.

### 1.8 Pulls beside `batch_mtp` PCIe P2P all-gathers (measured, queue260, 2026-12-09)

Closed §1.6's deferred B0 check inside the serving `batch_mtp` image (`6a2b297c`, `dce47536`, `80070286`; `probes/p1/ql/b2-r2/`).
`BmStatus.stage_cycles[5]` records cumulative cycles spent in `bm_p2p_ag_root` and `bm_p2p_gr_ctrl_ng1`, and opt-in
`TT_BM_FLAG_P2P_PULL_STRESS` (bit 18, enabled by `TT_Q38_P2P_PULL_STRESS=1`) has helper 55 (non-GR32 owner, unused trace L1) hold
4 x 16 KiB PCIe NoC reads continuously in flight during every `wait_round()`, saturating the downstream Gen4 x4 link on all 4 chips
concurrently with every P2P round. Since B3 step 0 (§5) the stress helper only builds with `make.py --env TT_BM_PULL_STRESS=1`, and
a default build refuses `TT_Q38_P2P_PULL_STRESS` with an error. A rerun of this measurement needs that build.

Measured on 4K code-review prompts (2 reps, 256 greedy tokens, MTP-4, A4 format/HiFi2 flags, 1,350 MHz):

| case | output tok/s (rep 0 / rep 1) | avg P2P AG (`stage_cycles[5]`) | tokens vs control | AER / IOMMU |
| --- | ---: | ---: | :---: | :---: |
| `P2P-0` (100% resident control, no pulls) | 247.25 / 288.39 | 0.198 ms/rnd | ref | 0 / 0 |
| `P2P-1` (100% + nonstop 7.16 GB/s/chip pull stress) | 205.80 / 239.77 | 0.263 ms/rnd (`+0.065 ms`) | **256/256 bit-identical (2/2)** | 0 / 0 |
| `P2P-2` (38% budget, real Direct-to-L1 misses + swaps) | 90.14 / 99.04 | 0.210 ms/rnd (`+0.012 ms`) | **256/256 bit-identical (2/2)** | 0 / 0 |

- Pulls beside PCIe P2P all-gathers produce bit-identical tokens with 0 AER and 0 IOMMU faults. Even worst-case 28.6 GB/s continuous
  pull saturation adds only `+0.065 ms/round` to P2P all-gathers; under real 38% B2 misses P2P overhead is `+0.012 ms/round`.

## 2. Host expert tier: direct-to-L1 pulls and Strata policies (B2; measured, queue260, 2026-12-09)

### 2.1 Architecture (`ff19b610`, `6a2b297c`, `dce47536`, `80070286`)

- **Host arena (`TtQb2Session::alloc_host_arena` / `pin_host_arena_ro` / `seal_host_ro`):**
  - 48 backbone layers stored expert-major per chip (`691,200 B` per TP4 expert quarter = `16,200 MiB = 15.82 GiB/chip`, `63.28 GiB`
    across 4 chips, strictly inside §1.7's `4 x 16 GiB` envelope). MTP Layer 48 stays 100% resident in GDDR6 (`337.5 MiB/chip`).
  - Anonymous 2 MiB-aligned `MAP_PRIVATE | MAP_ANONYMOUS` + `MADV_DONTFORK`, pre-dirtied before `TENSTORRENT_PIN_PAGES_READ_ONLY`
    into the 58-bit direct PCIe window (0 iATU used), `mprotect(PROT_READ)` after fill, `MemAvailable >= total + 64 GiB` guard,
    and `hold_all_brisc()` + 10 ms PCIe drain + `UNPIN_PAGES` before fd close in `TtQb2Session::close()`.
  - Bounded `.ttq` page cache (`TtqFile::drop_cache` upfront, 1-layer sliding `WILLNEED` + per-layer `drop_record_cache`) plus a
    `/proc/buddyinfo` order-9/10 guard on `MADV_HUGEPAGE` keep memory PSI at `0.00%` (avoiding `systemd-oomd` compaction stalls
    observed in `queue259` when 136 GiB of active `.ttq` page cache collided with 63.28 GiB of synchronous THP allocation).
- **Direct-to-L1 device pulls (zero DRAM staging):**
  - `q38_slot_of(row, e)` preserves `(TT_Q38_SLOT_MISS | e)` in the existing `uint16_t` / `uint32_t` slot fields across `decode`,
    `batch_mtp`, and `prefill` (0 struct growth, 0 extra GDDR6 staging capacity, 0 extra barriers).
  - On a miss, `noc_read_pcie_async` pulls directly into `W_STAGE` / `W_PREFETCH` / `w_ring` in `<= 16 KiB` chunks with per-chunk
    `NOC_TARG_ADDR_MID` update for 4 GiB IOVA crossings and mandatory `NOC_TARG_ADDR_MID = 0` restore after `NOC_CMD_CTRL == 0`.
  - Serving `batch_mtp.elf` sits at `162,456 / 162,816 B` (360 B free, bss 700 B); `batch_mtp_test.elf` compiles out host pulls
    under `TT_BM_WITH_TEST_OPS` (`162,332 / 162,816 B`, 484 B free).
- **Strata STRP v1 + LFU-decay 2-generation swaps (`qwen38_host_tier.h`):**
  - Initial hot placement reads Strata's binary `STRP v1` profile (`data/expert-profile.bin`, 48 x 512).
  - Chip 0 Root exports a compact per-layer routing log (`(cnt << 10) | (was_miss << 9) | eid`, 6 KB at `R <= 5`) to DRAM ch 0 during
    `r_swi` (`dec`/`bm`), and exports `tot_cnt[512]` (48 KB) in `pf` for one post-prefill settle pass.
  - Between steps, `HostExpertTier` runs Strata's LFU-decay rule (`adapt_every = 4`, `decay = 0.7`, `u >= 2.0`, `gain >= 1.5`, up to
    `adapt_swaps = 96`, bounded by `4` spares/layer), writes swapped experts across 4 chips in parallel via BAR4 WC (`~0.135 ms/swap`),
    maintains per-generation DRAM dirty tracking (`dram_dirty_[2]`) so ping-pong generations never serve stale rows, fences with
    read-backs (or full byte-for-byte read-back under `TT_Q38_VERIFY_SWAPS=1`), and flips `expert_gen` cleanly across image switches.
- **C API & CLI:** extended `strata_lab_opts` (backward-compatible with 20 B / 24 B callers), added `strata_lab_get_tier_stats`,
  and exposed `--lab-expert-budget`, `--lab-expert-profile`, `--lab-expert-spares`, `--lab-adapt-every`, `--lab-adapt-swaps`.

### 2.2 Gate `queue260` results (measured, `HEAD 80070286`, `probes/p1/ql/b2-r2/`)

All 15 device steps passed (`VERDICT B2: PASS`): peak chip temperature **61.7 C** (`< 85 C`), 0 thermal trips, **0 AER**,
**0 IOMMU faults**, `PSI avg10 = 0.00`, `MemAvailable` cleanly reclaimed after every step, `ple_resident = anon` on every run.
Once `.ttq` page cache cleared, all 4 chips pinned 100% 2 MiB THPs (`thp_min = 16,200 MiB`, `pin_max = 7.4–22.8 ms`).

**13-record bit-equality sweep (greedy acceptance prompts, 96/97 tokens):**
- MTP-4: `100%` (`22,949 MiB/chip`), `75%` (`19,026 MiB/chip`), `50%` (`14,976 MiB/chip`), and `38%` (`13,046 MiB/chip`, with
  `TT_Q38_VERIFY_SWAPS=1`: **1,445,856** full slot-piece read-backs, 0 mismatches, 15,061 swaps) all matched A4 checked records
  **13/13 bit-identical**.
- Track 1 (`--lab-mtp 0`): `50%` (`14,392 MiB/chip`, 16,245 swaps) matched `100%` (`22,365 MiB/chip`) **13/13 bit-identical**.

**Speed and hit-rate curve (`speed-prompts-code-review.jsonl`, 2 reps/length, 256 greedy tokens, MTP-4, 1,350 MHz):**

| budget | resident / L | GDDR6 / chip | cluster GDDR6 saved | tokens vs 100% | 1K (prompt / out) | 4K (prompt / out) | 32K (prompt / out) | hit rate (picks / unique) | swaps (`swap_ms`) |
| ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **100%** | 512 | 22,949 MiB (22.41 GiB) | 0.0 GiB | ref (256/256) | **8,029 / 232.2** | **14,142 / 267.8** | **12,387 / 228.1** | 100% | 0 |
| **75%** | 384+4 | 19,026 MiB (18.58 GiB) | **15.3 GiB** | **6/6 bit-exact** | **2,948 / 192.6** | **6,143 / 220.5** | **5,700 / 166.4** | **97.13% / 92.44%** | 6,181 (841 ms) |
| **50%** | 256+4 | 14,976 MiB (14.63 GiB) | **31.1 GiB** | **6/6 bit-exact** | **1,348 / 127.0** | **3,210 / 137.9** | **3,116 / 96.9** | **85.09% / 79.58%** | 12,131 (1,645 ms) |
| **38%** (LFU) | 195+4 | 13,046 MiB (12.74 GiB) | **38.7 GiB** | **6/6 bit-exact** | **1,007 / 88.9** | **2,429 / 99.0** | **2,408 / 73.1** | **71.08% / 70.91%** | 13,494 (1,819 ms) |
| **38%** static | 195+4 | 13,046 MiB (12.74 GiB) | 38.7 GiB | **2/2 bit-exact** | — | 2,278 / 79.0 | — | 61.22% / 73.55% | 0 |

- **Zero 100% regression:** 100% matches A4 (`8,026 / 232.8`, `14,114 / 268.4`, `12,364 / 228.5`) within `0.2%`.
- **Strata LFU-decay lift:** at 38% budget (4K), adaptive swaps lift output throughput by **+25.3%** (`79.0 -> 99.0 tok/s`) and
  pick hit rate by **+9.9 pp** (`61.22% -> 71.08%`), at `~0.135 ms/swap` amortized across 4 chips.
- **75% sweet spot:** frees **15.3 GiB** of cluster GDDR6 while holding **97.13%** pick hit rate and **82–83%** of all-resident
  output throughput (`220.5 tok/s` at 4K, `192.6 tok/s` at 1K).
- **Prefill link bound:** at `T = 4096`, nearly every cold expert receives `>= 1` token per layer, so prefill scales with
  `(1 - budget) * 48 * 512 * 691 KB / 7.16 GB/s` (matching the 6,143 / 3,210 / 2,429 tok/s curve). Decode at 50% and 38% will
  gain further headroom once B3's Zen 5 AVX-512 CPU expert lane handles low-route misses in parallel with PCIe pulls.
- Final `tt-smi -r` + `engine_smoke start,bitexact,quit` on `pg-config.txt` passed (0 AER).

## 3. Runtime expert count E and top-k K (B1b; measured, queue261 + queue265, 2026-12-10)

### 3.1 What changed (`848d563c`, `583876d6`, `5505a7da`, `5229d085`)

Every MoE layer descriptor carries `moe_ek = E | (K << 16)` (a zero field means 512 / 10). E is a multiple of 64 in 64..512 and K
is in 1..10, per layer. Before B1b the three serving images, the loaders and the host tier had E = 512 and K = 10 built in; the
Coder pack (256 experts) and DeepSeek V4.1-Flash (top-6) need other values.

- **Decode** (`qwen38_dec_moe.h`): E/16 + 1 router strips, E/64 groups of 4 strips (64 experts a group), the softmax over the
  first K of the 10-wide selection, (K + 1) x 10 SwiGLU pieces a chip, and the down split `k_split = (K + 2) / 2` routes in half 0
  and the rest plus the shared expert in half 1 (6 | 4 + shared at K = 10, as before).
- **Batch / MTP** (`qwen38_bm_moe_rtr.h`, `qwen38_bm_moe.h`, `qwen38_bm_mtp_ops.h`): router tasks from E; 4 router groups instead
  of 8 when E/16 is not a multiple of 8 (E = 64, 192, 320, 448); the shared-gate logit at index E; unions and softmax over K
  routes a row; (K + 1) x rows route totals.
- **Prefill + TRISC** (`qwen38_pf_moe*.h`, `brisc_qwen38_prefill.cpp`, `trisc_gdn.h`): (E >> 6) + 1 router N-blocks, E/16 faces,
  TRISC argument `rows | E/16 << 16 | K << 24`, lanes k >= K carry the no-expert id 512 (`head[512] = -1` in the extract) and
  weight 0, histogram and combine over k < K.
- **Host**: the loader reads each layer's E from `mlp.gate.weight` (the backbone must agree; the MTP layer may differ) and K from
  the `.ttq` header's reserved low byte (0 = 10) or `TT_Q38_TOP_K_OVERRIDE` (1..10); uploads, slot tables, the host arena and the
  host tier follow E; `finalize_qwen38_ttq(dir, top_k)` writes both into the header; the converter takes E from the pack and
  `--top-k` (default: the pack's `expert_used_count`). The `[serve] Expert slots:` line ends with `experts=E(mtp=E) top_k=K`.

Code size (text + data): `brisc_qwen38_batch_mtp.elf` 162,456 -> 162,652 B (164 B left of 162,816; B3 must reclaim first),
`_test.elf` 162,332 -> 162,544 B, decode 116,104 -> 117,132 B, prefill (with bss) 161,838 -> 162,394 B, each TRISC image -36 B.

### 3.2 Gate results (measured, `probes/p1/ql/b1b/`, `-pf2/`, `-pfdiag*/`, `-pfbase/`)

Library from `HEAD 5505a7da` (queue261) and `5229d085` (queue265), Q2_0 pack, 131K context, MTP-4, BF16 router, BFP8 shared
expert, dense HiFi2, 1,350 MHz. Peak chip temperature 61.7 C, 0 thermal trips, 0 AER, 0 IOMMU faults.

- **Synthetic single-layer MoE checks against the host proxy** (`tt-lab qwen38-{dec,bm,pf}-check --only moe`; on silicon every
  expert of the E/K cases has weights and the router rows are random, so routes spread over all E experts):
  - decode: 11/11 (the 3 old cases and E/K = 512/8, 256/8 x 2 formats, 192/9, 128/3, 320/4, 64/1, 64/2), top-k ids exact, zero past
    K, rel_rms <= 1.3e-3;
  - batch: 35/35 (E/K = 512/10, 512/8, 256/8, 192/10, 320/9, 128/3, 256/2, 64/1 at R = 1, 4, 8, 20, 32; unions of 1 to 182 experts),
    rel_rms <= 1.1e-3;
  - prefill: 10/10 (E/K = 512/10, 512/8, 256/8, 320/9, 128/3, 64/1 at T = 2048; 256/8 BFP8 and BF16, 192/10 BF16, 64/2 at
    T = 4096): routes = T x K, the device's route row of the checked token equal to the host top-k / softmax of the device's
    router logits (ids, weights within 1 BF16 ulp, the no-expert id and weight 0 in lanes k >= K).
- **Bit-equality at (512, 10)** on the 13 acceptance records: MTP-4 at 100% (identity table, `TT_Q38_CHECK_ROUTES=1`), 100% with a
  permuted table, 38% host tier (`TT_Q38_VERIFY_SWAPS=1`: 1,445,856 read-backs, 0 errors, 15,061 swaps) all 13/13 equal to the A4
  records; Track 1 (`--lab-mtp 0`) 13/13 equal to B2's Track 1 streams; route check 1,129 / 1,619 forward commands, 0 with a
  differing chip. The prefill bench output at (512, 10) equals the library before B1b at T = 2048, 3072 and 4096 (same rel_rms and
  output rms to 5 digits, queue264).
- **Runtime K = 8 at E = 512** (`TT_Q38_TOP_K_OVERRIDE=8`): 13/13 records end, the repeat round is bit-identical, route check 0
  diffs (2,278 MTP-4 / 1,627 Track 1 commands), the log reports `top_k=8`. The text stays on topic (2/13 records token-identical
  to K = 10; not gated).
- **Speed** (2 runs each, 256 greedy tokens, start below 50 C): MTP-4 1K / 4K / 32K **8,029 / 232.3**, **14,162 / 267.8**,
  **12,368 / 228.0** prompt / output tok/s (B2: 8,029 / 232.2, 14,142 / 267.8, 12,387 / 228.1; output 100.0% at every length,
  tokens equal to B2's); Track 1 4K 14,288 / 182.8 vs 14,202 / 182.6 with B2's library (100.1%, tokens equal).
- Serving smoke on `pg-config.txt` after `tt-smi -r`: pass.

The frozen gate script printed `VERDICT B1b: FAIL` for two reasons outside B1b; both were followed up:
1. Its thermal summary passed all step logs to `thermal_log.py summary`, which takes one file (the per-step summaries above).
2. The prefill bench check missed its bound (rel_rms 0.06-0.11 > 0.03) at T = 4096 for E = 256 / 192 / 64. The checked route
   output is an exact multiple of the reference (rel after a least-squares scale 0 to 2e-7) with a factor of 0.981 at T = 2048 and
   0.90-1.11 at T = 3072 / 4096, also at E = 512 and identically on the library before B1b; the device's route rows are exact. The
   check now verifies the route row and, for T > 2048, the expert math after the scale (`5229d085`, queue265: 10/10).
   Later reading showed that this bench cannot tell routes apart, so its factor is no evidence of a pairing error:
   - every expert strip it uploads holds the same bytes (strip offsets are multiples of 256), so any route's output is a multiple
     of one vector;
   - `run_bench_moe` groups the routes without the sharded router's merge (`pf_moe_route_finish`) at T = 2048 / 4096.

   The serving layer itself was then checked on random experts (§3.3): it pairs every route with its own weight.

### 3.3 The serving prefill MoE layer (measured, queue266-271, 2026-12-11)

- **What runs:** `qwen38-pf-check --only moe-full` (`qwen38_pf_check_moe_full.h`). Bit 0 of the bench command's `arg0` calls the
  serving `pf_run_moe_full_layer` itself: router, shared expert, routed experts scattered by (token, k), the K-way combine and the
  4-chip reduce-scatter.
- **Inputs:**
  - random BFP4 experts, different on every chip and DRAM channel, in the uploader's layout;
  - a zero shared expert;
  - x ~ U[-1, 1) as BFP8 (the serving form) or BF16;
  - router logits with a std of about 2.
- **Reference:** a float host forward per token (48 sampled tokens) on the device's own router logits.
  - A second reference rotates each token's route weights by one rank. It has to miss by more than 3x the bound, or the case
    could not see a wrong weight.
  - Tokens 0..15's routed partials are read from L1 before the combine and checked one (token, k, chip, half) at a time.
- **Results (`probes/p1/ql/pfmoe-full/check-pf6/`, 9/9 PASS, 0 AER):**

  | case | max rel of the output (bound) | rotated-weight median |
  | --- | ---: | ---: |
  | E 512, K 1 (control: every weight is 1), SwiGLU BF16 | 1.08e-2 (0.02) | - |
  | E 512, K 10, T 4096, SwiGLU BF16 | 1.10e-2 (0.02) | 0.72 |
  | the same with BF16 x | 1.37e-2 (0.02) | 0.73 |
  | E 512, K 10, T 4096, SwiGLU FP8 (layers >= 1) | 3.12e-2 (0.06) | 0.72 |
  | V = 3000 of T = 4096 (router not sharded) | 3.20e-2 (0.06) | 0.71 |
  | T 2048, BFP8 router | 3.07e-2 (0.06) | 0.72 |
  | E 256, K 8 | 3.19e-2 (0.06) | 0.77 |
  | E 192, K 6 | 3.25e-2 (0.06) | 0.67 |

  - Every case: route rows exact (where the router is sharded) and a second run bit-identical. With zero experts the output is
    exactly 0.
  - Partials:
    - with BF16 SwiGLU, every (token, k, chip, half) is within the bound of `w_k * expert_k(x)`;
    - with FP8 SwiGLU, the partials hold 64x that (the combine undoes the 2^-6) within 2.3-3.2e-2.
- **The firmware hook does not change serving:** the 13 records replayed on the hooked library equal the A4 records 13/13 (queue266).
- **Found on the way: a BFP4 nibble 0x8 (sign bit, zero magnitude) decodes as inf on the device.**
  - Evidence (queue270): random nibbles gave inf in every partial; the same data with odd nibbles gave the right values.
  - The converter's packer never writes it: `requant.cpp` `pack_bfp_value` returns 0 for a zero magnitude.
  - Any new BFP packer (DeepSeek's converter) must do the same.
- **Conclusion:** serving prefill pairs every route with its own weight. B1b's open item is closed.

## 4. The CPU expert lane's inputs (B3-0)

**Question:** what does a routed expert cost tt-lab's device in a real decode, how much time does the MoE stage give a CPU lane to
hide in, and how much do the CPU lane and device pulls slow each other on the host's shared DDR5? The lane's design (routing to the
host in time, the host partial added at the FP32 sum, the pull-or-CPU choice) is in gdn's B3 design note; these are its measured
inputs.

### 4.1 What was run
- **Run:** queue245 (2026-12-07 13:41-13:59Z; `probes/p1/ql/b30/` in the data directory), script `ql-b30.sh`. No AER or IOMMU line;
  `tt-smi -r` around it; our engine smoke passed after it. (A first attempt was cut off at its fourth step when the session that ran
  it ended; its three bm-check runs agree with the rerun's within 1%.)
- **Binaries:** tt-lab from main 3f27fb11, whose `qwen38-pf-run` prints each Track 2 hand-off command's device status
  (HANDOFF-DIAG: stage cycles, `moe_unique_experts`, host time; tool only, libstrata_lab.so unchanged); B0b's tt-lab for the pulls;
  `bench_q2_lane`, Strata's ExpertPool on random Q2_0 experts read cold from DRAM (7 workers on cores 1-7, n = 10 experts, 2 tokens).
- **Weights:** the converted Strata Q2_0 pack (`lab-weights/q2_0-99f2c6a2f433`), TT_Q38_PREFILL_AICLK=0, 1,350 MHz.

### 4.2 The MoE stage on the device (measured)

tt-lab's own MoE check (`qwen38-bm-check --only moe`, synthetic routes, three runs within 1%):

| rows R | unique experts | MoE step |
| ---: | ---: | ---: |
| 1 | 10 | 37.1 µs |
| 4 | 32 | 72.6 µs |
| 8 | 46 | 97.5 µs |
| 20 | 60 | 158.7 µs |
| 32 | 63 | 191.9 µs |

Real decode on the converted pack (`qwen38-pf-run`, 256 tokens, the hand-off commands the lab backend also issues):

| run | tok/s | MTP accept | tokens a round | verify (device) | MoE a layer | unique experts a layer (p10-p90) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K, t2 (R = 1, no MTP) | 155.9 | | | 6.34 ms a token | 34.2 µs | 10 |
| 1K, t2-mtp4 (R = 5) | 224.4 | 41.0% | 2.64 | 9.24 ms | 71.0 µs | 31.3 (27.8-35.8) |
| 4K, t2-mtp4 | 244.4 | 49.4% | 2.98 | 9.60 ms | 70.5 µs | 30.8 (26.9-35.3) |
| 32K, t2-mtp4 | 254.7 | 54.3% | 3.17 | 9.83 ms | 70.9 µs | 31.3 (28.5-36.0) |

- **A resident expert costs the device about 1.24 µs.** Across the verify commands, the MoE time a layer fits 32 µs + 1.24 µs x U
  (U = unique experts in the layer). The design note's estimate was 1.8 µs. The bm-check fit, 2.76 µs an expert, is an upper bound:
  its rows grow with its experts.
- **The MoE stage is the window.** At R = 5 it is about 71 µs a layer, 3.4 ms of the 9.2-9.8 ms verify (36%). The lane's work for a
  layer is free while it fits inside the part of that window after the union is known; the design note assumed 60 µs.
- **A round** is a verify (9.2-9.8 ms), a draft (2.2-2.3 ms) and a rollback or MTP prefill (0.14 ms). Draft commands run no MoE.
- The three MTP-4 rates equal the A3 preview's on the same weights within 0.01 tok/s (queue241: 224.35 / 244.35 / 254.74), with
  the same acceptance: the logging does not slow the decode. (The script's speed line compared 4K with 233.39, which is the
  preview's rate on tt-lab's own weights, not on the pack.)

### 4.3 The CPU lane and device pulls on one memory bus (measured)

| case | CPU lane (GB/s of expert bytes) | device pulls |
| --- | ---: | ---: |
| CPU alone | 32.3 | |
| pulls alone, 1 chip | | 7.16 GB/s |
| pulls alone, 4 chips | | 28.65 GB/s |
| both, 1-chip pulls | 31.2-31.7 | 7.17 GB/s |
| both, 4-chip streams | **21.8** (-33%) | **25.4-26.7 GB/s** (-7 to -11%) |
| both, 4-chip expert fetches | | 27.2-27.4 GB/s (-5%) |

- One chip's pulls and the CPU lane do not slow each other.
- Four chips pulling at full rate and the CPU lane together reach about 48 GB/s of the host's DDR5. The CPU lane loses a third of
  its rate; the pulls lose up to a tenth. So the cost model's `d` is not zero: a CPU expert costs about 1.5x as long while four
  chips pull at full rate.

### 4.4 What it means for B2 and B3
- **A device miss costs about 78x a resident expert:** a quarter-expert pull is about 97 µs (§1.5) against 1.24 µs on the device.
  B2 must hide its pulls (lookahead, swaps between steps); one in-step miss a layer costs about as much as the whole MoE stage.
- **The CPU lane fits about one expert a layer in the window.** A CPU expert takes 36-66 µs at 1-5 tokens (design note §4, cold
  DRAM), against a window of at most about 71 µs at R = 5. A second CPU expert in the same layer extends the step, and while the
  chips pull at full rate each CPU expert is about 1.5x slower.
- **Unique experts a layer:** 10 at R = 1 and about 31 at R = 5 (p90 36). With an expert budget below 100%, that is how many slots a
  layer's verify touches.

### 4.5 Not measured
- The lane's own overhead a layer (`oc`: the routing record to the host and the partial back). It needs firmware changes (the design
  note's F1-F5) and a device-to-host write probe.
- The part of the MoE window after the union is known (the device's stage cycles give the whole MoE stage only).

## 5. B3 step 0: code headroom in the serving batch-MTP image (measured, queue272, 2026-12-11)

The serving `brisc_qwen38_batch_mtp.elf` had 164 B left of its 162,816 B text+data cap; the CPU lane's firmware (B3 F1-F5) needs
more.
- **Changes** (only the two batch_mtp images change; every other image builds byte-identical):
  - the B0 pull-stress helper (`bm_wait_round_pull_stress`, its flag and setup) builds only with
    `make.py --env TT_BM_PULL_STRESS=1` (`-DTT_BM_WITH_PULL_STRESS=1` for firmware and host); a default build throws if
    `TT_Q38_P2P_PULL_STRESS` is set: -476 B;
  - `q38_expf`, `q38_sigmoid` (one expf and one recipf, the same operations per branch) and `q38_rsqrtf` are out of line in the
    batch_mtp images only (`-DQ38_MATH_OUTLINE=1`): -1,560 B. Their calls there are once per row, head or route, never per element.
    The firmware builds with `-ffp-contract=off` and without `-ffast-math`, so a call runs the same IEEE operations in the same order.
- **Sizes (text+data):**

  | image | before | after |
  | --- | ---: | ---: |
  | batch_mtp (serving) | 162,652 B | 160,616 B (2,200 B free) |
  | batch_mtp_test | 162,544 B | 160,984 B (1,832 B free) |
  | batch_mtp with `TT_BM_PULL_STRESS=1` | - | 161,092 B (1,724 B free) |

- **Gate (`probes/p1/ql/b3r/`, library `bbd1f57a`; peak 62.0 C, 0 trips, 0 AER, 0 IOMMU):**
  - device checks: `qwen38-bm-check --only moe` PASS (35 E/K cases), `qwen38-sample-check` and `qwen38-grammar-check` ALL PASS,
    `qwen38-pf-check --only moe-full` 9/9;
  - 13 records, MTP-4: identity, `permuted:1` and the 38% host tier (`TT_Q38_VERIFY_SWAPS=1`) all 13/13 equal to the A4 records,
    route check 1,129 commands with 0 differing chips;
  - speed MTP-4 1K / 4K / 32K: **8,032 / 232.0**, **14,132 / 267.5**, **12,377 / 227.8** tok/s (B1b 8,029 / 232.3, 14,162 / 267.8,
    12,368 / 228.0; output 99.9% at every length, tokens equal).
- Not taken (each changes behaviour): dropping the non-gr32 / ttsim paths (~2.8 KB; they also serve configurations with fewer
  cores, possibly T1), `TT_BM_OP_BENCH_MVMUL` (~0.9 KB, vision), the trace recorder (~0.35 KB, useful for B3 profiling).

## 6. B3 step 1: device writes into pinned host memory (measured, queue273, 2026-12-11)

The CPU lane needs a record from the device every layer (design note §2.3). B0/B2 proved device reads of pinned host memory;
this measures the other direction.
- **Approval and safeguards:** owner-approved 2026-12-11.
  - Each chip pins one 1 MiB anonymous buffer (2 MiB-aligned mmap, `MADV_DONTFORK`, pre-dirtied).
  - The pin is `TENSTORRENT_IOCTL_PIN_PAGES` with flags 0: `FOLL_WRITE` and `DMA_BIDIRECTIONAL`. The device uses the IOVA in
    the PCIe tile's low window, with no iATU region.
  - On exit the tool halts the cores, waits 10 ms, unpins, then unmaps.
- **Tool:** `tt-lab bench-hostread --write-bytes N [--exchange M]` (`brisc_hostread.cpp` modes 1 and 2). A core writes the record
  with acked NoC writes to the PCIe tile, does a 64 B non-posted fence read, then writes a 64 B trailer carrying the sequence
  number.
  - The host polls the trailer in its own RAM. It then checks every byte, and checks that the 4 KiB past the record are untouched.
  - With `--exchange`, the host also MMIO-writes an M-byte partial and a sequence word into the core's L1, and the core checks
    every word.
- **Results** (`probes/p1/ql/b3p/`; 7 steps; every byte verified; 0 AER, 0 IOMMU; peak 48.4 C; medians, with p99 / max):

  | step | host sees the record | device: issue -> acked | round trip on the device |
  | --- | ---: | ---: | ---: |
  | 64 B, 1 chip | 7.4 us after go | 10.8 us | - |
  | 4 KiB, 1 chip | 13.5 us | 13.0 us | - |
  | 43 KiB (the R = 5 record), 1 chip | 58.0 us | 13.6 us | - |
  | 43 KiB, 4 chips | 60.0 us | 10.1 us | - |
  | + 12,800 B partial back, 1 chip | 58.2 us | 13.7 us | 39.1 us (p99 54.7) |
  | the same, 4 chips, 1,000 iterations | 60.1 us | 12.0 us | **40.4 us** (p99 55.0, max 156.1) |

  - "Round trip on the device" runs from the start of the record write until the device sees the host's partial and sequence word.
  - The host's MMIO write of 12,800 B plus the sequence word takes 14-17 us (median).
- **What it means for B3:**
  - Device writes into pinned host memory work on this host.
  - The lane's communication overhead is about 40 us at R = 5, against the design note's estimate of 20 us, a MoE window of
    about 71 us (§4), and 36-66 us of CPU time per expert.
  - The record's 40 KB activation block is the slow part. The plan is to send it when the MoE stage starts, before the router,
    and to send only the header and the CPU routes after the union.

## 7. B3: the CPU expert lane (measured, queue274-277, 2026-12-11)

- **What runs** (`849edb03`):
  - **Firmware.** The batch-MTP image gets an opt-in flag (`TT_BM_FLAG_CPU_LANE`).
    - In each layer, some missed experts go to the host CPU: forced experts first, then the misses with the fewest routes
      beyond the layer's pull count. At most 16 a layer, and at least one expert stays on the device.
    - Chip 0's root sends the record: X_ACT when the MoE stage starts, then the routes, the CPU ids and the header after the
      union. It goes into a pinned device-writable host buffer (§6), or into DRAM read over BAR.
    - The host answers with each chip's FP32 partial and a sequence word. The block owners add that partial before the single
      BF16 rounding.
  - **Host.** Strata's own `ExpertPool` computes the pack's GGUF experts in place: unmodified upstream `src/kernels/cpu`, 7
    workers on cores 1-7.
  - **Switches.** `TT_Q38_CPU_LANE=1`, `TT_Q38_CPU_LANE_PACK=<dir>:<tier>`, `TT_Q38_CPU_LANE_CPU=N` (N CPU experts a layer;
    fixed pick rows for now, no cost model), `TT_Q38_CPU_LANE_FORCE`, `TT_Q38_CPU_LANE_DRAM`. The engine log prints the lane's
    figures per request.
  - batch_mtp is 162,272 B with 544 B free.
- **Lane off** (`probes/p1/ql/b3f/`, queue274): device checks pass, the 13 records match A4 13/13, speed is 99.9% of B3 step 0.
  queue277's lane-off runs gave the same tokens as B2's at 75 / 50 / 38% (6/6 each).
- **Plumbing** (`probes/p1/ql/b3l/`, queue276; experts 0..63 of every layer forced to the CPU at a 100% budget):
  - 13/13 streams ended, and the second round was bit-identical.
  - The DRAM-record route gave the same tokens.
  - 9/13 records equal A4's. Exactness is not expected: the CPU runs Q2_0 with int8 activations.
  - G7 49/50; Ref A' hard 14 (bound 15; A3 had 11).
  - 0 AER.
- **Speed** (`probes/p1/ql/b3s/`, queue277; MTP-4 with B2's host-tier settings; output tok/s, 2 runs each; peak below 62 C):

  | budget | lane off | lane, 1 CPU expert | lane, 2 CPU experts | 2 vs off |
  | --- | --- | --- | --- | --- |
  | 75% 1K / 4K / 32K | 192.3 / 220.2 / 166.2 | 194.1 / 214.6 / 174.5 | 197.7 / 217.2 / 183.9 | +3 / -1 / +11% |
  | 50% | 126.9 / 137.8 / 96.9 | 137.8 / 140.1 / 108.7 | 142.7 / 150.4 / 117.3 | +12 / +9 / +21% |
  | 38% | 88.8 / 98.9 / 73.0 | 100.4 / 109.9 / 83.0 | 104.0 / 111.9 / 91.7 | +17 / +13 / +26% |

  - The host spends 160-300 us per record, of which only 73-128 us is the experts' compute.
  - Most of the rest is the four chips' 12.8 KB partial writes done one after another. Each takes about 15 us, per the §6 probe.
  - On the device, the root waited 20-100 us for the partial per lane layer.
- **Quality with the lane on real misses** (`probes/p1/ql/b3q/`, `b3q2/`, queue281-282; Ref A' over the 13 records, G7 = GSM8K
  first 50; Ref A' read from each run's `check.json`):

  | budget, CPU experts a layer | CPU experts a request | G7 | Ref A' hard (bound 15) |
  | --- | ---: | ---: | ---: |
  | 50%, 2 | ~4,700 | 49/50 | 9 |
  | 38%, 2 (run 1 / run 2) | ~7,400 | 49/50, 49/50 | **19 / 19** |
  | 38%, 1 | ~4,200 | 49/50 | 11 |

  - The extra mismatches grow with the number of experts computed on the CPU (int8 activations).
  - The near-miss margins are 0.27-0.52 nats.
  - So the lane passes the plan's quality bounds at 50% with 2 CPU experts and at 38% with 1; 38% with 2 fails Ref A'.
  - Speed at those settings, against the lane off: 50%, 2 experts: +12 / +9 / +21%; 38%, 1 expert: +13 / +11 / +14%.
  - queue281 and queue282 printed `VERDICT ... PASS` lines that are wrong: their Ref A' check did not reach the verdict (a pipe
    status in one case, a heredoc indentation slip in the other). The table above is from the check files.
- **B3 closes with N by budget** (owner, 2026-12-11).
  - With `TT_Q38_CPU_LANE=1` and no `TT_Q38_CPU_LANE_CPU`, the engine picks N from the expert budget:
    - 75% or more: 0 (the lane stays off);
    - 50-74%: 2;
    - under 50%: 1.
  - It logs `[serve] CPU lane: N CPU expert(s) a layer at a B% expert budget`.
  - Wider CPU activations, which would allow more CPU experts at a deep budget, are left for DeepSeek, where the lane carries
    much more.
- **Possible later steps:**
  - write the partials to the four chips in parallel;
  - a cost model that picks N per layer (it should pick 0 at 75% / 4K);
  - possibly gate and up fused in the CPU kernel (B3-0's repacked blob: 36-66 us an expert against the GGUF path's ~60-90 us).

