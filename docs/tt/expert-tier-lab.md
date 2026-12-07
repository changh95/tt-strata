# The expert tier on the tt-lab base (milestone Q-L, phase B)

This document collects what phase B of milestone Q-L measured and built:
- B0: device pulls of pinned host memory (§1);
- B1: expert slot tables;
- B2: host fills with Strata's policies;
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
- The latency of a single quarter-expert fetch: estimated above from the measured rate.
- Pins over 1 GiB.
