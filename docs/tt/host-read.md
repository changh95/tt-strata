# Host-read bandwidth of the x8 chip (M0 Stage D2, x8 part; risk R3, ADR-006)

Measured 2026-11-11 on the x8 chip `0000:46:00.0` (`/dev/tenstorrent/13`, tray 2), through `tt/tools/chip run --x8` under `strace -f -e trace=openat,open,ioctl`.
Link read from sysfs after the runs: `current_link_speed` 32.0 GT/s (Gen5), `current_link_width` 8. Host: AMD EPYC 9354P (L3 256 MiB in 8 instances), 566 GiB RAM shared with other agents, kernel 6.8.0-107, tt-kmd 2.10.0,
`iommu=pt` (identity domains). Software: tt-metal `v0.83.0-dev20261107` built Release (PINS.md), our tools `tt/bench/host_read_bench.cpp`, `tt/bench/kernels/host_read.cpp`, `tt/bench/build_host_read.py`.
Evidence: `docs/tt/evidence/stage-d2*.jsonl`; strace logs in `/home/ttuser/experiments/strata-data/strace/stage-d2*.log` (verdict of `tt/tools/strace_devices.py` for every run: node 13 only, its own hugepage file, ioctl on node 13 only, no violation);
12 lines (Stage D1 and D2, none killed) in `tt/bench/runs.jsonl`.

## What was measured
- The pool is `N` separate 2 MiB pins of anonymous THP memory (the only pin size that works here: `docs/tt/host-pin.md`), each pinned with `PinnedMemory::Create(map_to_noc=true)`; the kernel gets the bus address of every chunk as a runtime argument.
- A Tensix data-movement kernel (`RISCV_0`, NOC0) on 1 to 16 cores reads the whole pool repeatedly over PCIe into L1. `page` = bytes per read group (split into `NOC_MAX_BURST_SIZE` requests), `batch` = read groups in flight before a barrier.
  The pattern is the one tt-metal's own device-pull kernels use (`tests/tt_metal/tt_metal/test_kernels/misc/socket/pcie_noc_utils.h:30-39`).
- Time = host wall clock around `EnqueueMeshWorkload` + `Finish`, minus the launch cost (0.7-1.0 ms, the fastest of five runs without timed passes); every point moves 4 GiB in total (the 128 MiB pool and the page sweep) or 8 GiB (the 256 MiB pool at 16 KiB).
  Rate = bytes / time, GB = 10^9 bytes. One sample per point, no repeats.
- Correctness: before every timed pass the kernel reads the first and last 1 KiB of every chunk into L1 and the host compares them with the fill pattern. All 43 checks matched (6 before the timed passes, one per run, and 37 after timed passes); none failed.

## Result (GB/s)
| pool | cache | page | cores | batch 1 | batch 4 | batch 8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 128 MiB | none | 16 KiB | 1 | 11.4 | 21.0 | 24.2 |
| 128 MiB | none | 16 KiB | 2 | 22.4 | 28.4 | 28.5 |
| 128 MiB | none | 16 KiB | 4, 8, 16 | 28.3-28.6 | 28.4 | 28.4-28.5 |
| 256 MiB | none | 16 KiB | 1 | | 21.0 | 24.2 |
| 256 MiB | none | 16 KiB | 2, 4, 8 | | 28.2-28.5 | 28.4 |
| 256 MiB | 1 GiB written before each timed pass | 16 KiB | 1 | | 21.0 | 24.1 |
| 256 MiB | 1 GiB written before each timed pass | 16 KiB | 2, 4, 8 | | 28.4 | 28.4 |
| 256 MiB | 1 GiB written before each timed pass | 4 KiB | 1 | | | 16.8 |
| 256 MiB | 1 GiB written before each timed pass | 4 KiB | 4 | | | 28.5 |
| 256 MiB | 1 GiB written before each timed pass | 1 KiB | 1 | | | 7.3 |
| 256 MiB | 1 GiB written before each timed pass | 1 KiB | 4 | | | 12.9 |

## What it says
1. **The x8 chip reads host memory at about 28.4 GB/s**, flat from 2 cores up (16 KiB reads) and the same with and without pushing the pool out of the host's L3 (the link is the limit, not host cache). That is about 90% of the 31.5 GB/s theory of a Gen5 x8 link.
   Reference value (not measured here): tt-metal#64622 reports 6.2-6.5 GB/s for the x8 chip with its socket path (a per-page hand-shake); this kernel streams without hand-shakes, so the two numbers are different methods, not a contradiction.
2. **Read size matters.** With 4 cores: 1 KiB reads give 12.9 GB/s, 4 KiB reads 28.5 GB/s. Host-tier reads of experts must be issued in pieces of at least 4 KiB, with at least 4 cores reading at the same time.
3. **The 2 MiB chunk pool costs no bandwidth.** The kernel looks up one bus address per 2 MiB chunk; the data read was correct in every run although the chunks sit at unrelated physical addresses.
4. tt-metal on this host: `GetMemoryPinningParameters` returns `{0, 0, false, false}` and UMD logs `IOMMU: disabled` (identity domain), as the source reading said (`docs/tt/host-pin.md`), yet `PinnedMemory::Create(map_to_noc=true)` of a 2 MiB region works and `get_noc_addr` gives an address the kernel can read
   (`pcie_xy_enc` `0x613`, address = the physical address, e.g. `0x6e2b200000`). This was the first full tt-metal open/close of a chip on this stack: it opened chip 13 only, and closed cleanly.
5. Arithmetic, not a measurement of decode: one routed expert is 2,764,800 B in bfp4_b, top-10 over 48 layers is 1,327,104,000 B per token. At 28.4 GB/s that is 46.7 ms per token, so a decode that reads every expert from the host over this link cannot exceed about 21 tokens/s on the x8 chip,
   less whenever anything else uses the link, more with every expert that is already on the chip. The single-chip tiered mode (ADR-006) needs an on-chip expert cache to go beyond that.

## Limits
One x8 chip, one host load at that moment (other agents share the CPUs and memory); one sample per point; page and batch swept only partly (page 16 KiB fully, 4 KiB and 1 KiB with batch 8); cores 1-16 in row order starting at `(0, 0)`; one kernel (`RISCV_0`) per core, nothing else running on the chip;
the x1 chip is not measured and will not be (owner's decision 2026-11-11: users run x16 or x8; x1 chips are for build and hang checks only); a pool of at most 256 MiB (the runtime-argument limit of 341 words allows 128 chunks per kernel; a larger pool needs the table in L1 or DRAM);
the P150 desktop (Gen5 x16) is not measured and may be higher.
