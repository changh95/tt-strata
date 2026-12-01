# Host tier facts of the QuietBox 2 (T2 bring-up, Stage E, 2026-12-02)

Measured on T2: 4 Blackhole chips on 2 p300c cards, each chip on PCIe Gen4 x4; IOMMU domain `DMA-FQ` (translating); KMD 2.11.0; Linux 6.17;
Ryzen 7 9700X, 249 GB RAM. Evidence: `docs/tt/evidence/t2-e-2026-12-02.json`; raw in `strata-data/probes/t2-e1-*`, `t2-e2-*`. These are inputs
for the T1 (one p150) and DeepSeek (host tier) plans, not a plan.

## E1: pins
`tt/bench/pin_probe.c` calls the driver's PIN_PAGES directly on anonymous memory, on chip 0. Every buffer is written before the pin, and every run
is under `timeout -s KILL`.

| pin | result |
| --- | --- |
| 4 MiB, read-only flag | works (the Galaxy's identity domain refused the flag) |
| 4 MiB on 4 KiB pages (not physically contiguous) | works (the Galaxy's domain needed physically contiguous pages, so 2 MiB was the largest pin) |
| 2, 4, 16, 64, 256, 1024 MiB on huge pages | all work, 0.008-0.46 ms each |

- The addresses the driver returns are IOMMU addresses, all below 4 GiB so far.
- Pins larger than 1 GiB were not tried (the approved range).
- tt-metal agrees: `GetMemoryPinningParameters` reports no pin count or size limit, `can_map_to_noc` and read-only support.
- A pin of a *private file mapping* is a different case: it looped in the kernel on this host (`docs/incidents/2026-12-02.md`). Host-tier memory
  must be anonymous memory (or a shared mapping) that the process has written, never a borrowed view of a `MAP_PRIVATE` file.

## E2: how fast a chip reads host memory
`tt/bench/host_read_bench.cpp`: Tensix cores read a pool of 64 pinned 2 MiB chunks (128 MiB) over PCIe in 16 KiB reads, 4 GiB per point. The host
checks samples of every chunk; all matched.

| chip | 1 core | 2 cores | 4 cores | 8 cores |
| --- | ---: | ---: | ---: | ---: |
| 0 | 5.3 (batch 1) - 6.9 (batch 8) | 7.2 | 7.2 | 7.2 |
| 1, 2, 3 | | 7.2 | 7.2 | |

- **7.2 GB/s per chip**, about 91% of a Gen4 x4 link's 7.88 GB/s. The link is the limit, as on the Galaxy's x8 chip (28.4 GB/s, 90% of Gen5 x8).
- All four chips at the same time: **not measured**. The bench opens one device, and the rule is one device process at a time. Whether the four x4
  links add up to about 29 GB/s depends on the host's root ports. That needs a bench that drives four devices from one process.
- Running the bench: make one whole board visible (`TT_VISIBLE_DEVICES=0,1` or `2,3`). With a single p300 chip visible, UMD calls the cluster
  CUSTOM and refuses to open it without a mesh graph descriptor.

## E3: memlock and RAM
- `ulimit -l` is 31.2 GiB, but the driver's pins do not count against it. KMD 2.11.0 does no `locked_vm` or `pinned_vm` accounting
  (`/usr/src/tenstorrent-2.11.0/*.c`). So no system change is needed for pins; host RAM (249 GB) is the limit.
- For scale, from `docs/recon/2026-11-11-models.md` (not measured here). DeepSeek V4.1-Flash's Coder pack is about 151 GiB in bfp4_b, and its
  shared Engram is 110.6 GB (IQ4_NL). Both together would need more than this host's RAM if both lived on the host. How much of the experts the four
  chips' DRAM holds, and which part goes to the host, is a question for the Phase 2 plan.

## For T1 (one p150a, PCIe Gen5 x16, another machine)
Nothing here is T1's own number. T1's host reads must be measured on T1. If its link behaves like the two measured so far (90-91% of the link's
theory), Gen5 x16 would give about 57 GB/s; that is a prediction, not a measurement.
