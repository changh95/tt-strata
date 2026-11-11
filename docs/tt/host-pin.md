# Host pinned memory on this host: what a pin can be (M0 Stage D1; risk R3, ADR-006)

Measured 2026-11-11 on the x8 chip `0000:46:00.0` (`/dev/tenstorrent/13`, tray 2). Host: kernel 6.8.0-107, tt-kmd 2.10.0, boot parameter `iommu=pt`, THP `madvise`,
566 GiB RAM shared with other agents. Tool: `tt/bench/pin_probe.c` (raw `PIN_PAGES` / `UNPIN_PAGES` ioctls on the one leased node; no UMD, no tt-metal, no firmware or Ethernet contact),
run through `tt/tools/chip run --x8` under `strace -f -e trace=openat,open,ioctl`. Evidence: `docs/tt/evidence/stage-d1-*.jsonl`; strace logs in `/home/ttuser/experiments/strata-data/strace/stage-d1-*.log`
(verdict of `tt/tools/strace_devices.py` for all four runs: node 13 opened, ioctl on node 13 only, no violation, no hugepage file, no other node touched); one line per run in `tt/bench/runs.jsonl`.

## Result
| step | what | result |
| --- | --- | --- |
| `ro` | 4 MiB on THP memory, flag `PIN_PAGES_READ_ONLY` | **`-EOPNOTSUPP` (95)**, in 0.09 ms |
| `plain4k` | 4 MiB on 4 KiB pages (`MADV_NOHUGEPAGE`), plain pin | **`-EINVAL` (22)** |
| `ladder` 2 MiB | plain pin of one THP (2 MiB) | **ok**, 0.036 ms, physical address `0xa2c000000` |
| `ladder` 4 MiB | plain pin of two THPs (4 MiB, all of it huge pages) | **`-EINVAL` (22)**, 4.0 ms; the ladder stops at the first failure, so 64 MiB, 256 MiB and 1 GiB were not tried |
| `chunks` 64 MiB / 2 MiB | 32 separate plain pins over one THP region (64 MiB, all huge pages), then the physical addresses | **all 32 pins ok; the longest physically contiguous run is 2 MiB**: every THP sits at an unrelated address (`0x5b4f800000`, `0x721f200000`, `0x64f2400000`, ...) |

## Why (installed tt-kmd 2.10.0 source, read before the run)
- The eight tray-2 chips sit in `type=identity` IOMMU domains (ADR-006). For such a device the driver accepts a pin only if all pages are physically contiguous: `memory.c:739-742`
  (`page_to_pfn(pages[i]) != page_to_pfn(pages[i-1]) + 1` -> `-EINVAL`, log "pages discontiguous at N"). The flag `PIN_PAGES_CONTIGUOUS` only attests it (`ioctl.h:169`).
- The read-only flag needs a translated domain: `memory.c:638-639` returns `-EOPNOTSUPP` first, before anything is pinned (`is_iommu_translated`, `memory.c:576-580`).
- A translated domain (`type=DMA`) would map any pages to one contiguous IOVA (`memory.c:684-731`); this host does not use it.

## What it means
1. **`PIN_PAGES_READ_ONLY` is not available** (functionally confirmed). Plan B of ADR-006 (read-only pin of mmapped files, one shared page-cache copy) stays closed unless the owner changes the IOMMU domain type.
2. **One pin can be at most as large as one physically contiguous piece of memory: 2 MiB on THP memory here.** A 4 MiB, 64 MiB, 256 MiB or 1 GiB pin of ordinary memory does not work (the 64 MiB survey saw no two neighbouring huge pages;
   one host, one moment, so a luckier layout is possible but cannot be relied on). A host pool therefore has to be **many 2 MiB pins plus a chunk table**: the device kernel looks up the bus address of the chunk that holds the bytes it needs.
   fnx does the same in its 2 MiB and 4 KiB tiers (ADR-006). A pool of 45 GB is about 21,500 pins; one pin took 0.036 ms (measured for one, the total is an extrapolation of about 0.8 s).
3. **tt-metal's own pinning API, from reading its source (not yet run):** UMD calls a domain "IOMMU enabled" only when `iommu_group/type` starts with `DMA` (`pci_device.cpp:103-109`), so on this host `is_iommu_enabled()` is false,
   `GetMemoryPinningParameters` returns `{0, 0, false, false}` (`pinned_memory.cpp:457-459`) and the read-only request is refused in tt-metal before the driver sees it (`pinned_memory.cpp:418-422`, `pci_device.cpp:619-623`). On Blackhole `PinnedMemory`
   maps through `map_for_dma` without the NOC flag (`pinned_memory.cpp:149-152`), which is the path a 2 MiB pin needs; `get_noc_addr` still returns the address the kernel uses (`host_region.cpp:352-363`). Stage D2 checks this by running it.
4. The brief's host tier at its full size needs one of: (a) the 2 MiB chunk pool above (no host change, default), (b) the owner switches the tray-2 chips to translated IOMMU domains (owner only; contiguous IOVAs of any size and read-only pins; the target P150 desktop may already have this),
   (c) 1 GiB hugetlb pages (all 32 are in use by UMD's system memory here, and 2 MiB hugetlb pages are 0). Nothing is decided here: (a) is what ADR-006 now says.

## Limits
One host, one boot, one chip (the x8 chip; the pin is a host-side operation, so another chip would give the same physical layout); physical layout depends on memory fragmentation at that moment; the 64 MiB survey is the only layout sample; no bandwidth is measured yet (Stage D2).
