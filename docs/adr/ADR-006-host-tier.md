# ADR-006: Host tier (pinned host memory read by device kernels)

Status: Proposed. Plan A (a pool of separate 2 MiB pins) needs no host change; Plan B would need an IOMMU change by the owner. Stage D1 measured the pin limits: `docs/tt/host-pin.md`.

## Context
The brief's plan: expert pool files mmapped read-only and pinned with `TENSTORRENT_PIN_PAGES_READ_ONLY`
(tt-kmd >= 2.9, needs IOMMU), one page-cache copy shared by all instances; `dma_address_bits=58` for tt-kmd < 2.10.
Facts found:
- This host: tt-kmd 2.10.0, boot parameter `iommu=pt`, `dma_address_bits=0`, `HugePages_Total` 0, THP `madvise`,
  `ulimit -l` 74,202,936 KiB.
- **Verified read-only on this host:** the eight tray-2 chips are in single-device IOMMU groups 101-108, all
  `type=identity` (boot log: "Default domain type: Passthrough (set via kernel command line)", AMD-Vi). The installed
  tt-kmd 2.10.0 source returns `-EOPNOTSUPP` for `PIN_PAGES_READ_ONLY` when the device's domain is identity
  (`/usr/src/tenstorrent-2.10.0/memory.c:576-580` and `636-642`; the flag is documented at `ioctl.h:172`). So the
  read-only pin fails today. Confirmed by the M0 probe on the x8 chip: `-EOPNOTSUPP` (`docs/tt/host-pin.md`). Plain
  `PIN_PAGES` (flags 0) has no IOMMU condition, **but on an identity domain it needs physically contiguous pages** (`memory.c:739-742`;
  measured on the x8 chip: 2 MiB ok, 4 MiB `-EINVAL`, longest contiguous run 2 MiB over 64 MiB of THP). An earlier version of this ADR said plain pins have no condition: that was wrong. A translating domain needs a host change (boot
  parameter and reboot, or the kernel's per-group type switch, which needs the device unbound from its driver): owner
  only, and not done.
- The Blackhole 58-bit DMA cap is built into the installed tt-kmd 2.10.0 (`blackhole.c:814`, `enumerate.c:338-339`);
  the module parameter (`dma_address_bits=0` here, meaning automatic) is only a workaround for older builds.
- tt-metal#56613: on Blackhole a pinned write of >= 768 MiB from file-backed `mmap` hangs (KMD 2.9.0 report).
- fnx runs under `iommu=pt` with plain `PIN_PAGES` (flags 0) on hugetlb or THP anonymous memory, in 1 GiB / 2 MiB / 4 KiB
  tiers (`tt/fnx/tt/hostmem.py:52,217`), and reads it with `hostmem_read` over the PCIe tile
  (`kernels/hostmem/hostmem.h:32-43`).
- On Blackhole the kernel reads the IOVA directly with no iATU (`pinned_memory.cpp:149-152`); 16 iATU regions x 1 TiB, so a
  45 GB pool is not limited by windows.
- Reported device pull bandwidth (tt-metal#64622): x8 chip 6.2-6.5 GB/s, x1 chip 1.46 GB/s (theory 31.5 / 3.9 GB/s).
- **Hugepages (read from sysfs, 2026-11-11):** 1 GiB pages: 32 in total, all in use (the 32 files `/dev/hugepages-1G/device_N_tenstorrent`, one per chip: UMD's system memory);
  2 MiB pages: 0. fnx's hugetlb tiers are therefore not available here: the pool can only be THP (`madvise`) or 4 KiB pages with a per-page bus-address table.

## Decision (default until the owner decides)
- Plan A: fnx-style `PIN_PAGES` (flags 0) on **anonymous** memory (THP via `madvise`), pinned as **separate 2 MiB pins** (a pin must be physically contiguous on an identity domain, so one THP each) with a chunk table of bus addresses that the kernels read, pool filled from
  the pool files with `read()`; **no file-backed mmap pin** (R3). Each instance has its own pool copy (<= ~45 GB each;
  RAM is 566 GiB). The device path comes from the lease, never `/dev/tenstorrent/0`.
- Plan B (only if the owner changes the IOMMU mode): read-only pin of mmapped files, one shared page-cache copy.
- M0 measures host-read bandwidth with our own kernel on the x8 chip before any design relies on it (Stage D1, the pin limits, is done: `docs/tt/host-pin.md`. Stage D2, x8 chip: **28.4 GB/s** through 2 MiB chunk pins with at least 2 cores and 16 KiB reads (4 cores at 4 KiB; 12.9 GB/s at 1 KiB), `docs/tt/host-read.md`; the x1 chip is not measured and will not be: the owner dropped the x1 bandwidth on 2026-11-11, because users run x16 or x8; x1 chips are for build and hang checks only).

## Consequences
The "one page-cache copy shared by all instances" saving is lost under Plan A. The host-side n-gram table (102.4 GB) is
only gathered by the CPU, so it can still be one shared read-only mmap (ADR-007).
