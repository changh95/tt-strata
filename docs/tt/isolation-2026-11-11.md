# Stage B: isolation smoke test and tray-2 topology (2026-11-11)

First device contact, read-only, as approved (`docs/tt/stage-b-plan.md`). Every run went through `tt/tools/chip` (flock lease, private namespace with only the leased `/dev/tenstorrent` nodes, 2 cores from the CPU pool, 120 s timeout)
under `strace -f -y -e trace=openat,open,ioctl`. The probe is `tt/tools/probe_topology.py` in the pinned UMD (0.9.16). Raw strace logs and probe outputs are kept outside the repo
(`/home/ttuser/experiments/strata-data/{strace,probes}/`); the per-run verdicts and the topology probe are in `docs/tt/evidence/`.

## Runs
| Run | Chips leased | Result |
| --- | --- | --- |
| B1 | the x8 chip `0000:46:00.0` | rc 0, 0.12 s; opened node 13 only |
| B2, B3 | each of the other seven chips alone (`0000:41`-`45`, `47`, `48`) | rc 0 each; each opened only its own node |
| B4 | all eight, ethernet scan off | rc 0; opened nodes 8-15; **found no links** (see below) |
| B4b | all eight, ethernet scan on | rc 0; opened nodes 8-15; the topology below |
| B5 | row-b (`0000:45`-`48`, holds the x8 chip) as one group lease, with `0000:41`, `42`, `43`, `44` as four single leases at the same time | all five rc 0, all overlapping (the group ran 15.6 s, the singles 2.8-4.8 s); the group lease needed no `--assume-connected` (the real topology passed the connectivity check); a lease on chip 46 while row-b was leased was **refused** (`rc 2`, with the holder's lease id, pid and command) |

## Isolation result
- All 15 strace logs: opened `/dev/tenstorrent` nodes, `ioctl` nodes and `/dev/hugepages-1G/device_N_tenstorrent` files are inside the lease in every run; **zero violations** (`docs/tt/evidence/stage-b-verdicts-2026-11-11.json`).
  An independent raw `grep` over all logs finds no `/dev/tenstorrent/N` for N in 0-7 or 16-31 and no hugepage file of another device.
- What the probe does at the kernel boundary (B1): list `/dev/tenstorrent/` (inside the namespace only the leased node exists), open the node, one `ioctl` (`0xfa`, 0), and read `/sys/bus/pci/slots/*/address` (240 reads: the host's PCI slot table, not a chip).
  `/sys` is not hidden (ADR-014); the slot files are host information.
- Tray-2 state before and after (read from sysfs): link widths, firmware bundle 19.13.1.0, `aiclk` 800, `axiclk` 960 and card type are unchanged on all eight chips.
- No ttnn, no `start_device`, no reset, no firmware, no power message was involved (source-verified in the plan). `strace` here traces only `openat`, `open` and `ioctl`; reads and writes through the mapped BARs and the
  ethernet-core reads are not visible in it: they are known from the source, not from the trace. R5 (UMD opens every node it finds) is closed for leased runs: the namespace held only the leased nodes.

## Topology (B4b; `docs/tt/evidence/stage-b-B4b-topology-probe.json`; now in `tt/config/chips.yaml`)
- One connected component of eight chips, a **2x4 grid**: row-a `0000:41-42-43-44`, row-b `0000:45-46-47-48`, vertical pairs 41-45, 42-46, 43-47, 44-48. Every adjacent pair has **2 links**: 10 pairs, 20 links inside the tray.
- **24 further links lead to chips outside tray 2** (per chip: 41: 4, 42: 2, 43: 4, 44: 4, 45: 2, 47: 2, 48: 6; the x8 chip `0000:46` has none). They were counted from our own ethernet cores (active channels without a local peer); those chips
  were never touched (for Blackhole UMD only names such a peer by the ASIC id it reads from the local core, `topology_discovery.cpp:432-445`).
- Firmware bundle 19.13.1 on all eight chips (UMD: "Established firmware bundle version: 19.13.1"). UMD warns "Board ... has 8 chips, but expected 32 chips for board type ubb_blackhole": expected, only eight are visible.
- Two 1x4 lines exist and are in `groups`: row-a and row-b. **row-b is the natural M1 mesh: it holds the x8 chip.** 26 simple four-chip chains exist in total.

## Problems found on the way, and fixed
1. The first version of `tt/tools/strace_devices.py` missed every `open` of a run made with `strace -y` (the `AT_FDCWD</cwd>` form): B1 was first judged "opened nothing". Found by comparing the verdict with the raw log. Fixed, regression tests with the real lines added, the
   verdicts recomputed, and the independent `grep` above added because of it.
2. The first probe turned `discover_remote_devices` off and so found no links at all (B1-B4): the option also gates the whole ethernet scan. Corrected (source reading in the plan); B4b and B5 ran with the corrected probe.
3. UMD writes its log lines to stdout before the JSON: `topology.load_probe` skips them.

## What this changes for the plan
- **R15 (new):** tray 2 shares 24 ethernet links with other trays that other agents use. M1's `FABRIC_1D` init (`ttnn` mesh open) configures the ethernet cores of our chips; whether that touches the cross-tray links, and whether other agents'
  fabric jobs route over them, is not known yet. It must be answered (source reading, then the owner and the other agents) before the first ttnn mesh open.
- M1 mesh: row-b with a custom mesh descriptor (a 1x4 line), chips `0000:45`-`48`; the first device run with ttnn is not covered by this approval.
