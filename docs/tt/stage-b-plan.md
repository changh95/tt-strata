# Stage B plan: first device contact (read-only), for the owner's approval

Written 2026-11-11. **Nothing in this document has been run on a chip.** The one dry run was with zero chips (`chip run --none`): the probe printed empty lists and strace
(`/home/ttuser/experiments/strata-data/strace/probe-none.log`) shows no access to `/dev/tenstorrent` or `/sys`. Source lines are from the pinned checkout
(`tt_metal/third_party/umd` = `5da9fe5a`, version 0.9.16, `tt-umd/src/...`).

## What Stage B is, and is not
Goal: fill `tt/config/chips.yaml` (Ethernet links, connected groups, usable 1x4 lines) and prove with strace that a leased run opens nothing outside its lease.
**It is only** UMD's PCIe enumeration plus topology discovery on the leased chips of tray 2. **It is not** a device open in the ttnn sense: no `MetalContext`, no `start_device`,
no `assert_risc_reset`, no firmware load, no program, no mesh, no pinned memory, no power vote. (The ttnn path does all of those: `llrt/tt_cluster.cpp:250-272, 340-357, 595-602`; that is Stage D / M1 material.)

## What the probe touches (source-verified unless marked)
- `PCIDevice::enumerate_devices` (`pcie/pci_device.cpp:247-345`): with `TT_VISIBLE_DEVICES` unset it returns every node; **empty returns nothing before touching any node** (:253-266); with a non-empty list it first calls
  `get_bdf_to_device_id_map()` (:1232-1244), which opens **every node found in `/dev/tenstorrent/`** with `tt_device_open` and an ioctl to read its BDF (`read_device_info`, :183). Inside our namespace that directory holds only the
  leased nodes (ADR-014), so "every node" means the leased ones.
- `TopologyDiscovery::create_ethernet_map` (`topology/topology_discovery.cpp:152-161`): `get_connected_devices`, `retrain_eth_cores`, `discover_remote_devices`, `tunnel_remote_devices_over_all_gateway_links`. For Blackhole:
  `retrain_eth_cores` is a no-op ("Retraining ETH cores skipped for Blackhole", `topology_discovery_blackhole.cpp:213-215`); `create_remote_device` returns `nullptr` (:36-42), so no chip is ever reached over Ethernet;
  `init_first_device` only reads the board type (:180-183); the other overrides read telemetry words and ethernet-core status words (`read_from_device`). `grep` finds no `write_to_device`, `write_reg` or ARC message in
  `topology_discovery_blackhole.cpp` or `topology_discovery.cpp`.
- **The ethernet scan** (`topology_discovery.cpp:316-470`) runs only with `discover_remote_devices` true (the name is misleading: with false the loop `continue`s right after the firmware-version check, :342-344,
  and no link is found; B1-B4 ran that way on 2026-11-11 and returned `ethernet: {}`). Per ethernet core of each visible chip it reads: port-disabled mask, ERISC0 reset state, FW version, link-trained flag, the
  peer's ASIC id from the **local** core's L1. For Blackhole the heartbeat check is skipped (:372-376), and a peer that is not a visible chip is only recorded by ASIC id and the loop moves on (:432-445):
  `create_remote_device` is never reached, the remote chip is never touched. The probe therefore sets it true (second round, B4b onward).
- `wait_on_ethernet_link_training` only polls the training state (`topology_discovery.cpp:730-744`); the probe keeps it false. `perform_6u_eth_retrain` is used only by the Wormhole class (`topology_discovery_wormhole.cpp:233`).
- **Unverified:** what creating a `TTDevice` does beyond opening the node, mapping BARs and reading firmware telemetry (I did not read `TTDevice` initialisation line by line); whether reading ethernet-core L1 words has any
  side effect on a link (it is a plain read of a status word).

## The tools (all in the repo, device-free tests pass: 180)
- `tt/tools/chip` (lease, namespace sandbox, CPU pool, timeout, `runs.jsonl`); `tt/tools/probe_topology.py` (the probe; prints one JSON); `tt/tools/topology.py` (probe JSON -> edges, components, 1x4 chains, `chips.yaml`
  fields); `tt/tools/strace_devices.py` (strace log -> opened nodes, hugepage files, ioctl nodes, violations).
- The probe runs in `/home/ttuser/experiments/strata-deps/venv-umd` (UMD 0.9.16 built from the pinned submodule, isolated from the tt-metal venv). `strace` 5.16 is installed and works inside the sandbox
  (checked with zero chips).

## Procedure (each run through `tt/tools/chip`, wrapped by `strace -f -y -s 200 -e trace=openat,open,ioctl`, 120 s timeout, 2 cores)
1. B1 the x8 chip alone: `--x8`. B2 one x1 chip: `--chips 0000:41:00.0`. B3 the other six chips, one run each. After every run: `tt/tools/strace_devices.py LOG --leased <dev> --bdfs <bdf>` must report no violations
   (opened nodes, hugepage files and ioctl nodes all inside the lease) and the probe JSON must list exactly that chip.
2. B4 all eight at once: `--all --assume-connected` -> the topology: `tt/tools/topology.py` -> edges, components, best 1x4 chains -> reviewed with the owner, then merged into `chips.yaml`.
3. B5 concurrency: one 4-chip lease (a chain from B4) running next to single-chip leases of the other four chips, simultaneously; same strace checks on every run.
4. Evidence: strace logs and probe JSON stay outside the repo (`/home/ttuser/experiments/strata-data/strace/`); `docs/tt/isolation-<date>.md` gets the verdicts, `runs.jsonl` one line per run.

## Stop conditions
A non-zero exit, a timeout, any exception from UMD, a strace violation, or a chip that does not answer: kill our job, mark the chip suspect in `chips.yaml`, stop all our jobs on tray 2, write
`docs/incidents/<date>.md`, and ask the owner. Nothing is reset, flashed or retried by me.

## What the owner approves
A read-only probe of the tray-2 chips (`0000:41`-`48`), one chip at a time first, through the namespace sandbox, as above. Not covered: any ttnn device open, firmware or reset actions, pinned-memory tests (Stage D).

## Result (2026-11-11)
Done as planned: B1-B5, 15 runs, zero violations, the topology read, chips.yaml filled. Results, the two mistakes found on the way (an analyzer regex and a probe option) and R15: `docs/tt/isolation-2026-11-11.md`.
