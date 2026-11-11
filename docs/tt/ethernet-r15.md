# R15: what tt-metal's init, device open, fabric and teardown do to ethernet cores (static source reading, 2026-11-11)

Question: can opening chips of tray 2 through tt-metal disturb the 24 ethernet links that lead from tray 2 to chips on other trays, which other agents use? Read-only research by an agent over the pinned checkout (`v0.83.0-dev20261107`, UMD
`5da9fe5a`); nothing was run on a device. Citations are the agent's (opened and checked by it in the checkout); the lines marked *inferred* or *unverified* are not confirmed. Re-open the key lines before relying on one.

## Why the outward-facing cores are touched at all
UMD records every trained ethernet channel as active **before** it checks whether the peer chip is visible (`topology_discovery.cpp:422`, then `:425-438`); a peer outside the visible set only produces an
`ethernet_connections_to_remote_devices` entry. A comment in `cluster_descriptor.cpp:414-417` says the full channel set is kept "so that the client doesn't try to do anything on these ETH cores which could break these links".
tt-metal does not honour that on Blackhole: `ControlPlane::get_active_ethernet_cores` returns all of `get_active_eth_channels` with no filter (`control_plane.cpp:3112-3121`), and the inactive set is its complement (`:3161-3171`).

## Verdict per phase
| Phase | What happens to ethernet cores | Verdict |
| --- | --- | --- |
| Cluster open (`MetalContext` -> `Cluster::Cluster`, `tt_cluster.cpp:250-267`) | discovery only reads ETH L1 and polls training (`retrain_eth_cores` is a no-op on Blackhole, `topology_discovery_blackhole.cpp:213-215`); `initialize_ethernet_cores_router_mode` is host bookkeeping (`tt_cluster.cpp:1365-1386`); UMD `start_device` takes the per-chip `CHIP_IN_USE` lock, pins sysmem and `initialize_membars`, which **writes 0xbb to the L1 of every ETH core** at `0x11fe0` (`local_chip.cpp:108-112, 139-146`; address arithmetic *inferred*: the active-ETH kernel-config area); `assert_risc_reset` writes Tensix/DRAM cores only, ETH cores are not touched (`cluster.cpp:1045-1063, 1414-1449, 1305-1328`); every later `l1_barrier` writes 4 bytes to every ETH core (`tt_cluster.cpp:1214-1218`); power: a KMD ioctl and an `AICLK_GO_BUSY` ARC message | cannot change link state; minor L1 writes; ARC clock effect on ETH *unverified* |
| Open of ONE chip (default `FabricManagerMode` includes INIT_FABRIC, `enable_2_erisc_mode` true: `fabric_types.hpp:47-54`, `rtoptions.hpp:358`) | `set_internal_routing_info_for_ethernet_cores` writes routing info to **every active ETH core** of the chip (`metal_context.cpp:289-305`, `tt_cluster.cpp:1651-1673`); the launch phase (`risc_firmware_initializer.cpp:227-264`): `terminate_active_ethernet_cores_on_all_chips` writes `exit_erisc_kernel` to each active core (`:484-514`); `assert_active_ethernet_cores_to_reset` = `return_to_base_firmware_and_wait_for_heartbeat` plus a **reset-register write** (`:428-439`, `llrt.cpp:743-788`; the written bit is most likely ERISC0's, *inferred*); loads the metal AERISC firmware and sends `ETH_MSG_RELEASE_CORE` to base firmware (`:1311-1398`); asserts `RiscType::ALL` on cores classed inactive, i.e. untrained at discovery (`:453-459, 563-565`). No MAC, PCS or serdes write and no host-issued retrain was found; dispatch runs on Tensix by default | **could affect** (the active ETH cores of our chip are reset and reloaded, including those facing other trays) |
| FABRIC_1D, custom 1x4 descriptor | router channels only on in-mesh edges (`control_plane.cpp:1648-1717`, `fabric_init.cpp:64-80`), but **routing tables are written to all active and inactive ETH cores of each mesh chip** (`control_plane.cpp:2755-2783, 2469-2485`), static telemetry to all active cores (`:2931-2962`); physical discovery only reads | **could affect**, same class as the single-chip open |
| Teardown | `AICLK_GO_LONG_IDLE`, Tensix reset, sysmem unpin (`local_chip.cpp:148-161`, `chip.cpp:98-103`); `RiscFirmwareInitializer::teardown` repeats the active-ETH return-to-base plus reset write and writes `routing_enabled=0` to all active cores (`risc_firmware_initializer.cpp:291-323, 569-577`) | **could affect**, transiently |

## Cross-process locks (per chip, not global)
Names are `<type>_<pci N>_PCIe` (`lock_manager.cpp:32-35`): a `/dev/shm/TT_UMD_LOCK.<name>` robust mutex (`robust_mutex.hpp:33`) plus a KMD lock on `/dev/tenstorrent/N` (`:249-262`, `kmd_mutex.cpp:26`). `CHIP_IN_USE` is held from
`start_device` to close, so a second process on the same chip blocks (`tt_cluster.cpp:600`). Nothing is keyed by board id. Our namespace keeps the node numbers 8-15, and other agents' chips are numbered 0-7 and 16-31, so the shm
half of the lock cannot collide with their jobs. (The ARC lock on Blackhole is per device, `blackhole_device_firmware.cpp:69, 135`.)

## Knobs
No rtoption skips ethernet cores; `TT_METAL_SKIP_ETH_CORES_WITH_RETRAIN` acts only on `BoardType::UBB`, not `UBB_BLACKHOLE` (`tt_cluster.cpp:1328-1329`). `TT_METAL_DISABLE_MULTI_AERISC=1` (`rtoptions.cpp:887-894`) keeps base firmware on
ERISC0 and runs metal on ERISC1 only (`risc_firmware_initializer.cpp:1350-1352`, `active_erisc.cc:244-246`): it reduces the hand-off but still writes L1 and resets. The demo's launcher sets nothing ethernet-related
(`run_qwen38_chat_server.sh:170-178`); its session sets `FABRIC_1D` with the default fabric manager mode (`contracts.py:25-29`, `qwen38_chat_session.py:1774`). The only real fix is a source patch: exclude a "foreign link" class from both the
active set (`control_plane.cpp:3116`) and its complement (`:3166`); excluding it from the active set alone would push those cores into the `RiscType::ALL` reset path, which is worse. Dropping INIT_FABRIC from the mode is not safe
(it still writes CORE_INFO and APP_SYNC_INFO and then waits for firmware that was never launched, `:1560-1600, 1686`).

## What this means for tray 2 (links from `tt/config/chips.yaml`, measured in Stage B)
- **The x8 chip `0000:46:00.0` has no link to another tray** (6 links, all to our own idle chips 42, 45 and 47). Opening it alone, with the default settings, cannot reach any foreign link: the R15 risk does not apply to it.
- Chips with outward links: 41 (4), 42 (2), 43 (4), 44 (4), 45 (2), 47 (2), 48 (6): 24 in total. Of the x1 chips the least exposed are 42, 45 and 47 (2 each).
- A 4-chip line cannot avoid them: the minimum over the 26 lines is **8 outward links** (for example 41-42-46-45 or 42-46-47-43, both with the x8 chip), row-b (45-46-47-48) has 10, row-a has 14.
- Not known: whether another agent's workload actually uses a link that ends on tray 2 (fabric traffic or a ping), and whether a reset-and-reload of our end of a link makes the peer's end or the link flap. No source shows a retrain.

## Options for the first ttnn open of anything with an outward link (owner's decision)
1. Open only chips without outward links first (the x8 chip): no coordination needed. This covers the single-chip tiered mode on the x8 chip, which is the P150-representative one.
2. For multi-chip: tell the other tray owners that tray 2's fabric/ethernet cores will be re-initialised (a short window), and pick the line with the fewest outward links (8) rather than row-b (10).
3. Carry a small tt-metal patch (a "foreign link" class excluded from router-mode handling) in our deps checkout: invasive, needs review of `control_plane.cpp` and `risc_firmware_initializer.cpp`, but makes the exposure zero in source.
4. Set `TT_METAL_DISABLE_MULTI_AERISC=1` as a partial reduction.
