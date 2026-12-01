# ADR-017: Single-tenant hosts (T1, T2): no chip tool, no sandbox

Status: Accepted (owner, 2026-12-01). Supersedes ADR-012 and ADR-014, and the lease part of ADR-015 (`chip exec`).

## Context
- The Galaxy (M0, M1) was a shared machine: only tray 2 was ours, other agents worked on the other trays, and `/dev/tenstorrent/*`
  is world-writable. ADR-012 (BDF allowlist, lease launcher `tt/tools/chip`, hooks) and ADR-014 (a user and mount namespace
  that shows only the leased nodes) kept us off the other trays.
- The Galaxy was only a fast development machine. The targets are T1 (one p150) and T2 (QuietBox 2: 2x p300c = 4 Blackhole
  chips in one ring) (owner, 2026-12-01; `docs/phases.md`). On both, every chip belongs to this project and nothing else runs on them.
- On T2 (Ubuntu 24.04) `kernel.apparmor_restrict_unprivileged_userns=1`: the namespace sandbox fails closed
  (`Permission denied: /proc/self/setgroups`, seen in the device-free tests on 2026-12-01). Making it work needs a system change
  (an AppArmor profile or the sysctl), which buys nothing on a host with no other tenant.
- Two of our own processes must still not use the same chips at once. UMD already serializes that: `LocalChip::start_device`
  takes the per-chip `CHIP_IN_USE` lock (a KMD resource lock, index 20, plus a shared-memory robust mutex) and holds it until
  `close_device` (`tt_metal/third_party/umd/tt-umd-workload/src/chip/local_chip.cpp:99,138-143,158`, `tt-umd/src/utils/lock_manager.cpp:28,45`,
  UMD `5da9fe5a`). A second process waits for the first; it does not corrupt it.
- On T2 the CPU has 8 cores / 16 threads (SMT sibling = CPU + 8). The Galaxy's pool (cores 16-31, siblings + 32) does not exist.

## Decision
1. **No chip tool.** `tt/tools/chip`, `chiplib.py`, `tt/config/chips.yaml`, `host.yaml`, the Stage B probes and the strace
   isolation checks are removed (kept at tag `m1`). `tt/bench/runs.jsonl` stays as the Galaxy record and is no longer written.
2. **The profile decides the chips.** The engine and the bring-up scripts use the demo's public hardware profiles unchanged
   (`tools/hardware_profiles.py`; T2 = `tt-quietbox-2`). `tt/engine/host_profiles.py` holds the device-free facts (sysfs card type and
   chip count, `TT_VISIBLE_DEVICES`, mesh graph descriptor) and detects the profile from sysfs; a test keeps it equal to the demo's table.
   The engine sets `TT_VISIBLE_DEVICES` and `TT_MESH_GRAPH_DESC_PATH` itself before ttnn is imported.
3. **One device process at a time.** UMD's `CHIP_IN_USE` lock makes a second one wait. The bring-up scripts refuse to start while
   another process holds a `/dev/tenstorrent` node (read from `/proc`, nothing opened); `engine_smoke.py` and `server_e2e.py` use the
   same check to show the chips are free after the engine ends.
4. **Device tests** carry `@pytest.mark.device` and run only when selected with `-m device`. The PostToolUse hook runs
   `-m "not device and not slow"`. Device-free runs of code that imports ttnn set `TT_VISIBLE_DEVICES=` (empty: UMD enumerates no chip).
5. **CPU:** the engine pins itself to `--cpus` (default: every CPU except core 0 and its SMT siblings, which stay with the OS and
   Strata's server; owner, 2026-12-01). Builds and long CPU jobs use `taskset -c 1-7,9-15` on T2.
6. **Resets (owner, 2026-12-01):** after a hang the agent may run `tt-smi -r` on this host's chips, then writes
   `docs/incidents/<date>.md`. Still forbidden: tt-flash, `-glx_reset*`, ipmitool power control, unloading the driver, reboot,
   shutdown, kexec, setpci and writes to `/sys/bus/pci` (reset, remove, rescan) or `/proc/sysrq-trigger` (`.claude/hooks/pretool_bash_guard.py`).
7. **Paths:** the repository, `strata-deps/tt-metal` and `strata-data` are siblings on every host (`tt/tools/paths.py`;
   `STRATA_TT_METAL`, `STRATA_DATA` override). `TT_METAL_HOME` is not read for this: a shell may carry it for another tt-metal tree.

## Consequences
- Nothing keeps an agent from opening the chips by hand; the rule "one device process at a time" is discipline plus UMD's lock.
- A process that waits on `CHIP_IN_USE` looks like a hang. The scripts' holder check turns the common case into a clear refusal.
- If a host is ever shared again, this ADR does not apply: write a new one before any device is opened.
