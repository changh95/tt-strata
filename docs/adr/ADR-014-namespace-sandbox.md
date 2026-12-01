# ADR-014: Run device processes in a private namespace that holds only the leased nodes

Status: Accepted (design and feasibility, 2026-11-11). Its first use with real device nodes needs the owner's OK (M0 Stage B). **Superseded by ADR-017 (2026-12-01): the Galaxy is no longer used; T1 and T2 are single-tenant.**

## Context
- `/dev/tenstorrent/*` is `crw-rw-rw-` and other agents run on the other trays (ADR-012). Until now only convention and the lease kept our
  processes away from them.
- UMD briefly opens every chip's node while it enumerates, also chips outside `TT_VISIBLE_DEVICES` (R5): it reads their BDF and attributes and
  sends no reset, power vote or ARC message. The owner accepted that if no other process is affected, but a node that does not exist cannot be opened at all.
- Blackhole topology discovery creates no remote devices over Ethernet (`topology_discovery_blackhole.cpp:36-42`: `create_remote_device`
  returns `nullptr`), so hiding the PCIe nodes also hides the other trays' chips from UMD.
- This host allows unprivileged user namespaces (Ubuntu 22.04.5, kernel 6.8, `max_user_namespaces` 2,318,138, `unprivileged_userns_clone` 1,
  no AppArmor restriction), so no sudo is needed.

## Decision
`tt/tools/chip run` starts the command through `chiplib.py _sandbox-exec`, which: creates a user+mount namespace (our uid and gid map to themselves),
makes the mount tree private, opens the original `/dev/tenstorrent` directory, mounts a tmpfs over it, creates one empty file per leased node and
bind-mounts the original node onto it, remounts the tmpfs read-only, then `exec`s the command. Inside, `ls /dev/tenstorrent` shows only the leased nodes.
It fails closed: if any step fails nothing is started (exit code 3). `--no-sandbox` exists, prints a warning, is recorded in `runs.jsonl`, and is used only
with the owner's OK. The leased chips' lock files are inherited by the child, so a killed launcher does not free a chip that is still in use.

## What was verified (2026-11-11, stand-in nodes only, no Tenstorrent device opened)
- Namespace creation, uid/gid map, private remount, tmpfs mount and bind mounts work unprivileged.
- **The directory fd that serves as bind source must be opened after `unshare`.** Opened before, `mount` fails with `EINVAL`: the kernel refuses a bind
  source from another mount namespace. (`tt/tools/chiplib.py`, `sandbox_exec`.)
- Bind-mounted character devices work inside (`/dev/zero` reads zeros, `/dev/null` accepts writes), so the tmpfs' `nodev` does not block them.
- The directory outside the namespace is unchanged afterwards. `tt/tests/test_chip_lib.py` covers it.

## Zero-chip mode
`tt/tools/chip run --none` runs a command in the same namespace with an empty `/dev/tenstorrent`, no lease and no `TT_CHIP_LEASE_ID` (so `@pytest.mark.device` tests keep skipping). It is for
device-free tests of code that imports ttnn. **Correction (2026-11-11, from the pinned UMD source and a strace):** with `TT_VISIBLE_DEVICES` empty the pinned UMD already returns an empty device list before it touches any
node (`pci_device.cpp:253-266`); the probe in this mode shows no access to `/dev/tenstorrent` or `/sys`. The empty directory is the second layer: it also covers code that lists `/dev/tenstorrent` itself (the demo's launcher
does) or ignores the variable. The "opens every node" behaviour (R5) belongs to a non-empty list: `get_bdf_to_device_id_map()` opens each node it finds to read its BDF (`pci_device.cpp:1232-1244`, `read_device_info` at :183).
That is what the namespace removes for leased runs. The tt-metal demo's no-device tests run this way.

## Verified on real nodes (Stage B, 2026-11-11)
15 runs through the launcher (single chips, all eight, a 4-chip group next to four single leases): each opened only its leased nodes, and the namespace listed only them; a lease on a chip inside a busy group was refused. Evidence:
`docs/tt/isolation-2026-11-11.md`. R5 is closed for leased runs.

## What it does not do
- It does not hide `/sys` (PCI attributes and `/sys/class/tenstorrent/*` stay readable), does not stop a process that does not go through the launcher, and
  does not restrict what a leased chip's own firmware does. The hooks and the lease cover the rest (ADR-012).

## Consequences
- R5 is closed for leased runs: Stage B confirmed with strace that only leased nodes are opened (the trace covers openat, open and ioctl only).
- Runs need `python3` on the PATH inside the namespace (same filesystem view), and the target must not need `/dev/tenstorrent/by-id` (not provided; Stage B checks).
