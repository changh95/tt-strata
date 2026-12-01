# ADR-012: Device isolation on a shared Galaxy

Status: Accepted (owner: tray 2 only; others work on the other trays) **Superseded by ADR-017 (2026-12-01): the Galaxy is no longer used; T1 and T2 are single-tenant.**

## Context
- Tray 2 is PCI bus 0x40: `0000:41:00.0`-`0000:48:00.0` = `/dev/tenstorrent/8..15` (tt-smi tray numbering from
  `tt_smi/constants.py:183-185`; mapping read from sysfs). The /dev numbers of trays 3 and 4 do not follow BDF order.
- `/dev/tenstorrent/*` is `crw-rw-rw-`; four Claude sessions run on this host. Nothing but convention keeps agents apart.
  The owner says the other agents will not use tray 2.
- `TT_VISIBLE_DEVICES` integers are positions in the BDF-sorted list, not `/dev` numbers; BDF tokens match by substring.
  UMD still opens non-listed chips briefly to read BDF and attributes (R5); it sends them no reset, power vote or ARC message.
- tt-smi 4.1.2 enumerates through UMD (`tt_smi.py:853-854`) with no scoping of its own, so a bare `tt-smi` touches all trays.

## Decision
1. `tt/config/chips.yaml` is the allowlist: tray 2 BDFs, links, topology. Integers are never used for device selection.
2. `tt/tools/chip` is the only launcher of device processes: flock lease of one chip or a connected group, `TT_VISIBLE_DEVICES`
   built from full BDFs and set before the process starts, `TT_CHIP_LEASE_ID`, CPU pinning, timeout, a line in
   `tt/bench/runs.jsonl`. It refuses any BDF outside the allowlist. tt-smi runs through it too (`tt/tools/chip run -- tt-smi -s`).
3. Hooks (`.claude/hooks/`) block, by command line: everything the brief lists (tt-flash; tt-smi reset forms; ipmitool raw
   0x30 0x8b and power control; driver unload; reboot/shutdown/poweroff; a manual `TT_VISIBLE_DEVICES=`;
   `pytest -m device` outside the launcher). **Additions beyond the brief** (approved by the owner on 2026-11-10): tt-smi in any form
   except `-h/--help/-v/--version` outside the launcher; `python -c` that imports ttnn/tt_umd/pyluwen/tt_lib/tt_metal outside
   the launcher; `TT_VISIBLE_DEVICES` assignments are blocked even when written inside a launcher command.
4. Device tests are `@pytest.mark.device` and skip unless `TT_CHIP_LEASE_ID` is set (`tt/tests/conftest.py`).
5. The M0 isolation test records every open/ioctl on `/dev/tenstorrent/*` with strace as evidence.

## Consequences
The hooks read command lines only; they cannot see inside scripts. The lease protects our own processes, not other agents'.
Anything that hangs is handled as an incident (`docs/incidents/<date>.md`), and we ask the owner.
