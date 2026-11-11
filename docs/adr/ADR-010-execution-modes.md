# ADR-010: Execution modes

Status: Proposed (mode order not yet confirmed by the owner)

## Decision
One engine, one weight format, one protocol; the mode comes from config (mesh shape + placement plan).
| Mode | Chips | Experts | Dense layers | First milestone |
| --- | --- | --- | --- | --- |
| multi-chip 4 | 4 connected chips, 1x4 line | all resident, EP4 (128 per chip) | TP4 | **M1** |
| single-chip tiered | 1 chip (x8 chip for speed work) | hot resident, cold from the host tier (ADR-006) | on the chip | M2 |
| multi-chip 8 | 8 connected chips | all resident, EP8 | TP8 or replicated (measure) | M2 |
| 2 chips | 2 | tiered only (69.4 GB of experts cannot sit in 2 x 32 GB) | per measurement | after M2, optional |
Gates apply per mode against Ref A, not across modes bit for bit.

## Context
- The upstream demo is a 1x4 line (TP4/EP4); the 8x package supports 4 or 8; TP is hard-coded in many modules.
- Galaxy clusters get the default 8x4 mesh descriptor whatever the chip count; a tray needs a custom
  `TT_MESH_GRAPH_DESC_PATH` (inference from code, untested). The demo ships `qb_p150_x4_1x4_line_mesh_graph_descriptor.textproto`.
- Measured in M0 Stage B (`docs/tt/isolation-2026-11-11.md`): tray 2 is a 2x4 grid, 2 links per adjacent pair; two 1x4 lines exist (row-a `0000:41-44`, row-b `0000:45-48`). Row-b holds the x8 chip, so the 4-chip mode uses row-b.

## Consequences
`tt/tools/chip` leases connected groups, so one 4-chip instance and single-chip instances can run together within tray 2.
