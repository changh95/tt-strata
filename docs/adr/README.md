# Architecture decision records

One file per decision. **Status** is *Accepted* (the owner decided or the brief fixed it), *Proposed* (our default; the
owner has not answered yet) or *Superseded by ADR-nnn*. Change a decision by adding a new ADR, not by rewriting an old one.

| ADR | Decision | Status |
| --- | --- | --- |
| [001](ADR-001-base-code.md) | Base code: upstream tt-metal demo for multi-chip, fnx kernels as design reference for single-chip | Proposed |
| [002](ADR-002-protocol.md) | Protocol derived from the pinned `serve/server.py`, with citations | Accepted |
| [003](ADR-003-expert-weights.md) | Expert weights: RTN bfp4_b first, GPTQ only via a CPU port | Accepted (no GPU); item 3 superseded by 013 |
| [004](ADR-004-placement-plans.md) | Single-chip placement from routing traces, scored offline | Accepted |
| [005](ADR-005-pins.md) | Pins in `PINS.md` | Accepted |
| [006](ADR-006-host-tier.md) | Host tier: fnx-style pin of anonymous memory first; read-only mmap pin blocked by `iommu=pt` | Proposed |
| [007](ADR-007-kv-and-tables.md) | KV in bfp8_b; embedding and n-gram tables on the host | Proposed |
| [008](ADR-008-drafter.md) | Exactly one drafter per run; off in M1 | Proposed |
| [009](ADR-009-residency-and-prefix-reuse.md) | Single-chip residency shrinks as KV grows; prefix reuse is mandatory | Accepted |
| [010](ADR-010-execution-modes.md) | Execution modes: 1-chip tiered, 4-chip and 8-chip all-resident; 2 chips tiered | Proposed |
| [011](ADR-011-fork-workflow.md) | Work in a Strata fork; additions live under `tt/`; nothing pushed without asking | Accepted |
| [012](ADR-012-device-isolation.md) | Tray 2 only, BDF allowlist, lease launcher, hooks | Superseded by 017 (Galaxy only) |
| [013](ADR-013-model-scope-and-weights.md) | Model scope and weight source: Qwen first, DeepSeek later; original BF16 first, then Strata's packs | Accepted |
| [014](ADR-014-namespace-sandbox.md) | Device processes run in a private namespace that holds only the leased nodes | Superseded by 017 (Galaxy only) |
| [015](ADR-015-engine-process-and-line.md) | The engine is one process that leases its own chips (`chip exec`); the 4-chip line is an induced path | Accepted; the lease and the Galaxy line superseded by 017 |
| [016](ADR-016-bf4-quantizer.md) | Routed experts: GPTQ on the device's BF4 grid (CPU port), cache keyed by the quantizer | Shelved 2026-11-11 (scope: engine runs, not model quality) |
| [017](ADR-017-single-tenant-hosts.md) | Single-tenant hosts (T1, T2): no chip tool, no sandbox; the demo's public profile decides the chips; agent may `tt-smi -r` after a hang | Accepted |
