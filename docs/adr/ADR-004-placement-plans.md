# ADR-004: Single-chip placement plans from routing traces

Status: Accepted

## Decision
Single-chip plans (which experts are resident, which are read from the host) are built from routing traces of Ref A and
scored offline with `tt/tools/sim` before a device runs them. Score = resident coverage of routings, host bytes per
token = (1 - coverage) x 1.33 GB, predicted time from measured DRAM and host-read bandwidth.

## Context
fnx ranks all experts by calibration routing mass and marks the top N (budget / bytes per expert) resident
(`fnx/quant/alloc.py:221-224`), and stores the plan as per-layer `.npy` files plus `plan.json`
(`fnx/quant/store.py:96-121`). That is the design reference; the calibration corpus must be ours.

## Consequences
- Needs Ref A routing traces on a calibration corpus before M2 (cost: R9 in `docs/phases.md`).
- Residency budget shrinks with context (ADR-009), so plans are produced per context length class.
- `tt/tools/sim` is calibrated with the x8 and x1 host-read measurements from M0 and predicts the x16 case for M5.
