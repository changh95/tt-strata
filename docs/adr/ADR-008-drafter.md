# ADR-008: Exactly one drafter per run

Status: Proposed

## Decision
A run uses one drafter: MTP with depth k, or DFlash2, or none. M1 runs with none. M4 picks by accepted length x pass cost,
measured with Strata's own `DONE` fields (`drafts_accepted`, `drafts_offered`).

## Context
- The paper reports MTP mean accepted length 3.47-4.30 with 4-step drafting (average 4.07). Reference only.
- MTP needs the 10,240-wide backbone state and reuses QSA top-k indices across steps. In sjettTT, MTP does not fit at 256K.
- Strata chooses drafting from the run-config (`drafting: auto|mtp|dflash2|off`); DFlash2 is only known for
  cuda/hip/metal/sycl, so `auto` would fall back to MTP flags on a host without those backends (recon, verify in M0).
- Greedy output must be identical with speculative decoding on and off (gate).

## Consequences
The run-config sets `drafting` explicitly, and the engine rejects flags it does not support instead of ignoring them.
