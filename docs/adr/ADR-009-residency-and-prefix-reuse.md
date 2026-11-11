# ADR-009: Single-chip residency shrinks as KV grows; prefix reuse is mandatory

Status: Accepted

## Decision
- In single-chip mode the resident expert budget is what remains after dense weights, KV, GDN state and workspace; it
  shrinks as the context length grows (planning numbers: about 24 GB at 32K, about 20.5 GB at 256K with bfp8 KV;
  recompute from the real allocation in M2/M3).
- Prefix reuse is mandatory: a long chat is never re-prefilled. The server always sends the full prompt; the engine
  reports `RESUME` and `reused` (protocol notes, ADR-002). SAVE/RESTORE of sessions is part of M3.

## Consequences
- Placement plans are per context-length class (ADR-004).
- Gate: continuing a saved 128K session equals a fresh prefill for 64 greedy tokens.
- fnx answers `SAVE`/`RESTORE` with `SERR` and has no session cache beyond its own prompt cache; we build this.
