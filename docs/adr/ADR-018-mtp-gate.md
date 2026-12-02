# ADR-018: Speculative decoding (MTP) is allowed; its agreement with plain decoding is reported, not required

Status: Accepted (owner, 2026-12-02). Changes the gate "greedy output identical with speculative decoding on and off" (`CLAUDE.md`,
`docs/tt/gates.md`).

## Context
- The owner's bar for P1 is to beat Strata on one RTX 5090 (`docs/phases.md`, P1). MTP is the largest single decode lever found so far:
  the upstream fork went from 38.6 to 68 tok/s with `--mtp 4` (`docs/recon/2026-11-10.md:48`). Strata's own speed tables are all measured
  with MTP on (`docs/DETAILS.md` "Speed (measured)").
- The demo's MTP is its validated batch-1 serving form (`--mtp 4`, the demo's README "Validated configuration"), but its greedy output can
  differ from plain decoding at near-ties (the demo's `docs/NUMERICS.md:34-36`): the verify pass computes a token in a different batch shape
  than plain decode, so bfloat16 rounding can flip an argmax whose top two logits are almost equal.
- MTP servers sample on the host; `--device-sampler` with `--mtp` is refused (the demo's `docs/SERVER.md:98-102`).

## Decision
1. MTP may be on in the engine. The gate "greedy output identical with MTP on and off" becomes a **reported number**: the share of greedy
   tokens that agree with plain decoding (first divergence index and the logit gap there), on the replay records and the speed prompts.
2. What still decides correctness: the start-up replay (G5) runs with MTP **off** at every start, repeated runs of one mode are
   bit-identical (G8, per mode), and the server path works (G9). G6 and G7 are reported for the mode that serves.
3. Every speed number names whether MTP was on, its depth, and the acceptance rate.

## Consequences
- A greedy answer with MTP on can differ from the same request with MTP off. The difference is reported, not hidden.
- Sampled requests with MTP sample on the host; their speed is measured separately from greedy.
