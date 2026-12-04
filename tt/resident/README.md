# Resident decode (P1 stage 3)

One persistent program per chip per decode step: streamer cores read the weights from their DRAM bank through an L1 ring at near DRAM
bandwidth, the all-reduce runs inside the kernels over fabric, sampling and the next token's state stay on the device; the host replays one
trace per token. Plan: `docs/phases.md` (P1), `/home/ttuser/.claude/plans/` (stage 3, R0-R7).

## `qwen36_resident/`: the starting point (vendored)
The owner's resident engine for the dense Qwen3.8-27B on the same hardware (QuietBox 2 / P300x2), Apache-2.0, exported unchanged from
tt-metal `cd580b3db9374bab4ff5f8fdffef579fa080e8db` (branch `changh95/qwen38-row-groups`, 2026-12-01; published with the model card
`https://huggingface.co/changh95/qwen3.8-27b-p300x2`) with `git archive cd580b3db93 qwen36_resident`. Local changes for our pinned tt-metal
(`v0.83.0-dev20261107`, `0652853d`), each marked `tt-strata:` in the source:
- `custom_mm` takes a `CustomMmDestLayout` instead of `<split_acc, dense_packing>` (tt_metal/hw/inc/api/compute/experimental/custom_mm.h:106-162,
  261-262): `init<false, true, false>` -> `init<false, CustomMmDestLayout::DefaultSplitAcc>`, `custom_mm_block<f>` -> `<DefaultSplitAcc, f>`,
  `uninit<false>()` -> `uninit<DefaultSplitAcc>(out_cb)`.
- `ttnn.setup_fabric_connection` and `ttnn.get_forwarding_link_indices` take the mesh device first (ttnn-nanobind/fabric.cpp:151-178, 414-418).
- `streamer_writer.cpp:209`: a static_assert inside a discarded `if constexpr` branch is evaluated by our toolchain; made conditional.

Run a module on the chips: `tt/tools/resident_bench.py qwen36_resident.tests.e0_bringup random --layers 4 --steps 4 --batches 1,8`
(the demo's environment, `tt/resident` on PYTHONPATH; under taskset, timeout and the thermal log).

## Flash-Next (P1 R1 and on)
`RESIDENT_MODEL=flashnext` switches the engine to Flash-Next's widths (`qwen36_resident/common.py`): hidden 2560 and the shared-expert width 640
are zero-padded to 3072 and 4096 (the engine wants whole 1024-element views of x and at least one gate and one up tile per streamer core); the
norms divide by the real width; the GDN output gate is sigmoid(z). `tt/resident/flashnext.py` builds the per-chip weights from the pack;
`tt/resident/r1_check.py cpu|device` checks them against the demo's oracle and on the chips. The engine needs at least one attention layer
per step (a step without one crashes on the host).

## Design notes for R2-R4 (2026-12-02, read-only studies; nothing here is built yet)
- `docs/tt/resident-r3-moe.md`: the routed MoE reads the demo's bfloat4_b experts in place. Per chip and bank, one expert's gate/up piece is one
  contiguous 230,400 B run and its down slice one 115,200 B run; the engine's reader can compute those addresses at run time from an on-device
  routing record; each bank's 4 streamers split an expert's 15 blocks. Estimate: about 1.5 ms per token for the MoE half (router, shared expert,
  routed experts on the worst chip of each layer). `r3_verify_layout.py` prints the packer's tile map from tagged CPU tensors.
  Measured since: real routing (Ref A's trace, 5,000 tokens x 48 layers) puts on average 4.19 of a token's 10 experts on the busiest chip of a
  layer (uniform routing: 4.18) and 2.78 per layer on the busiest chip over a whole token; the R1 Flash-Next streamer kernels use 41.7 KB of
  the 69 KB kernel config buffer (default `bh_hal_tensix.cpp:44`), so a MoE stage has room.
  The R1 padding of the shared expert (640 -> 4096) streams about 0.69 ms of zeros per token; R3 replaces it with an unpadded TP/4 slice.
- `docs/tt/resident-r2-hc.md`: hyper-connections (4 x 2560 residual, low-rank 320 read, injection scalars, final mixer) and the PLE. The
  recommended design keeps each chip's slice of the residual on its streamers and needs 3 hub rounds per half-layer (291 per token, today 96);
  the alternative replicates the `up` weights to save one round. D0 measured a round at about 5-6.5 us (`docs/tt/evidence/p1-r2-d0-rounds-2026-12-02.json`):
  the recommended layout would add about 1.15 ms per token, alternative G about 0.6 ms of rounds. The HC weights must be bfp8 (bfp4 is 5-12%
  off on real residuals, `docs/tt/evidence/p1-r2-hc-numerics-2026-12-02.json`), so G's replicated `up` adds about 0.5 ms of reads: the two
  layouts are about equal; pick the simpler one when R2's kernels are written.
- R4 (QSA) is close to the 27B's gated attention (24 query heads, head 256, partial rotary 0.25, sigmoid output gate); the differences are 2 KV
  heads (one per chip pair) and the indexer that picks 2,048 of the past tokens beyond 2,048.

## Two-NOC waits in the resident kernels (2026-12-04)
The principle (`docs/tt/prefill-rp1-slab-moe.md`): in dedicated-NOC mode the firmware syncs a RISC-V's NOC counts only for its kernel's own NOC
(`ncrisck.cc:60-62`, `brisck.cc:66-68`), and a plain barrier compares the core's NOC counter with the RISC-V's own count
(`noc_nonblocking_api.h:599-600, 729-751`). So a wait on traffic over the other NOC goes per transaction id. A plain barrier on the own NOC is
right only while no other kernel on the core issues that kind of request (reads, writes, atomics) there.

The exception the principle allows: a plain barrier on the other NOC is safe when the kernel syncs that NOC's counts itself
(`noc_local_state_init(that NOC)`) at its start, before its first request there, and the other kernel on the core issues no request of the
barrier's kind on that NOC for the whole launch. Three kernels use it, and each was checked:
- `attn_worker_reader.cpp` (NCRISC, NOC 1), the chunk workers' two-NOC KV reads: the sync at `:390-394`; the plain NOC 0 barriers only under
  `if (dual)`; the sparse tiles on transaction ids 1..3, put back to 0 after. On a chunk worker the writer (BRISC, NOC 0) issues no reads; its
  reads are the tail core's (`attn_worker_writer.cpp:107-116, 456-462`), whose reader is not dual.
- `mlp_hub.cpp` (BRISC, NOC 0), half of x multicast over NOC 1: the sync at `:732-734`, the barrier at `:952-954`. No other data-movement kernel
  runs on the hub core.
- `attn_worker_writer.cpp`, the deferred write-back over NOC 1 (`kDeferWb`, attn_pipe): the sync at `:156-158`; the tail reader issues no
  writes. Off in serving (attn_pipe 0).

The streamer reader reads its weights over both NOCs and waits on NOC 1 per transaction id only (ids 1..3, the MoE's below 8, the router's 8).
`tt/resident/noc_rules.py` checks every resident kernel source for these rules, per core role (`tt/tests/test_resident_noc_rules.py`); a new
exception needs a review and an entry there.
