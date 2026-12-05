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

## The 2-row HC post-op's x_in (P1 R7 (b), 2026-12-04)
At 2 rows (the MTP verify) an up streamer computes x_in = sum_b (G_b g_b) (R16_b,j Rs_b) in one acquire (`streamer_compute.cpp`
hc_post_rows), in the same order as at 1 row (hc_post) and as the CPU spec (`fn_hcb.post_rows`). Before (b), W_b = (R16_b,j g_b) Rs_b went
through cb_hc_S, and copy_tile read its fp32 pages back as TF32 (that CB has no UnpackToDestFp32). On random inputs that rounding and the
other product order changed about 11% of the x_in bf16 values by one last bit (`tt/tests/test_hc_post_rows_xin.py`), so the 2-row
numerics changed with (b) (the MTP draft runs 2 rows too) and the MTP gate configs got new records. The 1-row compute binaries are
byte-identical (R6 and the 1-row timing builds, all three TRISCs). The triage mode hc_probe 1 (each up streamer sends one post-op stage
instead of x_in) went with the W pass; it is in tt-strata cfb50b40.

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

## MTP with two drafts (K = 2, a 3-row verify): an estimate (2026-12-04, not built)
Inputs, device time per step after lever (1) (`docs/tt/evidence` lever1_hc_write_split; tpot, KCB 48): 1 row 7.39 / 8.02 ms, 2 rows
10.16 / 11.34 ms at 1K / 32K, so the second row costs Δ2 = 2.77 / 3.33 ms; the 1-layer draft step D about 1.0 / 1.26 ms (R7.2); the serving
loop's own time o about 0.6 ms (s17). Acceptance from `mtp_ref.py` (Ref A' backbone, the checkpoint's MTP, chained drafts, two code-review
items): by depth 0.78 / 0.79 / 0.79 and 0.74 / 0.77 / 0.77 / 0.73, so the chained second draft keeps the first's rate; tokens per verify pass
K = 1: 1.78 / 1.74, K = 2: 2.40 / 2.31.

A K = 2 step is a 3-row main step (T2 + Δ3) plus two draft steps in sequence plus o. The third row's cost Δ3, part by part: the 2-row
post-op stops at 2 rows (one O tile; at 3 rows two, and 6 T views instead of 4), about +0.4-0.6 ms; about 8-9 more experts in the union,
+0.5-0.6 ms, and the busiest chip's share +0.4; the mixers +0.45-0.77 ms (and the per-row selection at 32K). So Δ3 is about Δ2.

| case | step (ms) | tokens / step | tok/s |
| --- | --- | --- | --- |
| 1K, K = 1 | 10.16 + 1.0 + 0.6 = 11.8 | 1.74-1.78 | 148-151 |
| 1K, K = 2, Δ3 = 2.7 | 12.9 + 2.0 + 0.7 = 15.6 | 2.31-2.40 | 148-154 |
| 1K, K = 2, Δ3 = 1.5 (a cheap third row) | 14.4 | 2.31-2.40 | 161-167 |
| 32K, K = 1 | 13.2 | 1.74-1.78 | 132-135 |
| 32K, K = 2, Δ3 = 3.3 | 17.9 | 2.31-2.40 | 129-135 |

The rule: K = 2 wins when T2 + Δ3 + 2 D + o < (E2 / E1) (T2 + D + o), with E_K the tokens per pass (E2 / E1 = 1.33-1.35); at 1K that is
Δ3 < 2.85-3.1 ms, today's Δ2. So K = 2 waits until the extra row gets cheaper (the 2-row post-op, the MoE balance); the same work speeds
up K = 1 first. What K = 2 needs then: a 3-row HC post-op (O in two tiles), 3-row MoE records, a 3-row QSA verify, the draft chained.

## Balanced experts (L4): the moeload probe (2026-12-04, measured on a skeleton; no layout built)
The question for the expert-layout review: what would a layout that gives every chip the same routed bytes (each chip a quarter of every
expert's 640 intermediate columns: gate / up column slices and the matching down rows, the partials summed by the existing y_mlp round)
save? Probe: `r2_check timing` (the 48-layer MoE skeleton: fixed records, the shared expert, random weights, 1 row, KCB 48, `--timeline`)
with every layer's experts per chip fixed by `--loads` (rotated a chip a layer), `probes/p1/moeload/summary.json`:

| experts per chip | busiest chip | step (ms) | y_mlp round (us) | its peers wait (us) |
| --- | --- | --- | --- | --- |
| default mix | 4-5 (mean 4.33) | 6.934 | 43.7 | 24.1 |
| 4, 2, 2, 2 | 4 | 6.814 | 43.0 | 24.6 |
| 3, 3, 2, 2 | 3 | 6.362 | 33.5 | 6.9 |
| 2, 2, 2, 2 (8 experts, not 10) | 2 | 5.768 | 20.9 | 2.4 |

The round grows about 10-13 us a layer per expert on the busiest chip. A split layout puts 2.5 experts' bytes on every chip: between the
last two rows, about 27 us a round, so about -0.6 to -0.9 ms a 1-row step on this skeleton (its default mix is more skewed than real
routing: busiest 4.33 against 4.19, and its peers wait 24 us against the real model's 11.5).

For the real model the measured imbalance is the y_mlp peers wait above the other rounds' ~2.5 us (`r7_extra_row_breakdown`): 1 row
11.5 us, 2 rows 20.1 us a layer, so balance would save about 9 / 17.6 us a layer, -0.43 ms a 1-row and -0.84 ms a 2-row step (with lever
(1): 7.39 -> ~6.96 and 10.16 -> ~9.32 ms at 1K). On the resident-mtp loop (2-row main + draft) that is about +7% output at 1K (150 ->
~160 tok/s), the draft's own MoE (512 experts, one layer) not counted.

Not in the probe: the slices' own cost. A chip would run every expert of the step (10 at 1 row, the rows' union of ~19 at 2 rows) at a
quarter each instead of ~2.5 or ~4.75 whole ones, and today's MoE pipeline (one MoE core per bank, a ring role's 2 or 3 of an expert's 20 column tiles, an
activation exchange per expert: `docs/tt/resident-r3-moe.md`) does not map onto 5 columns per expert. The per-expert fixed costs of a
redesigned pipeline decide how much of the -0.43 / -0.84 ms remains; they need their own probe once a design exists. One copy of the
experts fits (17 GB a chip), so prefill must read the same layout (the slab MoE reads today's packed one, `tt/slab/bf4_layout.py`).

The probe of those costs (2026-12-05, `RESIDENT_MOE_SLICE=1`, `r2_check timing --loads slice:n`, c8dc63e4; timing only, default off,
the serving binaries byte-identical): every chip n record entries of a quarter expert each (3.5 blocks a bank), the same skeleton.
The y_mlp round is 10.90 + 1.745 n us a layer (n = 2 .. 10, RMS residual 0.31 us), the step 5.304 + 0.0861 n ms; a slice's bank time
at the measured 48.5 GB/s is 1.66 us, so a slice costs about 0.1-0.2 us beyond its bytes. The slices carry more fixed cost a layer than
whole experts (slice 8, 28 blocks a bank: 25.4 us; whole 2,2,2,2, 30 blocks: 20.8 us), partly the probe's own: each slice exchanges a
whole expert's 20 activation tiles where a real one needs 5. Projected on the real model's streams (busiest chip 4.26 / 6.60 experts at
1 / 2 rows): -0.35 to -0.57 ms a 1-row step and -0.55 to -0.8 ms a 2-row step (the 2-row figure extrapolated past n = 10).

## Lessons from the 2-row post-op levers (2026-12-05)
- D11b (81ce1ac0): x_in in one acquire, the products in the CPU spec's order, no fp32 round trip through cb_hc_S (it was read back as
  TF32): bf16 x_in against an fp64 reference 8.4% -> 0.0025% mismatched (real residuals, `probes/p1/d11/xin_acc.json`), -0.44 us a
  post-op. The W pass's 3 us was mostly its own work (copies, row ops), not the round trip.
- Lever 3 (D12, reverted 2f5e4ad3): Rs_b as fp32 pages written by the pack thread and copied to DEST with UnpackToDestFp32: bit-exact,
  but +1.7 us a post-op (2-row tpot +0.15 ms). The pack thread's writes (128 words a page) sat on the critical path in the second pass
  (2 pages of CB: written only after the first pass's pop), and the fp32 unpack-to-DEST copies switched the unpacker's mode twice a
  pass. Pack-thread page writes pay when small or written well ahead of their consumer (D7: 32 words a page, bcast-unpacked); fp32
  unpack-to-DEST copies inside a hot acquire need measuring first. Every decode delta now passes a speed gate: the 2-row tpot at 1K /
  32K no slower than main's in the same session by more than 0.03 ms.

## Sharing a sparse verify's stage 1 between its two rows (2b; design, 2026-12-05)
A sparse verify runs each row's QSA pass in turn: scores of the compressed index keys, the top-512 selection's rounds, then the KV
reads and attention. The second row adds 33 / 71 / 80 us a QSA layer at 1K / 4K / 32K (`probes/p1/split1/summary.json`). Sharing
stage 1 (one read of each worker's compressed tile rows, both rows' selections in one set of rounds) lets row 1's attention start with
its list ready: about -0.25 to -0.4 ms a 2-row step at 4K and -0.35 to -0.5 ms at 32K, 0 at 1K. Each row's math stays its own
(bit-exact by construction; checked by `r2_check verify2 --taps` R dumps against main, per row and step).
- Step 1 (D14): the tail reads row 1's ring, compressed tile row and (1 + w_ik) tiles once row 0's are written back (the tail writer's
  pop of cb_ringout after qsa_ring_comp's barrier, counted on the stream register), not after row 0's whole iteration.
- Step 2: the tail runs both rows' index upkeep and scoring before row 0's q; row 1's upkeep reads row 0's updated ring and tile row
  (from DRAM after step 1's signal, or from L1). Today the tail scores row 1 only after sem_tail >= i (attn_worker_reader.cpp), which
  needs row 0's M: a joint round 1 would deadlock without this.
- Step 3: both rows' q' (two 4-tile sets: REDUCE_COL sums all 32 rows of a score tile, so the rows cannot share one) and one set of
  selection rounds carrying both rows' histograms, counts and lists. Round 2's slot area overflows (264 + 256 + 16 words > 512), the
  leader's tot / list / message regions double (+3.6 KB), a worker gets a second list (+2 KB) and per-row histogram state; the
  selection's semaphore targets move from per iteration to per layer together (the absolute selw values); q'(1) needs its own signal:
  attention semaphore id 12 is the only one free.
- Step 4, the stale-row hazard: when row 1 opens a new KV tile (p + 1 a multiple of 32), its list can include the block that holds row
  p, and a chunk worker may read that row before row 0's write-back. Today the order comes from the tail's round 3 for row 1 running after
  row 0's rest; with an early list it must be an explicit wait (row 0's sem_tail) on the chunk worker that holds that block.
- Kernel size: the attention worker binaries are near the kernel config buffer; every step goes through the size and pairing checks.
- **Parked (2026-12-06, d17b; `probes/p1/d17b`, its timelines `probes/p1/r0/d17b-{base,cand}-{4k,32k}-r2.json`).** Built as above (the
  switch RESIDENT_QSA_JOINT, off by default; row 1's copy of the leader's selection buffer in CB 38, so the persistent L1 stayed main's)
  and correct: every smoke against its records, verify2 per row bit for bit (sparse from 4089, dense, 32K). It missed the speed gate:
  the 2-row tpot moved -0.078 / -0.074 / +0.112 ms at 1K / 4K / 32K (device -0.113 ms at 4K, +0.118 ms at 32K). All of it is the QSA
  layers' y_attn round (both rows' attention): 170.6 -> 161.9 us a layer at 4K, 189.9 -> 203.6 us at 32K; the other rounds moved by
  under 0.4 us. Row 1's iteration shrank as designed (its partial out 31 us after q instead of 73 us, at both contexts), but the
  joint iteration grew by about 33 us at 4K and 56 us at 32K: each chunk worker scores its compressed rows twice (one row's scoring
  is 4.1 us at 4K, 12.5 us at 32K, about 258 rows a worker), and the one set of rounds carries twice the work (the leader's adds and
  scans, the workers' histograms, pieces and lists) — about a whole extra single-row selection, more at 32K. Sharing saves only the
  second compressed-row read and one set of round latencies. CB 38 is not the cause (no fill or drain: L1 at another address); d17's
  arena version runs the same protocol and would lose the same. The timeline keeps one set of words a layer (iteration 2 l + 1
  overwrites 2 l), so which round grows is not measured.
  - Variant (a), small: joint only below a position (`qsa_complete < kQsaJointMax`, one named arg the leader, workers and tail
    compute alike). The per-layer deltas cross near 15K positions: a cap at about 3,500 complete blocks would give about -0.07 to
    -0.11 ms a 2-row step between 2K and 14K (dense below 2,051: no joint), nothing at 32K. About 20 lines and the walk; on the device
    the d17b script again (about 2 h).
  - Variant (b): the joint selection's cost itself — a per-iteration timeline first (RESIDENT_QSA_SEL_TS and an iteration index,
    about 30 min on the device), then the second row's selection off the leader's critical path. Not small.
