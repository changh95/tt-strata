# Decode output speed: parked (2026-12-06)

**Status:** the owner stopped the Qwen3.8-Flash-Next speed work on 2026-12-06; DeepSeek V4.1-Flash is next. Nothing in this note is in
main. It records where the resident decode's output speed stands, what could still raise it, the probes that would settle the open
questions, and where every unlanded diff lives (§7: `strata-data/probes/p1/parked/decode2/`). The numbers labelled "estimate" are models,
not measurements. The column-split MoE's own result is in `docs/tt/moe-balance-plan.md` §6.2.1 (G1 missed).

## 1. Where output stands

Serving decode, speed table `probes/p1/rd-speed/speed.json` (2026-12-05): code-review prompts, 256
generated, K = 1 MTP (one draft a step, a 2-row verify); the decode kernels have not changed since. Acceptance from DONE's draft counts.

| | 1K | 4K | 32K |
| --- | --- | --- | --- |
| period of a verify step (ms) | 11.30 | 12.17 | 12.65 |
| tokens a step (1 + alpha) | 1.71 | 1.75 | 1.73 |
| output tok/s | 151 | 144 | 137 |
| period for 170 tok/s (ms) | 10.04 | 10.31 | 10.18 |
| cut needed (ms) | −1.26 (−11%) | −1.86 (−15%) | −2.47 (−20%) |

The period is the 2-row main step (10.05 / 11.01 / 11.19 ms of device time, `r0/d17b-base-{1k,4k,32k}-r2.json`), one draft step (1.00 /
~1.1 / 1.26 ms, `docs/tt/evidence/p1-r6-bringup-2026-12-03.json` r72_k1_timing) and the host (0.06-0.25 ms).

## 2. Where a 2-row step goes

Hub round medians per layer type, times the layers (d17b base timelines):

| ms a step | 1K | 32K |
| --- | --- | --- |
| HC rounds (DJ and x_in of both halves: 4 of the 6 rounds a layer) | 2.99 | 2.95 |
| GDN mixers (36 layers) | 2.34 | 2.31 |
| QSA mixers (12 layers) | 1.05 | 2.28 |
| MoE (y_mlp round) | 3.33 | 3.29 |
| of it, the MoE imbalance (the peers wait) | 0.94 | 0.87 |
| the rest (LM head, PLE round, argmax) | ~0.34 | ~0.36 |

- At 1K the step is 7.0 ms of local work, 1.6 ms of waiting for peers and 0.84 ms of the hubs' send, sum and multicast.
- A step is 288 dependent hub rounds (6 a layer), each with about 5.5 µs of fixed cost (send 0.7, peers ~2.6, sum 0.5, multicast 1.7):
  1.58 ms.
- DRAM is not the limit: about 1.67 GB a chip a 2-row step (estimate, from the dims: dense bfp8, experts bfp4), 3.7-4.9 ms at
  343-450 GB/s.
- **The second row** costs +2.66 ms at 1K and +3.17 ms at 32K (1 row: `r0/d11-{1k,32k}-r1.json`, 7.39 / 8.02 ms): HC +0.71; the mixers
  +0.82 (1K) / +1.35 (32K; QSA runs one pass a row, +80 µs a QSA layer at 32K); the MoE +0.99 (the union of 10 → 16.8 experts +0.63,
  the imbalance +0.36).

## 3. What could still raise it (estimates)

Each lever's saving is in ms a period at 1K / 4K / 32K; tok/s use the measured tokens a step.

| Lever | Saving | Cost | Notes |
| --- | --- | --- | --- |
| Windowed draft attention (the draft's QSA over the last 2,048 tokens: its layer is 341 µs at 1K, 607 µs at 32K) | 0 / 0.1 / 0.25 | 2-3 days, 1 run | acceptance at long context not measured; the verify decides the tokens |
| Hub fixed cost, H1-H3 (§5.2) | 0.17-0.35 at each | 3-4 days, 1 run | bit-exact; H1 alone ~1 day, 0.09-0.14 |
| HC second row, T1 + T2 (§5.1) | 0.06-0.09 at each | 2-3 days, 1 run | bit-exact |
| QSA second row (a pass a row) | 0 / 0.13 / 0.35 | 4-5 days, 2 runs | low confidence: 2b's joint pass lost at 32K |
| Alt G: no HC x_in round (§4.1) | 0.5-0.9 | probe 2 days + 1 run; change 1.5-2 weeks | high risk; the largest single lever |
| Column split with the exchange overlapped with W01 | 0.25-0.55 | 1 week to G1 v4; +3-4 weeks to serve | ceiling 0.68-0.80; costs prompt speed (G2) |
| K = 2 or 3 (deeper MTP, §4.2) | +31-35% tokens a pass, +4-5 ms a pass | 2-3 weeks, 4+ runs | pays once an extra row costs ≤ 1.8 ms |

Ruled out: the dense weights in bfp4 (`docs/tt/requant-error.md`: 10-14% error, 4-23% of the weights flushed to zero); the reduced draft
vocabulary (net ≤ +1.6%, shelved 2026-12-04); the GDN recurrence of both rows in one pass (already serving: GDN_CHUNK2, model.py:111-114).

Combinations (estimates; the trims are the first four rows above, the hub at its middle):

| | 1K | 4K | 32K |
| --- | --- | --- | --- |
| K = 1, the trims | 156 | 151 | 148 |
| K = 1, the trims + Alt G (−0.7) | 166 | 161 | 157 |
| K = 1, the trims + the column split (−0.42) | 162 | 157 | 153 |
| K = 2, the trims | 162-169 | 154-160 | 152-158 |
| K = 2, the trims + Alt G | 172-179 | 163-169 | 161-167 |

No combination reaches 170 at 32K by these estimates. At 1K, 170 needs K = 2 with Alt G and the trims. These figures replace the earlier
ones in decode2's messages of 2026-12-06 (which counted a GDN trim that is already serving and a larger HC trim).

## 4. The probes that would settle it (designed, not run)

### 4.1 Alt G probe ("hcg"; `docs/tt/resident-r2-hc.md` §4.5)

- **Switch** RESIDENT_HC_ALTG_PROBE (named arg hc_altg, 1 or 4; timing only, never served). Every up streamer streams 16 up columns: its
  own hidden tile's 4 first, then the other three chips' slices of the same tile (hc_up_mat_altg). After its x_in tile it runs three more
  tiles of G and x_in work, left in DEST (hc_altg_rows / hc_altg_one). Its x_in, and so every value of the step, is today's. The x_in
  round stays.
- **Runs** (altg-device.sh, ~25 min): r2_check timing --mlp r1 at 1K, 1 and 2 rows, off / on / on / off, 50 traced steps; then a
  timeline run each.
- **Projection:** Alt G's x_in step = the x_in local wait with the probe on + an in-chip x_in gather (assumed 1.5 µs). Saving a step =
  2 halves x 48 layers x (today's x_in round − that). Today's x_in round is 19.5 µs a half at 2 rows (local 13.9) and 13.9 at 1 row.
- **Pass bar:** go for the change if the saving is ≥ 0.5 ms a 2-row step and ≥ 0.35 ms at 1 row; stop below 0.3 ms; between, the owner.
- **Caveats:** the extra columns sit on the 20 up streamers (banks 3-7), a pessimistic bank time; the R write of the replicated slices and
  the in-chip gather are not in it.
- **CPU checks (passed):** the on build fits (timing r1, rows 1-2, timelines: worst margin 45,584 B at KCB 48); the off builds are
  main's byte for byte (timing r1 rows 1-2: 180 binaries; fed: 85), fresh build caches (`cpu-checks/cpu8.log`).

### 4.2 Deeper-MTP probe ("rows4")

- **Stage 1** (rows4-device.sh, ~30 min): r2_check timing --rows 1|2|4 --mlp r1 --no-hc, RESIDENT_QSA_INPLACE=0 (the dense attention),
  at 1K, in the order 1 2 4 4 2 1. It times the paths that take 4 rows today: the chunked GDN, the dense attention with packed passes, R1's
  MLP and the hub's bytes. The diff only lets r2_check timing and kernel_size take 4 rows (`--no-hc`, `--qsa-inplace 0` for kernel_size).
  CPU check (passed): the rows 1 / 2 / 4 builds fit (worst margin 68,096 B at KCB 48).
- **Stage 2** (not written, ~2 days): HC at 4 rows. The x_in post-op takes at most 2 rows (streamer_compute.cpp hc_post_rows,
  static_assert kNR <= 2: a DEST budget); at 4 rows it would run one branch a pass. NR = 4 HC has never run on the device.
- **Modelled, not timed:** the MoE (the union of r rows' experts and the busiest chip from the router over a teacher-forced stream on the
  CPU, times ~1.9 µs an expert a layer, plus the imbalance), the in-place QSA (one pass a row: +33 µs at 1K, +80 µs at 32K a QSA layer).
  A 3-row verify runs in 4-row tiles (tiny tiles have 1, 2, 4, 8 or 16 rows).
- **Pass bar for K = 2 or 3:** an extra row costs at most 1.8 ms at 1K and at 32K (≥ +10% output against K = 1 at today's acceptance);
  1.8-2.5 ms, the owner; above 2.5 ms, drop it. Today's model says 2.3-2.9 ms.
- **Acceptance data:** device K = 1, code review: alpha 0.70-0.86; CPU chained (`mtp_chained_acceptance`): 0.78 / 0.79 / 0.79 by depth
  (s5), 0.74 / 0.77 / 0.77 / 0.73 (s6), so 1.74-1.78 / 2.31-2.40 / 2.75-2.89 / 3.06 tokens a pass at K = 1-4; GSM8K (G7's wall time,
  no draft counts logged): about 0.6-0.65.

## 5. Two code studies (CPU)

### 5.1 HC second row (streamer_compute.cpp)

At 2 rows the x_in local wait grows 9.1 → 13.9 µs a half and the DJ local wait 4.8 → 5.95 µs, spread over many small per-row operations:
two S passes instead of one (:1501-1539), 4 HiFi4 O matmuls instead of 2, the G in0 chunks in 4 runs instead of 2 (row 16 falls in face 2,
hc_in0_chunk), and the row-scale patterns Rs_b and Av_b built from NR copies of the U_u pages (hc_xin_pass, hc_write's own branch).

- **T1** one S pass (cb_hc_m with 4 pages, or 1 x 32 fp32 tiny pages): −0.3 to −0.5 µs a half. Bit-exact.
- **T2** Av_b computed after x_in's pack into cb_hc_S (free until the next post-op; UnpackToDestFp32 set for it), the write copies one
  page: −0.3 to −0.4 µs a half. Bit-exact (the same fp32 values).
- **T3** a per-row scalar multiply on the SFPU instead of every U_u build: −1.2 to −1.5 µs a half, bit-exact in principle, but it needs
  our own SFPI function (the kernels use only tt-metal's SFPU calls).
- **T4** contiguous L chunks: −0.3 to −0.4 µs a half; the K order changes, so records move.

### 5.2 Hub fixed cost (mlp_hub.cpp finish_sub / send_sub)

- **H1** the flag multicast right after the x multicast, without the ack wait: tt-metal's own kernels rely on the order of a data and a
  semaphore multicast on the same NOC and VC (ttnn conv2d reader_conv_activations_2d_mcast_padded_with_halo_3x3_weights_v2.cpp:291-293;
  both calls default to noc_index and NOC_MULTICAST_WRITE_VC, dataflow_api.h:945-949, :1772-1776). x goes half over each NOC, so each half
  needs its own flag (a second semaphore on the streamers). −0.3 to −0.5 µs a round. A failed order would show as stale x (the records
  replay), not as a hang.
- **H2** each fabric packet sent once its streamers' pieces are in (per-packet gather counts): −0.2 to −0.4 µs a round.
- **H3** the sum and the multicast in two chunks: −0.2 to −0.3 µs a round.
- Fabric NOC_MULTICAST_WRITE straight into the streamers is not a route: the pin marks it "mcast has bug"
  (tt_metal/hw/inc/hostdev/fabric_edm_packet_header.hpp:101).

## 6. The column split's leftovers

- **d24d a0061d4b** (`probes/p1/d24d-moe-cs-decode-a0061d4b.diff`, G1 v3's measured build): correct, no 2-row gain (moe-balance-plan.md
  §6.2.1). Its off builds are main's byte for byte for fed and R6, but not for tpot: streamer_compute and the attention compute kernels
  differ there (their CB descriptors and fidelity in chlkc_descriptors.h). Not chased.
- **d24e** (on a0061d4b): one partials semaphore per owned slot (SEM_Q, SEM_m, SEM_M; never used on the streamer cores by any kernel in
  any build — its doc text carries the audit and how the owner's wait target accumulates). CPU tests 77 passed. Its device check
  (d24e-device.sh: G1's accuracy gate, then the 2-row step at 1K and 32K against a0061d4b; at most 0.03 ms slower) was never run.
- **The d24d series** (on f221e72f): 0001 the column split with the Compact pack order (de6c24a2), 0002 the per-slot semaphores
  (c19a5bfc); combined d68e7000.
- **Fed CB indices** for any column build that serves: 54 (cb_moe_tmp, unused with HC) and 35 (cb_ple_p into cb_ple_kv's FIFO), and
  about 66.5 KB of L1 at 2 rows taken from the weight ring.

## 7. Parked files

`strata-data/probes/p1/parked/decode2/` (the diffs read-only). Device scripts take the diff and its md5 as DF / MD; each checks the tree,
applies the diff, removes it at the end, and runs under r0/run.sh (below 50 C for speed, thermal log, KILL timeout).

| File | md5 | What |
| --- | --- | --- |
| altg-probe-a974492d.diff | a974492d7569dea8969adf5a6184064c | §4.1, applies on main 8adf8f64 |
| altg-device.sh | de20d4f94986661423af62708e07999e | §4.1's device run |
| rows4-probe-b27ff133.diff | b27ff1339c4931da9c86c18607163dc6 | §4.2 stage 1, applies on main 8adf8f64 |
| rows4-device.sh | 92a8c10f5bcdf3b058382cca05c3bda4 | §4.2 stage 1's device run |
| d24e-slot-semaphores-on-a0061d4b-27f3d939.diff | 27f3d9394c923244e9881a2e4bf33236 | §6, on a0061d4b |
| d24e-device.sh | 2445196bd9461ff9902fa98e78983589 | §6's device check |
| 0001-P2-d24d-1-2-the-column-split-with-the-Compact-pack-o.patch | de6c24a280e318e5083d29948a3f4897 | §6, the series on f221e72f |
| 0002-P2-d24d-2-2-one-partials-semaphore-per-owned-slot-SE.patch | c19a5bfc9323172da43e52133c140bb8 | §6 |
| d24d-moe-cs-decode-d68e7000.diff | d68e700097fe70cb60648d70af7391f9 | §6, 0001 + 0002 as one diff |
| tools/same_bins2.py | 69afc4b03348e6f2666d54aebf531b1c | byte identity of kernel_size --keep builds (loadable segments) |
| tools/bindiff2.py | 315ae196e573167d7eef910c6f93c0fc | pairwise segment diffs of one kernel's binaries |
| tools/progdiff.py | aea2f2d6ef3910e9873c7227d5af693b | compile-input diffs of two programs.json |
| cpu-checks/ | | the CPU logs and size results quoted above |

Elsewhere: `probes/p1/d24d-moe-cs-decode-a0061d4b.diff` (a0061d4be2d6fa6f0c4e0f86892f4307) and `probes/p1/lev1/g1-device-v3.sh`
(2cc878f1bfadc63bd56798c4bad29cad).
