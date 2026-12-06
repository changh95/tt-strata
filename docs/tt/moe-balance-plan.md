# The MoE balance: the column-split expert layout (plan, 2026-12-05)

The owner approved the change on 2026-12-05 (`docs/agent-memory/owner-preferences.md`): chip c holds intermediate tiles [5c, 5c + 5) of
every expert, one copy for decode and prefill; plan first, then the change. This is the plan.

**Status (2026-12-06): G1 missed, and the layout stops here** (§6.2.1). The column split's MoE is correct on the device, but the 2-row
step (the serving MTP verify) is only 0.004 / 0.022 ms faster at 1K / 32K, against the 0.4 ms the gate needs. The decode kernels (item b,
d24d) stay uncommitted: `strata-data/probes/p1/d24d-moe-cs-decode-a0061d4b.diff`. Nothing of the layout serves.

Sources: the probe (c8dc63e4; `tt/resident/README.md` "Balanced experts"; `strata-data/probes/p1/moeprobe/`), the decode MoE
(`docs/tt/resident-r3-moe.md`), the slab MoE (`docs/tt/prefill-rp1-slab-moe.md`), the prefill plan (`docs/tt/prefill-redesign-plan.md`
§2.2). Demo paths are relative to `strata-deps/tt-metal-p1/models/demos/blackhole/qwen38_flash_next/`.

## 1. Why, in numbers

- **Today** each expert lives whole on one chip (chip c: experts [128c, 128c + 128)). A token's experts land on chips by id: the busiest
  chip holds 4.26 of 10 at 1 row and 6.60 at 2 rows (d11 tpot streams), against a mean of 2.5 and 4.2. The other chips wait for it in
  the y_mlp round (12-19 µs a layer).
- **Column split:** every chip computes a quarter of every expert of the step, so its bytes are equal by construction. The probe
  measured the marginal cost of a quarter-expert slice at o = 0.07-0.22 µs on top of its bytes (bar 0.5 µs).
- **Projected:** −0.55 to −0.80 ms per 2-row step: serving 1K 154.5 → 162-166 tok/s, 4K 143.5 → 150-154, 32K 141.5 → 148-151.
  **Measured by G1:** −0.004 / −0.022 ms at 1K / 32K. The projection left out the partial exchange (§6.2.1).
- **The cost:** a new expert cache, new decode MoE kernels, the slab MoE re-addressed, and no `moe_compute` left at serving (§6).

## 2. Acceptance

The change serves only when every line holds, on the serving config (the ring, PLE + GR, MTP K=1), with the switch on (§5 e) against
the same tree with it off:

| Gate | Criterion | How |
| --- | --- | --- |
| Decode correctness | bit-exact against `fn_moe`'s column-split mirror (fixed records and the router path); within today's tolerance against the fp64 reference (MoE path rel 0.55%) | `r3_check fixed`, `router`, `--zero-mixers` (§8 steps 4-5) |
| Records | new records for every serving config (the reduction order changes, §7), each repeated: `--repeat 2` identical | the records round (§8 step 8) |
| Ref A' | hard misses ≤ today's 15; near ties reported | the Ref A' run on the new records |
| G7 | ≥ 49 / 50 | as for every numerics change |
| Decode speed | 2-row tpot at 1K / 4K / 32K: no context slower (the speed gate, 0.03 ms), and the 2-row step faster by ≥ 0.4 ms (G1; projected 0.55-0.80) | `r2_check tpot --rows 2` before / after |
| Serving speed | the speed table at 1K / 4K / 32K: output tok/s up at all three; prompt tok/s not lower than G2's +10% slab MoE allows: ~93 ms of slab MoE per 2048-row slab (49 layers × ~1.9 ms) → +9.3 ms a slab → 4K 3,701 → ≥ ~3,640 tok/s (−1.6%), 32K 4,181 → ≥ ~4,100 (−1.9%) | `engine_speed` |
| Size | the fed pair at KCB 40 through the size and pairing checks (today 2,032 B spare in the streamer group, where the MoE code is: §4.4); tpot / timing at 48, R6 at 32 | `kernel_size --program fed / tpot / timing / r6` |
| DRAM | free DRAM after the captures not worse than today's by more than 0.5 GB per chip | the engine's post-capture report |
| MTP | the draft layer's 512-expert MoE on the new layout, in decode and in its slab pass, every form | the records and G7 run it |
| One copy | one copy of the experts on the device; no `moe_compute` call left at serving (§6.3); the demo's packed cache stays on disk for the demo's own runs | the engine's INFO (`prefill_moe=`), DRAM report |

## 3. The layout (the spec prefill2 builds the slab MoE against)

**Across chips.** Chip c holds, for every layer l (48 backbone + the MTP layer) and every expert e (0..511):
- W0 / W1 (gate, up): hidden K tiles 0..79 × intermediate column tiles [5c, 5c + 5);
- W2 (down): intermediate K tiles [5c, 5c + 5) × hidden output tiles 0..79.

1,200 BF4 tiles (576 B: 64 B exponents + 512 B mantissas) = 691,200 B per expert per chip; 512 experts = 353.9 MB per layer per chip,
as today. Chip c's columns are today's ring roles 2c (columns 5c..5c+2) and 2c + 1 (5c+3, 5c+4) of the packer's map
(`resident-r3-moe.md` §1.3): the conversion moves whole tiles between chips and never splits one.

**Within a chip: K split over the 8 banks.** Bank position b (the chip's ring order, `ring_order[b]`, as today) holds per expert:
- W01 piece: K tiles [10b, 10b + 10) × the chip's 5 columns × (gate, up) = 100 tiles, 57,600 B (2.5 blocks of 23,040 B);
- W2 piece: the chip's 5 K tiles × output tiles [10b, 10b + 10) = 50 tiles, 28,800 B (1.25 blocks).
86,400 B per expert per bank (the W01 piece in the layer's w0_w1 tensor, the W2 piece in its w2 tensor: Address, below); 44.24 MB
per bank per layer, as today. Why not columns to banks: 5 columns over 8 banks leaves banks without W01 (5.25 blocks an expert on five
banks, 1.25 on three), and the decode MoE is bank-bound.

**Tile order in a bank piece:**
- W01: 10 rows (k = 10b + i, i = 0..9), each [G c0, U c0, G c1, U c1, G c2, U c2, G c3, U c3, G c4, U c4] (c_j = 5c + j): a ct-4 / ct-4 /
  ct-2 split per row reads the first 4, next 4 and last 2 tiles of a row (the decode's DEST passes; the slab MoE's two passes).
- W2: 5 rows (K tile 5c + j, j = 0..4), each the 10 output tiles 10b .. 10b + 9.

**Address.** Per layer the demo's two tensors, with the demo's shapes, memory configs and mesh split ([8, 1, 512, 10 | 5, 320, 128]
bfloat4_b, HEIGHT_SHARDED over the 8 banks in ring order, dim 2 split 128 a chip). A bank holds as many tiles as before (w0_w1:
512 × 100 = 128 × 10 × 40; w2: 512 × 50 = 128 × 5 × 40); only the tiles' meaning changes. For global expert e (0..511):
- `w0_w1: byte(bank ring_order[b]) = base01[l] + e × 57,600 + (10 i + t) × 576`;
- `w2: byte(bank ring_order[b]) = base2[l] + e × 28,800 + (10 j + t) × 576`;
- the bases from the address table, as today's 98 (the tensors' strides are not guaranteed).

Why the demo's two tensors and not one 86,400 B piece: the cache keeps the demo's file form (headers, byte counts, manifest schema), so
the demo's loader and `flashnext.routed_from_cache` load it unchanged, with no new memory config; the decode reads two tensors a layer
today. One piece would save one DRAM read per expert and bank, and would need a new tensor form for the files, the loaders and the
memory configs.

## 4. Decode (work items b and d: decode2)

### 4.1 Data flow of one MoE half-layer, per chip (today's in `streamer_common.hpp:213-227`)

1. Router: unchanged (TP by chip, the hub's two-phase record). The record lists **all** of the step's experts with global ids (1 row: 10;
   2 rows: the union, up to 20 = today's kMoeMax), the same record on every chip, a weight per (row, expert) as today.
2. W01, bank b's MoE core (j0): per expert its 2.5 W01 blocks → partial [G, U] of the chip's 5 columns over its 10 K tiles, fp32
   (10 row tiles).
3. The column sums: each MoE core sends its 10 partial row tiles of expert slot k to that expert's owner, MoE core k mod 8; the owner adds
   the 8 partials in fp32 (the router owners' SFPU add, `streamer_compute.cpp` moe_router), applies silu(g) · u · w per row and
   multicasts the 5 bf16 activation tiles to the 8 MoE cores. (Today: each role's activation to every role. New: one small extra hop,
   8 × 10 row tiles of an expert.)
4. W2, bank b's MoE core: Σ over experts act_e (5 K tiles) · W2 piece (5 K × 10 outputs) in one DEST, finalized with the shared expert's
   down block as today, to the hub slot at tile 10b. The hub's y_mlp round now sums the four chips' K quarters; its protocol is unchanged.

Per expert per bank 3.75 blocks (today 15, on the owning chip only); compute per expert per core W01 10 K × 10 tiles, W2 5 K × 10 tiles.

### 4.2 Files

The decode part of §11. The old path stays behind the switch until the change is served; then it is removed, so the serving build
carries one MoE path (the streamer group has 2,032 B spare at KCB 40; §4.4).

### 4.3 A host walk of the MoE dataflow

Feasible with the attention walk's harness (`tt/tests/attn_walk.cpp`): the real streamer reader / writer and mlp_hub on a skeleton
program (r2_check timing, `--mlp`, the MoE half only), compute as a CB-protocol replay of moe_w01 / the owner / moe_w2, the other chips'
y_mlp partials as a stand-in. About 3-4 days; decided after the first kernel draft (if the protocol changes are as small as 4.1, a
targeted walk of the partial / owner / multicast counts only).

### 4.4 Size

The column-split path replaces code rather than adding it: W01's loop is simpler (no pair / half split, no cross-bank half blocks),
W2's is shorter (kt 5). The partial send and the owner's sum are new. Every build goes through `kernel_size --program fed / tpot /
timing / r6` with the switch on and off; if the streamer group goes past KCB 40's budget, the old path is compiled out of the serving
build first (the switch's off state then is the packed cache's builds only). KCB is not the only L1 limit: the persistent L1 must stay
as it is (§10, the demo's prefill).

## 5. The work split

| Item | Owner | Contents | Gate |
| --- | --- | --- | --- |
| **a. Column-split BF4 cache** | decode2 | `tt/tools/expert_cs_cache.py`: from the demo's packed cache (the manifest's 49 layers × 2 tensors × 4 chips), regroup whole tiles into §3's layout per chip, write a cache of the demo's own form next to the demo's (`strata-data/tt-cache/caches/bf4-experts-cs[-<store>]/<demo cache id>/`: the same file names, headers, byte counts and manifest schema with new sha256s; `column-split.json` holds the source hashes and the converter's; ~65 GiB; 1.8 TB free). Its own check: every tile of every layer against the packed map (`tt/slab/bf4_layout.py` maps the packed side), the headers, a checksum per file, the source unchanged since the conversion, and a CPU decode of 3 random experts per layer against the demo cache's `unpack_expert` (and the pack's BF4 values). The loader is today's: `flashnext.routed_from_cache(mesh, layers, root)` and the MTP's `mtp_moe_device`, with the column split's root. | bytes equal, checksums; it gates b and c |
| **b. Decode MoE kernels** | decode2 | §4: spec, kernels, switch, size checks, the MoE walk if feasible | fixed records and router bit-exact against fn_moe; G1 (§6.2) |
| **c. Slab MoE re-addressed** | prefill2 | §6.1 (from the RP1 code map); every `moe_compute` call at serving replaced (§6.3) | slab_check verdicts against the oracle; G2 |
| **d. The MTP draft layer** | decode2 (decode), prefill2 (its slab pass) | the same kernels with the MTP layer's experts and address table; its slab pass (`QWEN38_MTP_SLAB_PASS`) on every form | as b and c |
| **e. One serving switch** | decode2 | `--expert-layout {packed,column}` (engine_main, through engine_resident's env as RESIDENT_EXPERT_LAYOUT, like the ring), default packed; make_run_config writes it and names the records `-cs`; flipped in one records round with both sides on | §2 |

## 6. Prefill (items c, d: prefill2)

### 6.1 The slab MoE under the layout (from the RP1 code map)

- **D (dispatch):** the counting sort covers 512 experts on every chip instead of the chip's 128 (`moe_dispatch.hpp:19, 46-56, 88-95,
  527`, `moe_dispatch.cpp:63-66`, `moe_work.py:31, 140, 221, 238-240, 291`, `moe_plan.py:33-80`); every chip builds the same lists.
  Reports and builder regions grow (past `DISPATCH_SCRATCH` 256 KB).
- **A (gate / up):** banks are K slices now, so a unit needs all 8 banks' pieces of an expert (460,800 B) to finish its columns — no role
  runs; hot experts split by row blocks. DEST holds 5 gate + 5 up + score = 11 fp32 tiles > 8: two passes per row tile. The strip fits
  single-buffered (~1.07 MB at KCB 40), not double-buffered (1.52 MB).
- **B (down):** role runs stay (bank b = outputs [10b, 10b + 10)); the per-bank W2 piece is 28,800 B and its K loop 5. Units grow past
  `DISPATCH_CAP` 3,072 at 8 runs a block. A W2 piece is not a multiple of the 11,520 B read packet (`moe_read.hpp:34-35`).
- **C (combine):** unchanged in kind; every row tile now has all 10 pairs of each token (planes 10).
- **The partial:** a K quarter over all experts; the demo's reduce-scatter sums it unchanged. The demo's shared expert is TP-split already.

### 6.2 What it costs, and the gates

- **Traffic per chip per layer** (median; today's measured X 21, A 319, B 163, C 43 MB, ~1.9 ms): every chip handles all 20,480 pairs at
  a quarter width instead of its ~5,000-7,000 at full width. x reads 43 → ≥ 105 MB, contribution writes ~43 → 105-189 MB, C reads
  43 → 105 MB: about 544 → 765 MB, +0.7 ms a layer if DRAM-bound, **+35-40 ms per 2048-row slab** (about +0.6 s on a 32K prompt).
- **What could pay for it:** x multicast per row block (a row block's x read once per chip, not once per pair: most of the +60 MB);
  bfp8 contribution blocks (−100 MB); the combine fused into B (most of C).
- **G1 (decode, before any prefill work):** item b's kernels on zero weights in the timing skeleton (r2_check timing `--mlp`, fixed
  records): the y_mlp round and the 2-row step against §1's projection; go if −0.4 ms or better per 2-row step.
- **G2 (prefill, before item c's full change):** a slab MoE timing probe on the new layout (synthetic slab, phases A / B / C with the
  mitigations): go if within +10% of today's slab MoE time. Otherwise the decode gain is weighed against the prefill loss by the owner.

### 6.2.1 G1's result (queue228, 2026-12-06): missed

d24d (`strata-data/probes/p1/d24d-moe-cs-decode-a0061d4b.diff`) on main a2f7fd83, in r2_check timing's skeleton (random weights, fixed
records, the bf8 shared expert, 48 layers, 50 traced steps, start below 50 C), packed against column. Evidence:
`strata-data/probes/p1/g1v3/summary.json`, `probes/p1/lev1/g1-device-v3.log`, `probes/p1/r0/g1v3-*`.

| | packed | column | column − packed |
| --- | --- | --- | --- |
| MoE accuracy: worst moe_rel over 4 steps (r3_check fixed, 4 layers, 1 row) | 0.0448 | 0.0437 | |
| 2-row step at 1K (ms) | 9.290 | 9.286 | −0.004 |
| 2-row step at 32K (ms) | 10.758 | 10.736 | −0.022 |
| 1-row step at 1K (ms) | 7.000 | 6.675 | −0.325 |

The gate needs −0.4 ms at 1K and at 32K with 2 rows, the serving step (the MTP verify). The timelines, medians a layer (µs):

| | 2 rows, 32K: packed | column | 1 row, 1K: packed | column |
| --- | --- | --- | --- | --- |
| y_mlp round | 58.8 | 55.6 | 43.6 | 39.4 |
| its local wait (this chip's MoE cores) | 38.6 | 50.4 | 16.6 | 34.2 |
| its peers wait (the other chips) | 17.0 | 2.8 | 23.8 | 3.0 |
| W01, the slowest MoE core | 49.1 | 32.4 | 29.1 | 19.6 |
| W2, the slowest MoE core | 34.5 | 7.0 | 21.4 | 4.6 |
| the partial exchange (partials to the owner, its sum, the activation multicast) | — | 27.9 | — | 20.6 |
| the MLP half on a MoE core | 80.8 | 99.1 | 51.5 | 67.5 |

- **The balance works.** The peers wait falls by 14.2 µs a layer at 2 rows and by 20.8 µs at 1 row. The slowest core's W01 and W2 come
  down to about the median.
- **The exchange costs about as much.** It sits between W01 and W2 on every MoE core, and the local wait grows by 11.8 µs (2 rows) and
  17.6 µs (1 row). The y_mlp round nets −3.2 µs (2 rows) and −4.2 µs (1 row) a layer. Summed over the six rounds, the medians move by
  −2.6 µs a layer at 2 rows (−0.13 ms a step); the timed 2-row step moved by −0.02 ms.
- **Why the projection missed.** §1's −0.55 to −0.80 ms was the peers wait removed (the probe's balanced experts: −0.84 ms a 2-row step)
  less the quarter slices' own cost (o = 0.07-0.22 µs a slice). It left out the exchange (§4.1 step 3): each expert's 8 fp32 partials
  to its owner, the owner's sum, and the activation multicast, all on the critical path between W01 and W2. §10 allowed about 1 µs an
  expert; G1 measured 27.9 µs a layer for the 16.8 experts of a 2-row step and 20.6 µs for the 10 of a 1-row step, about 1.7-2.1 µs an
  expert. The term the projection needed is the exchange plus the local growth it causes: +11.8 µs a layer at 2 rows, which takes most
  of the −14.2 µs of peers wait.
- **Decision:** G1 is a stop point (§8). The layout does not go on as specified, and d24d is not committed. A redesign (the exchange
  overlapped with W01, fewer or bf16 partials) is weighed against the other decode levers before any more work on it. Its ceiling is the
  peers wait at 2 rows: 14.2 µs a layer here, 18-19.5 µs with the router's real routing (the serving tpot timelines), so −0.68 to
  −0.80 ms a 2-row step if the exchange cost nothing.

### 6.3 Every `moe_compute` call at serving must go (a second copy of the experts does not fit)

| Path | Where | Plan |
| --- | --- | --- |
| 128-row chunks (`_routed_partial_stream`) | `ttnn/moe.py:1115` | pad to the smallest slab form, or a small-row slab MoE form |
| 32-row chunks and padded tails (`_routed_local_sum`) | `ttnn/moe.py:1246-1335` | the same |
| The MTP layer's 32 / 128-row twins | `ttnn/mtp_v2.py:2943-2945, 3188` | the MTP slab pass on every form |
| `admit_slab_call` (moe_compute under NO_DISPATCH, layer 0) | `ttnn/moe.py:948-1009`, `ttnn/layer.py:1281-1297` | dropped with the hook |
| The shape checks before the hook | `ttnn/moe.py:1029-1042` | relaxed for the new tensors |
| slab_check / moe_tap references | `tt/slab/moe_tap.py:28`, `tt/tools/slab_check.py:905-908, 940-943` | the CPU oracle only |

This is the critical path: decode cannot serve the new layout before it is done.

## 7. Numerics

Per expert the output becomes the sum over four chips of K-quarter partials: the within-chip column sums in fp32 on the SFPU, the
cross-chip sum the hub's fp32 adds (decode) and the reduce-scatter (prefill). The reduction order changes, so the bits change: new
records for every config, Ref A', G7, the accuracy tables and the speed tables (§2). The weights do not change (whole-tile regrouping).

## 8. Order and device steps (each run under its own named watchdog; the decode steps through `r0/run.sh`: below 50 C, thermal log
with --abort-c 85, `timeout -s KILL`, `taskset -c 1-7,9-15`)

| # | Step | Device | Watchdog / stop |
| --- | --- | --- | --- |
| 1 | a: converter + its checks on 2 layers, then all 49 | none (host, NVMe) | bytes / checksums |
| 2 | b: fn_moe spec + CPU tests; kernels behind the switch; size checks on and off | none | sizes, pairing |
| 3 | **cs-g1**: r2_check timing `--mlp` fixed records, switch on vs off, 1 and 2 rows | ~20 min | the step named; KILL at 1,800 s |
| 4 | **cs-fixed**: r3_check fixed with the new cache, 4 layers, against fn_moe's mirror | ~15 min | bit-level or stop |
| 5 | **cs-router**: r3_check router (TP router, real records), then `--zero-mixers` against fp64 | ~20 min | today's tolerance |
| 6 | **cs-g2** (prefill2): the slab MoE timing probe on the new layout | ~20 min | G2 |
| 7 | c / d: the slab MoE re-addressed, every moe_compute path replaced, the MTP forms; slab_check verdicts | per prefill2's plan | |
| 8 | **cs-records**: both sides on, every serving config's records, Ref A', G7, the speed table; the switch flipped | ~2 h | §2 |

Estimate: a 4-5 days, b 1.5-2 weeks, c / d (prefill2) 1.5-2 weeks, e and the records round 3-5 days: about 4-5 weeks, half of it on the
prefill side. G1 and G2 are the stop points.

## 9. DeepSeek V4.1-Flash

What carries over: the cache tool (a regrouping of whole quantized tiles, with a byte-level check), the decode pipeline's K-split with an
owner sum (any expert width split over chips), the switch and the records round. What does not: its experts sit in a host tier and come
over PCIe; a column split there makes every chip fetch a quarter of every selected expert — the same bytes, four times the transfers and
the PCIe latency four times per expert — so its layout is its own decision, made against its host-tier measurements. What decides it:
whether the host-to-chip expert reads are bound by each chip's link bandwidth (then four quarter-reads over four links cost about one
whole read, and the split's balance wins) or by the number of transfers and their latency (then each expert whole on one chip wins);
measured on T2's PCIe links when DeepSeek starts.

## 10. Risks

- **Prefill cost** (§6.2): the largest; G2 decides.
- **The extra decode hop** (§4.1 step 3): if it costs more than ~1 µs an expert, pair the owners per bank (4) or reduce the partials in a
  tree; G1 measures it. **Measured (§6.2.1):** about 1.7-2.1 µs an expert, on the critical path; it is why G1 missed.
- **The fixed cost per layer** the probe saw (fit intercept 10.9 µs against today's): partly the probe's 20-tile exchange; the real one
  moves 5 tiles. G1 measures it.
- **Size at KCB 40** (§4.4).
- **Persistent L1 against the demo's prefill** (learned from d17, 2026-12-05): the resident's persistent L1 (the l1_pack arena and any
  buffer kept across steps) is L1 the demo's prefill cannot use for its intermediates. d17's +37.6 KB arena passed KCB and the size
  checks, then a demo PLE op's L1 output in resident-mtp's startup prefill landed in another program's static CB region (tt-metal
  program.cpp:2677-2684, "clash with L1 buffers"). So the column split's new decode buffers (the partials, the activations) are per-core
  CBs of the streamer programs, not arena slots; every step that changes the resident's L1 shows the resident L1 report before and
  after, and runs resident-mtp's demo-prefill startup and the slab forms before its records.
  - **The edge, measured** (probes/p1/l1edge-v4, queue209: N KB more persistent L1 after the resident's build — the d20 balloon,
    which lowers the bottom of persistent L1 as a bigger arena does — bisected over engine starts, each clash named by program and
    frames). The allocator places buffers top-down around holes, so the lowest buffer moves in steps, not 1:1 with N (an estimate of
    21.8 KB from d17's shortfall was wrong):
    - the serving config (`--prefill-ple every`): starts with 32 KB, clashes at 40 KB 832 B short — edge 40,128 B. The binding program
      is our slab QSA hook (tt/slab/qsa.py:176, CB region to 1,223,360; short 9,024 B at 48 KB, 25,408 at 64); at 128 KB the slab MoE
      (A) too. With `every` the demo's PLE gate no longer binds;
    - the demo-PLE config (resident-mtp with the demo's prefill): starts with 36 KB, clashes at 40 KB 2,112 B short in the PLE gate
      (ple.py:1422; 1420 at 64 KB) — edge 38,848 B; d17's +37.6 KB arena failed there, which validates the method.
    - The budget for persistent L1 a change may add: the serving edge less max(8 KB, 20%) = 31,936 B. `tt/tests/test_resident_l1.py`
      fails past it; `kernel_size --program fed | r6` prints each model's arena against it (`persistent-L1` lines). A new or bigger
      prefill program brings its own margin: rerun the balloon bisection with its diff and switch on, and keep the edge at 8 KB or more.
  - **Which paths reach that op** (the demo's PLE gate, ple.py:1405-1446: three token-major fp32 tensors in L1 at :1417-1420, on 128
    rows a block):
    - `_inject_ple_slab`'s 16 blocks of 128 rows (layer.py:1342-1370) when the slab PLE hook is off: `--prefill-ple demo`, which is
      resident-mtp's demo-prefill config (d17's failure) and the demo's own runs. `--prefill-ple slab` replaces it.
    - The chunk forms: `forward_chunk_generic`'s non-slab rows (layer.py:1471) — the 128-row long chunks and the 32-row chunks and
      padded tail that the prefill plan runs after the slabs (`prefill_plan`, the demo's qwen38_prefill_driver.py:117-175, with
      long_chunks=True: engine_demo.py:80; 2-3 long chunks a prompt in the 4K / 32K profiles). `--prefill-ple every` (ac4c538c, opt-in)
      sends them to `slab.ple:inject_chunk`, which keeps everything in DRAM.
    - Not served: the demo's lanes, decode and MTP verify paths (layer.py:1724, ple.py:1841, mtp_v2.py:1095); the resident decodes.
    Item (c) and the every-form drop-in replace the MoE of these forms, not their PLE. With `--prefill-ple every` (serving since round
    2) no path of the serving config reaches the op; the edge above is then our slab QSA program's, and `--prefill-ple demo` keeps the
    PLE gate's.
- **The demo's own small forms on the column-split tensors** (prefill2, 2026-12-05): the demo's decode, verifier and lane MoE forms (below
  32 rows) keep moe_compute under the slab hook's chunk switch (tt/patches/p1-slab-moe 0002). With the resident decode they serve
  nothing, but they still run in the demo's warm passes and captures on the column-split tensors, with wrong values. So item e refuses
  the column layout with the demo's own decode (docs/tt/prefill-rp1-slab-moe.md §20.5).
- **A''s circular buffers in the chunk forms** (prefill2): about 0.73 MB a core on every core, plus at 128 rows the x shard (160 KB on 4
  cores), beside whatever L1 the chunk forms hold at the MoE. Today's slab phase A holds about 1.15 MB of CBs and serves beside the
  resident, so the slabs are fine; the chunk forms are first seen on the device with the drop-in. A clash raises at enqueue (no hang).
- **The demo's loader converts a layer it does not find**, into the root it is given (bf4.py:1362-1400): pointed at the
  column split's root with a layer missing, it would write a packed layer there. The converter writes all 49 layers and its check
  covers them; item e refuses to start unless the column split's manifest has all 49; the files are read-only.
- **T1 (one p150):** a single chip holds all four quarters — the same bytes as today's single-chip layout — so T1 needs its own cache form;
  not in this plan.

**Kernel lessons from G1 v1-v3** (queues 213, 219, 228). The code is not committed (d24d), but these hold for any new kernel, DeepSeek's
included:
- **custom_mm's Compact DEST layout and the packer strides** (G1 v1): after a custom_mm Compact init, never call
  `pack_reconfig_data_format`, `pack_init` or another pack init before the pack. custom_mm's pack init sets the Compact strides
  (llk_pack_custom_mm.h: output tiles 16 rows apart, face 1 at row 8); a pack format reconfig or pack init re-derives the Default ones
  (`set_packer_strides`, cpack_common.h:589 and :331-345: tiles 64 rows apart, face 1 at row 16), and the pack then reads the wrong DEST
  rows. Configure the pack's format and block MOP first and custom_mm last; restore with custom_mm's uninit. The column split was the
  first Compact user; its MoE came out unrelated to the reference (moe_rel 1.09 against packed's 0.04).
- **The unpack geometry of B x 32 tiles after a matmul** (G1 v2): after a custom_mm or matmul, srcA holds the weights' 32 x 32 face
  geometry (SrcOrder::Reverse puts in1 on srcA). Before copy_tile of a B x 32 tile, reconfigure srcA with `reconfig_full_operand_srca`
  (format and geometry, reconfig_data_format.h:270), not `reconfig_data_format_srca` (format only): otherwise the tile is unpacked as a
  32 x 32 one. The owner's fp32 partials came out at moe_rel 0.65-0.78 that way.
- **One semaphore counting several producers' items** (G1 v2's review): the owner counted all its experts' partials on one semaphore, 8
  an expert, so a fast bank's partial of a later expert could stand in for a slow bank's of an earlier one. d24d waits for all of them
  before the first; one semaphore per owned slot is the cleaner form (decode2's d24e, not run).
- **CB indices on the streamer cores** (G1 v1): the streamer group's 64 CB indices are nearly all taken (the serving fed main has none
  free), and two CBs at one index on a core fail only when tt-metal builds the Program (program.cpp:1405-1420). d24d picks the lowest
  free indices per build and checks every streamer index once a core in model.py, so the CPU size builds fail on a clash too. Two
  indices could be freed in the fed main: 54 (cb_moe_tmp, unused with HC: streamer_compute.cpp reads it only when chip == 0 && !kHc) and
  35 (cb_ple_p, compute-only, could share cb_ple_kv's FIFO).

## 11. Files to touch

**Converter (item a):**
- `tt/tools/expert_cs_cache.py` (new): the converter, its byte-level check and checksums, the manifest.
- `tt/slab/bf4_layout.py`: the column-split map next to the packed one, shared by the converter, the decode and the slab MoE.
- `tt/tests/test_expert_cs_cache.py` (new): the BF4 tile decoder, a small conversion round trip and the check's negative cases (the
  map against the packer on tagged tensors: `test_slab_bf4_layout.py`).
- `tt/tools/bfp.py`: the BF4 tile decoder (the check's decode).

**Decode (items b, d):**
- `tt/resident/fn_moe.py`: `emulate_chip_cs`, `routed_quarter`, `record_rows_cs` (on `bf4_layout.cs_tensors` / `cs_pieces`); the four
  chips' sum against `routed_partial` (P1, with item a).
- `tt/resident/qwen36_resident/kernels/streamer_common.hpp`: named arg `expert_layout` (kMoeCs), the piece constants.
- `.../kernels/streamer_reader.cpp`: MoeStream on the 57,600 B W01 and 28,800 B W2 pieces (two tensors a layer, as today).
- `.../kernels/streamer_compute.cpp`: moe_w01 (10 K × 10 tiles, partials), the owner's sum + silu · u · w, moe_w2 (kt 5).
- `.../kernels/streamer_writer.cpp`: the partials to the owners, the activations' multicast, the counts.
- `.../kernels/mlp_hub.cpp`: the record of all experts, the same on every chip.
- `tt/resident/qwen36_resident/model.py`: `expert_layout` from `RESIDENT_EXPERT_LAYOUT`, the address table, the activation and partial
  CBs.
- `tt/resident/r6_engine.py`, `r7_engine.py`, `fn_mtp.py`: load the column-split cache, the MTP layer's too.
- `tt/resident/r3_check.py`, `r2_check.py`: `--expert-layout` for fixed / router / timing; `tt/resident/kernel_size.py`: the switch's
  builds.
- `tt/resident/README.md`: the layout and the pipeline.

**Slab MoE (items c, d: prefill2):**
- `tt/slab/moe.py`, `moe_plan.py`, `moe_work.py`: 512 experts per chip, units without role runs in A, the CB plan.
- `tt/slab/kernels/moe_common.hpp`, `moe_read.hpp`, `moe_dispatch.hpp`, `moe_dispatch.cpp`, `moe_a_reader.cpp`, `moe_a_compute.cpp`,
  `moe_a_writer.cpp`, `moe_b_reader.cpp`, `moe_b_compute.cpp`, `moe_b_writer.cpp` (phase C unchanged).
- `tt/slab/moe_tap.py`, `tt/tools/slab_check.py`: the oracle on the new layout, no `moe_compute` reference.
- The demo patches (`tt/patches/`): the slab hook for every form (128 / 32-row chunks, tails, the MTP twins), `admit_slab_call` and the
  shape checks.
- `docs/tt/prefill-rp1-slab-moe.md`.

**Engine switch (item e):**
- `tt/engine/engine_main.py`: `--expert-layout {packed,column}`.
- `tt/engine/engine_resident.py`: `RESIDENT_EXPERT_LAYOUT` in `resident_env`, as the ring's.
- `tt/engine/engine_demo.py`: the demo's prefill gets the new tensors and the slab hook only.
- `tt/serve/make_run_config.py`: writes the switch, names the records `-cs`.

**Tests:**
- `tt/tests/test_fn_moe.py`, `test_kernel_size_program.py`, `test_engine_resident.py`, `test_make_run_config.py` (decode, switch);
- `tt/tests/test_slab_bf4_layout.py`, `test_slab_moe_plan.py`, `test_slab_moe_work.py`, `test_slab_dispatch.py`
  (+ `slab_dispatch_harness.cpp`), `test_slab_moe_device_contract.py`, `test_slab_rp1_fixes.py`, `test_slab_check.py`,
  `test_slab_dropin.py` (slab);
- `tt/tests/test_moe_slice_probe.py`: retired with the probe's switch.
