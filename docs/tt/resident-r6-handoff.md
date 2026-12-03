# R6 groundwork: the demo prefill's end state into the resident decode, on the device (2026-12-03)

Status: design only. Nothing is built, and no engine file was changed. Inputs read:
- **Demo:** `strata-deps/tt-metal-p1` at `d8f102d6c07`, in `models/demos/blackhole/qwen38_flash_next/`. The `demo:` paths below are relative to it.
- **Resident engine:** `tt/resident/qwen36_resident/` at tt-strata `d649e788`. The `res:` paths are relative to it.
- **Docs:** `docs/tt/resident-r2-hc.md` and `docs/tt/resident-r3-moe.md`.
- **Owner's repo:** `strata-data/external/qwen3.8-27b-p300x2`.

Hardware: T2, 4 Blackhole chips, 1x4 mesh, batch 1.

## 1. Summary

- **What must move.** Only the GDN recurrent state, plus small history rows, has to be copied:
  - 28.3 MB per chip of GDN state;
  - 0.55 MB of GDN conv history;
  - 46 KB of PLE history (72 KB as the resident ring writes it, with its zero padding);
  - a 12 KB token state written by the host.
- **What can stay.** The QSA caches can stay where the demo prefill wrote them, if R4 reads and writes them in place. R3 already does the same with the demo's experts. At a 32K allocated context the caches are 464 MB per chip, and 3.7 GB per chip at 262K.
- **Cost.** Estimated 1.5-3.5 ms per request with eager ops, and 0.5-1.5 ms with one small gather kernel. Nothing goes through the host.
- **It can replace the demo's own hand-off.** That eager finish measured 32-46 ms per request (`docs/tt/evidence/p1-prefill-levers-2026-12-03.json`, "handoff").
- **Decisions this needs from other stages:**
  - (a) R4 keeps the demo's QSA cache formats and KV-head placement, and works on them in place (§4.3).
  - (b) R2 fixes the PLE ring's index rule (§3, row 3). Decided 2026-12-03: slot = position mod 9, in the resident agent's layout.
  - (c) R7 does the same as R4 for the MTP layer's caches.

## 2. When it runs

1. The server prefills `suffix[:-1]` (`demo:tools/qwen38_chat_session.py:1496`). The last prompt token is not prefilled: the demo runs it as its first 1-row decode step (`chat_session.py:855-869`).
2. After the chunked prefill, P = len(prompt) − 1.
3. The R6 programs run next, on the same command queue (CQ0) behind the prefill's slab replays. Queue order makes a host sync unnecessary.
4. The resident's first step then runs the last prompt token at position P.

Two versions:
- **v1** runs after the demo's `finish_prefill` (`demo:ttnn/model.py:2805-2851`) and reads the demo's decode state. No demo change is needed.
- **v2** skips `finish_prefill` and reads the 32-row chunk state directly. It saves the 32-46 ms eager finish, at the cost of a one-line driver switch (a demo patch).

Outside the hand-off:
- **Prompts with fewer than 16 tokens.** The demo teacher-forces them through its decode. The resident should teacher-force them itself from a zero state.
- **Prefix reuse (the session's prompt snapshot) and image prompts** (rotary shift S ≠ 0) come later. v1 is text only, with S = 0.

## 3. What the resident decode needs, and where the demo keeps it

Per chip. Demo GDN layer L is resident GDN copy c = (number of GDN layers before L). A layer is GDN when L % 4 ≠ 3. One copy per layer (`res:model.py:16-18`).

| # | State | Demo source (after the prefill) | Demo format per chip | Resident target | Resident format per chip | Transform | Bytes per chip |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | GDN recurrent state x36 | `generic_state.layers[L].attention.recurrent`, already final after the chunk commits (`demo:ttnn/gdn.py:630-659`; `layer.py:1445-1451`) | [1,12,128,128] fp32 TILE, DRAM interleaved, 192 pages of 4 KB; value heads 12d..12d+11; page h·16 + kt·4 + vt, S[k][v] | `state_t` (`res:model.py:1356-1359`, `_state_host` 3365-3375) | fp32 tiles, interleaved, page ((c·12 + h)·users + slot)·16 + kt·4 + vt; keys are rows | none: the bytes are the same. Layer L's 192 pages go to pages c·192 .. c·192+191 (batch 1, slot 0). Page p is in bank p % 8 on both sides, so every page stays in its bank. | 28,311,552 |
| 2 | GDN conv history x36 (3 rows) | v2: chunk `history` rows 0..2 = tokens P−3..P−1 ([1,1,32,2560] bf16 TILE). v1: generic `conv` slots (P+1)%4, (P+2)%4, (P+3)%4 (`gdn.py:2434-2448`, `layer.py:1512-1515`) | bf16 TILE; row 0 of each slot tile is real; per-chip columns [q 4 heads \| k 4 \| v 12] (`tt/gdn.py:189-233`) | `hist_t` (`res:model.py:1335-1337`) | bf16 row-major, one 6,144 B row per (streamer, copy), 3 slots. The token of age a (0 = oldest) sits in slot (P + a) % 3 at ring step P (`res:kernels/streamer_common.hpp:285-292`, `_hist_host` 3276-3329) | take the 3 rows out of the tiles, put them in ring order for P % 3, then scatter the columns by `hist_index` (3252-3274). Same column order on both sides (`tt/resident/flashnext.py:58-80`). | 552,960 real (7,077,888 allocated) |
| 3 | PLE conv history (layer 1, 9 rows) | v2: chunk PLE `history` [1,9,4,640], oldest first (`demo:ttnn/ple.py:402-414`). v1: generic `conv[0..8]`, a shift register where slot 0 is t−9 (`ple.py:289-316`, `1209-1224`) | bf16 TILE, rows 0..3 = the 4 branches, columns = the chip's 640 | the PLE ring of R2 (`docs/tt/resident-r2-hc.md` §4.6: 9 slots, taps t−9, t−6, t−3, writes slot t; the slot of t−9 is read before t is written into it) | per chip [9 slots, 4 branches, 1024] bf16 row-major: elements 0..639 the chip's slice, 640..1023 zero (resident agent, 2026-12-03). The host builder `model.ple_host_tables(..., ring=)` takes its start as [9, 4, 2560], and `hc["ple_ring"]` holds that start | row i (token P−9+i) goes to slot (P+i) % 9; each chip's 640 columns are padded to 1024 with zeros (`r6_handoff.ple_ring_start`, `ple_ring_device_image`) | 73,728 written (46,080 real) |
| 4 | QSA K/V x12 (+1 MTP) | `packed_kv_cache` (`demo:ttnn/qsa.py:3508-3526`); rows < P are real | [1,1,C,512] bf16 ROW_MAJOR, a row is [V 256 \| K 256] with K normed and roped; KV head 0 on chips 0 and 1, head 1 on chips 2 and 3; 1 KB pages | proposed: read and written in place by R4 | the demo's format | none | 33,554,432 per layer at C = 32,768 |
| 5 | Indexer compressed keys x12 (+1) | `compressed_index_cache`; rows < P//4 are final; row P//4 is garbage until the ring rewrites it; the last 32 rows are zero | [1,1,C/4+32,128] bf16 TILE, the same on all chips | proposed: in place (R4) | the demo's format | none | 2,105,344 per layer |
| 6 | Open-block raw keys x12 (+1) | v1: `raw_key_ring` rows 0..P%4−1, rows 4..31 must stay zero. v2: the 32-row chunk's `kept_raw` and the exact 0/1 ring-select matmul (`qsa.py:6042-6084`, `1653-1664`) | [1,1,32,128] bf16 TILE, the same on all chips | proposed: R4 uses the demo's ring in place | the demo's format | v2: one matmul per layer, as `finish_prefill` does | 8,192 per layer |
| 7 | Position, rotary, first token | P and S device scalars (`demo:ttnn/contracts.py:485-568`); the last prompt token is on the host | uint32 scalars | the token state `tok_t` (`res:model.py:1470-1487`; `_token_state` ~3209-3250) | words 0 = ring step (P), 1 = position (P); x0 = the token's embedding (bf16); RoPE rows for P (`rope_compact`) | a host write: no read-back is needed, because the host knows P and the token | 12,352 |
| 8 | n-gram context (c0, c1) | host, returned by the prefill driver (`demo:tools/qwen38_prefill_driver.py:210-214`) | host | host: the first step's PLE row lookup | host | none | 0 |

Not copied:
- the demo's zero sources and constants;
- `kv_staging`, because R4 writes new rows directly (the demo's staging tile only re-holds cache rows, `qsa.py:6215-6240`);
- `token_row_io`, the sampler constants and the GDN `conv_phase`;
- the per-step transients baked into the demo's decode traces.

Hyper-connections and the MoE keep nothing between tokens (`demo:ttnn/model.py:1320-1340`; `res:model.py:2644-2646`). MTP (R7) needs only rows 4-6 for its own layer. In the demo its row is computed inside the step from that step's layer-47 residual (`demo:ttnn/mtp_v2.py:2860-2907`).

## 4. Copy plan

### 4.1 Programs (per request)

| Program | Kernel | Jobs and bytes per chip | Built when | Time per request (estimate) |
| --- | --- | --- | --- | --- |
| GDN state | `prefill/kernels/handoff.cpp` kind 0, chip-local, via `page_jobs` / `_page_copy` on 8 cores (`res:model.py:836-867`, `2847-2892`); no edit | 36 jobs of 192 pages x 4 KB = 28.3 MB (6,912 pages) | the job table once at start: the addresses never change | 0.2-1 ms. Reading and writing 28.3 MB takes about 0.12 ms at ~480 GB/s, the DRAM rate if each of the 8 banks gives the ~60 GB/s that plan R0 checks for. `handoff.cpp` has no measured GB/s. |
| Conv history | eager ttnn ops: per layer, slice rows 0..2, untilize, and a 3-row permutation for P % 3, then one concat into a compact [36·3·80, 32] bf16 row-major tensor; then `prefill/kernels/hist_scatter.cpp` (`res:hist_scatter.cpp:4-23`), no edit | 553 KB | per request; the 3 permutations can be built at start | 1-2 ms (about 110 eager ops). Later: one new gather kernel (a new file) reading the face rows straight into the compact pages, about 0.1 ms. |
| PLE history | eager ttnn ops (untilize, pad 640 → 1024 with zeros, rotate the 9 slots by P % 9) into the R2 ring, or one gather kernel | 72 KB | per request | 0.1-0.3 ms |
| QSA open block (v2 only) | the demo's ring-select matmul (`qsa.py:6073-6084`) | 13 x 8 KB | per request (the select depends on P % 32 and P % 4) | 0.2-0.4 ms |
| Token state | host write (`_token_state`) | 12 KB | per request | < 0.1 ms |

- **Total:** about 1.5-3.5 ms with eager ops, about 0.5-1.5 ms with the gather kernel. For scale, 1K is 0.634 s at the stop line.
- **Runtime args:** every program keeps a fixed runtime-arg count per core. `generic_op`'s program cache hashes the number of cores with args, not each core's arg count (`res:common.py:189-196`). So per-request values such as the P % 3 rotation go into the DRAM job table or are picked from prebuilt variants.

### 4.2 Why not through the host

- **Host round trip:** the GDN state alone is 113 MB over 4 chips. At 7.2 GB/s per chip host reads (`docs/tt/host-t2.md:32`) that is about 4 ms per chip each way. The QSA caches at 32K would add about 65 ms per chip each way.
- **The owner's prefill:** it moves the GDN state and KV with `handoff.cpp` (`res:prefill/pp_prefill.py:1892-1982`, `2064-2094`). It sends only the conv history through the host (`pp_prefill.py:2257-2383`). Rows 2-3 replace that last host step.

### 4.3 QSA in place (recommended) versus a copy into the 27B layout

- **The resident KV today is not the demo's.**
  - The resident keeps K and V as bf8 position tiles (8,704 B per 32 positions, bank-contiguous, `res:model.py:1414-1461`).
  - It asserts one KV head per chip (`res:model.py:429`). Flash-Next has 2 KV heads, which the demo pairs over chips 0/1 and 2/3 (`demo:config.py:265-269`).
- **Why in place:**
  - No copy and no second cache.
  - Row-major rows suit the sparse gather: each step reads 512 blocks of 4 rows, and a 32-row tile would read 8x the bytes for 4 useful rows.
  - bf16 keeps the demo's numerics.
  - Read cost per step: 2,048 selected rows x 1 KB x 12 layers = 25.2 MB per chip, about 0.06 ms at 400 GB/s (about 0.03 ms in bf8).
- **R4 must then follow the demo's rules:**
  - K normed and roped (rotate-half on the first 64 dims, at rotary row r − S); V raw; [V|K] order.
  - The compressed row P//4 is written every step, the blocks ≥ (P+1)//4 are masked, and ring rows 4..31 stay zero (`qsa.py:4540-4590`, `4666-4733`, `4929-4995`).
- **The copy alternative:**
  - Per layer, tilize and typecast the first P rows of [V|K] to bf8 K and V tiles, then `handoff.cpp` kind-1 jobs into banks t % 8.
  - At 32K: about 13 x 33.5 MB read + 13 x 17.8 MB written per chip, an estimated 5-15 ms.
  - At 262K, 8x that: 40-120 ms. It also keeps both caches alive (+1.85 GB per chip in bf8 at 262K), next to 17 GB of experts.

## 5. Risks

1. **One process, one mesh.** `generic_op` takes the demo's tensors as sources, so both models must share the same `MeshDevice`.
   - The resident's persistent L1 buffers (`res:model.py:1108` `l1(...)`, guarded by `TraceL1Guard` at 3690) must not overlap the circular buffers baked into the demo's slab traces. This needs a fixed build order and a check at start.
   - The demo should stop capturing its own decode traces, to save DRAM and start time.
2. **Fixed addresses.** Both engines bake buffer addresses into their traces. The hand-off writes in place and only between programs. Nothing may be reallocated after either capture.
3. **Ring conventions.**
   - The GDN ring has 4 slots at phase P % 4 in the demo and 3 slots at (P + age) % 3 in the resident.
   - The PLE is a shift register in the demo and a ring of 9 in the resident (slot = position mod 9, decided).
   - An off-by-one here is silent: the model still runs, but worse. The CPU checks C2-C4 catch it.
4. **State orientation and head order.** Both sides use S[k][v], value heads 12c..12c+11 per chip, and [q|k|v] conv columns. This is read from the code (`demo:gdn.py:1933-1973`, `res:model.py:627-629`, `flashnext.py:58-80`) but not tested; C1 and C3 test it.
5. **Garbage rows.** K/V rows ≥ P and compressed rows ≥ P//4 hold padding from the tail chunk or the padded slab.
   - The demo never gathers them, or masks them by adding −3.39e38. That only works if they are finite: NaN plus the mask is still NaN.
   - Nothing checks that the padded slab's rows are finite. R4's mask must match the demo's.
6. **No way back.** After the hand-off the demo's decode state is stale (conv slots, staging, ring). A fallback to the demo decode inside a request needs the reverse copy. The session's prompt snapshot (`chat_session.py:1345-1353`) is demo-side; prefix reuse needs its own design.
7. **Unmeasured costs.** `handoff.cpp`'s GB/s and the cost of the eager reorder ops are estimates. The owner's only measured state copy is "~20-40 ms" for a prefix-cache boundary (owner `README.md:360`), a different and larger copy.
8. **Context length.** At 262K the demo's QSA caches are 3.7 GB per chip. They fit only if they are not duplicated (§4.3). The demo must allocate them at the full context, and C must be a multiple of 128 (`qsa.py:108-110`).

## 6. CPU checks to write first

New files only: `tt/resident/r6_handoff.py` (mappings and job tables, no device) and `tt/tests/test_r6_handoff.py`. They need `TT_VISIBLE_DEVICES=` and the demo's python.

- **C1. GDN pages.**
  - Fill tagged fp32 states [36 layers, 4 chips, 12 heads, 128, 128] (value = a code of layer, head, k, v).
  - Build the demo's page image per layer (tile order) and apply the kind-0 job table byte for byte on the CPU.
  - Compare with `ResidentModel._state_host` of the same states. Must be exact; checks bank and page parity too.
- **C2. Conv history.**
  - Fill tagged history rows (layer, chip, age, column) and build the compact pages for P % 3 = 0, 1, 2.
  - Apply a CPU mirror of `hist_scatter.cpp` (its comment gives the placement) with `hist_index`.
  - Compare with `_hist_host` for a `State` at position P. Must be exact.
- **C3. One real step (semantics).**
  - With the demo's CPU oracle (`demo:tt/gdn.py`), prefill 40 tokens chunked and decode token 41.
  - Map the state at P = 40 with C1 and C2 into a resident `State`, then run `torch_step` (R1 weights from the pack, two GDN layers plus the zero attention layer).
  - The layer outputs must reach PCC ≥ 0.999 against the oracle, the R1 gate.
- **C4. PLE ring.** The resident layout (start [9, 4, 2560] in slot order; per chip [9, 4, 1024] with zeros past 640) and its taps
  against the demo's shift register and its dilated conv. Written against the layout the resident agent gave; to be tied to
  `model.ple_host_tables(..., ring=)` once it is in the tree.
- **C5. Token state.**
  - `_token_state(x0, P)` words 0 and 1 must equal P.
  - The resident RoPE rows for P (`rope_compact`, theta 1e7, 64 dims) must equal the demo's rotary rows at P with S = 0, for P = 0, 1,000, 32,767 and 262,143.
- **C6. QSA format contract.** A test that pins the demo's cache rules R4 relies on:
  - C a multiple of 128; [V|K] order; pair-grouped placement;
  - C/4 + 32 compressed rows with the last 32 zero; ring rows 4..31 zero;
  - which rows are real after a prefill of P = 32k + r for r = 0, 1, 3, 4, 31.
  - A demo update that changes any of these fails here first.
- **C7. Size and time model.** Job counts and bytes per chip for P = 1K, 4K, 32K and 262K, in place versus copied QSA, printed as the table of §4.1.
  - Its first device run, D1 later, times `handoff.cpp` on the 28.3 MB GDN job, under the thermal log.

## 7. Open questions for the stage owners

- **R4:** keep the demo's QSA formats in place (§4.3)? Pair-grouped KV heads mean `Dims` must allow 2 KV heads over 4 chips.
- **R2:** decided: slot = position mod 9, the slot of t−9 read before t is written; per chip [9, 4, 1024] with zeros past 640.
- **R6 v1 or v2:** v2 saves 32-46 ms per request but needs a driver switch in the demo patch set.
- **Layer 0:** the plan keeps two launches (A, then B from layer 1) around the host's PLE row. Both are resident, so all 36 GDN states move.

## 8. Engine integration plan (2026-12-03; demo side settled, no code yet)

Inputs that are in place: version 2 of the hand-off (`QWEN38_PREFILL_HANDOFF=external`, `prefill_external`), a smaller worker
L1 (`QWEN38_WORKER_L1_SIZE`), both in tt/patches/p1-prefill-levers, and the CPU mapping (`tt/resident/r6_handoff.py`).

### 8.1 Switches and one mesh
- **Option:** an engine option `--decode resident` (plan R6). It sets:
  - `QWEN38_PREFILL_HANDOFF=external`;
  - `RESIDENT_MODEL=flashnext`;
  - `RESIDENT_KCB_EXTRA_KB=N` together with `QWEN38_WORKER_L1_SIZE` = `BH_WORKER_L1 - N * 1024`. This is one value. The
    resident checks the allocator base against it (`res:tests/e0_bringup.py:44-52`, `res:common.py:86-90`).
  - MTP off until R7: the demo chain without its MTP extensions.
- **One mesh,** opened by the demo's `open_partition_b_mesh`: route order reshaped to 1x4, FABRIC_1D with no tensix cores for
  the fabric (`demo:ttnn/contracts.py:26-29`), l1_small 24,576. The resident takes this mesh and does not open its own.
  Its core and line order must come from the mesh coordinates, not from device enumeration.

### 8.2 Build order (`tt/engine/engine_demo.py` open, around 189-240)
1. Open the mesh with the smaller worker L1.
2. `construct_chain(..., warm_hook=build_resident)`. This builds the demo target, allocates the generic, chunk and slab states,
   and runs the demo's warm passes. It then calls `warm_hook(chain)` before any demo capture (`demo:tools/qwen38_chat_session.py:2773-2775`).
3. **In the hook:** build the `ResidentModel` from the demo views of §8.3. It allocates its DRAM state (`state_t`, `hist_t`, the
   PLE ring, the token state) and its persistent L1 tensors, and warms (compiles) its programs. Nothing is captured yet.
4. `construct_chain` goes on to the demo's captures (chunk, slab and seed traces). Their circular buffers are placed around the
   resident's L1 tensors, which are now final (the trace warning at `res:model.py:251-258`).
5. After `construct_chain` returns: capture the resident's decode trace, reset both, then the start-up replay through the
   resident path (G5 records unchanged).

**Rule:** no persistent L1 allocation by either engine after step 3. The demo's decode traces are still captured in v1
(they are unused); skipping them is §8.6.

### 8.3 What the engine hands the resident (a `DemoStateView` built in tt-strata from the chain; no demo change)

| Item | Demo object | Resident use |
| --- | --- | --- |
| QSA caches x12 (+1 MTP, R7) | `chain.state.layers[L].attention.{packed_kv_cache, compressed_index_cache, raw_key_ring}`, L % 4 == 3 (`demo:ttnn/qsa.py:3617-3641`) | R4 reads and writes them in place; their addresses go into its runtime args at build |
| GDN recurrent x36 | `chain.state.layers[L].attention.recurrent` (`demo:ttnn/gdn.py:630-659`) | the sources of the hand-off page copies. The job table (`r6_handoff.gdn_state_copies`, `res:page_jobs`) is built once at start |
| GDN conv history x36 | `chain.chunk_state.layers[L].attention.history`, rows 0..2 | the per-request compact rows + `hist_scatter` |
| PLE history | `chain.chunk_state.layers[1].ple` history rows (`demo:ttnn/ple.py:402-414`) | the per-request ring start (`r6_handoff.ple_ring_start`) |
| Open-block raw keys | the 32-row chunk state's `kept_raw` | R4's open block (or the demo's ring-select matmul) |
| Routed experts | the demo MoE layers' packed w0w1 / w2 bf4 tensors (`demo:ttnn/moe.py:887-891`) | `moe["w01"]`, `moe["w2"]` (`res:model.py:1158`), as R3 does |
| Position, first token | none: P from `prefill_external`; the last prompt token from the request | the host writes the token state (P, `x0` = its embedding, RoPE rows at P from the demo's table) |
| n-gram context | `session.ple_context` (host) | the first step's host PLE row |

- **Addresses stay fixed:** the demo allocates these once per process and never reallocates them.
- **A contract test should pin the attribute paths:** a tt-strata CPU test like C6.

### 8.4 Per request
1. `session.prefill_external(tokens)` gives P and the context. It returns None under 16 tokens; the resident then
   teacher-forces the prompt from a zero state.
2. The R6 programs, queued on CQ0 after the driver's drain:
   - the GDN page copies (cached table);
   - conv compact + `hist_scatter`;
   - the PLE ring rows;
   - the token-state write.
3. The resident decode loop with its own sampling; tokens are streamed as today.
4. Next request: the session resets (`prefill_external` always resets), and the resident resets.
   Prefix reuse and snapshots are off in this mode.

### 8.5 `engine_demo.py` changes
- Option and environment (§8.1). The chain options drop MTP.
- `open`: the warm hook (§8.2), then the resident capture.
- The request path:
  - `session.complete` becomes prefill_external + the hand-off + the resident loop;
  - a new class in a new file (`tt/engine/engine_resident.py` or `tt/resident/r6_engine.py`).
- `/health` reports decode=resident, the worker L1, and buckets on or off.
- Close the resident before the demo chain, then the mesh (the current close order).

### 8.6 Still open on the demo side
- **Skip the demo's decode and MTP trace captures in this mode** (a chain option, a new demo patch). It saves start time and DRAM. v1 works without it.
- **Trace region:** the demo opens with `trace_region_size=0`, while the resident's bring-up used 128 MiB. Check that the
  resident's capture works with 0. If not, add `QWEN38_TRACE_REGION_SIZE` the same way as the worker L1 switch.
- **RoPE:** the resident's Q and new K must use the demo's per-position fp32 table (the strict xfail in `tt/tests/test_r6_handoff.py`).
- **L1:** the worker L1 check (base, -24, -32 KB) bounds the reduction. The resident's own persistent L1 comes on top of it
  (the -96 / -160 KB runs).

### 8.7 First device checks, in order
1. **Open and build in this order with the L1 reduction.** The demo's start-up replay still passes, with the resident built
   but not used.
2. **The hand-off on its own:** prefill_external at P, the R6 programs, then the resident's images (`state_t`, `hist_t`, the
   PLE ring) read back and compared with `r6_handoff` applied to the demo tensors read back. Must be exact.
3. **One resident decode step after the hand-off against the demo's own step at P** (logits PCC, top-1). Then 256-token
   greedy agreement against the demo decode, and G5 / G7.

### 8.8 Prefix reuse (multi-turn) with the resident decode
**Why it matters.** Strata's server reuses the committed prefix across turns through the protocol's repeat path
(engine_smoke "repeat": `RESUME n`, `DONE reused = n`), and G8 includes it. "Reuse off" would mean a full re-prefill every turn,
for example about 3-4 s for an 8K conversation instead of only its new tokens.

**What must be valid at the reuse boundary B** (the committed position the next prompt extends from):
- **QSA rows below B** (KV, compressed keys, the open block's raw keys): valid already. The resident writes the demo's caches
  in place (§4.3), and a demo chunk starting at a 32-aligned position reads only rows below it (chunks use neither the
  staging tile nor the ring).
- **GDN fp32 states, GDN conv history, PLE history:** after decode they are in the resident's layout (`state_t`, `hist_t`, the PLE
  ring). The demo's prefill seeds its chunk carry from the demo's generic state (`demo:ttnn/layer.py:1292-1317`): the
  recurrent state in place, conv ring slots 1..3 at phase 0, PLE slots 0..8. So these must be back in the demo's layout at B.
- **Host:**
  - the committed tokens (prompt + generated; the engine tracks them, since the session's `committed` is stale in this mode);
  - the n-gram context after B;
  - the demo position scalar = B.
- **B must be 32-aligned:** demo chunks start at P % 32 == 0. The resident teacher-forces the next prompt's first tokens from
  the end of the last turn up to the next multiple of 32 (at most 31 steps), then hands the state back.

**Options:**
- **(a) Reverse hand-off at B,** done lazily: only when the next request extends the prefix.
  - **GDN:** the same 36 page-copy jobs in reverse (resident pages c·192 .. c·192+191 to the demo's pages 0..191), bank-local,
    28.3 MB per chip: about 0.2-1 ms (DRAM bound 0.12 ms).
  - **Conv:** gather the resident's `hist_t` by `hist_index` into demo slots 1..3. The ring slot of age a at B is
    (B + a) % 3. The demo slots are row 0 of each TILE slot, at phase 0 because B % 32 == 0.
    - Size: 553 KB per chip; about 0.1 ms with a small kernel, or 1-2 ms with eager ops.
    - Kernel needed: `hist_scatter.cpp`'s gather form handles only one target row in rows mode (`res:prefill/kernels/hist_scatter.cpp:16-19`),
      so batch 1 needs a new small gather kernel.
  - **PLE:** ring slot (B − 9 + i) % 9 to demo slot i (TILE [1,1,4,640]): 46 KB per chip, about 0.2-0.5 ms with eager ops.
  - **Host writes:** `conv_phase` = 0, the position scalar = B, the session's committed tokens and n-gram context.
  - **Cost per extending request:** about 1-4 ms on the device. Add the alignment steps (about 16 on average; about 0.1 s at
    6 ms per resident step) and the forward hand-off after the new prefill (§4.1). It does not grow with the answer length.
- **(b) The demo reads the resident's layout.** The GDN state is page-identical on both sides (§3, row 1), so the clean form is
  shared buffers:
  - the resident's GDN reader takes per-layer base addresses (36 runtime args per head core) and uses the demo's 36 recurrent
    tensors in place;
  - this removes the GDN copy in both directions and 28 MB of DRAM per chip;
  - conv and PLE still need their small copies both ways.
  - **Cost:** a resident kernel change (an address table in the GDN reader), plus (a)'s conv and PLE gathers. It saves only
    about 0.2-1 ms per hand-off each way. Worth it if the resident's GDN reader changes anyway.
- **(c) Re-prefill only the generated tail.**
  - Keep the demo's state at the prompt end P. That needs the demo's own hand-off at P (version 1, not 2): +32-46 ms eager, or
    a few ms traced (e2).
  - The next turn prefills [the last prompt token + the generated tokens + the new tokens] from P.
  - The QSA rows the resident wrote for the generated tokens are written again by the prefill (same tokens; prefill and
    decode forms agree within tolerance, not bitwise).
  - **Cost per turn:** the tail's prefill (about 0.1 s per 256 generated tokens, 0.5-1 s for 2,000), plus the alignment of P
    through the demo's forced steps, which need the demo's decode traces (resident mode would otherwise skip them). Simple,
    but it grows with the answer length.

**Recommendation: (a), lazily at the start of an extending request.** It costs a few ms plus the alignment steps whatever the
answer length, and the demo prefill stays unchanged (it seeds from its generic state as today). It needs:
- a batch-1 `hist_t` gather: a new kernel file in tt/resident, or the resident agent extends `hist_scatter`'s gather;
- a session entry `prefill_external(tokens, extend_from=B)`: a demo patch with no reset, starting at B, with the caller doing
  the alignment;
- the engine's committed-token bookkeeping for `RESUME` / `DONE reused`.

**Snapshot reuse** (a regenerated answer to the same prompt): the resident keeps its own prompt-end snapshot (`snapshot_slot` /
`restore_slot`, `res:model.py:2978-3100`), and the QSA rows below P stay valid. Restore, plus (a) when a prefill follows.

**Check:** G8's repeat path (engine_smoke "repeat") with reuse on against a full re-prefill. The streams must agree within the
decode's tie and ulp tolerance, and the reused count must be reported.

### 8.9 Engine side as built (2026-12-03; device runs pending the resident's class)
- **Options:** `strata-tt-engine --decode resident [--resident-kcb-kb N]` (default N = 48). `engine_main.demo_environment` sets the four variables of §8.1
  from N before ttnn is imported (`engine_resident.resident_env`: N = 48 gives worker L1 1,411,136), plus the resident's build switches of every
  R4/R5 device run: `RESIDENT_QSA_INPLACE=1` (its QSA layers use the demo's caches in place; `r6_engine.build` refuses without it),
  `RESIDENT_SIZE_OS=0` (-O3) and `RESIDENT_QSA_DEBUG=0` (no debug buffers). A run-config or shell value that differs is refused.
  `--mtp`, `--score` and the fake backend are refused with it. `make_run_config.py --decode resident` writes it with MTP off; it needs the patched tree.
  `--decode resident-idle` (bring-up, check 1 of §8.7): the same switches, and the resident is built in the hook and captured. But the replay
  (gate `require`, the demo's own records) and every request run on the demo's decode, so the demo is shown unchanged with the resident beside it.
- **Files:**
  - `tt/engine/engine_resident.py`: the switches, `DemoStateView.from_chain` (the §8.3 table plus the demo's host PLE lookup
    `built_target.model.layers[1].ple.resident_lookup.lookup_token` and the RoPE rows), and `ResidentFlow` (one request).
  - `tt/engine/engine_demo.py`: `construct_with_resident` (the build in the warm hook, the capture after `construct_chain`),
    `replay_through_resident`, the resident path in `generate`, and the close order (resident, chain, mesh).
  - `tt/tools/r6_check.py`: device checks 1 (with `--decode resident-idle`), 2 (`--handoff`: the resident's `read_images()` against its
    `expected_images(demo, P)` on the demo's state read back, bit for bit, before any resident step) and 3.
- **The resident's calls:** `build(view, log)` in the hook, `capture()`, `start(P, token, ple_context, sampling, from_demo)`,
  `step(force=None) -> token`, `stop()`, `reset()`, `close()`, `info`. The entry is `STRATA_RESIDENT_ENTRY`, `module:Class` under tt/resident.
- **Program cache:** the demo refuses program-cache misses from the end of the warm hook until `chain.close`
  (`demo:tools/qwen38_chat_session.py:3145`). So `build` must run every program the resident ever runs, the hand-off copies included.
- **Per request:** `require_budget` (a refused request touches nothing), then `prefill_external`, then `start(P, last prompt token,
  context, from_demo=True)`, then `step()` until a stop token, max_new or STOP, then `stop()` and `reset()`.
  - A prompt shorter than 17 tokens: `start(0, ids[0], from_demo=False)`, then `step(force=t)` over the prompt.
  - A STOP during the prefill: the resident is never started.
  - Any failure after the device was touched is fatal, and the close is uncertain.
- **Sampling:** greedy, or (temperature, top_k, top_p, seed) on the resident's sampler when its class sets `samples = True`. The v1 resident
  is greedy only (r3-moe, 2026-12-03), so every sampled request goes to the demo's decode until then.
  - min_p 0 and the neutral penalties (repeat 1.0, frequency and presence 0) count as absent.
  - A request with any other min_p or penalty runs on the demo's own decode after a session reset. Its traces are still captured; §8.6 would remove them.
  - Every such request adds 1 to `resident_fallbacks`, logged with the request. The count is in the engine log, not on the server's pages:
    the server keeps only the INFO pairs that come before READY (`serve/server.py:1238-1241`) and skips later INFO lines (`:3094`).
- **Start-up replay (G5):** it runs through the resident path. The gate defaults to `report`, because the resident's greedy tokens are
  not the demo's bit for bit.
  - The resident path's records are made like a pack's: `tt/tools/pack_records.py device --repeat 2 -- --decode resident ...` streams through
    the resident path twice in one process (any difference: no records), then `items`, Ref A', `check` (the 0.25-nat near-tie rule; it must
    pass) and `write` (queue script: `records-resident.sh device`, then `cpu`).
  - With `--replay-records` set to those records and `--replay-gate require`, the start-up checks determinism and quality.
  - **The records belong to one resident build** (lead, 2026-12-03). The build is the KCB / worker-L1 N, the compile flags (O3 or Os per part),
    the persistent L1 arena layout and the kernels. N also sizes the weight ring, and so the read blocking and the accumulation order.
    - Any change to these is made together with new records (`--repeat 2`, Ref A' `check`, `write`).
    - Otherwise every start replays records of the old build against the new one, and `require` stops at the first token that differs.
    - The serving default and the records are at N = 32 (`pack-q2_0-resident-greedy-records.jsonl`, made by queue73).
- **INFO (/health):** `decode=resident`, `kcb_extra_kb`, `worker_l1`, `qsa_buckets`, `prefix_reuse=off`, and the resident's own pairs as `resident_*`.
  DONE keeps its nine fields, with drafts 0 0 and reused 0. `plan()` returns 0, so there is no RESUME.
- **Tests:**
  - `tt/tests/test_engine_resident.py`: fakes; the flow, the build and close order, the replay, INFO, the options, and the protocol layer end to end.
  - `tt/tests/test_engine_resident_e2e.py`: the protocol, the backend and the real `DeviceRuntime.open` over fake demo modules and a fake resident
    class loaded by its entry, for `resident` and `resident-idle`, plus r6_check's hand-off check. It found that the engine's session subclass
    dropped `prefill_external`'s `handoff` keyword (every resident request would have died with a TypeError); fixed, and pinned in the contract test.
  - `tt/tests/test_r6_demo_contract.py`: the demo's state fields and paths, the hook before the miss guard and before every capture, and the
    `prefill_external` contract. It needs the demo's python and the patched tree, and skips elsewhere.
