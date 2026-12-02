# R3 spike: routed MoE in the resident engine, reading the demo's BF4 experts in place

## Implementation status (2026-12-02)

Built in `tt/resident/` (commits e94a9452, 8685e49b, cuts 1-4, 583201d0). Enabled by `ResidentModel(moe=...)` with
`RESIDENT_MODEL=flashnext`. Without `moe`, the 27B and R1 paths are unchanged: R1 step 5 PCC 0.999927 / rel 0.01209, 27B worst rel
0.0554 / PCC 0.99852, identical after every cut.

What was built:
- **Slice 1 (named arg `moe`).** Routed experts read in place from the demo's BF4 tensors. One MoE core per bank (j0) streams its ring
  role's blocks (`K/streamer_reader.cpp` MoeStream). Compute: custom_mm W0/W1, silu·u·w on the SFPU, ring activation exchange, W2
  (`K/streamer_compute.cpp` moe_w01, moe_w2).
- **Slice 2 (`moe_shared`).** Shared expert in bf8, unpadded TP/4 on j1 of roles 0-4; its down block finalizes each MoE core's W2.
- **Slice 3 (`moe_router`).** Router on device, split over the chips. Per chip: 4 column tiles × 4 K quarters on j2/j3, and one K
  quarter of the gate on j1 of role 5. Owners add partner rows in fp32 on the SFPU and keep a top-10 by packed key. The hub merges 4
  lists, exchanges entries over the fabric, merges again, and sends a two-phase record (ids, then weights and gate) by linked
  multicast (`K/mlp_hub.cpp` route_phase).
- **Cuts 1-5.** Local list building; compute marks after `tensix_sync` (PACK stamps were issue times); one division for the
  weights; linked multicast instead of a barrier (tt-1xx/blackhole/noc/noc.h:23-28); TP router; two-phase record; bank priority
  (j1-j3 hold their prefetch while j0 streams the routed experts).
- **Specification and checks.** `fn_moe.py` is the spec with bit-level mirrors (route, emulate_routing, hub_tp_record), 15 tests in
  `tt/tests/test_fn_moe.py`. Device checks: `r3_check.py` (upload, fixed, router, timing + `routing_breakdown`), `r3_probe.py`,
  `r3_probe2.py`.

Switches (env → named arg, default): `RESIDENT_ROUTER_FIDELITY` → `router_fidelity` (HiFi2), `RESIDENT_MOE_BANK_PRIORITY` →
`moe_bank_priority` (1), `RESIDENT_MOE_INFLIGHT` → `moe_inflight` (4, no measurable effect); `kRouteLinked` constant in `mlp_hub.cpp`.

Measured on T2 (4 chips; 48-layer skeleton with random mixers; pack layer 24's MoE, Q2_0; traced decode step):

| R1, no MoE | fixed records | slice 3 | cut 1 | cut 2 | cut 3 | cut 4 | cut 5 |
|---|---|---|---|---|---|---|---|
| 3.510 ms | 4.968 ms | 6.035 | 5.896 | 5.894 | 5.791 | 5.778 | **5.410** |

- **Routing** (cut 4, medians in µs after the MoE half's x multicast): router matmul end 1.64; column lists at the hub 4.15 (last
  4.53); entry sent 5.84; other chips' entries merged 8.15; record seen by MoE cores 8.85 (cut 5: 8.56); weights seen 10.65.
- **Experts.** With bank priority, a MoE core has all its expert blocks 27.8 µs after the record: about 4.33 × 345 KB at about
  53 GB/s, the bank rate. Without bank priority: 31.5 µs, step 5.715 ms.
- **Not measured.** Timing runs use zero-filled experts (same byte counts as real experts).

Precision:
- **custom_mm** truncates weights to 5 significand bits on Blackhole (probe 1: rel 0.0026 vs the LoFi emulation for bf4, bf8 and
  bf16 weights) and adds about 0.15% of its own (probe 2: 0.00157, vs 6.7e-5 for a LoFi matmul_tiles).
- **Router needs fp32 logits.** Top-10 set agreement with Ref A' on 3,584 real rows from 7 layers (`r3_check router-real`): exact
  fp32 99.27%, HiFi2 (h at 7 bits) 98.74%, bf8 weights 93.9%, custom_mm LoFi 92.6%, exact with bf16 logits 87.9%. On device,
  HiFi2 and HiFi4 give the same ids (14/16) and PCC.
- **Shared expert must be bf8.** Rel error of the MoE output: 0.0083 with bf8, 0.131 with bf4.
- **Device vs exact torch_step** (4 layers, real router): rel 2.1-3.2%, PCC ≥ 0.99953. Most is the mixers' LoFi bf8 projections (a
  LoFi torch_step accounts for all but about 1%); the MoE path alone (`--zero-mixers`) is 0.55%. The 2/16 record mismatches per step
  are near-ties (10th-to-11th logit gap below the logit noise).

Left:
- **HiFi2 projections** (`proj_fidelity`, in progress): probe 2 measured rel 1.34% → 0.28% per bf8 projection.
- **custom_mm's extra error on the experts.** matmul_block ct=4 at LoFi reads the demo's [10K × 4] blocks unchanged, at 23 ticks per
  tile vs 12-14 for custom_mm.
- **Gap to fixed records (0.44 ms).** Experts cannot be prefetched before the record; an expert ring would let j0 prefetch its
  next-layer weights during routing (5.7). Remaining routing pieces: fabric exchange (about 2.3 µs), the hub's phases on its BRISC,
  the owner list (about 1.1 µs).
- **Not covered yet.** The MTP layer's MoE; single-chip T1 (the TP router assumes 4 chips × 128 experts).

---

Read-only spike, 2026-12-02. No device runs, no repo edits. One CPU-only check was run: the demo's packer
(`moe_compute_utils.py`) was loaded under a stub `ttnn` module (just `TILE_SIZE = 32`) and fed tagged tensors, to confirm
the tile maps in section 1 (script and output in the appendix). Numbers marked *estimate* are not measured.

Path abbreviations:
- `TM` = `strata-deps/tt-metal`
- `DEMO` = `TM/models/demos/blackhole/qwen38_flash_next`
- `MC` = `TM/ttnn/cpp/ttnn/operations/experimental/ccl/moe_compute`
- `MCU` = `TM/ttnn/ttnn/_experimental/moe_compute_utils.py` (imported as `ttnn.experimental.moe_compute_utils`, bf4.py:49-61)
- `RES` = `tt/resident/qwen36_resident`
- `K/` = `RES/kernels/`

---

## 0. Short answers

1. **Layout.** Each layer has two tensors per chip. W0/W1 has shape (8, 1, 128, 10, 320, 128) and W2 has shape (8, 1, 128, 5, 320, 128).
   Both are bfloat4_b, TILE layout, **HEIGHT_SHARDED in DRAM**, one shard per bank, and a 576 B page per tile. Shard i sits in
   bank `ring_order[i]`, which on this host is `[4, 0, 2, 6, 7, 3, 5, 1]` (from the cache manifest).
   - In every bank, one expert's W0/W1 piece is **one contiguous 230,400 B run** (10 blocks of 40 tiles), and its W2 slice is
     **one contiguous 115,200 B run** (5 blocks).
   - Byte offsets within the bank: W0/W1 = `addr_w01[layer] + e*230400 + blk*23040 + tile*576`, and W2 =
     `addr_w2[layer] + e*115200 + blk*23040 + tile*576`. Here `e` is the local expert index (0..127) and the bank is
     `shard_to_bank[ring_pos]`.
   - The base address is the tensor's `buffer_address()`, and both the demo and the engine pass it as a runtime arg.
2. **What moe_compute does per ring core r.**
   - It computes x·W0 and x·W1 for its own 3 or 2 of the 20 intermediate tiles, with fp32 accumulation, then applies
     silu(g)·u on the packer SFPU.
   - A ring all-to-all passes those tiles around the 8 cores. Core r then computes hidden output tiles [10r, 10r+10) as
     intermediate(20 tiles, in a rotated order) · W2 slice.
   - moe_compute does not apply router scores. `moe_post` applies them later (Σ score·row over the experts this chip owns,
     plus shared·sigmoid), and then the line all-reduce runs.
3. **The engine's MLP path today.**
   - Each of 32 streamers per chip (4 per bank) holds a replica of x and computes rmsnorm itself. It streams its own
     gate|up columns and down columns from its own bank through a roughly 1 MB L1 ring.
   - The silu·u slices are all-gathered between streamers. Each streamer writes its 3 output tiles into the hub's slot. The
     hub all-reduces over fabric, sums, and multicasts x.
   - DRAM addresses are **computed at runtime**: runtime-arg base + (copy × stride) + offsets. A data-dependent address read
     from L1 is possible, and the reader already does this for the conv history ring step.
4. **Feasibility: yes.**
   - The streamers can read the demo's buffers in place, each from **its own bank only**. bfp4_b is already streamed by the
     engine's gate/up entry.
   - The demo's block tile order is exactly the row-major [K][ct] walk that `custom_mm_block` does with ct_dim = 4 (or 2), so
     no repacking is needed.
   - DEST and L1 have room.
   - Real risks:
     - **Kernel code size.** The streamer kernels are already at the kernel-config-buffer limit.
     - **Router numerics.** custom_mm is LoFi-only, while the demo router is bf16 at HiFi4.
     - **Per-core custom_mm rate.** It needs to be measured.
     - **Data-dependent reads stall the FIFO weight ring** unless experts get their own ring.
5. **Design.**
   - **Router:** on device, replicated bf16 at first. Each top-10 is picked with sampling.hpp-style lists merged on the hub,
     and the hub multicasts the routing record.
   - **Routed experts:** each chip runs its own experts. Each bank's 4 streamers process that bank's shard of every selected
     expert (15 blocks per expert, split 4/4/4/3 with K-quarter partials). An owner streamer per role merges the partials,
     applies silu·u·w_e, and broadcasts the activation.
   - **Down projection:** 3 W2 streamers per bank accumulate all experts in DEST and write the demo's hidden tiles 10r..10r+9
     straight into the hub slot. The 4th streamer writes the 2 pad tiles as zeros.
   - **Shared expert:** TP/4 without padding, run during the router bubble, with its scalar gate as an extra column.
   - **Cost:** about 2.76 MB of DRAM per expert per chip, which is 5.76 µs at 480 GB/s. Expected worst-chip load per layer is
     4.18 experts, so routed experts take about 24.1 µs per layer, or **1.16 ms per token** when synchronised layer by layer.
     That drops to about 0.76 ms if an expert ring decouples the reads. The demo takes 26 ms per token today.

---

## 1. How the demo's expert bytes are laid out on each chip (Q1)

### 1.1 Tensors, memory config, addressing

- The demo stores one tensor pair per layer: 48 backbone layers plus 1 MTP layer (bf4.py:95-96, 1633-1635). The packer is
  called with `num_layers=1` (bf4.py:1379-1386, 1574-1581), and moe_compute is called with `layer_id=0` (moe.py:897). So each
  layer is a **separate DRAM allocation** with its own buffer address.
- Logical shapes come from `canonical_packed_shapes`: `(ring, 1, 512, blocks, rows, 128)`, sharded on dim 2 over the 4 chips by
  `ShardTensor2dMesh(..., dims=(None, 2))` (bf4.py:771-776, 1378). The cache manifest on this host
  (`strata-data/tt-cache/caches/bf4-experts/8e71…/manifest.json`) lists W0/W1 as `[8, 1, 512, 10, 320, 128]` and W2 as
  `[8, 1, 512, 5, 320, 128]`, with `ring_size 8` and **`dram_bank_ring_order [4, 0, 2, 6, 7, 3, 5, 1]`**.
  - There is also a pack-derived cache, `bf4-experts-pack-Q2_0-…`. The engine must load whichever cache the demo uses.
- Chip d owns experts [128d, 128d+128) (bf4.py:829, `expected_ranges`).
- dtype is bfloat4_b and the tile is **576 B**: 64 B of shared exponents plus 512 B of 4-bit mantissas (bf4.py:94;
  decode_matmul.py:68-69). 576 is 9 × 64, so pages are dense with no alignment padding.
- Memory config: `ttnn.experimental.get_weight_mem_configs(mesh, num_layers=1, experts_per_device=128, 2560, 640)`
  (bf4.py:1379-1386). In C++ (MC/moe_compute_utils.cpp:453-536) this gives **HEIGHT_SHARDED, BufferType::DRAM**:
  - shard width = 4 tiles (128 elements)
  - W0/W1 shard height = 128 × 10 × 320 = 409,600 rows
  - W2 shard height = 128 × 5 × 320 = 204,800 rows
  - the shard grid is `CoreRangeSet([CoreRange((bank,0))…])` in **ring order** (moe_compute_utils.cpp:412-440)
- The ring order is DRAM bank ids sorted by their worker's (y, x), descending (moe_compute_utils.cpp:412-421; bf4.py:408-417).
  The ring order survives into the shard grid for two reasons: `CoreRangeSet(vector&&)` keeps the order it is given
  (TM/tt_metal/common/core_coord.cpp:183-185), and `corerange_to_cores` walks the ranges in that order
  (core_coord.cpp:604-626; buffer.cpp:440). Result: **shard i is in bank `ring_order[i]`**. The op reads this table from the
  buffer's page mapping and passes it as runtime args `shard_to_bank[]` (MC/device/moe_compute_program_factory.cpp:1496-1518).
  - On this host: ring position r → bank 4, 0, 2, 6, 7, 3, 5, 1 for r = 0..7.
  - `qualify_live_bf4_ring` checks that all 4 dies have the same bank order (bf4.py:419-466). One die serves its banks from
    worker column 5 instead of 6. Bank ids are unchanged, so this does not matter here.
- Addressing a sharded DRAM page: `buffer.address() + bank_offset(bank) + page_in_shard × aligned_page_size`
  (TM/tt_metal/impl/buffers/buffer.cpp:870-875, 906-909). Inside a shard, pages run row-major. The shard covers the full 4-tile
  width, so the order is (expert, block, tile row, tile column).
- **One contiguous run per bank per expert.** `_expert_byte_ranges` says so explicitly (bf4.py:884-903). The run is
  `blocks × rows/32 × cols/32 × 576` = 10·10·4·576 = **230,400 B** for W0/W1 and 5·10·4·576 = **115,200 B** for W2.
- **How a kernel gets the base address.** It is a runtime arg.
  - moe_compute binds `matmul_w0_w1_tensor.buffer()` and `matmul_w2_tensor.buffer()` into runtime-arg slots 2-3
    (moe_compute_program_factory.cpp:1596-1601).
  - dm0 forms `get_noc_addr_from_bank_id<true>(shard_to_bank[s], 0)` with byte offset
    `in_bank_page * 576 + w0_w1_addr` (MC/device/kernels/dm0.cpp:69-86, 311-325).
  - The engine does the same with `t.buffer_address()` (RES/model.py:2046-2051).
  - Mesh allocations use the same address on all chips, and the engine already relies on that (model.py:2048).

Per-chip, per-layer sizes:
- W0/W1: 128 × 3,200 tiles × 576 = 235,929,600 B, which is 29,491,200 B per bank.
- W2: 117,964,800 B, which is 14,745,600 B per bank.

Over 49 layers that is 17.34 GB per chip, matching `packed_bf4_model_bytes_per_device` (bf4.py:779-788, 941-948). No padding
is involved, because the 20-tile transaction shape exists for this reason (MC/device/kernels/moe_ring_common.h:168-174).

### 1.2 Geometry constants for 2560/640 on 8 banks

All of these come from moe_ring_common.h, mirrored in MCU:

| quantity | value | source |
|---|---|---|
| Ht, Nt | 80, 20 tiles | |
| tiles_per_txn | **20** (11,520 B) | moe_ring_common.h:172-174; MCU `_tiles_per_txn` |
| block | 2 txns = **40 tiles = 23,040 B**; 4 wide × 10 K rows (half block: 2 wide × 20 K rows) | moe_ring_common.h:161-166, 239-245 |
| W0/W1 columns per ring core | `shard_tiles(20, r, 8)` = **[3,2,3,2,3,2,3,2]** | moe_ring_common.h:48-56 |
| compact layout | yes (max 3 cols < even stride 4) | moe_ring_common.h:83-101 |
| blocks per core slice | 3 cols: 8 + 4 (half) = 12; 2 cols: 8 | moe_ring_common.h:146-157 |
| core block offsets | [0,12,20,32,40,52,60,72], 80 in total | |
| bank piece | 80 / 8 = **10 blocks per expert per bank** | moe_ring_common.h:183-192, 267-272 |
| W2 tiles per core | `w2_shard_tiles(80, r, 20, 8)` = 10 (falls back to shard_tiles) | moe_ring_common.h:58-66 |
| W2 a2a iterations | 3 (4 + 4 + a half of 2) | moe_ring_common.h:194-202 |
| W2 blocks per core per expert | 2 + 2 + 1 = **5** | moe_ring_common.h:214-223 |

### 1.3 W0/W1: which bank holds which piece

The packer concatenates each ring core's slice for one (layer, expert) and cuts the stream into 8 equal pieces, putting piece
b in shard b (MCU 565-575 `_w0_w1_compact_layout` docstring; MCU 668-703; dm0.cpp:143-151). Ring core r's intermediate
columns, in tiles of 32: r0 {0,1,2}, r1 {3,4}, r2 {5,6,7}, r3 {8,9}, r4 {10,11,12}, r5 {13,14}, r6 {15,16,17}, r7 {18,19}.

The CPU check confirmed the following map (m = 0..3; G = W0/gate, U = W1/up; "k" is a K tile, i.e. hidden tile 0..79):

| shard | blocks 0-7 | blocks 8-9 | | shard | blocks 0-1 | blocks 2-9 |
|---|---|---|---|---|---|---|
| 2m (role 2m) | pair (cols 5m, 5m+1), K blocks 0..7 = k 0-79 | half col 5m+2, k 0-39 | | 2m+1 | half col 5m+2 (owned by role 2m), k 40-79 | pair (cols 5m+3, 5m+4), K blocks 0..7 |

- Even ring core 2m needs 2 blocks from shard 2m+1. dm0 reads across banks for this (dm0.cpp:292-355).
- Every bank still serves exactly 10 blocks per expert.

**Tile order inside a block.** A block is a 320 × 128 tile grid: 10 tile rows × 4 tiles, row-major, tile index = 4·i + j.
- Full block b of a pair block-column, row i: `[G(k=10b+i, c), U(k, c), G(k, c+1), U(k, c+1)]`.
- Half block h (h = 0..3) of an odd column c, stored row i: `[G(k=20h+2i, c), U(k, c), G(k+1, c), U(k+1, c)]`, i.e. two
  consecutive K rows side by side (MCU 683-697; moe_ring_common.h:32-35).

### 1.4 W2: which rows and columns each ring position holds

W2 for role r (shard r) holds **hidden output tiles [10r, 10r+10)** for **all 20 intermediate (K) tiles**, in 5 blocks
(MCU 724-777 and `_w2_blocks_from_groups` 528-560; CPU check):

| block | output tiles | K rows | shape |
|---|---|---|---|
| 0 | 10r..10r+3 | rotated K 0-9 | ct 4 × kt 10 |
| 1 | 10r..10r+3 | rotated K 10-19 | ct 4 × kt 10 |
| 2 | 10r+4..10r+7 | rotated K 0-9 | |
| 3 | 10r+4..10r+7 | rotated K 10-19 | |
| 4 (half) | 10r+8, 10r+9 | rotated K 0-19; row i = [K 2i: two outputs, K 2i+1: two outputs] | ct 2 × kt 20 |

**Rotated K order of role r.** The intermediate chunks run r, r−1, …, r−7 (mod 8), with the chunk sizes of the column map
(MCU 754-771 `core_chunk_order`). For example:
- role 0 = [0,1,2, 18,19, 15,16,17, 13,14, 10,11,12, 8,9, 5,6,7, 3,4]
- role 1 = [3,4, 0,1,2, 18,19, …]

This matches the compute kernel's all-to-all walk, which starts at its own slice and decrements the source core
(MC/device/kernels/compute.cpp:554-593).

### 1.5 Offset formula

For layer l, local expert e (= global id − 128·chip), and ring position r (bank `B = ring_order[r]`):

```
W01 byte (bank B) = addr_w01[l] + e*230400 + blk*23040 + t*576     blk 0..9,  t 0..39
W2  byte (bank B) = addr_w2[l]  + e*115200 + blk*23040 + t*576     blk 0..4,  t 0..39
NoC addr          = get_noc_addr_from_bank_id<true>(B, byte)
```

These match dm0's `w0_w1_expert_first_bank_page = layer_off + expert * bank_pages_per_expert` (dm0.cpp:157-158, 182-184,
283-286) and its W2 global-page arithmetic (dm0.cpp:170-178, 264-266, 376-407). `addr_*[l]` comes from the 98 separate tensors
(49 × 2). Their stride is not guaranteed, so the engine should use an address table rather than its usual base + stride (see 4.2).

---

## 2. What each moe_compute ring core does per expert (Q2)

The program factory makes one matmul core per bank, pairing bank and ring position (moe_compute_program_factory.cpp:1455-1480,
1560-1604). The core runs dm0 (weight reader), compute, and dm1 (ring all-to-all plus output). At decode, an expert with 0
tokens has 0 chunks and is skipped, so only the selected experts are read (dm0.cpp:210-223, 268-288; compute.cpp:439-442).

**1. Gate/up (compute.cpp:461-500, 187-274).**
- `matmul_block(in0 = tokens tile, in1 = block, ct_dim = 4, rt = 1, kt = 1)` runs K step by step over 8 blocks, giving DEST
  tiles {x·G_c, x·U_c, x·G_{c+1}, x·U_{c+1}} with fp32 accumulation (`fp32_dest_acc_en`, factory 1440-1448).
- `PackActivation<SILU>` on the packer SFPU then computes dst0 = silu(dst0)·dst1 and dst2 = silu(dst2)·dst3 (compute.cpp:59-108).
  The Qwen call passes `MoEActivationFunction.SILU` (moe.py:908).
- The results are packed as bf16 into in2 tiles c, c+1 (compute.cpp:269-272, 400-401).
- The odd column uses a 2-wide half block-column (kPairs = 1, ct_dim = 2) over 4 half-blocks (compute.cpp:481-500).
- dm0 feeds this with a 3-slot, 2-blocks-in-flight trid pipeline of 11,520 B transactions (dm0.cpp:11-26, 188-204, 303-371).

**2. All-to-all (dm1.cpp:192-215, 290-400).**
- Each core holds `tiles_per_step = a2a_exchange_tiles(20, 8)` = 3 in2 tiles (moe_ring_common.h:105-111).
- For each of the 3 W2 iterations, the slices go once around the 8-core ring. At each step a core writes its current slot to
  its neighbour's next slot and bumps the neighbour's semaphore.

**3. W2 (compute.cpp:523-624).**
- For each iteration (4 output tiles, or 2 for the half one), the K walk covers all 20 intermediate tiles in rotated order.
  `matmul_block` uses ct = 4 (or 2) and kt = 1 and accumulates in DEST.
- `pack_untilize_dest` writes one row-major bf16 row of Ht width.
- dm1 copies only the core's 10 valid tiles (moe_ring_common.h:294-298).

**4. Output and combine.**
- In the demo's LOCAL_OUTPUT mode, dm1 writes each (token, k slot) row slice into a `[10, rows, 2560]` buffer
  (dm1.cpp:66-71; moe.py:244-260, 887-918). There is no router weight at this stage.
- `fused.moe_post` then computes Σ_k score_k·row_k over the slots this chip owns, plus shared_partial·sigmoid
  (DEMO/ttnn/fused/moe_post/__init__.py:4-10, 180-182; moe.py:1281-1290).
- `tt_all_reduce` over the 1×4 line sums the chips' local results (moe.py:1904-1912).

**5. Router (demo).**
- The router is **replicated and BF16** on every chip, so each chip computes all 512 logits with no all-gather (moe.py:363-371,
  351). It runs at HiFi4 with fp32 accumulation (moe.py:566-571; decode_matmul.py:58-61).
- The bf16 logits are widened to fp32, then softmax (fp32) → top-10 → divide by the top-10 sum → bf16 (moe.py:799-802,
  830-874). This matches the CPU oracle (DEMO/tt/moe.py:277-286).
- The shared expert is `out · sigmoid(x · w_sg)` with w_sg of shape [1, 2560] (tt/moe.py:332-337, 151-161). It is TP/4 over
  160-column slices, and the scalar gate is a sum of per-chip hidden-range partials (tt/moe.py:304-327, 263-268). The demo's
  fused form concatenates `[gate | up | scalar | 0]` into one linear in the dense dtype, which defaults to bf8
  (moe.py:404-421; decode_matmul.py:58-67).

---

## 3. The resident engine's MLP path today (Q3)

**Cores.**
- 32 streamers per chip, PER_BANK = 4 per DRAM bank (common.py:80, 133-153). Groups are indexed by **bank id** (from
  `get_optimal_dram_bank_to_logical_worker_assignment(NOC_0)`) and laid out in 2×2 blocks next to their bank.
- One hub core sits in the streamer rectangle (model.py:905-913).
- The streamer kernels are `streamer_reader.cpp` (NCRISC), `streamer_writer.cpp` (BRISC) and `streamer_compute.cpp`; the hub
  runs `mlp_hub.cpp` plus `hub_compute.cpp` (model.py:2207-2215). The `mlp_streamer_*` / `mlp_common.hpp` kernels are the
  MLP-only bench version of the same design (K/mlp_common.hpp:4-12).

**Weight layout** (weights.py + model.py).
- weights.py hands each chip its column slice: G/U `[H, ic]` and D `[ic, H]`, chip c taking MLP columns [c·I/n, (c+1)·I/n),
  with norm weights folded in (weights.py:5-7, 49-51, 143-170).
- For Flash-Next, `flashnext.shared_expert_mlp` gives each chip 160 real columns, **zero-padded to 1,024 per chip and the
  hidden padded to 3,072** (flashnext.py:82-92; common.py:69-78).
- model.py turns each entry (`[Kt, dtype, cols]`: GU = (Ht, **bf4**, 2·ic), D = (It, bf8, H); model.py:67-72, 1018-1027) into
  one DRAM tensor per copy. Each is **WIDTH_SHARDED over banks 0..7** (`dram_grid`, model.py:954), with shard
  `[Kt·32, PER_BANK·maxcols·32]` (model.py:1062-1067).
- `BankLayout` orders the tiles so that **block slot (t·nkb + kb)·PER_BANK + j** of bank b holds the sb-tile K run kb of
  core j's t-th column (model.py:601-635). A core's blocks therefore interleave with its 3 bank-mates'.
- Gate|up: each core streams its gate tiles and then its up tiles (common.py:114-118). Block size comes from `block_geometry`:
  sb = the largest even divisor of Kt with sb·tile ≤ 20,000 B, page ≤ RESIDENT_MAX_PAGE = 8,192 (common.py:88-99).
- Copies are allocated back to back, and the code asserts a fixed per-bank stride between them (model.py:1068-1087).

**Reader.**
- `stream_entry<E>` computes `weight_addr = arg(5+4E) + (k % copies)·arg(6+4E)` **at runtime** (K/streamer_reader.cpp:53-60).
- It streams `n_tiles·nkb` blocks from `src = slot·block_bytes`, stepping by `slots·block_bytes`, through 2 NoCs, with pages
  alternating NoC0/NoC1 and 2 blocks in flight on trids (streamer_reader.cpp:61-96, 7-9).
- Blocks go into one shared **weight ring** that both reader and compute place with the same `RingCursor`
  (K/streamer_common.hpp:220-247). Ring size is about 1 MB per streamer (common.py:81; model.py:1107).
- The reader runs ahead of compute by up to the ring size, across the mixer phases and the all-reduces
  (streamer_reader.cpp:4-6). Its per-layer order is: mixer projection, out, gate|up, down (streamer_reader.cpp:240-304).

**Activations.**
- After each half-layer the hub multicasts the new x into every streamer's `cb_x`, and the writer releases it with
  `take_slots` (mlp_hub.cpp:12-14, 23-26; streamer_writer.cpp:168-177). Every streamer holds a replica of x and computes the
  rmsnorm itself (model.py:8-9).

**MLP half** (streamer_compute.cpp:648-658):
1. `rmsnorm`
2. `matmul<kGateUp>`: ng gate tiles and ng up tiles. This is `custom_mm_block` with ct_dim = 1 and kt = sb, one column at a
   time, DefaultSplitAcc, finalized on the last K block (streamer_compute.cpp:78-111).
3. `silu_mul` on 32×32 views (streamer_compute.cpp:341-381)
4. The writer sends its `cb_aslice` slice to **every streamer's** `cb_act` at `act_off` and bumps their `sem_act`
   (streamer_writer.cpp:392-418)
5. `project_to_partial<kDown>`: K = It, over this core's nd output tiles (streamer_compute.cpp:555-565)

**Partials to the hub.**
- `send_partial` writes nd tiles to `hub_slots + ((par·chips + chip)·Ht + pout_off)·tile`, then increments the hub's gather
  semaphore once (streamer_writer.cpp:186-226).
- The hub waits for num_streamers increments, line-multicasts its slot to the peer hubs over fabric, and waits for theirs
  (mlp_hub.cpp:4-14). `hub_compute` sums the slots, plus x when HUB_RES = 1 (the default; model.py:160; hub_compute.cpp:3-6,
  23-28), and the hub multicasts x.
- For Flash-Next, Ht = 96 and each streamer owns `pout_off = 12·bank + 3j`, nd = 3 (model.py:1002-1008, 2064, 2078).

**Compile-time vs runtime addresses.**
- Base addresses, strides, tile counts and bank ids are runtime args. Block geometry (Kt, sb, pages, page_size, block_bytes)
  is compile-time per entry (streamer_common.hpp:220-229).
- **Data-dependent addresses already exist.** The reader reads the token-state word `head[0]` (the ring step, written on
  device by the previous step's hub feed: mlp_hub.cpp:28-33) and uses it to pick DRAM addresses for the conv history
  (`(step + j) % kHistSlots`) (streamer_reader.cpp:128-141, 248-289). moe_compute's dm0 likewise chooses which experts to read
  from token counts in L1 (dm0.cpp:210-223).
- So a reader can wait on a semaphore, read an expert list that an earlier stage of the same step wrote into its L1, and
  compute addresses from it. This is safe under trace replay because the runtime args stay fixed.

---

## 4. Feasibility (Q4)

### 4.1 What works with no format change

| item | verdict | evidence |
|---|---|---|
| bfp4_b in the engine's matmul | already used: GU entry is bf4, and each ring CB index carries its entry's format | model.py:67-72, 1516-1524 |
| demo block order vs `custom_mm_block` | **compatible**: with read_transposed = false, the unpacker walks weight tiles row-major (k, then the ct_dim tiles), i.e. tile 4i + j | llk_unpack_AB_custom_mm.h:108-120, 306-311; custom_mm.h:140-163 |
| full block | `custom_mm_block(in0 = x, in1 = block, in0_idx = 10·kb, 0, dst, kt = 10, ct = 4)` gives x·[G_c, U_c, G_{c+1}, U_{c+1}] | |
| half block, W2 half iteration | ct = 2, kt = 20 | |
| W2 full iteration | ct = 4, kt = 10, with in0 = the activation in role r's rotated order | |
| in0 tile shape | custom_mm takes [1/2/4/8, 32] in0 tiles, which is the engine's tiny tile | custom_mm.h:33-38 |
| DEST capacity | DefaultSplitAcc holds 8 tiles with fp32 + full sync (the streamer config), so ct = 4 fits | llk_custom_mm_common.h:10-27; model.py:1940 |
| init with ct_dim | `custom_mm_block_init_short(in0, in1, out, ct_dim)` | custom_mm.h:106-117 |
| reading the buffers | `get_noc_addr_from_bank_id<true>(bank, addr)` with the demo buffer's address, the same call the engine makes for its own weights | streamer_reader.cpp:60-61 |
| cross-bank reads | **not needed** if each bank's 4 streamers process their own shard's blocks (5.4). Possible if wanted (dm0 does them) | dm0.cpp:292-355 |
| L1 | per streamer, about 15-60 KB for activation buffers, fp32 partials and the routing record; the ring shrinks by that much | model.py:1095-1110 |
| trace safety | addresses come from runtime args plus on-device data; the demo keeps the tensors alive through `Qwen38BF4ResidentSet` | bf4.py:1660-1676 |

### 4.2 What has to change

**Host side (model.py and a new `flashnext_moe.py`).**
- Load the BF4 cache tensors on the same mesh: `Qwen38BF4ResidentSet.preload_all` (bf4.py:2070), or `ttnn.load_tensor` of
  the manifest's paths with the memory config the demo checks (bf4.py:1293-1296).
- Build a 98-word address table (L1 or DRAM, read once per launch). Do not use base + stride: the engine asserts a fixed stride
  only for its own copies (model.py:1081-1085).
- Map each bank to its role: r = `ring_order.index(bank)`, from the manifest or `qualify_live_bf4_ring`.
- Add new entry kinds with Kt = **80, not the padded 96**: W01 block, W2 block (23,040 B, pages of 11,520 or 5,760 B), and a
  bf16 router. `TILE_BYTES` has no bf16 entry yet (common.py:16).
- Add routing-record and activation buffers, and new runtime args for the MoE output tile map (see 5.5).
- Give the shared expert TP/4 **unpadded** weights.

**Reader (streamer_reader.cpp).**
- Add a MoE stage. Wait on a "route" semaphore, read this chip's expert list from L1, then stream this streamer's blocks of
  each selected expert (5.4) from its own bank, using the address formula in 1.5.
- Preferably use a separate **expert ring** (its own CB) so the main ring keeps prefetching static weights while routing is
  pending (5.8).

**Compute (streamer_compute.cpp).**
- ct = 4/2 custom_mm on expert blocks, with K-quarter partials packed as fp32.
- Owner merge: sum, then silu(g)·u·w_e (SFPU; w_e = exp(l_e − l_max)/Σ_top10).
- W2: accumulate over all experts in DEST, then pack to `cb_part`.
- The router matmul.

**Writer (streamer_writer.cpp).**
- Send partials to the owner.
- Owner: broadcast the activation tiles with **per-destination rotated offsets**. Today `act_off` is a single offset per source
  (streamer_writer.cpp:402-408).
- Send W2 tiles to the demo's hidden positions 10r + 4g in the hub slot, and zeros for the pad tiles.
- Send router lists to the hub.

**Hub (mlp_hub.cpp).**
- Add a per-layer routing phase: gather the router lists, merge them (`sampling::merge`, sampling.hpp:54-55), and multicast the
  routing record over the existing streamer rectangles (mlp_hub.cpp:12-14).
- Optionally, exchange top-10 lists between hubs over fabric, as the feed already does for its 16 B records
  (mlp_hub.cpp:28-33; sampling.hpp:4-6).

### 4.3 Blockers and risks, worst first

1. **Kernel binary size.** The streamer kernels already "sit at the kernel config buffer's limit", and verify-rows builds are
   compiled with -Os because of it (streamer_reader.cpp:21-24; streamer_writer.cpp:39-42; model.py:138). Adding a MoE stage to
   all three RISCs may not fit. Mitigation:
   - compile out the 27B-only paths (verify rows, row groups, the 27B attention) for Flash-Next;
   - measure the binary sizes before writing the code.
2. **Router numerics.** custom_mm is documented as **LoFi only** (custom_mm.h:38, 90, 132). That is exact for bf4 weights,
   but it truncates bf16 or bf8 weight mantissas. The demo's router is bf16 at HiFi4. A LoFi router can flip top-10 choices.
   - Need a HiFi path, e.g. the regular `llk_math_matmul` at HiFi4 that the engine's rmsnorm already uses
     (streamer_compute.cpp:174-189), with x in a 32-row tile.
   - Or measure top-10 agreement with LoFi.
   - Ties: the demo's ttnn.topk tie-break may differ from sampling.hpp's "smaller index first on equal keys"
     (sampling.hpp:8-9, 28), and bf16 logit ties do occur.
3. **Per-core compute rate.** With the 4/4/4/3 split, the busiest streamer handles 4/15 of its bank's bytes, about 16 GB/s at a
   60 GB/s bank (about 28M bf4 tiles/s). Today's gate|up stream asks 1/4 of the bank per core with ct_dim = 1, so the
   requirement is about the same, but the ct = 4 rate has to be measured. moe_compute uses only one core per bank, so its rate
   is a useful reference.
4. **FIFO ring vs data-dependent reads.** The reader and compute share one placement order (streamer_common.hpp:231-247). The
   reader therefore cannot prefetch past the routed experts of layer l until routing for layer l is known. This leaves a DRAM
   bubble of about 5-8 µs per layer (*estimate*) and prevents load averaging across layers (5.8). A second ring for experts
   fixes this.
5. **No norm folding.** The demo's experts are fixed in place, but the engine folds norm weights into its weights
   (weights.py:49-51). Flash-Next has no post-attention norm weight; its MoE input is whatever the hyper-connection mixer (R2)
   produces (flashnext.py:7-9). The router, shared and routed experts must all consume that same activation unscaled.
6. **Hidden padding.** The experts read x tiles 0..79 only. MoE-half partials for tiles 80..95 must be written explicitly as
   zeros, otherwise the hub slot keeps stale data.
7. **HUB_RES.** Assume HUB_RES = 1, so streamers send pure partials (streamer_common.hpp:111-113). Otherwise chip 0's MoE
   streamers must add x on the demo tile map.
8. **Parity.** The demo applies scores after W2 on bf16 expert rows (moe_post). This design folds w_e into the bf16 activation
   and accumulates all experts in fp32 DEST. Results differ by rounding only, and the fp32 path is slightly more exact.
   Validate by layer PCC against the demo, not bitwise.

---

## 5. Proposed design for the routed MoE (Q5)

### 5.1 Data flow of one MoE half-layer (per chip)

```
hub multicasts x (after the mixer all-reduce)
 ├─ all 32 streamers: h = rmsnorm(x) (replica)
 ├─ ROUTER:       16 streamers (j0, j1 of each bank) compute 32 logits each (bf16 W_r, HiFi) → local top-10 list → hub
 ├─ SHARED (bubble filler): TP/4 slice, 5 intermediate tiles per chip, + scalar-gate column, static weights (prefetched)
 ├─ hub: merge 16 lists → global top-10 (keys = bf16 logits) → multicast routing record {10 x (id, logit)} + "route" sem
 ├─ readers: own-bank blocks of this chip's experts (n_d = #ids in [128·chip, 128·chip+128)) → expert ring
 ├─ W01 phase: each streamer computes K-quarter partials of its role's columns → owner (j3 of the role's bank)
 ├─ owner: Σ partials → silu(g)·u·w_e → 2-3 bf16 act tiles → all 24 W2 streamers, at the dest role's rotated offset
 ├─ W2 phase: streamers j0/j1/j2 of role r accumulate Σ_e act_e·W2_e[:, own tiles] (+ shared) in DEST
 └─ writers: tiles 10r+{0..3 | 4..7 | 8,9} → hub slot; j3 writes zero pad tiles 80+2r, 81+2r → hub gather (32 incs)
hub: unchanged fabric all-reduce + sum + x multicast
```

### 5.2 Router: where the weight lives and how top-10 is chosen

- **Weight.** An engine-owned DRAM tensor, `mlp.gate.weight^T` of shape [2560, 512] in bf16 (the demo keeps it bf16,
  decode_matmul.py:59-61), stored as an engine entry with Kt = 80 and 16 column tiles, 2 per bank (bank_core_cols).
  - **Phase 1: replicated on every chip**, like the demo (moe.py:363-365). This is 2,621,440 B per chip per layer, or 126 MB per
    chip for 48 layers.
  - **Phase 2: TP by chip.** Each chip computes only its own 128 experts' 4 column tiles (655 KB per layer), and the hubs
    exchange per-chip top-10 lists over fabric. This is exactly the sampling.hpp pattern ("streamers keep top kTopK, the hub
    merges them, the hubs exchange those over fabric and every hub merges", sampling.hpp:4-6). It saves 1.97 MB per chip per
    layer (about 0.2 ms per token in DRAM time) at the cost of a fabric exchange on the critical path.
- **Compute.** A streamer that owns a column tile runs K = 80 bf16 tiles at HiFi (see 4.3 item 2). The writer keeps a top-10
  list of bf16 order keys (`sampling::key_of`, `insert`; sampling.hpp:25-45) and sends it to the hub.
  - Top-10 over logits gives the same set as top-10 over softmax probabilities.
  - Renormalised weight: w_i = exp(l_i − l_max) / Σ_{top10} exp(l_j − l_max). The 512-way softmax denominator cancels, so this
    equals the demo's fp32 softmax → top-k → divide (moe.py:830-856) up to rounding.
  - The demo's logits are bf16 values widened exactly to fp32 (moe.py:799-802), so ranking on bf16 keys reproduces its ranking
    except on ties.
- **Hub.** Gathers 16 lists (or 4 per chip in phase 2), merges with `sampling::merge`, and multicasts a 64 B record
  (10 × (u16 id, bf16 logit) plus the shared-gate logit) to all streamers with a route semaphore. The hub has no FPU
  (sampling.hpp:11-12), so the exp and normalisation run on the owner streamers' SFPU. That is 10 exponentials.

### 5.3 Per-chip expert lists and load

Each chip runs exactly its own selected experts (no replicas), n_d of them, plus its TP/4 share of the shared expert. With
uniform routing over 10 distinct experts from 4 × 128, n_d is multivariate hypergeometric (exact enumeration):

| max_d n_d | 3 | 4 | 5 | 6 | ≥7 |
|---|---|---|---|---|---|
| probability | 21.3% | 48.4% | 22.8% | 6.2% | 1.3% |

- **E[max] = 4.18** against a mean of 2.5. The least-loaded chip has ≤ 2 experts in every case. P(n_d = 0) ≈ 5.6% per chip.
- In a 20,000-token Monte Carlo over 48 layers, the heaviest chip's **total** over a token averages **2.74 experts per layer**.
  That is what you get if the reads are decoupled across layers (5.8).
- Real routing has hot experts, so expect worse than this. Measure from the demo's routing traces.

### 5.4 Splitting an expert's work across the 4 streamers of a bank

Ring role r runs on the streamers at bank `ring_order[r]`. On this host:
- bank 0 → r1, bank 1 → r7, bank 2 → r2, bank 3 → r5
- bank 4 → r0, bank 5 → r6, bank 6 → r3, bank 7 → r4

Each bank's streamers read **only their own shard**. Per expert that is 10 W01 blocks + 5 W2 blocks = 15 blocks of 23,040 B.

| streamer | W01 (both parities) | W2 | blocks per expert |
|---|---|---|---|
| j0 | pair K-blocks 0,1 (k 0-19) | iteration 0 (blocks 0,1) → out 10r..10r+3 | 4 |
| j1 | pair K-blocks 2,3 (k 20-39) | iteration 1 (blocks 2,3) → out 10r+4..10r+7 | 4 |
| j2 | pair K-blocks 4,5 + half-block (even shard: k 0-19; odd: k 40-59) | half (block 4) → out 10r+8, 10r+9 | 4 |
| j3 (owner) | pair K-blocks 6,7 + half-block (even: k 20-39; odd: k 60-79) | none; writes pad tiles 80+2r, 81+2r as zeros | 3 |

Block indices within the shard:
- pair = blocks 0-7 on an even shard, 2-9 on an odd shard
- half-blocks = 8, 9 on an even shard, 0, 1 on an odd shard

Merges, per expert:
- Role r's pair: 4 partials × 4 tiles, fp32 1×32 tiles (512 B each), go to the owner of role r.
- An even role's odd column (5m+2): 4 partials × 2 tiles, from j2/j3 of shard 2m and j2/j3 of shard 2m+1.
- The owner sums them, applies silu(g)·u·w_e in fp32, and packs 2 or 3 bf16 activation tiles.
- It then writes them into all 24 W2 streamers' activation buffers at `e·20 + pos_{r'}(r)`, where pos is role r's chunk
  offset in role r′'s rotated order, and bumps their activation semaphore.

W2 streamers wait for 8·n_d (+ shared) increments, then run custom_mm with ct = 4 (kt = 10, in0 index e·20 + {0 | 10}) or ct = 2
(kt = 20). DEST accumulates over all experts and finalizes after the last one. The result is packed to `cb_part` and sent to
the hub slot at tile `10r + 4g`.

Every streamer still increments the hub gather exactly once, so mlp_hub's round protocol is unchanged
(mlp_hub.cpp:6; streamer_writer.cpp:224). Each bank covers 10 real + 2 pad = 12 tiles, the same count as today's
`ht_bank` = 96/8. The mixer half keeps the engine's own 12·bank + 3j map, and only the MoE half uses the demo's tile map.

Ordering: each streamer reads and computes all experts' W01 blocks first, then all their W2 blocks. By the time a W2 phase
starts, the activations of early experts have arrived. There is no cyclic wait: W01 depends only on x and DRAM.

Bring-up shortcut: before writing the K-split, run moe_compute's per-role math on **one** streamer per bank (15 blocks per
expert) to measure the ct = 4 per-core rate. If one core sustains the bank rate, the merge logic can be dropped.

### 5.5 The shared expert and its sigmoid gate

- **TP/4, unpadded.** Chip c holds shared columns [160c, 160c+160), which is 5 intermediate tiles, like the demo
  (tt/moe.py:263-268). They are packed in the same 4-wide block format as routed W01 (pairs [G_c, U_c, G_{c+1}, U_{c+1}] plus
  one half column), with **one extra column for the scalar gate w_sg**, as the demo's fused `[gate | up | scalar]` linear does
  (moe.py:408-421).
- **Down slice.** Stored per W2 streamer as a ct = 4 × kt = 5 block for that streamer's own output tiles, so the shared
  contribution accumulates into the same DEST as the routed W2.
- **Gate.** The shared activation is scaled by sigmoid(x·w_sg). Every chip has the full x, so each chip computes the full dot
  locally; the demo's per-chip partial sum (tt/moe.py:309-314) is not needed.
- **Scheduling.** The weights are static and need only x, so the shared expert's W01 runs **during the router bubble** and
  costs nothing on the critical path.
- **Size.** About 0.69 MB per chip per layer in bf4. In the demo's dense dtype (bf8 down, or all bf8) it is 0.90-1.31 MB.
  Today's padded R1 shared expert costs **6.88 MB per chip per layer** (GU 96×64 bf4 tiles + D 32×96 bf8 tiles), which is
  14.3 µs per layer or **0.69 ms per token** of zeros streamed. This design removes that.
- **Alternative.** Store the shared expert in bf4 replicated on every chip (135 MB per chip) and run it whole on the
  least-loaded chip. Because min_d n_d ≤ 2 < 3 ≤ max_d n_d, this never raises the per-layer maximum. It only helps if the
  router bubble cannot hide the TP/4 version.

### 5.6 Bytes and time

DRAM bandwidth assumed: 8 banks × 60 GB/s = 480 GB/s per chip.

| per chip, per layer | bytes | µs @480 GB/s |
|---|---|---|
| one routed expert, in place (8 × 345,600 B) | 2,764,800 | 5.76 |
| routed, mean chip (2.5) | 6.91 MB | 14.4 |
| routed, **expected worst chip (4.18)** | **11.56 MB** | **24.1** |
| routed, worst chip at 5 / 6 experts | 13.8 / 16.6 MB | 28.8 / 34.6 |
| shared TP/4 (bf4 / bf4+bf8 / bf8) | 0.69 / 0.90 / 1.31 MB | 1.4 / 1.9 / 2.7 |
| router: replicated bf16 / TP bf16 | 2.62 / 0.66 MB | 5.5 / 1.4 |
| today's padded shared expert (removed) | 6.88 MB | 14.3 |

Per token per chip, 48 layers (the MTP layer adds one more):

| item | estimate |
|---|---|
| routed bytes, mean chip | 331.8 MB |
| routed bytes, worst-chip-per-layer equivalent | 554.6 MB |
| shared | 33-63 MB |
| router, replicated / TP | 126 / 31 MB |
| routed time, synchronised per layer (worst chip every layer) | 48 × 24.1 µs = **1.16 ms** |
| routed time, decoupled (heaviest chip's token total, 2.74 per layer) | **0.76 ms** |
| routed time, ideal balance | 0.69 ms |
| MoE half including router (replicated) + shared, synchronised worst chip | about 15.1 MB per layer → 31 µs → **1.5 ms per token** |
| same with TP router | about 1.3 ms per token |
| plus latencies (*estimate*, unmeasured): router compute, list merge, multicast, first DRAM block | about 5-8 µs per layer → 0.25-0.4 ms per token, hidden only if the reader can prefetch during it |

Context: Flash-Next's GDN projections are about 15 MB per chip per GDN layer even unpadded:
- in_proj: 2560 × 16,480 bf8 ÷ 4
- out_proj: 6144 × 2560 bf8 ÷ 4

That is larger than the MoE half. So, with an expert ring, the token is bound by total DRAM throughput, and the routed-expert
imbalance costs about (2.74 − 2.5) × 5.76 µs × 48 ≈ 0.07 ms per token rather than 0.48 ms. The demo takes 26 ms per token
today.

### 5.7 Decoupling with an expert ring (phase 2)

Data-dependent expert reads can never be prefetched, so the per-layer critical path always contains n_max × 5.76 µs plus the
routing latency. Everything static can be prefetched: the router, the shared expert, and the next layers' mixer weights.

If routed blocks go into a **separate CB ring** and the reader interleaves (polling the route semaphore between main-ring
blocks), then:
1. the routing bubble is filled with next-layer prefetch, and
2. a lightly loaded chip runs ahead into later layers' static weights (the main ring is about 32 MB per chip), so the heavy
   chip of each layer finds its next mixer weights already in L1.

That is what turns the 4.18 per-layer worst case into about 2.74 averaged over the token.

### 5.8 Measurement plan before writing kernels

1. Binary size of the streamer kernels for a Flash-Next build: is there room for the MoE stage?
2. `K/stream_engine_*` / `K/dram_read_bench.cpp` (both exist): per-core bf4 custom_mm rate at ct = 4/kt = 10 vs ct = 1, and the
   rate of 1-4 cores per bank reading 23 KB blocks.
3. Router top-10 agreement on real hidden states: LoFi custom_mm vs HiFi4 matmul vs the demo.
4. Hub phase latencies: list merge, record multicast, and a fabric list exchange for the TP router.
5. Expert load from routing traces: real E[max] vs the uniform 4.18.

---

## Appendix: CPU check of the packer layout

`tt/resident/r3_verify_layout.py` loads `MCU`
with a stub `ttnn` (`TILE_SIZE = 32`) and packs W0 tiles tagged k·100+n, W1 tagged 10000+k·100+n, and W2 tagged n·100+h, for
L = E = 1. Selected output:

```
w01_map [3, 2, 3, 2, 3, 2, 3, 2]   w2_map [(2, 2)] * 8   w01 shape (8, 1, 1, 10, 320, 128)
shard0 blk0 row0 [Gk0c0, Uk0c0, Gk0c1, Uk0c1] ... blk7 last [Gk79c0 ...]   blk8 row0 [Gk0c2, Uk0c2, Gk1c2, Uk1c2]   blk9 [Gk20c2 ... Gk39c2]
shard1 blk0 [Gk40c2 ...] blk1 [... Gk79c2]   blk2..9 pair cols 3,4 k 0..79
shard2 blocks 0-7 cols 5,6; 8-9 col 7 k 0-39;  shard3 0-1 col 7 k 40-79; 2-9 cols 8,9   (and so on)
w2 shape (8, 1, 1, 5, 320, 128)
w2 shard0 blk0 out h0..h3 K [0,1,2,18,19,15,16,17,13,14]  blk1 K [10,11,12,8,9,5,6,7,3,4]  blk2/3 out h4..h7  blk4 row0 [n0h8,n0h9,n1h8,n1h9]
w2 shard1 blk0 out h10..h13 K [3,4,0,1,2,18,19,15,16,17] ...   shard7 out h70..h79
```

Load statistics: exact hypergeometric enumeration gives E[max] = 4.179. The 20,000-token Monte Carlo gives a decoupled
heaviest-chip average of 2.735 experts per layer.
