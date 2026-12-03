# RP1: the slab MoE (design, 2026-12-04)

Milestone RP1 of `docs/tt/prefill-redesign-plan.md`: the routed experts of a 2048-row prefill slab, each expert's weights read once per
slab, as `ttnn.generic_op` kernels from tt-strata.
- It is used first as a drop-in inside the demo's slab and later inside our own slab program (RP4).
- The CPU half is done and is below: the oracle, a mirror of the kernel's work units, the schedule on real routing, the L1 plan, and the
  drop-in hook.
- The device half waits for RP0's D3 gate.

Demo paths are relative to `strata-deps/tt-metal-p1/models/demos/blackhole/qwen38_flash_next/`.

## 1. What it replaces, and why it is the largest block

- **Today's path.** A slab routes its experts one 128-row block at a time: `_routed_partial_blocks` (ttnn/moe.py:1475-1505) calls the
  128-row worker's `moe_compute` once per block, 16 calls per layer.
  - Each call streams nearly all of the chip's 128 experts (354 MB per layer).
  - So a 2048 slab reads each expert about 16 times. In the last profile that was `moe_compute` 164 ms plus the combine (slices,
    tilize, weighted reduce, concat) 156 ms of an ~805 ms slab (`prefill-outlook.md` §2).
- **The weight floor.** One read of 354 MB per layer at about 384 GB/s is 0.92 ms, about 44 ms per slab.
- **The principle.** Read each expert's weights once per slab and reuse them for all of its tokens (plan §2.1).

## 2. Contract

**What it computes.** Per layer and chip c, the demo's routed partial:

    partial[t] = Σ over k with e_tk // 128 = c of  s_tk · D_e (silu(G_e x_t) ⊙ U_e x_t)

This is the CPU oracle `tt/moe.py:339-364` (`Qwen38MoE._routed(owner=c)`), with G / U the halves of the expert's gate_up (tt/moe.py:30-41)
and the owner from ttnn/moe.py:57, 263-267.

**Inputs.** Those of `_routed_partial` (ttnn/moe.py:986-1022), all on the chip already:
- `full_hidden` [1,1,R,2560] BF16 TILE, replicated;
- `routing.scores` / `.indices` [1,1,R,10] ROW_MAJOR BF16 / UINT16, replicated (ttnn/moe.py:428-434);
- the packed BF4 experts `packed_w0_w1` (8,1,128,10,320,128) and `packed_w2` (8,1,128,5,320,128), height-sharded in DRAM in the packer's
  ring layout (`resident-r3-moe.md` §1).

**Output.** [1,1,R,2560] BF16 TILE in DRAM, the chip's partial. The demo adds the shared partial and reduce-scatters as today
(ttnn/moe.py:1880-1925).

**Numerics.** These differ from the demo by summation order and roundings:
- the score is folded into the activation before the down projection, as the resident decode does;
- the two scratch buffers are bf16;
- LoFi bf4 matmuls.

The acceptance is RP1's in the plan: per layer PCC ≥ 0.9999 and relative error ≤ 1e-2 against the demo's partial on real routing, then
Ref A' agreement, G7 and new start-up records.

## 3. The kernel's work (mirrored in `tt/slab/moe_plan.py`)

**Phase 0, dispatch** (a few cores):
- A counting sort of the 2,048 × 10 routing entries by local expert gives each expert its token rows (ascending), their top-10 slots and
  their scores.
- Then the schedule (§4): one deterministic integer longest-first assignment, so the device and the host mirror build the same work list.
- Cost: about 20 K entries and a few hundred units, tens of µs on the data-movement RISC-Vs.

**Phase A, gate/up.**
- A unit is an expert and a run of its 8 intermediate column groups. The groups are the packer's per-ring-core slices of
  [3, 2, 3, 2, 3, 2, 3, 2] tiles (`resident-r3-moe.md` §1.2-1.3).
- It reads its gate and up columns once and runs all of the expert's rows through them, in blocks of up to 128 rows.
- It writes `a = s · silu(g) ⊙ u` to an [expert, row, 640] bf16 scratch.
- The units of one expert row block share its x rows: one core reads them from DRAM and multicasts them to the others over the NOC.

**Phase B, down.**
- A unit is an expert and a run of the 8 output groups of 10 tiles. Group r is ring position r's W2 piece: per expert one contiguous
  115,200 B run in bank `ring_order[r]` (`resident-r3-moe.md` §0).
- It reads the expert's whole `a` and its W2 columns once.
- It writes `y = a Dᵀ` for its columns to a bf16 contribution buffer indexed by (token, top-10 slot).

**Phase C, combine.** Each token sums its local slots in slot order into the [R, 2560] TILE partial.

**Splitting hot experts.**
- A hot expert is first split by column runs (1, 2, 4 or 8 units), which keeps its weights read once.
- Only if a unit is still over the target at 8 runs is the expert also cut into row blocks of a multiple of 32 rows. Each extra row block
  re-reads that run's weights: a few MB per layer against 354 MB.

**Checks on the CPU** (`tt/tests/test_slab_moe_plan.py`, 7 tests):
- The units cover every (expert, column group, row) exactly once.
- A cold expert's weights are read once; a split hot expert's are read once per row block.
- The mirror of the kernel equals the oracle in float32 (relative error < 1e-4). With the two bf16 scratch buffers it is within 1e-2.
- The oracle equals the demo's own `Qwen38MoE._routed(owner=c)` on the same weights and routing.

## 4. Schedule and time on real routing

The routing is Ref A''s routing of the two 4K speed prompts, as 2,048-row windows (RP0 D4; `strata-data/probes/p1/rp0-cpu/`; the schedules: `strata-data/probes/p1/rp1-cpu/schedule-*.json`, 110 cores: `schedule-x-multicast-110.json`). Every
layer, window and chip is scheduled; the worst chip counts. The model is `CostModel`:
- 2.1 TFLOPS per core at 4 or more row tiles, the owner's 250-290 TFLOPS over 13 × 10 cores (`pp_prefill.py:97-98`), less with fewer rows;
- 384 GB/s of DRAM per chip (the resident's measured 48 GB/s per bank);
- 30 GB/s per core;
- 3 µs per unit;
- 110 cores, the measured 11 × 10 grid (RP0 D3); target 400 µs per unit.

These rates are assumptions until RP1's device numbers replace them.

| Per layer, worst chip | Median | p90 | Max |
| --- | --- | --- | --- |
| Token-expert pairs | 6,006 | 7,105 | |
| Phase A (bound by the DRAM floor; the busiest core at about 396 µs) | | | |
| Layer (A + B + C), x multicast | **1.12 ms** | 1.17 ms | 1.35 ms |
| Layer, without x multicast (every column unit reads its rows) | 1.27 ms | 1.46 ms | 1.90 ms |

- **Per slab:** about 54 ms over 48 layers with the multicast. Add the demo's existing output reduce-scatter (about 24 ms per slab
  today) and the MoE block is about **78 ms against 320**.
- **DRAM-bound everywhere:** no layer is bound by its busiest core. The weights are 0.61 ms (A) and 0.31 ms (B); the x reads, the
  scratch and the contributions are the rest.
- **What the multicast does:** it keeps a hot expert's rows from being read 8 times (246 MB per layer at the median load without it).
- **Leads to cut further, after RP1 measures:** a combine fused into phase B, and fp8 scratch.

## 5. L1 at the serving KCB (40), beside the resident

**Budget per core:**
- Worker L1 is 1,460,288 − 40 × 1,024 = 1,419,328 B.
- Less `l1_small` (24,576) leaves 1,394,752 B for the allocator per bank.
- Less the resident MTP decode's persistent L1 (68,416 B per bank: `p1-r6-bringup-2026-12-03.json` "r7_engine_bringup") leaves about
  **1.33 MB**.
- Each phase is its own program, so the demo ops' circular buffers are not alive at the same time.
- The slab's routing tensors are in DRAM (`routing_in_l1` is a one-tile-row option only, ttnn/moe.py:536-540).

| Phase | Buffers (128-row blocks; bf4 tile 576 B, bf16 2 KB, fp32 4 KB) | Bytes |
| --- | --- | --- |
| A | gate+up strip of one group held for its row blocks (80 K tiles × 6 tiles × 576) and the next unit's prefetched (2 × 276 KB); x rows K-blocked, double (2 × 4 × 8 tiles × 2 KB); fp32 accumulator [128, 192] (24 tiles × 4 KB); `a` out, double (2 × 12 tiles × 2 KB) | ~825 KB |
| B | W2 strip held (20 × 10 × 576) and the next prefetched (2 × 115 KB); `a` rows, double (2 × 4 × 20 × 2 KB); fp32 accumulator [128, 320] (40 × 4 KB); out, double (2 × 40 × 2 KB) | ~870 KB |
| C | one 32-row block's 10 slots × 10 column tiles and the sum | ~260 KB |

All fit, with at least 0.45 MB to spare at KCB 40 and 0.44 MB at KCB 48. The kernels' binaries and runtime arguments go into the kernel
config buffer (70,688 B + N KB); three small kernels per phase are far below the resident's.

## 6. The drop-in hook (demo patch, off by default)

`QWEN38_SLAB_MOE=module:function` (demo ttnn/moe.py):
- `slab_moe_hook()` imports the function once.
- `_routed_partial` sends a block slab to `_routed_partial_hook`, which calls `fn(moe, full_hidden, routing, packed_w0_w1, packed_w2)`.
- It refuses a result that is not [1,1,R,2560] BF16 TILE, and marks the partial as the block stream does.
- Without the variable, or outside a block slab, nothing changes.
- The function runs in the warm pass and while the slab trace is captured, so it may only enqueue device work.
- The no-device test is `tests/test_slab_moe_hook_no_device.py` (4 tests).
- The engine side, for RP1's serving try: `QWEN38_SLAB_MOE=slab.moe:routed_partial` in the run-config's env, with tt-strata's `tt/` on
  `sys.path`.

## 7. RP1 device steps (after the D3 gate)

1. `tt/slab/moe.py` (the three programs and their host builder) and `tt/slab/kernels/moe_{dispatch,gate_up,down,combine}.cpp`.
2. `tt/tools/slab_check.py moe`, a standalone check on the engine's mesh:
   - one layer's real experts in place, and a real slab's x and routing (saved from one demo slab);
   - against the demo's `_routed_partial_blocks` on the same inputs: PCC and relative error;
   - kernel time per phase, with the device profiler.
3. The drop-in through the engine:
   - the speed table with the drop-in against without it;
   - then new start-up records (`--repeat 2`), Ref A' agreement and G7, per the owner's rule for an early serving drop-in.

Exit (plan §3): ≤ 1.3 ms per layer plus the reduce-scatter, PCC ≥ 0.9999, relative error ≤ 1e-2, and it fits at KCB 40 and 48.

## 8. DeepSeek V4.1-Flash

The same kernel with other sizes as parameters: 384 experts top-6, hidden 5120, expert intermediate 2304, MXFP4 experts.
- Its host-tier experts come over PCIe, so one read per slab is necessary there, not an option.
- The reader of host memory is new. The schedule and the phases carry over.
