# RP1: the slab MoE (design, 2026-12-04)

Milestone RP1 of `docs/tt/prefill-redesign-plan.md`: the routed experts of a 2048-row prefill slab, each expert's weights read once per
slab, as `ttnn.generic_op` kernels from tt-strata.
- It is used first as a drop-in inside the demo's slab and later inside our own slab program (RP4).
- The CPU half is done and is below: the oracle, a mirror of the kernel's work units, the schedule on real routing, the L1 plan, and the
  drop-in hook.
- RP0's D3 gate passed. The device code, version 0, is in §9. Its first device run and the fixes after it are in §11.

Demo paths are relative to `strata-deps/tt-metal-p1/models/demos/blackhole/qwen38_flash_next/`.

## 1. What it replaces, and why it is the largest block

- **Today's path.** With the packed routing patches (`tt/patches/p1-packed-routing`) a 2048 slab calls `moe_compute` once per layer on
  all its rows, then the slab's weighted reduce in 512-row blocks (ttnn/moe.py:1023-1086, `_weighted_reduce_slab_blocks`). The
  128-row-block stream (`_routed_partial_blocks`, 16 calls per layer, each streaming nearly all of the chip's experts) is the fallback
  when one call is not admitted.
  - RP0 D1 (the serving prefill, 32K prompt, the slab at context 0, every op of the slab captured): `moe_compute` 158 ms and the combine
    (the routed partial's other ops and the local sum) 131 ms of an 833 ms slab. The collectives (all-gather, reduce-scatter: 50 ms) and
    the router and shared expert (29 ms) stay.
  - Before packed routing (the block stream) it was 605 ms of `moe_compute` per slab (`prefill-outlook.md` §2).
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
- `_routed_partial` sends every slab form (one call or 128-row blocks) to `_routed_partial_hook`, which calls
  `fn(moe, full_hidden, routing, packed_w0_w1, packed_w2)`.
- It refuses a result that is not [1,1,R,2560] BF16 TILE, and marks the partial as the stream does.
- The demo's own stream moves unchanged into `_routed_partial_stream`; the function may call it for the demo's partial (the tap of §9 does).
- Without the variable, or outside a slab, nothing changes.
- The function runs in the warm pass and while the slab trace is captured, so it may only enqueue device work.
- The patch is `tt/patches/p1-slab-moe/0001` on the `tt-metal-p1` branch after the levers; its no-device test is
  `tests/test_slab_moe_hook_no_device.py` (5 tests).
- The engine side, for RP1's serving try: `QWEN38_SLAB_MOE=slab.moe:routed_partial` in the run-config's env, with tt-strata's `tt/` on
  `sys.path`.

## 7. RP1 device steps (after the D3 gate)

1. `tt/slab/moe.py` (the three programs and their host builder) and `tt/slab/kernels/moe_{dispatch,gate_up,down,combine}.cpp`.
2. `tt/tools/slab_check.py moe`, a standalone check on the engine's mesh:
   - one layer's real experts in place, and a real slab's x and routing (saved from one demo slab);
   - against the demo's stream on the same inputs: PCC and relative error;
   - kernel time per phase, with the device profiler.
3. The drop-in through the engine:
   - the speed table with the drop-in against without it;
   - then new start-up records (`--repeat 2`), Ref A' agreement and G7, per the owner's rule for an early serving drop-in.

Exit (plan §3): ≤ 1.3 ms per layer plus the reduce-scatter, PCC ≥ 0.9999, relative error ≤ 1e-2, and it fits at KCB 40 and 48.

## 8. DeepSeek V4.1-Flash

The same kernel with other sizes as parameters: 384 experts top-6, hidden 5120, expert intermediate 2304, MXFP4 experts.
- Its host-tier experts come over PCIe, so one read per slab is necessary there, not an option.
- The reader of host memory is new. The schedule and the phases carry over.

## 9. Device code, version 0 (2026-12-04)

**Files.**
- `tt/slab/bf4_layout.py`: where every gate, up and down tile of the demo's packed experts sits (shard, block, tile; the index in a ring
  role's strip). `tt/tests/test_slab_bf4_layout.py` runs the demo's packer (`moe_compute_utils.py:589-815`) on tagged tensors under a stub
  ttnn and checks every tile, the strips and the kernels' index formulas, and that `unpack_expert` inverts the packer.
- `tt/slab/moe_work.py`: the device work lists (per core: units of phase A, B, C), the tables (gathered rows, token slots), their DRAM
  images, and a CPU mirror of the three kernels' arithmetic. Tests: `tt/tests/test_slab_moe_work.py` (cover, L1 limits, mirror = oracle,
  images, determinism, real routing windows).
- `tt/slab/kernels/moe_{a,b,c}_{reader,compute,writer}.cpp` and `moe_common.hpp`: run-time-compiled kernels, every tt-metal API cited
  file:line in the sources.
- `tt/slab/moe.py`: `SlabMoe`, the three programs (`ttnn.generic_op`, one MeshProgramDescriptor over the 1 x 4 mesh), the scratch buffers
  and the upload of the per-chip tables. `tt/tests/test_slab_moe_device_contract.py` builds the programs against a fake ttnn and checks
  that every kernel gets the circular buffers, named compile-time args and runtime args it reads, that the kernels' constants equal the
  host's, and that the circular buffers fit.
- `tt/slab/moe_tap.py` and `tt/tools/slab_check.py` (`synthetic`, `moe`): the device checks. The demo patch is
  `tt/patches/p1-slab-moe/0001` (the hook of §6).

**What version 0 does, against §3:**
- x is untilized once per layer (`ttnn.untilize` to ROW_MAJOR, 21 MB of DRAM traffic) so that a unit can gather token rows as whole
  1,280 B pieces; the compute tilizes them.
- No x multicast yet. A phase A unit holds its rows' x in L1 (up to 3 row tiles, 480 KB) for its run of roles, so x is read once per unit;
  a hot expert is cut into row blocks of at most 3 tiles (phase B: 8), and each block reads the weights again.
- The score is folded in phase A on the SFPU: a = s · silu(G x) ⊙ (U x), fp32 DEST, then bf16 into the scratch.
- Phase B untilizes its output in the packer (`pack_untilize_dest`), so the writer scatters 640 B rows to the contribution buffer.
- Phase C sums a token's slots in slot order in fp32 (row-major data, element-wise) and tilizes the sum.
- The work lists are built on the host from the routing read back. That is enough for `slab_check`; the drop-in inside the demo's traced
  slab needs them built on the device: phase 0, §10.

**L1** (circular buffers per core, `tt/slab/moe.py` CbPlan): A 1,148,928 B with 3 row tiles of x (1,315,072 B with 4), B 603,136 B,
C 758,784 B, against about 1,326,336 B free at KCB 40 beside the resident (§5).

**Time on paper** (`moe_work.summary`, the worst chip of each 2048-row window of RP0 D4's routing, 96 layer windows; DRAM-floor bound,
the per-core loads are below the floor):

| DRAM per chip | x row tiles in A | Layer median | p90 | max |
| --- | --- | --- | --- | --- |
| 400 GB/s | 3 | 1.34 ms | 1.44 | 1.73 |
| 400 GB/s | 4 | 1.29 ms | 1.38 | 1.64 |
| 450 GB/s | 3 | 1.20 ms | 1.28 | 1.55 |
| 500 GB/s | 3 | 1.08 ms | 1.15 | 1.40 |

Bytes per layer at the median: A 314 MB (the weights of about 107 used experts, 197 MB, plus hot experts' row blocks, x and the a
scratch), B 161 MB, C 41 MB, the untilize 21 MB. So version 0 meets 1.3 ms only if the chip's DRAM gives more than about 410 GB/s; the
device run measures it. The levers after that, in order of bytes: x multicast and larger A row blocks (fewer re-reads), a combine fused
into phase B (the 60 MB contribution round trip).

**Device checks** (`tt/tools/slab_check.py`; the lead's script runs them in this order). Each is one layer and hang-safe on the host side:
the first run goes phase by phase, each synchronized under a watchdog (300 s, JIT compiles included), and so does every timing trace; a
step past its budget is named in the log and the tool exits 4 before the script's KILL timeout. The kernels have no bounded waits of their
own (tt-metal's circular-buffer waits block).
1. `synthetic`: the mesh as the engine opens it, 16 random experts per chip in the demo's own packing and placement, a 2048-row routing with
   a 600-row hot expert. Per chip: the a scratch, the contributions and the partial against the mirror on the device's own BF4 values,
   and the partial against the fp32 oracle. It isolates the kernels from the model and fails fast.
2. `moe`: the serving engine in-process with the tap; one request of code-review-4000-r0. On layer 24's real slab: our partial against
   the demo's (PCC >= 0.9999, rel <= 1e-2) and the oracle, the demo's stream repeated on the tapped inputs (bit-equal), and the traced time
   per layer, ours (untilize + A + B + C, each alone too) and the demo's stream (`_routed_partial_stream`), against 1.3 ms; then 4 row
   tiles of x in A for comparison.

## 10. Phase 0: the dispatch on the device (2026-12-04)

The tables and lists of §9 built from the routing on the device, so that no host read sits between the router and the kernels: the drop-in
can run inside the demo's slab trace.

**The spec is `moe_work.build`, made integer.** The cost model is in nanoseconds with integer division (`Rates`: 400 and 25 B/ns, 6,990 ns
per gate/up row tile and intermediate tile, 8,738 per down row tile and role, 2 µs per unit), the sums stay below 2^32 (asserted), the sort
order is total (cost descending, then the unit's words), and longest-first assignment breaks ties by core index. A gate/up or down unit now
carries `nvalid`, its real rows (only an expert's last row tile is partial), so padding rows need no table entries: phase A gathers zero rows
past `nvalid`, and phase B's writer skips them without reading the rows table (it issues no NOC reads at all). A rows-table entry is
16 B, [token, score bits, 0, 0]: one aligned NOC write per pair (Blackhole DRAM writes align to 16 B, noc_parameters.h:380).

**The kernel** (`kernels/moe_dispatch.cpp`, the algorithm in `kernels/moe_dispatch.hpp`): one data-movement kernel (RISCV_0, NOC 0) on
1 + R / 128 cores per chip, per-chip programs (the chip's index is an argument).
- Worker k reads its 128 tokens' routing rows, counts its local pairs per expert and the largest local slot count of each row tile, writes
  that 576 B report into the leader's L1 and increments the leader's semaphore.
- The leader sums the reports, takes each used expert's first gathered row tile and every worker's bases (where its rows of each expert
  start: the experts' earlier workers' counts), writes them into each worker's L1 and increments its semaphore.
- Each worker places its pairs (16 B entries straight to DRAM) and writes its 4 token-table pages, while the leader builds phase A's, B's
  and C's units (heapsort, a heap of cores for the longest-first assignment, a bucket pass per core) and writes every core's list page.
- A status word: 1 done, 2 a phase's units overflowed the leader's buffer (3,072 units; the worst case at 2,048 rows is 384 phase A blocks
  x 8 roles), 3 a list overflowed its page. On 2 or 3 every list says 0 units.
- Hang safety in `slab_check`: the dispatch's first run is bounded like the phases'.

**Checks on the CPU.** `tt/tests/test_slab_dispatch.py` compiles `moe_dispatch.hpp` with g++ in a harness that runs it in the kernel's
order (workers count, the leader takes bases, the workers place, the leader builds the lists) and compares rows, token table and every
list page word for word with `moe_work.build`: synthetic routings at 256, 512 and 2,048 rows, a chip with no pairs, and 2,048-row windows
of three real layers on all four chips. The kernels are syntax-checked against stub headers of the API on the host (not a tt-metal build).

**On the device** `slab_check --dispatch device` (the default) runs phase 0 on the routing tensors, compares its tables and lists with the
host's word for word (`dispatch` in the report), then the phases on the device's tables; its time is phase `D` in the timing.

**The drop-in** is `slab.moe:routed_partial` (`QWEN38_SLAB_MOE`, the hook of §6): per mesh and slab rows one `SlabMoe` with persistent
scratch and tables, built at the first call (the eager warm pass); each call enqueues D, X, A, B, C and returns a new partial, which the demo
frees as it frees its own; the untilized x is freed after phase A (an allocation inside the capture, as the demo's own temporaries).

**Rebased on §11's fixes.** The units and lists are unchanged by them: the role rotation is the kernels' own (a function of the core's
slot), the score compensation and the probes are compile-time args of phases A and B. The measured compute costs of `slab_check`'s
calibrated schedule (§11.3) enter the dispatch as `a_tile_ns` and `b_tile_ns`, its compile-time args, so the calibrated dispatch is a
second program, checked word for word like the first.

## 11. The first device run and the fixes (2026-12-04)

**Run 1** (the lead's queue128, 2026-12-03 23:00 UTC; `strata-data/probes/p1/rp1-syn/`, `rp1-moe/`; AICLK 1350 MHz, 52-58 C):
- `synthetic`: the kernels ran on all 4 chips, no hang. The partial against the exact mirror: rel 0.0107; against the fp32 oracle: rel
  0.0104, PCC 0.99998. The same on every chip. Per layer 1.659 ms: X 0.059, A 1.090, B 0.367, C 0.148.
- `moe`: refused on the host before any comparison: `GenericOpDeviceOperation: program cache miss occurred, but cache misses are
  forbidden`.

### 11.1 The cache-miss refusal

- The serving chain forbids program-cache misses after its warm pass (demo `tools/qwen38_chat_session.py:3145-3146`). Only the chain's
  close allows them again (`:3580-3582`). A miss then throws (`ttnn/api/ttnn/device_operation.hpp:422-424`).
- `slab_check moe` runs after the engine's request, so its own programs were new.
- Fix: `MissGuard` in `tt/tools/slab_check.py`, through `MeshDevice.set_program_cache_misses_allowed`
  (`ttnn/core/distributed/distributed_nanobind.cpp:386-391`):
  - misses are allowed while the tool compiles and warms its programs, and while it reruns the demo's stream;
  - they are forbidden around every timed trace, as the engine runs its traces;
  - at the end the engine's state is put back.
- generic_op's cache key covers the kernels, their compile-time args and circular buffers, not the runtime-arg values
  (`ttnn/cpp/ttnn/operations/generic/device/generic_op_device_operation.cpp:52-131`). So a compiled program is a hit with new tensor
  addresses.
- Serving does not change. The drop-in's programs compile in the demo's warm pass, before the guard closes.

### 11.2 Where the error comes from, and the gate

**The cause is LoFi, not the kernels.**
- LoFi multiplies the FPU's SrcB operand with its hidden bit and its 6 top mantissa bits (tt-metal
  `tech_reports/matrix_engine/matrix_engine.md:64-71`). SrcB is in0: x in phase A, a in phase B.
- bf16 has 7 mantissa bits, so the last one is dropped, toward zero. The bf4 weights in SrcA are exact.
- A CPU model of the kernels with this truncation reproduces the device (`moe_work.mirror(srcb_trunc=True)`):
  - The model uses the device's BF4 values, made again from tt-metal's host bfp4 conversion
    (`tt_metal/impl/data_format/blockfloat_common.cpp:28-48`, `:239-334`).
  - Check of those values: the exact mirror against the oracle is 0.002873 in the model and 0.002869 in the device report.

| Synthetic case, chip 0 | Device | Model: LoFi, the packer rounds to nearest | Model: the packer truncates |
| --- | --- | --- | --- |
| a scratch against the exact mirror (rel) | 0.00776 | 0.00775 | 0.0101 |
| contributions against the exact mirror | 0.01075 | 0.01075 | 0.0157 |
| partial against the oracle (rel, PCC) | 0.0104, 0.9999823 | 0.0106, 0.9999824 | 0.0178 |

What the model shows:
- The bf16 scratch costs 0.0029 against the oracle; LoFi's truncation is the rest.
- HiFi2 adds only SrcA's low bits, and the weights have none, so it gains nothing.
- HiFi3 adds SrcB's low bits: exact products, at three FPU passes instead of one.
- Exact products in phase A only would give 0.0050; in phase B only, 0.0079.

**A free fix: the score compensation.**
- 70% of the LoFi error's square is a plain scale. The truncation lowers each product by 2^-8 / (2 ln 2) = 0.282% on average, for
  log-uniform mantissas (measured: 0.2816% on x and 0.2819% on a).
- Three such products meet in a contribution: G x through silu, U x, and the down projection.
- So phase A multiplies the score by (1 - 0.00282)^-3 = 1.00851 on the SFPU: one `mul_unary_tile` per row tile and role
  (`eltwise_unary/binop_with_scalar.h:61`). The constant is `moe_work.SCORE_COMP`; it is on by default at LoFi and HiFi2.
- Model: rel 0.0106 -> 0.0059. The best possible plain scale gives 0.00594. PCC does not change: it cannot see a scale.

**The demo's own error.**
- `moe_compute` runs at its defaults: LoFi, and `fp32_dest_acc_en` False (`moe_compute_nanobind.cpp:123-124`, `:283-284`). The demo
  passes neither (`ttnn/moe.py:919-940`).
- So its matmul's running sum also sits in a bf16 DEST. Model: 0.020-0.026 from the oracle (the sum rounded every 32 or 16 K values).
- Ours against the demo's would then be about 0.021 with PCC about 0.9998, even with ours the more accurate.
- The plan's "against the demo's output PCC >= 0.9999, rel <= 1e-2" therefore cannot be met by a better kernel. `slab_check moe` now
  reports the demo's partial against the oracle next to ours, so the device measures it.

**Recommended RP1 accuracy gate** (`slab_check moe`, per chip, on the real slab):
1. `verdict_accuracy`: ours no further from the fp32 oracle than the demo's partial (relative error and PCC), and PCC(ours, demo) >=
   0.999. A wrong row, expert or slot falls far below 0.999.
2. `verdict_vs_oracle`: the plan's numbers against the oracle instead of the demo: PCC >= 0.9999 and rel <= 1e-2. The model expects
   0.006 with the compensation and 0.0104 without it.
3. `verdict_model`: the kernels against the model of their own arithmetic, rel <= 4e-3 and PCC >= 0.99999 (the kernel check; bf16
   rounding flips and the SFPU's silu are the rest).

After that, as the plan says, Ref A' agreement, G7 and new start-up records decide.

### 11.3 Speed

Per phase, the design's estimate (`moe_work.summary`, chip 0's bytes at 400 GB/s) against run 1:

| Phase | MB (chip 0) | Estimate, ms | Measured, ms | Achieved GB/s |
| --- | --- | --- | --- | --- |
| X | 21 | 0.052 | 0.059 | 356 |
| A | 182 | 0.455 | 1.090 | 167 |
| B | 89 | 0.223 | 0.367 | 243 |
| C | 39 | 0.097 | 0.148 | 261 |

**A cause found on the CPU: one DRAM bank at a time.**
- Every expert keeps role r's weights in DRAM bank ring_order[r], and every core walked its roles from role_lo.
- In a model where each core reads one strip per step, the busiest bank had 4.7x its fair share of readers in A and 2x in B on the
  synthetic case.
- On real routing (RP0 D4) it was 8x in A, where every unit is a full run: all 110 cores read one bank, step after step.
- Fix, the role rotation: a core starts its run at role_lo + (slot + slot / 8) mod the run's length (`kernels/moe_common.hpp`
  `unit_role`). The busiest bank then has 1.02-1.05x its share in A and 1.11-1.20x in B, on real and synthetic routing. It is free.
- Plain `slot` would tie a run's start to the slot's parity: the longest-first assignment puts an expert block's role runs on
  neighbouring slots. `tt/tests/test_slab_rp1_fixes.py` measures the spread.

**Still to measure: is A or B then compute-bound?**
- A's busiest core does 9,600 tile products (32 x 32 x 32). If it was compute-bound in run 1, that is 113 ns each, or 153 cycles at
  1350 MHz; LoFi's peak is 16.
- B's busiest core has 4,000: 92 ns each, if B was compute-bound.
- `slab_check` therefore times probes of A and B (named compile-time arg `probe`): `nomath` (the data movement alone), `noreads` (the
  compute alone) and `floor` (both off), and `rot0` (the rotation off).
- It also rebuilds the schedule with the compute rates `noreads` measured (`calibrated`). The partial must stay equal bit for bit.
- On real routing the default rates leave B's busiest core at 8,000 tile products against a mean of 3,500. With measured rates it gets
  4,000-4,800, for 12-40 MB more reads. A's mean core has 7,000-8,000 products, so a schedule cannot take A below that.

**Bytes on real routing** (the worst chip of each 2048-row window, RP0 D4; MB per layer, median / p90):

| X | A | B | C | Total |
| --- | --- | --- | --- | --- |
| 21 | 319 / 349 | 163 / 180 | 43 / 47 | 544 / 586 |

- A's weights are 265 MB: 197 for reading each used expert once, plus 68 for the hot experts' row blocks, each re-reading the weights.
  x is 43 MB and the a scratch 11 MB.
- At 400 GB/s that is 1.36 / 1.47 ms per layer; at 450 GB/s, 1.21 / 1.30.

**Expected after the fixes** (real routing, worst chip):
- If the phases reach 380-420 GB/s: X 0.05, A 0.76-0.84, B 0.39-0.43, C 0.10-0.11 ms, so 1.30-1.44 ms per layer. The 1.3 ms exit needs
  about 420 GB/s, or fewer bytes.
- If A is compute-bound at run 1's ~110 ns per tile product, A stays near 0.8-0.9 ms whatever its reads. The next lever is then A's
  compute (larger matmul blocks per DEST), not its bytes.
- The next levers in bytes:
  - `mt_a` 4: -23 MB. It fits at KCB 40 with 11 KB to spare; `also_mt_a` measures it.
  - Hot experts by role runs before row blocks: up to -68 MB.
  - The combine fused into phase B: -86 MB.

### 11.4 The next device runs

`rp1-fix.sh`, after this change; the lead's guarded pattern (`rp1-common.sh`):
1. `synthetic` (start below 53 C): `verdict_kernels` must pass (the go/no-go for step 3). Also reported: `verdict_model`, the oracle
   error with the compensation, the timing, the probes, the rotation off, and the calibrated schedule.
2. `synthetic --fidelity HiFi3 --variants ''`: the price of exact products, in error and in time.
3. `moe` on layer 24 (start below 50 C): the miss guard (`engine_forbids` true), the demo's stream repeated bit-equal, then:
   - the three verdicts of §11.2, and the partial without the compensation against the oracle;
   - ours against the demo's stream per layer, the achieved GB/s, the probes and `bounds`;
   - the calibrated schedule, and `mt_a` 4.

   The go/no-go for 2a is `ms.ours.total` (or `calibrated.ms.total`) against 1.3 ms, with `verdict_accuracy`.

## 12. Run 2 and the read paths (2026-12-04)

**Run 2** (queue132, `strata-data/probes/p1/rp1f-{syn,hifi3,moe}/`), layer 24's real slab of code-review-4000-r0:
- Accuracy, per chip: ours against the oracle rel 0.0051-0.0052, PCC 0.99999; the demo's 0.057-0.060, PCC 0.99955; ours against the
  demo's PCC 0.99954; without the score compensation 0.0092. The synthetic case: 0.0059 (LoFi), 0.0029 (HiFi3, 1.78 ms against 1.46).
- Time: 2.25 ms per layer against the demo stream's 6.41. Per phase:

| Phase | MB (worst chip) | ms | GB/s | Rotation off | nomath | noreads | floor |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 308 | 1.479 | 208 | 1.631 | 1.344 | 0.253 | 0.061 |
| B | 159 | 0.597 | 267 | 0.670 | 0.563 | 0.263 | 0.211 |

  X 0.070, C 0.172 (231 GB/s). The calibrated schedule: 2.24 ms. `mt_a` 4 does not fit inside the serving engine: its circular buffers
  would end at 1,468,608 B, above an L1 buffer at 1,392,512 B (the resident's), so phase A has about 90 KB of L1 left at most.
- So A and B are bound by their data movement, not their compute, and they read at 230-280 GB/s, against the 384-424 GB/s of the
  resident's streamers (48-53 GB/s per bank; `qb2-regen-lessons.md` L5).

**The read paths** (`kernels/moe_read.hpp`, named compile-time args `rd_mode`, `rd_pkt`; default 0, the run-2 path):
- 0: `noc_async_read` per contiguous run on the reader's NOC (NOC 1); one barrier per strip.
- 1: one-packet reads of `rd_pkt` bytes with a preset state, on transaction ids: the weights under one id, the activations under another,
  so a unit's first strip stays in flight while its x rows (A) or a tiles (B) are read.
- 2: as 1, the packets alternating between NOC 0 and NOC 1, as the resident's streamers read. A bank has a different endpoint per NOC
  (`tt_metal/soc_descriptors/blackhole_140_arch.yaml:11-36`), so this uses two endpoints and both NOCs' links. The A and B writers issue
  no NOC reads (the rule after incident 3; `tt/tests/test_slab_rp1_fixes.py` checks it).
- The probes now also split the reads: `kProbeNoXReads` (4: no activation reads) and `kProbeNoWReads` (8: no weight reads).
- `slab_check --variants` takes inline specs (`rd_mode=2:rd_pkt=11520:probe=1`). A variant without a probe computes the real partial,
  which must equal the default's bit for bit (`equal_default`).
- `rp1-readpath.sh` measures them: nomath across the read paths, its split into weights and activations, and the real runs.

**The 2a slab with this MoE** (plan §2 estimates at context 0; only the MoE is measured):
- Non-MoE parts: 112-175 ms. The SP ↔ TP switches are measured since: 29.2 ms on the line, 17.7 on the 2D torus (the ring probe).
- MoE: 2.25 ms × 48 + the MTP layer + the reduce-scatter (about 24 ms): about 134 ms. Slab: 246-309 ms.
- Against the stop line (16 slabs × 1.09 × 1.05 at 32K; 2 slabs + 70 ms at 4K; 1 slab + 70 ms at 1K): 32K 5,790-7,280 tok/s (line 5,692),
  4K 5,960-7,290 (4,825), 1K 2,690-3,240 (1,578). At the upper estimate 32K keeps only about 2%.
- The MoE may take up to 2.4 ms per layer with the upper non-MoE estimate, 3.7 with the lower. At about 380 GB/s for A and B (about
  1.47 ms per layer) the slab is 207-270 ms.

## 13. Phase D's time (2026-12-04)

**Run 3** (queue132, `strata-data/probes/p1/rp1d2-{syn,moe}/`): the dispatch's tables and lists equal the host's on every chip (default and
calibrated rates), and the partials are unchanged. But phase D takes 0.78 ms (synthetic) and 0.82 ms (layer 24's real slab): 3.06 ms per
layer with D against 2.25 without. The target is about 0.1 ms.

**Where it goes, on paper.** The leader's serial part after the bases:
- heapsort of each phase's units with six-word compares: about 140 (A), 125 (B) and 320 (C) units, some 10,000 compares in all;
- `phase_units` re-evaluating the same unit costs about 3 times per block and once per unit;
- 330 list pages written through two alternating buffers, with a flush before every page.

**What changes** (named compile-time args of `moe_dispatch.cpp`, each 1 by default; 0 is the first version's way):
- `dsort`: a stable LSD radix sort on the cost's bytes, descending (`sort_units_radix`). The ties keep the emission order, which is the
  ascending word order heapsort's `before` gives, so the order is the same.
- `dcost`: the unit costs through a table by (row tiles, role run), filled on first use (`CostTable`).
- `dpack`: each phase's list pages encoded into one packed region (80 KB) and written with no flush between pages, one flush per phase.
- Marks: every dispatch core keeps the wall clock (AICLK ticks) at its steps and writes them to its page of a marks tensor. The leader:
  reports in, bases written and sent, and per phase units built, sorted, assigned, pages issued. A worker: routing read, counted,
  reported, bases in, placed, written. `slab_check` reports each step in µs (`dispatch.marks_us`).
- `slab_check --dispatch-variants` runs phase D with other switches (`dsort=0:dcost=0:dpack=0`, ...): each is checked word for word
  against the host's lists and timed alone.
- The CPU harness (`tt/tests/test_slab_dispatch.py`) builds the same lists word for word with every switch.
- The scratch circular buffer grows from 160 to 256 KB on the 17 dispatch cores: D is its own program.

**Next, after the marks:** the workers' 16 B row-table writes, one per pair (about 340 per worker), can go as one write per run of an
expert's rows. Phases B and C's lists can be built on two more cores in parallel with A's.

## 14. The read sweep and phase B's writes (2026-12-04)

**The read sweep** (queue134, `strata-data/probes/p1/rp1r-{syn,moe}/`; layer 24's real slab, ms with the plan's GB/s). Every real variant
gives the default's partial bit for bit.

| Variant | A | B |
| --- | --- | --- |
| rd_mode 0 (run 2's path) | 1.476 (209) | 0.572 (279) |
| nomath, rd_mode 0 | 1.343 | 0.565 |
| nomath, rd_mode 1 | 1.360 | 0.579 |
| nomath, rd_mode 2 | 0.926 (333) | 0.497 (321) |
| nomath, rd_mode 2, 11,520 B packets | 0.904 (341) | 0.494 (323) |
| nomath, rd_mode 2, weights only | 0.763 | 0.452 |
| nomath, rd_mode 2, activations only | 0.115 | 0.205 |
| nomath, rd_mode 2, rotation off | 1.026 | 0.635 |
| real, rd_mode 2 | 0.998 | 0.594 |
| real, rd_mode 2, 11,520 B packets | 0.987 | 0.579 |

- Both NOCs fix A's reads: 1.476 -> 0.987 ms. The transaction ids alone (rd_mode 1) give nothing. `rd_mode` 2 with 11,520 B packets is
  now the default: about 1.79 ms per layer instead of 2.24 (X 0.062, C 0.163).
- A real sits 0.083 ms above its nomath: in a phase's tail, with fewer cores reading, a core's compute for a role (about 43 µs for 3 row
  tiles) is longer than its next strip's read. Another strip slot would cost 276 KB of L1; inside the serving engine phase A has about
  90 KB left (the `mt_a` 4 clash, §12). So A's next lever is its bytes: the 68 MB of hot experts' row-block re-reads (x multicast, §9).
- B: its floor (no reads, no math) is 0.196-0.211 ms: the writes. A slot's 32 rows go as 32 writes of 640 B (the contribution rows), the
  busiest core holds 40 slots (1,280 writes, about 150 ns each) against a mean of 17, and B real is 0.085 ms above its nomath.

**This change:**
- `wr_noc2` (A and B writers, default 0 until measured): the writes alternate between NOC 0 and NOC 1. A core's reader issues no writes,
  and the two RISC-Vs use different command buffers of a NOC (reads the read buffer, writes the write buffer;
  `tt_metal/hw/inc/internal/dataflow/dataflow_cmd_bufs.h:20-30`, `noc_nonblocking_api.h:64-70`), so the writer may write on the reader's
  NOC.
- Probe `kProbeNoWrites` (16): the writers pop their slots unwritten, so B's write cost inside a full run is measured (full - nowrites).
- The balance of B: the default rates (25 GB/s per core) make a unit's cost its compute, so the longest-first assignment balances the
  compute and leaves the busiest core 40 slots (2.25 MB) against a mean of 17 (1.4 MB). `moe_work.calibrated_bytes` sets the DRAM rates
  from the nomath probe (each core's share, about 3 GB/s; the chip's, about 320): a unit's cost is then its bytes. On RP0 D4's real
  routing that takes B's busiest core to 28-36 slots for 4-9% more bytes (the `a` tiles read once more per split).
  `slab_check --rates-variants` builds the schedule with other rates (k=v over `moe_work.Rates`), checks the partial bit for bit and
  times it; `calibrated` now takes both the compute (noreads) and the DRAM (nomath) rates.
- Not in this change: a contribution layout of (row tile, role) blocks, one 20 KB write per slot instead of 32 of 640 B. Phase C would
  then read by role (320 columns, 8 chunks instead of 5); the dispatch's C units change with it. It waits for this change's numbers.

## 15. Phase D, version 2: three builders (2026-12-04)

**The marks of version 1** (queue135, `strata-data/probes/p1/rp1d3-*/`; layer 24's real slab, chip 0, µs; the other chips within a few):
- The lists equal the host's in every variant. D: 0.813 ms with every switch off, 0.655 with the new defaults; the radix sort is the whole
  gain (about 0.15 ms), the cost table and the packed pages none.
- The leader: 644 µs, spread over every step: reports 27, bases 74, then per phase units / sorted / assigned / pages: A 30 / 46 / 59 / 25,
  B 27 / 43 / 53 / 23, C 6 / 68 / 127 / 35. The slowest worker: 152 µs, 80 of them waiting for its bases.
- On the data-movement RISC-V every L1 access costs several cycles, so no single step is the cost: the leader's sequence is.

**Version 2** (`kernels/moe_dispatch.cpp`):
- Three builders, logical cores 0, 1, 2: phase A's lists, phase B's and phase C's, in parallel. Workers on cores 3 ...
- Each worker writes its report into every dispatch core's L1 (the same offset on all) and increments each one's semaphore. Every core
  sums the reports itself: the builders their totals and first tiles (C its row tiles' slot counts), each worker its own bases (the
  first tiles and the earlier workers' counts). The leader's 74 µs bases step and the workers' 80 µs wait go.
- `lpt_fast` (switch `dlpt`, default on): the same assignment as `lpt`. The first `cores` units go to cores 0, 1, ... directly (all
  loads are 0 then); the rest through a heap of packed keys, load << 8 | core, one 64-bit compare instead of two loads through an index.
- Phase C's units sorted by a counting sort over their 10 plane counts (with `dlpt`): their cost grows with the planes, so the order is
  the radix sort's.
- Status: builder A writes [status, row tiles] at word 0 of the status page, B its status at word 4, C at word 8. An overflow (which
  the cap rules out at 2,048 rows) now empties only that phase's lists.
- The CPU harness builds the host's lists word for word with every switch (and with fewer units than cores, and with measured rates).

**Expected** (from version 1's marks): the slowest worker about 45 µs to report (routing 8, count 20, the report to 19 cores), then
each builder: totals about 28, then A about 30 + 46 + 15 + 25, B about 27 + 43 + 15 + 23, C about 6 + 5 + 25 + 35. D about 0.19 ms
against 0.65; the workers about 0.13 ms in parallel. Next after its marks: A's and B's sorts (46 and 43 µs: the radix sort's 256-entry
passes dominate at 140 units; a counting sort by cost rank over the few distinct (row tiles, role run) costs would cut it).

**Hiding D in our slab program (RP4).** D needs only the routing; the shared expert needs only x. So D could run beside the shared
expert, on its own cores:
- With sub-devices, as `deepseek_v3_d_p`'s `overlap_shared_expert_with_dispatch` and `minimax_m3/tt/moe/shared_overlap.py:1-25` do (a
  dispatch strip of the grid's top rows, the shared expert on the rest). But ttnn forbids loading or clearing a sub-device manager inside
  a trace capture, so the trace splits at every load and clear (`deepseek_v3_d_p/utils/sub_device_trace.py:7-14`): two splits per
  layer, 96 trace segments per slab with host steps between them, and each load or clear drains the device. Not for us.
- Better: one program holding both D's kernels (its 19 cores: two strip rows of 11 and 8) and our own shared-expert kernels (the other
  91 cores). A program's circular buffers are per core range, so D's 256 KB scratch sits only on its cores. Then D costs nothing while
  it is shorter than the shared expert on 91 cores, and the shared expert loses 17% of its cores. Today the demo's router and shared
  expert take 0.6 ms per layer (`moe.router_shared`, 28.6 ms per slab, §1 of the plan); 2a's estimate is 0.2-0.3 ms per layer. D version
  2 at about 0.19 ms would hide under it.
- Until RP4, in the drop-in, D runs in series: about 0.19 ms per layer, 9 ms per slab.

## 16. The writes: contribution blocks (2026-12-04)

**The write sweep** (queue136, `strata-data/probes/p1/rp1b-{syn,moe}/`; layer 24's real slab, rd_mode 2 by default; every real variant
bit-equal): 1.758 ms per layer (X 0.062, A 0.979, B 0.569, C 0.162; the demo 6.41).

| Variant | A ms (GB/s) | B ms (GB/s) |
| --- | --- | --- |
| no writes (probe 16) | 0.849 (363) | 0.338 (472) |
| reads only (probe 17) | 0.697 (442) | 0.310 (514) |
| wr_noc2, real | 0.951 | 0.482 |
| wr_noc2, nomath | 0.841 | 0.447 |

- The reads reach 442-514 GB/s: the bank rate. The handshakes cost nothing (probe 19). What is left is the writes (A 0.13 ms, B 0.23,
  0.09 with wr_noc2) and the compute's overlap. wr_noc2 is now the default (about 1.65 ms per layer).
- The byte-balanced schedules (calibrated, core 3 / chip 330, core 4 / chip 360) gave 1.73-1.76 ms, and B's busiest core kept 40 slots.
  Why: with the default rates the busiest core holds one unsplit unit, an expert block of 5 row tiles and all 8 roles (40 slots), whose
  modelled cost (its compute) stays under the split target (the phase's DRAM floor). With byte costs the big units do split, into runs
  of 4 roles (B's bytes 159 -> 164 MB, the re-read `a` tiles), but at about 360 µs each against a fair share of about 445 µs a core still
  takes two of them (680 µs, 36-40 slots): the units are too large for the longest-first assignment to balance. Smaller units (a lower
  target) would balance the slots for more `a` re-reads; with one write per slot (below) a slot costs little, so this waits.

**The contribution blocks** (`kernels/moe_common.hpp` `contrib_page`):
- The contribution buffer holds (row tile, role) blocks: block (g, role) is the 32 gathered rows of row tile g for the role's 320
  output columns, row-major [32, 320] bf16, 20,480 B, one DRAM page: page g * 8 + (role + g) mod 8, so a role's blocks sit in all 8
  banks.
- Phase B writes a slot (a role's 10 output tiles of a row tile, already row-major from the packer) with one 20,480 B write instead of
  32 writes of 640 B. An expert's padding rows are written too; phase C never reads them.
- Phase C's units become one role each (`C_TILES` 10, `C_CHUNKS` 8: 512 units at 2,048 rows instead of 320): per token and plane one
  640 B read at row q mod 32 of block (q / 32, role), then the sum of 10 tiles (passes of 4, 4 and 2 in DEST) and their tilize. Its
  circular buffers shrink (the planes slot from 2 x 160 to 2 x 100 tiles).
- Phase C's reader read over both NOCs (with rd_mode 2) and its writer wrote over both (with wr_noc2). The first device run hung in
  phase C: §17 has the cause and the fix (C's two-NOC reads and writes are now their own switches, off by default).
- The dispatch's combine units follow (`kChunks` 8, a plane 20,480 B); the harness checks them word for word. Every element's
  arithmetic is unchanged, so the partial is the same bit for bit as with the row layout. `moe.contrib_rows` turns the device's blocks
  back into rows for `slab_check`.
- Expected: B's write cost (0.23 ms, 0.09 with wr_noc2) down to the 20 KB writes' share of the DRAM (43 MB in large writes, about 0.1 ms
  under the reads); C about the same bytes in more, smaller reads.

## 17. The phase C hang and the two-NOC waits (2026-12-04)

**What happened** (queue138, `docs/incidents/2026-12-04.md`): the first run with the blocks finished phases X, A and B and hung in phase
C. The watchdog named it and the chips were reset.

**The cause** (found on the CPU, from the pinned tree):
- C's reader waited for its two-NOC reads with the plain barrier on both NOCs: `noc_async_read_barrier(other NOC)`. That wait never
  finishes on the other NOC.
- A plain wait compares the NOC's status counter with the RISC-V's own count of its requests: `NIU_MST_RD_RESP_RECEIVED ==
  noc_reads_num_issued[noc]` (`ncrisc_noc_reads_flushed`, `tt_metal/hw/inc/internal/tt-1xx/blackhole/noc_nonblocking_api.h:599-601`;
  the writes: `:728-730`, `:750-752`).
- The status counter is one per NOC and core. It counts the requests of both RISC-Vs since reset.
- The firmware sets the RISC-V's count to the counter only for the kernel's own NOC: `noc_local_state_init(NOC_INDEX)` at kernel
  start (`tt_metal/hw/firmware/src/tt-1xx/ncrisck.cc:60-62`, `brisck.cc:66-68`); BRISC's firmware also syncs only `noc_index`
  (`brisc.cc:602-609`).
- An NCRISC kernel keeps its own counts, zero at start (`ncrisck.cc:32-36`). C's reader runs on NCRISC (NOC 1). Its count on NOC 0
  starts at zero, while NOC 0's counter holds every read of the core so far. They never match: the hang.
- A and B never hit it: their two-NOC reads (rd_mode 2) wait per transaction id (`moe_read.hpp`, since §12).
- The same flaw sits in the two-NOC writes (wr_noc2) of all three writers. They run on BRISC (NOC 0) and waited with the plain write
  barriers on NOC 1. BRISC's count for NOC 1 carries what earlier kernels left. It matched in our runs because no kernel on those cores
  wrote on NOC 1 from NCRISC since the last sync (our readers never write). After a demo op whose NCRISC writes on NOC 1, it would not
  match, and phase A or B would hang. That would hit the drop-in in serving.
- The circular buffer counts of C were checked too and agree: the reader pushes 100 tiles per unit and compute pops 100; compute packs
  10 tiles in passes of 4, 4 and 2 and the writer waits for 10; CB 1 holds 2 x 100 tiles, CB 2 2,688 B, CB 3 10 tiles, CB 16 20.

**The fix** (`kernels/moe_read.hpp` `RowReads`, `kernels/moe_write.hpp` `Writes`):
- Two-NOC traffic is only ever waited for per transaction id. A transaction-id wait reads the NOC's outstanding count of that id
  alone (`noc_nonblocking_api.h:603-605`, `:754-762`). It is zero when that id's requests are done, whatever happened before.
- The ids are the core's own: the readers use 1 and 2, the writers 3. Reads and writes share the per-id counters
  (`NIU_MST_REQS_OUTSTANDING_ID`, `noc/noc_parameters.h:107-108`). Each two-NOC path resets its id on both NOCs at start and puts id 0
  back on the command buffers at the end (as the deepseek prefill combine's writer does, `writer_untilize.cpp:363`).
- The two-NOC writes go as one-packet writes with the id (`noc_async_write_one_packet_with_trid`, `dataflow_api.h:2632`, at most 16 KB
  per packet): B's 20 KB block is two packets. The waits are `noc_async_write_flushed_with_trid` (`:2782`) and
  `noc_async_write_barrier_with_trid` (`:2752`).
- One-NOC paths stay as in version 0: plain calls on the kernel's own NOC.
- Phase C has its own switches: `c_rd2` (its reads over both NOCs) and `c_wr2` (its writes over both). Both are off by default until
  measured. wr_noc2 is now A and B only.
- A test (`test_no_plain_barrier_on_the_other_noc`) fails on any plain wait in our kernels that names a NOC other than `noc_index`.
- `slab_check --knobs k=v:k=v` sets the knobs for a run; a variant of C's knobs is timed in phase C too; each variant's first run is
  named in the log before it starts. With the device dispatch, the phases do not run when its lists differ from the host's.

**The principle** (for every kernel of ours, the resident engine's included, and for DeepSeek): in dedicated-NOC mode, a RISC-V's
count is synced only for its kernel's own NOC. So any wait on traffic over the other NOC goes per transaction id, with an id no
other kernel on the core uses, reset at start and put back to 0 at the end. A plain barrier is only for the kernel's own NOC, and only
while no other kernel on the core issues the same kind of request (reads or writes) on that NOC.

**The next device run** (`probes/p1/rp1/rp1-blocks2.sh`), each step phase by phase under the watchdog, stopping at the first failure:
1. synthetic, host lists, every write on one NOC (`--knobs wr_noc2=0`), C on one NOC: the sanity check of the new build and of the
   blocks.
2. synthetic, host lists, the defaults (A and B write over both NOCs on transaction id 3); then the variants `wr_noc2=0`, `c_wr2=1`,
   `c_rd2=1`, `c_rd2=1:c_wr2=1`, each bit-equal to the default.
3. synthetic, the device dispatch: its blocks lists equal the host's, the total with D.
4. layer 24's real slab with the oracle (below 50 C), the device dispatch: the gates again, the time per phase, the probes and the
   C variants that passed step 2.

## 18. Queue140, and the serving drop-in (2026-12-04)

**Queue140** (`probes/p1/rp1/rp1-blocks2.sh`, raw `strata-data/probes/p1/rp1l-*/`, evidence
`docs/tt/evidence/p1-prefill-rp1-2026-12-04.json` `blocks2_queue140`). f741aa9b on the rebuilt libtt_metal.so of the fabric ring work.
No hang. Every first run went phase by phase.
- Sanity on main's defaults, then synthetic with every write on one NOC, then the defaults with the C variants, then the device
  dispatch: every verdict passes; every real variant equals the default bit for bit (c_rd2, c_wr2 and both); the device lists equal the
  host's.
- Layer 24's real slab (code-review-4000-r0, 2048 rows, the serving engine, 48.5-65.3 C, AICLK 1350 MHz under load):

| | D | X | A | B | C | total | demo |
| --- | --- | --- | --- | --- | --- | --- | --- |
| queue137 (rows layout, wr_noc2 off) | 0.179 | - | 0.984 | 0.574 | 0.161 | 1.945 | 6.41 |
| queue140 (blocks, wr_noc2 on) | 0.236 | 0.063 | 0.943 | 0.523 | 0.160 | 1.898 | 6.41 |
| with c_rd2 = c_wr2 = 1 | | | 0.940 | 0.525 | 0.114 | about 1.85 | |

- Accuracy: ours 0.0051-0.0052 from the oracle, the demo's 0.057-0.060 (verdict_accuracy passes).
- The blocks did not lower B's write cost. B is 0.523 ms against 0.482 with the rows layout and wr_noc2 (queue136), and 0.618 against
  0.569 on one NOC; full minus probe 16 is 0.168 ms (0.144 before). D grew by 0.057 ms: C's lists now hold 512 role units instead of
  320. What helped is C over both NOCs (0.160 -> 0.114), which the rows layout could have had too. Left for the 1.3 ms work.
- Decision (lead, 2026-12-04): at about 1.9 ms per layer against 6.4, the slab's MoE goes from about 300 ms (RP0 D1: moe_compute 164 and
  the combine 131 of an 829 ms slab) to about 90 ms. That is worth serving now; the 1.3 ms work comes later.

**The drop-in** (`tt/slab/moe.py` `routed_partial`; the engine's `--prefill-moe slab`):
- The engine's `--prefill-moe slab` sets `QWEN38_SLAB_MOE=slab.moe:routed_partial` and puts `tt/` last on `sys.path`, before ttnn is
  imported (`engine_main.apply_slab_moe_env`). It refuses without `--prefill-slab`, without the demo hook (tt/patches/p1-slab-moe) in
  the tree, or when the environment names another function. `make_run_config.py --prefill-moe slab` passes it through. Default off.
- The demo calls the hook for every slab's MoE (ttnn/moe.py `_routed_partial` -> `slab_moe_hook`): each form (2048, 1024, 512, padded
  or not) and the MTP layer's slab pass (`QWEN38_MTP_SLAB_PASS=1`: its own `Qwen38TTNNMoE` with the form's rows, the same packed BF4
  layout). It calls it eagerly in the warm pass of every form and bucket, before any capture (tools/qwen38_chat_session.py
  `warm_slab`, :2941-2966, :3035-3046), then while it captures the 18 slab traces (:3273-3376). The demo's one graph capture
  (`admit_slab_call`, ttnn/moe.py:948-1009) calls moe_compute directly, not the hook.
- What the kernels read is checked at every call and anything else is refused: x BF16 TILE, scores BF16 and ids UINT16 ROW_MAJOR,
  `[1, 1, rows, ...]`, all DRAM interleaved (the demo's: ttnn/moe.py:790-796, :898-904), rows a multiple of 128 up to 2048. Never
  under a graph capture.
- One DRAM scratch for every form, allocated at the first call (the warm pass) for 2048 rows: the a scratch (31.5 MB per chip) and
  the contribution blocks (125.8 MB), about 157 MB per chip, and the tables (zeroed once, host writes). Every later call allocates only
  its partial. The forms share it because the kernels touch only the current call's entries. Per-form scratch would have held about
  310 MB per chip.
- The partial is a new tensor per call: the demo frees it after its add (ttnn/moe.py:1955-1960). A persistent buffer would be freed
  after the first layer and its range reused during the capture.
- C reads and writes over both NOCs by default now (c_rd2 = c_wr2 = 1, queue140).
- Program cache: A, B and C are the same programs for every form and layer (their keys hold no rows or addresses); D and the untilize
  are one per form. All compile in the warm passes, before the session forbids misses.
- L1: our largest circular buffers (phase A, 1,149,696 B per core at mt_a 3, `CbPlan`) fitted beside the resident at KCB 40 in rp1l-moe, where
  the lowest L1 buffer sat at 1,392,512 B (about 90 KB to spare). At the hook's call the demo's slab tensors are all in DRAM. The
  engine smoke checks it inside the captures; tt-metal refuses a clash when a program is enqueued, so a clash fails the start, it does
  not corrupt.
- INFO says `prefill_moe=slab.moe:routed_partial`, the calls so far and the forms built (`prefill_moe_calls`, `prefill_moe_forms`).
- Records: the slab MoE changes the prompt state (another summation order, LoFi with the score compensation), so `make_run_config`
  uses the slab path's own records (`pack-<tier>[-<decode>]-slabmoe-greedy-records.jsonl`, then required) when made, else the decode
  path's records, only reported.
- Expected (an estimate, not a measurement): a 2048-row slab from about 880 ms to about 680 ms; prompt tok/s at 4K and 32K up by up to
  about 25%.

**Device steps** (`probes/p1/rp1/rp1-dropin.sh`): the run-config made by make_run_config with `--prefill-moe slab`; the engine smoke
(start, bitexact, stop, quit; replay reported) below 53 C; the speed table on that config below 50 C with s17's method and prompts
(prompt 1,620 / 2,062 / 2,257 tok/s at 1K / 4K / 32K). Then, from the lead's queue: records with `--repeat 2`, Ref A' and G7.

## 19. The dispatch's overflow in serving: a sticky count, checked once per prefill (2026-12-04)

The dispatch can overflow: a phase's units beyond its buffer (`cap`, status 2) or a core's list beyond its page (status 3). Then every
list page of that phase says 0 units: the phase does nothing, and the partial lacks that phase's work. slab_check reads the status page
after its own runs. In serving nobody read it, so an overflow would have given a wrong prompt state, silently. The cap covers the
2048-row worst case (384 phase A blocks x 8 roles) and no overflow has been seen; this turns one into an error anyway (lead, 2026-12-04).
- **Device** (`kernels/moe_dispatch.cpp`): on status 2 or 3 the builder reads the errors page (one 64 B page per chip, a new table,
  common runtime arg 3), adds 1 to its phase's count (word 4 x phase; word 4 x phase + 1 the last bad status) and writes back its own
  16 B. No other core writes those 16 B and nothing on the device resets them: the counts are sticky over every call since the tables
  were zeroed. It runs only on an overflow, so a normal dispatch does exactly what it did.
- **Host** (`tt/slab/moe.py`): `SlabMoe.overflow_counts()` reads the page of each chip; `check_overflows()` sums the counts of every
  scratch the drop-in serves and raises `SlabMoeOverflow` when the sum is above the last one it saw.
- **Engine** (`tt/engine/engine_demo.py`): once after the warm passes and captures (`raise_new` False: their own count goes to INFO
  as `prefill_moe_overflows`, never an error), then after every prefill (`EngineSession._prefill_chunked`), before any token of the
  request is sent. An overflow fails that request. The demo marks its session poisoned on any error; the engine knows this one left the
  device fine (every program ran to its end), so it clears the mark, resets the session to position 0 (and the resident flow's
  `unclean`) and serves the next request. The cost is one 64 B read per chip per prefill.
- **Check on the device** (`slab_check synthetic --dispatch device --overflow-check`): the dispatch at the smallest cap (128, `dcap`;
  the radix sort needs cap + 128 cores >= 256) on the synthetic routing, whose phase A, B and C units exceed it per the host plan
  (C has 8 per row tile, 512 at 2048 rows); the status of each chip and phase as the plan says, the counts up by exactly 1 where it
  overflowed, A, B and C run to their end on the empty lists, `check_overflows` raises; the default cap again gives the host's lists
  and leaves the counts.
- **Incident 2 (2026-12-04)**: the first try hung in that forced dispatch. Builder C had no cap: at 128 its 512 units ran into the
  next scratch regions and `sort_combine` stored to a wild address (reproduced on the host under AddressSanitizer with the kernel's
  layout). The default dispatch with the errors page had run and matched the host. Fix: `combine_units` stops at the cap and the
  kernel's overflow check covers phase C too; the builders' layout is one definition (`BuilderLayout<cap>` in moe_dispatch.hpp) that
  the host harness runs in one buffer, with a check that the regions after the units stay unchanged, under AddressSanitizer at caps
  128 and 512 (`test_a_small_cap_overflows_safely...`, which fails on the old code). The next device run takes the default dispatch
  first, the forced overflow as a separate step after it.

## 20. The column-split layout: the slab MoE re-addressed (design and the G2 probe, 2026-12-05)

The MoE balance (`docs/tt/moe-balance-plan.md`, owner-approved 2026-12-05) puts intermediate tiles [5c, 5c + 5) of every expert on chip
c, one copy for decode and prefill. This section is item c's design (the plan's §6) and the plan of gate G2's timing probe. Nothing in it
is built yet.

### 20.1 Contract

Unchanged in kind: replicated x [1, 1, R, 2560] BF16 TILE and routing (scores BF16, ids UINT16, ROW_MAJOR [1, 1, R, 10]) in, one
[1, 1, R, 2560] BF16 TILE partial per chip out, summed by the demo's reduce-scatter as today. The weights are the layer's column-split
tensors, stored as the demo stores today's (decode2's converter): two per chip, W01 and W2, with the demo's shapes and memory configs,
HEIGHT_SHARDED over the 8 banks in ring order. Per bank an expert's W01 piece sits at e × 57,600 and its W2 piece at e × 28,800, with
plan §3's tile order inside a piece. What a chip computes changes:

    partial_c[t] = sum over k of  s_tk * D_e[:, I_c] (silu(G_e[I_c] x_t) * U_e[I_c] x_t),   e = e_tk,  I_c = intermediate tiles [5c, 5c + 5)

Every pair is local on every chip (20,480 at 2,048 rows), at a quarter width. All four chips build the same tables and lists.

### 20.2 The phases

**D' (dispatch).** The counting sort covers 512 experts with no owner filter. Every token has exactly 10 local slots, so phase C's
units (row tile, chunk, planes 10) depend only on R. Two parts of today's dispatch do not scale to 4x the pairs (version 2's marks,
rp1d4-moe: worker bases 27 µs for 15 × 128 adds, the rows-table placement 31 µs for ~340 entries, each builder ~0.87 µs per unit):
- the worker bases: K × 512 adds on every worker;
- the builders: 440-490 units each for A' and B' (§20.3), against 125-140 today.
The redesign (§20.4) aims to keep D' at today's 0.24 ms. G2 measures the phases with host-built lists and counts D' as today's D. D' is
built after G2.

**X' (mitigation M1: x in L1).** x is untilized into an L1 shard, row tile j on core j (163,840 B on R / 32 cores). It is a ttnn L1
HEIGHT_SHARDED tensor, allocated per call and freed after A', like today's untilized x. A' gathers token rows from it over the NOC instead
of from DRAM. Every pair reads its token's 5,120 B row, so this removes 105 MB of DRAM reads per layer. `x_src=dram` (today's X) stays
as the fallback and the comparison.

**A' (gate/up).** A unit is (e, g0, mt, nvalid), with no roles: the expert's 5 columns need all 80 K tiles, which sit in all 8 banks.
- The expert's 8 W01 bank pieces (8 × 57,600 B, one contiguous read each at w0_w1 base + e × 57,600 in bank ring_order[b]) are held
  in L1: 800 tiles, tile (k, j) at 10 k + j. The bank order of the reads starts at e mod 8, which spreads the cores over the banks
  without tying the bits to the schedule.
- x streams per row tile (1,280 B quarter rows, tilized as today).
- Each row tile runs two passes in fp32 DEST over K = 0..79 in order:
  - pass 1: ct 4 at 10 k and ct 2 at 10 k + 4 (G / U of columns 0-2), plus the score: 3 a tiles;
  - pass 2: ct 4 at 10 k + 6 (columns 3, 4): 2 a tiles.
  This is today's even-role / odd-role arithmetic, score compensation included.
- The a scratch is TILE [G × 32, 160] (page g × 5 + c).
- Since x streams, a block is cut into row blocks only when it is over the schedule's target, and each extra block re-reads its 460,800 B.
- L1: W 460,800 + stage 81,920 + x 163,840 + small ≈ 0.72 MB, plus the x shard (163,840) on its cores: 0.88 MB, against today's A at
  1.15 MB and the ~1.24 MB that is free below the lowest L1 buffer at KCB 40 (§12, §18).
- Variant `w_slots=2` (the next unit's W prefetched, 1.18 MB) fits only with `x_src=dram`.

**B' (down).** Today's B with K = 5. A unit is (e, g0, mt, role_lo, role_hi, nvalid).
- Role r's piece is 50 tiles (28,800 B) in bank ring_order[r], at w2 + e × 28,800, tile (j, t) at 10 j + t.
- For each row tile and role there are two passes: ct 5 at 10 j, then ct 5 at 10 j + 5. Each pass is packed with
  `pack_untilize_dest<5, 10>` into one half of the [32, 320] block, as today.
- The roles rotate per core as today; the K order is fixed.
- Mitigation M2: the writer writes only a block's valid rows, one write of nv × 640 B instead of 20,480 B.

**C (combine).** The kernels are unchanged. Planes are 10 everywhere.

### 20.3 Bytes and time per layer (CPU model, RP0 D4's real routing, 2048-row windows)

The model (prefill2's scratch script; `tt/slab/moe_cs.py` `summary` with the probe, §20.7) counts per chip the DRAM bytes of each phase:
- today's path through `moe_work.build`, the worst chip;
- the CS path as §20.2 lays it out.
It covers both prompts of RP0 D4, all 48 layers, window [0, 2048): 96 windows. CS units are split into row blocks while they cost more
than half a core's fair share. The cost of a unit is the larger of:
- its bytes at the chip's 440 GB/s over 110 cores (queue140's reads-only A, probe 17);
- its compute: 25 µs per A' row tile (800 tile products at queue140's noreads ~25 ns) and 18 µs per B' row tile.

| MB per chip and layer, median / p90 / max | X | A | B | C | Total |
| --- | --- | --- | --- | --- | --- |
| Today, the worst chip | 21 | 314 / 338 / 414 | 161 / 171 / 198 | 41 / 47 / 59 | 538 / 576 / 692 |
| CS, x from DRAM, whole blocks | 21 | 327 / 340 / 348 | 264 / 275 / 283 | 115 | 726 / 751 / 767 |
| CS with M1 (x in L1) and M2 (valid rows) | 10.5 | 210 / 227 / 236 | 225 / 233 / 238 | 115 | 561 / 585 / 596 |

- **CS in detail** (median): 423 of 512 experts used, 901 gathered row tiles, the hottest expert 864 rows (up to 1,669).
  - A': the used experts' W01 (195 MB, plus the hot experts' row blocks) and 9 MB of a; x adds 105 MB unless it is in L1.
  - B': W2 ~100 MB and a 9 MB; the writes are 105 MB (valid rows) or 148 MB (whole blocks).
  - C: 105 MB of reads.
- **Why CS reads less weight than today's worst chip:** a chip reads a quarter of every used expert. That is the mean of today's four
  chips, not their maximum.
- **What it adds:** x (+62 MB without M1) and the contributions (+64 MB written, +64 read), because every chip now carries every pair.

**Time.** Each phase's bytes are taken at the rate today's same phase achieved on layer 24's slab (queue140: X 333, A 319, B 301,
C 348 GB/s; the model's layer 24 window of prompt 0). D is counted as today's 0.236 ms.

| Estimate, CS / today | median | p90 | max | 48-layer slab, prompts 0 / 1 |
| --- | --- | --- | --- | --- |
| CS with M1 + M2 | 1.04 | 1.08 | 1.12 | 96.8 / 96.1 ms against 92.9 / 94.3 (+4.1% / +1.9%) |
| CS, x from DRAM, whole blocks | 1.32 | 1.36 | 1.39 | 122.0 / 121.9 ms (+31% / +29%) |

- **Layer 24, CS with M1 + M2:** D 0.236 + X 0.032 + A' 0.668 + B' 0.751 + C 0.331 = 2.02 ms, against today's measured 1.88.
- **On paper, G2 passes only with both mitigations,** and by a small margin.
- **What the model cannot know:**
  - B''s rate when writes are 47% of its bytes (today 27%);
  - C at 10 planes;
  - A''s x gather from L1 sharing the NOC with the weight reads;
  - D'.
- **Balance:** LPT over these units leaves the busiest A' core at 586 µs (median), against a floor of 477. The per-core-share model is
  pessimistic in a phase's tail, where fewer cores share the DRAM.
- **The snake order** (§20.4's first idea) is worse: 731 µs at p90 for A', and 5-25% over LPT in general. D' keeps LPT.

### 20.4 D' at today's time (after G2)

- **Bases.** 8 prefix cores, each owning 64 experts. Each worker writes its 64-count slice to each of them. A prefix core takes the
  exclusive prefix over the workers for its experts (K × 64 adds) and the first tiles: its range's tile total is exchanged with the
  other 7. It then writes each worker's bases for its range. Workers of 64 tokens (K = R / 64): about 2,000 adds per prefix core
  instead of 7,700 per worker.
- **Placement.** A worker's rows of one expert are consecutive gathered rows. So it writes one run per (worker, expert), about 370 writes
  for 640 pairs, instead of one 16 B write per pair.
- **Lists.** Today's radix sort (stable by cost, the ties in emission order: expert, row block, first role, which is the order
  `assign` uses), `lpt_fast` and the packed pages. A counting sort by cost class would be cheaper, but B''s cost with valid-row writes
  depends on nvalid too, so it is kept for a later step if the marks ask for it. A snake order by rank would need no heap, but on real
  routing it is 5-25% worse than LPT (§20.3).
- **C.** Every token has its 10 slots, so builder C's units (row tile, chunk, 10 planes) come from R alone: it does not wait.
- **Estimate:** the workers' path about 0.10-0.15 ms (routing 5, count 10, prefix 30, placement 35-60 µs). The two builders run in
  parallel at about 0.15-0.2 ms (totals 10, units 30, sort 10, assign 70, pages 50 µs). So D' is about today's 0.24 ms. A
  straight port with today's worker bases and builders would take about 0.4-0.5 ms (+0.2 ms a layer, +10%).
- **As built:**
  - **The algorithm** is `kernels/moe_cs_dispatch.hpp`: count_slice, prefix_range, first_tiles_range, place_slice, gate_up_units and
    down_units. It mirrors `moe_cs.build_cs`.
  - **The kernel** is `kernels/moe_cs_dispatch.cpp`. It runs on 3 + 8 + R / 64 cores (R / 32 workers of 32 tokens for an odd number
    of row tiles), with 4 semaphores: slices, tiles, bases, totals. It is one program for the mesh, since every chip builds the same
    lists. The marks give each builder's steps and the slowest prefix core's and worker's.
  - **The check:** `tt/tests/test_slab_cs_dispatch.py` compiles the header with g++ in a harness that runs it in the kernel's order.
    It compares the rows, the token table and every list page word for word with build_cs:
    - synthetic routings at 256, 512 and 2,048 rows, with 4 to 32 workers;
    - a 24-expert pool under every knob and calibrated rates;
    - an AddressSanitizer build;
    - RP0 D4's three G2 windows.
  - **On the device:** `slab_check cs-g2` runs D' by default (`--dispatch device`). It checks its tables and lists word for word
    against the host's and counts the measured D' in verdict_g2's ratio, with `cs_dispatch_marks` per window.

### 20.5 Every moe_compute call at serving (plan §6.3)

The slab MoE takes any R that is a multiple of 32, up to 2,048. The scratch is shared and sized at 2,048 rows. The demo patch
(`tt/patches/p1-slab-moe`, next version) sends every form to the hook:
- the 2048 / 1024 / 512 slabs (as today);
- the 128-row chunks (`_routed_partial_stream`, which today is taken when `self.slab` is false);
- the 32-row chunks and the padded tails (`_routed_local_sum`): with the hook set, `moe_post_fused` is off for them, so the hook's
  partial and the shared partial go through the unfused add (ttnn/moe.py:1955-1960);
- the MTP layer's slab pass and its 32 / 128-row twins (`mtp_v2.py:2943-2945, 3188`), with the MTP layer's tensor.
The plan had it also skip `admit_slab_call` (moe_compute under NO_DISPATCH) when the hook is set, and accept the column-split tensor in
the 128-expert shape checks (ttnn/moe.py:1029-1042); as built, neither is needed (below). The small forms are weights-bound, at the
same bytes as moe_compute's today: at 32 rows ~240 experts × 0.69 MB = 0.17 GB per chip, against moe_compute's ~60 local experts × 2.76 MB.

**As built (2026-12-05):**
- **The demo patch** is `tt/patches/p1-slab-moe/0002`. `QWEN38_SLAB_MOE_CHUNKS=1`, with `QWEN38_SLAB_MOE` set, sends the 32- and 128-row
  forms to the same function as the slabs (`slab_moe_chunks(rows)`, `hook_chunks`). Every chunk form, MTP twins included, is a
  `Qwen38TTNNMoE` built by `_chunk_moe` (layer.py:1266), so one flag in the constructor covers them all.
- **A 32-row form so built** runs the composed post: `moe_post_fused` off, so `routing_in_l1` and the moe_dense composite are off too.
  The routing then lands in DRAM (the router tail's default, ttnn/fused/router_tail/__init__.py:221), and the fused shared partial is
  gated before the add (ttnn/moe.py:1944-1960 of the pinned tree before 0002, as under QWEN38_FUSED_OFF=moe_post). The composite's
  saving on these forms is lost: a cost to measure.
- **Forms below 32 rows** (the demo's decode, verifier and lanes) keep moe_compute. With the external decode they serve nothing. They still
  run in the demo's warm passes and captures, on the column-split tensors, with wrong values that nothing reads. So the column layout
  must be refused with the demo's own decode (item e).
- **Kept:** `admit_slab_call` runs moe_compute under NO_DISPATCH, so it only validates; it never reads the weights. The column-split
  tensors have the demo's shapes and placement, so the 128-expert checks pass unchanged.
- **The function** is `slab.moe:routed_partial_cs`. It takes any multiple of 32 rows from 32 to 2,048, x DRAM interleaved (X' to an L1
  shard) or, at 32 rows, x width-sharded in L1 (X' to DRAM rows, as the demo's own untilize of that tensor, ttnn/moe.py:1283). The routing
  must be DRAM interleaved. One SlabMoeCs per (rows, x_src) runs on one owner's scratch and tables. The owner is made at the first call;
  under a trace capture that is refused, since the demo's warm passes must come first. D', X', A', B' and C run every call, with a new
  partial per call. `check_overflows` and the engine's INFO cover it beside the packed drop-in.
- **The engine:** `--expert-layout packed|column` (default packed; the name agreed with decode2 for plan §5 e, which extends it to the
  cache and the resident). With column and `--prefill-moe slab` the engine sets both variables; it refuses a demo tree without 0002 or
  a contrary environment. Column refuses every option where the demo's moe_compute would run on the experts: the demo's decode,
  resident-idle (the demo still decodes), --score (it teacher-forces on the demo), and any decode but resident / resident-mtp
  (`engine_main.expert_layout_refusal`). `make_run_config --expert-layout column` writes it, sets --prefill-moe slab, and names the
  records `-cs` (last); without them every replay is only reported. INFO adds `prefill_moe_chunks=on`.
- **Not seen yet on the device:** the A' CBs (about 0.7 MB a core) beside the chunk forms' L1 tensors (the 32-row form's x, the shared
  partial). A clash raises at enqueue; it does not hang.
- **One program per key, one per-core layout per program (queue195).** generic_op caches a program under a key made of each kernel's
  source, core ranges, compile-time and named args, defines, its common-arg count and its count of per-core arg lists (RuntimeArgs'
  outer size), its config, and the CBs and semaphores (ttnn/cpp/ttnn/operations/generic/device/generic_op_device_operation.cpp:52-131).
  Each core's arg count is not in the key. Two forms whose programs share a key share one cached program, and the second's override
  fails if a core's count differs ("Runtime args size mismatch", tt_metal/impl/experimental/blaze/named_kernel_args.cpp:243). A''s reader
  took one arg per x-shard core (rows / 32), so the 1,024-row form hit the 2,048-row form's program (65 against 33 args) in queue195's
  plumbing smoke. The fix pads those args to CS_X_SHARD_SLOTS = 64 for every form. The rule for any per-form kernel: per-core arg counts
  fixed, or the count (the form) in the named args. `tt/tests/test_generic_op_keys.py` models the key and checks every serving form of
  both drop-ins: no key with two per-core layouts. It catches queue195's case.
- **The first device steps** (`probes/p1/cssmoke/cs-smoke.sh`, 0002 applied on tt-metal-p1 first):
  - **cs-plumb:** engine_smoke start, stop and quit on the serving config plus `--expert-layout column`, on the packed cache. The values
    are wrong by design (the CS kernels read the packed tensors), but every form warms, captures and replays: no program-cache miss after
    the warm-up, no CB clash, the INFO's calls and forms, the resident's L1 report.
  - **cs-real:** `slab_check moe-cs` on decode2's column-split cache (layer 0 and the MTP layer, loaded by path). The serving engine
    (packed) runs one request with the MoE tap on both layers. Then routed_partial_cs runs on the tapped slab in three forms: 2,048 rows,
    its first 128, and its first 32 with x width-sharded in L1. Checked per form: D' word for word, the four chips' sum against the demo's
    packed partial, each chip's quarter and the sum against the float32 oracle on 32 tokens, and its time.
- **Measured (queue196, a713776c; `probes/p1/cs-plumb`, `probes/p1/cs-real`):**
  - **cs-plumb:** start, stop and quit ok. `prefill_moe=slab.moe:routed_partial_cs`, chunks on, 2,352 calls over the forms 32 / 128 /
    512 / 1024 / 2048, 0 overflows, no clash, miss or fatal line. The replay fails, as it must: packed weights read through the CS path.
  - **cs-real:** every form passes, D' equal and the oracle gate met. Layer 0: the four chips' sum 0.0027 from the oracle; mtp: 0.0047.
  - **The demo's partial is 0.0605 from the same oracle** (RP1's run 2 measured 0.057-0.060 at layer 24, §12). It is the demo's
    arithmetic, not the oracle's: ours, on the same tapped inputs and against the same oracle, is at 0.0027. moe_compute runs at its
    defaults (§11.2): LoFi without a score compensation (about 0.010) and `fp32_dest_acc_en` False, so its running sums sit in a bf16
    DEST. §11.2's model of those two gives 0.020-0.026; the rest of the measured 0.06 is not modelled (the demo's bf16 combine and
    weighted reduce are the next suspects).
  - **Time per layer (layer 0), D' to C:** 2,048 rows 2.09 ms, 128 rows 0.83 ms, 32 rows 0.48 ms. The demo's moe_compute alone takes
    about 0.73 ms a call at 128 rows (the 2026-12-02 profile: 48 calls, 34.9 ms; `docs/tt/evidence/p1-prefill-profile-2026-12-02.json`),
    plus its tilize and weighted reduce. At 32 rows it touches about a quarter of a chip's experts' bytes (about 60 of 128), an
    estimated 0.4 ms at that rate. So the chunk forms stay near today's: about +0.1 ms a layer at 128 rows and +0.05-0.1 at 32,
    within the margin of these rough numbers. A timed comparison would run the chain's own chunk instances' stream on the same rows.

### 20.6 The G2 timing probe (one slab_check run, about 25 min)

`slab_check cs-g2` runs standalone: the mesh opened as the engine opens it, no engine, one layer.
- **Weights:** 64 random experts in the demo's packing (today's synthetic generator), copied byte for byte into all 512 expert slots
  (slot e holds expert e mod 64). The column-split tensors are those tiles regrouped (plan §3). Both layouts are on every chip:
  2 × 354 MB per chip.
- **Routing:** the synthetic routing (64 experts, a 600-row hot expert) for correctness. For timing, RP0 D4's windows: prompt 0
  layer 24 (queue140's slab), prompt 0 layer 10 (the median by CS bytes) and prompt 1 layer 22 (the worst).
- **x:** random.

Steps (the guarded pattern of `probes/p1/rp1/rp1-common.sh`):
1. **Correctness** (below 53 C; host lists; every first run phase by phase under the watchdog). Per chip, the a scratch, the
   contributions and the partial against the CS mirror (verdict_model). The four chips' sum against the fp32 oracle (verdict_vs_oracle:
   PCC ≥ 0.9999, rel ≤ 1e-2) and against today's path's sum. Stop on any failure.
2. **G2** (below 50 C), on each real window:
   - today's path: D, X, A, B, C at the serving defaults, D on the device;
   - the CS path: X', A', B', C with host lists, x from L1, valid-row writes.
   Each is traced and timed per phase. Both sums are checked against the oracle on 256 sampled tokens, and repeats must be bit-equal.
   `verdict_g2`: (CS + D') ≤ 1.10 × today's, with D' taken first as today's D, then as §20.4's estimate.
3. **Variants** on layer 24's window: x_src=dram, x_src=dram:w_slots=2, whole-block writes, snake against LPT lists, and the probes
   (nomath, noreads, reads only) for A' and B'. Every variant that computes must be bit-equal to the CS default.

What the probe gives that the model cannot: A''s rate with the x gather from L1, B''s rate with 105 MB of writes, and C at 10 planes.

The probe as built: §20.7.

### 20.7 The probe as built (2026-12-05)

**The map** is decode2's: `tt/slab/bf4_layout.py` `cs_*` (item a; one map, one owner). §20.6's planned `cs_layout.py` is that.
- `cs_w01_byte(e, t) = e × 57,600 + t × 576` in the w0_w1 tensor and `cs_w2_byte(e, t) = e × 28,800 + (t − 100) × 576` in the w2
  tensor, in bank ring_order[b], are the readers' offsets.
- `cs_w01_slot` / `cs_w2_slot` give the in1 indices the computes use (10 k + 2 j + up for A', 10 j + t for B').
- `cs_tensors` regroups the demo's packed host tensors into the column split in the same shapes, uploaded with the demo's configs.
- `tests/test_slab_moe_cs.py` cross-checks it against plan §3 and against what the kernels read, exhaustively. The kernels'
  constants equal its `CS_*`.

**Host side: `tt/slab/moe_cs.py`** (device-free):
- **`build_cs`:** the tables and the A', B' and C units in moe_work's 6-word format, so the list pages, the rows table and the token
  table keep their images. The schedule is LPT, or the snake for comparison.
- **`mirror`:** the kernels' arithmetic.
- **`oracle`:** the routed output, or one chip's K quarter.
- **`summary`:** the §20.3 byte model.

**Kernels:**
- **`moe_cs_a_{reader,compute,writer}.cpp`:** as §20.2. The compute is today's even-role / odd-role passes with this layout's in1
  indices.
- **`moe_cs_b_{reader,compute,writer}.cpp`:** K = 5, two ct-5 passes. The writer's `wr_valid` writes only the valid rows.
- **`moe_common.hpp`:** the layout's constants (`kCs*`).
- **`moe_read.hpp`:** `Reads<mode, pkt, unit>`. A one-packet read covers a run exactly. The default unit is today's 23,040 B block,
  so today's kernels compile to the same code. The column-split readers use 14,400 B packets, which divide the 57,600 B W01 piece
  and the 28,800 B W2 piece. 11,520 B would run past a W2 piece.
- **Phase C:** today's kernels, unchanged.

**X':** no kernel of ours.
- `ttnn.untilize` writes an L1 HEIGHT_SHARDED output, one [32, 2560] shard a core (untilize_device_operation.cpp:161-189). Its
  multi-core factory writes the shards through a tensor accessor (untilize_multi_core_program_factory.cpp:178-215) and creates no
  buffer of its own, so it is within the incident rule.
- One shard is alive at a time: `SlabMoeCs.untilize` frees the last one first, so a timing trace's calls reuse its address.
- A' reads a token's quarter rows from shard core t / 32 at (t mod 32) × 5,120 + q × 1,280. The core's NOC coordinates are runtime
  args, and `get_noc_addr(x, y, addr, noc)` is per NOC (dataflow_api_addrgen.h:209, noc_address_backend_xy.h:23-25).

**`tt/slab/moe.py` `SlabMoeCs`:** a SlabMoe on host lists, with the knobs `x_src`, `w_slots`, `wr_valid`, `split_den`, `schedule`
and `rd_pkt`. SlabMoe gets a `_scratch` hook so that the subclass sizes its own scratch:
- the a scratch: 1,152 × 5 tiles, 11.8 MB per chip;
- the blocks: 188.7 MB per chip.
That is +43 MB per chip against today's 157 MB.

**`tt/tools/slab_check_cs.py`** (`slab_check.py cs-g2`): §20.6's three steps. Per window it also reports:
- both paths' DRAM bytes per chip and phase, next to §20.3's median of 561 MB;
- the GB/s each phase achieved;
- §20.3's estimate made with this run's rates (each column-split phase's bytes at today's same phase's rate, plus D) against the
  measured time, which tells how good the model is.

The column-split tensors are `cs_tensors` of the packed host tensors the probe uploads for today's path: the same tiles regrouped,
so both layouts hold the same BF4 values. Both are uploaded with the demo's memory configs (`get_weight_mem_configs`,
moe_compute_utils.cpp:453-520, the DRAM banks in ring order at :406-447) and its expert-dim mesh placement. Device script:
`probes/p1/csg2/cs-g2.sh`.

**What the CPU checks** (`tt/tests/test_slab_moe_cs.py`, `test_slab_check_cs.py`):
- decode2's map gives what the kernels read, and plan §3 (every gate, up and down tile; the byte offsets);
- the units cover every row tile and role once;
- each chip's exact mirror equals its oracle quarter, and the four quarters sum to the oracle (rel < 1e-4);
- the lists and tables fit their images;
- the build is deterministic;
- on layer 24's real window, §20.3's bytes;
- every kernel gets the circular buffers, named args and runtime args it reads, and each phase's buffers fit below the lowest L1
  buffer at KCB 40 with the x shard;
- the kernels' constants equal the host's;
- the NOC rules;
- the whole cs-g2 tool on stand-ins (a fake ttnn, the mirrors in place of the kernels).
The kernels themselves first compile and run on the device, in step 1.

After G2: D' (§20.4), the drop-in for every form (§20.5), the MTP layer, and `slab_check moe` on the converter's real cache.

### 20.8 G2's result (queue191, 1e906b6c, 2026-12-05)

The probe of §20.6 on the device, D counted as today's (the column-split dispatch D' was not built yet).

**Correctness** (synthetic routing):
- Each chip's partial against the exact mirror: PCC ≥ 0.99998, rel ≤ 0.0066 (verdict_kernels; LoFi's truncation, as §11).
- Against the device's arithmetic model: rel ≤ 0.0029 (verdict_model).
- The four chips' sum against the fp32 oracle: PCC 0.99998, rel 0.0059, the same as today's path's 0.0059.
- Repeats and every variant are bit-equal.

**Time per layer, ms** (each phase traced alone and the whole; today's busiest chip sets its time):

| Window | Path | D | X | A | B | C | Total | MB per chip | CS + D over today |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prompt 0, layer 24 (queue140's slab) | today | 0.233 | 0.059 | 0.913 | 0.529 | 0.112 | 1.823 | 518.5 | |
| | CS | (0.233) | 0.045 | 0.648 | 0.747 | 0.296 | 1.735 + 0.233 | 558.6 | **1.079** |
| prompt 0, layer 10 (the median) | today | 0.232 | 0.059 | 0.911 | 0.517 | 0.110 | 1.816 | 507.9 | |
| | CS | (0.232) | 0.045 | 0.671 | 0.712 | 0.297 | 1.721 + 0.232 | 554.5 | **1.076** |
| prompt 1, layer 22 (the worst) | today | 0.235 | 0.059 | 1.065 | 0.604 | 0.120 | 2.104 | 589.8 | |
| | CS | (0.235) | 0.045 | 0.735 | 0.758 | 0.296 | 1.840 + 0.235 | 588.2 | **0.986** |

- **G2 passes:** 1.079, 1.076 and 0.986 against the limit of 1.10.
- **The byte model holds.** §20.3's estimate, made with each phase's bytes at the rate today's same phase achieved in the same run,
  gives measured over estimate 0.998, 0.986 and 1.000. The bytes are the model's: 558.6 / 554.5 / 588.2 MB against its median of 561.
- **Where the +8% sits** (prompt 0, layer 24): A' saves 0.265 ms and X' 0.014. B' costs 0.218 ms more and C 0.184 more. The
  contribution round trip is the whole difference: every chip writes and reads all 20,480 pairs' rows, 105 MB each way against
  today's busiest chip's 43. On the worst window today's busiest chip is so loaded that the balance wins outright.

**The mitigations** (prompt 0, layer 24; the column-split default is 1.735 ms):

| Variant | Total | Its phase | Read |
| --- | --- | --- | --- |
| x from DRAM, not the L1 shard (M1 off) | 1.917 | A' 0.816 | M1 is worth 0.18 ms a layer (ratio about 1.18 without it) |
| x from DRAM, the next unit's W01 prefetched | 1.925 | A' 0.836 | no gain: w_slots stays 1 |
| whole-block writes (M2 off) | 1.879 | B' 0.893 | M2 is worth 0.14 ms a layer (ratio about 1.16 without it) |
| snake lists, not LPT | 1.773 | A' 0.682, B' 0.758 | +0.04: LPT stays |

**Bounds** (the probes): A' takes 0.578 ms reading only, 0.619 without math, 0.218 without reads: bound by its reads. B' takes 0.248
reading only, 0.701 without math, 0.499 without reads: bound by its writes, the 105 MB of contributions at about 230 GB/s marginal.
B''s contribution round trip (with C's reads) is the column-split slab MoE's next lever, after the change serves (lead, 2026-12-05).

### 20.9 D' on the device, and D'2 (queue193, 289e77ab, 2026-12-05)

**D' is exact but slow.** On every chip its rows, token table and lists equal the host's. It takes 0.445 / 0.444 / 0.478 ms on the three
windows against today's 0.233. With it G2's ratios are 1.192 / 1.182 / 1.110, over the limit of 1.10. The phases are as in §20.8.

**Where D''s time goes** (prompt 0, layer 24; each step's µs from the marks):

| Core | Wait for totals | Units | Sort | LPT (+ bucket) | Pages | Total |
| --- | --- | --- | --- | --- | --- | --- |
| builder A' | 96.5 | 43.7 | 110.2 | 104.3 | 66.3 | 421 |
| builder B' | 96.5 | 74.6 | 106.4 | 99.1 | 63.7 | 441 |
| builder C | 0 | 9.0 | 22.9 | 117.3 | 52.0 | 202 |

- The prefix cores take 92 µs: slices in 21, prefix sums 42, the sends 29 (the workers' bases first, then the builders').
- The slowest worker takes 167 µs. Neither is on the critical path.
- The builders are. On real windows A' has about 450 units, B' about 435 and C 512, against about 150-250 per chip in today's dispatch.
- Every step is bound by L1 latency: LPT costs about 230 ns a unit, about 400 cycles a heap sift of 7 levels.
- The costs take few values, far apart: A' 7 distinct values, B' 15 at 2,048 rows.

**D'2** (`kernels/moe_cs_dispatch.cpp`, `.hpp`; the plan's words change only in the order LPT takes a phase's units, mirrored by
`moe_cs.lpt_order`):
1. **The builders first.** A prefix core sends its totals and first tiles to builders A' and B', and signals them, before it computes
   and sends the workers' bases. That is about -25 µs on the builders' wait.
2. **The targets' sums from the ranges.** Each prefix core sums its 64 experts' whole A' units and whole-run B' blocks (cost and bytes,
   `range_sums`). It sends them with its range's tiles (32 B). The builders add the 8 (integer: exact in any order) and run only the
   unit pass (`gate_up_units_at`, `down_units_at`). That removes B''s first pass over the 512 experts.
3. **One counting pass for the order.** `sort_units_qkey` sorts on the key (hi - cost) >> shift: 256 buckets over the phase's cost
   range, ties in emission order. It replaces the three-pass radix sort on the exact cost. On RP0 D4's windows it gives the exact
   order (the costs are far apart; `test_real_routing_windows` asserts it).
4. **RISC-local arrays.** LPT's heap, the per-core counts, the pages' fill pointers and the prefix core's totals are static arrays,
   2,308 B in all. A kernel's .data / .bss link into the data-movement core's 8 KB local memory (`tt_metal/hw/toolchain/main.ld`:
   DATA_START MEM_LOCAL_BASE, the stack's minimum checked at link). ttnn's masked_bincount reader keeps its counts the same way
   (`reader_masked_bincount.cpp:138`). The firmware's own data is 3.2 KB (brisc.elf `__fw_export_ldm_end` 0xC80).
5. **Packed pages in two passes.** `pack_pages` sizes every core's page from the assignment, then fills them in assignment order. The
   bucket pass and `encode_page`'s two indirections per unit are gone. Status 3 (a page over 2 KB) is as before.

**Expected:** builder B' at about 52 + 40 + 15 + 30 + 45 µs, so D' at 0.20-0.28 ms and G2 at about 1.06-1.09. The uncertain part is
item 4: if L1 latency is not what bounds LPT, LPT stays near 100 µs and D' lands near 0.31 ms. The check is the same: cs-g2d's
equality and marks.

**Measured (queue194, 5894c91a; `probes/p1/cs-g2d2`):** D'2 equals the host on every chip and window, the repeats are bit-equal, and
the sums match the oracle as before.

| Window | D' before | D'2 | Today's D | G2 ratio |
| --- | --- | --- | --- | --- |
| prompt 0, layer 24 | 0.445 | 0.256 | 0.233 | **1.089** |
| prompt 0, layer 10 | 0.444 | 0.254 | 0.232 | **1.077** |
| prompt 1, layer 22 | 0.478 | 0.275 | 0.234 | **1.015** |

**G2 passes with D' measured.** The steps (prompt 0, layer 24, µs, before → after):

| Core | Wait | Units | Sort | LPT | Pages | Total |
| --- | --- | --- | --- | --- | --- | --- |
| builder A' | 96.5 → 52.2 | 43.7 → 37.3 | 110.2 → 26.2 | 104.3 → 61.1 (with the bucket before) | 66.3 → 75.4 | 421 → 252 |
| builder B' | 96.5 → 52.2 | 74.6 → 42.5 | 106.4 → 25.2 | 99.1 → 57.9 | 63.7 → 72.5 | 441 → 251 |
| builder C | 0 | 9.0 → 9.4 | 22.9 | 117.3 → 68.4 | 52.0 → 60.6 | 202 → 162 |

- **The prefix cores** take 80 µs, down from 92: their prefix sums drop from 41.6 to 29.3 µs with the totals RISC-local, and the builders
  are signalled 1.2 µs after the tile exchange.
- **The RISC-local heap** made LPT about 40% faster (C's LPT alone: 117 → 68 µs). It still costs about 130 ns a unit: the 64-bit keys
  on a 32-bit core, and each unit's cost read from L1.
- **The pages** take about 9 µs more than bucket + encode_page did: the bucket's time moved into them, and they remain the largest
  step.
- **Left over today's D:** +0.02 to +0.04 ms. The next levers, if wanted: 32-bit LPT keys (a load stays under 2^24 ns), the units built
  on the 8 prefix cores, 16 prefix cores.
- **G2's margin is thin at prompt 0, layer 24 (1.089).** The first prefill lever after the change serves is the contribution round trip:
  the combine inside B' (lead, 2026-12-05).

**Next levers if needed:** the units built on the 8 prefix cores, each sending a sorted run for the builder to merge; 16 prefix cores
(the prefix sums are 42 µs); the pages split with a helper core.

**The check:** `tt/tests/test_slab_cs_dispatch.py` compares the harness word for word with build_cs:
- the earlier cases;
- a routing whose B' costs crowd the buckets, where the bucketed order differs from the exact one;
- the harness's own check that the units from the ranges' sums equal the whole-slab reference;
- a size bound on the RISC-local arrays.

## 21. B'1: the contribution store in L1 (2026-12-06; lead-approved, packed path first)

**Why.** Phase B writes every pair's contribution rows to DRAM and phase C reads them back. On the column-split layout that round trip
is 105 MB each way per chip and layer, and it is the whole of §20.8's +8%: B' is bound by its writes (0.248 ms reading only, 0.499
without reads, 0.701 without math, 0.747 in all) and C takes 0.296. Today's path writes and reads about 43 MB on its busiest chip
(§16: B's writes cost about 0.14 ms of its 0.48; C 0.11).

**What does not work.**
- A true in-place combine: a token's 10 pairs run on up to 10 cores (the units are expert-major), and the NOC has no float atomic add.
  Summing in B would need an owner per token and an inbox for its pairs.
- All contributions in L1 at 2,048 rows: the store is allocated by row tile (the CS median is 901 row tiles, 148 MB), against about
  84 MB of L1 free during B and C.
- bfp8 contributions: half the bytes, but C reads one token's 640 B row at a time, which a tiled format does not give; and new numerics.
- All in L1 only at 1,024 rows or fewer: about 96% of a 32K prompt's rows run in 2,048-row slabs (32,055 tokens: 15 of 17 slabs).

**The store (as built).**
- `SlabMoe(store_kb=K)`, and for the drop-ins `STRATA_SLAB_MOE_STORE_KB` (unset: off). N = the row tiles whose blocks fit in K KB a
  bank: floor(K x 1024 / 20,480) pages a bank, times the L1 banks, over 8, at most the form's bound of gathered row tiles
  (`moe.store_tiles`).
- The store is an L1 interleaved buffer [8 N, 10,240] bf16, one 20,480 B page per block, as the DRAM scratch. Block (g, role) is page
  g x 8 + (role + g) mod 8 in both, which lies in [8 g, 8 g + 8): the pages below 8 N are exactly the row tiles below N
  (`kernels/moe_store.hpp`). Phase B's writers (`moe_b_writer.cpp`, `moe_cs_b_writer.cpp`) and phase C's reader (`moe_c_reader.cpp`)
  take every contribution address from it: L1 below 8 N, the DRAM scratch at the same page above.
- The bytes and C's summation order are unchanged, so the partial is bit-equal to the DRAM-only one. No records change.
- generic_op's key: B's writer has 3 common args and C's reader 5 in every call (the store's address and pages are 0 without one), so
  N = 0 and N > 0 run the same cached programs.

**Lifetime (the incident rule's L1 side, docs/incidents/2026-12-05.md).** The store is allocated in `run()` just before phase B is
enqueued and freed just after phase C is, so a slab trace that captures the call holds it only between B and C, never past the call
(`run()` asserts it). Phase A's circular buffers, the dispatch's and the column-split x shard need that L1, so a store left by a call
of phase B alone (slab_check's phase-by-phase runs) is freed before any call with D, X or A. `tt/tests/test_slab_store.py` pins it on
the fake mesh, for both drop-ins with and without a capture active: D, A, the store, B, C, the store freed, in that order, every call.

**The budget.** B's and C's circular buffers must end below the store: tt-metal refuses a clash when the program is enqueued
(`tt_metal/impl/program/program.cpp:2677-2684`, a throw, not a hang), so a misfit fails the start and never corrupts. A start failure
in serving is still an outage.
- The store is alive only from B's enqueue to C's, with nothing enqueued between them, so B and C are the only programs that ever
  launch beside it: no program of the demo's or the resident's sees the lower floor.
- The margin that binds is the room at B's entry: the lowest buffer there less B's or C's circular buffers. Phase A runs in the same
  call on the same floor (today's x is in DRAM) with the largest circular buffers (1,149,696 B a core against B's 601,088 and C's
  475,776; `CbPlan`), so the store's room is A's own margin plus 548 KB, and A's margin is at least the flow's edge E (decode2's
  l1edge: the smallest margin over every program the start-up runs).
- Each form's first store reports the allocator's view at B's entry (`moe.store_view`: N, pages a bank, the store's address, the
  lowest buffer and the largest free block just before it, B's and C's circular buffers) to the engine's log and `moe.STORE_VIEWS`.
- The check is on the device: the serving engine started with the store (every form's warm pass and capture enqueues B and C beside
  it), stepped down on a clash. §21.1 has K, its margin and the start.

### 21.1 The store's L1: lifetime, room and K

**Lifetime.** `run()` allocates the store just before it enqueues phase B and frees it just after it enqueues phase C, and enqueues,
allocates and frees nothing in between (`tt/tests/test_slab_store.py` pins exactly that event order for both drop-ins, in the warm
passes and as the captures make it). The device runs a queue's programs in order, so B and C are the only programs that launch while
the store holds its L1. Every other program of the flow, the demo's and the resident's included, launches with the floor it has
today. The same holds inside a slab trace: the capture records B and C against the store's address, and the free returns the range
before the next op is enqueued.

**Room.** So the margin that binds the store is not the flow's edge E (decode2's l1edge: the smallest margin, over every program the
start-up runs, between a program's circular-buffer region and the lowest L1 buffer alive at its launch). It is the room at B's
entry: the lowest buffer there less the larger of B's and C's circular-buffer regions. Phase A runs in the same call on the same floor
(today's x is in DRAM; nothing is allocated between A and B) with 548 KB a core more circular buffers than B (1,149,696 B against
601,088; C 475,776), so room at B's entry = E_A + 548 KB, where E_A, A's own margin, is at least E.

**K.** The serving engine starts today, so phase A fits at every call: E_A >= 0 at each call site (every slab form, the MTP layer's
slab pass, the chunk forms of the column-split drop-in). The room at B's entry is therefore at least A's region less B's, 548,608 B
(535.75 KB) a core, whatever the flow's edge is. decode2's l1edge v4 (queue209, `probes/p1/l1edge-v4/summary.json`) measures it:
- The flow's edge on the serving config (`every`) is 32-40 KB (40 KB fails 832 B short), binding in our slab QSA hook (program 2146,
  cores 0-0 to 10-4); queue204 found the demo's MTP verify chain binding further up. Neither runs between B and C.
- Phase A (program 1848, cores 0-0 to 10-9) binds at a 128 KB balloon: its region ends at 1,303,232 and the lowest buffer sat at
  1,261,440 + 131,072 = 1,392,512 without the balloon, so E_A = 89,280 B (87.2 KB), the region starts at 153,536, B's ends at 754,624
  and the room at B's entry is 637,888 B (622.9 KB) a core.
- K0 = 480 KB a bank (24 pages of 20,480 B, 491,520 B): the largest whole number of pages with at least 20% under that room (146,368 B,
  22.9%). N = 24 x banks / 8: 330 row tiles at 110 banks (54 MB a chip), against today's busiest chip's 254 at the median and 366 at
  most (§21's sizing: N = 336 holds at least 95% of every window's rows).
- The start-up check (store-probe.sh step 0) starts the serving engine with the store at K0, so every form's warm pass and capture
  enqueues B and C beside it, and steps K down by the overshoot plus a page on a clash (either clash text: program.cpp:2677-2684,
  dataflow_buffer.cpp:3081-3088; a throw, not a hang).
- At 33 pages (660 KB) every window of today's path would fit whole; that is past the room less any margin, so it waits for a smaller
  B (its 2 x 200-tile W2 strip is 230,400 B of the 601,088).
- The column-split layout's bound is smaller: A' has 734,976 B of circular buffers and its x shard (163,840 B, freed after A'), and C
  (475,776 B) binds rather than B' (264,448 B), so its room at C's entry is at least 423,040 B (413 KB). K0 = 420 KB is not safe by
  construction there: when the column layout serves, its K comes from its own start-up check (about 330 KB with the same margin).

**The start-up check on the device (queue212, 2026-12-06).** The serving engine (-slabidx-ring) started with the store at 480 KB a bank on
the first try, its records required and replayed. The store at B's entry, per form: 2048 and 1024 rows N = 330 (24 pages a bank) at
900,992; 512 rows N = 288 (21 pages) at 962,432; the lowest buffer before it 153,536 + 1,238,976 = 1,392,512 (the block table's addresses
are offsets from the allocator's base), as l1edge measured. The probe after it stopped in its own harness: in cs-g2's second window
today's phase A met an L1 block at 1,220,608, 163,840 B (a column-split x shard) below the harness's top. Its cause: a call of phase B
alone untilized x when none was kept (`run()` made x whenever `x_rm` was None), and with keep_x off nothing freed it; step 4's B timings
on the column-split objects left such shards. Fixed: only a call with X or A makes x; step 4 frees every object's x after its timings and
the column-split shard before today's phase A in every window; the L1 blocks alive are logged at each window's start, and a block the
store step leaves alive stops the probe and names it.

**The probe** (`slab_check cs-g2 --store-kb K`, step 4): on each of the three windows and for both layouts, the path with the store
against step 2's run without it, after the DRAM scratch is filled with NaN (a block read from the wrong place fails the check):
the partial bit-equal; D, X, A, B, C and the whole timed; the store's share of the window's contribution rows (`moe.store_share`).
On the first window it also times B's probes (no math, no reads, reads only) at N = 0 and N = K. Comparing B without math at N = K
with B reading only shows what the L1 writes cost the W2 reads on the NOC. verdict_store: every partial bit-equal (report only for
the times).

**Serving** (the switch round, after queue212's probe): the engine's `--prefill-moe-store KB` sets STRATA_SLAB_MOE_STORE_KB for the
drop-ins (refused against a contrary environment and without `--prefill-moe slab`); INFO says `prefill_moe_store` (KB a bank or off)
and `prefill_moe_store_n` (each form's row tiles in L1, from STORE_VIEWS). make_run_config's default is 480 with the packed slab MoE,
0 with the column layout; the records stay those of the rest of the combination. The round (`probes/p1/bserve/store-serve.sh`, as
rp3b-serve): the config differs from the serving one by the flag alone; the smoke replays the serving records; engine_speed on both,
back to back: every speed prompt's tokens identical, the 32K prompt faster on both runs, the decode within the base's spread, the
resident's L1 report identical.

**Order.** The packed path is probed and landed first: it serves today. The drop-in then needs a speed check before any commit (the
queue's speed gate), and the column-split side follows the column layout.
