"""The slab MoE on the device (P1 RP1, docs/tt/prefill-rp1-slab-moe.md §3 and §7): the routed partial of one layer for a whole prefill
slab, each used expert's BF4 weights read in place from the demo's packed tensors once per slab (hot experts once per row block).

Python drives ttnn and ttnn.generic_op; the kernels are tt/slab/kernels/*.cpp, compiled by tt-metal at run time (the owner's rule for the
engine's form). Three programs per layer, on every core of the chip's compute grid, the same program on the 4 chips (MeshProgramDescriptor
over the 1 x 4 mesh, tt/resident/qwen36_resident/common.py:250-254); what differs per chip is in per-chip DRAM tensors at the same
addresses (mesh allocations are lock-step):

    x ROW_MAJOR (ttnn.untilize of full_hidden)  -> A gate/up  -> a scratch, TILE bf16 [G * 32, 640]
    a scratch + packed w2                        -> B down     -> contributions, ROW_MAJOR bf16 [G * 32, 2560]
    contributions                                -> C combine  -> partial, TILE bf16 [1, 1, R, 2560]

The work lists and tables come from tt/slab/moe_work.py's spec: built on the device from the routing by the dispatch program
(kernels/moe_dispatch.cpp, phase "D"; no host read, so it can be captured in the demo's slab trace), or on the host (`plan` + `upload`,
slab_check's reference).

ttnn APIs used (pinned tree): generic_op with ProgramDescriptor / KernelDescriptor / CBDescriptor / CBFormatDescriptor
(ttnn/cpp/ttnn-nanobind/program_descriptors.cpp:325, :702-790; usage tests/ttnn/unit_tests/operations/debug/test_generic_op.py:17-135);
MeshProgramDescriptor / MeshCoordinateRange as the resident (tt/resident/qwen36_resident/common.py:250-254); untilize
(ttnn/cpp/ttnn/operations/data_movement/untilize/untilize_nanobind.cpp:40-48); allocate_tensor_on_device and from_torch with
ShardTensorToMesh (ttnn/ttnn/distributed/distributed.py:731) for uint32 tables as tt/resident/fn_moe.py:984-993 does.

Knobs of phases A, B and C (named compile-time args, so each setting is its own cached program):
- role_rot (default on): a core runs its unit's roles from role_lo + (slot + slot / 8) mod the run (kernels/moe_common.hpp unit_role).
  Every expert keeps role r's weights in DRAM bank ring_order[r]; without the rotation all cores read the same bank at the same time.
- score_comp: phase A multiplies the score by moe_work.SCORE_COMP, the mean LoFi truncation of three products (on by default at LoFi and
  HiFi2, off at HiFi3 and HiFi4, whose products are exact).
- rd_mode / rd_pkt (default 2 / 11,520, from the read sweep: A 1.476 -> 0.987 ms on layer 24's real slab, every variant bit-equal; docs
  §12): the readers' DRAM read path (kernels/moe_read.hpp): 0 noc_async_read per contiguous run on the reader's NOC; 1 one-packet reads
  of rd_pkt bytes on transaction ids (the first strip in flight while the activations are read); 2 as 1, the packets alternating over both
  NOCs (both DRAM endpoints of a bank; the A and B writers issue no NOC reads, as two-NOC readers need).
- wr_noc2 (default 1, from the write sweep: B 0.569 -> 0.482 ms on layer 24's real slab, bit-equal; docs §14): the A and B writers'
  writes alternating over both NOCs, on a transaction id (kernels/moe_write.hpp; docs §17).
- c_rd2 / c_wr2 (default 1, from queue140: C 0.160 -> 0.114 ms on layer 24's real slab, bit-equal; docs §17-§18): phase C's reads /
  writes alternating over both NOCs, on transaction ids. Two-NOC traffic is only ever waited for per transaction id: a plain barrier on
  the other NOC never finishes (phase C's hang, incident 2026-12-04).
- probe (0 in every real run): kernels/moe_common.hpp kProbeNoMath / kProbeNoReads / kProbeNoXReads / kProbeNoWReads / kProbeNoWrites,
  so slab_check can time a phase without its math, without its reads, without one kind of read, or without its writes.

The contribution store (`store_kb`, default 0 = off; docs §21): the blocks of gathered row tiles below N sit in an L1 interleaved buffer
of at most `store_kb` KB a bank, the rest in the DRAM scratch at the same page (kernels/moe_store.hpp). Phase B writes and phase C reads
the same bytes in the same order, so the partial is bit-equal to the DRAM-only one. The buffer exists only between phase B's enqueue and
phase C's, inside the call (inside the slab's trace): phase A's circular buffers and the dispatch's need that L1, and nothing allocated
after the engine's captures may outlive a replay (docs/incidents/2026-12-05.md, the rule's L1 side).
"""
from __future__ import annotations

import dataclasses
import struct
from pathlib import Path
from typing import Sequence

from . import bf4_layout as L
from . import moe_work as W
from .moe_plan import HIDDEN, INTER, TILE, TOP_K

KDIR = Path(__file__).resolve().parent / "kernels"
LIST_BYTES = W.LIST_WORDS * 4
CHIPS = 4
DISPATCH_TOKENS = 128              # tokens per dispatch worker (moe_dispatch.cpp kS)
DISPATCH_CAP = 3072                # units the dispatch leader can hold per phase (worst case at 2048 rows: 384 phase A blocks x 8 roles)
DISPATCH_SCRATCH = 256 * 1024      # the dispatch cores' scratch circular buffer (moe_dispatch.cpp: the leader's layout, about 244 KB at cap)
STATUS_WORDS = 16                  # the dispatch status page: [status, gathered row tiles, 0, ...]
ERROR_WORDS = 16                   # the dispatch's errors page: per phase p, word 4p its overflow count (sticky), 4p + 1 the last bad status
DISPATCH_CAP_MIN = 128             # moe_dispatch.cpp: the radix sort's counters need cap + 128 cores >= 256
STORE_ENV = "STRATA_SLAB_MOE_STORE_KB"   # the drop-ins' contribution store, KB a bank (unset or 0: off; docs §21)
CONTRIB_PAGE = TILE * L.W2_ROLE_TILES * TILE * 2   # a contribution block, one page of the DRAM scratch and of the L1 store: 20,480 B
MARK_WORDS = 32                    # the dispatch's marks: pages 0-2 the builders' steps (A, B, C), page 3 + k worker k's (kMarkWords)
DISPATCH_WORKERS_MAX = 16
CS_DISPATCH_BUILDERS, CS_DISPATCH_PREFIX, CS_DISPATCH_WORKERS_MAX = 3, 8, 64
CS_X_SHARD_SLOTS = 2048 // TILE    # A''s reader: the x shard cores' coordinates, one slot per row tile of the largest form (ROWS_MAX)   # kernels/moe_cs_dispatch.cpp: A' B' C, the 8 prefix cores
DISPATCH_BUILDERS = 3              # moe_dispatch.cpp version 2: phases A, B and C's lists built in parallel on logical cores 0, 1, 2


@dataclasses.dataclass(frozen=True)
class CbPlan:
    """Bytes per core of each phase's circular buffers (the L1 the program needs beside what is allocated)."""

    a: int
    b: int
    c: int

    @staticmethod
    def of(mt_a: int, mt_b: int) -> "CbPlan":
        a = (LIST_BYTES + 2 * 20 * 2048 + mt_a * 80 * 2048 + 2 * L.W01_STRIP_TILES * L.TILE_BYTES + mt_a * 2048
             + mt_a * W.ROWS_WORDS * 4 + 1280 + 2 * 3 * 2048)
        b = LIST_BYTES + mt_b * 20 * 2048 + 2 * L.W2_STRIP_TILES * L.TILE_BYTES + 2 * 10 * 2048
        ct = W.C_TILES
        c = LIST_BYTES + 2 * 10 * ct * 2048 + 32 * W.TOK_WORDS * 4 + ct * 64 + ct * 2048 + 2 * ct * 2048
        return CbPlan(a, b, c)


def store_tiles(store_kb: int, banks: int, bound: int) -> int:
    """N, the gathered row tiles whose contribution blocks the L1 store holds: its 8 N pages spread over `banks` L1 banks take at most
    store_kb KB a bank (ceil(8 N / banks) pages of CONTRIB_PAGE), and never more than the form's bound of gathered row tiles."""
    if store_kb <= 0:
        return 0
    per_bank = store_kb * 1024 // CONTRIB_PAGE
    return min(per_bank * banks // L.RING, bound)


def store_share(plan, n: int) -> dict:
    """The L1 store's part of a plan (moe_work.ChipPlan or moe_cs.CsPlan) with n row tiles in L1: the plan's gathered row tiles, those
    in L1, and the share of its valid contribution rows (what B writes with valid-row writes and C reads) in them."""
    inside = total = 0
    for r in plan.experts:
        if not r.tokens:
            continue
        g0, cnt = plan.first_tile[r.expert], len(r.tokens)
        for i in range(-(-cnt // TILE)):
            v = min(TILE, cnt - TILE * i)
            total += v
            inside += v if g0 + i < n else 0
    return {"tiles": plan.tiles, "in_l1": min(n, plan.tiles), "rows_share": round(inside / total, 4) if total else 1.0}


STORE_VIEWS: list = []             # the allocator's view at B's entry, at each form's first store (docs §21; the engine's log too)


def l1_view(ttnn, mesh) -> dict:
    """The L1 allocator's view (ttnn.get_memory_view, ttnn-nanobind/device.cpp:201-210): the lowest allocated block (block-table
    addresses, as tt/resident/qwen36_resident/model.py:388-394 reads them), the largest free block a bank, the allocator's base. A report
    only: a view the runtime cannot give is None."""
    try:
        mv = ttnn.get_memory_view(mesh, ttnn.BufferType.L1)
        used = [int(b["address"]) for b in mv.block_table if b["allocated"] == "yes"]
        out = {"lowest": min(used) if used else None, "largest_free": int(mv.largest_contiguous_bytes_free_per_bank),
               "free": int(mv.total_bytes_free_per_bank), "banks": int(mv.num_banks)}
        base = getattr(ttnn, "get_allocator_base_address", None)
        out["base"] = int(base(mesh, ttnn.BufferType.L1)) if base is not None else None
        return out
    except Exception as e:                    # noqa: BLE001  (a report, never a failure)
        return {"error": f"{type(e).__name__}: {e}"}


def store_view(slab: "SlabMoe", before: dict | None) -> dict:
    """One form's first store: N, its pages a bank and address, the allocator's view just before it (the lowest buffer B and C would
    have met without it) and B's and C's circular buffers a core. Appended to STORE_VIEWS and written to stderr (the engine's log; its
    stdout is the line protocol)."""
    import json
    import sys
    cb = slab.cb_bytes() if hasattr(slab, "cb_bytes") else {"b": slab.cb.b, "c": slab.cb.c}
    rec = {"rows": slab.rows, "layout": type(slab).__name__, "n": slab.store_n, "banks": slab.l1_banks,
           "pages_a_bank": -(-slab.store_n * L.RING // max(1, slab.l1_banks)), "store_addr": slab.store.buffer_address(),
           "before": before, "cb_b": cb["b"], "cb_c": cb["c"]}
    STORE_VIEWS.append(rec)
    print("slab-moe store " + json.dumps(rec), file=sys.stderr, flush=True)
    return rec


def store_kb_env(environ=None) -> int:
    """STRATA_SLAB_MOE_STORE_KB for the drop-ins (unset: 0, off); anything but a whole number >= 0 is refused."""
    import os
    raw = (os.environ if environ is None else environ).get(STORE_ENV, "") or "0"
    try:
        kb = int(raw)
    except ValueError:
        kb = -1
    if kb < 0:
        raise ValueError(f"{STORE_ENV}={raw!r}: want the L1 store's KB a bank, a whole number (0 or unset: off)")
    return kb


def _u32(t):
    """int64 words -> int32 with the same 32 bits (ttnn.from_torch to uint32, as tt/resident/fn_moe.py:987-989)."""
    import torch
    t = t.to(torch.int64) & 0xFFFFFFFF
    return torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32)


class SlabMoe:
    """One mesh's slab MoE programs and buffers for slabs of `rows` rows. `ring_order` is the DRAM bank of each packed shard (the demo's
    qualify_live_bf4_ring, bf4.py:420-463).

    The DRAM scratch (the a scratch, the contribution blocks, the tables) is sized for `rows`; with `scratch` (a SlabMoe of at least as
    many rows on the same mesh and cores) this one allocates nothing and uses that one's: every slab form of the drop-in shares one set
    (the kernels only touch the entries of the current call: the dispatch writes every rows entry, token page and list page the phases
    read). `own_partial` False: no persistent partial either (run() then needs `out`)."""

    def __init__(self, mesh, rows: int, ring_order: Sequence[int], *, fidelity: str = "LoFi", mt_a: int = W.MT_A, mt_b: int = W.MT_B,
                 cores: int | None = None, rates: W.Rates | None = None, role_rot: bool = True, score_comp: bool | None = None,
                 probe: int = 0, rd_mode: int = 2, rd_pkt: int = 11520, wr_noc2: int = 1, c_rd2: int = 1, c_wr2: int = 1, dsort: int = 1,
                 dcost: int = 1, dpack: int = 1, dlpt: int = 1, dcap: int = DISPATCH_CAP, scratch: "SlabMoe | None" = None,
                 own_partial: bool = True, store_kb: int = 0):
        import ttnn
        self.ttnn, self.mesh, self.rows = ttnn, mesh, rows
        if rows % TILE:
            raise ValueError(f"slab rows {rows} must be whole tiles")
        if len(ring_order) != L.RING:
            raise ValueError(f"the slab MoE reads the 8-bank packed layout, got a ring of {len(ring_order)}")
        self.ring_order = [int(b) for b in ring_order]
        self.chips = mesh.get_num_devices()
        grid = mesh.compute_with_storage_grid_size()
        n = grid.x * grid.y if cores is None else min(cores, grid.x * grid.y)
        self.cores = [(i % grid.x, i // grid.x) for i in range(n)]
        full, rest = divmod(n, grid.x)
        ranges = []
        if full:
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, full - 1)))
        if rest:
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full), ttnn.CoreCoord(rest - 1, full)))
        self.core_set = ttnn.CoreRangeSet(ranges)
        self.cores_padded = -(-n // 32) * 32
        self.fidelity, self.mt_a, self.mt_b = fidelity, mt_a, mt_b
        self.role_rot, self.probe = role_rot, probe
        self.rd_mode, self.rd_pkt, self.wr_noc2 = rd_mode, rd_pkt, wr_noc2
        self.c_rd2, self.c_wr2 = c_rd2, c_wr2                                       # phase C's two-NOC reads / writes
        self.dsort, self.dcost, self.dpack, self.dlpt = dsort, dcost, dpack, dlpt   # the dispatch's speed switches (moe_dispatch.cpp)
        self.dcap = dcap                 # the dispatch's units per phase (a smaller one forces its overflow path: slab_check --overflow-check)
        self.score_comp = fidelity in W.TRUNCATING_FIDELITIES if score_comp is None else score_comp
        self.rates = rates or W.Rates()
        self.cb = CbPlan.of(mt_a, mt_b)
        dram = ttnn.DRAM_MEMORY_CONFIG
        alloc = lambda shape, dtype, layout: ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, mesh, dram)  # noqa: E731
        self.shares = scratch is not None
        if scratch is None:
            self.rows_cap = rows                       # the token table's pages
            self._scratch(rows)
            self.tables: dict[str, object] = {}
        else:
            if scratch.mesh is not mesh or scratch.rows_cap < rows or scratch.cores != self.cores:
                raise ValueError(f"a {rows}-row slab cannot use the scratch of a {scratch.rows_cap}-row one on other cores or another mesh")
            self.rows_cap, self.tiles_max = scratch.rows_cap, scratch.tiles_max
            self.a, self.contrib = scratch.a, scratch.contrib
            self.tables = scratch.tables               # the same dict: ensure_tables / upload on either fill both
        self.partial = alloc([1, 1, rows, HIDDEN], ttnn.bfloat16, ttnn.TILE_LAYOUT) if own_partial else None
        self.plans: list[W.ChipPlan] = []
        self.indices = self.scores = None
        self.x_rm = None
        self.keep_x = True               # keep the last untilized x (slab_check's traces read it); the drop-in frees it after phase A
        # the contribution store (docs §21): N row tiles' blocks in L1, allocated for phase B and freed after phase C
        self.store_kb, self.store, self.store_seen = store_kb, None, False
        self.l1_banks = int(ttnn.get_memory_view(mesh, ttnn.BufferType.L1).num_banks) if store_kb > 0 else 0
        self.store_n = store_tiles(store_kb, self.l1_banks, self.form_tiles_bound())
        if self.store_n > self.tiles_max:
            raise ValueError(f"the L1 store's {self.store_n} row tiles exceed the scratch's {self.tiles_max}")

    def _scratch(self, rows: int):
        """The a scratch and the contribution blocks, sized for the bound of gathered row tiles."""
        ttnn = self.ttnn
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.tiles_max = W.tiles_bound(rows)
        self.a = ttnn.allocate_tensor_on_device(ttnn.Shape([self.tiles_max * TILE, INTER]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, dram)
        # the contributions in (row tile, role) blocks: one 20,480 B page per block [32, 320] (contrib_page; docs §16)
        self.contrib = ttnn.allocate_tensor_on_device(ttnn.Shape([self.tiles_max * L.RING, TILE * L.W2_ROLE_TILES * TILE]),
                                                      ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, dram)

    def form_tiles_bound(self) -> int:
        """Gathered row tiles this form's slab can need (the L1 store never holds more)."""
        return W.tiles_bound(self.rows)

    def _store_open(self) -> None:
        """The L1 store for phase B's writes and phase C's reads: [8 N, 10,240] bf16 ROW_MAJOR, L1 interleaved (one 20,480 B page per
        block, as the DRAM scratch). Allocated here, inside the call, so a trace that captures the call holds it only between B and C.
        The first allocation of each form reports the allocator's view at B's entry (store_view)."""
        if self.store is None and self.store_n:
            ttnn = self.ttnn
            before = None if self.store_seen else l1_view(ttnn, self.mesh)
            self.store = ttnn.allocate_tensor_on_device(ttnn.Shape([self.store_n * L.RING, TILE * L.W2_ROLE_TILES * TILE]),
                                                        ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.L1_MEMORY_CONFIG)
            if not self.store_seen:
                self.store_seen = True
                store_view(self, before)

    def _store_close(self) -> None:
        if self.store is not None:
            self.ttnn.deallocate(self.store)
            self.store = None

    def _store_args(self) -> list:
        """Phase B's writer's and phase C's reader's store args: the L1 buffer (0 without one) and its pages (8 N)."""
        if self.store is None:
            return [0, 0]
        return [self.store.buffer_address(), self.store_n * L.RING]

    def _store_io(self) -> list:
        return [] if self.store is None else [self.store]

    # ---- host side: the plans and their images --------------------------------------------------------------------------------------
    def plan(self, indices, scores) -> list[W.ChipPlan]:
        """Every chip's plan for one slab's routing (indices [R, 10] global ids, scores [R, 10])."""
        if len(indices) != self.rows:
            raise ValueError(f"routing has {len(indices)} rows, the programs are built for {self.rows}")
        self.indices, self.scores = indices, scores
        self.plans = [W.build(indices, scores, c, len(self.cores), self.rates, self.mt_a, self.mt_b) for c in range(self.chips)]
        return self.plans

    def _put(self, per_chip):
        """Per-chip uint32 images (int64 words) -> one DRAM tensor, chip c's slice on chip c."""
        import torch
        ttnn = self.ttnn
        host = _u32(torch.cat(per_chip, dim=0))
        return ttnn.from_torch(host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))

    def upload(self, plans: Sequence[W.ChipPlan] | None = None) -> None:
        """The host-built tables and lists as the DRAM tensors the phases read (replacing the dispatch's)."""
        plans = list(plans or self.plans)
        for t in self.tables.values():
            self.ttnn.deallocate(t)
        self.tables.clear()                             # (in place: a shared dict stays shared)
        self.tables.update({
            "list_a": self._put([W.list_image(p.a, self.cores_padded) for p in plans]),
            "list_b": self._put([W.list_image(p.b, self.cores_padded) for p in plans]),
            "list_c": self._put([W.list_image(p.c, self.cores_padded) for p in plans]),
            "rows": self._put([W.rows_image(p, self.tiles_max) for p in plans]),
            "tok": self._put([W.tok_image(p) for p in plans]),
        })

    def ensure_tables(self) -> None:
        """The tables the dispatch writes, allocated (zeroed) once, before any trace capture."""
        import torch
        if "status" in self.tables:
            return
        for t in self.tables.values():
            self.ttnn.deallocate(t)
        z = lambda rows, words: [torch.zeros(rows, words, dtype=torch.int64) for _ in range(self.chips)]  # noqa: E731
        self.tables.clear()                             # (in place: a shared dict stays shared)
        self.tables.update({
            "list_a": self._put(z(self.cores_padded, W.LIST_WORDS)), "list_b": self._put(z(self.cores_padded, W.LIST_WORDS)),
            "list_c": self._put(z(self.cores_padded, W.LIST_WORDS)), "rows": self._put(z(self.tiles_max, W.ROWS_WORDS)),
            "tok": self._put(z(self.rows_cap // TILE, TILE * W.TOK_WORDS)), "status": self._put(z(1, STATUS_WORDS)),
            "errors": self._put(z(1, ERROR_WORDS)),
            "marks": self._put(z(self.mark_pages(), MARK_WORDS)),
        })

    def mark_pages(self) -> int:
        """The dispatch's marks tensor: one page per dispatch core (builders, then workers)."""
        return DISPATCH_BUILDERS + DISPATCH_WORKERS_MAX

    # ---- the programs -----------------------------------------------------------------------------------------------------------------
    def _cb(self, index: int, dtype, page: int, pages: int):
        ttnn = self.ttnn
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)
        return ttnn.CBDescriptor(total_size=page * pages, core_ranges=self.core_set, format_descriptors=[fmt])

    def _kernels(self, name: str, named: list, common: dict, compute_named: list | None = None):
        """reader (RISCV_1, NOC 1), writer (RISCV_0, NOC 0), compute: kernels/moe_<name>_{reader,writer,compute}.cpp. Each of the three
        gets the core's slot as runtime arg 0 (the list page it reads, and the start of its role rotation)."""
        ttnn = self.ttnn

        def slots():
            rt = ttnn.RuntimeArgs()
            for slot, (x, y) in enumerate(self.cores):
                rt[x][y] = [slot]
            return rt
        cc = ttnn.ComputeConfigDescriptor()
        cc.math_fidelity = getattr(ttnn.MathFidelity, self.fidelity)
        cc.fp32_dest_acc_en = True
        cc.dst_full_sync_en = True
        cc.math_approx_mode = False

        def k(role, config, rt_args, common_args, names):
            return ttnn.KernelDescriptor(
                kernel_source=str(KDIR / f"moe_{name}_{role}.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_set, named_compile_time_args=names, runtime_args=rt_args,
                common_runtime_args=common_args, config=config)
        return [
            k("reader", ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.RISCV_1_default),
              slots(), common["reader"], named),
            k("writer", ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default),
              slots(), common["writer"], named),
            k("compute", cc, slots(), [], compute_named if compute_named is not None else named),
        ]

    def program_dispatch(self, scores, indices):
        """Phase 0: per chip three builders (logical cores 0, 1, 2: phases A, B, C's lists) and R / 128 workers (cores 3 ..), one
        data-movement kernel each (RISCV_0, NOC 0); per-chip programs (the chip's index is a common runtime arg), as the resident builds
        them (tt/resident/qwen36_resident/model.py:3391); NOC coordinates from mesh.worker_core_from_logical_core (model.py:1460): every
        worker writes its report to every dispatch core."""
        ttnn = self.ttnn
        workers = self.rows // DISPATCH_TOKENS
        if self.rows % DISPATCH_TOKENS or not 1 <= workers <= DISPATCH_WORKERS_MAX:
            raise ValueError(f"the dispatch takes 128 to 2048 rows in steps of 128, got {self.rows}")
        cores = self.cores[: DISPATCH_BUILDERS + workers]
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])
        phys = [self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for x, y in cores]
        rt = ttnn.RuntimeArgs()
        for i, (x, y) in enumerate(cores):
            rt[x][y] = [(0, 2, 3)[i], 0] if i < DISPATCH_BUILDERS else [1, i - DISPATCH_BUILDERS]
        if not DISPATCH_CAP_MIN <= self.dcap <= DISPATCH_CAP:
            raise ValueError(f"dcap {self.dcap}: the dispatch takes {DISPATCH_CAP_MIN} to {DISPATCH_CAP} units per phase")
        named = [("cap", int(self.dcap)), ("mt_a", self.mt_a), ("mt_b", self.mt_b), ("list_bytes", LIST_BYTES), ("sem_reports", 0),
                 ("scratch_bytes", DISPATCH_SCRATCH), ("dsort", int(self.dsort)), ("dcost", int(self.dcost)), ("dpack", int(self.dpack)),
                 ("dlpt", int(self.dlpt))] + list(zip(("chip_bpns", "core_bpns", "a_tile_ns", "b_tile_ns", "unit_ns"), self.rates.words()))
        t = self.tables
        pd = ttnn.MeshProgramDescriptor()
        for chip in range(self.chips):
            common = [chip, self.rows, workers, t["errors"].buffer_address(), 0, indices.buffer_address(), scores.buffer_address(),
                      t["rows"].buffer_address(), t["tok"].buffer_address(), t["list_a"].buffer_address(), t["list_b"].buffer_address(),
                      t["list_c"].buffer_address(), t["status"].buffer_address(), len(self.cores), t["marks"].buffer_address()]
            for p in phys:
                common += [p.x, p.y]
            kernel = ttnn.KernelDescriptor(
                kernel_source=str(KDIR / "moe_dispatch.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set, named_compile_time_args=named, runtime_args=rt, common_runtime_args=common,
                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default))
            fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=DISPATCH_SCRATCH)
            cbs = [ttnn.CBDescriptor(total_size=DISPATCH_SCRATCH, core_ranges=core_set, format_descriptors=[fmt])]
            sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=core_set, initial_value=0)]
            coord = ttnn.MeshCoordinate(0, chip)
            pd[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(kernels=[kernel], semaphores=sems, cbs=cbs)
        return pd

    def dispatch(self, scores, indices) -> None:
        """Enqueue phase 0 on the routing tensors ([1, 1, R, 10] ROW_MAJOR BF16 / UINT16 in DRAM, replicated)."""
        self.ensure_tables()
        t = self.tables
        self.ttnn.generic_op([indices, scores, t["rows"], t["tok"], t["list_a"], t["list_b"], t["list_c"], t["marks"], t["errors"], t["status"]],
                             self.program_dispatch(scores, indices))

    def overflow_counts(self) -> list[list[int]]:
        """Per chip, the dispatch's overflow count of phases A, B and C since the tables were zeroed (a device read: never during a
        capture)."""
        import torch
        ttnn = self.ttnn
        if "errors" not in self.tables:
            return [[0, 0, 0] for _ in range(self.chips)]
        out = []
        for d in ttnn.get_device_tensors(self.tables["errors"]):
            w = ttnn.to_torch(d).to(torch.int64).reshape(-1) & 0xFFFFFFFF
            out.append([int(w[4 * p]) for p in range(3)])
        return out

    def _mesh_program(self, kernels, cbs, semaphores=()):
        ttnn = self.ttnn
        program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=list(semaphores), cbs=cbs)
        pd = ttnn.MeshProgramDescriptor()
        pd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, self.chips - 1))] = program
        return pd

    def _banks(self) -> list:
        return [(f"bank{i}", b) for i, b in enumerate(self.ring_order)]

    def _knobs(self, phase: str) -> list:
        """The role rotation, the probe, the read path and (phase A) the score compensation as named compile-time args."""
        out = [("role_rot", int(self.role_rot)), ("probe", int(self.probe)), ("rd_mode", int(self.rd_mode)), ("rd_pkt", int(self.rd_pkt)),
               ("wr_noc2", int(self.wr_noc2))]
        if phase == "a":
            out.append(("score_comp", score_comp_bits() if self.score_comp else 0))
        return out

    def program_a(self, x_rm, w01):
        ttnn = self.ttnn
        named = [("mt_max", self.mt_a), ("list_bytes", LIST_BYTES), *self._banks(), *self._knobs("a")]
        common = {"reader": [self.tables["list_a"].buffer_address(), self.tables["rows"].buffer_address(), x_rm.buffer_address(),
                             w01.buffer_address()],
                  "writer": [self.a.buffer_address()]}
        cbs = [self._cb(0, ttnn.uint32, LIST_BYTES, 1), self._cb(1, ttnn.bfloat16, 2048, 2 * 20),
               self._cb(2, ttnn.bfloat16, 2048, self.mt_a * 80), self._cb(3, ttnn.bfloat4_b, L.TILE_BYTES, 2 * L.W01_STRIP_TILES),
               self._cb(4, ttnn.bfloat16, 2048, self.mt_a), self._cb(5, ttnn.uint32, self.mt_a * W.ROWS_WORDS * 4 + 1280, 1),
               self._cb(16, ttnn.bfloat16, 2048, 2 * 3)]
        return self._mesh_program(self._kernels("a", named, common), cbs)

    def program_b(self, w2):
        ttnn = self.ttnn
        named = [("mt_max", self.mt_b), ("list_bytes", LIST_BYTES), *self._banks(), *self._knobs("b")]
        common = {"reader": [self.tables["list_b"].buffer_address(), self.a.buffer_address(), w2.buffer_address()],
                  "writer": [self.contrib.buffer_address(), *self._store_args()]}
        cbs = [self._cb(0, ttnn.uint32, LIST_BYTES, 1), self._cb(1, ttnn.bfloat16, 2048, self.mt_b * 20),
               self._cb(2, ttnn.bfloat4_b, L.TILE_BYTES, 2 * L.W2_STRIP_TILES), self._cb(16, ttnn.bfloat16, 2048, 2 * 10)]
        return self._mesh_program(self._kernels("b", named, common), cbs)

    def program_c(self, partial=None):
        ttnn = self.ttnn
        named = [("list_bytes", LIST_BYTES), ("c_rd2", int(self.c_rd2)), ("c_wr2", int(self.c_wr2))]
        common = {"reader": [self.tables["list_c"].buffer_address(), self.tables["tok"].buffer_address(), self.contrib.buffer_address(),
                             *self._store_args()],
                  "writer": [(self.partial if partial is None else partial).buffer_address()]}
        ct = W.C_TILES
        cbs = [self._cb(0, ttnn.uint32, LIST_BYTES, 1), self._cb(1, ttnn.bfloat16, 2048, 2 * 10 * ct),
               self._cb(2, ttnn.uint32, 32 * W.TOK_WORDS * 4 + ct * 64, 1), self._cb(3, ttnn.bfloat16, 2048, ct),
               self._cb(16, ttnn.bfloat16, 2048, 2 * ct)]
        return self._mesh_program(self._kernels("c", named, common), cbs)

    # ---- running ----------------------------------------------------------------------------------------------------------------------
    def untilize(self, full_hidden):
        """x as ROW_MAJOR rows (one 5,120 B page per token) for phase A's gather; kept until the next call (a trace that captured it
        reads its address)."""
        ttnn = self.ttnn
        self.x_rm = ttnn.untilize(full_hidden, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return self.x_rm

    def run(self, full_hidden, w01, w2, phases: str = "XABC", routing=None, out=None):
        """Enqueue the phases (D = the dispatch from `routing` = (scores, indices), X = the untilize) on the tables (the dispatch's, or the
        uploaded plans'); returns the partial [1, 1, R, 2560] BF16 TILE: `out` if given, else a persistent buffer the next call overwrites.
        Only enqueues device work."""
        ttnn = self.ttnn
        if set(phases) - set("BC"):
            self._store_close()          # a store left by a call of phase B alone: never alive under D, X or A (their L1)
        if "D" in phases:
            self.dispatch(*routing)
        if not self.tables:
            raise RuntimeError("dispatch or upload() the plans before run()")
        if "X" in phases or ("A" in phases and self.x_rm is None):
            # (only A reads x: a call of B or C alone untilizes nothing, so it leaves no x behind, in L1 for the column-split shard)
            self.untilize(full_hidden)
        if "A" in phases:
            ttnn.generic_op([self.x_rm, w01, self.tables["rows"], self.tables["list_a"], self.a], self.program_a(self.x_rm, w01))
            if not self.keep_x:
                ttnn.deallocate(self.x_rm)
                self.x_rm = None
        partial = self.partial if out is None else out
        if partial is None and "C" in phases:
            raise RuntimeError("this SlabMoe has no partial of its own (own_partial=False): give run() an `out`")
        if "B" in phases:
            self._store_open()
            ttnn.generic_op([self.a, w2, self.tables["list_b"], *self._store_io(), self.contrib], self.program_b(w2))
        if "C" in phases:
            self._store_open()           # (phase C alone, a timing trace: a store to read)
            ttnn.generic_op([self.contrib, *self._store_io(), self.tables["tok"], self.tables["list_c"], partial], self.program_c(partial))
            self._store_close()
            # the store never outlives the call that reads it: a slab trace holds it only between B and C (docs §21)
            assert self.store is None
        return partial

    def close(self) -> None:
        """Frees this one's buffers; one that shares another's scratch frees only its own (the partial, the last x)."""
        ttnn = self.ttnn
        self._store_close()
        owned = [self.partial, self.x_rm] + ([] if self.shares else [self.a, self.contrib, *self.tables.values()])
        for t in owned:
            if t is not None:
                ttnn.deallocate(t)
        if not self.shares:
            self.tables.clear()
        self.tables = {}
        self.a = self.contrib = self.partial = self.x_rm = None


class SlabMoeCs(SlabMoe):
    """The slab MoE on the column-split expert layout (docs/tt/prefill-rp1-slab-moe.md §20; tt/slab/moe_cs.py): every chip runs every pair
    at a quarter width with the same lists. Phases X' (x untilized to DRAM rows, or to an L1 shard: x_src 1), A' and B'
    (kernels/moe_cs_{a,b}_*.cpp) and today's C. The lists and tables are host-built (plan / upload): the device dispatch for this layout
    comes after gate G2. `w_slots`: A''s W01 slots (2 prefetches the next unit's, only with x_src 0); `wr_valid`: B' writes only a
    block's valid rows; `split_den`: hot experts' row blocks are cut while over 1 / split_den of a core's fair share."""

    def __init__(self, mesh, rows: int, ring_order: Sequence[int], *, x_src: int = 1, w_slots: int = 1, wr_valid: int = 1,
                 mt_b: int = 16, split_den: int = 2, schedule: str = "lpt", rd_pkt: int = 14400, **kw):
        from . import moe_cs as CS
        self.CS = CS
        if w_slots not in (1, 2) or (w_slots == 2 and x_src):
            raise ValueError("w_slots 2 (the next unit's W01 prefetched) fits only with x_src 0 (no x shard in L1)")
        if CS.W01_PIECE_BYTES % rd_pkt or CS.W2_PIECE_BYTES % rd_pkt:
            raise ValueError(f"rd_pkt {rd_pkt} must divide the 57,600 B and 28,800 B pieces")
        self.x_src, self.w_slots, self.wr_valid, self.split_den, self.schedule = x_src, w_slots, wr_valid, split_den, schedule
        super().__init__(mesh, rows, ring_order, mt_b=mt_b, rd_pkt=rd_pkt, **kw)
        self.cs_plan = None

    def _scratch(self, rows: int):
        """The a scratch [G * 32, 160] and the contribution blocks for this layout's bound of gathered row tiles."""
        ttnn = self.ttnn
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.tiles_max = self.CS.tiles_bound(rows)
        self.a = ttnn.allocate_tensor_on_device(ttnn.Shape([self.tiles_max * TILE, self.CS.CS_COLS * TILE]), ttnn.bfloat16,
                                                ttnn.TILE_LAYOUT, self.mesh, dram)
        self.contrib = ttnn.allocate_tensor_on_device(ttnn.Shape([self.tiles_max * L.RING, TILE * L.W2_ROLE_TILES * TILE]),
                                                      ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, dram)

    def plan(self, indices, scores):
        if len(indices) != self.rows:
            raise ValueError(f"routing has {len(indices)} rows, the programs are built for {self.rows}")
        self.indices, self.scores = indices, scores
        self.cs_plan = self.CS.build_cs(indices, scores, len(self.cores), self.rates, mt_b=self.mt_b, x_l1=bool(self.x_src),
                                        wr_valid=bool(self.wr_valid), split_den=self.split_den, schedule=self.schedule)
        self.plans = [self.cs_plan] * self.chips          # the same lists and tables on every chip
        return self.plans

    def form_tiles_bound(self) -> int:
        return self.CS.tiles_bound(self.rows)

    def mt_max_a(self) -> int:
        return max((u.mt for units in self.cs_plan.a for u in units), default=1)

    def untilize(self, full_hidden):
        """x_src 0: ROW_MAJOR rows in DRAM (as SlabMoe). x_src 1: an L1 HEIGHT_SHARDED ROW_MAJOR tensor, row tile j on core j of the grid
        (one [32, 2560] shard, 163,840 B, per core; the untilize's multi-core factory writes the shards, ttnn/cpp/ttnn/operations/
        data_movement/untilize/device/untilize_device_operation.cpp:161-189, :373-385)."""
        ttnn = self.ttnn
        if not self.x_src:
            return super().untilize(full_hidden)
        n = self.rows // TILE
        if n > len(self.cores):
            raise ValueError(f"the x shard needs {n} cores, the grid has {len(self.cores)}")
        if self.x_rm is not None:          # one shard in L1 at a time: a timing trace's calls reuse its address (they run in order)
            ttnn.deallocate(self.x_rm)
            self.x_rm = None
        ranges = [ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in self.cores[:n]]
        spec = ttnn.ShardSpec(ttnn.CoreRangeSet(ranges), [TILE, HIDDEN], ttnn.ShardOrientation.ROW_MAJOR)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
        self.x_rm = ttnn.untilize(full_hidden, memory_config=mc)
        return self.x_rm

    def _shard_coords(self) -> list[int]:
        """The x shard cores' NOC coordinates (x | y << 16) for A''s reader, padded with zeros to CS_X_SHARD_SLOTS: every form's A'
        program then has the same per-core runtime-arg count. generic_op's cache key hashes the kernels, their compile-time args and the
        counts of common args and of per-core arg lists, not each core's arg count (ttnn/cpp/ttnn/operations/generic/device/
        generic_op_device_operation.cpp:57-75), so the 1,024-row form hit the 2,048-row form's program and failed its override (65 against
        33 args: queue195's plumbing smoke). The reader reads only the entries of its rows (kernels/moe_cs_a_reader.cpp)."""
        ttnn = self.ttnn
        n = self.rows // TILE
        if n > CS_X_SHARD_SLOTS:
            raise ValueError(f"the x shard of {self.rows} rows needs {n} cores; A''s reader takes {CS_X_SHARD_SLOTS}")
        out = []
        for x, y in self.cores[:n]:
            p = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            out.append(int(p.x) | int(p.y) << 16)
        return out + [0] * (CS_X_SHARD_SLOTS - n)

    def _cs_kernels(self, name: str, named: list, common: dict, reader_extra: list):
        """reader (RISCV_1, NOC 1), writer (RISCV_0, NOC 0), compute: kernels/moe_cs_<name>_*.cpp; runtime arg 0 the core's slot, the
        reader's then `reader_extra`."""
        ttnn = self.ttnn

        def slots(extra):
            rt = ttnn.RuntimeArgs()
            for slot, (x, y) in enumerate(self.cores):
                rt[x][y] = [slot, *extra]
            return rt
        cc = ttnn.ComputeConfigDescriptor()
        cc.math_fidelity = getattr(ttnn.MathFidelity, self.fidelity)
        cc.fp32_dest_acc_en = True
        cc.dst_full_sync_en = True
        cc.math_approx_mode = False

        def k(role, config, rt_args, common_args):
            return ttnn.KernelDescriptor(
                kernel_source=str(KDIR / f"moe_cs_{name}_{role}.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_set, named_compile_time_args=named, runtime_args=rt_args, common_runtime_args=common_args,
                config=config)
        return [
            k("reader", ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.RISCV_1_default),
              slots(reader_extra), common["reader"]),
            k("writer", ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default),
              slots([]), common["writer"]),
            k("compute", cc, slots([]), []),
        ]

    def program_a(self, x_rm, w01):
        ttnn, CS = self.ttnn, self.CS
        named = [("list_bytes", LIST_BYTES), ("x_src", int(self.x_src)), *self._banks(), *self._knobs("a")]
        common = {"reader": [self.tables["list_a"].buffer_address(), self.tables["rows"].buffer_address(), x_rm.buffer_address(),
                             w01.buffer_address()],
                  "writer": [self.a.buffer_address()]}
        cbs = [self._cb(0, ttnn.uint32, LIST_BYTES, 1), self._cb(1, ttnn.bfloat16, 2048, 2 * 20), self._cb(2, ttnn.bfloat16, 2048, 80),
               self._cb(3, ttnn.bfloat4_b, L.TILE_BYTES, self.w_slots * CS.RING * CS.W01_PIECE_TILES),
               self._cb(4, ttnn.bfloat16, 2048, 2), self._cb(5, ttnn.uint32, W.ROWS_WORDS * 4 + 1280, 1),
               self._cb(16, ttnn.bfloat16, 2048, 2 * CS.CS_COLS)]
        return self._mesh_program(self._cs_kernels("a", named, common, self._shard_coords() if self.x_src else []), cbs)

    def program_b(self, w2):
        ttnn, CS = self.ttnn, self.CS
        named = [("mt_max", self.mt_b), ("list_bytes", LIST_BYTES), ("wr_valid", int(self.wr_valid)), *self._banks(), *self._knobs("b")]
        common = {"reader": [self.tables["list_b"].buffer_address(), self.a.buffer_address(), w2.buffer_address()],
                  "writer": [self.contrib.buffer_address(), *self._store_args()]}
        cbs = [self._cb(0, ttnn.uint32, LIST_BYTES, 1), self._cb(1, ttnn.bfloat16, 2048, self.mt_b * CS.CS_COLS),
               self._cb(2, ttnn.bfloat4_b, L.TILE_BYTES, 2 * CS.W2_PIECE_TILES), self._cb(16, ttnn.bfloat16, 2048, 2 * 10)]
        return self._mesh_program(self._cs_kernels("b", named, common, []), cbs)

    def run(self, full_hidden, w01, w2, phases: str = "XABC", routing=None, out=None):
        """D' (from `routing` = (scores, indices)), X', A', B', C; w01 / w2 the column-split tensors in the demo's shapes (moe_cs.py). As
        SlabMoe.run."""
        return super().run(full_hidden, w01, w2, phases=phases, routing=routing, out=out)

    # ---- D', the dispatch on the device (kernels/moe_cs_dispatch.cpp; docs/tt/prefill-rp1-slab-moe.md §20.4) ------------------------
    def dispatch_tokens(self) -> int:
        """Tokens a worker: 64, or 32 for a form of an odd number of row tiles."""
        return 64 if self.rows % 64 == 0 else 32

    def mark_pages(self) -> int:
        return CS_DISPATCH_BUILDERS + CS_DISPATCH_PREFIX + CS_DISPATCH_WORKERS_MAX

    def program_dispatch(self, scores, indices):
        """D': builders A', B', C (logical cores 0, 1, 2), the 8 prefix cores (3 .. 10) and R / tokens workers (11 ..), one data-movement
        kernel each (RISCV_0, NOC 0) with 4 semaphores; one program for the mesh (every chip builds the same lists; nothing is per chip).
        NOC coordinates from mesh.worker_core_from_logical_core, as the packed dispatch's (tt/resident/qwen36_resident/model.py:1460)."""
        ttnn = self.ttnn
        tokens = self.dispatch_tokens()
        workers = self.rows // tokens
        if self.rows % 32 or not 1 <= workers <= CS_DISPATCH_WORKERS_MAX:
            raise ValueError(f"the column-split dispatch takes 32 to {32 * CS_DISPATCH_WORKERS_MAX} rows in row tiles, got {self.rows}")
        n_cores = CS_DISPATCH_BUILDERS + CS_DISPATCH_PREFIX + workers
        if n_cores > len(self.cores):
            raise ValueError(f"D' needs {n_cores} cores, the grid has {len(self.cores)}")
        cores = self.cores[:n_cores]
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])
        phys = [self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for x, y in cores]
        rt = ttnn.RuntimeArgs()
        for i, (x, y) in enumerate(cores):
            if i < CS_DISPATCH_BUILDERS:
                rt[x][y] = [(0, 2, 3)[i], 0]
            elif i < CS_DISPATCH_BUILDERS + CS_DISPATCH_PREFIX:
                rt[x][y] = [4, i - CS_DISPATCH_BUILDERS]
            else:
                rt[x][y] = [1, i - CS_DISPATCH_BUILDERS - CS_DISPATCH_PREFIX]
        named = [("cap", int(self.dcap)), ("scratch_bytes", DISPATCH_SCRATCH), ("tokens", tokens), ("mt_b", self.mt_b),
                 ("x_src", int(self.x_src)), ("wr_valid", int(self.wr_valid)), ("split_den", int(self.split_den)),
                 ("list_bytes", LIST_BYTES)] + list(zip(("chip_bpns", "core_bpns", "a_tile_ns", "b_tile_ns", "unit_ns"), self.rates.words()))
        t = self.tables
        common = [self.rows, workers, t["errors"].buffer_address(), indices.buffer_address(), scores.buffer_address(),
                  t["rows"].buffer_address(), t["tok"].buffer_address(), t["list_a"].buffer_address(), t["list_b"].buffer_address(),
                  t["list_c"].buffer_address(), t["status"].buffer_address(), len(self.cores), t["marks"].buffer_address()]
        for p in phys:
            common += [p.x, p.y]
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "moe_cs_dispatch.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set, named_compile_time_args=named, runtime_args=rt, common_runtime_args=common,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default))
        fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=DISPATCH_SCRATCH)
        cbs = [ttnn.CBDescriptor(total_size=DISPATCH_SCRATCH, core_ranges=core_set, format_descriptors=[fmt])]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=core_set, initial_value=0) for i in range(4)]
        return self._mesh_program([kernel], cbs, sems)

    def cb_bytes(self) -> dict:
        """Per core, each phase's circular buffers (the L1 the programs need beside what is allocated), and the x shard."""
        CS = self.CS
        a = (LIST_BYTES + 2 * 20 * 2048 + 80 * 2048 + self.w_slots * CS.RING * CS.W01_PIECE_BYTES + 2 * 2048 + W.ROWS_WORDS * 4 + 1280
             + 2 * CS.CS_COLS * 2048)
        b = LIST_BYTES + self.mt_b * CS.CS_COLS * 2048 + 2 * CS.W2_PIECE_BYTES + 2 * 10 * 2048
        return {"a": a, "b": b, "c": self.cb.c, "x_shard": CS.X_SHARD_BYTES if self.x_src else 0}


def contrib_rows(blocks, tiles: int | None = None):
    """The contribution buffer as the device holds it ([G * 8, 10,240] bf16: page g * 8 + (role + g) mod 8 is the block (g, role), 32 rows x
    320 columns; kernels/moe_common.hpp contrib_page) -> its logical rows [G * 32, 2560] (gathered row 32 g + r, columns 320 role ...)."""
    import torch
    t = blocks.reshape(-1, L.RING, TILE, L.W2_ROLE_TILES * TILE)
    G = t.shape[0] if tiles is None else tiles
    t = t[:G]
    g = torch.arange(G)[:, None]
    slot = (torch.arange(L.RING)[None, :] + g) % L.RING                         # role r's page slot in row tile g
    by_role = torch.gather(t, 1, slot[:, :, None, None].expand(G, L.RING, TILE, L.W2_ROLE_TILES * TILE))
    return by_role.permute(0, 2, 1, 3).reshape(G * TILE, HIDDEN)


def score_comp_bits() -> int:
    """moe_work.SCORE_COMP as the fp32 bit pattern the kernel's mul_unary_tile takes."""
    return struct.unpack("<I", struct.pack("<f", W.SCORE_COMP))[0]


def routing_to_host(routing_scores, routing_indices):
    """A replicated routing pair on the mesh -> (indices [R, 10] int64, scores [R, 10] float32) from chip 0."""
    import torch
    import ttnn
    ind = ttnn.to_torch(ttnn.get_device_tensors(routing_indices)[0]).to(torch.int64) & 0xFFFF
    sc = ttnn.to_torch(ttnn.get_device_tensors(routing_scores)[0]).float()
    return ind.reshape(-1, ind.shape[-1]), sc.reshape(-1, sc.shape[-1])


# ---- the drop-in (QWEN38_SLAB_MOE=slab.moe:routed_partial; the demo hook of tt/patches/p1-slab-moe) ------------------------------------------
# The engine's `--prefill-moe slab` sets it (tt/engine/engine_main.py). The demo calls it for every slab's MoE (each slab form, padded or
# not, and the MTP layer's slab pass), eagerly in its warm passes and while it captures the slab traces, so it only enqueues device work
# after its first call (docs/tt/prefill-rp1-slab-moe.md §18).
ROWS_MAX = 2048                    # the largest slab form (the demo's contracts; tt/engine/engine_main.py SLAB_ROWS)
_SCRATCH: dict = {}                # id(mesh) -> the ROWS_MAX SlabMoe that owns the DRAM scratch every form shares
_SLABS: dict = {}                  # (id(mesh), rows) -> the SlabMoe of that form (on the shared scratch)
_CS_SCRATCH: dict = {}             # the column-split drop-in's (routed_partial_cs): id(mesh) -> the ROWS_MAX SlabMoeCs owning the scratch
_CS_FORMS: dict = {}               #   (id(mesh), rows, x_src) -> the SlabMoeCs of that form (on the shared scratch)
STATS = {"calls": 0, "forms": [], "overflows": 0}   # for the engine's INFO and the evidence: calls so far (warm passes and captures),
                                                    # forms built, the dispatch overflows seen by check_overflows


class SlabMoeOverflow(RuntimeError):
    """The dispatch overflowed in a slab since the last check: that phase did nothing, so the prefill's state is wrong."""


def check_inputs(ttnn, full_hidden, routing, rows: int) -> None:
    """What the kernels read, as the demo hands it over (ttnn/moe.py: the all-gathered x, :790-796; the routing, :898-904): x BF16 TILE,
    the routing ROW_MAJOR BF16 scores and UINT16 ids, [1, 1, rows, ...], DRAM interleaved (InterleavedAddrGen<true> in the kernels).
    Anything else is refused: the kernels would read the wrong memory."""
    want = (("full_hidden", full_hidden, ttnn.bfloat16, ttnn.TILE_LAYOUT, (1, 1, rows, HIDDEN)),
            ("routing.scores", routing.scores, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, (1, 1, rows, TOP_K)),
            ("routing.indices", routing.indices, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, (1, 1, rows, TOP_K)))
    for name, t, dtype, layout, shape in want:
        mc = t.memory_config()
        got = (tuple(int(v) for v in t.shape), t.dtype, t.layout, mc.buffer_type, mc.memory_layout)
        if got != (shape, dtype, layout, ttnn.BufferType.DRAM, ttnn.TensorMemoryLayout.INTERLEAVED):
            raise RuntimeError(f"slab.moe.routed_partial: {name} is {got}, the kernels read {(shape, dtype, layout)} DRAM INTERLEAVED")
    if rows % DISPATCH_TOKENS or not DISPATCH_TOKENS <= rows <= ROWS_MAX:
        raise RuntimeError(f"slab.moe.routed_partial: a slab of {rows} rows; the dispatch takes {DISPATCH_TOKENS} to {ROWS_MAX} in steps of "
                           f"{DISPATCH_TOKENS}")


def slab_for(mesh, rows: int) -> SlabMoe:
    """The SlabMoe of a slab form. The first call on a mesh allocates the shared DRAM scratch (sized for ROWS_MAX) and zeroes its tables
    (host writes): the demo's eager warm pass, before any capture. Later forms allocate nothing on the device but their L1 contribution
    store, inside each call (STRATA_SLAB_MOE_STORE_KB; off unless set, docs §21)."""
    import importlib
    key = (id(mesh), rows)
    slab = _SLABS.get(key)
    if slab is not None:
        return slab
    store_kb = store_kb_env()
    owner = _SCRATCH.get(id(mesh))
    if owner is None:
        bf4 = importlib.import_module("models.demos.blackhole.qwen38_flash_next.ttnn.bf4")
        owner = SlabMoe(mesh, ROWS_MAX, bf4.qualify_live_bf4_ring(mesh), own_partial=False, store_kb=store_kb)
        owner.keep_x = False
        owner.ensure_tables()
        _SCRATCH[id(mesh)] = owner
        _SLABS[(id(mesh), ROWS_MAX)] = owner
    slab = _SLABS.get(key) or SlabMoe(mesh, rows, owner.ring_order, scratch=owner, own_partial=False, store_kb=store_kb)
    slab.keep_x = False                # x is untilized per call and freed after phase A
    _SLABS[key] = slab
    _note_forms()
    return slab


def _note_forms() -> None:
    STATS["forms"] = sorted({r for (_, r) in _SLABS} | {r for (_, r, _) in _CS_FORMS})


def check_overflows(raise_new: bool = True) -> int:
    """The dispatch's sticky overflow counts on every mesh the drop-in serves (one small read per chip), summed. A count above the last
    one seen raises SlabMoeOverflow (raise_new) after recording it, so a request whose prefill overflowed fails instead of decoding from
    a wrong state. The engine calls it once after each prefill, and once after the warm passes with raise_new False (their own count,
    for INFO). Outside any capture: it reads the device."""
    counts = {key: owner.overflow_counts() for key, owner in [*_SCRATCH.items(), *(((k, "cs"), o) for k, o in _CS_SCRATCH.items())]}
    total = sum(sum(chip) for per_chip in counts.values() for chip in per_chip)
    seen = STATS["overflows"]
    STATS["overflows"] = total
    if raise_new and total > seen:
        raise SlabMoeOverflow(f"the slab MoE's dispatch overflowed {total - seen} time(s) in this prefill (per chip, phases A B C: "
                              f"{list(counts.values())}); that phase's lists were empty, so the prompt state is wrong")
    return total


def scratch_bytes(slab: SlabMoe) -> int:
    """DRAM per chip held by the shared scratch: the a scratch and the contribution blocks (the tables are a few hundred KB)."""
    return slab.tiles_max * TILE * INTER * 2 + slab.tiles_max * L.RING * TILE * L.W2_ROLE_TILES * TILE * 2


def routed_partial(moe, full_hidden, routing, packed_w0_w1, packed_w2):
    """A demo slab's routed partial from the slab MoE: dispatch, untilize, gate/up, down, combine, all enqueued on the device. The partial
    is a new tensor per call: the demo frees it after its add (ttnn/moe.py:1955-1960), so it must not be a buffer that outlives the call."""
    import ttnn
    if ttnn.graph.is_graph_capture_active():
        raise RuntimeError("slab.moe.routed_partial under a graph capture: its buffers would not be real (the demo's own admission "
                           "capture calls moe_compute directly, ttnn/moe.py:948-1009)")
    rows = int(full_hidden.shape[2])
    check_inputs(ttnn, full_hidden, routing, rows)
    slab = slab_for(moe.mesh_device, rows)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, rows, HIDDEN]), ttnn.bfloat16, ttnn.TILE_LAYOUT, moe.mesh_device,
                                         ttnn.DRAM_MEMORY_CONFIG)
    STATS["calls"] += 1
    return slab.run(full_hidden, packed_w0_w1, packed_w2, phases="DXABC", routing=(routing.scores, routing.indices), out=out)


# ---- the column-split drop-in (QWEN38_SLAB_MOE=slab.moe:routed_partial_cs with QWEN38_SLAB_MOE_CHUNKS=1; tt/patches/p1-slab-moe 0002) --
# docs/tt/prefill-rp1-slab-moe.md §20.5. With the column-split expert layout (docs/tt/moe-balance-plan.md; decode2's converter stores it
# in the demo's two tensors, with their shapes) no form may run moe_compute: every serving form of a multiple of 32 rows up to 2,048
# takes its partial here (the slabs, the 128- and 32-row chunks and the padded tail, the MTP layer's slab pass and twins, each with its
# layer's tensors). The engine's --prefill-moe slab with the column layout sets both variables (tt/engine/engine_main.py).
def cs_x_src(ttnn, full_hidden) -> int:
    """Where X' puts x: 1 an L1 shard (from a DRAM interleaved x: the slabs' and the 128-row chunk's), 0 DRAM rows (from the 32-row
    forms' gathered x, width-sharded in L1 on the dense linears' cores, ttnn/moe.py hidden_gather_memory_config; the demo untilizes that
    same tensor to DRAM, ttnn/moe.py:1283)."""
    mc = full_hidden.memory_config()
    return 1 if (mc.buffer_type, mc.memory_layout) == (ttnn.BufferType.DRAM, ttnn.TensorMemoryLayout.INTERLEAVED) else 0


def check_inputs_cs(ttnn, full_hidden, routing, rows: int) -> int:
    """check_inputs for the column-split drop-in: any multiple of 32 rows from 32 to ROWS_MAX, and x either DRAM interleaved or (a
    32-row form) sharded in L1. Returns the form's x_src."""
    if rows % TILE or not TILE <= rows <= ROWS_MAX:
        raise RuntimeError(f"slab.moe.routed_partial_cs: {rows} rows; it takes {TILE} to {ROWS_MAX} in steps of {TILE}")
    x_src = cs_x_src(ttnn, full_hidden)
    want = [("full_hidden", full_hidden, ttnn.bfloat16, ttnn.TILE_LAYOUT, (1, 1, rows, HIDDEN), x_src == 0),
            ("routing.scores", routing.scores, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, (1, 1, rows, TOP_K), False),
            ("routing.indices", routing.indices, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, (1, 1, rows, TOP_K), False)]
    for name, t, dtype, layout, shape, sharded in want:
        mc = t.memory_config()
        got = (tuple(int(v) for v in t.shape), t.dtype, t.layout)
        where = (mc.buffer_type, mc.memory_layout)
        if got != (shape, dtype, layout):
            raise RuntimeError(f"slab.moe.routed_partial_cs: {name} is {got}, the kernels read {(shape, dtype, layout)}")
        if sharded:
            if rows != TILE or mc.buffer_type != ttnn.BufferType.L1:
                raise RuntimeError(f"slab.moe.routed_partial_cs: {name} is {where} at {rows} rows; x is DRAM interleaved, or L1 sharded at "
                                   f"{TILE} rows")
        elif where != (ttnn.BufferType.DRAM, ttnn.TensorMemoryLayout.INTERLEAVED):
            raise RuntimeError(f"slab.moe.routed_partial_cs: {name} is {where}, D' reads it DRAM INTERLEAVED")
    return x_src


def cs_form(mesh, rows: int, x_src: int) -> "SlabMoeCs":
    """The SlabMoeCs of a form. The first call on a mesh allocates the shared DRAM scratch (sized for ROWS_MAX) and zeroes its tables
    (host writes): it must come in the demo's eager warm passes, so it is refused under a trace capture. Later forms allocate nothing on
    the device."""
    import importlib

    import ttnn
    key = (id(mesh), rows, x_src)
    form = _CS_FORMS.get(key)
    if form is not None:
        return form
    store_kb = store_kb_env()
    owner = _CS_SCRATCH.get(id(mesh))
    if owner is None:
        if ttnn.is_trace_capture_active(mesh):
            raise RuntimeError("slab.moe.routed_partial_cs: the first call under a trace capture; the demo's warm passes must reach it "
                               "first (its scratch and tables are allocated and zeroed then)")
        bf4 = importlib.import_module("models.demos.blackhole.qwen38_flash_next.ttnn.bf4")
        owner = SlabMoeCs(mesh, ROWS_MAX, bf4.qualify_live_bf4_ring(mesh), own_partial=False, store_kb=store_kb)
        owner.keep_x = False
        owner.ensure_tables()
        _CS_SCRATCH[id(mesh)] = owner
        _CS_FORMS[(id(mesh), ROWS_MAX, 1)] = owner
    form = _CS_FORMS.get(key) or SlabMoeCs(mesh, rows, owner.ring_order, x_src=x_src, scratch=owner, own_partial=False,
                                           store_kb=store_kb)
    form.keep_x = False                # the x shard (or rows) is made per call and freed after A'
    _CS_FORMS[key] = form
    _note_forms()
    return form


def routed_partial_cs(moe, full_hidden, routing, packed_w0_w1, packed_w2):
    """A demo form's routed partial from the column-split slab MoE (D', X', A', B', C, all enqueued), with the layer's column-split
    tensors as the demo passes them. A new partial per call, as routed_partial's."""
    import ttnn
    if ttnn.graph.is_graph_capture_active():
        raise RuntimeError("slab.moe.routed_partial_cs under a graph capture: its buffers would not be real")
    rows = int(full_hidden.shape[2])
    x_src = check_inputs_cs(ttnn, full_hidden, routing, rows)
    form = cs_form(moe.mesh_device, rows, x_src)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, rows, HIDDEN]), ttnn.bfloat16, ttnn.TILE_LAYOUT, moe.mesh_device,
                                         ttnn.DRAM_MEMORY_CONFIG)
    STATS["calls"] += 1
    return form.run(full_hidden, packed_w0_w1, packed_w2, phases="DXABC", routing=(routing.scores, routing.indices), out=out)
