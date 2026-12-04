"""The slab MoE on the device (P1 RP1, docs/tt/prefill-rp1-slab-moe.md §3 and §7): the routed partial of one layer for a whole prefill
slab, each used expert's BF4 weights read in place from the demo's packed tensors once per slab (hot experts once per row block).

Python drives ttnn and ttnn.generic_op; the kernels are tt/slab/kernels/*.cpp, compiled by tt-metal at run time (the owner's rule for the
engine's form). Three programs per layer, on every core of the chip's compute grid, the same program on the 4 chips (MeshProgramDescriptor
over the 1 x 4 mesh, tt/resident/qwen36_resident/common.py:250-254); what differs per chip is in per-chip DRAM tensors at the same
addresses (mesh allocations are lock-step):

    x ROW_MAJOR (ttnn.untilize of full_hidden)  -> A gate/up  -> a scratch, TILE bf16 [G * 32, 640]
    a scratch + packed w2                        -> B down     -> contributions, ROW_MAJOR bf16 [G * 32, 2560]
    contributions                                -> C combine  -> partial, TILE bf16 [1, 1, R, 2560]

The work lists and tables come from tt/slab/moe_work.py. Version 0 builds them on the host from the routing read back from the device
(slab_check); the drop-in inside the demo's traced slab needs them built on the device (the dispatch kernel, next).

ttnn APIs used (pinned tree): generic_op with ProgramDescriptor / KernelDescriptor / CBDescriptor / CBFormatDescriptor
(ttnn/cpp/ttnn-nanobind/program_descriptors.cpp:325, :702-790; usage tests/ttnn/unit_tests/operations/debug/test_generic_op.py:17-135);
MeshProgramDescriptor / MeshCoordinateRange as the resident (tt/resident/qwen36_resident/common.py:250-254); untilize
(ttnn/cpp/ttnn/operations/data_movement/untilize/untilize_nanobind.cpp:40-48); allocate_tensor_on_device and from_torch with
ShardTensorToMesh (ttnn/ttnn/distributed/distributed.py:731) for uint32 tables as tt/resident/fn_moe.py:984-993 does.

Knobs of phases A and B (named compile-time args, so each setting is its own cached program):
- role_rot (default on): a core runs its unit's roles from role_lo + (slot + slot / 8) mod the run (kernels/moe_common.hpp unit_role).
  Every expert keeps role r's weights in DRAM bank ring_order[r]; without the rotation all cores read the same bank at the same time.
- score_comp: phase A multiplies the score by moe_work.SCORE_COMP, the mean LoFi truncation of three products (on by default at LoFi and
  HiFi2, off at HiFi3 and HiFi4, whose products are exact).
- probe (0 in every real run): kernels/moe_common.hpp kProbeNoMath / kProbeNoReads, so slab_check can time a phase without its math or
  without its DRAM reads.
"""
from __future__ import annotations

import dataclasses
import struct
from pathlib import Path
from typing import Sequence

from . import bf4_layout as L
from . import moe_work as W
from .moe_plan import HIDDEN, INTER, TILE

KDIR = Path(__file__).resolve().parent / "kernels"
LIST_BYTES = W.LIST_WORDS * 4
CHIPS = 4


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
        b = LIST_BYTES + mt_b * 20 * 2048 + 2 * L.W2_STRIP_TILES * L.TILE_BYTES + mt_b * W.ROWS_WORDS * 4 + 2 * 10 * 2048
        c = LIST_BYTES + 2 * 10 * 16 * 2048 + 32 * W.TOK_WORDS * 4 + 1024 + 16 * 2048 + 2 * 16 * 2048
        return CbPlan(a, b, c)


def _u32(t):
    """int64 words -> int32 with the same 32 bits (ttnn.from_torch to uint32, as tt/resident/fn_moe.py:987-989)."""
    import torch
    t = t.to(torch.int64) & 0xFFFFFFFF
    return torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32)


class SlabMoe:
    """One mesh's slab MoE programs and buffers for slabs of `rows` rows. `ring_order` is the DRAM bank of each packed shard (the demo's
    qualify_live_bf4_ring, bf4.py:420-463)."""

    def __init__(self, mesh, rows: int, ring_order: Sequence[int], *, fidelity: str = "LoFi", mt_a: int = W.MT_A, mt_b: int = W.MT_B,
                 cores: int | None = None, rates: W.Rates | None = None, role_rot: bool = True, score_comp: bool | None = None,
                 probe: int = 0):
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
        self.score_comp = fidelity in W.TRUNCATING_FIDELITIES if score_comp is None else score_comp
        self.rates = rates or W.Rates()
        self.cb = CbPlan.of(mt_a, mt_b)
        self.tiles_max = W.tiles_bound(rows)
        dram = ttnn.DRAM_MEMORY_CONFIG
        alloc = lambda shape, dtype, layout: ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, mesh, dram)  # noqa: E731
        self.a = alloc([self.tiles_max * TILE, INTER], ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.contrib = alloc([self.tiles_max * TILE, HIDDEN], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        self.partial = alloc([1, 1, rows, HIDDEN], ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.tables: dict[str, object] = {}
        self.plans: list[W.ChipPlan] = []
        self.indices = self.scores = None
        self.x_rm = None

    # ---- host side: the plans and their images --------------------------------------------------------------------------------------
    def plan(self, indices, scores) -> list[W.ChipPlan]:
        """Every chip's plan for one slab's routing (indices [R, 10] global ids, scores [R, 10])."""
        if len(indices) != self.rows:
            raise ValueError(f"routing has {len(indices)} rows, the programs are built for {self.rows}")
        self.indices, self.scores = indices, scores
        self.plans = [W.build(indices, scores, c, len(self.cores), self.rates, self.mt_a, self.mt_b) for c in range(self.chips)]
        return self.plans

    def upload(self, plans: Sequence[W.ChipPlan] | None = None) -> None:
        """The per-chip tables and lists as DRAM tensors (chip c's slice on chip c)."""
        import torch
        ttnn = self.ttnn
        plans = list(plans or self.plans)
        for t in self.tables.values():
            ttnn.deallocate(t)

        def put(per_chip):
            host = _u32(torch.cat(per_chip, dim=0))
            return ttnn.from_torch(host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))
        self.tables = {
            "list_a": put([W.list_image(p.a, self.cores_padded) for p in plans]),
            "list_b": put([W.list_image(p.b, self.cores_padded) for p in plans]),
            "list_c": put([W.list_image(p.c, self.cores_padded) for p in plans]),
            "rows": put([W.rows_image(p, self.tiles_max) for p in plans]),
            "tok": put([W.tok_image(p) for p in plans]),
        }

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

    def _mesh_program(self, kernels, cbs):
        ttnn = self.ttnn
        program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        pd = ttnn.MeshProgramDescriptor()
        pd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, self.chips - 1))] = program
        return pd

    def _banks(self) -> list:
        return [(f"bank{i}", b) for i, b in enumerate(self.ring_order)]

    def _knobs(self, phase: str) -> list:
        """The role rotation, the probe and (phase A) the score compensation as named compile-time args."""
        out = [("role_rot", int(self.role_rot)), ("probe", int(self.probe))]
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
                  "writer": [self.tables["rows"].buffer_address(), self.contrib.buffer_address()]}
        cbs = [self._cb(0, ttnn.uint32, LIST_BYTES, 1), self._cb(1, ttnn.bfloat16, 2048, self.mt_b * 20),
               self._cb(2, ttnn.bfloat4_b, L.TILE_BYTES, 2 * L.W2_STRIP_TILES), self._cb(3, ttnn.uint32, self.mt_b * W.ROWS_WORDS * 4, 1),
               self._cb(16, ttnn.bfloat16, 2048, 2 * 10)]
        return self._mesh_program(self._kernels("b", named, common), cbs)

    def program_c(self):
        ttnn = self.ttnn
        named = [("list_bytes", LIST_BYTES)]
        common = {"reader": [self.tables["list_c"].buffer_address(), self.tables["tok"].buffer_address(), self.contrib.buffer_address()],
                  "writer": [self.partial.buffer_address()]}
        cbs = [self._cb(0, ttnn.uint32, LIST_BYTES, 1), self._cb(1, ttnn.bfloat16, 2048, 2 * 10 * 16),
               self._cb(2, ttnn.uint32, 32 * W.TOK_WORDS * 4 + 1024, 1), self._cb(3, ttnn.bfloat16, 2048, 16),
               self._cb(16, ttnn.bfloat16, 2048, 2 * 16)]
        return self._mesh_program(self._kernels("c", named, common), cbs)

    # ---- running ----------------------------------------------------------------------------------------------------------------------
    def untilize(self, full_hidden):
        """x as ROW_MAJOR rows (one 5,120 B page per token) for phase A's gather; kept until the next call (a trace that captured it
        reads its address)."""
        ttnn = self.ttnn
        self.x_rm = ttnn.untilize(full_hidden, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return self.x_rm

    def run(self, full_hidden, w01, w2, phases: str = "XABC"):
        """Enqueue the phases (X = the untilize) for the uploaded plans; returns the partial [1, 1, R, 2560] BF16 TILE (a persistent
        buffer: the next call overwrites it). Only enqueues device work."""
        ttnn = self.ttnn
        if not self.tables:
            raise RuntimeError("upload() the plans before run()")
        if "X" in phases or self.x_rm is None:
            self.untilize(full_hidden)
        if "A" in phases:
            ttnn.generic_op([self.x_rm, w01, self.tables["rows"], self.tables["list_a"], self.a], self.program_a(self.x_rm, w01))
        if "B" in phases:
            ttnn.generic_op([self.a, w2, self.tables["rows"], self.tables["list_b"], self.contrib], self.program_b(w2))
        if "C" in phases:
            ttnn.generic_op([self.contrib, self.tables["tok"], self.tables["list_c"], self.partial], self.program_c())
        return self.partial

    def close(self) -> None:
        ttnn = self.ttnn
        for t in [self.a, self.contrib, self.partial, self.x_rm, *self.tables.values()]:
            if t is not None:
                ttnn.deallocate(t)
        self.tables = {}
        self.x_rm = None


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
