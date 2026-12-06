"""qsa.slab option 2, the split (docs/tt/prefill-rp3-qsa.md §9): a layer's slab QSA attention as three programs instead of one, so the
union chunks of the 64 query tiles spread over every core instead of one tile a core waiting for the heaviest tile.

  mark   (kernels/qsa_mark.cpp, a core a tile): the tile's union from its index rows or block ids (the slab reader's marking), written as a
         key list, chunk by chunk (keys, then their row columns), and its key count;
  attend (kernels/qsa_split_reader.cpp, qsa_compute.cpp split 1, qsa_split_writer.cpp, every core): each core takes an even share of the
         layer's chunks in tile order (kernels/qsa_split.hpp: the same partition on every core, from the key counts) and runs the slab
         kernel's flash loop on it unchanged; a tile one core holds whole is normalized and written as now, any other segment leaves its
         unnormalized output, running max and running sum in a slot;
  merge  (kernels/qsa_merge_*.cpp, a core a tile): a tile's segments combined against the tile's overall max (each corrected once) and
         normalized: the flash combine the attend compute applies between chunks.
Not bit-equal to the one-program kernel (the split tiles' accumulation changes: fewer chunks a running state, one merge): behind the
engine's --qsa-split (STRATA_QSA_SPLIT=1, default off), served only with its own records (`-qsasplit`).

All three are generic_op programs (they own nothing: the caller passes every buffer); the intermediates (the key lists, the counts, the
partial outputs and statistics) are allocated per call and freed once the merge is enqueued: in a slab trace, capture intermediates.
ttnn (pinned tree): generic_op with MeshProgramDescriptor / ProgramDescriptor / KernelDescriptor / CBDescriptor / CBFormatDescriptor /
ComputeConfigDescriptor (ttnn/cpp/ttnn-nanobind/program_descriptors.cpp:325, :702-790), allocate_tensor_on_device, deallocate, as
tt/slab/qsa.py uses them.
"""
from __future__ import annotations

import dataclasses
import math

from .qsa import (CB, CTRL_PAGE, DHT, FIDELITIES, HEAD_DIM, HEADS, IDX_CAP, KDIR, KV_DEPTHS, POS_BYTES, SELECTS, SKT_MAX, TILE_BYTES,
                  TOPK, is_dram, qsb_of, scale_bits)

SPLIT_ENV = "STRATA_QSA_SPLIT"    # "1": attention_rows takes the split (the engine's --qsa-split on)
SEG_BYTES = 20                    # sizeof(slab::qsa::Seg) on the RISC-V (four uint32 and a bool, 4-byte aligned)
COUNT_PAGE = 64                   # a tile's counts page (word 0 its key count): the DRAM read and write unit


def split_on(environ) -> bool:
    return environ.get(SPLIT_ENV, "") == "1"


def _up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


@dataclasses.dataclass(frozen=True)
class SplitShape:
    rows: int                      # the slab's rows (a multiple of 32)
    allocated: int                 # the cache's tokens
    cores: int                     # the attend program's cores (the mesh's compute grid)
    select: str = "rows"           # tt/slab/qsa.py SELECTS: the index rows, or the block ids and the position
    skt: int = 4                   # key tiles per chunk
    fidelity: str = "HiFi4"
    kvd: int = 2

    qh = HEADS                     # the split takes one head group (6 heads a tile)

    @property
    def tiles(self) -> int:
        return self.rows // 32

    @property
    def chunk(self) -> int:
        return self.skt * 32

    @property
    def cmax(self) -> int:
        """List pages a tile: a tile's union is at most its 32 rows' ids (IDX_CAP each)."""
        return math.ceil(32 * IDX_CAP / self.chunk)

    @property
    def slots(self) -> int:
        """Partial slots: k + t over the attend cores and the tiles (kernels/qsa_split.hpp)."""
        return self.cores + self.tiles - 1

    @property
    def page_bytes(self) -> int:
        return 2 * self.chunk * 4

    @property
    def row_ids(self) -> int:
        return TOPK if self.select == "blocks" else IDX_CAP

    def mark_scratch(self) -> int:
        """kernels/qsa_mark.cpp S_*: the block words (64-byte aligned end), two index rows, the position (blocks), the tops, two list
        pages, the counts page."""
        pos = POS_BYTES if self.select == "blocks" else 0
        return _up(self.allocated // 4 * 4, 64) + 2 * self.row_ids * 4 + pos + 128 + 2 * self.page_bytes + COUNT_PAGE

    def attend_scratch(self) -> int:
        """kernels/qsa_split_reader.cpp S_*: the counts pages, the key counts, chunk counts, prefix sums, the segments, a list page."""
        t = self.tiles
        seg = _up(t * COUNT_PAGE + 3 * t * 4, 16)
        return _up(seg + t * SEG_BYTES, 64) + self.page_bytes

    def merge_scratch(self) -> int:
        """kernels/qsa_merge_reader.cpp S_*: the counts pages, the key counts, chunk counts and prefix sums."""
        return self.tiles * COUNT_PAGE + 3 * self.tiles * 4

    def mark_cb_pages(self) -> dict:
        return {CB["scratch"]: (_up(self.mark_scratch(), 64), 1)}

    def attend_cb_pages(self) -> dict:
        """The slab kernel's CBs (tt/slab/qsa.py QsaShape.cb_pages at 6 heads), its scratch the split reader's, and cb_ml."""
        from .qsa import QsaShape
        cbs = QsaShape(rows=self.rows, allocated=self.allocated, qh=self.qh, skt=self.skt, fidelity=self.fidelity, kvd=self.kvd).cb_pages()
        cbs[CB["scratch"]] = (_up(self.attend_scratch(), 64), 1)
        cbs[CB["ml"]] = (TILE_BYTES, 2 * self.qh)
        return cbs

    def merge_cb_pages(self) -> dict:
        qh = self.qh
        return {CB["ctrl"]: (CTRL_PAGE, 1), CB["wctrl"]: (CTRL_PAGE, 1), CB["scratch"]: (_up(self.merge_scratch(), 64), 1),
                CB["m_in"]: (TILE_BYTES, 2 * qh), CB["l_in"]: (TILE_BYTES, 2 * qh), CB["o_in"]: (TILE_BYTES, 2 * qh * DHT),
                CB["m_acc"]: (TILE_BYTES, qh), CB["sum_acc"]: (TILE_BYTES, qh), CB["out_acc"]: (TILE_BYTES, qh * DHT),
                CB["corr"]: (TILE_BYTES, qh), CB["recip"]: (TILE_BYTES, 1), CB["col_identity"]: (TILE_BYTES, 1),
                CB["out"]: (TILE_BYTES, qh * DHT)}

    def l1_bytes(self) -> dict:
        return {name: sum(page * pages for page, pages in fn().values())
                for name, fn in (("mark", self.mark_cb_pages), ("attend", self.attend_cb_pages), ("merge", self.merge_cb_pages))}


U32_CBS = ("ctrl", "scratch", "cols", "wscratch", "wctrl")


class SlabQsaSplit:
    """One mesh's three split programs for slabs of `shape.rows` rows on a cache of `shape.allocated` tokens."""

    def __init__(self, mesh, shape: SplitShape):
        import ttnn
        self.ttnn, self.mesh, self.shape = ttnn, mesh, shape
        grid = mesh.compute_with_storage_grid_size()
        if (shape.rows % 32 or shape.allocated % 4 or shape.select not in SELECTS or not 1 <= shape.skt <= SKT_MAX
                or shape.fidelity not in FIDELITIES or shape.kvd not in KV_DEPTHS or not 1 <= shape.cores <= grid.x * grid.y
                or shape.tiles > grid.x * grid.y):
            raise ValueError(f"QSA split shape {shape}: rows a multiple of 32, the cache whole blocks, select one of {SELECTS}, skt 1..{SKT_MAX}, "
                             f"fidelity one of {FIDELITIES}, kvd one of {KV_DEPTHS}, 1..{grid.x * grid.y} cores")
        self.chips = mesh.get_num_devices()
        self.grid = grid
        self.tile_cores = self._cores(shape.tiles)
        self.attend_cores = self._cores(shape.cores)

    def _cores(self, n: int):
        ttnn, gx = self.ttnn, self.grid.x
        cores = [(i % gx, i // gx) for i in range(n)]
        full, rest = divmod(n, gx)
        ranges = []
        if full:
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, full - 1)))
        if rest:
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full), ttnn.CoreCoord(rest - 1, full)))
        return cores, ttnn.CoreRangeSet(ranges)

    def _rt(self, cores, args_of):
        rt = self.ttnn.RuntimeArgs()
        for i, (x, y) in enumerate(cores):
            rt[x][y] = list(args_of(i))
        return rt

    def _cbs(self, pages: dict, core_set):
        ttnn = self.ttnn
        u32 = {CB[name] for name in U32_CBS}
        out = []
        for index, (page, n) in sorted(pages.items()):
            fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.uint32 if index in u32 else ttnn.bfloat16, page_size=page)
            out.append(ttnn.CBDescriptor(total_size=page * n, core_ranges=core_set, format_descriptors=[fmt]))
        return out

    def _compute_config(self):
        ttnn = self.ttnn
        cc = ttnn.ComputeConfigDescriptor()
        cc.math_fidelity = getattr(ttnn.MathFidelity, self.shape.fidelity)
        cc.fp32_dest_acc_en = True
        cc.dst_full_sync_en = False
        cc.math_approx_mode = False
        return cc

    def _kernel(self, source, config, core_set, rt, common, named):
        ttnn = self.ttnn
        return ttnn.KernelDescriptor(kernel_source=str(KDIR / source), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                     core_ranges=core_set, named_compile_time_args=named, runtime_args=rt, common_runtime_args=common,
                                     config=config)

    def _reader_cfg(self):
        ttnn = self.ttnn
        return ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.RISCV_1_default)

    def _writer_cfg(self):
        ttnn = self.ttnn
        return ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default)

    def _mesh(self, kernels, cbs):
        ttnn = self.ttnn
        program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        pd = ttnn.MeshProgramDescriptor()
        pd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, self.chips - 1))] = program
        return pd

    def mark_program(self, indices, lst, counts, pos=None):
        s, ttnn = self.shape, self.ttnn
        blocks = s.select == "blocks"
        if blocks != (pos is not None):
            raise ValueError(f"QSA split select {s.select!r}: the position comes with the block ids only")
        cores, core_set = self.tile_cores
        common = [indices.buffer_address(), lst.buffer_address(), counts.buffer_address(), *([pos.buffer_address()] if blocks else [])]
        named = [("rows", s.rows), ("idx_cap", IDX_CAP), ("idx_blocks", int(blocks)), ("blocks", s.allocated // 4), ("Skt", s.skt),
                 ("idx_dram", int(is_dram(ttnn, indices))), ("cmax", s.cmax)]
        rt = self._rt(cores, lambda i: (1, i))
        reader = self._kernel("qsa_mark.cpp", self._reader_cfg(), core_set, rt, common, named)
        return self._mesh([reader], self._cbs(s.mark_cb_pages(), core_set))

    def attend_program(self, query, lst, counts, cache, out, part_o, part_ml):
        s, ttnn = self.shape, self.ttnn
        cores, core_set = self.attend_cores
        named_r = [("QH", s.qh), ("DHt", DHT), ("rows", s.rows), ("Skt", s.skt), ("cmax", s.cmax), ("tiles", s.tiles), ("cores", s.cores),
                   ("q_dram", int(is_dram(ttnn, query)))]
        named_w = [("QH", s.qh), ("vDHt", DHT), ("rows", s.rows), ("Skt", s.skt)]
        named_c = [("QH", s.qh), ("DHt", DHT), ("vDHt", DHT), ("Skt", s.skt), ("qsb", qsb_of(s.qh)), ("scale_fp32", scale_bits()),
                   ("k_off_16b", HEAD_DIM * 2 // 16), ("probe", 0), ("split", 1)]
        kernels = [
            self._kernel("qsa_split_reader.cpp", self._reader_cfg(), core_set, self._rt(cores, lambda i: (i,)),
                         [query.buffer_address(), lst.buffer_address(), counts.buffer_address(), cache.buffer_address()], named_r),
            self._kernel("qsa_split_writer.cpp", self._writer_cfg(), core_set, self._rt(cores, lambda i: (i,)),
                         [out.buffer_address(), part_o.buffer_address(), part_ml.buffer_address()], named_w),
            self._kernel("qsa_compute.cpp", self._compute_config(), core_set, self._rt(cores, lambda i: (0,)), [], named_c),
        ]
        return self._mesh(kernels, self._cbs(s.attend_cb_pages(), core_set))

    def merge_program(self, counts, part_o, part_ml, out):
        s = self.shape
        cores, core_set = self.tile_cores
        named_r = [("QH", s.qh), ("vDHt", DHT), ("Skt", s.skt), ("tiles", s.tiles), ("cores", s.cores)]
        named_c = [("QH", s.qh), ("vDHt", DHT), ("qsb", qsb_of(s.qh)), ("scale_fp32", scale_bits())]
        named_w = [("QH", s.qh), ("vDHt", DHT), ("rows", s.rows)]
        kernels = [
            self._kernel("qsa_merge_reader.cpp", self._reader_cfg(), core_set, self._rt(cores, lambda i: (i,)),
                         [counts.buffer_address(), part_o.buffer_address(), part_ml.buffer_address()], named_r),
            self._kernel("qsa_merge_writer.cpp", self._writer_cfg(), core_set, self._rt(cores, lambda i: (i,)), [out.buffer_address()], named_w),
            self._kernel("qsa_merge_compute.cpp", self._compute_config(), core_set, self._rt(cores, lambda i: ()), [], named_c),
        ]
        return self._mesh(kernels, self._cbs(s.merge_cb_pages(), core_set))

    def buffers(self):
        """The call's intermediates, all DRAM interleaved: the key lists [tiles x cmax pages of 2 chunk words] UINT32 row-major, the counts
        [tiles pages of 16 words], the partial outputs [slots x 6 x 8 tiles] and statistics [slots x 12 tiles] BF16 TILE."""
        ttnn, s = self.ttnn, self.shape
        dram = ttnn.DRAM_MEMORY_CONFIG

        def alloc(shape, dtype, layout):
            return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, self.mesh, dram)
        lst = alloc([1, 1, s.tiles * s.cmax, 2 * s.chunk], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        counts = alloc([1, 1, s.tiles, COUNT_PAGE // 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        part_o = alloc([1, 1, s.slots * s.qh * 32, HEAD_DIM], ttnn.bfloat16, ttnn.TILE_LAYOUT)
        part_ml = alloc([1, 1, s.slots * 2 * s.qh * 32, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT)
        return lst, counts, part_o, part_ml

    def poison(self, part_o, part_ml) -> None:
        """Checks only (slab_check --qsa-split-poison; serving never calls it): NaN in every slot of the partial outputs and statistics
        before the attend, so a merge that read a slot no attend core wrote gives NaN rows instead of whatever the buffer held (zeros in
        a fresh process, which cancel in the combine and would hide it). A host write per chip (ttnn.copy_host_to_device_tensor,
        ttnn/cpp/ttnn-nanobind/operations/core.cpp:328-345, as tt/resident/r7_engine.py uses it), no program: eager calls only, never in
        a trace."""
        import torch
        ttnn = self.ttnn
        chips = self.mesh.get_num_devices()
        for t in (part_o, part_ml):
            shape = [int(x) for x in t.shape]
            host = torch.full([chips * shape[0], *shape[1:]], float("nan"), dtype=torch.bfloat16)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                                            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0)), t)

    def run(self, query, indices, cache, pos=None, poison: bool = False):
        """Enqueue the three programs; returns a new [1, 6, rows, 256] BF16 TILE output in DRAM. The blocks select: `indices` the block
        ids, `pos` the position. `poison` (checks only): the partial buffers NaN before the attend (poison())."""
        ttnn = self.ttnn
        lst, counts, part_o, part_ml = self.buffers()
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HEADS, self.shape.rows, HEAD_DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                             ttnn.DRAM_MEMORY_CONFIG)
        try:
            if poison:
                self.poison(part_o, part_ml)
            ttnn.generic_op([indices, *([pos] if pos is not None else []), counts, lst], self.mark_program(indices, lst, counts, pos))
            ttnn.generic_op([query, lst, counts, cache, part_o, part_ml, out],
                            self.attend_program(query, lst, counts, cache, out, part_o, part_ml))
            ttnn.generic_op([counts, part_o, part_ml, out], self.merge_program(counts, part_o, part_ml, out))
        finally:
            for t in (lst, counts, part_o, part_ml):
                ttnn.deallocate(t)
        return out
