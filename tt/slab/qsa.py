"""The slab QSA attention on the device (P1 RP3a, docs/tt/prefill-rp3-qsa.md §4): one layer's ungated local attention rows of a prefill
slab, flash attention over each 32-row query tile's union of selected tokens, instead of the demo's sparse_sdpa, which gathers every
query row's own K/V rows.

One program per call, the same on the 4 chips (MeshProgramDescriptor over the 1 x 4 mesh; what differs per chip is in per-chip DRAM
tensors at the same addresses): reader (kernels/qsa_reader.cpp), compute (kernels/qsa_compute.cpp, tt-metal's sparse_sdpa flash loop
with a per-row mask), writer (kernels/qsa_writer.cpp). A work item is one query tile x QH local heads (one KV head per chip); items go
round-robin over the cores. Inputs as the demo's hook gives them (demo ttnn/qsa.py `_slab_qsa_hook_rows`, tt/patches/p1-slab-qsa): the
query [1, 6, rows, 256] BF16 TILE, the indices [1, 1, rows, 2080] UINT32 row-major, the cache [1, 1, T, 512] BF16 row-major ([V | K]);
the output [1, 6, rows, 256] BF16 TILE, a new tensor.

The `blocks` select (docs/tt/prefill-rp3-qsa.md §8): with --prefill-indexer blocks the selection hook (tt/slab/indexer.py
sparse_blocks) returns the compact selection (the demo's SlabSparseBlocks, tt/patches/p1-slab-indexer 0002: the slab's top-k block ids
and its kv_block_start), which the demo checks and passes here unchanged; the reader then marks each row from its 512 block ids
(kernels/qsa_union.hpp mark_blocks: the words and tops mark_row takes from the expanded row), so the output is the index rows' bit for
bit, without the expansion and with a quarter of the marking.

ttnn APIs (pinned tree): generic_op with MeshProgramDescriptor / ProgramDescriptor / KernelDescriptor / CBDescriptor / CBFormatDescriptor /
ComputeConfigDescriptor (ttnn/cpp/ttnn-nanobind/program_descriptors.cpp:325, :702-790), as tt/slab/moe.py uses them.
"""
from __future__ import annotations

import dataclasses
import struct
from pathlib import Path

KDIR = Path(__file__).resolve().parent / "kernels"
HEADS = 6                          # local query heads per chip (24 / 4)
HEAD_DIM = 256
DHT = HEAD_DIM // 32               # head dim in tiles (Q, K and V)
IDX_CAP = 2080                     # ids per index row (demo SPARSE_INDEX_CAPACITY)
TOPK = 512                         # block ids per row of the `blocks` select (the demo's BLOCK_TOPK; kernels/qsa_reader.cpp kTopk)
SELECTS = ("rows", "blocks")       # what the reader reads: the index rows, or the top-k block ids and the slab's position
POS_BYTES = 64                     # the position's DRAM read unit in the reader's scratch (blocks only)
ROW_BYTES = 2 * HEAD_DIM * 2       # a cache row [V | K] bf16
TILE_BYTES = 2048
CB = {"ctrl": 0, "q": 1, "kv_rm": 2, "k": 3, "v": 4, "mask": 5, "scale": 6, "col_identity": 7, "recip": 8, "qk": 9, "max_a": 10,
      "max_b": 11, "sum_a": 12, "sum_b": 13, "out_a": 14, "out_b": 15, "corr": 16, "out": 17, "scratch": 18, "cols": 19,
      "wscratch": 20, "ml": 21, "m_in": 22, "l_in": 23, "o_in": 24, "m_acc": 25, "sum_acc": 26, "out_acc": 27,
      "wctrl": 28}                   # kernels/qsa_cbs.hpp (21 .. 28: the split, tt/slab/qsa_split.py)
COLS_HEAD = 16                     # a cb_cols page's header words (kernels/qsa_cbs.hpp)
CTRL_PAGE = 64
DST_TILES_FP32 = 4                 # DEST tiles with an fp32 DEST, half sync (sparse_sdpa_program_factory.cpp:296-306)
FIDELITIES = ("LoFi", "HiFi2", "HiFi3", "HiFi4")
PROBE_NO_GATHER, PROBE_NO_MASKS, PROBE_NO_MATH, PROBE_ONE_CHUNK, PROBE_NO_MARK = 1, 2, 4, 8, 16    # kernels/qsa_{reader,writer,compute}
PROBE_NO_MASK_ADD, PROBE_NO_TILIZE, PROBE_NO_MATMULS = 32, 64, 128                                  # kernels/qsa_compute.cpp
PROBE_ALL = 255
KV_DEPTHS = (2, 3)                 # chunks the gathered rows, the masks and the columns can hold ahead of the compute
SKT_MAX = 8                        # a chunk's gather: skt * 16 reads per NOC under one transaction id, at most 128 (qsa_reader.cpp)


def qsb_of(qh: int) -> int:
    """The largest divisor of the head count that fits DEST (sparse_sdpa's query sub-block rule)."""
    return max(d for d in range(1, min(qh, DST_TILES_FP32) + 1) if qh % d == 0)


@dataclasses.dataclass(frozen=True)
class QsaShape:
    rows: int                      # the slab's rows (a multiple of 32)
    allocated: int                 # the cache's tokens (the block words: allocated / 4)
    qh: int = HEADS                # heads per work item: 6 (one item a tile) or 3 (two)
    skt: int = 4                   # key tiles per chunk (32 keys each)
    fidelity: str = "HiFi4"        # the compute's math fidelity (the demo's QSA runs HiFi4; HiFi2 halves the matmul passes)
    probe: int = 0                 # timing only (slab_check --qsa-probes): PROBE_* bits leave work out; the values are then wrong
    kvd: int = 2                   # chunks of gathered rows, masks and columns in flight (KV_DEPTHS; 3 costs Skt x 32 KB more L1)
    select: str = "rows"           # SELECTS: the reader marks from index rows, or from block ids and the position (bit-equal)

    @property
    def key(self) -> str:
        """The shape's name in slab_check's reports: "qh:skt", then ":fidelity" when not HiFi4, ":d3" for a depth of 3, ":pN" for a
        probe, ":blocks" for the blocks select."""
        return (f"{self.qh}:{self.skt}" + ("" if self.fidelity == "HiFi4" else f":{self.fidelity}")
                + ("" if self.kvd == 2 else f":d{self.kvd}") + (f":p{self.probe}" if self.probe else "")
                + ("" if self.select == "rows" else f":{self.select}"))

    @property
    def row_ids(self) -> int:
        """The ids of one row as the reader reads it (an index row, or a block-id row)."""
        return TOPK if self.select == "blocks" else IDX_CAP

    @property
    def groups(self) -> int:
        return HEADS // self.qh

    @property
    def items(self) -> int:
        return self.rows // 32 * self.groups

    def cb_pages(self) -> dict:
        """CB index -> (page bytes, pages)."""
        qh, skt, d = self.qh, self.skt, self.kvd
        # kernels/qsa_reader.cpp S_*: the block words (64-byte aligned end: the index rows after them are DRAM reads' destinations),
        # two index rows (block-id rows for blocks, then the position's 64 bytes), the tile rows' largest ids, the chunk's keys and
        # columns
        pos = POS_BYTES if self.select == "blocks" else 0
        scratch = (self.allocated // 4 * 4 + 63) // 64 * 64 + 2 * self.row_ids * 4 + pos + 32 * 4 + 2 * skt * 32 * 4
        return {CB["ctrl"]: (CTRL_PAGE, 2), CB["q"]: (TILE_BYTES, qh * DHT), CB["kv_rm"]: (ROW_BYTES, d * skt * 32),
                CB["k"]: (TILE_BYTES, skt * DHT), CB["v"]: (TILE_BYTES, skt * DHT), CB["mask"]: (TILE_BYTES, d * skt),
                CB["scale"]: (TILE_BYTES, 1), CB["col_identity"]: (TILE_BYTES, 1), CB["recip"]: (TILE_BYTES, 1),
                CB["qk"]: (TILE_BYTES, qh * skt), CB["max_a"]: (TILE_BYTES, qh), CB["max_b"]: (TILE_BYTES, qh),
                CB["sum_a"]: (TILE_BYTES, qh), CB["sum_b"]: (TILE_BYTES, qh), CB["out_a"]: (TILE_BYTES, qh * DHT),
                CB["out_b"]: (TILE_BYTES, qh * DHT), CB["corr"]: (TILE_BYTES, qh), CB["out"]: (TILE_BYTES, qh * DHT),
                CB["scratch"]: ((scratch + 63) // 64 * 64, 1), CB["cols"]: ((COLS_HEAD + skt * 32) * 4, d),
                CB["wscratch"]: (32 * 4, 1)}

    def l1_bytes(self) -> int:
        return sum(page * pages for page, pages in self.cb_pages().values())


def scale_bits() -> int:
    """The softmax scale 256^-0.5 as fp32 bits (the compute applies it inside exp, as sparse_sdpa)."""
    return struct.unpack("<I", struct.pack("<f", HEAD_DIM ** -0.5))[0]


class SlabQsa:
    """One mesh's QSA attention program for slabs of `shape.rows` rows on a cache of `shape.allocated` tokens."""

    def __init__(self, mesh, shape: QsaShape, cores: int | None = None):
        import ttnn
        self.ttnn, self.mesh, self.shape = ttnn, mesh, shape
        if (shape.rows % 32 or HEADS % shape.qh or shape.allocated % 4 or not 1 <= shape.skt <= SKT_MAX
                or shape.fidelity not in FIDELITIES or not 0 <= shape.probe <= PROBE_ALL or shape.kvd not in KV_DEPTHS
                or shape.select not in SELECTS):
            raise ValueError(f"QSA shape {shape}: rows a multiple of 32, qh dividing {HEADS}, the cache a multiple of 4 tokens, "
                             f"skt 1..{SKT_MAX}, fidelity one of {FIDELITIES}, probe 0..{PROBE_ALL}, kvd one of {KV_DEPTHS}, "
                             f"select one of {SELECTS}")
        self.chips = mesh.get_num_devices()
        grid = mesh.compute_with_storage_grid_size()
        n = min(shape.items, grid.x * grid.y if cores is None else min(cores, grid.x * grid.y))
        self.cores = [(i % grid.x, i // grid.x) for i in range(n)]
        full, rest = divmod(n, grid.x)
        ranges = []
        if full:
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, full - 1)))
        if rest:
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full), ttnn.CoreCoord(rest - 1, full)))
        self.core_set = ttnn.CoreRangeSet(ranges)
        # item i on core i mod n; P0's work grows with the tile, and the round-robin spreads it
        self.items = [[i for i in range(shape.items) if i % n == c] for c in range(n)]
        self.max_items = max(len(x) for x in self.items)

    def _rt(self):
        rt = self.ttnn.RuntimeArgs()
        for c, (x, y) in enumerate(self.cores):
            its = self.items[c]
            rt[x][y] = [len(its), *its, *([0] * (self.max_items - len(its)))]
        return rt

    def _cbs(self):
        ttnn = self.ttnn
        dtype = {CB["ctrl"]: ttnn.uint32, CB["scratch"]: ttnn.uint32, CB["cols"]: ttnn.uint32, CB["wscratch"]: ttnn.uint32}
        out = []
        for index, (page, pages) in sorted(self.shape.cb_pages().items()):
            fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype.get(index, ttnn.bfloat16), page_size=page)
            out.append(ttnn.CBDescriptor(total_size=page * pages, core_ranges=self.core_set, format_descriptors=[fmt]))
        return out

    def program(self, query, indices, cache, out, pos=None):
        """`indices`: the index rows, or for the blocks select the block ids, with `pos` the slab's position (check_blocks)."""
        ttnn = self.ttnn
        s = self.shape
        blocks = s.select == "blocks"
        if blocks != (pos is not None):
            raise ValueError(f"QSA select {s.select!r}: the position comes with the block ids only")
        common_r = [query.buffer_address(), indices.buffer_address(), cache.buffer_address(), *([pos.buffer_address()] if blocks else [])]
        # where the query and the index rows live (DRAM or L1 interleaved: check_inputs); part of the program's key
        placement = [("q_dram", int(is_dram(ttnn, query))), ("idx_dram", int(is_dram(ttnn, indices)))]
        named_r = [*placement, ("QH", s.qh), ("DHt", DHT), ("groups", s.groups), ("rows", s.rows), ("idx_cap", IDX_CAP),
                   ("idx_blocks", int(blocks)), ("blocks", s.allocated // 4), ("Skt", s.skt), ("probe", s.probe)]
        named_w = [("QH", s.qh), ("vDHt", DHT), ("groups", s.groups), ("rows", s.rows), ("Skt", s.skt), ("probe", s.probe)]
        named_c = [("QH", s.qh), ("DHt", DHT), ("vDHt", DHT), ("Skt", s.skt), ("qsb", qsb_of(s.qh)), ("scale_fp32", scale_bits()),
                   ("k_off_16b", HEAD_DIM * 2 // 16), ("probe", s.probe), ("split", 0)]
        cc = ttnn.ComputeConfigDescriptor()
        cc.math_fidelity = getattr(ttnn.MathFidelity, s.fidelity)
        cc.fp32_dest_acc_en = True
        cc.dst_full_sync_en = False
        cc.math_approx_mode = False

        def k(role, config, common, named):
            return ttnn.KernelDescriptor(
                kernel_source=str(KDIR / f"qsa_{role}.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_set, named_compile_time_args=named, runtime_args=self._rt(), common_runtime_args=common,
                config=config)
        kernels = [
            k("reader", ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.RISCV_1_default),
              common_r, named_r),
            k("writer", ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default),
              [out.buffer_address()], named_w),
            k("compute", cc, [], named_c),
        ]
        program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=self._cbs())
        pd = ttnn.MeshProgramDescriptor()
        pd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, self.chips - 1))] = program
        return pd

    def run(self, query, indices, cache, pos=None):
        """Enqueue one call; returns a new [1, 6, rows, 256] BF16 TILE output in DRAM. The blocks select: `indices` the block ids,
        `pos` the position."""
        ttnn = self.ttnn
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HEADS, self.shape.rows, HEAD_DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                             ttnn.DRAM_MEMORY_CONFIG)
        ttnn.generic_op([query, indices, cache, out, *([pos] if pos is not None else [])], self.program(query, indices, cache, out, pos))
        return out


def is_dram(ttnn, t) -> bool:
    return t.memory_config().buffer_type == ttnn.BufferType.DRAM


def check_inputs(ttnn, query, sparse_indices, cache, rows: int) -> None:
    """What the kernels read, as the demo's hook gives it; anything else is refused. The query and the index rows: DRAM or L1
    interleaved (the reader's q_dram / idx_dram). In serving the query comes in L1: the demo's partial RoPE places a prefill activation
    of at most 2048 rows there (models/demos/blackhole/qwen36/tt/attention/rope_tp.py:351-359, tp_common.py:46-51), every slab form
    (512, 1024, 2048 and the warm passes' qsa-{blocks} forms) included; the index rows are built in DRAM (demo ttnn/qsa.py:5719-5800);
    the cache is DRAM, its allocation (ttnn/qsa.py:3542). `sparse_indices` None: the blocks select (check_blocks takes its inputs)."""
    T = int(cache.shape[-2])
    both = (ttnn.BufferType.DRAM, ttnn.BufferType.L1)
    want = (("query", query, ttnn.bfloat16, ttnn.TILE_LAYOUT, (1, HEADS, rows, HEAD_DIM), both),
            ("sparse_indices", sparse_indices, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, (1, 1, rows, IDX_CAP), both),
            ("packed_kv_cache", cache, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, (1, 1, T, 2 * HEAD_DIM), (ttnn.BufferType.DRAM,)))
    for name, t, dtype, layout, shape, buffers in want:
        if t is None:                                    # (the blocks select: the block ids are check_blocks')
            continue
        mc = t.memory_config()
        got = (tuple(int(v) for v in t.shape), t.dtype, t.layout, mc.buffer_type, mc.memory_layout)
        if got[:3] != (shape, dtype, layout) or mc.buffer_type not in buffers or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise RuntimeError(f"slab.qsa: {name} is {got}, the kernels read {(shape, dtype, layout)} "
                               f"{'/'.join(str(b) for b in buffers)} INTERLEAVED")
    if rows % 32 or T % 4:
        raise RuntimeError(f"slab.qsa: {rows} rows, a {T}-token cache: whole 32-row tiles and whole 4-token blocks")


def check_blocks(ttnn, ids, pos, rows: int) -> None:
    """The blocks select's inputs, as the compact selection carries them: the top-k block ids [1, 1, >= rows, 512] UINT32 row-major,
    DRAM or L1 interleaved (rows [0, rows) the slab's), and the slab's position chunk.kv_block_start [1, 1, 1, 1] UINT32 row-major in
    DRAM (the demo's chunk inputs, ttnn/qsa.py:1604: bitwise_and in DRAM; the reader reads it as kernels/idx_expand.cpp does)."""
    for name, t, buffers in (("block ids", ids, (ttnn.BufferType.DRAM, ttnn.BufferType.L1)), ("position", pos, (ttnn.BufferType.DRAM,))):
        mc = t.memory_config()
        shape = tuple(int(v) for v in t.shape)
        want = (shape[:2] == (1, 1) and shape[-1] == TOPK and shape[2] >= rows) if name == "block ids" else shape == (1, 1, 1, 1)
        if (not want or t.dtype != ttnn.uint32 or t.layout != ttnn.ROW_MAJOR_LAYOUT or mc.buffer_type not in buffers
                or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED):
            raise RuntimeError(f"slab.qsa: the {name} are {(shape, t.dtype, t.layout, mc.buffer_type, mc.memory_layout)}, the blocks "
                               f"select reads {'[1, 1, >= rows, 512]' if name == 'block ids' else '[1, 1, 1, 1]'} UINT32 ROW_MAJOR "
                               f"{'/'.join(str(b) for b in buffers)} INTERLEAVED")


# ---- the drop-in (QWEN38_SLAB_QSA=slab.qsa:attention_rows; the demo hook of tt/patches/p1-slab-qsa) -------------------------------------
_PROGRAMS: dict = {}               # (id(mesh), rows, allocated, select, split) -> SlabQsa or tt/slab/qsa_split.py SlabQsaSplit
STATS = {"calls": 0, "forms": [], "l1_queries": 0, "blocks": 0, "split": 0}


def serves_blocks(demo_qsa) -> bool:
    """Whether the demo can hand this module a compact selection: its tree has the compact form (tt/patches/p1-slab-indexer 0002,
    `SlabSparseBlocks`) and its QSA hook (QWEN38_SLAB_QSA, as `demo_qsa.slab_qsa_hook` resolves it) is this module's attention_rows,
    the reader of block ids. Anything else (the demo's sparse_sdpa, slab_check's tap) reads token ids."""
    hook = getattr(demo_qsa, "slab_qsa_hook", None)
    return hasattr(demo_qsa, "SlabSparseBlocks") and hook is not None and hook() is attention_rows


def compact_of(sparse_indices):
    """The compact selection's (block ids, position, rows) when `sparse_indices` is one (the demo's SlabSparseBlocks), else None."""
    if all(hasattr(sparse_indices, k) for k in ("ids", "kv_block_start", "rows")):
        return sparse_indices.ids, sparse_indices.kv_block_start, int(sparse_indices.rows)
    return None


def attention_rows(attention, query, sparse_indices, state, constants):
    """A slab's ungated local attention rows from the union-tile kernel; releases `query` (the hook's contract). In serving the demo
    hands the query over in L1 (rp3x-smoke, 2026-12-04): the reader takes it, and the index rows, where they are (DRAM or L1
    interleaved, check_inputs; rp3e2 copied the query to DRAM first). `sparse_indices` may be the compact selection
    (--prefill-indexer blocks: the demo's SlabSparseBlocks): the reader then marks from its block ids and position (the blocks select);
    the demo releases the ids after this call (forward_chunk_generic), as it releases the token ids."""
    import ttnn
    if ttnn.graph.is_graph_capture_active():
        raise RuntimeError("slab.qsa.attention_rows under a graph capture: its buffers would not be real")
    rows = int(constants.rows)
    cache = state.packed_kv_cache
    compact = compact_of(sparse_indices)
    if compact is None:
        indices, pos = sparse_indices, None
        check_inputs(ttnn, query, indices, cache, rows)
    else:
        indices, pos, compact_rows = compact
        if compact_rows != rows:
            raise RuntimeError(f"slab.qsa: a compact selection of {compact_rows} rows for a {rows}-row slab")
        check_blocks(ttnn, indices, pos, rows)
        check_inputs(ttnn, query, None, cache, rows)
    select = "rows" if compact is None else "blocks"
    STATS["l1_queries"] += int(not is_dram(ttnn, query))
    mesh = attention.mesh_device
    import os
    from slab import qsa_split as SS
    split = SS.split_on(os.environ)
    key = (id(mesh), rows, int(cache.shape[-2]), select, split)
    qsa = _PROGRAMS.get(key)
    if qsa is None:
        if split:
            grid = mesh.compute_with_storage_grid_size()
            qsa = SS.SlabQsaSplit(mesh, SS.SplitShape(rows=rows, allocated=int(cache.shape[-2]), cores=grid.x * grid.y, select=select))
        else:
            qsa = SlabQsa(mesh, QsaShape(rows=rows, allocated=int(cache.shape[-2]), select=select))
        _PROGRAMS[key] = qsa
        STATS["forms"] = sorted({r for (_, r, *_) in _PROGRAMS})
    out = qsa.run(query, indices, cache, pos)
    ttnn.deallocate(query)
    STATS["calls"] += 1
    STATS["blocks"] += int(compact is not None)
    STATS["split"] += int(split)
    return out
