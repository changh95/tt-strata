"""The gated residual (the hyper-connection read and write, demo ttnn/gr.py) over a prefill slab with our own kernels (P1 RP2a-1,
docs/tt/prefill-rp2-gr.md §4). A drop-in through the demo hook tt/patches/p1-slab-gr (`QWEN38_SLAB_GR=slab.gr:HOOK`) in place of the
demo's slab chain (ttnn/gr.py:779-1046 read_rows, :1048-1069 write_rows), keeping its TP layout, its two all-gathers and its two
projections per read.

A read (residual [1, 4, rows, 640] BF16 TILE, branch-major):
    stats  = rms_norm_pre_all_gather(residual, fp32)  -> all_gather (the 4 chips' sums of squares, [1, 4, rows, 128])  (ttnn)
    n, inv = kernel `norm`: inv = rsqrt(sum over the chips / 2560 + 1e-6) -> [1, 4, rows, 32] fp32 (column 0; layout 1: compact
             [1, 4, rows / 32, 32] fp32 row-major);
             n = residual * inv * gamma/4 -> the flat [1, 1, rows, 2560] BF16 row (the down matmul's input)
    p      = n @ down_inject fp32 [1, 1, rows, 384] (PROJECTIONS) -> all_gather on dim 0 [4, 1, rows, 384]          (ttnn, the demo's)
    low, inj = kernel `mid`: the 4 chips' partials summed (chip order 0..3); silu of the 320 rank columns -> low [1, 1, rows, 384] BF16
             (its 64 other columns zero); 2 sigmoid of the injection tile -> inj [1, 1, rows, 32] fp32 (columns 0..3 the branches')
    up     = low @ up BF16 [1, 1, rows, 2560] (PROJECTIONS)                                                     (ttnn)
    block  = kernel `gate`: sum over the branches of sigmoid(up) * n, n made again in fp32 from the residual, inv and gamma (the BF16
             n only feeds the down matmul) -> [1, 1, rows, 640] BF16
A write: kernel `write`: residual + inj * block -> [1, 4, rows, 640] BF16.
The state between them is (the residual, inj): inj is 128 bytes a row (256 KB a 2048-row slab a chip), allocated by the read and freed
by the demo's layer after the write (layer.py:1474-1478, :1491); inv (1 MB a 2048-row slab a chip), n, the partials, low and up are
freed inside the read. Nothing is held across slabs or layers.

Arithmetic (each kernel's docstring has its own): fp32 in DEST from the statistics to each output, one BF16 rounding per output (the
demo rounds at every op boundary: the tap, docs/tt/prefill-rp2-gr.md §3). Every fp32 sum runs in a fixed order (the chips 0..3, the
branches 0..3), each output tile's terms on one core: the result does not depend on the grid or the core count.

ttnn APIs (pinned tree): generic_op with MeshProgramDescriptor / ProgramDescriptor / KernelDescriptor / CBDescriptor / CBFormatDescriptor
/ ComputeConfigDescriptor (ttnn/cpp/ttnn-nanobind/program_descriptors.cpp:325, :615-790; unpack_to_dest_mode :683-684, a vector of
UnpackToDestMode, :624-629, tt_metal/api/tt-metalium/base_types.hpp:40; the vector type is not exported at ttnn's top level, so it is
taken from a fresh descriptor's field, as tt/resident/qwen36_resident/model.py:2918 does; one entry per CB,
tt_metal/api/tt-metalium/circular_buffer_constants.h:31), as tt/slab/qsa.py uses them; rms_norm_pre_all_gather / all_gather / the demo's
prefill_linear (demo ttnn/gr.py:782-787, :874-879, :905, :983-988); linear with MatmulMultiCoreReuseMultiCastProgramConfig
(ttnn/cpp/ttnn/operations/matmul/matmul_nanobind.cpp:148-200), as tt/tools/gr_mm_probe.py runs it.
"""
from __future__ import annotations

import os
import struct
from pathlib import Path

KDIR = Path(__file__).resolve().parent / "kernels"
B, HL, H, RANK, PW = 4, 640, 2560, 320, 384
TILE = 32
EPS = 1e-6
MODES = {"norm": 0, "mid": 1, "gate": 2, "write": 3}
CB = {"a": 0, "b": 1, "c": 2, "d": 3, "tmp": 4, "zero": 5, "stage": 5, "acc": 6, "out": 16, "out2": 17}   # kernels/gr_cbs.hpp
GROUPS, GROUP_T = 4, 5                                       # gate (layout 0): the 20 hidden tiles in 4 groups of 5
BF16_TILE, FP32_TILE = 2048, 4096
MID_T = 11                                                   # mid: the partial tiles read per row tile (10 rank, the injection's)
WRITE_BATCH = 4                                              # write (layout 1): residual and block tiles per read barrier
INV_PAGE = TILE * 4                                          # layout 1: compact 1 / rms, one 128-byte row-major page per (branch, row tile)
# The kernels' layout (named compile-time arg "layout"; RP2a-2, docs/tt/prefill-rp2-gr.md §6). 0: RP2a-1's (6709a450). 1: the same
# fp32 operations in the same order for every output element, other units and batches: mid by (row tile, partial tile), gate by
# (hidden tile, row tile) with the fp32 branch sum held in DEST two branches an acquire (full-sync DEST), 1 / rms compact
# [1, 4, rows / 32, 32] fp32 row-major (norm writes it, gate expands it into column 0), write's reads and writes in batches. 2: layout 1
# with the write by (row tile, hidden group): the 4 branches of 5 hidden tiles a unit, so the block tile is read once for the 4 branches
# (RP2a-4, docs/tt/prefill-rp2-gr.md §8). slab_check gr compares LAYOUT bit for bit with REFERENCE_LAYOUT, the layout that served
# before it.
LAYOUTS = (0, 1, 2)
LAYOUT = 2
REFERENCE_LAYOUT = 1
# The two projections (RP2a-3, docs/tt/prefill-rp2-gr.md §7). "copy": the demo's prefill_linear, which copies the decode's DRAM
# width-sharded weight to an interleaved tensor every call (demo decode_matmul.py:359-375) and runs the demo's prefill config.
# "direct": ttnn.linear on the width-sharded weight itself (the 2D multicast program's DRAM width-sharded in1 path,
# matmul_multicore_reuse_mcast_2d_program_factory.cpp:585-596, :686-694, :1021-1027), the demo's config with a wider K block. The C1
# probe (tt/tools/gr_mm_probe.py, e3b17254) found every config bit-equal at 2048 rows, the direct reads included, and these the
# fastest with no extra DRAM: down 0.082 against 0.103 ms (in0_block_w 16), up 0.0665 against 0.085 ms (in0_block_w 12). No copy,
# no extra DRAM, the same bits; slab_check gr compares the two bit for bit.
PROJECTIONS = ("copy", "direct")
PROJECTION = "direct"
IN0_BLOCK_W = {"down": 16, "up": 12}
# Switches that move bits (RP2a-4b/4c, docs/tt/prefill-rp2-gr.md §9), off by default; each measured alone (slab_check gr --gr-variant)
# before a records round turns it on. PARTIALS: "gather" (the 4 chips' fp32 partials all-gathered, mid sums them in chip order) or
# "allreduce" (ttnn.all_reduce sums them, mid reads the sum: another summation order and path; queue188: -6.6 to -7.8 ms a slab, block
# rel 0.0019-0.0021 against the oracle). The approximate sigmoid was measured and dropped (§9).
# The engine's --gr-partials sets PARTIALS through STRATA_GR_PARTIALS (read here, at the first import, after the engine's environment:
# tt/engine/engine_main.py apply_slab_gr_env); make_run_config turns it on where its own records exist (`-grar`), as the other switches.
SWITCHES = {"PARTIALS": ("gather", "allreduce")}
PARTIALS_ENV = "STRATA_GR_PARTIALS"
PARTIALS = os.environ.get(PARTIALS_ENV) or "gather"
if PARTIALS not in SWITCHES["PARTIALS"]:
    raise ValueError(f"{PARTIALS_ENV}={PARTIALS!r}: one of {SWITCHES['PARTIALS']}")
# timing-only variants (slab_check gr --gr-programs; serving is 0): bit 1 no DRAM reads, bit 2 no arithmetic, bit 4 no DRAM writes
PROBES = (0, 1, 2, 4, 7)
NUM_CBS = 64                    # NUM_CIRCULAR_BUFFERS on Blackhole (tt_metal/api/tt-metalium/circular_buffer_constants.h:31)


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def units_of(mode: str, rt: int, layout: int = LAYOUT) -> list[int]:
    """A mode's work units, in the order the kernels decode them (kernels/gr_reader.cpp): norm b * RT + rt; write b * RT + rt (layouts
    0, 1) or rt * 4 + g (layout 2, g the group of 5 hidden tiles); mid rt (layout 0) or rt * 11 + t (layouts 1, 2); gate g * RT + rt
    (layout 0) or ct * RT + rt (layouts 1, 2, ct the hidden tile 0..19)."""
    if mode == "write" and layout == 2:
        return list(range(rt * GROUPS))
    if mode in ("norm", "write"):
        return [b * rt + r for b in range(B) for r in range(rt)]
    if mode == "mid":
        return list(range(rt)) if layout == 0 else list(range(rt * MID_T))
    if layout == 0:
        return [g * rt + r for g in range(GROUPS) for r in range(rt)]
    return list(range(HL // TILE * rt))


def split(units: list[int], cores: int) -> list[list[int]]:
    """Contiguous runs over the cores (norm, gate: a core's units share few branches / groups, so its gamma tiles are read once
    each)."""
    n = min(cores, len(units))
    base, extra = divmod(len(units), n)
    out, i = [], 0
    for c in range(n):
        k = base + (1 if c < extra else 0)
        out.append(units[i:i + k])
        i += k
    return out


def cb_pages(mode: str, layout: int = LAYOUT) -> dict:
    """CB index -> (page bytes, pages, fp32?) of a mode's program (kernels/gr_cbs.hpp; the kernels' waits and reserves fit them). The
    stage CB (layout 1, norm and gate) is a dataflow kernel's scratch page for compact 1 / rms, reserved once and never pushed."""
    if mode == "norm":
        pages = {CB["a"]: (BF16_TILE, 4, False), CB["b"]: (FP32_TILE, 8, True), CB["c"]: (FP32_TILE, HL // TILE, True),
                 CB["tmp"]: (FP32_TILE, 1, True), CB["out"]: (BF16_TILE, 4, False), CB["out2"]: (FP32_TILE, 2, True)}
        return pages if layout == 0 else {**pages, CB["stage"]: (INV_PAGE, 1, True)}
    if mode == "mid":
        return {CB["a"]: (FP32_TILE, 8, True), CB["zero"]: (BF16_TILE, 1, False), CB["out"]: (BF16_TILE, 4, False),
                CB["out2"]: (FP32_TILE, 2, True)}
    if mode == "gate":
        if layout == 0:
            return {CB["a"]: (BF16_TILE, 2 * B, False), CB["b"]: (BF16_TILE, 2 * B, False), CB["c"]: (FP32_TILE, B * GROUP_T, True),
                    CB["d"]: (FP32_TILE, 2 * B, True), CB["acc"]: (FP32_TILE, 2, True), CB["out"]: (BF16_TILE, 4, False)}
        return {CB["a"]: (BF16_TILE, 2 * B, False), CB["b"]: (BF16_TILE, 2 * B, False), CB["c"]: (FP32_TILE, 2 * B, True),
                CB["d"]: (FP32_TILE, 2 * B, True), CB["acc"]: (FP32_TILE, 2, True), CB["out"]: (BF16_TILE, 4, False),
                CB["stage"]: (B * INV_PAGE, 1, True)}
    if layout == 0:
        return {CB["a"]: (BF16_TILE, 4, False), CB["b"]: (BF16_TILE, 4, False), CB["c"]: (FP32_TILE, 2, True),
                CB["out"]: (BF16_TILE, 4, False)}
    if layout == 1:
        return {CB["a"]: (BF16_TILE, 2 * WRITE_BATCH, False), CB["b"]: (BF16_TILE, 2 * WRITE_BATCH, False),
                CB["c"]: (FP32_TILE, 2, True), CB["out"]: (BF16_TILE, 2 * WRITE_BATCH, False)}
    # layout 2: a hidden tile's 4 branches' residual tiles and its block tile a batch, the 4 branches' injection tiles (column 0 the
    # branch's coefficient) per row tile, the injection tile staged once
    return {CB["a"]: (BF16_TILE, 2 * B, False), CB["b"]: (BF16_TILE, 2, False), CB["c"]: (FP32_TILE, 2 * B, True),
            CB["out"]: (BF16_TILE, 2 * B, False), CB["stage"]: (FP32_TILE, 1, True)}


def full_sync(mode: str, layout: int = LAYOUT) -> bool:
    """Full-sync DEST (8 fp32 tiles, packs not overlapped with the math): gate in layout 1 holds its branch sum there."""
    return mode == "gate" and layout >= 1


# the fp32 CBs a mode's compute copies into DEST (copy_tile, unpacked straight to DEST: their fp32 kept; none feeds the FPU)
UNPACK_TO_DEST = {"norm": (CB["b"], CB["c"], CB["tmp"]), "mid": (CB["a"],), "gate": (CB["c"], CB["d"], CB["acc"]),
                  "write": (CB["c"],)}


class SlabGr:
    """The four programs of one slab form (rows) on one mesh; built per call (generic_op's cache keys the kernels, their compile-time
    args and CBs, not the addresses)."""

    def __init__(self, mesh, rows: int, cores: int | None = None, probe: int = 0, layout: int = LAYOUT):
        import ttnn
        if rows % TILE:
            raise ValueError(f"slab.gr: {rows} rows is not whole tiles")
        self.ttnn, self.mesh, self.rows, self.rt = ttnn, mesh, rows, rows // TILE
        self.chips = mesh.get_num_devices()
        grid = mesh.compute_with_storage_grid_size()
        self.grid_x, self.cores_max = grid.x, grid.x * grid.y if cores is None else min(cores, grid.x * grid.y)
        if probe not in PROBES:
            raise ValueError(f"slab.gr: probe {probe} is not one of {PROBES}")
        self.probe = probe
        if layout not in LAYOUTS:
            raise ValueError(f"slab.gr: layout {layout} is not one of {LAYOUTS}")
        self.layout = layout

    def _cores(self, n: int):
        ttnn = self.ttnn
        coords = [(i % self.grid_x, i // self.grid_x) for i in range(n)]
        full, rest = divmod(n, self.grid_x)
        ranges = []
        if full:
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.grid_x - 1, full - 1)))
        if rest:
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full), ttnn.CoreCoord(rest - 1, full)))
        return coords, ttnn.CoreRangeSet(ranges)

    def program(self, mode: str, inputs: list, outputs: list, extra: tuple = ()):
        """`extra`: more named compile-time args (mid's "summed")."""
        ttnn = self.ttnn
        runs = split(units_of(mode, self.rt, self.layout), self.cores_max)
        coords, core_set = self._cores(len(runs))
        width = max(len(r) for r in runs)
        rt_args = ttnn.RuntimeArgs()
        for (x, y), run in zip(coords, runs):
            rt_args[x][y] = [len(run), *run, *([0] * (width - len(run)))]
        switches = {"summed": 0, **dict(extra)}                                  # every kernel names it (0 where unused)
        named = [("mode", MODES[mode]), ("RT", self.rt), ("probe", self.probe), ("layout", self.layout), *switches.items()]
        named_c = [*named, ("inv_h", f32_bits(1.0 / H)), ("eps", f32_bits(EPS))]
        cbs = []
        for index, (page, pages, fp32) in sorted(cb_pages(mode, self.layout).items()):
            fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32 if fp32 else ttnn.bfloat16, page_size=page)
            cbs.append(ttnn.CBDescriptor(total_size=page * pages, core_ranges=core_set, format_descriptors=[fmt]))
        cc = ttnn.ComputeConfigDescriptor()
        cc.math_fidelity = ttnn.MathFidelity.HiFi4
        cc.fp32_dest_acc_en = True
        cc.dst_full_sync_en = full_sync(mode, self.layout)
        cc.math_approx_mode = False
        modes = type(ttnn.ComputeConfigDescriptor().unpack_to_dest_mode)([ttnn.UnpackToDestMode.Default] * NUM_CBS)
        for i in UNPACK_TO_DEST[mode]:
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = modes

        def k(role, config, common, nm):
            return ttnn.KernelDescriptor(
                kernel_source=str(KDIR / f"gr_{role}.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set, named_compile_time_args=nm, runtime_args=rt_args, common_runtime_args=common, config=config)
        kernels = [
            k("reader", ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.RISCV_1_default),
              [t.buffer_address() for t in inputs], named),
            k("writer", ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default),
              [t.buffer_address() for t in outputs], named),
            k("compute", cc, [], named_c),
        ]
        program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        pd = ttnn.MeshProgramDescriptor()
        pd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, self.chips - 1))] = program
        return pd

    def _alloc(self, shape, dtype, row_major: bool = False):
        ttnn = self.ttnn
        return ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dtype, ttnn.ROW_MAJOR_LAYOUT if row_major else ttnn.TILE_LAYOUT,
                                              self.mesh, ttnn.DRAM_MEMORY_CONFIG)

    def norm(self, residual, stats, gamma_rows):
        """(n [1, 1, rows, 2560] BF16, 1 / rms): layout 0 [1, 4, rows, 32] fp32 TILE (column 0), layout 1 [1, 4, rows / 32, 32] fp32
        row-major (page b * RT + rt holds the 32 rows' values)."""
        ttnn = self.ttnn
        n = self._alloc((1, 1, self.rows, H), ttnn.bfloat16)
        inv = (self._alloc((1, B, self.rows, TILE), ttnn.float32) if self.layout == 0
               else self._alloc((1, B, self.rt, TILE), ttnn.float32, row_major=True))
        ttnn.generic_op([residual, stats, gamma_rows, n, inv], self.program("norm", [residual, stats, gamma_rows], [n, inv]))
        return n, inv

    def mid(self, gathered, summed: bool = False):
        """gathered: the 4 chips' fp32 partials [4, 1, rows, 384]; `summed`: their sum [1, 1, rows, 384] instead (PARTIALS
        "allreduce"; layouts 1 and 2)."""
        ttnn = self.ttnn
        if summed and self.layout == 0:
            raise ValueError("slab.gr: a summed partial needs layout 1 or 2")
        low, inj = self._alloc((1, 1, self.rows, PW), ttnn.bfloat16), self._alloc((1, 1, self.rows, TILE), ttnn.float32)
        ttnn.generic_op([gathered, low, inj], self.program("mid", [gathered], [low, inj], (("summed", int(summed)),)))
        return low, inj

    def gate(self, up, residual, inv, gamma_rows):
        blk = self._alloc((1, 1, self.rows, HL), self.ttnn.bfloat16)
        self.ttnn.generic_op([up, residual, inv, gamma_rows, blk], self.program("gate", [up, residual, inv, gamma_rows], [blk]))
        return blk

    def write(self, residual, block, inj):
        out = self._alloc((1, B, self.rows, HL), self.ttnn.bfloat16)
        self.ttnn.generic_op([residual, block, inj, out], self.program("write", [residual, block, inj], [out]))
        return out


_PROGRAMS: dict = {}
STATS = {"reads": 0, "writes": 0, "forms": []}   # for the engine's INFO (--prefill-gr slab): calls so far, the slab forms built


def _not_captured(ttnn, what: str) -> None:
    graph = getattr(ttnn, "graph", None)
    if graph is not None and graph.is_graph_capture_active():
        raise RuntimeError(f"slab.gr.{what} under a graph capture: its buffers would not be real")


def programs(mesh, rows: int, layout: int = LAYOUT) -> SlabGr:
    key = (id(mesh), rows, layout)
    if key not in _PROGRAMS:
        _PROGRAMS[key] = SlabGr(mesh, rows, layout=layout)
        STATS["forms"] = sorted({r for (_, r, _) in _PROGRAMS})
    return _PROGRAMS[key]


_CONFIGS: dict = {}


def direct_config(ttnn, module, rows: int, k: int, n: int, which: str):
    """The demo's prefill config for [rows, k] x [k, n] (prefill_dense.py:144-180, through module.prefill_dense) with in0_block_w
    IN0_BLOCK_W[which]: the same grid, per-core blocks and output subblock."""
    key = (id(module.prefill_dense), rows, k, n, which)
    if key not in _CONFIGS:
        base = module.prefill_dense.program_config(rows, k, n)
        bw = IN0_BLOCK_W[which]
        if (k // TILE) % bw:
            raise ValueError(f"slab.gr: in0_block_w {bw} does not divide K = {k // TILE} tiles")
        grid = base.compute_with_storage_grid_size
        _CONFIGS[key] = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(int(grid.x), int(grid.y)), in0_block_w=bw, out_subblock_h=int(base.out_subblock_h),
            out_subblock_w=int(base.out_subblock_w), per_core_M=int(base.per_core_M), per_core_N=int(base.per_core_N),
            transpose_mcast=False, fused_activation=None, fuse_batch=False)
    return _CONFIGS[key]


def project(ttnn, module, x, weight, rows: int, k: int, n: int, which: str, projections: str, dtype=None):
    """One of the read's projections: "copy" the demo's prefill_linear (an interleaved copy of the weight a call), "direct" the
    linear on the width-sharded weight itself."""
    if projections == "copy":
        from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import prefill_linear
        return prefill_linear(x, weight, module.prefill_dense.program_config(rows, k, n), compute_kernel_config=module.compute_config,
                              dtype=dtype)
    return ttnn.linear(x, weight, memory_config=ttnn.DRAM_MEMORY_CONFIG, program_config=direct_config(ttnn, module, rows, k, n, which),
                       compute_kernel_config=module.compute_config, dtype=dtype)


def defaults() -> dict:
    """The switches' bit-keeping values (gr.SWITCHES' first): the reference a variant is measured against."""
    return {key.lower(): values[0] for key, values in SWITCHES.items()}


def read_rows(module, residual_rows, layout: int | None = None, projections: str | None = None, partials: str | None = None):
    """The hook's read: (block [1, 1, rows, 640] BF16, state(residual, inj [1, 1, rows, 32] fp32)). The demo's all-gathers are its
    own calls (demo ttnn/gr.py:782-787, :874-879, :905, :983-988); the projections per `projections` (PROJECTION unless named).
    `layout`: LAYOUT unless named (slab_check's comparisons)."""
    import ttnn
    _not_captured(ttnn, "read_rows")
    layout = LAYOUT if layout is None else layout
    projections = PROJECTION if projections is None else projections
    partials = PARTIALS if partials is None else partials
    if projections not in PROJECTIONS:
        raise ValueError(f"slab.gr: projections {projections!r} is not one of {PROJECTIONS}")
    if partials not in SWITCHES["PARTIALS"]:
        raise ValueError(f"slab.gr: partials {partials!r}: one of {SWITCHES}")
    from models.demos.blackhole.qwen38_flash_next.ttnn.gr import Qwen38TTNNGatedResidualState
    dram = ttnn.DRAM_MEMORY_CONFIG
    rows = int(residual_rows.shape[2])
    g = programs(module.mesh_device, rows, layout)
    stats = ttnn.rms_norm_pre_all_gather(residual_rows, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=module.compute_config)
    gathered = ttnn.all_gather(stats, dim=3, cluster_axis=1, memory_config=dram)
    ttnn.deallocate(stats)
    gamma = module.weights.norm_scale_rows
    if gamma is None:
        raise RuntimeError("slab.gr: the module's weights have no norm_scale_rows (gamma/4 over the 32 tile rows, demo gr.py:341-347)")
    n, inv = g.norm(residual_rows, gathered, gamma)
    ttnn.deallocate(gathered)
    partial = project(ttnn, module, n, module.weights.down_inject, rows, B * HL, PW, "down", projections, dtype=ttnn.float32)
    ttnn.deallocate(n)
    if partials == "allreduce":
        parts = ttnn.all_reduce(partial, cluster_axis=1, memory_config=dram)       # [1, 1, rows, 384] fp32, the same on every chip
    else:
        parts = ttnn.all_gather(partial, dim=0, cluster_axis=1, memory_config=dram)
    ttnn.deallocate(partial)
    low, inj = g.mid(parts, summed=partials == "allreduce")
    ttnn.deallocate(parts)
    up = project(ttnn, module, low, module.weights.up, rows, PW, B * HL, "up", projections)
    ttnn.deallocate(low)
    block = g.gate(up, residual_rows, inv, gamma)
    ttnn.deallocate(up)
    ttnn.deallocate(inv)
    block.update_tensor_topology(residual_rows.tensor_topology())
    STATS["reads"] += 1
    return block, Qwen38TTNNGatedResidualState(residual=residual_rows, injection=inj)


def write_rows(module, block_rows, state, layout: int | None = None):
    """The hook's write: residual + inj * block -> [1, 4, rows, 640] BF16 (the state's inj is ours, from read_rows; both layouts make
    the same inj)."""
    import ttnn
    _not_captured(ttnn, "write_rows")
    rows = int(state.residual.shape[2])
    out = programs(module.mesh_device, rows, LAYOUT if layout is None else layout).write(state.residual, block_rows, state.injection)
    out.update_tensor_topology(state.residual.tensor_topology())
    STATS["writes"] += 1
    return out


class _Hook:
    read_rows = staticmethod(read_rows)
    write_rows = staticmethod(write_rows)


HOOK = _Hook()
