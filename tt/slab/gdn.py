"""The GDN block of a prefill slab with our own pre and post programs around the demo's chunk kernel (P1 RP2b, docs/tt/prefill-rp2b-gdn.md
§3). A drop-in through the demo hook tt/patches/p1-slab-gdn (`QWEN38_SLAB_GDN=slab.gdn:HOOK`) in place of the demo's slab chain from
the in-projection's output to the out-projection's input (demo ttnn/gdn.py:2530-2894) and of the commit's history (:3233-3271); the
gather, both projections, the chunk kernel, the reduce-scatter and the final state's copy stay the demo's.

A layer (per chip, T rows, NC = T / 32 tile rows):
    projected = the demo's in-projection [1, 1, T, 4160] BF16 (gdn._project_rows_linear)
    pre       = our program (kernels/gdn_pre_*.cpp, from the demo's ttnn/fused/gdn_pre_rows): the FIR taps by exact 0/1 select matmuls,
                the conv, silu, v's row-mask multiply, the beta / log-decay gates (times the padded slab's mask), the z sigmoid ->
                the rows state's q, k [1, 1, T, 512] (flat: the raw silu columns), v [1, 1, T, 1536], beta, g [1, 1, T, 12] fp32,
                and sig [1, 1, T, 1536] BF16
    o, final  = the demo's chunk kernel on the rows state (gdn._chunk_rows), fp32 [12, T, 128] head-major
    o16       = the demo's post_cast (ttnn/fused/gdn_post_rows, unchanged): fp32 -> BF16
    gated     = our post_norm (kernels/gdn_post_*_norm.cpp, from the demo's): the weighted RMSNorm, the token-major fold, the gate ->
                [1, 1, T, 1536] BF16 in DRAM; and the next FIR history tile into this form's scratch [1, 1, 32, 2560] (the last
                tile row of a full slab, the last committed one of a padded slab)
    output    = the demo's out-projection, reduce-scatter and copy into rows_state.output (gdn.py:2895-2918, the same calls)
The commit (HOOK.commit_history) copies the scratch history into rows_state.history; the demo's own commit copies the final state.

Exactness: each arithmetic step is the chain op's own LLK sequence in its DEST width, one pack per op (the demo's fused programs'
contract, device-tested by the demo at 32 / 128 rows; at the slab's NC by slab_check gdn); the rest is data movement. So the prompt state
is the chain's bit for bit, and today's records replay.

ttnn and demo APIs (pinned tree): generic_op through the demo's ttnn/fused/program.py helpers (reader_kernel, compute_kernel,
writer_kernel, cb_descriptor, program_descriptor, run_program, accessor_args, allocate); gdn_pre_rows' host helpers (selection_tiles,
constant_tiles, split_units: gdn_pre_rows/__init__.py:214-233, :278-300, :480-510); gdn_post_rows.post_cast / scalar_tensor / NORM_CBS
(gdn_post_rows/__init__.py:222-256, :172-180, :88-102).
"""
from __future__ import annotations

from pathlib import Path

KDIR = Path(__file__).resolve().parent / "kernels"
PKG = "models.demos.blackhole.qwen38_flash_next"
TILE = 32
HEADS, HEAD_DIM = 12, 128
QK_WIDTH, VALUE_WIDTH, QKV_WIDTH, PROJECTION_WIDTH = 512, 1536, 2560, 4160
HIDDEN_LOCAL = 640
# group B (the gates and the z sigmoid) takes this many trailing grid columns; group A (the conv) the rest. The demo's 2 were sized for
# one tile row; at the slab's NC the z sigmoid is 3,072 tiles a layer. Tuned by slab_check gdn's timing.
GROUP_B_COLUMNS = 3
# CBs: (index, dtype name, pages, group). The kernels' indices must match.
PRE_CBS = (
    (0, "bf16", 16, "A"),   # in: two windows of (previous tile row | this one)
    (1, "bf16", 9, "A"),    # sel: the nine selection tiles
    (2, "bf16", 16, "A"),   # tap: the four taps' four column tiles of the group
    (3, "bf16", 16, "A"),   # tapfull: the same rows broadcast to full tiles
    (4, "bf16", 3, "A"),    # shift: taps 0..2 of one column tile
    (5, "bf16", 2, "A"),    # conv: the running FIR accumulator
    (6, "bf16", 4, "A"),    # x: silu(conv) of a v unit
    (14, "bf16", 8, "A"),   # out: what the writer emits, two units deep
    (15, "bf16", 2, "A"),   # mask: the chain's row_mask_bf16_col tile of a v unit
    (16, "bf16", 2, "A"),   # maskfull: the same column broadcast across the tile
    (20, "bf16", 2, "B"),   # ab: the a and b column tiles
    (21, "bf16", 4, "B"),   # z: one z value head's four column tiles
    (22, "fp32", 2, "B"),   # const: dt_bias and neg_exp_A as full fp32 tiles
    (23, "fp32", 2, "B"),   # beta
    (24, "fp32", 2, "B"),   # g
    (25, "bf16", 8, "B"),   # sig
    (27, "fp32", 2, "B"),   # maskb: the padded slab's mask tile broadcast across its columns
)
PRE_FP32_COPY_CBS = (22, 27)          # fp32 CBs group B's compute reads with copy_tile: exact, not through the 19-bit source path
POST_PROBE_CBS = ((18, "fp32", 1), (19, "fp32", 1))   # post_norm's reader / writer scratch for the padded history search
STATS: dict = {"calls": 0, "forms": set(), "padded_calls": 0}


def _mods():
    import importlib
    return (importlib.import_module(f"{PKG}.ttnn.fused.program"), importlib.import_module(f"{PKG}.ttnn.fused.gdn_pre_rows"),
            importlib.import_module(f"{PKG}.ttnn.fused.gdn_post_rows"))


def _dtype(ttnn, name: str):
    return {"bf16": ttnn.bfloat16, "fp32": ttnn.float32}[name]


def cb_region(group: str) -> int:
    """Bytes of circular buffers a core of pre's group A or B takes, or post_norm's ("post")."""
    if group == "post":
        _fp, _pre, post = _mods()
        return sum(pages * _fp.TILE_BYTES[dtype] for _i, dtype, pages in post.NORM_CBS) + sum(4096 * p for _i, _d, p in POST_PROBE_CBS)
    return sum(pages * (4096 if dtype == "fp32" else 2048) for _i, dtype, pages, g in PRE_CBS if g == group)


def upload_constants(mesh, dt_bias, neg_exp_A):
    """The layer's pre constants: (constants [1, 2, 32, 32] fp32 per device: the dt_bias and neg_exp_A rows; selects [1, 9, 32, 32]
    BF16 replicated: the 0/1 shift tiles). Uploads: call outside any trace capture (the demo's warm passes)."""
    _fp, pre, _post = _mods()
    selects = pre._upload(pre.selection_tiles().reshape(1, pre.SELECT_TILES, TILE, TILE), pre.BF16, mesh, per_device=False)
    return pre.constant_tiles(mesh, dt_bias, neg_exp_A), selects


def run_pre(projected, history, taps, constants, selects, q, k, v, beta, g, sig, mask=None, group_b_columns: int | None = None):
    """Our pre program on explicit per-device tensors: projected [1, 1, T, 4160] BF16, history [1, 1, 32, 2560] BF16 (rows 0..2),
    taps 4 x [1, 1, 1, 2560] BF16, the two constant tensors of upload_constants; outputs (pre-allocated) q, k [1, 1, T, 512] BF16,
    v [1, 1, T, 1536] BF16, beta, g [1, 1, T, 12] fp32, sig [1, 1, T, 1536] BF16; mask: the padded slab's [1, 1, T, 1] fp32 (None: a
    full slab). Returns sig."""
    import ttnn
    fp, pre, _post = _mods()
    rows = int(projected.shape[-2])
    if rows % TILE or tuple(projected.shape) != (1, 1, rows, PROJECTION_WIDTH):
        raise ValueError(f"the GDN pre program takes a [1, 1, 32 NC, {PROJECTION_WIDTH}] projection, got {tuple(projected.shape)}")
    for name, t, width, dt in (("q", q, QK_WIDTH, ttnn.bfloat16), ("k", k, QK_WIDTH, ttnn.bfloat16), ("v", v, VALUE_WIDTH, ttnn.bfloat16),
                               ("beta", beta, HEADS, ttnn.float32), ("g", g, HEADS, ttnn.float32), ("sig", sig, VALUE_WIDTH, ttnn.bfloat16)):
        if tuple(t.shape) != (1, 1, rows, width) or t.dtype != dt:
            raise ValueError(f"the GDN pre program's {name} must be [1, 1, {rows}, {width}] {dt}, got {tuple(t.shape)} {t.dtype}")
    chunks = rows // TILE
    padded = mask is not None
    mesh = projected.device()
    grid = mesh.compute_with_storage_grid_size()
    columns = GROUP_B_COLUMNS if group_b_columns is None else int(group_b_columns)
    split = pre.split_units(mesh, chunks, columns * grid.y)

    def pairs(units, w):
        return [value for item in units[w.start:w.start + w.count] for value in item]

    mask_t = mask if padded else projected                      # (a full slab's mask accessor is a dummy: never read)
    reader_a_cta = []
    for t in (projected, history, *taps, selects):
        reader_a_cta.extend(fp.accessor_args(t))
    reader_a_addrs = [projected.buffer_address(), history.buffer_address(), *(t.buffer_address() for t in taps),
                      selects.buffer_address(), rows]
    writer_a_cta = [chunks, *fp.accessor_args(q), *fp.accessor_args(k), *fp.accessor_args(v)]
    writer_a_addrs = [q.buffer_address(), k.buffer_address(), v.buffer_address(), rows]
    reader_b_cta = [*fp.accessor_args(projected), *fp.accessor_args(constants), *fp.accessor_args(mask_t)]
    reader_b_addrs = [projected.buffer_address(), constants.buffer_address(), mask_t.buffer_address()]
    writer_b_cta = [*fp.accessor_args(beta), *fp.accessor_args(g), *fp.accessor_args(sig)]
    writer_b_addrs = [beta.buffer_address(), g.buffer_address(), sig.buffer_address()]
    named = {"padded": int(padded)}
    cbs = [fp.cb_descriptor(index, _dtype(ttnn, dt), fp.TILE_BYTES[_dtype(ttnn, dt)], pages,
                            split.a_cores if group == "A" else split.b_cores) for index, dt, pages, group in PRE_CBS]
    kernels = [
        fp.reader_kernel(str(KDIR / "gdn_pre_reader_qkv.cpp"), split.a_cores, reader_a_cta,
                         [(w.core, [*reader_a_addrs, w.count, *pairs(split.a_units, w)]) for w in split.a_work]),
        fp.compute_kernel(str(KDIR / "gdn_pre_compute_qkv.cpp"), split.a_cores, [],
                          [(w.core, [w.count, *pairs(split.a_units, w)]) for w in split.a_work],
                          fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=False, approx=False),
        fp.writer_kernel(str(KDIR / "gdn_pre_writer_qkv.cpp"), split.a_cores, writer_a_cta,
                         [(w.core, [*writer_a_addrs, w.count, *pairs(split.a_units, w)]) for w in split.a_work]),
        fp.reader_kernel(str(KDIR / "gdn_pre_reader_gates.cpp"), split.b_cores, reader_b_cta,
                         [(w.core, [*reader_b_addrs, w.count, *pairs(split.b_units, w)]) for w in split.b_work], named=named),
        fp.compute_kernel(str(KDIR / "gdn_pre_compute_gates.cpp"), split.b_cores, [],
                          [(w.core, [w.count, *pairs(split.b_units, w)]) for w in split.b_work], named=named,
                          defines=[("INP_FLOAT32", "1")], fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True, approx=False,
                          unpack_to_dest_fp32=PRE_FP32_COPY_CBS),
        fp.writer_kernel(str(KDIR / "gdn_pre_writer_gates.cpp"), split.b_cores, writer_b_cta,
                         [(w.core, [*writer_b_addrs, w.count, *pairs(split.b_units, w)]) for w in split.b_work]),
    ]
    io = [projected, history, *taps, constants, selects, *((mask,) if padded else ()), q, k, v, beta, g, sig]
    fp.run_program(io, fp.program_descriptor(kernels, cbs))
    return sig


def run_post_norm(o16, sig, norm, scalars, projected, gated, history_next, mask=None):
    """Our post_norm on per-device tensors: o16 [12, T, 128] BF16 (the demo's post_cast of the chunk kernel's output), sig, norm
    [1, 1, 1, 128] BF16, scalars (gdn_post_rows.scalar_tensor), projected (the history's source); outputs gated [1, 1, T, 1536] BF16 and
    history_next [1, 1, 32, 2560] BF16; mask as run_pre's. Returns gated."""
    import ttnn
    fp, _pre, post = _mods()
    rows = int(o16.shape[-2])
    chunks = rows // TILE
    if tuple(o16.shape) != (HEADS, rows, HEAD_DIM) or tuple(gated.shape) != (1, 1, rows, VALUE_WIDTH):
        raise ValueError(f"post_norm takes o16 [12, T, 128] and gated [1, 1, T, 1536], got {tuple(o16.shape)}, {tuple(gated.shape)}")
    if tuple(history_next.shape) != (1, 1, TILE, QKV_WIDTH):
        raise ValueError(f"post_norm's history tile must be [1, 1, 32, {QKV_WIDTH}], got {tuple(history_next.shape)}")
    padded = mask is not None
    mesh = o16.device()
    work = fp.split_work(HEADS * chunks, mesh)
    cores = fp.core_rectangle(work, mesh)
    mask_t = mask if padded else projected
    cbs = [fp.cb_descriptor(index, dtype, fp.TILE_BYTES[dtype], pages, cores) for index, dtype, pages in post.NORM_CBS]
    cbs += [fp.cb_descriptor(index, _dtype(ttnn, dt), fp.TILE_BYTES[_dtype(ttnn, dt)], pages, cores) for index, dt, pages in POST_PROBE_CBS]
    reader_cta = []
    for t in (o16, sig, norm, scalars, projected, mask_t):
        reader_cta.extend(fp.accessor_args(t))
    reader_addrs = [o16.buffer_address(), sig.buffer_address(), norm.buffer_address(), scalars.buffer_address(), projected.buffer_address()]
    writer_cta = [*fp.accessor_args(gated), *fp.accessor_args(history_next), *fp.accessor_args(mask_t)]
    writer_addrs = [gated.buffer_address(), history_next.buffer_address()]
    named = {"padded": int(padded)}
    kernels = [
        fp.reader_kernel(str(KDIR / "gdn_post_reader_norm.cpp"), cores, reader_cta,
                         [(w.core, [*reader_addrs, chunks, 1, w.count, w.start, mask_t.buffer_address()]) for w in work], named=named),
        fp.writer_kernel(str(KDIR / "gdn_post_writer_norm.cpp"), cores, writer_cta,
                         [(w.core, [*writer_addrs, chunks, rows, 1, w.count, w.start, mask_t.buffer_address()]) for w in work],
                         named=named),
        fp.compute_kernel(str(KDIR / "gdn_post_compute_norm.cpp"), cores, [], [(w.core, [w.count]) for w in work],
                          fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=False, approx=False),
    ]
    io = [o16, sig, norm, scalars, projected, *((mask,) if padded else ()), gated, history_next]
    fp.run_program(io, fp.program_descriptor(kernels, cbs))
    return gated


# ------------------------------------------------------------------------------------------------------------ the demo hook

_CONSTANTS: dict = {}           # layer index -> (constants, selects): uploaded at the layer's first (eager) slab call
_HISTORY: dict = {}             # (rows, padded) -> the form's next-history scratch [1, 1, 32, 2560] BF16 (post_norm writes, commit copies)
_SCALARS: dict = {}             # "post": gdn_post_rows.scalar_tensor (the norm's reduce scaler and eps tiles)


def _tracing(ttnn, t) -> bool:
    return bool(ttnn.is_trace_capture_active(t.device()))


def _layer_constants(ttnn, gdn):
    key = int(gdn.weights.layer_index)
    if key not in _CONSTANTS:
        if _tracing(ttnn, gdn.weights.dt_bias):
            raise RuntimeError(f"slab.gdn: GDN layer {key}'s first slab call is under a trace capture: its constants are uploads, made in "
                               "the eager warm pass (run every slab form eagerly before the captures)")
        _CONSTANTS[key] = upload_constants(gdn.mesh_device, gdn.weights.dt_bias, gdn.weights.neg_exp_A)
    return _CONSTANTS[key]


def _not_captured(ttnn, what: str) -> None:
    graph = getattr(ttnn, "graph", None)
    if graph is not None and graph.is_graph_capture_active():
        raise RuntimeError(f"slab.gdn.{what} under a graph capture: its buffers would not be real")


def _history_scratch(ttnn, mesh, rows: int, padded: bool):
    key = (rows, padded)
    if key not in _HISTORY:
        if ttnn.is_trace_capture_active(mesh):
            raise RuntimeError(f"slab.gdn: the {rows}-row form's first slab call is under a trace capture: its history scratch is a "
                               "persistent buffer, made in the eager warm pass (run every slab form eagerly before the captures)")
        fp, _pre, post = _mods()
        _HISTORY[key] = fp.allocate((1, 1, TILE, QKV_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
        if "post" not in _SCALARS:
            _SCALARS["post"] = post.scalar_tensor(mesh)
    return _HISTORY[key]


def rows_body(gdn, full_hidden, rows_state, state):
    """A slab's GDN body from the gathered hidden rows to rows_state.output (the demo's rows_body_composed for a slab rows state,
    ttnn/fused/gdn_rows_wrap.py:173-181, with our pre / post_norm in place of the chain between the projections). Returns (output,
    final_state) as the demo's body does; the next history waits in the form's scratch for commit_history."""
    import importlib
    import ttnn
    _not_captured(ttnn, "rows_body")
    gdn_mod = importlib.import_module(f"{PKG}.ttnn.gdn")
    fp, _pre, post = _mods()
    constants = rows_state.constants
    rows = int(constants.rows)
    if int(constants.tile_rows) != rows or rows % TILE or not rows_state.flat_qk:
        raise ValueError(f"slab.gdn takes a slab rows state in the flat q / k form (rows {rows}, tile rows {constants.tile_rows}, "
                         f"flat {rows_state.flat_qk})")
    pad = gdn_mod.active_pad(constants)
    mask = None if pad is None else pad.mask_fp32
    mesh = gdn.mesh_device
    dram = ttnn.DRAM_MEMORY_CONFIG
    history_next = _history_scratch(ttnn, mesh, rows, mask is not None)
    consts = _layer_constants(ttnn, gdn)
    projected = gdn._project_rows_linear(full_hidden, rows_state)
    sig = fp.allocate((1, 1, rows, VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram)
    run_pre(projected, rows_state.history, gdn.weights.conv_taps, *consts, rows_state.q, rows_state.k, rows_state.v, rows_state.beta,
            rows_state.g, sig, mask)
    o, final_state = gdn._chunk_rows(rows_state, initial_state=state.recurrent)
    o16 = fp.allocate((HEADS, rows, HEAD_DIM), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram)
    post.post_cast(o, o16)
    ttnn.deallocate(o)
    gated = fp.allocate((1, 1, rows, VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram)
    run_post_norm(o16, sig, gdn.weights.norm, _SCALARS["post"], projected, gated, history_next, mask)
    for t in (o16, sig, projected):
        ttnn.deallocate(t)
    # A device op stamps its output (generic_op: the last io tensor; ttnn.copy: the target) with the first sharded placement among its
    # tensors (ttnn/api/ttnn/mesh_device_operation_utils.hpp:125-156, ttnn/core/device_operation_detail.cpp:46-100): post_norm's
    # history scratch would take o16's (head-major, dim 0, from post_cast's input, the chunk kernel's output: demo gdn.py:2821) and
    # the commit's copy would hand it to rows_state.history, whose contract is head-sharded on dim 3 (gdn.py:1210-1233; queue224's
    # smoke failed so in reset_chunk_state_inplace). So our outputs get the chain's placements: gated and the history head-sharded on
    # dim 3 (the hidden columns), as the chain's slices and copies leave them.
    fp.stamp_topology(gated, rows_state.v, shard_dim=3)
    fp.stamp_topology(history_next, rows_state.history, shard_dim=3)
    # the demo's slab out-projection, reduce-scatter and landing, call for call (demo ttnn/gdn.py:2895-2918)
    partial = gdn_mod.prefill_linear(gated, gdn.weights.out, gdn.prefill_dense.program_config(rows, VALUE_WIDTH, 2560),
                                     compute_kernel_config=gdn.projection_compute_config)
    ttnn.deallocate(gated)
    gdn.mesh_contract.mark_local_partial(partial, replicated_reference=full_hidden, expected_shape=(1, 1, rows, 2560))
    output = ttnn.reduce_scatter(partial, dim=3, cluster_axis=gdn_mod.TP_AXIS, memory_config=dram, topology=gdn.collective_topology)
    ttnn.deallocate(partial)
    gdn.mesh_contract.mark_collective_shard(output, replicated_reference=full_hidden, shard_dim=3,
                                            expected_local_shape=(1, 1, rows, HIDDEN_LOCAL))
    gdn_mod._copy_inplace(output, rows_state.output, label="GDN slab output")
    ttnn.deallocate(output)
    ttnn.deallocate(full_hidden)
    rows_state.validate()                    # the rows state's contract (shapes, dtypes, placements: demo gdn.py:1210-1233) as the chain leaves it
    STATS["calls"] += 1
    STATS["forms"].add(rows)
    STATS["padded_calls"] += int(mask is not None)
    return rows_state.output, final_state


def commit_history(gdn, rows_state) -> None:
    """The slab commit's FIR history (in place of demo ttnn/gdn.py:3233-3271): the form's scratch, written by the last rows_body,
    copied into the persistent rows_state.history (rows 0..2 the history, 3..31 zero, as the chain leaves it)."""
    import importlib
    import ttnn
    gdn_mod = importlib.import_module(f"{PKG}.ttnn.gdn")
    rows = int(rows_state.constants.rows)
    key = (rows, gdn_mod.active_pad(rows_state.constants) is not None)
    if key not in _HISTORY:
        raise RuntimeError(f"slab.gdn: a commit of the {rows}-row form ({'padded' if key[1] else 'full'}) before its rows body")
    fp = _mods()[0]
    ttnn.copy(_HISTORY[key], rows_state.history)
    fp.stamp_topology(rows_state.history, rows_state.history, shard_dim=3)   # (the copy stamps its target from its tensors: keep the contract's)
    rows_state.validate()


class _Hook:
    rows_body = staticmethod(rows_body)
    commit_history = staticmethod(commit_history)


HOOK = _Hook()
