"""PLE (layer 1's per-layer embedding injection) over a whole prefill slab in one pass, branch-major (P1 PLE one-pass,
docs/tt/prefill-ple-onepass.md). A drop-in through the demo hook tt/patches/p1-slab-ple (`QWEN38_SLAB_PLE=slab.ple:inject_slab`), in
place of the demo's `_inject_ple_slab` (demo ttnn/layer.py:1319-1363), which runs the 128-row chunk pass 16 times a 2048-row slab:
its gate keeps token-major `[rows, 4, 2560]` fp32 tensors whose branch dim pads to a tile (layer.py:1320-1322; 671 MB at 2048 rows).

The math is the demo's reference (tt/ple.py:195-237; the conv reference.py:172-211), per token t with B = 4 branches, H = 2560 (640 a
chip), e the token's n-gram embedding row:
    key = norm_key(e @ Wk)[b] and query = norm_query(r)[b]: zero-centred RMS norms per branch over H (gamma = 1 + w on the device)
    g[b] = sum_h key[b, h] * query[b, h] / sqrt(H);  c[b] = sigmoid(sign(g) * sqrt(max(|g|, 1e-6)))
    gated[b] = c[b] * (e @ Wv);  n = norm_conv(gated)
    conv[t] = silu(sum_k tap_k * window[t + 3 k]), window = [history (9 rows) | n];  delta = gated + conv;  out = r + delta
    the next history: the 9 rows of n ending at the slab's last committed row.
Here every [4, rows, 640] tensor is branch-major (the residual's own layout, 10.5 MB a chip at 2048 rows, no padding):
- the embedding rows (ROW_MAJOR [1, 1, rows, 640] a chip) tilized and all-gathered once; Wk / Wv as the demo's ttnn.linear; the key's
  (branch, local hidden) columns split into [1, 4, rows, 640] by 4 slices and a concat (as the GR's slab chain, demo ttnn/gr.py:819-826);
- the norms: rms_norm_pre_all_gather, the statistics' all-gather, rms_norm_post_all_gather without a weight (fp32 unit), then the
  per-branch gamma as a [1, 4, 1, 640] fp32 multiply (the post kernel broadcasts one hidden-width gamma, gr.py:603-606);
- the gate as a partial dot product: each chip's fp32 sum over its 640 columns, the 4 partials all-gathered on dim 0 and summed by
  fast_reduce_nc in chip order 0..3 (the GR's partial reduction, gr.py:905-917), no full-width gather;
- the conv on a ROW_MAJOR window [history | n] along the rows (the history stays the demo's token-major [1, 9, 4, 640] state: permuted
  in and out), 4 row-offset slices tilized, multiply and add with the taps as [1, 4, 1, 640];
- the commit: a full slab's last 9 rows; a padded slab (QWEN38_SLAB_PAD) the demo's own one-hot picks: the 128-row block holding row
  accepted - 1 blended from the 16 blocks with `ple_block_pick`, then the demo's `_commit_ple_padded_history` (layer.py:1365-1393);
  with the tail fold (QWEN38_SLAB_TAIL=fold: any accept, docs/tt/prefill-tail-fold.md) the pad's `ple_history_select` instead
  (`commit_by_select`: exact 0/1 matmuls, the same bf16 rows).
Not bit-equal to the demo (the gate's sum runs in a different order, the norms round once instead of twice); the check is
tt/tools/slab_check.py ple against the float64 oracle (tt/slab/ple_stats.py). Every op is a deterministic ttnn program with a fixed
reduction order (the chips 0..3 in fast_reduce_nc, the columns within a chip in the op's own order), independent of the grid.

ttnn calls, each as the demo uses them: to_layout (ple.py:1494), all_gather (ple.py:1364, gr.py:787), linear (ple.py:1373-1384), slice
and concat (gr.py:819-826), rms_norm_pre_all_gather / rms_norm_post_all_gather (gr.py:782-799), multiply / add (ple.py:1424, :1508),
typecast (ple.py:1417), sum (ple.py:1421), fast_reduce_nc (gr.py:913), abs / clamp / sqrt / sign / sigmoid (ple.py:1433-1440), repeat
(ple.py:1441), silu (ple.py:1475), permute (ple.py:1525), reshape (ple.py:1393; with a padded shape, gr.py:931), copy (ple.py:79),
update_tensor_topology (layer.py:1342), deallocate.
Every tensor-tensor multiply and add is one of binary_ng's broadcasts (get_subtile_broadcast_type, binary_ng_device_operation.cpp:
217-246, on the last two logical dims): NONE (equal shapes), ROW_B (the gammas and taps [1, 4, 1, 640] on [1, 4, rows, 640]), COL_B (the
coefficient [1, 4, rows, 1]), SCALAR_B (the padded slab's [1, 1, 1, 1] picks); tt/tests/test_slab_ple.py's stand-in refuses the rest.
"""
from __future__ import annotations

B, HL, H, EMB = 4, 640, 2560, 2560
HISTORY = 9                     # CONV_STATE_LENGTH: (kernel 4 - 1) x dilation 3
DILATION, TAPS = 3, 4
BLOCK = 128                     # the demo's LONG_CHUNK_ROWS: the padded slab's one-hot blocks
EPS = 1e-6
# The gammas. "reference" (the default): branch b scaled by its own gamma, as the reference does (the demo's tt/ple.py:216-227) and as
# the resident decode does (tt/resident/fn_hc.py:314-315, :328, :334), so the prompt's PLE, the generated tokens' PLE and the conv
# history the prefill hands to the decode agree. "demo" (slab_check's control only): what the demo's prefill computes. Its rows path
# passes each [1, 1, 4, 640] gamma (1 + w per branch, demo ttnn/ple.py:194-210) as the weight of rms_norm_post_all_gather
# (ple.py:1336-1361), which multiplies by the gamma tile's row 0 broadcast down the rows (rmsnorm_post_allgather.cpp:118-133,
# BroadcastDim::Row; its reader fetches the gamma's first tile row, reader_unary_interleaved_ln_rm_gb_post_allgather.cpp:143-161): on
# the token-major [1, rows, 4, 640] rows a tile holds one token's 4 branches, so every branch gets branch 0's gamma.
GAMMA = "reference"
GAMMAS = ("reference", "demo")
STATS = {"calls": 0, "forms": [], "gammas": []}   # for the engine's INFO (--prefill-ple slab): calls so far (warm passes and captures),
                                                  # the slab rows seen, the gammas used


def _weights_of(ple) -> tuple:
    w = ple.weights
    return (w.norm_key, w.norm_query, w.norm_conv, *w.conv_taps)


def _free_own(ttnn, ple, *ts) -> None:
    """Frees tensors made from the module's weights, never one that shares a weight's buffer (a view)."""
    kept = {t.buffer_address() for t in _weights_of(ple)}
    for t in ts:
        if t.buffer_address() not in kept:
            ttnn.deallocate(t)


def branch_major_weights(ttnn, ple, gamma: str = GAMMA) -> dict:
    """The gammas and the conv taps as [1, 4, 1, 640], for a row-broadcast multiply on branch-major rows: the taps per branch (the
    demo multiplies [1, rows, 4, 640] by [1, 1, 4, 640], equal last dims, ple.py:1467-1472); the gammas per `gamma` ("reference": each
    branch its own; "demo": branch 0's row repeated over the 4 branches). Made again in every slab pass and freed at its end
    (`free_weights`), 7 to 10 small programs: a
    tensor kept from one pass to the next would be made after some trace capture, where that trace's own intermediates were, and
    its replays would write over it (the first device run of this pass, queue173: right on the first slab, wrong on every later one)."""
    w = ple.weights

    def scale(t):
        if gamma == "reference":
            return ttnn.reshape(t, (1, B, 1, HL))
        row0 = ttnn.slice(t, (0, 0, 0, 0), (1, 1, 1, HL))
        out = ttnn.repeat(row0, (1, B, 1, 1))
        _free_own(ttnn, ple, row0)
        return out
    bm = {name: scale(getattr(w, name)) for name in ("norm_key", "norm_query", "norm_conv")}
    bm["taps"] = tuple(ttnn.reshape(t, (1, B, 1, HL)) for t in w.conv_taps)
    for t in (bm["norm_key"], bm["norm_query"], bm["norm_conv"], *bm["taps"]):
        t.update_tensor_topology(w.norm_key.tensor_topology())
    return bm


def free_weights(ttnn, ple, bm: dict) -> None:
    _free_own(ttnn, ple, bm["norm_key"], bm["norm_query"], bm["norm_conv"], *bm["taps"])


def _norm(ttnn, ple, x, gamma, rows: int, dtype):
    """Zero-centred RMS norm per (branch, row) over the 4 chips' 640 columns, then gamma [1, 4, 1, 640] fp32; `dtype` out."""
    dram = ttnn.DRAM_MEMORY_CONFIG
    stats = ttnn.rms_norm_pre_all_gather(x, dtype=ttnn.bfloat16, memory_config=dram, compute_kernel_config=ple.compute_config)
    stats = ttnn.reshape(stats, (1, B, rows, 32))
    gathered = ttnn.all_gather(stats, dim=3, cluster_axis=1, memory_config=dram)
    ttnn.deallocate(stats)
    unit = ttnn.rms_norm_post_all_gather(x, gathered, epsilon=EPS, memory_config=dram, compute_kernel_config=ple.compute_config,
                                         dtype=ttnn.float32)
    ttnn.deallocate(gathered)
    out = ttnn.multiply(unit, gamma, dtype=dtype, memory_config=dram)
    ttnn.deallocate(unit)
    return out


def inject_slab(layer, residual_rows, prepared, rows_state):
    """The demo hook's function (tt/patches/p1-slab-ple): residual_rows [1, 4, rows, 640] BF16 TILE -> residual + PLE delta, the same
    shape; rows_state.history ([1, 9, 4, 640] token-major) advanced to the slab's last committed row. The hook frees residual_rows
    (as the demo's path does); prepared stays the caller's. The gammas per GAMMA."""
    return inject_slab_with(layer, residual_rows, prepared, rows_state, GAMMA)


def inject_chunk(layer, residual_rows, prepared, rows_state):
    """The demo hook's function for the PLE layer's 32- and 128-row chunk forms (tt/patches/p1-slab-ple 0002,
    `QWEN38_SLAB_PLE_CHUNK=slab.ple:inject_chunk`): the same one pass, branch-major, with the gammas per GAMMA. It consumes residual_rows
    (as the demo's inject_rows does), returns residual + PLE delta and writes rows_state.normalized (token-major [1, rows, 4, 640], the
    conv input rows); the history stays: the chunk's own commit (the demo's commit_rows_full at 128 rows, commit_rows with the selectors
    at 32, demo ttnn/layer.py forward_chunk_generic) reads it after. Its gate never holds the token-major fp32 tensors the demo's chunk
    gate keeps in L1 (demo ttnn/ple.py:1417-1420: three [1, rows, 4 -> 32, 2560] fp32 tensors, about 1.1 MB a bank at 128 rows)."""
    return inject_chunk_with(layer, residual_rows, prepared, rows_state, GAMMA)


def inject_chunk_with(layer, residual_rows, prepared, rows_state, gamma: str):
    """inject_chunk with the gammas named ("demo": slab_check's control)."""
    import ttnn
    injected, normalized, bm = _one_pass(ttnn, layer, residual_rows, prepared, rows_state, gamma, "inject_chunk")
    rows = int(residual_rows.shape[2])
    token_major = ttnn.permute(normalized, (0, 2, 1, 3), memory_config=ttnn.DRAM_MEMORY_CONFIG)        # [1, rows, 4, 640]
    ttnn.deallocate(normalized)
    ttnn.copy(token_major, rows_state.normalized)
    ttnn.deallocate(token_major)
    ttnn.deallocate(residual_rows)
    free_weights(ttnn, layer.ple, bm)
    _note(rows, gamma)
    return injected


def _note(rows: int, gamma: str) -> None:
    STATS["calls"] += 1
    STATS["forms"] = sorted({*STATS["forms"], rows})
    STATS["gammas"] = sorted({*STATS["gammas"], gamma})


def inject_slab_with(layer, residual_rows, prepared, rows_state, gamma: str):
    """inject_slab with the gammas named ("reference" or "demo": slab_check's control)."""
    import ttnn
    injected, normalized, bm = _one_pass(ttnn, layer, residual_rows, prepared, rows_state, gamma, "inject_slab")
    from models.demos.blackhole.qwen38_flash_next.ttnn.slab_pad import active_pad
    rows = int(residual_rows.shape[2])
    dram = ttnn.DRAM_MEMORY_CONFIG

    def free(*ts):
        for t in ts:
            if t is not None:
                ttnn.deallocate(t)
    # the commit: the 9 normalized rows ending at the last committed row, into the demo's token-major history
    pad = active_pad(rows_state)
    if pad is not None and tail_fold():
        commit_by_select(ttnn, layer, normalized, pad.ple_history_select, rows_state)
    elif pad is None:
        tail = ttnn.slice(normalized, (0, 0, rows - 32, 0), (1, B, rows, HL), memory_config=dram)       # the last tile row
        tail_tm = ttnn.permute(tail, (0, 2, 1, 3), memory_config=dram)                                    # [1, 32, 4, 640]
        free(tail)
        last = ttnn.slice(tail_tm, (0, 32 - HISTORY, 0, 0), (1, 32, B, HL), memory_config=dram)
        free(tail_tm)
        ttnn.copy(last, rows_state.history)
        free(last)
    else:
        kept = None
        for i, pick in enumerate(pad.ple_block_pick):
            block = ttnn.slice(normalized, (0, 0, i * BLOCK, 0), (1, B, (i + 1) * BLOCK, HL), memory_config=dram)
            term = ttnn.multiply(block, pick, memory_config=dram)
            free(block)
            if kept is None:
                kept = term
            else:
                summed = ttnn.add(kept, term, memory_config=dram)
                free(kept, term)
                kept = summed
        kept_tm = ttnn.permute(kept, (0, 2, 1, 3), memory_config=dram)                                  # [1, 128, 4, 640]
        free(kept)
        layer._commit_ple_padded_history(kept_tm, pad, rows_state)                                     # frees kept_tm
    free(normalized)
    free_weights(ttnn, layer.ple, bm)
    _note(rows, gamma)
    return injected


TAIL_ENV = "QWEN38_SLAB_TAIL"     # the tail fold (docs/tt/prefill-tail-fold.md): a padded slab commits any count, so the history
                                  # ends at any row; tt/patches/p1-prefill-tail's ple_history_select picks it


def tail_fold(environ=None) -> bool:
    import os
    return (os.environ if environ is None else environ).get(TAIL_ENV, "").strip() == "fold"


def commit_by_select(ttnn, layer, normalized, select, rows_state) -> None:
    """A padded slab's history under the tail fold: the nine normalized rows ending at row accepted - 1, any accept, by the pad's
    host-written 0/1 select (`ple_history_select` [1, 1, 32, rows]: rows 0..8 pick rows accepted - 9 .. accepted - 1). One matmul per
    branch (HiFi4, fp32 accumulation: one 1.0 per row, so the bf16 rows themselves), the four stacked, rows 0..8 kept and made
    token-major into the demo's history [1, 9, 4, 640]."""
    if select is None:
        raise RuntimeError("the tail fold needs the padded slab's ple_history_select (tt/patches/p1-prefill-tail)")
    dram = ttnn.DRAM_MEMORY_CONFIG
    rows = int(normalized.shape[2])
    picked = []
    for b in range(B):
        branch = ttnn.slice(normalized, (0, b, 0, 0), (1, b + 1, rows, HL), memory_config=dram)
        picked.append(ttnn.matmul(select, branch, memory_config=dram, compute_kernel_config=layer.ple.compute_config))
        ttnn.deallocate(branch)
    stacked = ttnn.concat(picked, dim=1, memory_config=dram)                                            # [1, 4, 32, 640]
    for t in picked:
        ttnn.deallocate(t)
    nine = ttnn.slice(stacked, (0, 0, 0, 0), (1, B, HISTORY, HL), memory_config=dram)
    ttnn.deallocate(stacked)
    history = ttnn.permute(nine, (0, 2, 1, 3), memory_config=dram)                                      # [1, 9, 4, 640]
    ttnn.deallocate(nine)
    ttnn.copy(history, rows_state.history)
    ttnn.deallocate(history)


def _one_pass(ttnn, layer, residual_rows, prepared, rows_state, gamma: str, name: str):
    """The pass up to the injection: returns (residual + delta, the normalized conv input rows [1, 4, rows, 640] BF16 branch-major, the
    branch-major weights to free). residual_rows and rows_state.history are only read."""
    graph = getattr(ttnn, "graph", None)
    if graph is not None and graph.is_graph_capture_active():
        raise RuntimeError(f"slab.ple.{name} under a graph capture: its buffers would not be real")
    if gamma not in GAMMAS:
        raise ValueError(f"slab.ple: gamma {gamma!r} is not one of {GAMMAS}")
    ple = layer.ple
    dram = ttnn.DRAM_MEMORY_CONFIG
    rows = int(residual_rows.shape[2])
    bm = branch_major_weights(ttnn, ple, gamma)

    def free(*ts):
        for t in ts:
            if t is not None:
                ttnn.deallocate(t)

    # the embedding rows: tilize, gather the full 2560, project (the demo's _project_rows, ple.py:1363-1384)
    emb = ttnn.to_layout(prepared.embedding_rows, ttnn.TILE_LAYOUT, memory_config=dram)
    emb.update_tensor_topology(prepared.embedding_rows.tensor_topology())
    full = ttnn.all_gather(emb, dim=3, cluster_axis=1, memory_config=dram)
    free(emb)
    key_flat = ttnn.linear(full, ple.weights.key, memory_config=dram, compute_kernel_config=ple.compute_config)
    value = ttnn.linear(full, ple.weights.value, memory_config=dram, compute_kernel_config=ple.compute_config)
    free(full)
    parts = [ttnn.slice(key_flat, (0, 0, 0, b * HL), (1, 1, rows, (b + 1) * HL), memory_config=dram) for b in range(B)]
    free(key_flat)
    key = ttnn.concat(parts, dim=1, memory_config=dram)                   # [1, 4, rows, 640]
    free(*parts)
    # the gate: per chip the fp32 partial dot product over its 640 columns, the 4 partials summed in chip order
    key_n = _norm(ttnn, ple, key, bm["norm_key"], rows, ttnn.float32)
    free(key)
    query_n = _norm(ttnn, ple, residual_rows, bm["norm_query"], rows, ttnn.float32)
    products = ttnn.multiply(key_n, query_n, memory_config=dram)
    free(key_n, query_n)
    partial = ttnn.sum(products, dim=3, keepdim=True, memory_config=dram, compute_kernel_config=ple.compute_config)
    free(products)
    gathered = ttnn.all_gather(partial, dim=0, cluster_axis=1, memory_config=dram)
    free(partial)
    dot = ttnn.experimental.fast_reduce_nc(gathered, dims=[0], output=None, compute_kernel_config=ple.compute_config, memory_config=dram)
    free(gathered)
    # fast_reduce_nc reports its input's padded shape (fast_reduce_nc_device_operation.cpp:121-127): [1, 4, rows, 32]. Back to the
    # logical [1, 4, rows, 1] over the same tiles (the demo's GR does the same, gr.py:931), so the coefficient's multiply below is a
    # column broadcast: binary_ng has no rule for (rows, 640) against (rows, 32) (binary_ng_device_operation.cpp:217-246).
    dot = ttnn.reshape(dot, (1, B, rows, 1), dot.padded_shape)
    gate = ttnn.multiply(dot, H ** -0.5, memory_config=dram)
    free(dot)
    magnitude = ttnn.abs(gate, memory_config=dram)
    bounded = ttnn.clamp(magnitude, min=1.0e-6, memory_config=dram)
    root = ttnn.sqrt(bounded, memory_config=dram)
    direction = ttnn.sign(gate, memory_config=dram)
    free(magnitude, bounded, gate)
    transformed = ttnn.multiply(root, direction, memory_config=dram)
    free(root, direction)
    coefficient = ttnn.sigmoid(transformed, memory_config=dram)           # [1, 4, rows, 1] fp32
    free(transformed)
    value_b = ttnn.repeat(value, (1, B, 1, 1), memory_config=dram)       # [1, 1, rows, 640] -> [1, 4, rows, 640]
    free(value)
    gated = ttnn.multiply(value_b, coefficient, dtype=ttnn.bfloat16, memory_config=dram)   # COL_B: (rows, 640) by (rows, 1)
    free(value_b, coefficient)
    normalized = _norm(ttnn, ple, gated, bm["norm_conv"], rows, ttnn.bfloat16)
    # the dilated conv over the rows: window = [history | normalized], row-major (row offsets 0, 3, 6, 9 are not tile-aligned)
    hist = ttnn.permute(rows_state.history, (0, 2, 1, 3), memory_config=dram)        # [1, 4, 9, 640]
    hist_rm = ttnn.to_layout(hist, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
    norm_rm = ttnn.to_layout(normalized, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
    free(hist)
    window = ttnn.concat([hist_rm, norm_rm], dim=2, memory_config=dram)  # [1, 4, 9 + rows, 640]
    free(hist_rm, norm_rm)
    conv = None
    for k in range(TAPS):
        piece_rm = ttnn.slice(window, (0, 0, DILATION * k, 0), (1, B, DILATION * k + rows, HL), memory_config=dram)
        piece = ttnn.to_layout(piece_rm, ttnn.TILE_LAYOUT, memory_config=dram)
        free(piece_rm)
        term = ttnn.multiply(piece, bm["taps"][k], memory_config=dram)
        free(piece)
        if conv is None:
            conv = term
        else:
            summed = ttnn.add(conv, term, memory_config=dram)
            free(conv, term)
            conv = summed
    free(window)
    act = ttnn.silu(conv, memory_config=dram)
    free(conv)
    delta = ttnn.add(gated, act, memory_config=dram)
    free(gated, act)
    injected = ttnn.add(residual_rows, delta, memory_config=dram)
    free(delta)
    injected.update_tensor_topology(residual_rows.tensor_topology())
    return injected, normalized, bm
