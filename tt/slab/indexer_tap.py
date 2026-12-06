"""A tap on one QSA layer's slab block selection inside the demo's prefill, for tt/tools/slab_check.py indexer (P1 RP3b step (a),
docs/tt/prefill-rp3b-indexer.md). Not a serving path.

With the demo hook patch (tt/patches/p1-slab-indexer/, demo ttnn/qsa.py `slab_indexer_hook`) and

    QWEN38_SLAB_INDEXER=slab.indexer_tap:sparse_indices   SLAB_TAP_INDEXER_LAYER=L|mtp   [SLAB_TAP_INDEXER_FORMS=q512,q32,...]

every slab's index rows still come from the demo's own selection (`attention._sparse_indices_slab_demo`), so the prefill is the demo's
bit for bit. For layer L's (or the MTP layer's) 2048-, 1024- and 512-row slabs in the scored-block bucket BLOCKS (8192: every slab of
a prompt up to 32K tokens; QWEN38_QSA_BLOCK_BUCKETS serves, demo qsa.py:176-224) the tap also runs tt/slab/indexer.py in each form
(FORMS on the 2048-row slab, SMALL_FORMS on the others) on the same inputs, inside the same warm pass or trace, and keeps device copies:
    every form:  "demo" (the demo's rows), "ours" (each form's rows), "iq" (the head-sharded index query: the oracle's queries);
    2048 rows:   "masked" (q512's masked block scores of the chip's rows: the bf16 values the top-k ranks), and the selection's inputs
                 from the chunk, "col" (complete-block column), "keep", "fill", "pos" (kv_block_start, the slab's position: kern's
                 expansion kernel reads its buffer) and "masks" (the hoisted block masks, if any): the timing and the repeat run on them
                 after the request, when the chunk's own tensors (the forward's) are gone (queue207: kern's expansion read the freed
                 kv_block_start, "Tensor is not allocated").
- The first call of a form (an eager warm pass, before any capture) clones them into DRAM (ttnn.clone) and copies once more (ttnn.copy),
  so both programs are compiled before the session forbids program-cache misses; later calls (the other warm passes, the captures)
  record ttnn.copy into those buffers, so each replay refreshes them: after a request they hold one replay's tensors (the last replay
  of that form: for code-review-32000-r0's 2048-row form the padded last slab, near 30K).
- A form of ours that raises on that first eager call (e.g. h4, the op's head-summed path) is recorded in "errors" and skipped from then
  on; a raise on a later call is not swallowed.
- WARM (on by default; SLAB_TAP_INDEXER_WARM=0 turns it off): at the 2048-row form's first eager call the tap runs, on its own copies,
  every call slab_check will repeat or time after the request (`calls`: the demo's selection, each form of ours, the demo's stages),
  so every program they need, the all_gathers' semaphores included, is built before the engine's trace captures (the trace rule,
  docs/incidents/2026-12-05.md; each call runs in the tapped bucket, `in_bucket`, as the engine's warm passes and replays do).
  slab_check runs them later with program-cache misses forbidden: a program not built here fails there instead of being built after
  the captures.
`release()` frees the copies once no slab trace will replay any more. The layer key is qsa_tap's. ttnn: clone
(ttnn/cpp/ttnn/operations/data_movement/clone/clone_nanobind.cpp:36), copy (copy/copy_nanobind.cpp:49-58), is_trace_capture_active
(ttnn/cpp/ttnn-nanobind/device.cpp:739-748).
"""
from __future__ import annotations

import dataclasses
import os

FULL = 2048
LAYER_ENV = "SLAB_TAP_INDEXER_LAYER"
BLOCKS_ENV = "SLAB_TAP_INDEXER_BLOCKS"
BLOCKS = 8192                                  # the scored-block bucket tapped: every slab of a prompt up to 32K tokens (demo qsa.py:176-224)
FORMS_ENV = "SLAB_TAP_INDEXER_FORMS"
WARM_ENV = "SLAB_TAP_INDEXER_WARM"
FORMS = ("q512", "q32", "q512:all", "h4", "q512:kern")   # the 2048-row slab: the bit-gated forms, the gather-then-expand variant,
                                                         # h4 (v2 data), step (b)'s kernels
SMALL_FORMS = ("q512", "q32", "q512:kern")               # the 1024- and 512-row slabs
CHUNK_INPUTS = ("col", "keep", "fill")         # (chunk field, copy name): the selection's inputs from the chunk
TAP: dict = {}                                 # rows -> entry
LATE: list = []                                # slab forms first met inside a capture (no copies made: a failed contract)
STAGES = ("scores", "gather", "merge", "topk", "expand")    # the demo's selection in stages, timed on one 512-row block (expand: all rows)


def layer_key(attention) -> str:
    return "mtp" if getattr(getattr(attention, "weights", None), "source_kind", "") == "mtp" else str(int(attention.layer_index))


def forms_for(rows: int, environ=os.environ) -> tuple[str, ...]:
    if rows != FULL:
        return SMALL_FORMS
    spec = environ.get(FORMS_ENV, "")
    return tuple(f for f in spec.split(",") if f) if spec else FORMS


def _keep(ttnn, store: dict, name: str, tensor) -> None:
    if name not in store:
        store[name] = ttnn.clone(tensor, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.copy(tensor, store[name])


def sparse_indices(attention, index_query, state, chunk, constants):
    """The hook: the demo's own index rows; for the tapped layer's slabs also ours in each form, with copies (module docstring)."""
    import ttnn
    from slab import indexer as IX
    rows = int(constants.rows)
    demo = attention._sparse_indices_slab_demo(index_query, state, chunk, constants)
    if (ttnn.graph.is_graph_capture_active() or layer_key(attention) != os.environ.get(LAYER_ENV, "")
            or IX.blocks_of_slab(rows) is None or IX.unsupported(attention, rows)
            or int(IX.demo_qsa()._scored_blocks_of(attention)) != int(os.environ.get(BLOCKS_ENV, BLOCKS))):
        return demo
    tracing = bool(ttnn.is_trace_capture_active(index_query.device()))
    if rows not in TAP and tracing:                                     # a form first met inside a capture: no copies (they would be
        LATE.append(rows)                                               # programs and buffers made after the warm passes); reported
        return demo
    entry = TAP.setdefault(rows, {"calls": 0, "ours": {}, "errors": {}, "masks": []})
    first = entry["calls"] == 0
    _keep(ttnn, entry, "demo", demo)
    _keep(ttnn, entry, "iq", index_query)
    for form in forms_for(rows):
        if form in entry["errors"] or (not first and form not in entry["ours"]):
            continue
        keep = None
        if rows == FULL and form == "q512":
            keep = lambda name, t: _keep(ttnn, entry, name, t)          # noqa: E731
        try:
            out = IX.run(attention, index_query, state, chunk, constants, form=form, keep=keep)
        except Exception as e:                                          # noqa: BLE001
            if not first:
                raise
            entry["errors"][form] = f"{type(e).__name__}: {str(e)[:400]}"
            continue
        _keep(ttnn, entry["ours"], form, out)
        ttnn.deallocate(out)
    if rows == FULL:
        for name, t in (("col", chunk.complete_blocks_col), ("keep", chunk.row_keep_bits), ("fill", chunk.row_fill),
                        ("pos", getattr(chunk, "kv_block_start", None))):
            if t is not None:
                _keep(ttnn, entry, name, t)
        masks = tuple(chunk.block_masks or ())
        while len(entry["masks"]) < len(masks):
            entry["masks"].append(ttnn.clone(masks[len(entry["masks"])], memory_config=ttnn.DRAM_MEMORY_CONFIG))
        for src, dst in zip(masks, entry["masks"]):
            ttnn.copy(src, dst)
    entry.update(attention=attention, state=state, constants=constants, chunk=chunk, layer=layer_key(attention),
                 blocks=int(IX.demo_qsa()._scored_blocks_of(attention)))
    entry["calls"] += 1
    if first and rows == FULL and os.environ.get(WARM_ENV, "1") != "0":
        entry["warmed"] = warm(ttnn, entry)
    return demo


def chunk_copy(entry: dict):
    """The tapped chunk with the selection's inputs swapped for the tap's copies (the other fields are not read by the selection; the
    chunk's own tensors are the forward's, freed after the request)."""
    extra = {"kv_block_start": entry["pos"]} if "pos" in entry else {}
    return dataclasses.replace(entry["chunk"], complete_blocks_col=entry["col"], row_keep_bits=entry["keep"], row_fill=entry["fill"],
                               block_masks=tuple(entry["masks"]), **extra)


def in_bucket(attention, blocks: int, fn):
    """fn() with the layer scoring `blocks` blocks, as while the engine warmed, captured and replayed that bucket's slab bodies
    (demo model.py:3031-3058 sets it around them and restores it after: outside, the layer scores every allocated block)."""
    saved = getattr(attention, "_scored_blocks", None)
    attention.set_scored_blocks(blocks)
    try:
        return fn()
    finally:
        attention.set_scored_blocks(saved)


def calls(ttnn, entry: dict) -> tuple[dict, list]:
    """(name -> a callable that enqueues one run on the tap's copies, in the tapped bucket, and returns what it allocated, kept until a
    timing trace is released; the stages' inputs, made here: free them with release_stages). Names: "demo" (the demo's selection),
    "ours:<form>" (each form that ran), "demo:<stage>" (STAGES on one 512-row block; expand on all rows)."""
    from slab import indexer as IX
    a, state, constants, blocks = entry["attention"], entry["state"], entry["constants"], entry["blocks"]
    chunk = chunk_copy(entry)
    out = {"demo": lambda: in_bucket(a, blocks, lambda: a._sparse_indices_slab_demo(entry["iq"], state, chunk, constants))}
    for form in entry["ours"]:
        out[f"ours:{form}"] = lambda form=form: in_bucket(a, blocks, lambda: IX.run(a, entry["iq"], state, chunk, constants, form=form))
    stages, made = in_bucket(a, blocks, lambda: demo_stages(ttnn, a, entry["iq"], state, chunk, constants))
    out.update({f"demo:{k}": (lambda fn=fn: in_bucket(a, blocks, fn)) for k, fn in stages.items()})
    return out, made


def demo_stages(ttnn, attention, iq, state, chunk, constants) -> tuple[dict, list]:
    """The demo's selection (`_sparse_indices_slab_demo`) cut in stages, each the demo's own ops with the demo's arguments, on inputs
    made once here: block 0's 16 score calls with their slices and the concat ("scores"), the all_gather of its score pages ("gather"),
    the fused merge with the block's mask ("merge"), the top-k ("topk"), and the expansion of every row ("expand"). A slab runs the first
    four once per 512-row block."""
    from slab import indexer as IX
    Q = IX.demo_qsa()
    dram = ttnn.DRAM_MEMORY_CONFIG
    rows = int(constants.rows)
    blocks = int(Q._scored_blocks_of(attention))
    keys = Q._indexer_keys_of(attention, state)
    made: list = [] if keys is state.compressed_index_cache else [keys]

    def scores():
        tiles = []
        for ts in range(0, IX.BLOCK_ROWS, IX.TILE):
            qt = ttnn.slice(iq, (0, 0, ts, 0), (1, 1, ts + IX.TILE, IX.HEAD_DIM), memory_config=dram)
            local = ttnn.experimental.indexer_score_dsa(qt, keys, attention.index_gate, chunk_start_idx=attention.indexer_chunk_start,
                                                        compute_kernel_config=attention.indexer_compute_config, seq_shard_axes=[Q.STAGING_AXIS])
            ttnn.deallocate(qt)
            tiles.append(ttnn.slice(local, (0, 0, 0, 0), (1, 1, IX.TILE, blocks), memory_config=dram))
            ttnn.deallocate(local)
        out = ttnn.concat(tiles, dim=2, memory_config=dram)
        for t in tiles:
            ttnn.deallocate(t)
        return out
    score_rows = scores()
    paged = ttnn.reshape(score_rows, (1, 1, IX.BLOCK_ROWS * (blocks // IX.PAGE), IX.PAGE))
    made += [score_rows, paged]

    def gather():
        return ttnn.all_gather(paged, dim=2, cluster_axis=Q.TP_AXIS, memory_config=dram)
    gathered = gather()
    made.append(gathered)
    if chunk.block_masks:
        mask = chunk.block_masks[0]
    else:
        mask = Q.slab_block_mask(chunk.complete_blocks_col, constants.arange_blocks_row, 0, Q.INDEXER_MASK_VALUE)
        made.append(mask)

    def merge():
        return attention._slab_score_merge_fused(gathered, mask)
    masked = merge()
    made.append(masked)

    def topk():
        return ttnn.experimental.topk_large_indices(masked, k=IX.TOPK)
    ids = topk()
    made.append(ids)
    nb = rows // IX.BLOCK_ROWS
    ids_all = ids if nb == 1 else ttnn.concat([ids] * nb, dim=2, memory_config=dram)
    if ids_all is not ids:
        made.append(ids_all)

    def expand():
        own = ttnn.clone(ids_all, memory_config=dram)                     # (the expansion frees its ids)
        return IX.expansion(ttnn, own, constants.block_offsets_rows, constants.sentinel_pad_rows, chunk.row_keep_bits, chunk.row_fill, dram)
    return {"scores": scores, "gather": gather, "merge": merge, "topk": topk, "expand": expand}, made


def warm(ttnn, entry: dict) -> list:
    """Every call of `calls` once, eagerly (module docstring: WARM); returns the names that ran."""
    fns, made = calls(ttnn, entry)
    ran = []
    for name, fn in fns.items():
        out = fn()
        ran.append(name)
        for t in (out if isinstance(out, (list, tuple)) else [out]):
            ttnn.deallocate(t)
    ttnn.synchronize_device(entry["iq"].device())
    release_stages(ttnn, made)
    return ran


def release_stages(ttnn, made) -> None:
    for t in made:
        ttnn.deallocate(t)


def release() -> None:
    """Frees the tap's device copies. Only when no slab trace that copies into them will replay again (the end of slab_check)."""
    import ttnn
    for entry in TAP.values():
        for name in ("demo", "iq", "masked", "col", "keep", "fill", "pos"):
            t = entry.pop(name, None)
            if t is not None:
                ttnn.deallocate(t)
        for t in entry.pop("masks", []):
            ttnn.deallocate(t)
        for t in entry.get("ours", {}).values():
            ttnn.deallocate(t)
        entry["ours"] = {}
        for name in ("attention", "state", "constants", "chunk"):
            entry.pop(name, None)
    TAP.clear()
    LATE.clear()
