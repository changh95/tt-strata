"""The slab's QSA block selection by query rows across the chips (P1 RP3b step (a), docs/tt/prefill-rp3b-indexer.md): the demo's
indexer arithmetic, op for op, with the work split by rows instead of by index heads. ttnn ops only (no kernel of ours in step (a)).

The demo (ttnn/qsa.py `_sparse_indices_slab`, now `_sparse_indices_slab_demo` under tt/patches/p1-slab-indexer) gives chip d index head d
for all of a slab's rows, all-gathers the four heads' partial score rows of each 512-row block ([512, blocks] bf16, 8.4 MB a chip at
8192 blocks) and then sums, masks, selects and expands every row on every chip. Here chip c takes the rows of score block c (c mod nb
for a slab of nb = rows / 512 blocks: the 1024- and 512-row slabs repeat their blocks, so every top-k call keeps the demo's [512, blocks]
shape) with all four heads:
  1. all_gather of the index query ([1, 1, rows, 128] a chip -> [1, 4, rows, 128]), then mesh_partition: chip c's [1, 4, 512, 128];
  2. each head's scores with the demo's op and arguments (indexer_score_dsa, Hi 1, the 128^-0.5 gate, chunk_start = the scored blocks):
     `q512` one call of 512 rows a head; `q32` the demo's own 16 calls of 32 rows; `h4` (reported, not bit-equal by design: v2 data)
     one call with the four heads summed inside the op;
  3. the demo's merge program on the four heads' rows laid out as its gathered pages (head h = device h: the same four values in the
     same order, moreh's 16-bit-dest add_tiles, then the mask by the SFPU's NearestEven add), the mask from the demo's slab_block_mask
     on chip c's rows of the complete-block column;
  4. topk_large_indices on [512, blocks]: the demo's call;
  5. `chip` (default): the demo's expansion (shift, repeat_interleave, offsets, sentinel, keep, fill) on chip c's 512 rows, then one
     all_gather of the [512, 2080] index rows; `all`: one all_gather of the [512, 512] block ids, then the demo's expansion on every row.
Every value is the demo's: the same op on the same bytes, so the index rows are the demo's bit for bit (the tap checks it,
tt/slab/indexer_tap.py and slab_check indexer). The ops the demo runs per layer drop from 222 to about 30; the score all-gathers
(4 x 25 MB received a chip a layer) become two gathers of 1.5 and 12.8 MB.

Programs that own device memory: the two all_gathers (global semaphores in L1_SMALL, ttnn/cpp/ttnn/operations/ccl/all_gather/device/
all_gather_unicast_factory.cpp:640-643, ccl_common.cpp:160-163). mesh_partition is a per-device slice (mesh_partition_program_factory.cpp:
13-32, no semaphore in this pin). All are built in the engine's eager warm passes, where the demo calls the hook for every slab form
before its captures; the gate tensors are uploaded there too (a capture refuses them: GateUnderCapture).

ttnn (pinned tree): all_gather (ccl/all_gather/all_gather_nanobind.cpp; dim, cluster_axis, memory_config), mesh_partition
(ccl/mesh_partition/mesh_partition_nanobind.cpp:44), experimental.indexer_score_dsa (experimental/indexer_score/indexer_score_nanobind.cpp:
31-90; weights [B, 1, Sq, Hi], device_operation.cpp:626-632), experimental.topk_large_indices, slice, concat, reshape, bitwise_left_shift,
repeat_interleave, add, bitwise_and, bitwise_or, deallocate, from_torch; the demo's qsa.py helpers (_scored_blocks_of, _indexer_keys_of,
_release_indexer_keys, slab_block_mask) and its fused merge (`attention._slab_score_merge_fused`, fused/qsa_block score_merge_rows).
"""
from __future__ import annotations

PKG = "models.demos.blackhole.qwen38_flash_next"
BLOCK_ROWS = 512                 # demo SLAB_SCORE_BLOCK_ROWS (qsa.py:67): the rows of one top-k call
TILE = 32
HEADS = 4                        # index query heads (demo INDEX_QUERY_HEADS, one a chip: qsa.py:81-82)
HEAD_DIM = 128                   # demo INDEX_HEAD_DIM
CHIPS = 4                        # TP_SIZE
TP_AXIS = 1                      # demo TP_AXIS
TOPK = 512                       # demo BLOCK_TOPK
RATIO = 4                        # demo COMPRESS_RATIO
BUDGET = TOPK * RATIO            # demo TOKEN_BUDGET (2048)
CAP = 2080                       # demo SPARSE_INDEX_CAPACITY
PAGE = 1024                      # demo SCORE_GATHER_PAGE: the merge's 2 KB chunks
SCORES = ("q512", "q32", "h4")   # the score forms; h4 is not the demo's arithmetic (reported by the tap only)
EXPANDS = ("chip", "all")
BIT_EQUAL = ("q512", "q32")      # the forms meant to equal the demo bit for bit
FORM = "q512"                    # what the hook serves: one score call a head (the tap checks it against the demo; q32 is the fallback)
STATS = {"calls": 0, "forms": [], "fallbacks": 0, "form": FORM}
_GATES: dict = {}                # (mesh id, rows, heads) -> (mesh, gate tensor): uploaded once, in an eager warm pass


class GateUnderCapture(RuntimeError):
    """A gate tensor would first be uploaded under a trace capture (the warm passes upload it before any capture)."""


def demo_qsa():
    import importlib
    return importlib.import_module(f"{PKG}.ttnn.qsa")


def parse_form(form: str) -> tuple[str, str]:
    """"q512", "q32", "h4", each optionally ":all" (the expansion after the gather) or ":chip" (the default)."""
    score, _, expand = str(form).partition(":")
    expand = expand or "chip"
    if score not in SCORES or expand not in EXPANDS:
        raise ValueError(f"an indexer form is one of {SCORES}, optionally ':' one of {EXPANDS}; got {form!r}")
    return score, expand


def blocks_of_slab(rows: int) -> int | None:
    """The slab's 512-row score blocks nb (1, 2 or 4: every chip then takes block c mod nb), None for a slab this chain does not take
    (the demo's own selection runs)."""
    nb, rest = divmod(int(rows), BLOCK_ROWS)
    return nb if not rest and nb in (1, 2, CHIPS) else None


def chip_blocks(rows: int) -> list[int]:
    """The score block each chip takes (c mod nb)."""
    nb = blocks_of_slab(rows)
    if nb is None:
        raise ValueError(f"no row split for a {rows}-row slab")
    return [c % nb for c in range(CHIPS)]


def sparse_indices(attention, index_query, state, chunk, constants):
    """The hook (QWEN38_SLAB_INDEXER=slab.indexer:sparse_indices): the slab's [1, 1, rows, 2080] UINT32 index rows in FORM.
    `index_query` stays the caller's."""
    return run(attention, index_query, state, chunk, constants, form=FORM)


def unsupported(attention, rows: int) -> str | None:
    """Why the demo's own selection must run instead (None: this chain takes the slab)."""
    if blocks_of_slab(rows) is None:
        return f"{rows} rows: not 512, 1024 or 2048"
    if getattr(attention, "_slab_score_merge_fused", None) is None:
        return "the demo's fused slab score merge is off (QWEN38_FUSED without qsa_slab_score_merge): its arithmetic is the composite's"
    return None


def run(attention, index_query, state, chunk, constants, form: str = FORM, keep=None):
    """The slab's index rows by query rows across the chips (module docstring). `keep(name, tensor)`, when given, sees the chip's masked
    scores ("masked", [1, 1, 512, blocks] bf16) before they are freed (tt/slab/indexer_tap.py copies them)."""
    import ttnn
    Q = demo_qsa()
    if ttnn.graph.is_graph_capture_active():
        raise RuntimeError("slab.indexer under a graph capture: its gate tensors would not be real")
    score, expand = parse_form(form)
    rows = int(constants.rows)
    if unsupported(attention, rows):
        STATS["fallbacks"] += 1
        return attention._sparse_indices_slab_demo(index_query, state, chunk, constants)
    nb = blocks_of_slab(rows)
    dram = ttnn.DRAM_MEMORY_CONFIG
    blocks = int(Q._scored_blocks_of(attention))
    mesh = attention.mesh_device
    # 1. every head's index query, then chip c's rows (score block c mod nb)
    q_all = ttnn.all_gather(index_query, dim=1, cluster_axis=TP_AXIS, memory_config=dram)          # [1, 4, rows, 128] TILE
    q_rows = chip_rows(ttnn, q_all, nb, dram)                                                    # [1, 4, 512, 128]
    if q_rows is not q_all:
        ttnn.deallocate(q_all)
    col = chip_rows(ttnn, chunk.complete_blocks_col, nb, dram)                                   # [1, 1, 512, 1] UINT32 TILE
    mask = Q.slab_block_mask(col, constants.arange_blocks_row, 0, Q.INDEXER_MASK_VALUE)        # bitwise chunk.block_masks[c mod nb]
    if col is not chunk.complete_blocks_col:
        ttnn.deallocate(col)
    keys = Q._indexer_keys_of(attention, state)
    try:
        if score == "h4":
            masked = masked_scores_h4(ttnn, attention, Q, q_rows, keys, mask, blocks, mesh, dram)
        else:
            masked = masked_scores(ttnn, attention, Q, q_rows, keys, mask, blocks, mesh, dram, score)
    finally:
        Q._release_indexer_keys(keys, state)
        ttnn.deallocate(q_rows)
        ttnn.deallocate(mask)
    if keep is not None:
        keep("masked", masked)
    ids = ttnn.experimental.topk_large_indices(masked, k=TOPK)                                  # [1, 1, 512, 512] UINT32 ROW_MAJOR
    ttnn.deallocate(masked)
    if expand == "chip":
        out = expand_chip(ttnn, ids, chunk, constants, nb, rows, dram)
    else:
        out = expand_all(ttnn, ids, chunk, constants, nb, rows, dram)
    STATS["calls"] += 1
    if rows not in STATS["forms"]:
        STATS["forms"] = sorted({*STATS["forms"], rows})
    return out


def chip_rows(ttnn, t, nb: int, dram):
    """Chip c's rows [512 (c mod nb), + 512) of a replicated tensor whose dim 2 holds the slab's rows (a new tensor), or `t` itself for a
    one-block slab (every chip takes block 0)."""
    if nb == 1:
        return t
    src = t if nb == CHIPS else ttnn.concat([t] * (CHIPS // nb), dim=2, memory_config=dram)
    out = ttnn.mesh_partition(src, dim=2, cluster_axis=TP_AXIS, memory_config=dram)
    if src is not t:
        ttnn.deallocate(src)
    return out


def gate(ttnn, mesh, rows: int, heads: int):
    """The indexer's [1, 1, rows, heads] BF16 TILE gate, every value 128^-0.5 as the demo's own [1, 1, 32, 1] (qsa.py:3298-3304: the same
    torch.full in bfloat16, so the same bits), uploaded once per mesh in an eager warm pass."""
    key = (id(mesh), rows, heads)
    hit = _GATES.get(key)
    if hit is not None and hit[0] is mesh:
        return hit[1]
    if ttnn.is_trace_capture_active(mesh):
        raise GateUnderCapture(f"the [{rows}, {heads}] indexer gate was not uploaded before the captures (the warm passes upload it)")
    import importlib
    import torch
    contracts = importlib.import_module(f"{PKG}.ttnn.contracts")
    t = ttnn.from_torch(torch.full((1, 1, rows, heads), HEAD_DIM ** -0.5, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                        device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=contracts.replicate_tensor_2d_mesh_mapper(mesh))
    _GATES[key] = (mesh, t)
    return t


def release_gates() -> None:
    import ttnn
    for _, t in _GATES.values():
        ttnn.deallocate(t)
    _GATES.clear()


def head_scores(ttnn, attention, Q, q_rows, keys, h: int, blocks: int, mesh, dram, score: str):
    """Head h's [1, 1, 512, blocks] BF16 ROW_MAJOR scores of chip c's rows: the demo's indexer_score_dsa call (Hi 1, its gate value,
    chunk_start_idx, compute config and seq_shard_axes), one call of 512 rows (q512) or the demo's 16 calls of 32 rows (q32), each cut
    to the scored blocks as the demo cuts it."""
    def call(q, g):
        s = ttnn.experimental.indexer_score_dsa(q, keys, g, chunk_start_idx=attention.indexer_chunk_start,
                                                compute_kernel_config=attention.indexer_compute_config, seq_shard_axes=[Q.STAGING_AXIS])
        cut = ttnn.slice(s, (0, 0, 0, 0), (1, 1, int(q.shape[2]), blocks), memory_config=dram)
        ttnn.deallocate(s)
        return cut
    if score == "q512":
        q = ttnn.slice(q_rows, (0, h, 0, 0), (1, h + 1, BLOCK_ROWS, HEAD_DIM), memory_config=dram)
        out = call(q, gate(ttnn, mesh, BLOCK_ROWS, 1))
        ttnn.deallocate(q)
        return out
    tiles = []
    for t0 in range(0, BLOCK_ROWS, TILE):
        q = ttnn.slice(q_rows, (0, h, t0, 0), (1, h + 1, t0 + TILE, HEAD_DIM), memory_config=dram)
        tiles.append(call(q, attention.index_gate))
        ttnn.deallocate(q)
    out = ttnn.concat(tiles, dim=2, memory_config=dram)
    for t in tiles:
        ttnn.deallocate(t)
    return out


def masked_scores(ttnn, attention, Q, q_rows, keys, mask, blocks: int, mesh, dram, score: str):
    """Chip c's masked block scores [1, 1, 512, blocks]: the four heads' rows as the demo's gathered pages (head h at pages
    (h * 512 + r) * chunks + c, as device h's rows land after its all_gather) and the demo's merge program on them."""
    heads = [head_scores(ttnn, attention, Q, q_rows, keys, h, blocks, mesh, dram, score) for h in range(HEADS)]
    stacked = ttnn.concat(heads, dim=2, memory_config=dram)                                     # [1, 1, 4 * 512, blocks]
    for t in heads:
        ttnn.deallocate(t)
    pages = blocks // PAGE
    if blocks % PAGE:
        raise ValueError(f"the merge takes {PAGE}-block pages, got {blocks} blocks")
    paged = ttnn.reshape(stacked, (1, 1, HEADS * BLOCK_ROWS * pages, PAGE))
    masked = attention._slab_score_merge_fused(paged, mask)
    ttnn.deallocate(paged)
    ttnn.deallocate(stacked)
    return masked


def masked_scores_h4(ttnn, attention, Q, q_rows, keys, mask, blocks: int, mesh, dram):
    """h4 (reported only): the four heads in one indexer_score_dsa call (Hi 4: the op sums them in its 16-bit DEST), then the mask by
    ttnn.add as the demo's composite adds it. Not the demo's arithmetic."""
    s = ttnn.experimental.indexer_score_dsa(q_rows, keys, gate(ttnn, mesh, BLOCK_ROWS, HEADS), chunk_start_idx=attention.indexer_chunk_start,
                                            compute_kernel_config=attention.indexer_compute_config, seq_shard_axes=[Q.STAGING_AXIS])
    cut = ttnn.slice(s, (0, 0, 0, 0), (1, 1, BLOCK_ROWS, blocks), memory_config=dram)
    ttnn.deallocate(s)
    masked = ttnn.add(cut, mask, memory_config=dram, fast_and_approximate_mode=False)
    ttnn.deallocate(cut)
    return masked


def expansion(ttnn, ids, offsets, sentinel, keep_bits, fill, dram):
    """The demo's expansion of top-k block ids to token ids (qsa.py `_sparse_indices_slab_demo`'s tail, op for op): the block starts, each
    repeated 4 times plus its offsets, the sentinel columns, the keep window, the tail and sentinel fill. Frees `ids`."""
    starts = ttnn.bitwise_left_shift(ids, 2, memory_config=dram)
    ttnn.deallocate(ids)
    repeated = ttnn.repeat_interleave(starts, repeats=RATIO, dim=3, memory_config=dram)
    ttnn.deallocate(starts)
    expanded = ttnn.add(repeated, offsets, memory_config=dram)
    ttnn.deallocate(repeated)
    template = ttnn.concat([expanded, sentinel], dim=3, memory_config=dram)
    ttnn.deallocate(expanded)
    kept = ttnn.bitwise_and(template, keep_bits, memory_config=dram)
    ttnn.deallocate(template)
    out = ttnn.bitwise_or(kept, fill, memory_config=dram)
    ttnn.deallocate(kept)
    return out


def first_rows(ttnn, t, rows: int, width: int, dram):
    """Rows [0, rows) of a [1, 1, R, width] tensor (a slice: a new tensor), or `t` when it has exactly those rows."""
    if int(t.shape[2]) == rows:
        return t
    return ttnn.slice(t, (0, 0, 0, 0), (1, 1, rows, width), memory_config=dram)


def gather_rows(ttnn, part, nb: int, rows: int, width: int, dram):
    """The slab's rows on every chip from each chip's 512 (block c mod nb): one all_gather (blocks 0..3 in device order; a two-block
    slab gathers [b0, b1, b0, b1] and keeps the first 1024 rows), or the chip's own rows for a one-block slab. Frees `part` when it
    makes a new tensor."""
    if nb == 1:
        return part
    g = ttnn.all_gather(part, dim=2, cluster_axis=TP_AXIS, memory_config=dram)
    ttnn.deallocate(part)
    out = first_rows(ttnn, g, rows, width, dram)
    if out is not g:
        ttnn.deallocate(g)
    return out


def expand_chip(ttnn, ids, chunk, constants, nb: int, rows: int, dram):
    """`chip`: the demo's expansion on chip c's 512 rows (its keep and fill rows by the same block split; the offset and sentinel rows are
    the same template on every row), then the [512, 2080] rows gathered."""
    offsets = first_rows(ttnn, constants.block_offsets_rows, BLOCK_ROWS, BUDGET, dram)
    sentinel = first_rows(ttnn, constants.sentinel_pad_rows, BLOCK_ROWS, CAP - BUDGET, dram)
    keep_bits = chip_rows(ttnn, chunk.row_keep_bits, nb, dram)
    fill = chip_rows(ttnn, chunk.row_fill, nb, dram)
    part = expansion(ttnn, ids, offsets, sentinel, keep_bits, fill, dram)
    for t, own in ((offsets, constants.block_offsets_rows), (sentinel, constants.sentinel_pad_rows), (keep_bits, chunk.row_keep_bits),
                   (fill, chunk.row_fill)):
        if t is not own:
            ttnn.deallocate(t)
    return gather_rows(ttnn, part, nb, rows, CAP, dram)


def expand_all(ttnn, ids, chunk, constants, nb: int, rows: int, dram):
    """`all`: the [512, 512] block ids gathered (the demo's `block_ids` rows), then the demo's expansion on every row with its own
    templates and rows."""
    ids_all = gather_rows(ttnn, ids, nb, rows, TOPK, dram)
    return expansion(ttnn, ids_all, constants.block_offsets_rows, constants.sentinel_pad_rows, chunk.row_keep_bits, chunk.row_fill, dram)
