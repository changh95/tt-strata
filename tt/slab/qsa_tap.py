"""A tap on one QSA layer's slab attention inside the demo's prefill, for tt/tools/slab_check.py qsa (P1 RP3a,
docs/tt/prefill-rp3-qsa.md). Not a serving path.

With the demo hook patch (tt/patches/p1-slab-qsa/, demo ttnn/qsa.py `slab_qsa_hook`) and

    QWEN38_SLAB_QSA=slab.qsa_tap:attention_rows   SLAB_TAP_QSA_LAYER=L|mtp   [SLAB_TAP_ROWS=2048]

every slab's attention still comes from the demo's own path (`attention._sparse_attention_local_rows`: sparse_sdpa), so the prefill
is the demo's bit for bit; for layer L's (or the MTP layer's) SLAB_TAP_ROWS-row slab the tap keeps device copies of the query
([1, 6, rows, 256] BF16 TILE, head-sharded), the sparse indices ([1, 1, rows, 2080] UINT32 row-major, replicated) and the demo's
ungated attention rows ([1, 6, rows, 256] BF16 TILE): about 6.3 + 17.0 + 6.3 MB per device at 2048 rows.
- The first call (an eager warm pass, before any capture) clones them into DRAM (ttnn.clone) and copies once more (ttnn.copy), so both
  programs are compiled before the session forbids program-cache misses.
- Later calls (the other warm passes and the slab traces' captures) record ttnn.copy into those buffers, so every replay refreshes
  them: after a prompt's prefill they hold the last SLAB_TAP_ROWS-row slab's.
- The query is copied before the demo's path releases it.
The tap also keeps the layer's QSA state object: its packed_kv_cache ([V | K] rows, 1 KB a token) is read after the request
(slab_check reads rows [0, P + rows) only). `release()` frees the copies once no slab trace will replay any more.
The layer is the module's own: `attention.layer_index` for the backbone (3, 7, .., 47), "mtp" for the MTP layer's QSA (its weights'
source_kind, demo ttnn/builder.py:1426-1432). ttnn: clone (ttnn/cpp/ttnn/operations/data_movement/clone/clone_nanobind.cpp:36), copy
(copy/copy_nanobind.cpp:49-58).
"""
from __future__ import annotations

import os

TAP: dict = {}


def layer_key(attention) -> str:
    return "mtp" if getattr(getattr(attention, "weights", None), "source_kind", "") == "mtp" else str(int(attention.layer_index))


def attention_rows(attention, query, sparse_indices, state, constants):
    import ttnn
    rows = int(constants.rows)
    tap = (rows == int(os.environ.get("SLAB_TAP_ROWS", "2048")) and layer_key(attention) == os.environ.get("SLAB_TAP_QSA_LAYER", "")
           and not ttnn.graph.is_graph_capture_active())        # (a NO_DISPATCH graph capture makes no real buffers: nothing to keep)
    if tap:
        if "query" not in TAP:
            TAP.update(layer=layer_key(attention), rows=rows, calls=0, caches=set())
            TAP["query"] = ttnn.clone(query, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            TAP["indices"] = ttnn.clone(sparse_indices, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.copy(query, TAP["query"])
        ttnn.copy(sparse_indices, TAP["indices"])
    out = attention._sparse_attention_local_rows(query, sparse_indices, state, constants)      # the demo's own rows (releases query)
    if tap:
        if "out" not in TAP:
            TAP["out"] = ttnn.clone(out, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.copy(out, TAP["out"])
        TAP.update(state=state, attention=attention, constants=constants)      # (slab_check times the demo's own rows with them)
        TAP["caches"].add(int(state.packed_kv_cache.buffer_address()))
        TAP["calls"] += 1
    return out


def release() -> None:
    """Frees the tap's device copies. Only when no slab trace that copies into them will replay again (the end of slab_check)."""
    import ttnn
    for name in ("query", "indices", "out"):
        t = TAP.pop(name, None)
        if t is not None:
            ttnn.deallocate(t)
    for name in ("state", "attention", "constants"):
        TAP.pop(name, None)
