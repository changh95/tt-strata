"""A tap on one layer's slab MoE inside the demo's prefill, for tt/tools/slab_check.py moe (P1 RP1). Not a serving path.

With the demo hook patch (tt/patches/p1-slab-moe/, demo ttnn/moe.py `slab_moe_hook`) and

    QWEN38_SLAB_MOE=slab.moe_tap:routed_partial   SLAB_TAP_LAYER=L[,L2,...]   [SLAB_TAP_ROWS=2048]

every slab's routed partial still comes from the demo's own stream (`_routed_partial_stream`: one moe_compute call and the slab's
weighted reduce, or the 128-row blocks), so the prefill is the demo's, bit for bit;
and for layer L's `SLAB_TAP_ROWS`-row slab the tap keeps device copies of the MoE's inputs and the demo's partial:
- the first call (the chat session's eager warm pass of the slab form, before any capture) clones them into DRAM (ttnn.clone) and copies once
  more (ttnn.copy), so both programs are compiled before the session's miss guard;
- later calls (the slab trace's capture) record ttnn.copy into those buffers, so every replay of the slab trace refreshes them: after a
  prompt's prefill they hold the last 2048-row slab's x, routing and demo partial.
The layer is the call order: within a forward the slab form's MoE instances are first called in layer order (0..47, then the MTP layer's
if its slab pass runs one). slab_check checks the identification against the layer's packed tensors from the demo's
BF4 owner. Several layers (slab_check moe-cs): TAP holds the first listed layer's, TAPS every listed layer's by index (TAPS[first] is TAP). ttnn: clone (ttnn/cpp/ttnn/operations/data_movement/clone/clone_nanobind.cpp:36), copy (copy/copy_nanobind.cpp:49-58).
"""
from __future__ import annotations

import os

TAP: dict = {}
TAPS: dict = {}
_ORDER: dict[int, int] = {}


def routed_partial(moe, full_hidden, routing, packed_w0_w1, packed_w2):
    import ttnn
    out = moe._routed_partial_stream(full_hidden, routing, packed_w0_w1, packed_w2)
    rows = int(full_hidden.shape[2])
    if rows != int(os.environ.get("SLAB_TAP_ROWS", "2048")) or ttnn.graph.is_graph_capture_active():
        return out                                   # (a NO_DISPATCH graph capture makes no real buffers: nothing to keep)
    index = _ORDER.setdefault(id(moe), len(_ORDER))
    TAP["instances"] = len(_ORDER)
    layers = [int(v) for v in os.environ.get("SLAB_TAP_LAYER", "-1").split(",") if v.strip()]
    if index not in layers:
        return out
    TAPS[layers[0]] = TAP
    tap = TAPS.setdefault(index, {})
    pairs = (("x", full_hidden), ("scores", routing.scores), ("indices", routing.indices), ("demo", out))
    if "x" not in tap:
        tap.update(moe=moe, w01=packed_w0_w1, w2=packed_w2, layer=index, calls=0)
        for name, src in pairs:
            tap[name] = ttnn.clone(src, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    for name, src in pairs:
        ttnn.copy(src, tap[name])
    tap["calls"] += 1
    return out
