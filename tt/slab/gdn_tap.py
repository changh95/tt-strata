"""A tap on the GDN block of the demo's prefill slab, for tt/tools/slab_check.py gdn (P1 RP2b step 1, docs/tt/prefill-rp2b-gdn.md).
Not a serving path, and no demo patch: `install` wraps the demo's Qwen38TTNNGDN methods and the gdn module's `prefill_linear` in this
process, after the engine's environment check and before any trace capture (as tt/slab/gr_tap.py and tt/tools/prefill_blocks.py).

For the backbone GDN layers in SLAB_TAP_GDN_LAYERS (comma-separated layer indices) and the SLAB_TAP_ROWS-row slab (2048), one set of
device copies per form ("full"; "padded": a padded slab, QWEN38_SLAB_PAD, runs its own trace), per chip at 2048 rows:
    forward_rows' entry:      hist_in [1, 1, 32, 2560] BF16 (rows_state.history), rec_in [1, 12, 128, 128] fp32 (state.recurrent),
                              mask [1, 1, T, 1] fp32 (the padded form's slab_pad.mask_fp32)
    the in-projection:        projected [1, 1, T, 4160] BF16 (`_project_rows_linear`'s result, demo ttnn/gdn.py:2484-2528)
    the chunk kernel's entry: q, k [1, 1, T, 512] BF16 (the flat form), v [1, 1, T, 1536] BF16, beta, g [1, 1, T, 12] fp32
                              (`_chunk_rows`, gdn.py:2746-2810, reading the rows state's buffers)
    its result:               o [12, T, 128] fp32 (head-major), fin [1, 12, 128, 128] fp32 (the final state)
    the out-projection:       gated [1, 1, T, 1536] BF16 (`prefill_linear`'s activation in the slab branch, gdn.py:2895-2901)
    forward_rows' result:     out [1, 1, T, 640] BF16 (rows_state.output)
    commit_rows_full's end:   hist_out [1, 1, 32, 2560] BF16, rec_out [1, 12, 128, 128] fp32 (gdn.py:3216-3272)
about 52 MB a chip, layer and form. The prefill stays the demo's: the copies only read its tensors.
- The first call of a (layer, form) (an eager warm pass, before any capture) clones them into DRAM and copies once more, so every copy
  program is compiled before the session forbids program-cache misses. A first call under a trace capture keeps nothing (`late`):
  a clone there would allocate inside the capture.
- Later calls (the other warm passes and the slab traces' captures) record ttnn.copy into those buffers, so every replay of that form
  refreshes them together: after a request they hold that form's last replay.
- `stamp` (a [1, 1, 32, 32] BF16 tile a (layer, form)): every tapped call copies a tile of ones into it; `reset_stamps()` zeroes them
  (eagerly, between requests), so after a request a stamp of 1 says that form's copies are this request's.
- `l1` (once, at the first eager call): the L1 allocator's view at forward_rows' entry (base, lowest allocated block, largest free
  block), the room a program of ours there has for its circular buffers (tt-metal checks a launch's CB region against the lowest
  occupied L1 address, tt_metal/impl/program/program.cpp:2575-2580, :3525-3531).
- WARM: callables run once per (layer, form) at its first eager call, right after commit_rows_full (never under a trace capture):
  warm(gdn, key, entry). slab_check runs the demo's fused gdn_pre_rows / gdn_post_rows and its other programs there, so each is built
  before the engine's trace captures, as in serving (incident 2026-12-05: a program first built after them can own device memory a
  capture's replays write over).
- With SLAB_TAP_GDN_CHUNK32=1, also the 32-row chunk form of the same layers (key (layer, "chunk32"): the prefill's alignment head
  and tail chunks, whose GDN runs the demo's verify-rows wrap, gdn_pre_rows: fused/gdn_rows_wrap.py:184-229): the projection and the
  wrap's head-major log decay g_c [12, 1, 32, 1] fp32 (rows_state.wrap_buffers.g_c) after forward_rows, plus the stamp; WARM32
  callables run once at its first eager forward_rows: warm(gdn, key, entry). slab_check gdn --gdn-chunk32 compares g_c with the chain's
  own ops on the same projection (the fused kernels' softplus switch, tt/patches/p1-gdn-softplus).
`release()` frees the copies once no slab trace will replay any more. ttnn: is_trace_capture_active (ttnn/cpp/ttnn-nanobind/
device.cpp:739-748), clone (ttnn/cpp/ttnn/operations/data_movement/clone/clone_nanobind.cpp:36), copy (copy/copy_nanobind.cpp:49-58),
get_memory_view / get_allocator_base_address (ttnn/ttnn/device.py:232-243).
"""
from __future__ import annotations

import os

PKG = "models.demos.blackhole.qwen38_flash_next"
TAP: dict = {}
INSTALLED: dict = {}
WARM: list = []                 # warm(gdn, key, entry), once per (layer, form) after its first eager commit; cleared by uninstall()
WARM32: list = []               # warm(gdn, key, entry), once per (layer, "chunk32") after its first eager forward_rows
LATE: list = []                 # (layer, form) whose first call came under a trace capture: nothing kept
NAMES = ("hist_in", "rec_in", "mask", "projected", "q", "k", "v", "beta", "g", "o", "fin", "gated", "out", "hist_out", "rec_out", "g_c")
FORWARD_NAMES = ("hist_in", "rec_in", "projected", "q", "k", "v", "beta", "g", "o", "fin", "gated", "out")
COMMIT_NAMES = ("hist_out", "rec_out")
VALUE_WIDTH = 1536              # the gated rows' width a chip (12 value heads x 128): the out-projection's activation
CURRENT: list = [None]          # the (layer, form) of the forward_rows in progress, or None
_TILES: dict = {}               # "one" / "zero": the stamp sources ([1, 1, 32, 32] BF16), made at the first eager tapped call


def layers() -> set:
    return {int(x) for x in os.environ.get("SLAB_TAP_GDN_LAYERS", "").split(",") if x.strip()}


def form_of(gdn_mod, rows_state) -> str:
    return "padded" if gdn_mod.active_pad(rows_state.constants) is not None else "full"


def wanted(gdn, rows_state, gdn_mod) -> tuple | None:
    """(layer, form) when this call is one the tap keeps: a backbone GDN layer of SLAB_TAP_GDN_LAYERS on the SLAB_TAP_ROWS-row slab."""
    w = getattr(gdn, "weights", None)
    constants = getattr(rows_state, "constants", None)
    if w is None or constants is None or int(constants.rows) != int(os.environ.get("SLAB_TAP_ROWS", "2048")):
        return None
    if int(constants.tile_rows) != int(constants.rows) or int(w.layer_index) not in layers():
        return None
    return int(w.layer_index), form_of(gdn_mod, rows_state)


def wanted_chunk32(gdn, rows_state) -> tuple | None:
    """(layer, "chunk32") for the 32-row chunk form of a tapped layer when SLAB_TAP_GDN_CHUNK32=1 and the rows state runs the verify-rows
    wrap (its buffers attached: fused/gdn_rows_wrap.py:103-133)."""
    w = getattr(gdn, "weights", None)
    constants = getattr(rows_state, "constants", None)
    if os.environ.get("SLAB_TAP_GDN_CHUNK32") != "1" or w is None or constants is None:
        return None
    if int(constants.rows) != 32 or int(constants.tile_rows) != 32 or int(w.layer_index) not in layers():
        return None
    return (int(w.layer_index), "chunk32") if getattr(rows_state, "wrap_buffers", None) is not None else None


def l1_view(ttnn, mesh) -> dict:
    """The L1 allocator's view now: its base, the lowest allocated block (block-table address), the largest free block a bank."""
    out: dict = {}
    try:
        out["base"] = int(ttnn.get_allocator_base_address(mesh, ttnn.BufferType.L1))
        mv = ttnn.get_memory_view(mesh, ttnn.BufferType.L1)
        used = sorted((int(b["address"]), int(b["size"])) for b in mv.block_table if b["allocated"] == "yes")
        out.update(lowest_block=used[0][0] if used else None, blocks=used[:12], allocated=int(mv.total_bytes_allocated_per_bank),
                   free=int(mv.total_bytes_free_per_bank), largest_free=int(mv.largest_contiguous_bytes_free_per_bank))
    except Exception as e:                                       # noqa: BLE001  (a report, never a failure)
        out["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return out


def install(import_module, ttnn) -> dict:
    """Wraps Qwen38TTNNGDN.forward_rows, _project_rows_linear, _chunk_rows and commit_rows_full, and the gdn module's prefill_linear
    (once). Returns {"installed": [...], "forward_rows": ..., ...} (the demo's own functions)."""
    if INSTALLED:
        return INSTALLED
    gdn_mod = import_module(f"{PKG}.ttnn.gdn")
    cls = gdn_mod.Qwen38TTNNGDN
    fwd0, proj0 = cls.__dict__["forward_rows"], cls.__dict__["_project_rows_linear"]
    chunk0, commit0 = cls.__dict__["_chunk_rows"], cls.__dict__["commit_rows_full"]
    linear0 = gdn_mod.prefill_linear

    def capturing() -> bool:
        g = getattr(ttnn, "graph", None)
        return bool(g is not None and g.is_graph_capture_active())          # a NO_DISPATCH graph capture makes no real buffers

    def tracing(t) -> bool:                                                 # a metal trace capture on t's mesh (ttnn/device.py:77)
        return bool(ttnn.is_trace_capture_active(t.device()))

    def keep(key, name: str, tensor) -> None:
        entry = TAP[key]
        if name not in entry:
            entry[name] = ttnn.clone(tensor, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.copy(tensor, entry[name])

    def stamp(key, ref) -> None:
        entry = TAP[key]
        if "stamp" not in entry:
            if not _TILES:
                import torch
                for name, value in (("one", 1.0), ("zero", 0.0)):
                    _TILES[name] = ttnn.from_torch(torch.full((1, 1, 32, 32), value, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                                   layout=ttnn.TILE_LAYOUT, device=ref.device(),
                                                   memory_config=ttnn.DRAM_MEMORY_CONFIG)
            entry["stamp"] = ttnn.clone(_TILES["zero"], memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.copy(_TILES["one"], entry["stamp"])

    def forward_rows(self, hidden_rows, state, rows_state, *args, **kwargs):
        key = None if capturing() else (wanted(self, rows_state, gdn_mod) or wanted_chunk32(self, rows_state))
        if key is not None and key not in TAP:
            if tracing(state.recurrent):                                     # first met under a capture: keep nothing
                if key not in LATE:
                    LATE.append(key)
                key = None
            else:
                TAP[key] = {"l1": l1_view(ttnn, self.mesh_device)}
        previous = CURRENT[0]
        CURRENT[0] = key
        try:
            if key is not None and key[1] == "chunk32":
                stamp(key, state.recurrent)
                result = fwd0(self, hidden_rows, state, rows_state, *args, **kwargs)
                keep(key, "g_c", rows_state.wrap_buffers.g_c)
                entry = TAP[key]
                first = "forwards" not in entry
                entry.update(gdn=self, rows_state=rows_state, forwards=entry.get("forwards", 0) + 1)
                if first and WARM32 and not tracing(state.recurrent):
                    for warm in WARM32:
                        warm(self, key, entry)
                return result
            if key is not None:
                keep(key, "hist_in", rows_state.history)
                keep(key, "rec_in", state.recurrent)
                pad = gdn_mod.active_pad(rows_state.constants)
                if pad is not None:
                    keep(key, "mask", pad.mask_fp32)
                stamp(key, state.recurrent)
            result = fwd0(self, hidden_rows, state, rows_state, *args, **kwargs)
            if key is not None:
                keep(key, "out", result.hidden_rows)
                TAP[key]["forwards"] = TAP[key].get("forwards", 0) + 1
            return result
        finally:
            CURRENT[0] = previous

    def _project_rows_linear(self, full_hidden, rows_state):
        projected = proj0(self, full_hidden, rows_state)
        if CURRENT[0] is not None:
            keep(CURRENT[0], "projected", projected)
        return projected

    def _chunk_rows(self, rows_state, *args, **kwargs):
        key = CURRENT[0] if CURRENT[0] is None or CURRENT[0][1] != "chunk32" else None
        if key is not None:
            for name in ("q", "k", "v", "beta", "g"):
                keep(key, name, getattr(rows_state, name))
        output, final_state = chunk0(self, rows_state, *args, **kwargs)
        if key is not None:
            keep(key, "o", output)
            keep(key, "fin", final_state)
        return output, final_state

    def prefill_linear(activation, weight, *args, **kwargs):
        key = CURRENT[0] if CURRENT[0] is None or CURRENT[0][1] != "chunk32" else None
        if key is not None and int(activation.shape[-1]) == VALUE_WIDTH:
            keep(key, "gated", activation)
        return linear0(activation, weight, *args, **kwargs)

    def commit_rows_full(self, state, rows_state, final_state):
        key = None if capturing() else wanted(self, rows_state, gdn_mod)
        if key is not None and key not in TAP:
            key = None                                                       # (its forward_rows kept nothing: late)
        out = commit0(self, state, rows_state, final_state)
        if key is not None:
            keep(key, "hist_out", rows_state.history)
            keep(key, "rec_out", state.recurrent)
            entry = TAP[key]
            first = "commits" not in entry
            entry.update(gdn=self, rows_state=rows_state, commits=entry.get("commits", 0) + 1)
            if first and WARM and not tracing(state.recurrent):
                for warm in WARM:
                    warm(self, key, entry)
        return out

    for f, f0 in ((forward_rows, fwd0), (_project_rows_linear, proj0), (_chunk_rows, chunk0), (commit_rows_full, commit0),
                  (prefill_linear, linear0)):
        f.__wrapped__ = f0
    cls.forward_rows, cls._project_rows_linear = forward_rows, _project_rows_linear
    cls._chunk_rows, cls.commit_rows_full = _chunk_rows, commit_rows_full
    gdn_mod.prefill_linear = prefill_linear
    INSTALLED.update(cls=cls, module=gdn_mod, forward_rows=fwd0, _project_rows_linear=proj0, _chunk_rows=chunk0,
                     commit_rows_full=commit0, prefill_linear=linear0,
                     installed=[f"{cls.__name__}.{n}" for n in ("forward_rows", "_project_rows_linear", "_chunk_rows",
                                                                 "commit_rows_full")] + ["gdn.prefill_linear"])
    return INSTALLED


def reset_stamps(ttnn) -> int:
    """Zeroes every (layer, form)'s stamp (eager copies, between requests); returns how many."""
    n = 0
    for entry in TAP.values():
        if "stamp" in entry:
            ttnn.copy(_TILES["zero"], entry["stamp"])
            n += 1
    return n


def uninstall() -> None:
    if INSTALLED:
        cls, mod = INSTALLED["cls"], INSTALLED["module"]
        for name in ("forward_rows", "_project_rows_linear", "_chunk_rows", "commit_rows_full"):
            setattr(cls, name, INSTALLED[name])
        mod.prefill_linear = INSTALLED["prefill_linear"]
        INSTALLED.clear()
    WARM.clear()
    WARM32.clear()
    CURRENT[0] = None


def release() -> None:
    """Frees the tap's device copies. Only when no slab trace that copies into them will replay again (the end of slab_check)."""
    import ttnn
    for entry in TAP.values():
        for name in (*NAMES, "stamp"):
            t = entry.pop(name, None)
            if t is not None:
                ttnn.deallocate(t)
        entry.pop("gdn", None)
        entry.pop("rows_state", None)
    for name in list(_TILES):
        ttnn.deallocate(_TILES.pop(name))
    TAP.clear()
    LATE.clear()
