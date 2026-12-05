"""A tap on the gated residual's slab read and write inside the demo's prefill, for tt/tools/slab_check.py gr (P1 RP2a step (a),
docs/tt/prefill-rp2-gr.md). Not a serving path, and no demo patch: `install` wraps the demo's class methods in this process, as
tt/tools/prefill_blocks.py does for its labels, after the engine's environment check and before any trace capture.

For the backbone layers in SLAB_TAP_GR_LAYERS (comma-separated layer indices; `mtp`: the MTP layer, whose one-pass slab rows,
QWEN38_MTP_SLAB_PASS=1, read and write its own GR with the slab's rows) and the SLAB_TAP_ROWS-row slab (2048), both blocks (attn,
mlp), the tap keeps device copies of
    the read:  res_in [1, 4, rows, 640] BF16 (the residual), blk_out [1, 1, rows, 640] (the block input it returns), inj [1, 1, rows, 4]
    the write: blk_in [1, 1, rows, 640] (the block's output it is given), res_out [1, 4, rows, 640] (the residual it returns)
about 26 MB per chip and block at 2048 rows. The prefill stays the demo's: the copies only read its tensors.
- The first call of each (layer, block) (an eager warm pass, before any capture) clones them into DRAM and copies once more, so both
  programs are compiled before the session forbids program-cache misses (as tt/slab/qsa_tap.py).
- Later calls (the other warm passes and the slab traces' captures) record ttnn.copy into those buffers, so every replay refreshes
  them: after a prompt's prefill they hold its last SLAB_TAP_ROWS-row slab's.
- The module itself is kept (its weights: norm_scale, down_inject, up, read back by slab_check for the oracle).
- WARM: callables run once per (layer, block), right after its first write (an eager warm pass, never under a trace capture):
  warm(module, key, entry). slab_check runs our read and write there, so every program of ours is built before the engine's trace
  captures, as in serving (incident 2026-12-05: a program first built after them can own device memory a capture's replays write
  over; here our fp32 statistics' all-gather and its two global semaphores).
The read and write are the demo's class methods (demo ttnn/gr.py:766 read_rows, :1048 write_rows). gr_write's per-instance write_rows
hands a slab back to the class method (ttnn/fused/gr_write/__init__.py:139-147), so the class-level wrap sees every slab write.
`release()` frees the copies once no slab trace will replay any more. ttnn: is_trace_capture_active (ttnn/cpp/ttnn-nanobind/
device.cpp:739-748), clone (ttnn/cpp/ttnn/operations/data_movement/clone/clone_nanobind.cpp:36), copy (copy/copy_nanobind.cpp:49-58).
"""
from __future__ import annotations

import os

PKG = "models.demos.blackhole.qwen38_flash_next"
TAP: dict = {}
INSTALLED: dict = {}
WARM: list = []                 # warm(module, key, entry), once per (layer, block) after its first eager write; cleared by uninstall()
NAMES = {"read": ("res_in", "blk_out", "inj"), "write": ("blk_in", "res_out")}


def wanted(module, rows: int) -> tuple | None:
    """(layer, block) when this call is one the tap keeps: layer the backbone index, or "mtp" for the MTP layer."""
    w = getattr(module, "weights", None)
    if w is None or rows != int(os.environ.get("SLAB_TAP_ROWS", "2048")):
        return None
    layers = {x.strip() for x in os.environ.get("SLAB_TAP_GR_LAYERS", "").split(",") if x.strip()}
    namespace = getattr(w, "namespace", "backbone")
    if namespace == "backbone" and str(int(w.layer_index)) in layers:
        return int(w.layer_index), str(w.block)
    if namespace == "mtp" and "mtp" in layers:
        return "mtp", str(w.block)
    return None


def _keep(ttnn, key, name: str, tensor) -> None:
    entry = TAP.setdefault(key, {})
    if name not in entry:
        entry[name] = ttnn.clone(tensor, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.copy(tensor, entry[name])


def install(import_module, ttnn) -> dict:
    """Wraps Qwen38TTNNGatedResidual.read_rows / write_rows (once). Returns {"installed": [...]}."""
    if INSTALLED:
        return INSTALLED
    cls = import_module(f"{PKG}.ttnn.gr").Qwen38TTNNGatedResidual
    read0, write0 = cls.__dict__["read_rows"], cls.__dict__["write_rows"]

    def capturing() -> bool:
        g = getattr(ttnn, "graph", None)
        return bool(g is not None and g.is_graph_capture_active())          # a NO_DISPATCH graph capture makes no real buffers

    def tracing(t) -> bool:                                                 # a metal trace capture on t's mesh (ttnn/device.py:77)
        return bool(ttnn.is_trace_capture_active(t.device()))

    def read_rows(self, residual_rows, *args, **kwargs):
        key = wanted(self, int(residual_rows.shape[2]))
        if key is not None and not capturing():
            _keep(ttnn, key, "res_in", residual_rows)
        block_rows, state = read0(self, residual_rows, *args, **kwargs)
        if key is not None and not capturing():
            _keep(ttnn, key, "blk_out", block_rows)
            _keep(ttnn, key, "inj", state.injection)
            TAP[key]["module"] = self
            TAP[key]["reads"] = TAP[key].get("reads", 0) + 1
        return block_rows, state

    def write_rows(self, block_rows, state):
        key = wanted(self, int(state.residual.shape[2]))
        if key is not None and not capturing():
            _keep(ttnn, key, "blk_in", block_rows)
        out = write0(self, block_rows, state)
        if key is not None and not capturing():
            _keep(ttnn, key, "res_out", out)
            first = "writes" not in TAP[key]
            TAP[key]["writes"] = TAP[key].get("writes", 0) + 1
            if first and WARM and "module" in TAP[key] and not tracing(out):
                for warm in WARM:
                    warm(self, key, TAP[key])
        return out

    read_rows.__wrapped__, write_rows.__wrapped__ = read0, write0
    cls.read_rows, cls.write_rows = read_rows, write_rows
    INSTALLED.update(cls=cls, read_rows=read0, write_rows=write0, installed=[f"{cls.__name__}.read_rows", f"{cls.__name__}.write_rows"])
    return INSTALLED


def uninstall() -> None:
    if INSTALLED:
        cls = INSTALLED["cls"]
        cls.read_rows, cls.write_rows = INSTALLED["read_rows"], INSTALLED["write_rows"]
        INSTALLED.clear()
    WARM.clear()


def release() -> None:
    """Frees the tap's device copies. Only when no slab trace that copies into them will replay again (the end of slab_check)."""
    import ttnn
    for entry in TAP.values():
        for name in (*NAMES["read"], *NAMES["write"]):
            t = entry.pop(name, None)
            if t is not None:
                ttnn.deallocate(t)
        entry.pop("module", None)
    TAP.clear()
