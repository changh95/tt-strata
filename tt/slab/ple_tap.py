"""A tap on the PLE layer's slab pass inside the demo's prefill, for tt/tools/slab_check.py ple (P1 PLE one-pass,
docs/tt/prefill-ple-onepass.md). Not a serving path, and no demo patch: `install` wraps the demo's
`Qwen38TTNNDecoderLayer._inject_ple_slab` (demo ttnn/layer.py:1319) in this process, after the engine's environment check and before
any trace capture (as tt/tools/prefill_blocks.py installs its labels).

For the SLAB_TAP_ROWS-row slab (2048) the tap keeps device copies, one set per form ("full", "padded": a padded slab, QWEN38_SLAB_PAD,
runs its own trace):
    before the pass: res_in [1, 4, rows, 640] BF16 TILE (the residual rows, which the pass frees), emb [1, 1, rows, 640] BF16
                     ROW_MAJOR (the prepared n-gram rows), hist_in [1, 9, 4, 640] (rows_state.history, token-major)
    after the pass:  res_out [1, 4, rows, 640] (residual + delta), hist_out (the history it advanced)
about 24 MB a chip a form. The prefill stays the demo's: the copies only read its tensors.
- The first call of a form (an eager warm pass, before any capture) clones them into DRAM and copies once more, so both programs are
  compiled before the session forbids program-cache misses (as tt/slab/qsa_tap.py).
- Later calls (the other warm passes and the slab traces' captures) record ttnn.copy into those buffers, so every replay of that form
  refreshes them together: after a request they hold one replay's tensors, consistent with each other (the last replay of that form).
- The layer and rows_state are kept (the device weights for the oracle; the padded form's slab_pad with its accepted rows).
- WARM: callables run once per form at that first eager call (never under a trace capture), right after the demo's pass, its slab
  pad still engaged for the padded form: warm(layer, form, entry). slab_check runs our one pass there, so every program of ours is
  built before the engine's trace captures, as in serving (the demo's warm passes, tools/qwen38_chat_session.py:3035-3046, come before
  its captures, :3193 on). A program built later can own device memory that lies in a capture's freed intermediates: the tiled
  reshape keeps its page-mapping table in DRAM with the cached program (ttnn reshape_tiled_program_factory.hpp:14-17, .cpp:300-320);
  the slab replays write over it, and the next call of that program reads a corrupt table (queue176: a hang on the far slab).
`release()` frees the copies once no slab trace will replay any more. ttnn: is_trace_capture_active (ttnn/cpp/ttnn-nanobind/
device.cpp:739-748), clone (ttnn/cpp/ttnn/operations/data_movement/clone/clone_nanobind.cpp:36), copy (copy/copy_nanobind.cpp:49-58).
"""
from __future__ import annotations

import os

PKG = "models.demos.blackhole.qwen38_flash_next"
TAP: dict = {}
INSTALLED: dict = {}
WARM: list = []                 # warm(layer, form, entry), once per form at its first (eager) call; cleared by uninstall()
NAMES = ("res_in", "emb", "hist_in", "res_out", "hist_out")


def _keep(ttnn, form: str, name: str, tensor) -> None:
    entry = TAP.setdefault(form, {})
    if name not in entry:
        entry[name] = ttnn.clone(tensor, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.copy(tensor, entry[name])


def install(import_module, ttnn) -> dict:
    """Wraps Qwen38TTNNDecoderLayer._inject_ple_slab (once). Returns {"installed": [...], "inject": the demo's own function}."""
    if INSTALLED:
        return INSTALLED
    layer_mod = import_module(f"{PKG}.ttnn.layer")
    cls = layer_mod.Qwen38TTNNDecoderLayer
    inject0 = cls.__dict__["_inject_ple_slab"]
    active_pad = layer_mod.active_pad

    def capturing() -> bool:
        g = getattr(ttnn, "graph", None)
        return bool(g is not None and g.is_graph_capture_active())          # a NO_DISPATCH graph capture makes no real buffers

    def tracing(t) -> bool:                                                 # a metal trace capture on t's mesh (ttnn/device.py:77)
        return bool(ttnn.is_trace_capture_active(t.device()))

    def _inject_ple_slab(self, residual_rows, prepared, rows_state):
        rows = int(residual_rows.shape[2])
        tap = rows == int(os.environ.get("SLAB_TAP_ROWS", "2048")) and not capturing()
        form = "padded" if active_pad(rows_state) is not None else "full"
        if tap:
            _keep(ttnn, form, "res_in", residual_rows)
            _keep(ttnn, form, "emb", prepared.embedding_rows)
            _keep(ttnn, form, "hist_in", rows_state.history)
        out = inject0(self, residual_rows, prepared, rows_state)
        if tap:
            _keep(ttnn, form, "res_out", out)
            _keep(ttnn, form, "hist_out", rows_state.history)
            first = "calls" not in TAP[form]
            TAP[form].update(layer=self, rows_state=rows_state, calls=TAP[form].get("calls", 0) + 1)
            if first and WARM and not tracing(out):
                for warm in WARM:
                    warm(self, form, TAP[form])
        return out

    _inject_ple_slab.__wrapped__ = inject0
    cls._inject_ple_slab = _inject_ple_slab
    INSTALLED.update(cls=cls, inject=inject0, installed=[f"{cls.__name__}._inject_ple_slab"])
    return INSTALLED


def uninstall() -> None:
    if INSTALLED:
        INSTALLED["cls"]._inject_ple_slab = INSTALLED["inject"]
        INSTALLED.clear()
    WARM.clear()


def release() -> None:
    """Frees the tap's device copies. Only when no slab trace that copies into them will replay again (the end of slab_check)."""
    import ttnn
    for entry in TAP.values():
        for name in NAMES:
            t = entry.pop(name, None)
            if t is not None:
                ttnn.deallocate(t)
        entry.pop("layer", None)
        entry.pop("rows_state", None)
    TAP.clear()
