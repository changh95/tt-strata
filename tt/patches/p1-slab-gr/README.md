# P1 RP2a-1: the slab gated-residual hook (demo patch on top of p1-slab-qsa)

Why: a slab's gated residual (the hyper-connection read and write, demo `ttnn/gr.py:779-1069`) is 26 ops a read and 3 a write, 60 a
layer: 119 ms of a 2048-row slab (the d1s profile). tt-strata's kernels (`tt/slab/gr.py`, `docs/tt/prefill-rp2-gr.md` §4) do the
same math in 4 programs of their own plus the demo's two all-gathers and two projections. This patch only adds the switch that lets
an outside object do a slab's read and write. It touches only `models/demos/blackhole/qwen38_flash_next`.

Base: the worktree `strata-deps/tt-metal-p1` at `46f82951c8a` (after `../p1-slab-qsa/0001`). It touches other files than
`../p1-slab-ple/0001` (layer.py), so the two apply in either order. Apply:

    cd strata-deps/tt-metal-p1 && git am <this dir>/0001-*.patch

Python only: no rebuild. Off by default.

| Patch | What | Switch | Default |
|---|---|---|---|
| 0001 | `Qwen38TTNNGatedResidual.read_rows` and `write_rows` of the slab forms (`is_slab_rows`: a multiple of 128 in 256..2048) from an external object's `read_rows(module, residual_rows) -> (block rows, state)` and `write_rows(module, block_rows, state) -> residual rows`, called in the warm passes and in the slab traces' captures (they may only enqueue device work). The block rows and the residual rows are checked (shape, through the demo's own `_validate_rows`); the state must keep the residual rows it was given; its injection is the object's own (only its write reads it; the demo's layer frees it after the write, layer.py:1474-1478, :1491). The chunk (32, 128 rows: the MTP layer's GR), verify and decode forms never take it | `QWEN38_SLAB_GR=module:object` | off (the demo's chain) |

Users of the switch:
- The serving drop-in, with its engine switch (`--prefill-gr slab` will set `QWEN38_SLAB_GR=slab.gr:HOOK`): with the serving change
  it shares with the PLE one-pass (one records round).
- `tt/tools/slab_check.py gr --gr-ours` does not need it: it wraps the demo's methods in its own process and calls `slab.gr.read_rows`
  / `write_rows` on copies of the tapped inputs.

No-device test: `tests/test_slab_gr_hook_no_device.py` (7 tests: the switch; the slab forms 512, 1024, 2048 take the hook for the read
and the write, with the module, the residual rows, the block rows and the state; the 32- and 128-row forms keep the demo's chain; the
hook's results are checked: a wrong block shape, a state without the residual rows given, a wrong output shape).
