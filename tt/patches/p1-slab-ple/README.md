# P1 PLE one-pass: the slab PLE hook (demo patch on top of p1-slab-qsa)

Why: the PLE's slab pass (`_inject_ple_slab`, demo `ttnn/layer.py:1319-1363`) runs the 128-row chunk pass 16 times a 2048-row slab
(36-37 ms, 96 all-gathers; the d1s profile), because the rows path's gate keeps token-major `[rows, 4, 2560]` fp32 tensors whose branch
dim pads to a tile (671 MB at 2048 rows, layer.py:1320-1322). tt-strata's one pass (`tt/slab/ple.py`, `docs/tt/prefill-ple-onepass.md`)
keeps every tensor branch-major. This patch only adds the switch that lets an outside function do the slab's PLE. It touches only
`models/demos/blackhole/qwen38_flash_next`.

Base: the worktree `strata-deps/tt-metal-p1` at `46f82951c8a` (after `../p1-slab-qsa/0001`). Apply:

    cd strata-deps/tt-metal-p1 && git am <this dir>/0001-*.patch

Python only: no rebuild. Off by default.

| Patch | What | Switch | Default |
|---|---|---|---|
| 0001 | The PLE layer's slab pass from an external function `fn(layer, residual_rows, prepared, rows_state)` (every slab form, padded or not), called in the warm passes and in the slab traces' captures (it may only enqueue device work); its result is checked (the residual rows' shape, BF16 TILE) and the residual rows are freed as the demo's path frees them. The function leaves `rows_state.history` holding the nine conv input rows ending at the slab's last committed row (a padded slab's through `rows_state.slab_pad` and `_commit_ple_padded_history`). The chunk, verify and decode forms never take it | `QWEN38_SLAB_PLE=module:function` | off (the demo's 128-row passes) |
| 0002 | The PLE layer's 32- and 128-row chunk forms (the prefill's chunks and padded tail) from an external function `fn(layer, residual_rows, prepared, rows_state)`, in place of `ple.inject_rows`: it consumes the residual rows, returns residual + delta (checked: the residual rows' shape, BF16 TILE) and writes rows_state.normalized; the chunk's own history commit follows unchanged. Slabs keep their path | `QWEN38_SLAB_PLE_CHUNK=module:function` | off (the demo's chunk pass) |

Users of the switch:
- The serving drop-in, with its engine switch (`--prefill-ple slab` sets `QWEN38_SLAB_PLE=slab.ple:inject_slab`): with the serving
  change it shares with RP2a-1 (one records round).
- `tt/tools/slab_check.py ple` does not need it: it wraps the demo's method in its own process and calls `slab.ple.inject_slab` on
  copies of the tapped inputs.

0002 applies on the pinned tree as it is now (`git am <this dir>/0002-*.patch`; Python only, independent of p1-slab-moe's 0002). The
engine's `--prefill-ple every` sets it to `slab.ple:inject_chunk` (docs/tt/prefill-ple-onepass.md §5). Its no-device test:
`tests/test_slab_ple_chunk_hook_no_device.py` (6 tests: the switch; both chunk forms take it and then commit as before; without it
inject_rows runs; a slab keeps its path; the returned rows are checked).

No-device test: `tests/test_slab_ple_hook_no_device.py` (6 tests: the switch; the slab pass takes the hook with the layer, residual rows,
prepared rows and rows state, and frees the residual rows unless they are returned; the returned rows' shape, dtype and layout are
checked; without the switch the demo's 16 passes of 128 rows run).
