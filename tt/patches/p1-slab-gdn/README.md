# P1 RP2b: the slab GDN hook (demo patch on top of p1-slab-indexer)

Why: a slab's GDN layer runs about 58 ops between its in-projection and its out-projection (the conv window by row-major slices,
concats and tilizes, the conv, the gates, the head fold, the commit's history): about 1.45 ms of its 2.55 ms, about 52 ms of a 2048-row
slab (queue202's profile; docs/tt/prefill-rp2b-gdn.md §1). tt-strata's programs (`tt/slab/gdn.py`, `tt/slab/kernels/gdn_*`) compute the
same tensors bit for bit in 3 programs around the demo's own chunk kernel. This patch only adds the switch that lets an outside object
run a slab's GDN body and land its next history. It touches only `models/demos/blackhole/qwen38_flash_next`.

Base: the worktree `strata-deps/tt-metal-p1` at `78341d11707` (after `../p1-slab-indexer/0002`); `ttnn/gdn.py` is unchanged since
`d98dbd5621d`, so it applies on any of the slab patches' bases. Apply:

    cd strata-deps/tt-metal-p1 && git am <this dir>/0001-*.patch

Python only: no rebuild. Off by default.

| Patch | What | Switch | Default |
|---|---|---|---|
| 0001 | `Qwen38TTNNGDN.forward_rows` of a slab rows state (`is_slab_rows`, not `full_tile`) hands the gathered hidden rows to the object's `rows_body(gdn, full_hidden, rows_state, state) -> (rows_state.output, final state)`, checked (the output is `rows_state.output`; the final state fp32 [1, 12, 128, 128]); `commit_rows_full` of a slab rows state lands the next FIR history through its `commit_history(gdn, rows_state)` in place of the slab and padded-slab history branches, and still copies the final state itself. Called in the warm passes and while the slab traces are captured (they may only enqueue device work). The 32- and 128-row forms, verify and decode never take it | `QWEN38_SLAB_GDN=module:object` | off (the demo's chain) |

Users of the switch:
- The serving drop-in, with its engine switch (`--prefill-gdn slab` sets `QWEN38_SLAB_GDN=slab.gdn:HOOK`).
- `tt/tools/slab_check.py gdn` does not need it: it wraps the demo's methods in its own process and runs `slab.gdn`'s programs on
  copies of the tapped tensors.

No-device test: `tests/test_slab_gdn_hook_no_device.py` (8 tests: the switch; the slab forms 512, 1024, 2048 take the hook for the body
and the commit's history, the final state's copy stays the demo's; the 32- and 128-row forms keep the demo's chain; the hook's results
are checked: an output that is not `rows_state.output`, a wrong final-state shape, a non-fp32 final state). Run on a copied overlay of
the demo package with the pinned tree's ttnn: the new tests pass and the demo's 1,548 other no-device tests are unchanged (10 that fail
on the overlay fail the same way without the patch: they read files outside the copied package).
