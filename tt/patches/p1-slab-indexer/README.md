# P1 RP3b: the slab block-selection hook and its compact form (demo patches on top of p1-slab-ple 0002)

Why: the prefill redesign's RP3b (`docs/tt/prefill-rp3b-indexer.md`) replaces a slab's QSA block selection (the demo gives each chip one
index head over every row and all-gathers the heads' partial score rows, 25 MB a chip per 512-row block at 8192 blocks) by tt-strata's
selection by query rows across the chips (`tt/slab/indexer.py`, the demo's index rows bit for bit). 0002 lets that selection reach
tt-strata's QSA kernel as block ids, without the expansion to token ids (qsa.slab option 1, `docs/tt/prefill-rp3-qsa.md` §8). These
patches only add the switches. They touch only `models/demos/blackhole/qwen38_flash_next`.

Base: the worktree `strata-deps/tt-metal-p1` at `d98dbd5621d` (after `../p1-slab-ple/0002`). Apply in order:

    cd strata-deps/tt-metal-p1 && git am <this dir>/0001-*.patch <this dir>/0002-*.patch <this dir>/0003-*.patch

The worktree took 0003 later, on top of `405006abed1` (after `../p1-slab-gdn/0001`). It touches only one test file, which nothing after
0002 changes, so it applies at either place.

Python only: no rebuild. Off by default.

| Patch | What | Switch | Default |
|---|---|---|---|
| 0001 | A slab's selection (`_sparse_indices_slab`: the scores, their merge over TP, the causal block mask, the top-k and the expansion) from an external function `fn(attention, index_query, state, chunk, constants)`, every slab form, in the warm passes and the slab traces' captures (it may only enqueue device work); its `[1, 1, rows, 2080]` UINT32 ROW_MAJOR token ids are checked and stamped replicated. The demo's own selection moves unchanged into `_sparse_indices_slab_demo`, which the function may call. The chunk, verify and lane forms never take it | `QWEN38_SLAB_INDEXER=module:function` | off (the demo's selection) |
| 0002 | The compact form: the function may return a `SlabSparseBlocks` (the top-k block ids `[1, 1, >= rows, 512]` UINT32 ROW_MAJOR, the slab's own `chunk.kv_block_start`, the rows) instead of the token ids. The wrapper checks it (a `QWEN38_SLAB_QSA` function set, the rows, the ids' shape, dtype and layout, the kv_block_start; the replicated placement stamped and validated); `_sparse_value_attention_rows` passes it to the `QWEN38_SLAB_QSA` function unchanged and refuses it on every path that would give it to the demo's own attention; `forward_chunk_generic` releases its ids after the attention, as it releases the token ids | a function returning it | off |
| 0003 | Test only: `tests/test_ttnn_prefill_slab_no_device.py`'s `test_qsa_slab_selection_never_frees_its_block_ids_before_use` calls `_sparse_indices_slab` on a SimpleNamespace owner; since 0001 that method runs the demo's selection through `_sparse_indices_slab_demo`, which the fake lacked (AttributeError in all 6 parametrizations, prefill2 on 777d56de66d). The fake binds it, as it binds `_slab_score_merge`, and the test unsets QWEN38_SLAB_INDEXER. Independent of 0002 | none | |

Users of the switches:
- `--prefill-indexer slab` sets `QWEN38_SLAB_INDEXER=slab.indexer:sparse_indices` (the token ids; 0001 only).
- `--prefill-indexer blocks` sets `slab.indexer:sparse_blocks`: the compact form wherever the demo's QSA hook is tt-strata's
  `slab.qsa:attention_rows` (which reads block ids), the token ids elsewhere; the engine refuses it without `--prefill-qsa slab` or
  without 0002 in the tree.
- `tt/tools/slab_check.py indexer` sets the tap (`slab.indexer_tap:sparse_indices`; the demo's token ids, ours beside them).

No-device test: `tests/test_slab_indexer_hook_no_device.py` (0001: the switch; every slab form takes the hook with the caller's
arguments, its rows checked and stamped; without it the demo's selection runs; the function may return the demo's own rows; a wrong
result is refused. 0002: the compact form checked and passed on (including ids gathered for more rows than the slab's); a wrong one
refused (no QSA function, the rows, the shape, the dtype, the layout, another kv_block_start); it reaches the QSA function unchanged and
nothing else (the verify form and the demo's attention refuse it); forward_chunk_generic releases the compact ids, and the token ids, once,
after the attention and before the output projection, never the chunk's kv_block_start).

The demo's whole no-device suite (`tests/*_no_device.py`) on a copied package: at `d98dbd5621d` (before 0001) and with 0001 + 0002 + 0003 the
same tests pass, and at `405006abed1` + 0003 every test passes (1,557 passed, 105 skipped) but one. That one fails at all three points
and predates these patches: `test_embedding_device_token_no_device.py::test_embedding_output_shape_rule_matches_the_cpp_wrapper`.
