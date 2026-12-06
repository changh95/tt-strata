# P1 prefill plan: the measured cost table and the tail fold (demo patch on top of the slab hooks)

Why (docs/tt/prefill-tail-fold.md): the plan weighs its forms by `PREFILL_COSTS_S` (`tools/qwen38_prefill_driver.py:104`), an older
engine's table; and every prompt whose prefilled rows are not a multiple of 32 runs its last rows as a 32-row chunk (about 66 ms,
whatever it carries) because a padded slab commits only 32-aligned counts (`ttnn/slab_pad.py:58-70`). It touches only
`models/demos/blackhole/qwen38_flash_next`.

Base: the worktree `strata-deps/tt-metal-p1` at `405006abed1` (after `../p1-slab-indexer/0002`, `../p1-prefill-levers/0017` and the
GDN hook's 0001; first written on `777d56de66d`, it applies there too). Apply:

    cd strata-deps/tt-metal-p1 && git am <this dir>/0001-*.patch

Python only: no rebuild. Off by default.

| Patch | What | Switch | Default |
|---|---|---|---|
| 0001 | The driver passes `QWEN38_PREFILL_COSTS`'s entries to `prefill_plan` (`plan_costs`). With `QWEN38_SLAB_TAIL=fold` (and `QWEN38_SLAB_PAD=1`) a padded slab may commit any count in [32, rows): the plan's padded slab also takes the last `count % 32` rows and runs last (the plan without one pays the tail chunk); the pad gains two host-written inputs, `ple_history_select` (the nine conv input rows ending at the last committed row) and `open_block_select` (the open block's rows); after a padded replay the driver calls `Qwen38TTNNTextModel.hand_over_open_block`, which copies the open block's kept `[v\|k]` and raw keys of every QSA layer (and of the MTP layer's one-pass slab rows) into the 32-row chunk state the hand-off reads, by exact 0/1 select matmuls; the warm pass runs it once per padded form | `QWEN38_PREFILL_COSTS=rows=seconds,...`, `QWEN38_SLAB_TAIL=fold` | off |

Users: the engine's `--prefill-costs measured` and `--prefill-tail fold` (tt/engine/engine_main.py `apply_prefill_plan_env`; the fold
also needs our PLE, whose padded commit reads `ple_history_select`: tt/slab/ple.py `commit_by_select`). Its no-device test:
`tests/test_prefill_tail_no_device.py` (9 tests: the switches; every count from 1 to 4,199 under both tables, the fold's padded slab last
with the tail and never dearer; the speed prompts' plans; the accept check; the host images for any accept).
