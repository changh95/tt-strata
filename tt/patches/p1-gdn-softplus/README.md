# The demo's fused GDN programs' softplus as the tree's (a records change, opt-in)

Why: the demo's fused GDN programs (`ttnn/fused/gdn_pre_rows` compute_gates.cpp:72-73, `gdn_rows_scan` compute.cpp:255-256, `gdn_step`
compute.cpp:229-230) compute g with `qwen38_softplus_tile`, a local copy of an older softplus polynomial (`ttnn/fused/kernels/
source_softplus.h`), while `ttnn.softplus`, which the slab and 128-row chains run, compiles to the tree's `softplus_tile`
(ckernel_sfpu_softplus.h). They differ by about 1e-4 relative on g (docs/tt/prefill-rp2b-gdn.md §5, measured on 2048-row slabs). In what
we serve, the fused path runs in the demo's 32-row prefill chunks (the verify-rows wrap's gdn_pre_rows: the alignment head chunk, and the
tail unless the tail fold moves it into the padded slab); the resident decode has its own kernels with the tree's softplus. This patch
only adds the switch. It touches only `models/demos/blackhole/qwen38_flash_next`.

Base: the worktree `strata-deps/tt-metal-p1` (checked on `405006abed1`); independent of `../p1-slab-gdn/0001` (other files). Apply:

    cd strata-deps/tt-metal-p1 && git am <this dir>/0001-*.patch

Python and kernel source only: no rebuild (the kernels compile at run time). Off by default.

| Patch | What | Switch | Default |
|---|---|---|---|
| 0001 | `ttnn/fused/program.py` `gdn_softplus_defines()` (the variable 0 / 1); the three builders add its define to their kernels; `qwen38_softplus_tile` calls the tree's `softplus_tile<is_fp32_dest_acc_en>(idst, beta, 1 / beta, threshold)` under `#ifdef QWEN38_GDN_TREE_SOFTPLUS` (the callers already run the tree's `softplus_tile_init`) | `QWEN38_GDN_TREE_SOFTPLUS=1` | off (the local polynomial) |

tt-strata's switch: the engine's `--gdn-softplus tree` sets the variable (refused without this patch in the tree), INFO `gdn_softplus`;
make_run_config's `--gdn-softplus tree`, its records add `-tsp` after `-grar` (required when made, else reported). It moves the bits of
the paths above, so it goes into a records round (Ref A', G7, the records with `--repeat 2`).

No-device test: `tests/test_gdn_tree_softplus_no_device.py` (the switch's values, the define in every builder, the kernels' init before
the call, the header's branch). Not device-checked yet: with the switch, the 32-row chunk's g should equal the chain's ttnn.softplus bit for
bit (slab_check gdn's tap runs the slab, not the 32-row chunk: a 32-row check is the round's first device step).
