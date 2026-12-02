# P1 prefill: moe_compute without the 128-token cap (patches on the pinned tt-metal)

Why: at the pin, `moe_compute` takes at most 128 tokens per call, so a 2,048-row prefill slab routes its experts in 16 calls per layer,
and each call streams nearly all of a chip's experts: 605 of the slab's 1,359 ms of device time (`docs/tt/evidence/p1-prefill-profile-2026-12-02.json`).

What: two upstream commits of github.com/tenstorrent/tt-metal, cherry-picked onto the pin `0652853dd15` in this order, unchanged:
1. `f0404f1e30d` [moe_compute] Expert rows path on Blackhole (#59945), main, 2026-11-13. Applies cleanly.
2. `834e1a17acb` moe_compute: packed (token, k) routing on the local output path, no token cap (port of open PR #60469), branch
   `atupe/qwen38-flash-next`, 2026-11-24. One conflict: `models/common/moe/compute_helpers.py` does not exist at the pin and is removed
   (only that commit's unit test imports it).
Neither touches the sources the demo's BF4 cache identity hashes (`ttnn/bf4.py` CONVERTER_SOURCES), so the expert caches stay valid.
The demo needs no change: at start it asks `moe_compute` whether it takes the slab's rows in one call (`ttnn/moe.py` admit_slab_call).

Apply (a separate worktree and build; the pinned build is not touched):

    git -C strata-deps/tt-metal worktree add -b p1-prefill-packed-routing ../tt-metal-p1 0652853dd15
    cd strata-deps/tt-metal-p1 && git am <this dir>/000*.patch
    (submodules from the pinned tree's .git/modules; runtime/sfpi copied from the pinned tree)
    CMAKE_BUILD_PARALLEL_LEVEL=12 nice -n 19 taskset -c 1-7,9-15 ./build_metal.sh --release
