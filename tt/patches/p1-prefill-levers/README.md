# P1 prefill levers (demo patches on top of p1-packed-routing)

Why: at 32K the demo prefill on T2 ran at about 1,360 tok/s, against the stop line of 5,692 tok/s (`docs/tt/speed-bar.md`).
These patches are the demo-level (Python and two small dataflow kernels) levers measured in
`docs/tt/evidence/p1-prefill-levers-2026-12-03.json`. They touch only `models/demos/blackhole/qwen38_flash_next`.

Base: the worktree `strata-deps/tt-metal-p1` (branch `p1-prefill-packed-routing`) after `../p1-packed-routing/000*.patch`
(commit `785eae1704c`). Apply in order:

    cd strata-deps/tt-metal-p1 && git am <this dir>/000*.patch

No rebuild is needed for 0001-0006 and 0008-0009 (Python only). 0007 adds two dataflow kernels that the JIT compiles at first use.

| Patch | What | Switch | Default |
|---|---|---|---|
| 0001 | Several slab forms in one server (`--prefill-slab 2048,1024,512`): the tail of a prompt runs in the smallest form that fits | engine `--prefill-slab` | one form (2048) |
| 0002 | (c1) GDN q/k in `chunk_gated_delta_rule`'s flat form | `QWEN38_GDN_SLAB_QK=heads` reverts | on |
| 0003 | Fix: the slab-form check no longer rebinds the generic text-model state | - | - |
| 0004 | Tests: the served multi-form schedules end to end on the fakes | - | - |
| 0005 | Timing: the hand-off's drain apart (`prefill_handoff_wait_ms`) | - | - |
| 0006 | (e1) Padded slab: a short tail runs in a padded form instead of a separate small one | `QWEN38_SLAB_PAD=1` | off |
| 0007 | (c2) QSA slab score all-reduce as an all-gather and one fused merge (bitwise same) | `QWEN38_FUSED=qsa_slab_score_merge` | off |
| 0008 | (b) The MTP layer's slab rows in one pass | `QWEN38_MTP_SLAB_PASS=1` | off |
| 0009 | (e2) The seed and the hand-off as traces | `QWEN38_PREFILL_HANDOFF_TRACE=1` | off |

Device tests: 0007 first runs `QWEN38_FUSED_DEVICE_TEST=1 tests/test_qsa_block_device.py::test_slab_score_merge_against_all_reduce`
(passed on T2, 2026-12-03). The no-device tests added by each patch run with the demo's `run_demo_tests.sh`.

Quality: Ref A' (`tt/ref/ref_a.py --pack`) argmax agreement on the served streams did not drop with 0002 or 0006
(`docs/tt/evidence/p1-prefill-levers-2026-12-03.json`).
