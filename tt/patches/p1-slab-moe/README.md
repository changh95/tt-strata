# P1 RP1: the slab MoE hook (demo patch on top of p1-prefill-levers)

Why: the prefill redesign's RP1 (`docs/tt/prefill-redesign-plan.md`, `docs/tt/prefill-rp1-slab-moe.md`) replaces a slab's routed experts
(the demo's stream: at the serving config one `moe_compute` call per layer and the slab's weighted reduce; at context 0 `moe_compute` 158 ms
and the combine 131 ms of an 833 ms slab, RP0 D1) by tt-strata's slab MoE (`tt/slab/moe.py`, kernels `tt/slab/kernels/`), which reads each
expert once per slab. This patch only adds the switch that lets an outside function produce that partial. It touches only
`models/demos/blackhole/qwen38_flash_next`.

Base: the worktree `strata-deps/tt-metal-p1` after `../p1-prefill-levers/00*.patch` (HEAD `042133faa17`). Apply:

    cd strata-deps/tt-metal-p1 && git am <this dir>/0001-*.patch

0002 goes on top of the pinned tree as it is now (HEAD `d59f047c016`: 0001 and the QSA, PLE and GR hooks applied):

    cd strata-deps/tt-metal-p1 && git am <this dir>/0002-*.patch

Python only: no rebuild. Off by default.

| Patch | What | Switch | Default |
|---|---|---|---|
| 0001 | Every slab form's routed partial (one call or 128-row blocks) from an external function `fn(moe, full_hidden, routing, packed_w0_w1, packed_w2)`, called in the warm pass and in the slab trace's capture (it may only enqueue device work); the result must be `[1, 1, rows, 2560]` BF16 TILE and is marked as the stream marks its own. The demo's stream moves unchanged into `_routed_partial_stream`, which the function may call | `QWEN38_SLAB_MOE=module:function` | off (the demo's stream) |
| 0002 | The 32- and 128-row forms too (the chunked prefill's chunks and padded tail, the MTP layer's 32 / 128-row twins): the same function, contract and marking. Such a 32-row form runs the composed post (moe_post off, so the routing stays in DRAM and the moe_dense composite is off: the function returns a partial, not moe_compute's combine). Forms below 32 rows (decode, the verifier, lanes) keep moe_compute. A form built with the switch fails if the function is unset at its call. `admit_slab_call` stays: it runs moe_compute under NO_DISPATCH, so it only validates the shapes and never reads the weights | `QWEN38_SLAB_MOE_CHUNKS=1` (needs `QWEN38_SLAB_MOE`) | off |

Users of the switch:
- `tt/tools/slab_check.py moe` sets `QWEN38_SLAB_MOE=slab.moe_tap:routed_partial`: the demo's own stream still runs; the tap copies one
  layer's inputs and partial for the check (`tt/slab/moe_tap.py`).
- The serving drop-in is `slab.moe:routed_partial` (tt/slab/moe.py): the dispatch on the device, then the three phases, all enqueued,
  so it runs inside the slab trace (docs/tt/prefill-rp1-slab-moe.md §10, §18). The engine's `--prefill-moe slab` sets it
  (tt/engine/engine_main.py; `tt/serve/make_run_config.py --prefill-moe slab`); default off.

- With the column-split expert layout (`docs/tt/moe-balance-plan.md`) no form may run moe_compute. The engine's `--prefill-moe slab`
  with that layout sets `QWEN38_SLAB_MOE=slab.moe:routed_partial_cs` and `QWEN38_SLAB_MOE_CHUNKS=1` (0002). routed_partial_cs takes
  any multiple of 32 rows up to 2,048 (docs/tt/prefill-rp1-slab-moe.md §20.5).

No-device tests: `tests/test_slab_moe_hook_no_device.py` (5 tests: the switch; both slab forms take it, a long chunk does not; the
function can call the demo's stream; the contract on the returned partial and the marking) and, with 0002,
`tests/test_slab_moe_chunks_no_device.py` (5 tests: the chunk switch and the forms it selects; a selected form takes the hook and marks
its partial; an unselected one keeps the demo's path; a selected form without the function fails; a selected 32-row form is built with
the composed post, decode keeps moe_post), with the demo's `run_demo_tests.sh`. The demo's MoE, slab, MTP and prefill no-device tests pass
with 0002 (853; two router-tail static tests need the tree's own LLK sources, so they pass only in the tree).
