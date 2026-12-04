# P1 RP1: the slab MoE hook (demo patch on top of p1-prefill-levers)

Why: the prefill redesign's RP1 (`docs/tt/prefill-redesign-plan.md`, `docs/tt/prefill-rp1-slab-moe.md`) replaces a slab's routed experts
(the demo's stream: at the serving config one `moe_compute` call per layer and the slab's weighted reduce; at context 0 `moe_compute` 158 ms
and the combine 131 ms of an 833 ms slab, RP0 D1) by tt-strata's slab MoE (`tt/slab/moe.py`, kernels `tt/slab/kernels/`), which reads each
expert once per slab. This patch only adds the switch that lets an outside function produce that partial. It touches only
`models/demos/blackhole/qwen38_flash_next`.

Base: the worktree `strata-deps/tt-metal-p1` after `../p1-prefill-levers/00*.patch` (HEAD `042133faa17`). Apply:

    cd strata-deps/tt-metal-p1 && git am <this dir>/0001-*.patch

Python only: no rebuild. Off by default.

| Patch | What | Switch | Default |
|---|---|---|---|
| 0001 | Every slab form's routed partial (one call or 128-row blocks) from an external function `fn(moe, full_hidden, routing, packed_w0_w1, packed_w2)`, called in the warm pass and in the slab trace's capture (it may only enqueue device work); the result must be `[1, 1, rows, 2560]` BF16 TILE and is marked as the stream marks its own. The demo's stream moves unchanged into `_routed_partial_stream`, which the function may call | `QWEN38_SLAB_MOE=module:function` | off (the demo's stream) |

Users of the switch:
- `tt/tools/slab_check.py moe` sets `QWEN38_SLAB_MOE=slab.moe_tap:routed_partial`: the demo's own stream still runs; the tap copies one
  layer's inputs and partial for the check (`tt/slab/moe_tap.py`).
- The serving drop-in is `slab.moe:routed_partial` (tt/slab/moe.py): the dispatch on the device, then the three phases, all enqueued,
  so it runs inside the slab trace (docs/tt/prefill-rp1-slab-moe.md §10, §18). The engine's `--prefill-moe slab` sets it
  (tt/engine/engine_main.py; `tt/serve/make_run_config.py --prefill-moe slab`); default off.

No-device test: `tests/test_slab_moe_hook_no_device.py` (5 tests: the switch; both slab forms take it, a long chunk does not; the
function can call the demo's stream; the contract on the returned partial and the marking), with the demo's `run_demo_tests.sh`. The demo's
MoE, slab, prefill, chunk, layer and fused no-device tests pass with it (540).
