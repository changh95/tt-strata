# Resident decode (P1 stage 3)

One persistent program per chip per decode step: streamer cores read the weights from their DRAM bank through an L1 ring at near DRAM
bandwidth, the all-reduce runs inside the kernels over fabric, sampling and the next token's state stay on the device; the host replays one
trace per token. Plan: `docs/phases.md` (P1), `/home/ttuser/.claude/plans/` (stage 3, R0-R7).

## `qwen36_resident/`: the starting point (vendored)
The owner's resident engine for the dense Qwen3.8-27B on the same hardware (QuietBox 2 / P300x2), Apache-2.0, exported unchanged from
tt-metal `cd580b3db9374bab4ff5f8fdffef579fa080e8db` (branch `changh95/qwen38-row-groups`, 2026-12-01; published with the model card
`https://huggingface.co/changh95/qwen3.8-27b-p300x2`) with `git archive cd580b3db93 qwen36_resident`. Local changes for our pinned tt-metal
(`v0.83.0-dev20261107`, `0652853d`), each marked `tt-strata:` in the source:
- `custom_mm` takes a `CustomMmDestLayout` instead of `<split_acc, dense_packing>` (tt_metal/hw/inc/api/compute/experimental/custom_mm.h:106-162,
  261-262): `init<false, true, false>` -> `init<false, CustomMmDestLayout::DefaultSplitAcc>`, `custom_mm_block<f>` -> `<DefaultSplitAcc, f>`,
  `uninit<false>()` -> `uninit<DefaultSplitAcc>(out_cb)`.
- `ttnn.setup_fabric_connection` and `ttnn.get_forwarding_link_indices` take the mesh device first (ttnn-nanobind/fabric.cpp:151-178, 414-418).
- `streamer_writer.cpp:209`: a static_assert inside a discarded `if constexpr` branch is evaluated by our toolchain; made conditional.

Run a module on the chips: `tt/tools/resident_bench.py qwen36_resident.tests.e0_bringup random --layers 4 --steps 4 --batches 1,8`
(the demo's environment, `tt/resident` on PYTHONPATH; under taskset, timeout and the thermal log).

## Flash-Next (P1 R1 and on)
`RESIDENT_MODEL=flashnext` switches the engine to Flash-Next's widths (`qwen36_resident/common.py`): hidden 2560 and the shared-expert width 640
are zero-padded to 3072 and 4096 (the engine wants whole 1024-element views of x and at least one gate and one up tile per streamer core); the
norms divide by the real width; the GDN output gate is sigmoid(z). `tt/resident/flashnext.py` builds the per-chip weights from the pack;
`tt/resident/r1_check.py cpu|device` checks them against the demo's oracle and on the chips. The engine needs at least one attention layer
per step (a step without one crashes on the host).
