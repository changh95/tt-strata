# ADR-001: Base code for the engine

Status: Proposed (the owner has not answered; this is the default)

## Context
Three code bases run this model on Blackhole (read-only look, `docs/recon/2026-11-10.md`):
- **fnx**: branch `tt-p150` of `LottoLottoLotto/Strata` (`b6326de8`). Single P150, hot experts resident, cold experts read
  from pinned host memory by the MoE kernels, GPTQ bfp4_b pools, MTP. Its card is for the Coder variant (256 experts).
  One machine, engine 0.1.40.4 (upstream is 0.1.59), tt-metal only as a Docker image, `/dev/tenstorrent/0` hard-coded.
- **Upstream tt-metal** `models/demos/blackhole/qwen38_flash_next` (added `a39c0224bb`, in `v0.82.0-rc1`+): 512 experts in
  BF4 on a 1x4 mesh (TP4/EP4), bf16 KV, RTN quantization. Official and validated on QuietBox 4x p150b.
- **sjettTT/tt-qwen-3.8-flash-next** (`79472f41`): same lineage with MTP lanes and a 256K path; needs a patched tt-metal
  (71 files changed vs base `28238f90`).

None has single-chip tiering for all 512 experts, bfp8 KV or GPTQ.

## Decision
- **M1 (multi-chip):** start from the upstream tt-metal demo at tag `v0.83.0-dev20261107` (`docs/tt/tt-metal-pin.md`). Checked in M0: the demo needs none of sjettTT's
  tt-metal patches (what is still missing upstream is for M2/M4, not M1).
- **M2 (single-chip tiered):** build a new MoE path that reads cold experts from pinned host memory. Use fnx
  (`tt/fnx/tt/kernels/hostmem/`, `kernels/moe_device/`, `quant/alloc.py`, `quant/store.py`) as the design reference. Copy
  only with attribution (MIT) and only after every device path comes from the lease.
- **sjettTT:** reference for MTP, chunked prefill and long-context behaviour.

## Consequences
- tt-metal is built from source at the pinned commit; no wheel has the demo before `v0.82.0-rc1`.
- We own the single-chip path. There is no working 512-expert example to copy.
- If the owner prefers fnx as the base: it must be ported from 256 to 512 experts and rebased from engine 0.1.40.4 to 0.1.59.
