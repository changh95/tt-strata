# ADR-013: Model scope and weight source

Status: Accepted (the owner chose option C on 2026-11-11)

## Context
- The owner wants Qwen3.8-Flash-Next first and DeepSeek V4.1-Flash-1017 later, and wants the models to be the ones Strata
  ships rather than the original checkpoint. Evidence: `docs/recon/2026-11-11-models.md`.
- Strata's Qwen packs (ISTA-DASLab GSQ-RCO GGUF) are post-training quantizations of the post-trained checkpoint: learned grids
  (GSQ) plus per-tensor type allocation (RCO). "Q2_0", "IQ2_XS", "IQ3_XXS", "IQ3_S" are labels over mixed IQ types. No fine-tuning.
  Other Strata families differ in weights (Swift 1.5 is a fine-tune, NVIDIA FP4-Local is retrained, Coder is pruned to 256 experts).
- Strata's own quality yardstick is Unsloth Q8_0. Strata has no CPU-only engine and its dump flags need a GPU; we have none.
- Blackhole tile formats: bfp4_b is 576 B per 1024 elements (4.5 bits per weight), bfp8_b 1088 B. There is no 2-bit tile type, so a
  2-bit pack held as bfp4_b is about twice as large, and the conversion can add error (R11 in `docs/phases.md`).
- DeepSeek V4.1-Flash-1017 is 763B parameters with Engram, DSpark and mHC; tt-metal has V4 prefill code only.

## Decision
1. **Staged weight source.**
   - M1: the original BF16 checkpoint -> device formats (what the upstream demo's loader does). Reference: Ref A (float32 forward of
     the original checkpoint on the CPU).
   - M1.5: the ISTA GSQ-RCO pack (Q2_0 first, IQ3_S second) through a converter: GGUF -> host dequantization (Strata's ggml code) ->
     device formats. Reference: Ref A' = float32 forward on the CPU of the same dequantized pack. Same gate thresholds, measured
     against the reference of the weights in use. Informational only: the pack's distance to Ref A (original) and to Unsloth Q8_0.
   - The pack becomes the default only after its gates pass. The original-checkpoint path stays as the debug path.
   - MTP head: from the original BF16 (Strata re-quantizes it to Q2_0 for every pack; we keep our own device format). N-gram table:
     from the pack's 28.8 GB IQ4_NL `per_layer_token_embd` shard, dequantized per gathered row on the host.
2. **Measure before committing a format.** M0 measured the pack -> bfp4_b / bfp8_b requantization error offline on the CPU (experts in bfp4_b 7.5%; the dense tensors need bfp8_b: `docs/tt/requant-error.md`). Rule kept: if bfp4_b alone
   uses up the KL budget for a tensor class, that class uses bfp8_b, or we try another tier.
3. **Speed rows (M5)** name the pack tier and the device weight format, next to Strata's published rows.
4. **DeepSeek V4.1-Flash-1017** gets its own plan after Qwen M5 and is approved first. Until then only these constraints apply:
   - model-specific code sits behind a model interface (config, weight map, layer builders, KV/state descriptors, protocol adapter);
     the lease, plan, simulator and bench tools read model parameters (experts, top-k, hidden size) from config, never constants;
   - the converter is source-agnostic: safetensors and any GGUF tensor type that has a ggml dequantizer;
   - the protocol layer is per model (ds4: `READY <ctx> stop [multi=N]`, GEN keys `rid`/`shared`/`pin`/`tail`, `--parallel`, no SAVE/RESTORE);
   - fit on tray 2 (255 GiB): the Coder pack in bfp4_b (about 151 GiB with bfp8_b dense) fits; the full model needs a host tier (checkpoint
     475 GiB, host RAM 566 GiB).

## Consequences
- ADR-003 item 3 ("never from GGUF packs") is superseded; its items 1 and 2 still describe the M1 path.
- Single-chip tiered mode reads about twice the bytes per token that Strata's own 2-bit packs read: say so with every comparison. A native
  low-bit device path (kernels that unpack Q2_0/IQ codes) is an M4 idea, not a commitment.
- Two references to build and run on the CPU (R9).
- The pack download needs the owner's OK: about 66 GB for Q2_0 (37.6 GB + the 28.8 GB n-gram shard shared by all tiers), +54.8 GB for IQ3_S.
