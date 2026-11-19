# Model scope and weight source

- Models: **Qwen3.8-Flash-Next first, DeepSeek V4.1-Flash-1017 later** (owner, 2026-11-11). The owner said the basis should be "the models Strata uses" (Strata's packs). Staged approach: original BF16 first for a correct engine (M1), then the ISTA GSQ-RCO pack via a host GGUF-dequant → device-format converter with a pack-based Ref A' (M1.5, ADR-013). Check progress.md / ADRs before assuming further answers.
- Facts (evidence `docs/recon/2026-11-11-models.md`): all Strata Qwen packs derive from the post-trained checkpoint; ISTA packs are post-training quantization (GGUF, mixed IQ types); Strata's quality yardstick is Unsloth Q8_0; Strata has no CPU-only engine, so the reference is our own CPU forward.
- DeepSeek V4.1-Flash-1017: 763B params, 40 layers, 384 routed experts (top-6) + 1 shared; Strata packs 72-155 GB at ~2 bpw; the Coder pack in bfp4_b is ~151 GiB (more than 4 Blackhole chips hold → host tier); tt-metal has V4 prefill code only (no V4.1, Engram or DSpark).
- How to apply: model-specific code behind a model interface; the weight pipeline stays source-agnostic.
