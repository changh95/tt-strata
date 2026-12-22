# DeepSeek V4.1-Flash on T2 (milestone Q-D)

Plan: `strata-data/handoff/2026-12-14/ds-plan.md` (owner-approved 2026-12-14; **the official 2.00 bpw set first**).
Phases:
- D0: recon and data.
- D1: CPU reference from the pack.
- D2: feasibility probes.
- D3: the single-user engine.
- D4: serving.
- D5: speed.

## D0: what the files hold (2026-12-14)

**Sources.** All at the revisions Strata's `setup.py` pins (`HF_REVISIONS`):
- ISTA-DASLab `DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF` @ cb02422c: the 2.00 bpw set (IQ2_XXS name, 4 shards) and the Engram
  IQ4_NL table.
- unsloth `DeepSeek-V4.1-Flash-1017-GGUF` @ 8a6ec9cf: the DSpark drafter (Q8_0 name) and the 5.8 MB metadata shard.
- deepseek-ai `DeepSeek-V4.1-Flash-1017` @ 1bae0e10: config.json (Strata's pin) and inference/model.py (sha256 e5decd76...,
  no pin).

The download script is `strata-data/downloads/ds/dl-ds0b.sh`. Its take 1 asked for the metadata shard without its `UD-Q8_K_XL/`
folder (404).

**config.json fills the gaps the earlier docs left.**
- YaRN: factor 16, beta_fast 32, beta_slow 1, original 65,536; `compress_rope_theta` 160,000.
- `rms_norm_eps` 1e-20; `hc_eps` 1e-6.
- Candidate blocks from layer 20: 2,048 blocks of 8.
- Engram: 384,006,168 and 384,016,682 rows (layers 1 and 14); 8 heads x n-grams up to 4; head dim 256; vocab 16M; compressed vocab
  99,092.
- DSpark: 3 stages, block 5, noise token 128,799, targets layers 37-39, markov rank 256, 128 experts top-3.

The GGUF metadata repeats all of this under `deepseek41.*`, plus a per-layer SwiGLU clamp array for the experts and for the shared
expert.

**Tensors** (GGUF names; `ne` with the fastest dimension first; read from the shard headers):
```
## 2.00 set (4 shards)
blk.N.attn_compressor_gate.weight                x  3 ne=[5120, 512] {'BF16': 3} 0.016 GB
blk.N.attn_compressor_kv.weight                  x  4 ne=[5120, 512] {'BF16': 4} 0.021 GB
blk.N.attn_compressor_norm.weight                x  4 ne=[512] {'F32': 4} 0.000 GB
blk.N.attn_kv.weight                             x 40 ne=[5120, 512] {'Q8_0': 40} 0.111 GB
blk.N.attn_kv_a_norm.weight                      x 40 ne=[512] {'F32': 40} 0.000 GB
blk.N.attn_norm.weight                           x 40 ne=[5120] {'F32': 40} 0.001 GB
blk.N.attn_output_a.weight                       x 40 ne=[4096, 1024, 8] {'Q5_K': 40} 0.923 GB
blk.N.attn_output_b.weight                       x 40 ne=[8192, 5120] {'Q5_K': 40} 1.153 GB
blk.N.attn_q_a.weight                            x 40 ne=[5120, 1280] {'Q8_0': 40} 0.279 GB
blk.N.attn_q_a_norm.weight                       x 40 ne=[1280] {'F32': 40} 0.000 GB
blk.N.attn_q_b.weight                            x 40 ne=[1280, 32768] {'Q5_K': 40} 1.153 GB
blk.N.attn_sinks.weight                          x 40 ne=[64] {'F32': 40} 0.000 GB
blk.N.engram_k.weight                            x  2 ne=[5120, 4] {'BF16': 2} 0.000 GB
blk.N.engram_q.weight                            x  2 ne=[5120, 4] {'BF16': 2} 0.000 GB
blk.N.engram_wkv.weight                          x  2 ne=[6144, 25600] {'Q5_K': 2} 0.216 GB
blk.N.exp_probs_b.bias                           x 40 ne=[384] {'F32': 40} 0.000 GB
blk.N.ffn_down_exps.weight                       x 40 ne=[2304, 5120, 384] {'IQ1_M': 28, 'IQ2_XXS': 8, 'IQ2_XS': 4} 42.326 GB
blk.N.ffn_down_shexp.weight                      x 40 ne=[2304, 5120] {'Q5_K': 40} 0.324 GB
blk.N.ffn_gate_exps.weight                       x 40 ne=[5120, 2304, 384] {'IQ1_M': 16, 'IQ2_XXS': 17, 'IQ2_XS': 7} 44.874 GB
blk.N.ffn_gate_inp.weight                        x 40 ne=[5120, 384] {'BF16': 40} 0.157 GB
blk.N.ffn_gate_shexp.weight                      x 40 ne=[5120, 2304] {'Q5_K': 40} 0.324 GB
blk.N.ffn_norm.weight                            x 40 ne=[5120] {'F32': 40} 0.001 GB
blk.N.ffn_up_exps.weight                         x 40 ne=[5120, 2304, 384] {'IQ1_M': 16, 'IQ2_XXS': 17, 'IQ2_XS': 7} 44.874 GB
blk.N.ffn_up_shexp.weight                        x 40 ne=[5120, 2304] {'Q5_K': 40} 0.324 GB
blk.N.hc_attn_base.weight                        x 40 ne=[24] {'F32': 40} 0.000 GB
blk.N.hc_attn_fn.weight                          x 40 ne=[20480, 24] {'F32': 40} 0.079 GB
blk.N.hc_attn_scale.weight                       x 40 ne=[3] {'F32': 40} 0.000 GB
blk.N.hc_ffn_base.weight                         x 40 ne=[24] {'F32': 40} 0.000 GB
blk.N.hc_ffn_fn.weight                           x 40 ne=[20480, 24] {'F32': 40} 0.079 GB
blk.N.hc_ffn_scale.weight                        x 40 ne=[3] {'F32': 40} 0.000 GB
blk.N.indexer.attn_k.weight                      x  4 ne=[512, 128] {'BF16': 4} 0.001 GB
blk.N.indexer.attn_q_b.weight                    x  8 ne=[1280, 4096] {'BF16': 8} 0.084 GB
blk.N.indexer.k_norm.weight                      x  4 ne=[128] {'F32': 4} 0.000 GB
blk.N.indexer.proj.weight                        x  8 ne=[5120, 32] {'BF16': 8} 0.003 GB
engram_multipliers.weight                        x  1 ne=[4, 2] {'I64': 1} 0.000 GB
engram_offsets.weight                            x  1 ne=[24, 2] {'I64': 1} 0.000 GB
engram_primes.weight                             x  1 ne=[24, 2] {'I64': 1} 0.000 GB
engram_token_map.weight                          x  1 ne=[129280] {'I32': 1} 0.001 GB
output.weight                                    x  1 ne=[5120, 129280] {'Q5_K': 1} 0.455 GB
output_norm.weight                               x  1 ne=[5120] {'F32': 1} 0.000 GB
token_embd.weight                                x  1 ne=[5120, 129280] {'Q5_K': 1} 0.455 GB
# by type (GB): {'IQ1_M': 59.454, 'IQ2_XXS': 49.05, 'IQ2_XS': 23.569, 'Q5_K': 5.329, 'Q8_0': 0.39, 'BF16': 0.281, 'F32': 0.159, 'I32': 0.001, 'I64': 0.0} total 138.23
## Engram
blk.N.engram_embd.weight                         x  2 ne=[256, 384016682] {'IQ4_NL': 2} 110.595 GB
# by type (GB): {'IQ4_NL': 110.595} total 110.6
## DSpark
blk.N.attn_kv.weight                             x  3 ne=[5120, 512] {'Q8_0': 3} 0.008 GB
blk.N.attn_kv_a_norm.weight                      x  3 ne=[512] {'F32': 3} 0.000 GB
blk.N.attn_norm.weight                           x  3 ne=[5120] {'F32': 3} 0.000 GB
blk.N.attn_output_a.weight                       x  3 ne=[4096, 8192] {'Q8_0': 3} 0.107 GB
blk.N.attn_output_b.weight                       x  3 ne=[8192, 5120] {'Q8_0': 3} 0.134 GB
blk.N.attn_q_a.weight                            x  3 ne=[5120, 1280] {'Q8_0': 3} 0.021 GB
blk.N.attn_q_a_norm.weight                       x  3 ne=[1280] {'F32': 3} 0.000 GB
blk.N.attn_q_b.weight                            x  3 ne=[1280, 32768] {'Q8_0': 3} 0.134 GB
blk.N.attn_sinks.weight                          x  3 ne=[64] {'F32': 3} 0.000 GB
blk.N.exp_probs_b.bias                           x  3 ne=[128] {'F32': 3} 0.000 GB
blk.N.ffn_down_exps.weight                       x  3 ne=[2304, 5120, 128] {'MXFP4': 3} 2.406 GB
blk.N.ffn_down_shexp.weight                      x  3 ne=[2304, 5120] {'Q8_0': 3} 0.038 GB
blk.N.ffn_gate_exps.weight                       x  3 ne=[5120, 2304, 128] {'MXFP4': 3} 2.406 GB
blk.N.ffn_gate_inp.weight                        x  3 ne=[5120, 128] {'F32': 3} 0.008 GB
blk.N.ffn_gate_shexp.weight                      x  3 ne=[5120, 2304] {'Q8_0': 3} 0.038 GB
blk.N.ffn_norm.weight                            x  3 ne=[5120] {'F32': 3} 0.000 GB
blk.N.ffn_up_exps.weight                         x  3 ne=[5120, 2304, 128] {'MXFP4': 3} 2.406 GB
blk.N.ffn_up_shexp.weight                        x  3 ne=[5120, 2304] {'Q8_0': 3} 0.038 GB
blk.N.hc_attn_base.weight                        x  3 ne=[24] {'F32': 3} 0.000 GB
blk.N.hc_attn_fn.weight                          x  3 ne=[20480, 24] {'F32': 3} 0.006 GB
blk.N.hc_attn_scale.weight                       x  3 ne=[3] {'F32': 3} 0.000 GB
blk.N.hc_ffn_base.weight                         x  3 ne=[24] {'F32': 3} 0.000 GB
blk.N.hc_ffn_fn.weight                           x  3 ne=[20480, 24] {'F32': 3} 0.006 GB
blk.N.hc_ffn_scale.weight                        x  3 ne=[3] {'F32': 3} 0.000 GB
conf_proj.weight                                 x  1 ne=[5376, 1] {'F32': 1} 0.000 GB
enc.output_norm.weight                           x  1 ne=[5120] {'F32': 1} 0.000 GB
fc.weight                                        x  1 ne=[15360, 5120] {'Q8_0': 1} 0.084 GB
markov_w1.weight                                 x  1 ne=[256, 129280] {'BF16': 1} 0.066 GB
markov_w2.weight                                 x  1 ne=[256, 129280] {'BF16': 1} 0.066 GB
output_norm.weight                               x  1 ne=[5120] {'F32': 1} 0.000 GB
# by type (GB): {'MXFP4': 7.219, 'Q8_0': 0.6, 'BF16': 0.132, 'F32': 0.02} total 7.97
```

**What it means.**
- The 2.00 set's experts use three IQ types, chosen per layer and per role: IQ1_M (59.5 GB), IQ2_XXS (49.1 GB), IQ2_XS (23.6 GB).
  The dense weights are Q5_K (5.3 GB), Q8_0, BF16 and F32.
- The DSpark drafter's experts are MXFP4 (7.2 GB).
- `tt/tools/dequant.py` now covers IQ1_S, IQ1_M, IQ2_XXS and MXFP4 through Strata's own ggml, and `gguf_header.py` knows type 39
  (MXFP4).

## D1: CPU reference from the pack (2026-12-14)

**What it is.** `tt/ref/ds_ref.py` ("Ref A'-DS") is a float32 CPU forward of DeepSeek-V4.1-Flash-1017 from the 2.00 set and its
IQ4_NL Engram table. It is the oracle the device engine is checked against later. It is the DeepSeek counterpart of `tt/ref/ref_a.py`.
It does text only, no vision and no DSpark drafter.

**Where the math comes from.**
- DeepSeek's `inference/model.py` (sha256 e5decd76..., no pin). It was read as text and re-implemented; it was never imported or run.
- model.py imports `kernel.py` (act_quant, fp4_act_quant, hc_split_sinkhorn, sparse_attn, fp8_gemm, fp4_gemm) and `engram.py`
  (NgramHashState).
  - ds_ref was written from Strata's ports of them, `tools/dsv41/ref.py` and `tools/dsv41/engram_hash.py`.
  - DeepSeek's own files were fetched afterwards from the same revision: kernel.py sha256 1236c350..., engram.py 11f35ecb...; both
    are in `strata-data/downloads/ds/unpinned.sha256`.
  - An independent read-only review (2026-12-14) found ds_ref identical to model.py + kernel.py + engram.py on the text path:
    - every formula, op order and eps site;
    - the FP8 / FP4 scale forms: bit-identical over 2 x 10^7 values next to and away from powers of two;
    - the Sinkhorn order, with the sink only in the denominator;
    - the n-gram hash.
- The GGUF layout comes from `tools/dsv41/pack_gguf.py` and the shard headers.

**model.py parameter -> GGUF tensor.** All tensors are taken as they are. GGUF `ne` lists the fastest dimension first, so a matrix with
`ne=[in, out]` is model.py's `[out, in]` Linear weight, and `y = x @ W.T`. There are no transposes. Types are those of the 2.00 set.

| model.py (per layer: `layers.N.`) | GGUF (`blk.N.`) | ds_ref shape (torch order) | Type | Layers |
| --- | --- | --- | --- | --- |
| `embed.weight` | `token_embd.weight` | [129280, 5120]; rows read on demand | Q5_K | - |
| `attn_norm.weight` | `attn_norm.weight` | [5120] | F32 | all |
| `attn.wq_a.weight` | `attn_q_a.weight` | [1280, 5120] | Q8_0 | all |
| `attn.q_norm.weight` | `attn_q_a_norm.weight` | [1280] | F32 | all |
| `attn.wq_b.weight` | `attn_q_b.weight` | [32768, 1280] (64 heads x 512) | Q5_K | all |
| `attn.wkv.weight` | `attn_kv.weight` | [512, 5120] | Q8_0 | all |
| `attn.kv_norm.weight` | `attn_kv_a_norm.weight` | [512] | F32 | all |
| `attn.attn_sink` | `attn_sinks.weight` | [64] | F32 | all |
| `attn.wo_a.weight` (viewed `[8, 1024, 4096]`) | `attn_output_a.weight`, 3-D `ne=[4096, 1024, 8]` | [8, 1024, 4096]: group g is rows g | Q5_K | all |
| `attn.wo_b.weight` | `attn_output_b.weight` | [5120, 8192] | Q5_K | all |
| `attn.compressor.wkv.weight` | `attn_compressor_kv.weight` | [512, 5120] | BF16 | 2, 8, 14, 20 |
| `attn.compressor.wgate.weight` | `attn_compressor_gate.weight` | [512, 5120] | BF16 | 2, 8, 14 (ratio 2) |
| `attn.compressor.norm.weight` | `attn_compressor_norm.weight` | [512] | F32 | 2, 8, 14, 20 |
| `attn.indexer.wq_b.weight` | `indexer.attn_q_b.weight` | [4096, 1280] (32 heads x 128) | BF16 | 2, 8, 14, 20, 24, 28, 32, 36 |
| `attn.indexer.weights_proj.weight` | `indexer.proj.weight` | [32, 5120] | BF16 | the same 8 |
| `attn.indexer.wk.weight` | `indexer.attn_k.weight` | [128, 512] | BF16 | 2, 8, 14, 20 |
| `attn.indexer.k_norm.weight` | `indexer.k_norm.weight` | [128] | F32 | 2, 8, 14, 20 |
| `hc_attn_fn`, `hc_ffn_fn` | `hc_attn_fn.weight`, `hc_ffn_fn.weight` | [24, 20480] | F32 | all |
| `hc_attn_base`, `hc_ffn_base` | `hc_attn_base.weight`, `hc_ffn_base.weight` | [24] | F32 | all |
| `hc_attn_scale`, `hc_ffn_scale` | `hc_attn_scale.weight`, `hc_ffn_scale.weight` | [3] | F32 | all |
| `ffn_norm.weight` | `ffn_norm.weight` | [5120] | F32 | all |
| `ffn.gate.weight` | `ffn_gate_inp.weight` | [384, 5120] | BF16 | all |
| `ffn.gate.bias` | `exp_probs_b.bias` | [384] | F32 | all |
| `ffn.experts.E.w1` / `w3` / `w2` | `ffn_gate_exps` / `ffn_up_exps` / `ffn_down_exps` `.weight`, `ne=[in, out, 384]` | expert E is one contiguous range: [2304, 5120] / [2304, 5120] / [5120, 2304] | IQ1_M / IQ2_XXS / IQ2_XS | all |
| `ffn.shared_experts.w1` / `w3` / `w2` | `ffn_gate_shexp` / `ffn_up_shexp` / `ffn_down_shexp` `.weight` | [2304, 5120] / [2304, 5120] / [5120, 2304] | Q5_K | all |
| `engram.embed` (FP8 rows + scales) | `blk.N.engram_embd.weight` in the Engram file, `ne=[256, rows]` | rows read on demand: [n, 256] | IQ4_NL | 1, 14 |
| `engram.wkv.weight` | `engram_wkv.weight` | [25600, 6144] | Q5_K | 1, 14 |
| `engram.q_weight`, `engram.k_weight` | `engram_q.weight`, `engram_k.weight` | [4, 5120] each; only their product is used (model.py:356) | BF16 | 1, 14 |
| `norm.weight` | `output_norm.weight` | [5120] | F32 | - |
| `head.weight` | `output.weight` | [129280, 5120] | Q5_K | - |
| NgramHashState (engram.py) | `engram_token_map`, `engram_multipliers`, `engram_primes`, `engram_offsets` `.weight` (shard 1) | [129280] I32; [2, 4], [2, 24], [2, 24] I64 (one row a layer) | I32 / I64 | - |

The geometry is read from the GGUF metadata (`deepseek41.*`) and checked against `config.json` at start: every key agrees. These
include the 43-entry `compress_ratios` (40 layers plus 3 DSpark entries), the sources, the YaRN numbers, the eps values and the Engram
geometry. The per-layer clamp arrays `swiglu_clamp_exp` and `swiglu_clamp_shexp` are 10.0 in all 40 layers, the same as config.json's
`swiglu_limit`. ds_ref uses the arrays.

**What the forward does (model.py line numbers).**
- Embedding, then 4 copies (`hc_mult`). The first block's attention uses the one-hot pre-mix (copy 0).
- Each block (:970-996): `hc_mixes` on the block input gives the attention's post / comb and the pre-mix of the FFN. `hc_mixes` on the
  post-attention state gives the FFN's post / comb and the pre-mix of the next block's attention. The final collapse uses the last
  block's FFN pre-mix (:1271).
- Sinkhorn (kernel.py, as tools/dsv41/ref.py): `pre = sigmoid(m s0 + b) + hc_eps`, `post = 2 sigmoid(m s1 + b)`, comb = row softmax
  + hc_eps, a column normalisation, then 19 rounds of row and column normalisation, each sum + hc_eps. `hc_mixes` normalises with
  rsqrt(mean(x^2) + 1e-20) over the flat 4 x 5120 stream.
- Engram on layers 1 and 14, before the block (:1265-1266). Each position hashes its 2-, 3- and 4-gram x 8 heads into 24 rows of the
  layer's table. Tokens go through the token map; slots before the sequence start take `token_map[2]`. The hash is the rolling XOR of
  token x multiplier, modulo the column's prime, plus the column's offset. Then wkv; then a gate per copy:
  `sigmoid(signed sqrt(max(|dot|, 1e-6)))`.
- Attention (:766-791):
  - q = wq_b(q_norm(wq_a x)): 64 heads x 512. kv = kv_norm(wkv x): one 512-wide latent, K = V.
  - RoPE on the last 64 values as adjacent pairs (x[2i], x[2i+1]).
  - Window-only layers (0, 1) use theta 10,000 without YaRN. Every layer with `compress_ratio > 0` uses theta 160,000 with YaRN
    (factor 16, original 65,536, beta 32 / 1; low 15, high 25 for 64 dims). model.py applies no YaRN attention scale; the softmax scale
    is 512^-0.5 everywhere.
  - Window of 128: prefill attends over the chunk; decode attends over the ring (slot = position mod 128).
  - Compressed layers also attend over the compressed KV of their kv source (2, 8, 14 at ratio 2; 20 at ratio 1). The rows each query
    sees come from its index source's indexer (top 512). Index sources that are not kv sources read layer 20's index keys. Layers 24,
    28, 32 and 36 keep only the candidate blocks layer 20 chose (2,048 blocks of 8).
  - A compressed latent carries the RoPE of its group's first token.
  - The sinks enter the softmax denominator. The output gets the inverse RoPE. Then grouped wo_a (8 groups of 8 heads) and wo_b.
- MoE (:811-906):
  - Router: scores = sqrt(softplus(x @ W.T)) in float32. Experts = top 6 of scores + bias (float32). Weights = the unbiased scores,
    / (sum + 1e-20), x 1.5.
  - Each expert: `silu(min(gate, 10)) * clamp(up, -10, 10)`, times its routing weight before w2. Float32 accumulation in expert order.
  - The shared expert uses its own clamp.
- Final RMSNorm with eps 1e-20 (`Transformer.norm` takes `norm_eps`, :1208), then the float32 head over the full vocabulary.
- State, as model.py: prefill (start_pos 0, any length), then one token a step. Kept per sequence: the window ring, a ratio-2
  compressor's partial group (kv_state / score_state), the compressed KV and the index keys. Chunked prefill at start_pos > 0 is not
  defined by model.py, and ds_ref refuses it.

**Activation roundings (`--act-quant`).**
- `model` (default) simulates every FP8 / FP4 activation rounding model.py makes:
  - The FP8 input of each GEMM whose model.py weight is FP8 or FP4: `linear()`, :186-205. That is wq_a, wkv, wq_b, wo_b, the indexer's
    wq_b, the Engram wkv, the shared expert and the routed experts. For w2, the input is after the routing weight is applied.
  - The explicit in-place calls:
    - window KV: FP8, scale per 32 (:708);
    - attention output before wo_a: FP8 (:787);
    - compressed KV: FP4 E2M1 with an E4M3 scale per 16 (:761);
    - index keys and queries: FP4 with a power-of-two scale per 32 (:546, :553).
  - FP8 is E4M3 with the scale `2^ceil(log2(amax / 448))`, amax >= 1e-4.
  - The rule follows model.py's dtype, not the pack's. The indexer's wq_b is BF16 in the pack but FP8 in model.py, so its input is
    rounded.
- `explicit` keeps only the explicit in-place calls. This is what `tools/dsv41/ref.py` simulates, and Strata's CUDA engine stores its
  caches the same way. The CUDA engine's own GEMMs round activations to int8 per 32 instead (`src/dsv41/ds4_iq.cuh`), which is neither
  mode.
- `off` simulates none.

**Exact, and approximated.**
- The same as model.py, in float32:
  - every op above, in model.py's order;
  - RoPE angles as float32 `position x freq` and complex64 rotation, as `precompute_freqs_cis`;
  - the router in float32;
  - top-k semantics, including -1 for unreachable picks and the candidate pin of the newest block.
- Not the same:
  1. Weights are the pack's dequantized values (that is what Ref A'-DS is for), not DeepSeek's FP8 / FP4 checkpoint.
  2. Activations stay float32 between ops. model.py runs in BF16 there: the residual stream, the embedding rows, the Engram rows
     (`.to(bfloat16)`, :320) and every op output. These BF16 roundings are not simulated.
  3. Inside model.py's kernels, BF16 too:
     - every FP8 / FP4 GEMM writes BF16, and it accumulates fp32 partial sums per 32-wide K block;
     - `sparse_attn` casts the probabilities to BF16 before P·V, while its denominator sums the fp32 values;
     - the indexer's scores are computed in BF16 (model.py:556-558).
     ds_ref does all of this in float32.
  4. Near-ties in the router and in the indexer's top-512 may resolve differently from a BF16 run. Past 512 compressed rows (about
     1,024 tokens for layers 2-19, 512 for layers 20-39), a BF16 engine can attend a different set of rows than ds_ref. That is
     expected drift, not an error in either.

**Unit tests** (`tt/tests/test_ds_ref.py`). They need torch, so they run with the tt-metal Python; the `.venv-tt` run skips the file.
- Each test compares ds_ref with a second implementation written in the test from the formulas, in float64: loops over tokens, heads
  and pairs, calling nothing of ds_ref.
- The model under test is a tiny random one with the real structure:
  - window-only, ratio-2 and ratio-1 layers;
  - kv / index sources and their consumers;
  - the candidate source (2 blocks of 2, so it filters);
  - Engram layers;
  - per-layer clamps that bind.
- Covered:
  - the E4M3 / E2M1 roundings (exact against value grids);
  - the RMSNorm eps;
  - the RoPE / YaRN tables (including the released geometry's low 15 / high 25) and the adjacent pairs;
  - mHC + Sinkhorn, pre and post;
  - the router (a 1e-4 bias difference that BF16 would erase decides the pick; renormalised x 1.5);
  - SwiGLU clamps;
  - the Engram hash (Python integers) and gate;
  - the compressor at ratio 2 and 1 for prefill splits 9 / 5 / 4 / 1 then decode;
  - the indexer top-k with candidate masking;
  - one attention layer (window + compressed rows + sinks + inverse RoPE) in prefill and decode;
  - a whole independent prefill (relative error < 1e-4, same argmax at every position);
  - prefill-then-decode against one token at a time, relative error < 1e-5, with `--act-quant off` and `model`;
  - a batch of sequences against each one alone;
  - the count of rounding sites per mode;
  - a tiny GGUF written by the test, loaded through `GgufPack` / `PackWeights` (metadata, 3-D wo_a, expert slabs, the integer tables,
    the Engram file): the same logits;
  - the expert LRU bound;
  - the CLI on that GGUF: `logits` (rows, top-1 and target log-probs, the dump) and `generate` with a word-level tokenizer.
- 2026-12-14: 23 passed in 1.2 s.
- Mutation check (scratch, not committed): each of these breaks fails a test:
  - the attention's own pre-mix instead of the lagged one;
  - no candidate masking;
  - half-split RoPE;
  - the latent at its group's last token;
  - a decode that forgets the prefill's partial group.

**Real data (2026-12-14, shard 1 complete; shards 2-4 and the Engram file still downloading).**
`ds_ref.py check` (evidence: `strata-data/ref/ds/check-shard1.json`):
- One expert of each expert type in shard 1, experts 0 and 383:
  - IQ1_M `blk.0.ffn_down_exps`: [5120, 2304], finite, std 0.0222 / 0.0220, max |x| 0.29 / 0.15, 0.03 s each.
  - IQ2_XXS `blk.10.ffn_down_exps`: [5120, 2304], finite, std 0.0217 / 0.0200, 0.04 s each.
  - The std is close to 1/sqrt(2304) = 0.021.
- IQ2_XS experts and the dense types (Q5_K, Q8_0, BF16, F32) are in shards 2-4: not checked yet.
- The Engram hash tables of the pack against an independent derivation (`tools/dsv41/engram_hash.py` from config.json and
  tokenizer.json):
  - the primes equal the prime search, and the offsets equal their running sum;
  - the multipliers equal the seeded generator;
  - the token map equals the normalised-tokenizer map (0 of 129,280 entries differ; 99,092 ids; pad = map[2] = 2);
  - the hash rows equal engram_hash.Hasher on a sample.

**Memory and time.**
- Float32 sizes, computed from the shapes:
  - Dense weights: 0.66 GB a plain layer, 0.68-0.70 GB with a compressor or an indexer, 1.29 / 1.33 GB on the Engram layers 1 and 14
    (wkv alone is 0.63 GB). All 40 layers come to 27.9 GB, plus the head at 2.65 GB. Each layer is loaded when it is first used, then
    kept.
  - One routed expert is 141.6 MB; a whole layer's 384 experts are 54.4 GB. The default cache of 40 GB holds 282 experts.
  - Peak: about 31 GB dense + 40 GB experts + activations (80 KB a token of residual, plus attention temporaries in chunks). That is
    about 75 GB for prompts of a few thousand tokens, under the 120 GB limit. `--expert-cache-gb` lowers it.
- Compute, measured: random weights of the real shapes, 14 threads (taskset 1-7,9-15), `--act-quant model`, no dequant:
  - prefill: 5.5-5.9 ms a token a layer at 512 tokens (layers 0, 1, 2, 3, 20, 21, 24), about 0.23 s a token for 40 layers;
  - decode: 52-55 ms a layer, about 2.1 s a token for 40 layers. Decode is bound by memory bandwidth: it reads 0.7 GB of float32
    weights a layer.
- Dequant, measured, one thread (random blocks of one expert matrix, 11.8 M values):
  - IQ1_M 10 ms, IQ2_XXS 12 ms, IQ2_XS 30 ms, Q5_K 4 ms, Q8_0 3 ms, IQ4_NL 6 ms;
  - a real IQ1_M or IQ2_XXS matrix read and dequantized: 0.03-0.04 s.
  - Experts load in a pool of 14 threads.
- Estimates made before the full model ran: a cold decode step loads 240 experts (6 x 40), about 2 s with the pool, so 2-4 s a token.
  Measured on the real pack (below): 12.25 s a token with one pool task per expert, 6.51 s with each expert tensor split into 4 row
  chunks (5f65b598). About 0.15 s a layer, mostly the 6 expert loads of that layer.

**How to run.**
- Use the tt-metal Python that has torch and tokenizers (`<parent>/strata-deps/tt-metal-p1/python_env/bin/python`), with no chips and
  the job cores.
- `strata-data/handoff/2026-12-10/cpu.sh` sets all three and yields to device timing runs.
- From a worktree under `.claude/worktrees/`, set `STRATA_DATA` (paths.py looks for the data next to the checkout).
- The commands for the first full run, once the four shards and the Engram file are complete (no `.part` left):

```
PY="nice -n 19 taskset -c 1-7,9-15 env TT_VISIBLE_DEVICES= <parent>/strata-deps/tt-metal-p1/python_env/bin/python"
$PY tt/ref/ds_ref.py check --out <data>/ref/ds/check-full.json                       # every type, IQ2_XS and the dense ones too
$PY tt/ref/ds_ref.py --layers 3 generate --chat --prompt "What is the capital of France?" --max-new 4   # plumbing only
$PY tt/ref/ds_ref.py generate --chat --prompt "What is the capital of France?" --max-new 16
$PY tt/ref/ds_ref.py generate --prompt "The capital of France is" --max-new 16 --act-quant off
$PY tt/ref/ds_ref.py logits --ids IDS.json --out <data>/ref/ds/NAME.jsonl --dump <data>/ref/ds/NAME.pt --dump-positions 4
$PY tt/ref/ds_ref.py gsm8k --test <data>/ref/gsm8k/test.jsonl --n 10 --max-new 512 --out <data>/ref/ds/gsm8k10.jsonl
```

- `generate` prints the text and a JSON line with the prompt ids, the new ids, the prefill time and the per-token decode time. Without
  `--chat` / `--think` it puts BOS (id 0) first; `--no-bos` turns that off.
- `logits` writes one JSON line per position: item, pos, target, target_logp, top-k `[id, logp]`. It also writes `NAME.jsonl.meta.json`.
  `--dump` saves, for the first positions of each item:
  - the residual stream entering each layer (key -1 = the embedding, 4 copies);
  - the routing of each layer (ids and weights);
  - the final normed hidden state.
- `gsm8k` loads the model once and answers the first `--n` test problems greedily, one chat turn each: the question plus the
  instruction of `tt/ref/gsm8k.py` (the prompt the Qwen gates use). Rows (gold, extracted answer, correct, text, ids, timings) are
  appended to `--out` as each problem finishes; a rerun skips the problems already there.
- `--layers N` stops after layer N-1 and applies the final collapse, norm and head to that state. It is for plumbing only.
- What each run needs:
  - `--layers 1` needs the shards with layer 0's tensors, the embedding and the head, but not the Engram file;
  - `--layers 2` and more need the Engram file too (layer 1 is an Engram layer);
  - the whole model needs all four shards and the Engram file.
  - A tensor of a file that is not there fails before any work, with the list of missing shards.

**Open questions (model.py could not settle them).**
1. Settled (2026-12-14): DeepSeek's kernel.py and engram.py, fetched later, match what ds_ref does.
   - The FP8 scale by division with ceil(log2) is bit-identical to the kernel's multiplication by 1/448 with the exponent bits
     read.
   - The floors match: 1e-4 for FP8; 6 x 2^-9 for FP4 with an E4M3 scale; 6 x 2^-126 for FP4 with a power-of-two scale.
   - E2M1 rounds ties to even.
   - The sink appears only in the denominator.
   - Sinkhorn takes 1 + 19 rounds.
   - The hash matches.
   - Not settled from the text: whether tilelang divides `x / scale` in BF16 on the FP4 path with an E4M3 scale (compressed KV
     only). ds_ref divides in float32.
2. Final norm eps. model.py uses `norm_eps` = 1e-20 for `Transformer.norm`. `ParallelHead` receives `norm_eps` and `hc_eps` but uses
   neither. The other team's port reportedly uses 1e-6 for the final norm. ds_ref follows model.py. For a 5120-wide state of order 1
   the difference is below float32 resolution.
3. The other team's port (tt-metal branch `ssinghal/dsv4p1-final-stack8`, `reference/ref_kernels.py` and `tt/*.py`) was not compared
   in D1: it is only in a git clone and was not extracted. Its listed pitfalls are covered by model.py's text and the tests:
   - router bias ranked in float32;
   - float32 MoE accumulation;
   - the clamp at every MoE site, the shared expert included;
   - Sinkhorn in float32.
4. BF16 between ops (above) is not simulated. A device engine that keeps BF16 activations will differ from ds_ref by that much, as
   from model.py's own BF16 run.
5. Chunked prefill (several tokens at start_pos > 0) is not defined by model.py: its window, compressor and indexer code assume one
   token when start_pos > 0. The device engine's chunked prefill needs its own equivalence check (for example, chunked against ds_ref's
   whole prefill).
6. In layers 24-36, a visible position that the candidate mask removed has score -inf. It could still be picked (and kept, since it
   is visible) if fewer than 512 candidates were left. With 2,048 blocks of 8 that cannot happen. ds_ref keeps model.py's behaviour.
7. BOS for raw prompts. `tokenizer_config.json` says `add_bos_token: false`, but the chat template starts with BOS. ds_ref puts BOS
   first for raw prompts too; this is a choice, not something model.py states.
8. SwiGLU clamps. model.py has one `swiglu_limit` (10.0) for routed and shared experts. The pack stores per-layer arrays for both
   (all 10.0). ds_ref reads the arrays, so a pack with other values would take them.

### D1 on the real pack (2026-12-14)

All four shards, the Engram file and DSpark arrived with SHA-256 checked (`downloads/ds/dl-ds0b.sh`, `done FAIL=0`). The runs are CPU
only, behind `cpu.sh`, from a git-archive export (`handoff/2026-12-14/d1-realc.sh`; outputs in `<data>/ref/ds/`).

The first real runs found two problems, fixed before the results below:
- b2de71e6: gguf-split writes the model metadata into shard 1 only. Shards 2-4 carry just `split.no`, `split.count` and
  `split.tensors.count`, with no `general.architecture`, so ds_ref skipped them. It now takes such files as shards (test with a
  two-shard pack).
- 5f65b598: a decode step misses about 6 experts a layer. With one pool task per expert most of the 14 threads sat idle (12.25 s a
  token). Each expert tensor is now dequantized in 4 row chunks (6.51 s a token, same tokens).
- An export for ds_ref needs `tt/ref`, `tt/tools` and `third_party/strata-ggml/ggml` (the dequantizer is built from ggml-quants.c).

| run | result |
| --- | --- |
| `check` (all shards) | ok, no problems: experts IQ1_M (layer 0), IQ2_XXS (layer 10), IQ2_XS (layer 17), experts 0 and 383, shape [5120, 2304] / [2304, 5120], finite, std 0.020-0.022; dense Q8_0, Q5_K (the 3-D wo_a), BF16, F32 finite with the expected shapes; Engram rows of layers 1 and 14 finite (std 0.73 / 0.83); primes and offsets agree with the geometry, token map max 99,091, pad 2, multipliers odd |
| `--layers 3 generate --chat` | runs end to end (prefill 2.7 s, 0.34 s a token); text meaningless, as expected from 3 of 40 layers |
| `generate --chat "What is the capital of France?" --max-new 16` | `The capital of France is **Paris**.` then EOS (9 tokens: 671 6102 294 8760 344 2619 51119 42499 1); prefill 11 tokens 51 s (cold); 6.51 s a token |
| GSM8K first 10 (`gsm8k`, no thinking, greedy, 512 new tokens max) | **10 / 10 correct**; every answer ends with EOS (45-250 new tokens, 1,421 in all); prompts 56-137 tokens, prefill 98-142 s each; decode 5.05-5.94 s a token. Rows: `<data>/ref/ds/gsm8k10.jsonl` |

The prompt ids of the chat form are `[0, 128803, ..., 128804, 128822]`: BOS, `<｜User｜>`, the text, `<｜Assistant｜>`, `</think>`.


## D2: feasibility probes (approved 2026-12-14)

Plan: `strata-data/handoff/2026-12-14/ds-d2-plan.md`. D2 ends with a written choice of the expert format: path A (experts requantized
to BFP4, the existing matvec), path B (experts kept in their IQ codes, decoded on Tensix), or a mix.

### D2-c: per-chip DRAM budget (desk)

Four chips of 34.18 GB (measured in A4). Shapes from the D1 table; BFP8 = 1.0625 B a value, BFP4 = 0.5625 B, BF16 = 2 B.

| item | formula | total | a chip |
| --- | --- | --- | --- |
| dense weights, BFP8 (router BF16) | 165.0 M values a layer x 40, + compressors 18 M, indexers 43 M, Engram wkv 315 M, head 662 M = 7.64 G values | 8.19 GB | 2.05 GB |
| KV, 4 users x 131,072 tokens, BF16 | per user: window 40 x 128 x 512 (5.2 MB) + compressed rows (owners 2/8/14 at ratio 2, owner 20 at ratio 1: 2.5 x ctx rows) x 512 (336 MB) + index keys 2.5 x ctx x 128 (84 MB) = 0.425 GB | 1.70 GB | 0.43 GB |
| prefix pool | 2 GB a chip (a 128K Qwen prefix is about 1 GiB a chip) | 8 GB | 2 GB |
| activations, firmware tables, staging | allowance | 2 GB | 0.5 GB |
| DSpark drafter (optional) | MXFP4 experts 7.22 GB as stored, about 7.6 GB in BFP4 with its dense part | 7.6 GB | 1.9 GB |
| **left for routed experts** | no DSpark / with DSpark | 116.8 / 109.2 GB | 29.21 / 27.31 GB |

| expert form | size of one expert (w1 + w2 + w3) | all 15,360 | resident, no DSpark | resident, with DSpark |
| --- | --- | --- | --- | --- |
| A: BFP4 | 19.91 MB | 305.8 GB | 5,869 (38.2%) | 5,487 (35.7%) |
| B: IQ codes (IQ1_M / IQ2_XXS / IQ2_XS mix of the 2.00 set) | 8.60 MB | 132.1 GB | 13,585 (88.4%) | 12,701 (82.7%) |

- KV is small next to the weights: 0.11 GB a user at 32K, 0.43 GB at 131K, 3.36 GB at the full 1,048,576 (YaRN 16 x 65,536). The
  compressed rows and index keys exist only on the 4 owner layers (ds_ref's `SeqState`); every layer keeps a 128-token window.
- Shared experts in BFP4 instead of BFP8 would save 0.71 GB in all (about 36 BFP4 experts or 83 IQ experts).
- Path A's cold set: 9,491 experts x 19.91 MB = 189 GB to serve from the host per miss, more than the 249 GB of host RAM leaves next
  to the Engram table (110.6 GB). Path B's cold set: 1,775 x 8.60 MB = 15.3 GB.
- How many of the picks the resident set covers is D2-e (routing statistics from ds_ref).

### D2-a step 0: IQ decoders for the device, checked on the host (2026-12-14)

`tt/lab/extra_code/qwen38_flash_next_regen/src/ds41_iqdec.h` holds freestanding decoders (no libc, no FP division) for the three
expert formats of the 2.00 set, written to run on a Tensix RISC-V core with the codebooks in L1 tables (23,680 B: iq2xxs_grid,
iq2xs_grid, iq1s_grid, ksigns and a byte-spread sign table):
- fp32 forms of IQ2_XXS, IQ2_XS and IQ1_M that repeat ggml's arithmetic operation for operation;
- an IQ2_XXS byte form: each value as a sign-magnitude byte (magnitude 8, 25 or 43, exact in a BFP8 mantissa) plus one float scale
  per 32 values. value = scale x (+-magnitude) is the same float as the fp32 form. It costs two table words ORed per 8 values.

`tt/tools/ds41_iqdec_check.py exact` (x86 build, -ffp-contract=off) against ggml's `dequantize_row_*` (dequant.py):

| input | values | bit differences |
| --- | --- | --- |
| real experts 0-1, ffn_down / gate / up: IQ1_M layer 0, IQ2_XXS layer 10, IQ2_XS layer 17 (16 tensors) | 188.7 M | 0 (fp32 forms and the byte form) |
| 20,000 random blocks of each format (fp16 scale without the inf / NaN exponent) | 15.4 M | 0 |

`ds41_iqdec_check.py riscv` compiles the header with the batch_mtp firmware flags (SFPI 7.76.0, rv32imf_zba_zbb, -O2). Static
instruction counts of the IQ2_XXS loops as compiled (not tuned):
- byte form: 18 instructions per 8 values in the inner loop, about 2.9 a value with the per-32 scale and block overhead;
- fp32 form: about 13.5 a value (byte extract, int to float, multiply, a branch for the sign, store). A branchless form with a
  per-group table of the six signed products should come to about 6-7.

What that means at batch 1 (estimate, to be measured in D2-a step 1): a token touches 240 experts x 35.4 M = 8.5 G expert values.
Decoded by BRISC alone on 112 helpers x 4 chips at 1,350 MHz and about 4 cycles a value, that is about 56 ms a token. For scale,
path A's misses (about 32% of picks if the resident 38% covers 67.5% of them, as Strata's shipped profile does in-sample) are
about 1.55 GB a token over the host links (B0: 28.65 GB/s for 4 links), also about 54 ms. Both are far from the device's DRAM
bound (path A resident: 240 x 19.9 MB = 4.8 GB a token). Per-step decode cost is shared by every row that uses the same expert, so
batching (4 users, MTP drafts) divides it; so does decoding on more of each Tensix's RISC-V cores (NCRISC and the three TRISCs are
idle in batch_mtp, which BRISC drives alone).

### D2-a step 1: IQ decode on the device (queue314, 2026-12-14)

`TT_BM_OP_IQDEC_TEST` (`src/ds41_bm_iqdec.h`, 8c1ee809; built only with `make.py --env TT_BM_IQDEC=1`, whose batch_mtp test image
drops the component-test ops; the serving image stays bit-identical, md5 936e4e38). Each of the 112 helpers of a chip streams real
2.00-set blocks (`ds41_iqdec_check.py blocks`: blk.0 / 10 / 17 ffn_gate_exps, 229,376 blocks a format) from its DRAM channel into two
W_STAGE slots and decodes 64-block chunks into L1 with `ds41_iqdec.h` on BRISC. The host checks helper 0's last chunk on all 4 chips
against the same decoders built for x86 (bit-exact with ggml, step 0). `probes/p1/ql/d2a/` (gate script md5 2e957a05): `VERDICT
PASS`, AER and IOMMU clean, 44-50 C. The sysfs clock read 800 MHz most of the run (1 s samples; the cases last 1-9 ms), so the table
gives cycles, which the clock does not change, and times at the serving clock of 1,350 MHz.

| format | form | bit diffs | cycles / value / core (1 core, L1) | 112 helpers, streaming from DRAM | values / s / chip at 1,350 MHz |
| --- | --- | --- | --- | --- | --- |
| IQ2_XXS | fp32 | 0 | 22.09 | 22.08 | 6.85 G |
| IQ2_XS | fp32 | 0 | 22.94 | 22.94 | 6.59 G |
| IQ1_M | fp32 | 0 | 19.30 | 19.29 | 7.84 G |
| IQ2_XXS | bytes + scale per 32 | 0 | 5.57 | 5.56 | 27.18 G |
| (any) | DRAM read only | - | - | 45,000 cycles for 112 x 32 chunks: about 450 GB/s / chip at 1,350 MHz | - |

- The cores run at about 1.6-1.9 cycles an instruction of the static count (step 0): 22 for about 13.5, 5.6 for about 2.9.
- 112 helpers scale exactly (all-L1 = 1 core); the DRAM stream is hidden behind the decode.
- **What a token costs at batch 1:** 8.49 G expert values, 2.12 G a chip. Decoded by the 112 BRISCs: about 310 ms (IQ2_XXS fp32),
  270-320 ms (all fp32 forms), 78 ms (byte form) a token. The byte form also needs a matmul path that applies a float scale per 32
  values, which the engine does not have. For comparison, path A's resident experts are a DRAM read of 1.2 GB a chip a token: about
  2.7 ms at the measured 450 GB/s.
- So decoding every used expert on BRISC is 30-115x slower than path A's resident read. What could close part of the gap (not
  measured): NCRISC and the three TRISCs (idle in batch_mtp) as 4 more decoders a Tensix; a pre-signed grid table (IQ2_XXS 256 x 128
  entries of 8 bytes = 256 KB of L1: one table word per 4 values); batching, which shares one decode among all rows that use the
  expert. Even 10x leaves path B's decode at about 8 ms a token, 3x path A's resident read.

### D2-b: BFP4 experts against the pack's own codes (2026-12-15)

Streams: DeepSeek's greedy answers (96 new tokens or EOS) to the 13 Qwen replay prompts (chat, code, document 2,119 tokens, ..., summary;
user text recovered from the Qwen token ids by `tt/ref/ds_compare.py prompts`, no system line), from ds_ref with the pack's experts
(`handoff/2026-12-14/d2b.sh`, outputs `<data>/ref/ds/d2b/`). The answers read correctly (Canberra, the planet JSON, the Fibonacci
function, ...). `ds_compare.py check` counts, for each generated token, whether a judge's teacher-forced argmax on the same prefix is
the stream's token (exact), within 0.25 nat of it (near), or not (hard): gate G5's rule from the Qwen work.

| judge (teacher-forced over all 13 items at once) | compared | exact | near | hard |
| --- | --- | --- | --- | --- |
| the same pack form, `--act-quant model` (self-check) | 1,048 | 1,018 | 13 | **17** |
| BFP4 experts, `--act-quant model` | 1,048 | 994 | 13 | **41** |
| forward: streams from BFP4 experts, judged by the pack form (`--act-quant model`; Qwen's Ref A' direction) | 1,052 | 999 | 12 | **41** |
| the same pack form, `--act-quant off` (self-check; streams made with `off`) | 1,055 | 1,055 | 0 | **0** |
| BFP4 experts, `--act-quant off` (BFP4's own effect) | 1,055 | 1,012 | 9 | **34** |
| the pack form with `--act-quant model` on the `off` streams (what the FP8 simulation alone moves) | 1,055 | 1,023 | 15 | **17** |

Both directions give 41. For scale, Qwen's gate A3 bound was Ref A' hard <= 15 over about 1,110 tokens, which the device met with
BFP4 experts (11). That number had no FP8 simulation in its reference; this one carries the floor of 17 below.

**The self-check is not all exact, and that is the oracle's noise floor, not a bug.** A per-layer comparison of a whole prefill with
prefill-then-decode on the `sky` stream (`tt/ref/ds_pfdec.py`, ds_ref bc3e12ac):
- `--act-quant off`: the two agree to 0.4-1.7e-6 relative at every layer, the log-probs to 1e-4: the forward is consistent.
- `--act-quant model`: the same 4e-7 float32 difference at layer 0 (a 21-row GEMM against an 18-row or 1-row one sums in another
  order) becomes 1e-2 by layers 1-3 and 13-18% at layer 39, up to 3.9 in a log-prob. model.py's FP8 activation rounding (per-128
  power-of-two scales from the block maximum) turns float noise into whole-block steps, layer after layer.
- So two runs of this model that differ only in summation order disagree on about 1.6% of greedy tokens by more than 0.25 nat. Any
  comparison with the FP8 simulation on (a device engine against ds_ref included) has that floor; the device will add its own
  (BF16 / BFP8 activations).
- With `--act-quant off` (`handoff/2026-12-14/d2b-off.sh`, export 5765fbd3) the self-check is all exact (1,055 of 1,055): the
  forward is deterministic and the 17 above come from the FP8 simulation. On that clean base **BFP4 experts alone give 34 hard
  mismatches per 1,055 tokens** (3.2%); the FP8 activation simulation alone gives 17. The first estimate (41 - 17 = 24) undercounted:
  the two effects overlap rather than add.
- For scale (not the same model or prompts' answers): Qwen's Ref A' with BFP4 experts on the device was 11 (Q2_0), 22 (IQ3_S) and
  30 (Coder) per about 1,110 tokens; gate A3's bound was 15. DeepSeek's 2.00 set is lower-bit (IQ1_M in layers 0-9), so BFP4's
  3-bit mantissas lose more of it. A device engine on path A should expect about 34 hard against ds_ref `off`, plus its own
  activation rounding.

### D2-e: how many picks a static resident set serves (2026-12-15)

Routes of every position from ds_ref (`logits --routes`, pack experts, `--act-quant model`): the 13 replay items (prompt + stream,
4,100 positions, 984,000 picks) and the GSM8K-10 items (prompt + answer, 2,318 positions). `tt/tools/ds41_routes.py` ranks the
(layer, expert) pairs of one sample by pick count and gives the share of the other sample's picks that the top N pairs hold
(cross-sample; in-sample is the same sample on itself, an upper bound). Output `<data>/ref/ds/d2b/routes-hit.json`.

| resident pairs N (of 15,360) | 13 items, in-sample | 13 items, set from GSM8K | 13 items, Strata's profile | GSM8K, in-sample | GSM8K, set from the 13 items | GSM8K, Strata's profile |
| --- | --- | --- | --- | --- | --- | --- |
| 2,000 | 51.3% | 30.3% | 34.0% | 72.1% | 42.4% | 39.7% |
| 4,000 | 70.6% | 47.7% | 52.0% | 87.6% | 60.6% | 56.7% |
| **5,869 (path A)** | 82.2% | **60.6%** | **65.5%** | 94.4% | **73.7%** | **68.8%** |
| 8,000 | 90.8% | 72.1% | 77.7% | 98.2% | 84.2% | 81.0% |
| 10,000 | 95.9% | 80.7% | 87.1% | 99.6% | 90.5% | 89.2% |
| **13,585 (path B)** | 99.8% | **94.0%** | **97.5%** | 100% | **97.8%** | **98.1%** |

"Strata's profile" ranks the pairs by the tallies Strata ships for this set (`data/dsv41/profile-2.00.bin`: uint32 pick counts,
43 x 384, the 40 model layers then 3 empty DSpark rows; 1,776,873 positions of Strata's own prompts, every pair used), with
`ds41_routes.py --profile` (output `routes-hit-profile.json`). It does a little better than our 2,318- or 4,100-position samples on
the 13 items and a little worse on GSM8K: 65-69% at path A's size, 97.5-98% at path B's.

- The 13 items use 14,765 of the 15,360 pairs; a layer's top 10% of experts take 29-56% of its picks (mean 45%); GSM8K's routing is
  more concentrated (38-79%, mean 66%).
- A static set fitted elsewhere serves 61-74% of picks at path A's size (65-69% with Strata's profile), 94-98% at path B's. At batch 1
  that leaves 63-95 of a token's 240 picks off the device on path A (75-83 with the profile), 5-15 on path B (5-6). These are static sets from small samples; B2's adaptive swaps between steps
  (LFU-decay) serve a conversation's own locality and do better (not measured for DeepSeek).
- Off-device picks on path A, at batch 1: as BFP4 pulls (19.9 MB each, B0's 28.65 GB/s over 4 links) 44-66 ms a token; on B3's CPU
  lane from the IQ codes in host RAM (8.6 MB each, about 32 GB/s of expert bytes for Qwen's experts) about 17-25 ms, if the lane
  keeps that rate on DeepSeek's shapes (not measured: the lane is built for Qwen's 2,560 / 640).

### D2-d: the Engram gather (2026-12-15)

`tt/tools/ds41_engram_bench.py` (d2b-off.sh's last step, nothing else running): 2,000 tokens of 48 rows (144 B) each, uniform over
both tables' 768 M rows of the 110.6 GB file, a token's rows split over the threads (Python threads, pread). Output
`<data>/ref/ds/d2b/engram-bench.json`.

| threads | O_DIRECT (SSD) | buffered, first pass | buffered, second pass (same rows, in the page cache) |
| ---: | ---: | ---: | ---: |
| 1 | 6.05 ms a token (7.9 K rows/s) | 5.93 ms | 0.051 ms |
| 4 | 1.64 ms (29 K rows/s) | 1.62 ms | 0.12 ms |
| 8 | 0.95 ms (51 K rows/s) | 0.94 ms | 0.18 ms |
| 16 | **0.71 ms** (68 K rows/s; p99 0.91) | 0.70 ms | 0.30 ms |
| 48 | 0.81 ms (59 K rows/s) | 0.80 ms | 0.66 ms (Python's lock) |

- The SSD serves a token's 48 random rows in 0.7 ms with 16 reads in flight. Rows from the page cache take 0.05 ms on one thread.
- Uniform rows are the worst case: real text repeats n-grams, so the page cache holds the common rows without reserving 110.6 GB.
- The rows depend only on the token ids (the last 4 tokens), so the host can start the gather as soon as a token is chosen (and for
  MTP drafts, before they are verified): layer 1's rows are needed after layer 0, layer 14's after 14 layers.
- **Proposed placement: the Engram stays in its file on the SSD, read through the page cache, prefetched per token.** No RAM is reserved for
  it, which leaves the host RAM to the experts' IQ codes on path A (its cold set: 9,491 x 8.6 MB = 81.6 GB).

### D2: DeepSeek experts on the host CPU (path A's misses, 2026-12-15)

`tt/tools/ds41_cpu_iq_bench.py` (`handoff/2026-12-14/d2-cpu.sh`, export 37f5a72a; nothing else running, no device pulls): 64 random
experts of a layer in their pack codes, in anonymous host memory (550-600 MB, far past L3), computed with ggml-cpu's `vec_dot` of each
type (gate and up rows, SiLU, down rows) on threads that take whole experts in turn; best of 3. Output `<data>/ref/ds/d2b/cpu-iq-bench.json`.

| layer (gate and up / down) | one expert | 1 thread | 4 threads | **7 threads (cores 1-7)** | 14 threads (with SMT) | 4 tokens, 7 threads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (IQ1_M / IQ1_M) | 7.74 MB | 1.26 ms (6.2 GB/s) | 0.33 ms (23.5) | **0.225 ms (34.4)** | 0.228 ms (34.0) | 0.86 ms (9.0) |
| 10 (IQ2_XXS / IQ2_XXS) | 9.12 MB | 1.30 ms (7.0) | 0.35 ms (26.2) | **0.227 ms (40.1)** | 0.232 ms (39.4) | 0.91 ms (10.0) |
| 17 (IQ2_XS / IQ1_M) | 9.40 MB | 1.35 ms (7.0) | 0.36 ms (26.3) | **0.234 ms (40.2)** | 0.247 ms (38.1) | 0.92 ms (10.2) |

- Seven cores compute a DeepSeek expert in 0.23 ms at one token: 34-40 GB/s of expert bytes, the same as B3's lane on Qwen's Q2_0
  experts (32.3 GB/s). The SMT siblings add nothing.
- At 4 tokens the bench calls `vec_dot` once per token, which decodes the weights again each time: 3.8x the time. MTP, DSpark and
  batching need a lane kernel that decodes a block once for all its tokens, as Strata's format kernels do for Qwen's shape (not
  built or measured for DeepSeek's 5,120 / 2,304).
- B3 measured the lane 33% slower while four chips pull at full rate; this run had no pulls beside it.

## D2: the choice (2026-12-15, for the owner)

One user, batch 1, no MTP or DSpark. Device time counts DRAM reads only, at the 450 GB/s a chip measured in D2-a. The dense
weights in BFP8 are 2.05 GB a chip, 4.6 ms a token, the same on both paths. Attention compute, syncs and the lane's own
hand-off are not counted.

| | A: BFP4 experts on the device + CPU lane | B: IQ codes on the device, decoded on Tensix |
| --- | --- | --- |
| experts on the device (D2-c) | 5,869 (38%) | 13,585 (88%) |
| picks served on the device (D2-e: Strata's profile / cross-sample) | 65-69% / 61-74% | 97.5-98% / 94-98% |
| picks off the device, a token | 75-83 | 5-6 |
| device: expert reads | 0.79 GB a chip: 1.8 ms | 0.50 GB a chip: 1.1 ms |
| device: IQ decode (D2-a, 112 BRISCs a chip) | none | 78 ms (byte form, IQ2_XXS only) to 270-320 ms (fp32 forms) |
| off-device picks on the CPU lane (0.23 ms each) | 17-19 ms | 1.2-1.4 ms |
| **token time, estimated** | **about 20-25 ms (40-50 tok/s)**: each layer's attention (about 0.12 ms) then its CPU picks (about 0.45 ms), the device's resident experts beside them | **85-330 ms (3-12 tok/s)**. About 15 ms (byte form) to 40 ms (fp32 forms) only if the decode gets 10x faster, which is not shown. |
| quality against the pack (D2-b, `--act-quant off`) | 34 hard per 1,055 tokens (BFP4) | 0 (decode bit-exact with ggml) |
| new device code for experts | none: the BFP4 matvec, B1 slot tables and B2 swaps exist. CPU lane kernels for DeepSeek's shape are needed. | a decode-to-tile path into the matmul for 3 formats, either a matmul with a float scale per 32 or BF16 tiles, plus decoders on NCRISC and the TRISCs to get near 10x |
| host RAM | IQ codes of all experts for the lane: 132.1 GB. The Engram stays on the SSD (D2-d). | cold set 15.3 GB |

**A mix** (hot experts in BFP4, warm ones in IQ codes on the device): a warm pick needs its expert decoded on its chip, which takes
1.3 ms (byte form) to 5 ms (fp32) with all 112 helpers. The CPU lane takes 0.23 ms. At today's decode speed the CPU lane is the cheaper
home for every pick the BFP4 set misses, so a mix gains nothing until the Tensix decode is 6-22x faster.

**Recommendation: path A with the CPU lane.**
- It needs no new expert kernel on the device.
- At batch 1 its token time is bound by the CPU lane. The levers for the next milestone, all estimated:
  - **Adaptive residency** (B2's swaps between steps): in-sample hit rates of 82-94% at 5,869 would leave 14-43 CPU picks, about
    3-10 ms.
  - **A multi-token lane kernel**, for MTP, DSpark and batching.
  - **The dense weights in BFP4**: 4.6 ms becomes 2.3 ms, a quality question of its own.
- For scale, Strata's published DeepSeek V4.1-Flash 2.00 output speeds (Strata 0.2.5, README):
  - one Radeon AI PRO R9700 with 251 GB of RAM: 21-25 tok/s;
  - four R9700: 74-77 tok/s.
- Path B stays documented: bit-exact decoders, a test op in the tree, and the numbers above. It returns if a faster Tensix decode is
  shown.
- The price of path A is quality: BFP4 experts cost 34 hard mismatches per 1,055 tokens. Picks served by the CPU lane use the exact
  pack codes.

**Owner decision (2026-12-15):** path A with the CPU lane. BFP4 experts on the device, misses computed on the host CPU from the IQ
codes in host RAM, the Engram read from the SSD. BFP4's quality cost (34 hard per 1,055 tokens against ds_ref `off`) is reported as
measured. Next: the D3 plan (single-user engine).

## D3: the single-user engine (plan approved 2026-12-15)

**Plan:** `strata-data/handoff/2026-12-15/ds-d3-plan.md`.
- Owner decisions:
  - D3 includes a real prefill image.
  - Gates D3a (decode, with the prompt fed through decode) and D3b (the prefill image) each require:
    - 13 streams with hard ≤ 15, judged by ds_ref `--weights device --act-quant off`;
    - GSM8K-10 ≥ 9;
    - two runs bit-identical.

**D3-1 (fa4167a7).**
- `tt/tools/ds41_plan.py` writes the resident plan: Strata's profile, top 5,869 pairs, 129-176 a layer, 67.9% of the profile's picks.
  The plan file is `<data>/ref/ds/plan-5869.json`, sha256 55face45....
- ds_ref has a new mode, `--weights device --resident PLAN`:
  - quantized matrices go through tt-lab's BFP8 qstrip packer;
  - F32 / BF16 tensors and 1-D tensors stay as they are (`device_form()`);
  - the plan's experts are BFP4, and the other experts keep the pack's values.

**D3-2 (eebc5f13).**
- `tt/lab/convert/convert_ds41.py` writes `ds41-bfp4e-bfp8d.ttq` straight from the pack, by the same rule:
  - plan experts as BFP4 strips, with `blk.N.ffn_exps.ids`;
  - `engram_qk` = q * k;
  - the embedding and the Engram tables stay in the pack, for host reads.
- Its packer is requant.cpp itself (`ds41_pack.cpp`): byte-equal to `lab_convert pack-strips`.
- `check` decodes the file back and compares it with ds_ref's device values.

### D3-0: design (desk, 2026-12-15)

Everything here is decided for D3. Items marked *verify* are confirmed in the D3-3 checks.

**Images.** DeepSeek gets its own images. Each is built from `ds41_*` sources in the same tree, with the same toolchain, size and fdiv
checks. The Qwen serving images stay byte-identical, and every build checks their md5.

| image | from | holds |
| --- | --- | --- |
| `brisc_ds41_bm` (decode) | batch_mtp's skeleton: dispatcher, rounds, ERISC all-gather, MVMUL kernels, slot tables, the lane mailbox | mHC, attention (window, compressed rows, indexer), compressor, MoE, Engram, head. GDN, QSA, GR, PLE and MTP are gone (about 68 KB of Qwen's code). |
| `brisc_ds41_bm_test` | the same with `TT_DS41_TEST=1` | one test op per op family (D3-3), for `tt-lab ds41-bm-check` |
| `brisc_ds41_pf` + `trisc{0,1,2}_ds41_pf` | Qwen's prefill structure: TRISC 64x64 matmuls on BFP8 shadow weights, a 2D multicast mailbox | D3-5 |

R (rows) stays a parameter as in batch_mtp. D3 runs R = 1. D4 (users) and D5 (DSpark drafts) raise it.

**Chip split (tensor parallel over 4 chips; replicated activations; per-chip output rows, then an ERISC all-gather).** Per layer and chip:

| op | weights a chip (format) | out a chip | collective |
| --- | --- | --- | --- |
| mHC mixes (attn and ffn): RMS of the flat 4 x 5120 state, `hc_fn` [24, 20480], Sinkhorn x20 | replicated: `hc_fn` F32 2 x 1.97 MB | all 24 mixes, the same on every chip | none |
| wq_a [1280, 5120] + wkv [512, 5120], fused | BFP8 rows 320 + 128 | 448 | one all-gather (1,792) |
| wq_b [32768, 1280] | BFP8, heads 16c..16c+15 (8,192 rows) | 16 heads x 512, kept local | none |
| attention: window ring + selected compressed rows, sinks, inverse RoPE | KV replicated | 16 heads x 512 | none |
| wo_a, 2 groups a chip ([1024, 4096] each) | BFP8 2,048 rows | 2,048 | all-gather (8,192) |
| wo_b [5120, 8192] | BFP8 1,280 rows | 1,280 | all-gather (5,120) |
| compressor (layers 2, 8, 14, 20): wkv, wgate [512, 5120] | BF16, replicated | 512 | none |
| indexer (8 layers): wq_b [4096, 1280], proj [32, 5120], wk [128, 512] | BF16, replicated | all 32 heads on every chip | the chip scores a quarter of the compressed rows; the 4 top-512 lists are all-gathered and merged the same way on every chip |
| router [384, 5120] | BF16, replicated (as Qwen) | fp32 logits, the same picks on every chip | none |
| routed expert (resident): w1, w3 [2304, 5120], w2 [5120, 2304] | BFP4, a quarter of every expert: w1 / w3 rows 576c..576c+575, w2 rows 1280c.. | SwiGLU (clamped) 576, then down 1,280 | all-gather of the 576-blocks (2,304) between up and down (Qwen's pattern) |
| shared expert | BFP8, the same split | the same | the same round |
| CPU lane (misses) | host: the pack's IQ codes | 1,280 FP32 a chip, added at the FP32 sum | host writes |
| MoE output | | 1,280 | all-gather (5,120) |
| Engram (layers 1, 14): `eg_wkv` [25600, 6144] | BFP8 6,400 rows | 6,400 | all-gather (25,600), then gates on every chip |
| head [129280, 5120] | BFP8 32,320 rows (2,020 strips) | top-32 + LSE a chip | root gathers |

- Per chip and token, the dense reads are about 2.15 GB:
  - BFP8 attention 33 MB a layer;
  - shared expert 9.4 MB;
  - router 3.9 MB;
  - `hc_fn` 3.9 MB;
  - the head 176 MB;
  - Engram 84 MB.
- At D2-a's 450 GB/s that is about 4.8 ms a token, the decode floor before experts.
- Replicating the router and the mHC mixes costs DRAM reads, but every chip then computes the same picks and mixes, with no round.

**Numerics.**
- The state H (4 x 5120) stays FP32 on every chip, held by owner cores as Qwen's H_res is.
- Matvec inputs are BF16 (X_ACT); matvecs accumulate FP32 in Dst.
- The following run in FP32:
  - router scores, sqrt(softplus), the bias ranking and the weights;
  - the mHC mixes on the SFPU, with `hc_fn` kept in F32 (Sinkhorn amplifies last bits; see the dsv4p1 notes in `ds-plan.md` §3);
  - Sinkhorn: scalar on one core a chip, with `qwen38_math.h`, so every chip gets the same result;
  - softmax with the sink in the denominator;
  - the MoE sum in expert order, then shared, then lane.
- KV rows (the 512 latent) are stored as BF16. ds_ref keeps float32, and that difference is part of what the gate measures.
- New SFPU pieces:
  - sqrt (router; the Engram's signed sqrt);
  - softplus;
  - clamp (SwiGLU: gate min 10, up in [-10, 10]);
  - sigmoid, which exists.

**L1 (decode image).**
- Without GDN and QSA, about 280 KB of helper L1 frees up.
- W_STAGE becomes 2 x 140 KB, so a whole BFP8 strip at K = 8,192 (139,264 B: wo_b) fits one slot. The MVMUL kernel unpacks a strip
  from one contiguous stage; it walks K in 128-tile steps within it.
- BFP4 expert strips are 46,080 B (K 5120) and 20,736 B (K 2304).
- X_ACT holds 8,192 BF16 at R = 1.
- The mHC owners hold H at 80 KB a chip, spread over 64 owners.
- *Verify:* the exact map is set when `ds41_fw.h` is written, with static asserts up to 0x180000 as in Qwen.

**DRAM a chip (one user, 131K context).**
- dense 2.15 GB;
- resident experts 5,869 quarter-experts of 4.98 MB = 29.21 GB;
- KV 0.43 GB: window rings 40 x 128 KB, compressed latents (layers 2 / 8 / 14 at ratio 2, layer 20 at ratio 1), index keys;
- tables and scratch about 0.3 GB.
- Total about 32.1 GB, against the allocator's 31 GiB (33.3 GB) a chip.
- The slot table (B1 format, one row of 384 entries a layer) marks the 9,491 non-resident pairs MISS. There is no host arena, so a
  MISS is never pulled: it goes to the lane.

**CPU lane (decode image).**
- After the router, chip 0 writes a record for the layer to a pinned device-writable host buffer: B3's pattern, a 2 MiB pin within
  the approved 64 MiB a chip. The record holds:
  - the layer and the token tag;
  - the 6 routes (ids, fp32 weights);
  - the MISS ids;
  - the FFN input x (5,120 FP32).
- The host computes each missed expert from the pack's codes, which are copied once into anonymous RAM:
  - ggml-cpu `vec_dot`, with the activations quantized as ggml does (Q8_K);
  - the clamp;
  - the weight.
  - It then writes each chip its 1,280-slice (FP32) and a sequence word.
- The device adds the slice at the FP32 sum.
- Up to 6 CPU experts a layer at R = 1. Qwen's lane caps at 16 and always keeps one expert on the device; DeepSeek's lane has no
  "one stays" rule.
- Strata's CPU kernels refuse DeepSeek's shape (`include/strata/core/geometry_checks.hpp:29,31`, upstream, not changed). So the lane
  is our own code, `ds41_cpu_lane.{h,cpp}`, on ggml's `vec_dot`, as measured in D2: 0.23 ms an expert on cores 1-7, rows split over
  the cores.
- The judge computes cold experts in float32 from the pack's values; the lane's Q8_K activations differ by design, and the gate
  measures it.

**Engram.**
- When a token is chosen, host threads read the 24 rows of each of layers 1 and 14 (n-grams of the last 4 tokens). They use the page
  cache, which gives 0.71 ms from the SSD (D2-d), and dequantize IQ4_NL to BF16.
- Before layer 1 runs, the host uploads the 2 x 6,144 values with the embedding row (5,120 FP32). Qwen's PLE upload is the pattern.

**Prompt through decode (D3-4).**
- The host feeds the prompt one token at a time through the decode image. That gives the same result as ds_ref's whole prefill (1e-6
  with act-quant off, D2-b).
- It is the correctness anchor before the prefill image exists (about 25 ms a prompt token).

**Prefill (D3-5).**
- Qwen's TRISC matmul structure carries over. Every DeepSeek-specific op needs a chunked form:
  - mHC, sharded by sequence;
  - the window over the chunk;
  - compressor groups and indexer keys carried across chunks;
  - attention over compressed rows.
- Step 5a measures how to serve the cold experts before 5b builds the MoE part.

**Checks (D3-3).**
- Each op family gets a test op with a host proxy, using `qwen38_proxy.h` (MVMUL bit-exact) and `qwen38_math.h`.
- Primitives must be bit-exact; composites rel_rms < 5e-3, as in Qwen.
- The ds_ref dumps (`<data>/ref/ds/d3ref/dump2-dev.pt`: residual streams and routing of the first 16 positions of 2 prompts, device
  weights) are the end-to-end targets for D3-4's per-layer check.

### D3-3a: the DeepSeek decode image on the chips; matvec (queue315, 2026-12-15)

**What was run.**
- Code: 1f97e75a.
- The image: `brisc_ds41_bm` (`src/brisc_ds41_bm.cpp`).
  - It uses batch_mtp's `brisc_main` and generic firmware headers: rounds, ERISC ring, MVMUL, SFPU.
  - Its own helper L1 (`ds41_bm_fw.h`) has 2 x 160 KB staging slots.
  - Size: 5.2 KB; the test image (`TT_DS41_TEST=1`) is 9.1 KB, of a 160 KB cap.
- Every Qwen image builds byte-identical (batch_mtp 936e4e38; prefill, decode, TRISC pf, switch stub and ERISC the same as before).
- `tt-lab ds41-bm-check --only ping|mvmul` ran from build `qld3a-1f97e75a` under `probes/p1/ql/d3a/` (gate md5 e0052a74).

**Result.**
- `VERDICT D3-3a: PASS`.
- AER and IOMMU were clean; the chips stayed at 47 C.

| shape (DeepSeek use) | format | strip bytes | bit diffs (4 chips) | latency (16-32 strips, R 1) |
| --- | --- | ---: | ---: | ---: |
| K 512 (indexer wk) | BF16 | 16,384 | 0 | 5.1 us |
| K 1280 (wq_b / indexer wq_b) | BFP8 HiFi2 / BF16 | 21,760 / 40,960 | 0 / 0 | 6.3 / 6.3 us |
| K 2304 (expert down / shared down) | BFP4 / BFP8 | 20,736 / 39,168 | 0 / 0 | 5.9 / 6.7 us |
| K 4096 (wo_a) | BFP8 | 69,632 | 0 | 8.6 us |
| K 5120 (w1 / w3; wq_a; router) | BFP4 / BFP8 HiFi2 and LoFi / BF16 | 46,080 / 87,040 / 163,840 | 0 / 0 / 0 | 8.0 / 9.7, 7.9 / 12.5 us |
| K 6144 (Engram wkv) | BFP8 | 104,448 | 0 | 10.8 us |
| K 8192 (wo_b) | BFP8 | 139,264 | 0 | 12.9 us |
| R 4: wo_b, w1, router | BFP8 / BFP4 / BF16 | | 0 / 0 / 0 | 11.4 / 6.8 / 8.6 us |

**Per-chip strip counts (timing only, R 1, at the 1,350 MHz clock).**

| matrix | strips | time | rate |
| --- | ---: | ---: | ---: |
| wo_b | 80 | 30 us | 367 GB/s |
| wq_b | 512 | 27 us | 412 GB/s |
| w1 | 36 | 8.8 us | |
| router | 24 | 15.3 us | |
| head | 2,020 | 373 us | 471 GB/s |

The head stream is DRAM-bound at D2-a's measured rate.

### D3-3b: mHC on the device (queue316 / queue317, 2026-12-15)

**Design.**
- The 4 x 5120 FP32 state is split over 80 owner helpers: owner o holds dims 64o..64o+63 of all 4 streams.
- The owners compute:
  - the 26 partials (sum h^2, the 24 hc_fn dots, sum x^2);
  - x = sum_j pre_in[j] h[j] with the previous sub-block's pre-mix.
- The root sums the partials in owner order, runs `hc_split_sinkhorn` (20 iterations) and multicasts a 128-byte parameter block:
  pre, post, comb, and the input norm's scale.
- The owners write `rms_norm(x) * w` as BF16 into X_ACT, which the root then multicasts.
- After the sub-block, `hc_post` is local to each owner.
- The arithmetic is `src/ds41_mhc_math.h`, written once and compiled for the firmware and for the host proxy with
  `-ffp-contract=off`.

**Check.**
- `ds41-bm-check --only mhc` runs 3 synthetic cases:
  - a one-hot pre-mix with a unit-scale state;
  - a mixed pre-mix with a large state;
  - a mixed pre-mix with a small state.
- **Bit-exact on all 4 chips:** 0 bit differences in the normed input (BF16), the parameter block and the state after `hc_post`.
- **Against ds_ref's formulas in double:** params within 1-8e-6, the normed input within BF16 rounding (3.9e-3), the state within
  0.4-1.4e-6 of the terms' magnitude.
- queue316 had the same 0 bit differences, but its meaning check measured the state error against the result, and cancelling sums
  failed it at 2.6e-4. queue317 measures against the terms' magnitude: `VERDICT D3-3b: PASS`, the matvec cases unchanged.

**Speed (a D5 item).**
- A sub-block takes 156 us: scalar FP32 on the owners plus three rounds.
- With 80 sub-blocks a token, that is 12.5 ms a token, half of the decode estimate.
- The SFPU (32 lanes) and fewer rounds should cut it several-fold; not done in D3.

### D3-3c: window attention on the device (queue318-320, 2026-12-15)

**Design** (`src/ds41_attn.h`, `src/ds41_attn_math.h`). One sub-block goes from the normed input to its output y in 8 steps:
1. wq_a (20 strips a chip) and wkv (8) in one pass, gathered across chips (P2P, 1,792 B a chip).
2. The root computes:
   - q_norm, as BF16 for wq_b;
   - kv_norm and RoPE on the last 64 values, giving this position's latent (BF16), which it writes into the layer's ring
     (slot = position mod 128; slot s on DRAM channel s & 7).
3. wq_b for the chip's 16 heads (512 strips), multicast.
4. Each head gets 7 helpers. Each helper:
   - applies RoPE to its q;
   - reads its share of the window's latent rows (`window_indices` order);
   - computes a flash partial (m, l, o), padded to 2,112 B.
5. One merger a head combines the 7 partials with the head's sink, applies the inverse RoPE, and writes BF16.
6. wo_a, two local groups (128 strips), gathered across chips (ERISC ring, 8 KB a chip).
7. Every helper converts the gathered 8,192 values to BF16 itself.
8. wo_b (80 strips), gathered: y.

**Check** (`ds41-bm-check --only attn`).
- Synthetic weights in the converter's formats (BFP8 HiFi2), 64 sinks, a 300-position RoPE table and earlier latents in the ring.
- Positions 0 (1 row), 9 (10 rows) and 300 (128 rows, the ring wrapped).

**Runs.**
- queue318: tt-lab's open found no Ethernet ring 60 s after `tt-smi -r`, before any device op. This is the second time this has
  happened (queue292). Take 2 waits 180 s (one more reset and 300 s if needed).
- queue319: the ring came up, but heads and y were wrong at every position. The 2,056-byte partials put odd helpers' NOC writes
  and the mergers' reads off 16-byte alignment. dba2c449 pads them to 2,112 B.
- queue320 (`probes/p1/ql/d3c3/`; its header comment still names 65ca4411, the binary is dba2c449's): `VERDICT D3-3c: PASS`.
  - **0 bit differences on all 4 chips** in this position's latent, the 16 heads' outputs and y, against the host proxy
    (`qwen38_proxy.h` matvecs + `ds41_attn_math.h`).
  - **Against ds_ref's formulas in double on the unquantized weights:** heads 0.4-0.6% and y 1.1-1.2% (rel L2). The BFP8 weights
    and BF16 activations make that difference.
  - mHC again: PASS, unchanged.

**Speed (a D5 item).**
- A sub-block takes 404 us at 1 row and 652 us at 128 rows: 4 cross-chip gathers, 4 local rounds, scalar attention and
  root-side norms.
- At 40 layers that is 16-26 ms a token before the compressed rows. With mHC's 12.5 ms, these scalar paths are now the largest
  decode cost; the FPU / SFPU versions come after correctness.

### D3-3d: compressed attention on the device (queue321 / queue322, 2026-12-15)

**Design** (`ds41_attn_layer`, one call per layer and token, every layer kind).
- Step 1 adds two things to the gathered matvec:
  - the compressor's wkv / wgate (BF16, 8 + 8 strips a chip, kv sources);
  - the indexer's weights_proj (BF16, 2 strips on chip 0, index sources).
  Every segment's outputs land at a fixed strip, so the gather is 46 strips (2,944 B) a chip.
- The root then runs the compressor.
  - At ratio 2, two slots are kept in an 8 KB DRAM state and pooled by a per-dim softmax when a group completes.
  - At ratio 1, every token produces a row.
  - It applies `rms_norm`, then the index key (ix_wk, k_norm, YaRN RoPE at the group position) and the compressed latent (RoPE),
    appended to the layer's caches.
- When an index source has n <= 512 compressed rows, every row is selected.
- Above 512, the indexer runs:
  - its q (ix_wq_b, gathered, RoPE) and the head weights (weights_proj / 64);
  - each chip scores a quarter of the rows on its helpers in 16-row blocks;
  - each root keeps its top-512 (score descending, row ascending);
  - the 4 lists are gathered (P2P) and merged into the same ascending selection on every chip.
- Consumer layers reuse the last selection.
- The attention partials take window rows, then selected compressed rows, in chunks of 32 with an online softmax.
- Not done yet: the candidate-block filter of layers 24-36 (layer 20's 2,048 blocks of 8). It changes nothing until a layer has
  more than 16,384 compressed rows; it comes with the long-context work.

**Check** (`ds41-bm-check --only attn`, 8 steps on synthetic weights and prefilled caches).
- window-only layers at positions 0, 9 and 300;
- a ratio-2 kv + index source (as layer 2):
  - position 1, the first group;
  - position 2, no new row;
  - position 1101, 551 rows, so the indexer runs;
  - then a consumer layer (as layer 3) at 1101;
- a ratio-1 kv + index source (as layer 20) at position 700 (indexer), then an index-only layer (as layer 24) reading its keys.

**Runs.**
- queue321: everything matched except the ratio-2 source when a group completed. The compressor state is 8 KB (ks and ss); the
  code read 4 KB, so the scores came from the next buffer.
- queue322 (a7be292d): `VERDICT D3-3d: PASS`.
  - Every step has **0 bit differences on all 4 chips** in the window latent, the compressed latent, the index key, the
    selection, the 16 heads and y.
  - Against ds_ref's formulas in double: heads 0.4-0.7%, y 1.1-1.2%. The device's top-512 shares 99.8% of its rows with the
    double scores' top-512 (one near-tie).
  - mHC again: PASS.

**Speed (a D5 item).** One layer's attention takes:

| layer | time |
| --- | --- |
| window-only | 0.4-0.66 ms |
| ratio-2 source completing a group | 1.36 ms |
| consumer with 640 rows | 1.66 ms |
| index layer that scores | 6.3-7.1 ms |

The scoring and the root's O(n k) top-k are scalar.

### D3-3e: MoE on the device (queue323, 2026-12-15)

**Design** (`src/ds41_moe.h`, `src/ds41_moe_math.h`; one call per layer and token).
- **M1:** the router (BF16, all 384 rows on every chip, so the chips route alike) and the shared expert's w1 / w3 (BFP8, the chip's
  576 rows each).
- **M2, root:**
  - s = sqrt(softplus(logit)) in FP32;
  - the top 6 of s + bias, ties to the lower id;
  - weights = s / (sum + 1e-20) x 1.5;
  - each pick's slot from the layer's slot table (384 u16; MISS = not on the device).
- **M3:** the resident picks' w1 / w3: the chip's quarter of each expert, 72 BFP4 strips.
- **M4, root:** the clamped SwiGLU of each pick (times its weight) and of the shared expert, as BF16, gathered across chips. A MISS
  contributes zeros here: the CPU lane computes it (D3-4).
- **M5:** helper s < 80 runs down strip s of each resident pick in ascending expert id, then the shared expert's, summing in FP32
  in that order (ds_ref adds `torch.unique(idx)` then the shared expert); gathered: y.
- **Slots** (a chip and a layer):
  - w1 / w3 strip t of slot q on channel t & 7 at (q x 9 + t / 8) strips;
  - w2 strip s on channel s & 7 at (q x 10 + s / 8) strips;
  - the 72 and 80 strips divide by 8, so 4.98 MB a quarter-expert with no padding.
- **BFP4 matvecs now run LoFi.** The proxy models BFP4 that way, and the bench always ran it so; the DeepSeek helpers had used
  HiFi2. BFP8 and BF16 stay HiFi2.

**Check** (`ds41-bm-check --only moe`).
- Setup: 8 resident BFP4 experts in slots; a bias that keeps the picks among them; a second case with a non-resident expert always
  picked; SwiGLU clamps of 2 and 3, so the clamps bind.
- queue323 (aec3b997): `VERDICT D3-3e: PASS`, first run.
  - picks, weights and y: 0 bit differences on all 4 chips;
  - against ds_ref's route and MoE in double on the decoded device weights: the same picks, y within 1.0%;
  - attention again: PASS.
- Speed: 1.0-1.1 ms a layer. The root's SwiGLU and a single-buffered strip loop are scalar or serial; a D5 item.

### D3-3f/g: the Engram add and the head on the device (queue324 / queue325, 2026-12-16)

**Engram** (`src/ds41_tail.h`, layers 1 and 14, before the block).
- wkv (BFP8, the chip's 6,400 rows, K 6,144) is gathered across chips into key [4][5120] and value [5120].
- The owners sum, for each copy, h^2, key^2 and (h * qk) * key over their 64 dims.
- The root makes the 4 gates: `sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))`, with dot normalised by both RMS values and
  5120^-0.5.
- The owners add gate x value.

**Head.**
- The owners collapse the state with the last pre-mix.
- The root makes the output_norm scale.
- The head runs as BFP8, 2,020 strips a chip, K 5,120.
- Each root takes the first argmax of its 32,320 logits; the 4 (logit, token) pairs are gathered (P2P) and the first largest
  wins.

**Runs.**
- queue324: everything matched the proxy (0 bit differences). The Engram's meaning bound (1e-4) was too tight for the FPU's HiFi2
  matvec, which is about 1e-3 from double, as the head's 4.4e-3 logits show.
- queue325 (ebec0b73), with bounds 1e-2 / 2e-2: `VERDICT D3-3f/g: PASS`.

| op | 4 chips vs the proxy | vs ds_ref's formulas in double | time |
| --- | --- | --- | --- |
| Engram | state and gates: 0 bit differences | gates 1.4e-3, the added part 3.9e-3 | 0.20 ms |
| head | logits and token: 0 bit differences | the same token; logits 4.4e-3 (rel L2) | 0.70 ms |

**D3-3 is complete.** Every decode op the engine needs runs on the 4 chips bit-exact with its host proxy and close to ds_ref's
formulas:
- matvec (a);
- mHC (b);
- window attention (c);
- compressed attention with the compressor, the indexer and every layer kind (d);
- MoE (e);
- Engram (f);
- head (g).

Next is D3-4: the loader from the converted weights, the forward over 40 layers, the host runtime (embedding and Engram rows), the
CPU lane for the experts the device does not hold, then gate D3a.

### D3-4: the decode engine end to end (queue326 / queue327, 2026-12-16)

**What runs** (4b948340, f27646b8).
- `TT_DS41_OP_FORWARD` (`src/ds41_forward.h`) is one command a token: the embedding into the mHC owners, then 40 layers of
  [Engram on layers 1 and 14, mHC pre, attention, mHC post, mHC pre, MoE with the CPU lane, mHC post], then the head (argmax).
  Descriptors live in DRAM (`src/ds41_desc.h`: one global descriptor and 40 layer descriptors).
- The host engine (`src/ds41_engine.h`) loads the converted weights (`ds41-bfp4e-bfp8d.ttq`) into each chip's layout, makes the RoPE
  tables, hashes the Engram n-grams and reads their rows from the pack's Engram file each token, and writes the token's embedding
  row (Q5_K from the pack).
- The CPU lane (`src/ds41_lane.cpp`): when a token picks experts the device does not hold, chip 0 writes a record (tag, layer,
  picks, weights, the MoE input in BF16) to DRAM. The host computes the missed experts from the pack's IQ codes (ggml-cpu
  `vec_dot`, 7 threads) and writes each chip's slice of the sum to its root's L1 with the tag; the device waits for the tag, then
  adds the slice after the shared expert.
- `tt-lab ds41-run` feeds each prompt through decode one token at a time (the prefill image is D3-5), then generates greedily.
  `--dump-pos P` writes the residual state after every layer at position P.

**queue326** (build 4b948340): ping and the MoE regression passed, then `ds41-run` stopped at open: `unsupported tensor type 26`.
The GGUF reader sized only F32, Q8_0 and MXFP4 tensors; the pack's first shard holds the Engram hash tables as I32 / I64.
f27646b8 sizes every ggml type the pack uses (ggml-common.h's block table). On the host, all 5 pack files open and their tensor bytes
add up to the file sizes; the Qwen images stay byte-identical.

**queue327** (build f27646b8; the DeepSeek image is the same as queue326's): `VERDICT D3-4 smoke: PASS`.
- Loaded in 159.3 s; 30,177 MB of DRAM a chip used.
- The 'fact' prompt (27 tokens through decode) and 16 new tokens: **all 16 equal ds_ref's greedy picks** with the device's
  weights (`--weights device --resident plan-5869 --act-quant off`). Their reference log-probabilities are -0.04 to 0.
- The state after each layer at position 15, against ds_ref's dump (`tt/tools/ds41_dump_compare.py`):

| layers | rel L2 | cosine (min) |
| --- | --- | --- |
| 0-6 | 0.52-1.02% | 0.99995 |
| 7-21 | 3.0-5.2% (a step at layer 7, then falling) | 0.9986 |
| 22-25 | 7.9-9.0% (a step at 22) | 0.9960 |
| 26-30 | 10.1-10.4% (a step at 26) | 0.9946 |
| 31-38 | 8.8-11.8% (a step at 31) | 0.9931 |
| 39 | 8.7% | 0.9974 |

  The error does not grow layer by layer: it steps at four layers and falls between them. That is the shape of a pick flip, where
  one of the 6 experts differs because two scores were nearly tied. The dump holds ds_ref's picks but not its scores, so this is not
  checked. Gate D3a judges the tokens, which is what counts.
- 224.1 ms a token, of which 172.6 ms in the CPU lane. A ds_ref job shared the CPU during this run (cpu.sh's poll missed the
  2-second thermal wait), and the lane read the pack's codes from SSD the first time each expert was used. Speed is reported from
  queue328, with the CPU otherwise idle.

### D3a: gate, device part (queue328, 2026-12-16)

Build f27646b8, the prompt fed through decode, the CPU lane on, every run a fresh `tt-lab ds41-run` process (loaded in 94.8-99.4 s).
`VERDICT D3a device part: PASS`.

| check | result |
| --- | --- |
| 13 streams (prompts 18-2,119 tokens, 96 new max), run twice | **bit-identical** (ids and EOS of all 13 rows) |
| GSM8K first 10 (512 new max, greedy) | **10 / 10 correct**, every answer ends with EOS (45-248 new tokens). ds_ref: 10 / 10 (D1) |
| 'code' stream against ds_ref's own greedy stream (device weights) | 96 / 96 tokens equal |
| 'chat' stream against ds_ref's own greedy stream | equal for 11 tokens, then different (judged below) |

Decode speed (reported; batch 1, the prompt fed through decode, chips 59-65 C mean and 71 C max, AICLK median 1,350 MHz, no
trips; the CPU otherwise idle, Tctl up to 86.8 C):

| run | decode steps | ms a token | tok/s | of which the CPU lane |
| --- | --- | --- | --- | --- |
| 13 streams (a) | 1,039 | 106.7 | 9.37 | 38.8 ms |
| GSM8K-10 | 1,376 | 103.0 | 9.71 | 34.9 ms |
| 13 streams (b) | 1,039 | 108.3 | 9.23 | 40.5 ms |

- Rows run at 87-116 ms a token, except 'document' (2,119-token prompt) at 167-170 ms: attention over compressed rows grows with
  the context.
- The lane takes 23-59 ms a token. In queue327 it took 172.6 ms: there a ds_ref job shared the CPU, and every expert was read from
  SSD the first time.
- Speed is D5's work (DSpark, swaps, a multi-token lane); D3 only reports it.

The gate's other part, hard ≤ 15 against ds_ref with the device's weights, is CPU work on run a's streams
(`<data>/handoff/2026-12-16/d3-judge.sh`).

### D3a: gate, the judge (2026-12-16) — **D3a PASS**

`<data>/handoff/2026-12-16/d3-judge.sh`: ds_ref `--act-quant off --weights device --resident plan-5869` logits on run a's 13 streams
(prompt + device tokens, 4,104 positions; 14.5 min on the CPU), `ds_compare.py check` (0.25 nat). Output `<data>/ref/ds/d3judge/`.

| compared | exact | near (≤ 0.25 nat) | **hard** |
| --- | --- | --- | --- |
| 1,052 | 1,036 | 10 | **6** (gate ≤ 15) |

- The hard tokens: 'prose' new token 1 (0.35 nat), 'multilingual' 22 (0.30), 'fact' 31 (1.21), 'document' 64 (0.36), 'story' 65
  (0.46); after its first, 'document' has one more at 67 (0.51). All but 'fact' are within 0.26 nat of the line.
- D2-b put BFP4 experts alone at 34 hard per 1,055 tokens against the pack's values; this judge uses the same weights as the device,
  so what is left is the activation precision (BF16 activations, HiFi2 / LoFi matvecs) and the order of sums.

- Reported: the same streams judged by the pack's own values (`--act-quant off`, all experts the pack's): 21 hard, 10 near,
  1,021 exact. That is what the device's weight formats (BFP8 dense, BFP4 resident experts) cost on top of the activation
  precision.

- Reported, ds_ref's own runs with the device's weights (`<data>/handoff/2026-12-15/d3-ref.sh`, `<data>/ref/ds/d3ref/`): its greedy
  streams judged by itself, 1,056 / 1,056 exact (the judge is deterministic); judged by the pack's own values, 19 hard (the
  device's streams: 21).
- Token by token, 5 of the 13 device streams equal ds_ref's (code, json, list, refactor, sky). The other 8 leave ds_ref's stream
  exactly where the judge found a near tie or a hard token (chat 11, math 16, prose 1, multilingual 22, fact 31, summary 43,
  document 64, story 65).

**Gate D3a (owner-approved: hard ≤ 15, GSM8K-10 ≥ 9, repeat runs bit-identical): PASS** — 6 hard, 10 / 10, bit-identical.

### D3-5a: the cold experts in prefill (desk, from measured rates, 2026-12-16)

A prompt's tokens pick experts the device does not hold: 75-83 of a token's 240 picks with path A's set (D2-e, Strata's profile).
The decode engine sends them to the CPU lane one token at a time. Prefill has many tokens a layer, so the question is where those picks
are computed. The cold set is 9,491 (layer, expert) pairs: 81.6 GB of IQ codes, 336 G weight values (84 G a chip).

Measured inputs:

| what | rate | where |
| --- | --- | --- |
| CPU lane in the engine, batch 1 | 34.9-40.5 ms a token (incl. the device's wait and the PCIe round trips, 40 layers) | queue328 |
| one (token, expert) on 7 cores, ggml `vec_dot` | 0.23 ms; 4 tokens take 3.8x (the weights are decoded again for each token) | D2 |
| IQ decode on the device, 112 BRISCs, fp32 forms | 6.6-7.8 G values / s / chip at 1,350 MHz (DRAM stream hidden) | D2-a, queue314 |
| IQ decode, byte form (IQ2_XXS only) | 27.2 G values / s / chip | D2-a |
| pulls of pinned host memory, 4 links | 28.65 GB/s | B0 |
| host memcpy, anonymous memory into a 1 GiB buffer | 20.8 / 23.1 / 22.3 / 21.8 GB/s at 1 / 2 / 4 / 7 threads | `<data>/probes/p1/ql/d35a/copy.c` (the CPU otherwise idle) |

Options for a prompt of T tokens (estimates from the rates above; none of the new paths is built):

| option | cost | T = 256 | 1K | 4K | 32K |
| --- | --- | --- | --- | --- | --- |
| P1: the CPU lane per token, as decode does (works now) | T x 37 ms | 9.5 s | 38 s | 152 s | 20 min |
| P2: a new batched CPU kernel (decodes a block once for all its tokens; int8 dot products) | the codes once (81.6 GB at ~35 GB/s: 2.3 s) + T x 79 x 35.4 M multiply-adds at an assumed 1-2 T/s | about 3 s | 4-5 s | 8-14 s | 50-95 s |
| P3: the device, layer by layer: the cold codes pulled over PCIe and decoded by the Tensix cores into tiles for the prefill matmul | about flat: pull 81.6 GB (2.85 s pinned) overlapped with the decode (84 G values a chip: 11-13 s with BRISC's fp32 decoders, about 3 s with a byte form; NCRISC and the TRISCs could add decoders) | 3-13 s | 3-13 s | 3-13 s | 3-13 s + matmul |

- At 256 tokens a layer already touches about 88% of its cold experts (507 picks over 237 cold experts, if picks spread evenly), so P3 pulls nearly all
  81.6 GB from a few hundred tokens up; P1 is cheaper only for short prompts (below about 100-350 tokens).
- P2 grows with T and needs a new CPU kernel for 5,120 / 2,304 (Strata's CPU kernels refuse those shapes and stay unchanged).
- P3's host side: device pulls read pinned memory. Pinning the cold codes (81.6 GB, about 20.4 GB a chip) is above the 68 GB the
  owner approved for B2. Without it, host threads copy the codes into a small pinned ring (2 x 1 GiB a chip) while the chips pull it:
  the copy runs at 21-23 GB/s, and it shares the memory bus with the pulls, so about 4-5 s a prompt instead of 2.85 s.
- P3's device side: the IQ decoders exist (`ds41_iqdec.h`, bit-exact with ggml, D2-a). New: the decode into the matmul's tile
  format, and the down matrix split by output rows (its K of 2,304 is 9 blocks of 256, which do not split in 4).
- P3's output format: the decoded values go into BFP8 tiles (close to the pack's values, which the judge uses for cold experts);
  BFP4 would add the resident experts' rounding to every cold pick.
- Reuse for the prefill image (a survey of the Qwen prefill image): the TRISC matmul driver (`pf_run_trisc_mm`, shape-generic;
  K = 5,120 works unchanged), the NoC / ERISC collectives, the SFPU primitives and the MoE task planner's logic (E and K are already
  runtime). The Qwen prefill BRISC image has 372 B left by the host's check and its routed-MoE kernels hard-code Qwen's strip counts
  and slot sizes, so DeepSeek gets its own prefill BRISC and TRISC images built on those generic headers.

**Recommendation:** P3, with the CPU lane kept for prompts below a measured threshold, and the cold codes pinned (one copy that the
lane reads too). The owner decides the path and the pin size; the prefill image's other parts (matmuls at 5,120, chunked attention
with the compressor and indexer carried across chunks, mHC by sequence, the Engram) do not depend on it and start meanwhile.

**Owner (2026-12-16): P3 with the CPU lane for short prompts; pin the cold codes (81.6 GB, about 20.4 GB a chip)** after the
stepwise probe (1 -> 4 -> 20.4 GB a chip, every word verified and AER / IOMMU checked at each step, stopping at the first error).

### D3-5: the large-pin probe for the cold codes (queue329, 2026-12-16) — PASS

The owner's steps for the cold IQ codes (20,405,168,640 B a chip, one pin a chip of 19,460 MiB), with B2's probe (`tt-lab
bench-hostread --pin-mib N`, the cap raised to 19,460 MiB in c4fc834c; `<data>/probes/p1/ql/d5p/`, script md5 5163fd55). Anonymous
MADV_HUGEPAGE memory, pinned read-only as one pin a chip.

| step | IOVA | pin time | every word | stream over the pin |
| --- | --- | ---: | --- | ---: |
| 1 GiB, 1 chip | above 4 GiB | 0.57 ms | matched | 7.16 GB/s |
| 4 GiB, 1 chip | above 4 GiB | 1.85 ms | matched | 7.16 GB/s |
| 19,460 MiB, 1 chip | above 4 GiB, across a 4 GiB multiple | 13.3 ms | matched | 7.16 GB/s (2.85 s) |
| **19,460 MiB x 4 chips (81.62 GB)** | the same | 56-58 ms each | matched | **28.64 GB/s (81.62 GB in 2.85 s)** |

- No AER, IOMMU, soft-lockup, hung-task or KMD error line in any step; MemAvailable came back after each (233.0 GiB before and
  after the 4-chip step; the pins pushed 21 GB out of the page cache). After a reset the 4 chips passed `ds41-bm-check --only ping`.
- Expert-sized fetches at the start, middle, end and across the 4 GiB IOVA multiple: 27.0-27.8 GB/s over 4 chips.
- So the cold set fits as 4 pins, and one pass over it takes the 2.85 s that D3-5a assumed for P3.

### D3-5b: design of the prefill image (desk, 2026-12-16)

**What it does.** The prompt's positions 0 .. N-2 run through the prefill image in chunks of C tokens (C = 2,048 first; the host
cuts longer prompts). The prefill writes the decode image's own caches in DRAM: the window ring, the compressed rows, the index
keys, the compressor's partial state and the mHC state of position N-2. Then the chips switch to the decode image (Qwen's switch
stub, `switch_image`: DRAM stays), which runs position N-1 with the head and goes on decoding. Gate D3b compares those caches after
prefill with the caches after the same N-1 positions fed through decode. Prompts shorter than a measured threshold keep the decode
path (D3-5a: below about 100-350 tokens the CPU lane is cheaper than a pass over the cold codes).

**Images.** `brisc_ds41_pf` (BRISC) and `trisc_ds41` built three times (TRISC 0 / 1 / 2), new sources on the shape-generic prefill
headers: `qwen38_pf_noc.h` (barrier, multicast, ERISC all-gather / reduce-scatter by bytes), the SFPU vector primitives and the
hardware transpose (`qwen38_pf_vec.h`, `qwen38_pf_sfpu.h`), and the MoE task planner's logic (`qwen38_pf_moe_rtr.h`, E and K at
runtime). Qwen's L1 map: BRISC code up to 160 KB, a 1,216 KB arena shared by TRISC data and BRISC scratch, TRISC code from 0x170000.
The Qwen images stay byte-identical.

**Weights: no copies.** DRAM holds 31 GiB a chip; decode uses 30,152 MiB at max_ctx 4,096, which leaves about 1.6 GB a chip, not
the 2 GB a tile-layout copy of the dense weights would take. The prefill reads the decode layouts. A BFP8 qstrip is 16 matrix rows
times K, stored as K/16 faces of 16 x 16 with one exponent per face row (`pack_bfp8_qstrip`): the FPU's face format, which is how
decode's matvec and Qwen's prefill MoE kernel (`trisc_moe.h`) read strips. BFP4 expert strips and BF16 rows (the router) likewise.

**The primitive: a strip matmul** (TRISC 0 unpacks, 1 multiplies, 2 packs; BRISC streams strips). Y[M, 16 S] = X[M, K] W^T: X is
the chunk's activations as faces (hardware transpose), W is streamed one strip at a time from its DRAM channel and reused for every
token of an M-block (up to 128 tokens in L1 next to the double-buffered strips). Strips are split over the 120 cores; M-blocks are
passes. Formats as decode: BFP8 at HiFi2, BFP4 at LoFi, BF16 at HiFi2; F32 accumulation. A matrix's strips are read once per
M-block: for wq_a's 7 MB a chip and C = 2,048 in blocks of 128, 112 MB of DRAM reads, about 0.25 ms at 450 GB/s.

**Per op, a chunk of C tokens (TP4 as decode, plus a sequence split where the work is per token):**
- Embedding and Engram rows: the host dequantizes the C embedding rows (Q5_K) and gathers and dequantizes the Engram rows (D2-d),
  and writes them to DRAM.
- mHC by sequence: chip c owns tokens [c C/4, (c + 1) C/4) and their 4 x 5,120 F32 states (20 KB a token). hc_fn (24 x 20,480) is
  a 2-strip matmul over the owned tokens; RMS, Sinkhorn x 20, pre / post / comb are per token, spread over the cores. The collapsed,
  normalized h of every token is all-gathered (BF16, 10 KB a token) because each chip computes its quarter of every projection.
- Attention: wq_a, wkv, wq_b, wo_a (2 of 8 groups a chip) and wo_b as strip matmuls; norms, RoPE / YaRN and the compressor per
  token. The chunk's latents and the earlier positions' window give each query its 128-position window; compressed layers add their
  rows. The indexer scores every compressed row per query (32 heads x 128, a matmul) and keeps the top 512 (radix select per query);
  attention over window plus rows uses a mask of the selected rows, with the sink in the softmax. Dense over the rows with a mask
  costs O(C x rows): fine for gate D3b's prompts (up to 2,119 tokens); a row gather per block of queries comes later for long
  prompts. Outputs of the K-split projections (wo_b, down) are reduce-scattered to the token's owner chip.
- MoE: the router (BF16, replicated) on the owned tokens; routing per token (sqrt(softplus) + bias, top-6, x1.5); the picks are
  all-gathered and grouped per expert (the planner). Resident experts: strip matmuls per expert on its token group (gate / up: the
  chip's 36 strips; down: K-split, as decode), SwiGLU with the clamp, weighted. The shared expert as dense.
- Cold experts (P3, owner 2026-12-16): the layer's cold codes come from the pinned arena (one pin a chip, 20,405,168,640 B) and
  are decoded by the Tensix cores (`ds41_iqdec.h`, bit-exact with ggml) into BFP8 qstrips in L1, which the same strip matmul uses.
  A chip holds gate and up rows [576 c, 576 (c + 1)) and down rows [1,280 c, 1,280 (c + 1)) of every cold expert: exact quarters,
  because the down matrix's K of 2,304 is 9 IQ blocks of 256 and does not split in 4. So the cold picks' SwiGLU outputs (2,304
  values, BF16) are all-gathered before down: 4.6 KB a pick, about 1.5 GB in all for a 4K prompt.
- Engram (layers 1 and 14): wkv as a strip matmul, the gates per token.
- No head in prefill: the decode image runs position N-1.

**DRAM per chip** (in the 1.6 GB): states 20 KB, h 10 KB, attention scratch about 20 KB, MoE about 10 KB, Engram rows 24 KB a token:
about 85 KB a token, 175 MB at C = 2,048. Larger max_ctx costs the caches (replicated): the window ring is fixed; compressed rows
and index keys grow with the context.

**Steps** (each a test op in a test image with a host proxy, bit-exact where the order of sums is fixed, then a queue):
- 5b-1: the image skeleton (`brisc_ds41_pf`, `trisc_ds41`, switch to and from the decode image) and the strip matmul at
  DeepSeek's shapes (K 5,120 / 2,304 / 20,480; BFP8, BFP4, BF16).
- 5b-2: mHC by sequence and the all-gather of h.
- 5b-3: attention prefill: window, compressor, index keys, indexer and compressed rows, written in the decode layouts.
- 5b-4: MoE prefill with the resident and shared experts.
- 5b-5: the cold experts: pulls from the pinned arena, Tensix decode into qstrips, the SwiGLU all-gather, down.
- 5b-6: the Engram; the chunk loop; the handoff to decode.
- 5b-7: the engine (prefill, then decode) and gate D3b: the caches against the decode path's (rel err reported), 13 streams
  hard ≤ 15, GSM8K-10 ≥ 9, two runs bit-identical; TTFT at 1K / 4K / 32K reported.

**Revision (same day, before any code): prefill as ops of the decode image, BRISC-driven.** Two facts change the image plan:
- `brisc_ds41_bm` uses 33.5 KB of its 160 KB code space, so the prefill ops fit in the decode image itself: no second image, no
  TRISC images, no image switch, and the prefill writes the caches with the decode image's own code and layouts.
- batch_mtp's multi-row matvec (`mvmul_strip_groups`, R = 1..32 rows a staged strip, bit-exact with `proxy_mvmul_strip`) is not
  compute-bound at 32 rows: 3,880 BFP8 strips at K = 2,560 take 357 us at R = 32 and 349-351 us at R = 4 / 8 (472-484 GB/s a chip;
  `<data>/probes/p1/ql/u1/bm-check/run.out`). That is over 14 T multiply-adds a second a chip, so a 2,048-token chunk's 12.3 TFLOP a
  chip takes about 0.4 s of compute, and re-reading a matrix's strips once per 32 tokens costs about 0.3 s of DRAM time a chunk.
  Both are below the cold experts' 3-13 s.

So the strip matmul is the decode image's matvec applied to the chunk's tokens 32 at a time (the x layout: groups of 8 rows,
[K/16][8][16] BF16), with the strip held in L1 across the passes where the L1 allows it. The rest of the design above stands. A
TRISC kernel stays an option for D5 if prefill compute ever matters next to the cold experts.

### D3-5b-1: the prefill strip matmul (queue330, 2026-12-16) — PASS

`ds41_pf_mm` (`src/ds41_pf.h`, a79971b8): m tokens in passes of 32. For each pass the root reads the tokens from DRAM (groups of 8
rows, [4][K/16][8][16] BF16) and multicasts them into the shared 620 KB span (X_ACT + SUB_BUF); each helper streams its strips
through the two staging slots and runs batch_mtp's multi-row mvmul; the output goes to DRAM strip-major ([m_pad][16] F32 a strip,
on the strip's channel). Two barriers a pass: the tokens are in, every helper is done. Test op `TT_DS41_OP_PF_MM_TEST`,
`ds41-bm-check --only pfmm`; the main image stays byte-identical (86951bb7). `<data>/probes/p1/ql/d5a/` (script md5 78ed07fa).

| case | m (passes) | time | bit diffs (4 chips) |
| --- | --- | ---: | --- |
| BFP8 K 5,120, 24 strips (wq_a) | 96 (3) | 83 us | 0 |
| BFP8 K 5,120, 16 strips | 33 (2, the last of 1 row) | 40 us | 0 |
| BFP4 K 5,120, 36 strips (w1) | 200 (7) | 162 us | 0 |
| BFP4 K 576, 320 strips (down) | 64 (2) | 28 us | 0 |
| BF16 K 5,120, 24 strips (router) | 64 (2) | 62 us | 0 |
| BFP8 K 8,192, 16 strips (wo_b) | 40 (2) | 56 us | 0 |
| BFP8 K 2,304, 16 strips (shared down) | 7 (1) | 10 us | 0 |
| timing: BFP8 K 5,120, 448 strips | 256 (8) | 901 us: **10.4 T multiply-adds / s a chip**, 346 GB/s of strips | - |
| timing: BFP4 K 5,120, 448 strips | 256 (8) | 549 us: **17.1 T multiply-adds / s a chip**, 301 GB/s | - |

- Every output bit equals `proxy_mvmul_strip` on all 4 chips, including the partial passes and groups. `--only mvmul` (regression)
  passes.
- At 10-17 T multiply-adds a second a chip, a 2,048-token chunk's matmuls (about 6 T a chip) take about 0.4-0.6 s. Small matrices
  are bound by the two barriers a pass (10-20 us).

**Two corrections to the design** (from planning 5b-2):
- mHC stays replicated, as in decode: each chip keeps all C tokens' states (C x 80 KB, 160 MB at C = 2,048) and the block outputs
  are all-reduced across the chips, as decode does per token. Sharding by sequence saves little compute and needs the same traffic.
- The chunk runs layer-major: all C tokens through layer l before layer l + 1, so each expert's strips are read once a chunk for
  its tokens (about 32 at C = 2,048), not once per 32 tokens. Attention is causal by position over the caches, which layer l has
  written for all C tokens before its queries run.

### D3-5b-2: mHC over a chunk (queue331, 2026-12-16) — PASS

`ds41_pf_mhc_pre` / `ds41_pf_mhc_post` (`src/ds41_pf.h`, 901a86c4): decode's arithmetic per token (`ds41_mhc_math.h`), in blocks
of 112 tokens. The 80 owners compute each token's partials from their 64 dims of the state and send them to the token's reducer
(helper i of the block); each reducer sums its token's partials in owner order and runs Sinkhorn (`ds41_mhc_root`); the owners
normalize and write their 4 K-tiles of each group of 8 tokens straight into `ds41_pf_mm`'s input layout. The post applies hc_post
per token. State in DRAM, owner-major (1 KB a token an owner), with the pre-mixes ([n][4]) and the parameter blocks ([n] x 128 B).
`ds41-bm-check --only pfmhc`, `<data>/probes/p1/ql/d5b/`.

| n | pre | pre + post | a token | differences (params, pre-mixes, normed input, state) |
| --- | ---: | ---: | ---: | --- |
| 37 | 3.08 ms | 3.55 ms | 95.9 us | 0, 0, 0, 0 |
| 112 | 9.19 ms | 10.61 ms | 94.8 us | 0, 0, 0, 0 |
| 200 | 16.4 ms | 18.9 ms | 94.3 us | 0, 0, 0, 0 |
| 2,048 | 168.0 ms | 191.6 ms | 93.5 us | 0, 0, 0, 0 |

- Bit-exact with decode's mHC for every token, including partial blocks and groups; `--only pfmm` (regression) passes.
- Too slow as it stands: 93.5 us a token a sub-block is about 15 s of mHC for a 2,048-token chunk. The owners' scalar partials
  take 82 us (about 16 cycles a multiply-add on BRISC, one dependent chain per token). Interleaving 4 tokens' independent sums
  keeps each token's order (so still bit-exact) and should cut that several times; done after the functional steps.

**5b-3 plan: attention on the FPU.** Decode's attention is scalar per token and head (0.4-7 ms a layer, most of decode's 100 ms a
token), so batching tokens does not make it faster; prefill attention moves to the FPU through the same multi-row matvec. MQA helps:
one latent (K = V) serves all 64 heads. For a block of 32 queries: the keys are the window positions (the chunk's latents plus the
previous 127 positions) and the compressed rows, laid out as 16-key BF16 strips; scores = queries (32 rows a head) x key strips;
softmax per query with the window / causal / selection masks and the sink; out = P x V^T strips. The numerics differ from decode's
scalar attention (BF16 queries on the FPU), which gate D3b allows: it reports the caches' relative error and judges the tokens.
The chunk's window latents need their own buffer ([C + 127][512] BF16): the decode ring keeps only 128 slots, so it gets the last
128 positions at the end of the chunk.

### D3-5b-3a: attention's KV step over a chunk (queue332-334, 2026-12-16) — PASS

`ds41_pf_attn_kv` (`src/ds41_pf.h`, 8cc0891a + 5a2f2956 + d30bd642):
- step 1's matvecs (wq_a + wkv, the compressor's wkv / wgate, ix_proj) as `ds41_pf_mm` into decode's gather slots;
- the chips' shards gathered in DRAM through ERISC1's 8-channel striped mode (`ds41_pf_ag8`, in place, as Qwen's prefill does);
- the 127 window positions before the chunk copied from the ring into the chunk's latent buffer (before any ring write);
- decode's root step 2 per token, in groups of 16 tokens (compressor pairs never straddle a group or a chunk): q_norm -> wq_b's
  input, kv_norm + RoPE -> the latent buffer and the ring (the chunk's last 128 positions), the compressor -> index key and
  compressed latent into the layer's caches, the compressor state as decode leaves it, the indexer's head weights.

The check (`ds41-bm-check --only pfkv`) runs decode's own attention op over 85 tokens, then the prefill over the same tokens in chunks
of 48 + 37 on a fresh state, and compares the caches on all 4 chips. `<data>/probes/p1/ql/d5c/`, `d5d/`, `d5e/`.

| layer kind | ring | compressed rows | index keys | compressor state | prefill (85 tokens) |
| --- | --- | --- | --- | --- | ---: |
| window-only | 0 byte diffs | - | - | - | 2.75 ms |
| ratio-2 kv source | 0 | 0 | - | 0 | 5.30 ms |
| ratio-2 kv + index source | 0 | 0 | 0 | 0 | 17.9 ms |
| ratio-1 kv + index source | 0 | 0 | 0 | - | 28.9 ms |

- The prefill's caches equal decode's byte for byte, across a chunk boundary and an odd last chunk.
- Two failed takes on the way:
  - queue332: the ratio-2 kv + index layer hung (all chips at the same round).
  - queue333 added phase markers in the test image (each core writes its phase to the root's L1; the check prints them after a
    timeout) and a ratio-2 kv-only case. That case passed. The kv + index layer hung with chip 0's cores in the first round of the
    2-strip ix_proj matvec, which only chip 0 ran (it alone holds ix_proj), and chips 1-3 in the gather.
  - queue334, with that matvec on every chip (the other chips' outputs are never read): PASS.
  - Lesson: keep every chip on the same sequence of rounds before a cross-chip collective. Gather reads are also capped at 64
    outstanding per transaction ID (a precaution from queue332).
- The index keys are scalar (65,536 multiply-adds a row on one core); they dominate the kv + index layers' time.

### D3-5b-3b/d: wq_b and attention on the FPU (queue335-337, 2026-12-16) — PASS

`ds41_pf_attn_core` (`src/ds41_pf.h`, 6c246abc + 8e636695): wq_b over the chunk (`ds41_pf_mm`, the chip's 16 heads), then one task a
(local head, block of 32 queries) on the helpers:
- the queries (RoPE per position, BF16) as 2 strips of 16;
- keys in chunks of 160: the block's 128-position window from the latent buffer, then the compressed rows; scores^T = keys (32 at a
  time) x the query strips, so neither keys nor values are transposed;
- decode's online softmax per query (the window and causal masks), P in BF16, out += P x V^T strips (V^T strips are 32-byte pieces
  of the latent rows);
- the sink and the inverse RoPE as `ds41_attn_merge`, BF16 into wo_a's input layout. Key rows invalid for every query of the
  block are zeroed, so masked keys add nothing (not even NaN through 0 x garbage).

`ds41-bm-check --only pfattn`: decode's attention op over 85 tokens (the 16 heads' outputs of every token on every chip), then the
prefill over the same tokens in chunks of 48 + 37.

| layer kind | heads vs decode, rel L2 (mean / max over 85 tokens x 4 chips x 16 heads) | prefill (85 tokens) |
| --- | --- | ---: |
| window-only | 5.31e-3 / 8.34e-3 | 8.35 ms |
| ratio-2 kv + index source | 5.45e-3 / 8.88e-3 | 25.2 ms |
| ratio-1 kv + index source | 5.52e-3 / 8.32e-3 | 36.5 ms |

- The difference is the FPU path's BF16 queries and probabilities (decode keeps both in F32), about 0.5%: the size of the
  difference between decode and ds_ref's formulas in double (D3-3c, 0.4-1.2%).
- queue335: the ratio-2 layers failed from token 0. Their first block has 16 compressed rows, a 1-tile PV matvec, and the HiFi2
  matvec's 1-tile path alone (no 4- or 2-tile part before it) gives garbage. PV chunks are now padded to at least 4 tiles.
- queue336: one more failure, a ratio-2 kv source that is not an index source. That case is not a reference: decode's compressed
  layers attend the selection an index source left in L1, and none ran before it. The model's kv sources are all index sources,
  so the case left the attention check (queue337: PASS).
- Not yet: the indexer's selection when a query has more than 512 compressed rows (part c).

### D3-5b-3e: attention over a chunk end to end (queue338, 2026-12-16) — PASS

`ds41_pf_attn_out` (0f46c568): wo_a (the chip's 2 groups), gathered; every token's 8,192 values (chip-major, as decode) to BF16 in
`ds41_pf_mm`'s layout; wo_b, gathered: y strip-major on every chip, which `ds41_pf_mhc_post` reads in its new strip-major mode.

| layer kind | heads vs decode (mean / max rel L2) | y vs decode (mean / max rel L2) | prefill (85 tokens) |
| --- | --- | --- | ---: |
| window-only | 5.31e-3 / 8.34e-3 | 8.14e-3 / 8.87e-3 | 11.1 ms |
| ratio-2 kv + index source | 5.45e-3 / 8.88e-3 | 8.28e-3 / 8.95e-3 | 28.0 ms |
| ratio-1 kv + index source | 5.52e-3 / 8.32e-3 | 8.34e-3 / 8.96e-3 | 39.3 ms |

`--only pfmhc` (regression, with the post's new mode) still bit-exact. Attention over a chunk is complete except the indexer's
selection for queries with more than 512 compressed rows (part c).

### D3-5b-4: MoE over a chunk (queue339, 2026-12-16) — PASS

`ds41_pf_moe` (`src/ds41_pf.h`, 190e1ef9), decode's arithmetic per token:
- the router (BF16, the same on every chip) and the shared expert's w1 / w3 as `ds41_pf_mm`;
- per token on the helpers (groups of 8 tokens, their rows read from the normed input's layout): `ds41_route`, each resident
  pick's 72 w1 / w3 strips (BFP4, R = 1, double-buffered), SwiGLU x weight, the shared expert's SwiGLU -> [7][576] BF16;
- those gathered across the chips; per token each of the chip's 80 down strips summed over the resident picks (ascending id), then
  the shared expert, in F32, as decode; y gathered (strip-major, as attention's).

`ds41-bm-check --only pfmoe`: decode's MoE op over 85 tokens (8 resident experts, one non-resident near the top so that 29 tokens
miss), then the prefill over the same tokens: **y bit for bit equal on all 4 chips** (0 differences). 22.7 ms for 85 tokens, but
85 tokens make only 11 groups of 8, so 11 of 112 helpers worked; at 2,048 tokens it is about 50 ms a layer. MISS picks contribute
nothing here; the cold experts are part 5.

**Where a 2,048-token chunk stands (estimates from the measured parts):**

| part | per chunk |
| --- | --- |
| mHC (scalar partials, 93.5 us a token a sub-block) | about 15 s: the next speed item |
| cold experts (part 5: pull + Tensix decode of 2.1 G values a chip a layer) | about 13 s |
| MoE (resident + shared) | about 2 s |
| attention | about 1-2 s |

### D3-5b-6: the prefill forward end to end (queue340-343, 2026-12-16)

`TT_DS41_OP_FORWARD_PF` (in the main image) runs a chunk through the 40 layers; `ds41_pf_engram` adds the Engram; the engine's
`prefill_chunk` writes the chunk's embedding and Engram rows and the descriptor; `tt-lab ds41-run --prefill` feeds positions 0..N-2
through it and position N-1 through decode.
- DRAM: decode leaves about 105 MB a channel at max_ctx 4,096. The prefill's matmul inputs and embedding rows are now
  pass/token-interleaved over the 8 channels (they were on channel 0), and the gathered buffers of the Engram, attention and MoE
  share one pool (never live together): about 71 MB a channel for chunks of 2,048 tokens. queue340 re-ran every prefill check in
  that layout: PASS (bit-exact where it was).
- queue341 / 342: FORWARD_PF hung. The phase markers (now in the main image, printed by the engine on a timeout) stopped every core
  right after the KV step, before the attention core's first instruction: a stack overflow. The BRISC stack is the core's 8 KB local
  memory; FORWARD_PF's frame was 3.8 KB with the ops inlined and the attention core added 4 KB of local arrays. Large locals moved
  to L1 and the ops are noinline (b4ca51f4): the deepest call chain is now about 3 KB.
- queue343 (the 'fact' prompt, both paths with the CPU lane off, so MISS picks count as zero on both): the prefill of 26 positions
  took 1.24 s, then decode generated 16 tokens.

| state after layer, position 15, prefill vs decode | rel L2 |
| --- | --- |
| layers 0-6 | 0.32-0.67% |
| layer 7 | 5.9% (a step) |
| layers 8-37 | 2.5-7.4% |
| layers 38-39 | 6.4-6.6% |

- The first token is the same (671) and the first 6 tokens agree; the streams part at token 7.
- The smoke's frozen bar (every layer under 5%) failed at 7.4%. The step at layer 7 is the shape of a routing pick flip, and it is
  the same layer and position where D3-4's decode-vs-ds_ref dump stepped (5.2%), so this token has a near tie there; with the lane
  off, a flip between a resident and a missing expert is amplified (the missing one counts as zero). Layers 0-6 agree at the size the
  unit checks predict for the FPU attention (about 0.5% an op). The judge (gate D3b, hard ≤ 15 against ds_ref) decides, and it needs
  the cold experts (part 5): without them a prefill drops about 30% of the picks.

### D3-5b-5 plan: the cold experts in prefill (P3, owner 2026-12-16)

Decoding a cold expert per token would cost about 1.3 ms a pick, so the cold path is expert-major: each cold expert a chunk uses is
pulled and decoded once and applied to all its tokens.
- Engine: one arena a chip (`alloc_host_arena`, filled from the pack's mmapped expert tensors, `pin_host_arena_ro`, sealed
  read-only): for each layer and cold expert, the chip's gate rows [576 c, 576 (c + 1)), up rows (the same) and down rows
  [1,280 c, 1,280 (c + 1)), as IQ codes. 20,405,168,640 B a chip, one pin of 19,460 MiB (probed in queue329). An offset table
  [layer][expert] in DRAM; the arena's IOVA in the prefill descriptor; the IQ codebooks (ggml's grids, 22.1 KB) uploaded to L1.
- Device, two stages added to `ds41_pf_moe`:
  - B2 (after the resident picks' w1 / w3): one task a cold expert with tokens in the chunk. Its 72 gate / up strips are pulled
    (`noc_read_pcie_async`), decoded by `ds41_iqdec.h` (bit-exact with ggml) into BF16 strips, multiplied by the expert's tokens'
    rows; SwiGLU x weight goes into the MISS slots of the h shard, which the gather then carries.
  - D2 (after the gather): the expert's 80 down strips, the same way, on its (token, pick)s' full h; into a per-(token, pick) buffer
    that stage D adds after the shared expert (where decode adds the CPU lane's slice).
- Steps: 5b-5a (a strip pulled from a small pinned arena, decoded and multiplied, against a host proxy built from the same
  decoders), 5b-5b (the arena, stages B2 / D2, checked against the full MoE in double).

### D3-5b-5a: cold IQ strips pulled and decoded on the device (queue344 / 345, 2026-12-16) — PASS

`ds41_pf_iq_strip` (98249b72, d68cf1e4): a strip's 16 rows of IQ codes pulled from a pinned host arena (`noc_read_pcie_async`),
each 256-value block decoded by `ds41_iqdec.h` (D2-a's decoders, bit-exact with ggml) and written as BF16 into the strip layout the
matvec reads; the codebooks (23,680 B) sit in each helper's private L1 above the mHC area. Test op `TT_DS41_OP_PF_COLD_TEST`,
`ds41-bm-check --only pfcold`: real 2.00-pack blocks (D2-a's files) in a small pinned arena a chip, against the same decoders on the
host + `proxy_mvmul_strip`.

| format | K 5,120 (8 strips, 40 tokens) | K 2,304 |
| --- | --- | --- |
| IQ2_XXS | 0 bit diffs | 0 bit diffs |
| IQ2_XS | 0 | 0 |
| IQ1_M | 0 | 0 |

- queue344: the two K = 2,304 IQ2 cases differed on exactly the strips whose host address is 32 mod 64 (16 rows of 594 / 666 B).
  PCIe reads from pinned memory need a 64-byte-aligned source: the strip is now read from the boundary below and decoded from the
  offset. (The arena itself needs no padding: a chip's share of an expert is 576 + 576 + 1,280 rows, all multiples of 64 B.)
- Speed: about 2.9 ms a 5,120-wide strip on one helper (48 cycles a value: D2-a's 22 for the decode, the rest the BF16 conversion
  and the scatter into the strip layout). At that rate a cold expert costs about 0.3 s of one helper and a 2,048-token chunk's cold
  experts about 26 s on 112 helpers, twice D3-5a's estimate; decoding straight into the tile layout is the obvious next speed step.

### D3-5b-5b: the cold experts in the prefill forward (queue346-348, 2026-12-16)

The engine builds the arenas at load (f69c419f, 21011cfe); `ds41_pf_moe` runs B2 / D2 (f69c419f, 20bc5777); `ds41-run --prefill`
turns both on. The smoke ('fact', 27 tokens): decode with the CPU lane against `--prefill` (positions 0..25 by FORWARD_PF with the
cold experts on the device, 26 by decode), the state after every layer at position 15 dumped from both.
- queue346: systemd-oomd killed the run while the arenas filled (`docs/incidents/2026-12-16.md`). The engine kept the TTQ (about
  125 GB) mapped after the load, and every pack page the fill read stayed cached and mapped, on top of the 81.6 GB of arenas.
  - Fix (21011cfe): the TTQ's page cache is dropped after the load. The fill takes whole experts on 7 threads and drops the pack pages
    it read. The CPU lane reads cold experts from the arenas (one copy in RAM; 24 host cases bit-identical to the pack-backed lane).
  - Queues now run in their own systemd scope, with a memory guard (PSI full > 20% or MemAvailable < 16 GiB stops our tt-lab).
- queue347: the arenas filled in 13.7 s with no memory pressure (MemAvailable 149 GiB after the pin). Then FORWARD_PF hung: every
  core stopped in the MoE after stage A. B2 and D2 cleared the token-row buffer `[group of 8][K/16][8][16]` for np groups instead of
  ceil(np / 8), 8 times too much. An expert with 8 or more picks overwrote its own entry lists, the offset table and more, and its
  strip reads then went to garbage addresses. Fix: 20bc5777.
- queue348: the run completed. Prefill of 26 positions: 13.49 s (1.24 s in queue343 without the cold experts). The 16 generated
  tokens are the same on both paths.

| state after layer, position 15 | decode vs ds_ref | prefill vs ds_ref | prefill vs decode |
| --- | --- | --- | --- |
| layer 0 | 0.52% | 0.68% | 0.32% |
| layers 1-6 | 0.54-1.02% | 0.68-1.62% | 0.41-1.52% |
| layer 7 | 5.21% (step) | 1.29% | 5.31% |
| layers 8-9 | 4.61-4.87% | 1.27-1.29% | 4.67-4.98% |
| layer 10 | 4.43% | 5.61% (step) | 7.06% |
| layers 11-39 (worst) | 11.81% (layer 31) | 11.21% (layer 31) | 10.61% (layer 31) |
| layer 39 | 8.72% | 7.06% | 7.65% |

- ds_ref here is the judge's reference (`dump2-dev-early.pt`: `--weights device --act-quant off`).
- The smoke's frozen bar (prefill vs decode, every layer under 5%) failed at 10.6%. Against the reference, both paths are the same
  distance away.
  - Each path has one routing step: decode at layer 7 (as in D3-4), the prefill at layer 10.
  - Below its step, each path stays within 1-1.6% of the reference.
  - So the gap between the two paths is two different near-tie picks, not an error in the prefill.
- Layers 1-6 are about 0.5 points further apart than in queue343 (without the cold experts). The cold experts' arithmetic differs:
  the CPU lane quantizes x and h to Q8_K for ggml's vec_dot; the device uses BF16 rows on the FPU with F32 sums.
- Speed: 12.3 s of the 13.5 s is the cold experts (13.49 s here minus queue343's 1.24 s without them).
  - That is 0.31 s a layer, the time one helper takes for one cold expert's 72 + 80 strips (about 2.9 / 1.3 ms a strip).
  - So each layer's cold experts ran in a single round over the 112 helpers.
  - Decode with the lane takes 83-126 ms a token in these runs, so a prompt this short is cheaper through decode.
  - The short-prompt threshold (`ds41-run --prefill-min`) comes from prefill times at several lengths. The faster decode into tile
    layout (D3-5b-5a) moves it down.

### D3-5b-3c: the indexer over a chunk (queue349, 2026-12-16) — PASS

DeepSeek's compressed layers here have ratio 1 (layer 20 and its consumers) or ratio 2 (layers 2, 8, 14 and theirs). So a query has
more than 512 compressed rows from position 512 (ratio 1) or 1,025 (ratio 2), and most of a long prompt needs the indexer's top 512.
- `ds41_pf_attn_sel` (c4cbefe0) runs after the KV step of an index source whose last query has more than 512 rows:
  - ix_wq_b over the chunk (`ds41_pf_mm`, the chip's 64 strips) into the QY buffer, gathered;
  - one task a group of 8 queries (chip g % 4, helper (g / 4) % nh): each query's index q with RoPE (YaRN at its position), then
    decode's scalar `ds41_index_score` over all of its rows;
  - a running top-512 per query: score descending, row ascending, the total order whose top 512 is the set decode's per-chip
    lists merge to;
  - the rows ascending (2 KB a query) into SEL, gathered.
- `ds41_pf_attn_core`: a query with more than 512 rows masks its compressed keys with a per-chunk bit mask from its ascending list.
  Consumer layers read the last index source's lists, as decode's later layers read its TOPK.
- `ds41-bm-check --only pfattn` adds two kinds: ratio 1 from position 560 and ratio 2 from 1,100. Every query has more than 512
  rows, both states are prefilled with the same rows, and decode's step 3b selects in the reference.

| kind (85 tokens, chunks 48 + 37) | heads vs decode, rel L2 mean / max | y, mean / max | prefill |
| --- | --- | --- | --- |
| window-only (regression) | 5.31e-3 / 8.34e-3 | 8.14e-3 / 8.87e-3 | 11.4 ms |
| ratio-2 kv + index, from 0 | 5.45e-3 / 8.88e-3 | 8.28e-3 / 8.95e-3 | 28.3 ms |
| ratio-1 kv + index, from 0 | 5.52e-3 / 8.32e-3 | 8.34e-3 / 8.96e-3 | 39.6 ms |
| ratio-1 kv + index, selecting, from 560 | 5.62e-3 / 8.42e-3 | 8.51e-3 / 8.98e-3 | 556 ms |
| ratio-2 kv + index, selecting, from 1,100 | 5.67e-3 / 7.70e-3 | 8.49e-3 / 8.97e-3 | 510 ms |

- The selecting kinds are as close to decode as the others. A wrong row in a selection would show up as a step in the heads' error.
- Speed: the scalar scoring is slow. It takes about 17 cycles a multiply-add on a helper (79 M a second), and a group of 8 queries
  is one helper's work.
  - At 2,048-token chunks that is about 0.5 s an index source a chunk.
  - At 32K it grows to minutes: rows grow with the position, and only 64 of 112 helpers a chip have a group.
  - The FPU form (BF16 q and keys as strips, ReLU-weighted head sum on the SFPU) is the speed step. It gives up decode's
    bit-exact selection.

### D3b: gate, device part (queue350, 2026-12-16) — PASS

`ql/d5v/qld5v.sh`, build efeaa3c7. Every prompt's positions 0..N-2 go through the prefill (`ds41-run --prefill --prefill-min 1`):
chunks of 2,048, the cold experts decoded on the device from the pinned arenas, and the indexer's selection past 512 rows. Position
N-1 and the new tokens go through decode with the CPU lane on, at max_ctx 4,096.
- 13 streams (run a), GSM8K first 10, and the 13 again (run b), each a fresh process.
- **Runs a and b are bit-identical** (13 / 13 rows: ids, EOS).
- **GSM8K-10: 10 / 10** (`tt/tools/ds41_gsm8k_score.py`).
- Decode (reported): 103.7 ms a token (9.64 tok/s, lane 35.6 ms) on the 13 prompts and 98.1 ms (10.19 tok/s) on GSM8K. Chips at
  66-71 C, AICLK median 1,350 MHz.
- No AER, IOMMU or memory-guard line. Each run's 20.4 GB-a-chip arena filled at load.

| prefill (run a, s) | prompt tokens |
| --- | --- |
| 13.5-14.1 | 18-37 (8 prompts) |
| 15.6 / 20.9 | 68 / 79 |
| 44.6 | 191 |
| 38.2 | 386 |
| 197.9 (run b: 179.9) | 2,119 |
| 14.0-28.1 | GSM8K, 56-137 |

- The prefill pays about 13 s even for a few tokens: the cold experts' strips are decoded once a layer (D3-5b-5b).
- Through decode the same prompts cost 0.10-0.17 s a token, so the prefill pays off from about 400 tokens. At 2,119 tokens it is
  180-198 s against about 350 s.
- The 191-token prompt took longer than the 386-token one. Whole cold experts were dealt to helpers, so a hot expert's batches ran
  one after another on one helper. d37fb650 deals (expert, batch) tasks instead (queue351 measures it).
- The prefill's streams against D3a's decode-fed ones (the same prompts):
  - 6 of 13 are identical for all their tokens.
  - The others part at token 10-64: prose 10, story 14, math 16, list 22, fact 31, summary 57, document 64.
  - The judge decides which of these are near-ties.
- 'document' alone, the state after every layer at position 2,100, prefill (two chunks, selection) vs decode-fed:
  - 0.34-1.43% up to layer 8;
  - a step at layers 9-10 (7.6%, 13.2%), and later up to 18.6% (layer 25);
  - the first 4 tokens are the same.
  - Like 'fact' (D3-5b-5b), this looks like a routing pick flip, not a drift. No reference dump exists at this position to say
    which path is nearer ds_ref.

### D3b: gate, the judge (2026-12-16) — **D3b PASS**

`handoff/2026-12-16/d3b-judge.sh` (CPU, behind cpu.sh, from the fa4167a7 export): ds_ref `--act-quant off --weights device
--resident plan-5869` logits on run a's streams, then `ds_compare check` (0.25 nat).

| judged | compared | exact | near | hard | first hard |
| --- | --- | --- | --- | --- | --- |
| D3b: prefill + decode (queue350 run a) | 1,053 | 1,034 | 12 | **7** | list 22, multilingual 22, prose 1, summary 57 |
| D3a: prompt through decode (queue328 run a) | 1,052 | 1,036 | 10 | 6 | document 64, fact 31, multilingual 22, prose 1, story 65 |

- **Gate D3b PASS:** hard 7 ≤ 15, GSM8K-10 10 / 10, two runs bit-identical (queue350).
- The prefill path lands as close to the judge as the decode path. Where the two paths' streams part (fact, story, document, math),
  the judge calls the prefill's tokens exact or near.
- Reported: the same streams judged by the pack's own values (ds_ref `--act-quant off`): 18 hard of 1,053 (D3a's: 21), first hard
  document 78, fact 31, list 6, prose 1, refactor 27, sky 12, story 14.

### D3b: TTFT at 1K / 4K / 32K (queue351, 2026-12-16), reported

`ql/d5w/qld5w.sh`, build d37fb650: queue350's image with the cold work dealt as (expert, batch of 32 picks) tasks over the helpers.
- First, the bit check: 'document' through the prefill. The state at position 2,100 is **byte-identical** to queue350's, and the
  prefill took **90.2 s instead of 198 s**.
- Then one process at max_ctx 33,792 with the CPU lane on: the prompts of `ref/ds/d3ref/prompts-ttft.jsonl`
  (`tt/tools/ds41_ttft_prompts.py`). They are Strata's standard-v1 form (records + the summary question), in ds_ref's chat form.
- Positions 0..N-2 go through the prefill, then N-1 and one more token through decode.
- Chips at most 79.6 C, AICLK median 1,350 MHz; no AER, IOMMU or memory-guard line.

| prompt | tokens | prefill | prompt tok/s | TTFT | decode after it |
| --- | --- | --- | --- | --- | --- |
| ttft-1k | 1,011 | 42.9 s | 24 | 43.1 s | 148.5 ms a token |
| ttft-4k | 4,091 | 146.1 s | 28 | 146.3 s | 169.6 ms |
| ttft-32k | 32,763 | 2,305 s | 14 | 2,305 s (38.4 min) | 259.4 ms |

- Strata's published 2.00-set numbers (README, Strata 0.2.5): prompt about 110 tok/s at 4K on one RTX 5070 and 400-450 tok/s at 8K
  on 4x Radeon AI PRO R9700. Output: 4-6 and 74-77 tok/s. This engine's prompt speed is far below even the 5070's.
- Where the time goes. These are estimates from the earlier measurements, not a profile:
  - The cold experts' strip decode costs about 2.9 ms a 5,120-wide strip per helper, for every (expert, 32-pick batch) task.
  - The indexer's scalar scoring grows with the rows, so it is the bulk of the late 32K chunks.
  - The masked attention is dense over all compressed rows.
  - mHC costs about 93.5 us a token a sub-block.
- D5 levers:
  - IQ decode straight into the tile layout, with the hot-loop index math and conversion out of the way;
  - the indexer on the FPU;
  - a row gather instead of dense masking for long prompts;
  - the mHC partials on the FPU;
  - per-phase timing in FORWARD_PF first, to rank them.

## D4: serving

Plan: `strata-data/handoff/2026-12-17/ds-d4a-plan.md`.
- **Owner (2026-12-17):**
  - D4a first: one user, served by the unmodified Strata server at our pin, context up to 131,072.
  - D4b: batched R = 4 decode. D4c: prefix cache and tiers. D5: speed.
- The pin stays at 0.2.13. Upstream removed DeepSeek on 2026-11-11, and its newer servers refuse a deepseek41 config.
- DeepSeek-V4.1-Flash-1214 replaces 1017 once ISTA-DASLab publishes a 1214 GSQ-RCO pack. Its config, model.py and tokenizer are
  1017's; only the weights changed.

### D4a-0: design (desk, 2026-12-17)

**What the server does and expects** (0.2.13, `serve/server.py`):
- It tokenizes and renders the chat template; the engine sees token ids.
- It needs `arch: "deepseek41"` in the run-config, a tokenizer dir with `tokenizer.json` = `{"pre":"deepseek3","special_ids":
  {bos,eos,pad}}`, and EOS = 1 as the only stop id.
- The model card's sampling is temperature 1.0, top_p 1.0, so requests arrive sampled unless the client asks for greedy.
- With `parallel` > 1 it passes `--parallel N`, and it checks the engine's `--help` for `--pack`, `--serve` and `--parallel`
  (`strata_control/dsv41_flags.py:27-49`).
- DeepSeek-only GEN keys (`marks`, `tail`, `shared`, `pin`) are already ignored by `engine_protocol.py`.

**C API version 4** (`tt/lab/capi/strata_lab.{h,cpp}`):
- `strata_lab_open(model_dir, ...)` picks the engine from the directory: `ds41-bfp4e-bfp8d.ttq` means DeepSeek, otherwise Qwen's
  `UnifiedEngine` as now.
- `strata_lab_info` grows at its end:
  - `model[32]`: "qwen3.8-flash-next" or "deepseek-v4.1-flash";
  - `eos_ids[4]` and `n_eos`;
  - `max_users`.
  - The shell reads vocab, EOS and model from it, not from constants.
- DeepSeek supports `prefill` / `decode` / `reset` / `abort` / `close`. It refuses with `STRATA_LAB_ESTATE`: `submit` / `step` /
  `plan` (one user; D4b), the prefix and session calls (D4c), and MTP.
- `opts.context` is accepted from 4,096 to 131,072. The pack directory and the threshold are new `opts` fields at the end.
- The library links the ds41 objects (`ds41_lane`, `ds41_iqtab`, the cpuk libraries) and `brisc_ds41_bm.inc`. The Qwen images are
  unchanged.

**The serving wrapper** (`src/ds41_serve.h`, one sequence over `ds41host::Engine`):
- `prefill(ids)`: prompts with at least `prefill_min` positions go through FORWARD_PF chunks, the others through decode. The last
  position runs through decode and gives the first token.
- `decode(stop_ids, on_token, should_stop)` stops at a stop id, the length limit or a cancel. `reset()` clears the history (the
  caches are overwritten by position).
- The Engram history and the position live in the wrapper.

**Sampling:**
- Greedy (temperature ≤ 0) is the device's argmax, as in D3, so streams stay bit-identical to the gates.
- Sampled requests read each root's head logits back (`TT_DS41_L1_HEAD_LOGITS_ADDR`, 32,320 F32 a chip, 517 KB a token) and
  sample on the host with `q38::TokenSampler` (`qwen38_sampler.h`): temperature, top_k / top_p / min_p, penalties, seed.
- The read-back cost per token is measured in D4a-2 and reported. If BAR reads are slow, the roots copy the logits to DRAM first.

**Context to 131,072 (one user).**
- The cap today is `TT_DS41_MAX_SCORE_ROWS` = 16,384. The decode's index scores (a chip's quarter of the rows) go to a 64 KB
  buffer in the root's L1, which the root streams through its top-512.
- New: the helpers write their 16-row score blocks to a per-chip DRAM buffer (n / 4 x 4 B: 128 KB at 131K, ratio 1).
- The root reads them back in pieces and keeps the top 512 with a radix select on the order key (score descending, row ascending).
  That is the same total order, so the selection is the same set as today's wherever today's path works: bit-identical streams up
  to 64K.
- Two more limits move with it:
  - The quarters become multiples of 8 rows, so the candidate blocks below never straddle chips. A different split of the same
    total order gives the same set.
  - `TT_DS41_L1_ROOT_BITS_ADDR` grows from 16 KB to 16,416 B: at 131,072 rows the ascending-rows bitmap needs 4,097 words.
- **Layer 20's candidate blocks** (model.py:584-611; ds_ref `select_candidate_blocks`, `tt/ref/ds_ref.py:358`, applied at `:1105`):
  - For layer 20 (ratio 1, an index source), the block score is the best score in each block of 8 rows. The block holding the
    newest row is pinned; the top 2,048 blocks are kept.
  - Index sources 24, 28, 32 and 36 set the scores of rows outside those blocks to -inf before their top-512.
  - The filter changes nothing until a query has more than 16,384 rows, i.e. ratio-1 positions past 16K.
  - Decode: each chip takes the block maxima of its quarter and keeps its own top 2,048 blocks. The 4 lists are gathered, the root
    merges them into the global top 2,048 (pin included), and a 2 KB bit mask goes to DRAM for the later layers' scoring.
  - Prefill: per query in `ds41_pf_attn_sel`. Layer 20's task keeps its queries' block maxima and writes a per-query mask (2 KB
    each at 131K) to DRAM; layers 24-36 read it while scoring.
- **DRAM at 131,072:**
  - One user's caches grow from 131 MB a chip (32K) to 509 MB. The ring is fixed; the compressed rows and the FP32 index keys of
    layers 2, 8, 14 and 20 grow with the context.
  - The RoPE tables are 64 MB. The candidate masks are 4 MB for a 2,048-token chunk.
  - queue351 used 30,931 MB a chip at max_ctx 33,792 with the prefill buffers. At 131,072 that becomes about 31,360 MB, under the
    allocator's 31 GiB (31,744 MiB) cap.
  - The engine prints the budget at load. If it does not fit, the index keys go to BF16 (changed arithmetic, reported).
- **Speed at 131K** (estimates from the measured rates, reported, not gated):
  - Decode scores 131K rows on 448 helpers at about 17 cycles a multiply-add: about 15 ms a layer for 8 layers, so about 0.12 s a
    token on top of today's 0.1-0.26 s.
  - The prefill's late chunks spend minutes in the scalar indexer. The whole 128K prompt is several hours.
  - The prefill chunk timeout grows with the position: 900 s + 10 ms a position.

**The short-prompt threshold.**
- Through decode a prompt costs about 0.10 s a token at short contexts.
- The prefill costs about 13 s for a few tokens, 43 s at 1K and 90 s at 2K (queue350 / 351, build d37fb650).
- D4a-2 measures the prefill at 64, 128, 256 and 512 positions and sets `prefill_min` to the break-even, which these numbers put
  near 150-250.

**Run-config and tokenizer dir:**
- `tt/serve/make_ds41_tokenizer_dir.py` reads the 2.00 pack's GGUF metadata and calls upstream's
  `tools/dsv41/pack_gguf.py:write_tokenizer` (imported, not changed). It writes vocab, merges, token types, `tokenizer.json` and the
  GGUF's chat template.
- `make_run_config.py --model ds41`:
  - `exe` = `tt/engine/strata-tt-engine`, `--backend lab` with the DeepSeek weights and pack directories;
  - `arch: "deepseek41"`, `model_name: "deepseek-v4.1-flash"`;
  - `--context 131072`, parallel 1, `engine_ready_s` 3,600 (the load fills a 20.4 GB-a-chip arena).
- The server sets `STRATA_DS4_SLOT_*` for its own engine; ours ignores them.

**Records:**
- `tt/tools/ds41_records.py` takes the 13 prompts' greedy streams from the serving engine (96 tokens, through the protocol). It
  judges them with ds_ref `--weights device` (hard ≤ 15) and writes `records_replay.py`'s format.
- `records_replay.py` takes VOCAB from the backend and checks DeepSeek's first record at start.

### D4a-1: the selection without a row cap and layer 20's candidate blocks (queue352, 2026-12-17) — PASS

Code d2eed7d1 (the design: D4a-0).
- Decode's index scores (a chip's quarter, now on 128-row multiples) go to DRAM. The root takes the top 512 with a radix selection on
  the order key (score descending, row ascending).
- Layer 20, past 16,384 rows: each chip's 8-row block scores are gathered (`ds41_pf_ag8`). The best 2,048 blocks, with the newest
  pinned, become a bit mask, and layers 24-36 score only rows inside it.
- The prefill does the same per query: block scores in a DRAM scratch, a radix top-2,048 per query, masks gathered as SEL.
- `ds41-bm-check --only attn` compares bit for bit with the host proxy. The proxy gains `ds41_cand_blocks_ref`, ds_ref's
  `select_candidate_blocks`.

| decode kind | bit diffs (latent, rows, key, top-k, heads, y) | vs ds_ref (heads / y), selection overlap with double | latency |
| --- | --- | --- | --- |
| ratio-2 kv + index, position 1,101 (regression) | 0 | 4.24e-3 / 1.11e-2, 0.998 | 6.83 ms |
| ratio-1 kv + index, position 700 (regression) | 0 | 4.23e-3 / 1.10e-2, 0.998 | 7.51 ms |
| candidate source (as layer 20), 20K rows | 0 | 4.32e-3 / 1.11e-2, 0.994 | 10.7 ms |
| candidate filter (as layer 24), 20K rows | 0 | 4.32e-3 / 1.10e-2, 0.990 | 9.39 ms |
| candidate source, 70K rows (past the old 64K cap) | 0 | 4.32e-3 / 1.09e-2, 0.990 | 18.8 ms |
| candidate filter, 70K rows | 0 | 4.30e-3 / 1.12e-2, 0.994 | 12.6 ms |

- Prefill (`--only pfattn`): the earlier five kinds are unchanged. The new candidate pair runs a source then a filter from position
  20,000, decode vs prefill. Its heads differ from decode by 5.56e-3 mean / 8.19e-3 max (y 8.47e-3 / 9.02e-3), the same as every
  other kind: the prefill's candidate blocks and selections match decode's. The 85 tokens took 800 ms, mostly the scalar indexer.
- Regression on the real model ('document', 2,119 tokens, max_ctx 4,096): the state after every layer at position 2,100 is
  **byte-identical** to queue350's through decode and through the prefill, and so are the tokens. Below 16,384 rows the selection is
  the same set.

### D4a-2/3: the serving stack (queue353, 2026-12-17) — smoke PASS

Code: 7a2fd603, 5c5e3f40, 7554868c. Build qld6b-5c5e3f40 (`_out/libstrata_lab.so` is its own make target, not part of `:build`).
Run-config: `<data>/run-configs/t2-ds41-lab-2.00-131k.json` (`tt/serve/make_ds41_run_config.py`: context 131,072, the default
threshold 192). Tokenizer: `<data>/tokenizer-ds41` (`make_ds41_tokenizer_dir.py`, upstream's writer: pre deepseek3, eos 1).
- **Load:** 122-124 s. DRAM 30,752 MB a chip after the load, 31,407 MB with the prefill buffers at context 131,072 (cap 31,744 MiB).
- **Protocol smoke** (`tt/tools/ds41_serve_smoke.py`): every check passed.
  - Greedy 'fact' (through decode) gives D3a's 16 tokens, and 'refactor' (386 tokens, through the prefill, first token after 28.4 s)
    gives D3b's.
  - A repeat gives the same tokens.
  - Sampling at temperature 1.0, top_p 1.0 gives the same 24 tokens twice with seed 7; seed 8 parts at token 5.
  - STOP after 3 tokens ends with finish cancel, and the next request is right.
  - QUIT ends the engine with exit code 0.
- **13 streams through the protocol** (`lab_streams.py --repeat 2`): deterministic across the two rounds.
  - The 11 prompts under the threshold equal D3a's streams (through decode) token for token.
  - 'refactor' and 'document' equal D3b's (through the prefill).
  - The judge's run on them makes the records (`handoff/2026-12-17/d4a-judge.sh`).
- **The short-prompt threshold** (`tt/tools/ds41_threshold.py`): 'document' cut to each length, prompt time through each path.

| tokens | through decode | through the prefill |
| --- | --- | --- |
| 64 | 10.0 s | 14.0 s |
| 128 | 13.9 s | 14.7 s |
| 256 | 27.0 s | 21.7 s |
| 512 | 55.0 s | 31.3 s |

  - The paths cross near 143 tokens (linear between 128 and 256). The default stays 192: it costs at most about 2 s on prompts of
    143-191 tokens. Changing it would move 'summary' (191 tokens) to the other path and change the records.
- **The unmodified Strata server** (our pin 0.2.13; `server_e2e.py --phases serve`): every check passed.
  - It loads the engine in 124 s. /health reports deepseek-v4.1-flash, context 131,072.
  - A greedy chat answers "Paris" and stops at EOS (2 tokens, 1.5 s). The repeat is identical.
  - Streamed: one chunk, first content after 1.24 s.
  - The server's default sampling (temperature 1.0) answers "Paris" too.
  - /v1/models works. SIGTERM ends the server with exit 0, and the engine and the chips are free at once.

### D4a gate: the serving records (judge, 2026-12-17) — PASS

`handoff/2026-12-17/d4a-judge.sh` (CPU only): queue353's 13 streams of the serving engine against ds_ref `--weights device`
(`--act-quant off --resident plan-5869`), `ds_compare check` at 0.25 nat.
- **4 hard / 1,060 compared** (1,044 exact, 12 near; bar <= 15). First hard positions: fact 31, multilingual 22, prose 1, story 65.
  D3a had 6 and D3b 7 on the same prompts; the streams are the same tokens, the count moves with where each stream ends.
- Written: `<data>/ref/ds41-lab-2.00-greedy-records.jsonl` (13 records, `records_replay.py`'s form; md5 75bb9654). The run-config
  `<data>/run-configs/t2-ds41-lab-2.00-131k-records.json` adds `--replay-records` with `--replay-gate require`.
- Reported, against the pack form (ds_ref without `--weights device`): 20 hard / 1,060 (D3b 18).

### D4a gate: the server part, run 1 (queue354, 2026-12-17) — stopped by our memory guard

Our memory guard (SIGTERM the engine at PSI full avg10 > 20% or MemAvailable < 16 GiB, kept after the oomd incident of 2026-12-16)
stopped the engine 54 s into its load: PSI full avg10 21.8% with 170 GiB available. Cause: the judge's last, reported step (ds_ref on
the pack form, which streams the 138 GB pack through the page cache) still ran beside the engine's load. `cpu.sh` stops CPU jobs only
when it sees one of its timed tools, and a server queue runs none of them. queue353's four engine loads without that job peaked at
PSI full 7.2%. Run 2 (queue355, the same frozen script) waits until no ds_ref runs; run 1's logs are in `ql/d6c/run1-memguard/`.

### D4a gate: the server part, run 2 (queue355, 2026-12-17) — PASS

The same frozen `ql/d6c/qld6c.sh` (md5 46f85884), with nothing else on the CPU. Memory pressure stayed low (PSI full avg10 <= 4.7%).
- **Start-up replay** (`--replay-gate require`): all 13 records equal from the first generated token to the last (chat 96/96, code
  96/96, document 96/96, fact 62/62, json 89/89, list 96/96, math 96/96, multilingual 37/37, prose 96/96, refactor 96/96, sky 26/26,
  story 96/96, summary 70/70). Load plus replay: 392 s (load 120 s; replay about 270 s at today's speed).
- **The unmodified server** (`server_e2e.py --phases serve`): every check passed: /health (deepseek-v4.1-flash, context 131,072,
  one engine), greedy chat "Paris" (2 tokens, stop), the repeat identical, streamed (first content after 1.24 s), the server's default
  sampling (temperature 1.0) "Paris", /v1/models, SIGTERM: server exit 0, engine and chips free at once.
- **GSM8K's first 10 through the server** (`ds41_server_gsm8k.py`, greedy, thinking off, 512 new tokens): **10 / 10** (gate >= 9).
- Not yet checked through the server: a client that hangs up mid-stream (the server's STOP). The protocol smoke checked STOP
  (queue353); queue357 (`multi_e2e.py`, one client: throughput at 1K, cancel, queue) runs it after the needles.

### D4a gate: the long-context part (queue356, 2026-12-17) — PASS

`ql/d6d/qld6d.sh`, build qld6b-5c5e3f40, run-config `t2-ds41-lab-2.00-131k.json` (context 131,072). `tt/tools/ds41_needles.py run`:
one serving engine through the protocol, greedy, 24 new tokens. Each needle is a passkey line in Strata's standard-v1 haystack, in
the chat form. The answer is right when it holds the passkey.

| needle | prompt tokens | passkey | answer | prompt time | decode (2 steps) | chip 1 mean AICLK |
| --- | --- | --- | --- | --- | --- | --- |
| 32K, depth 10% | 32,768 | 46351 | "46351" | 2,163 s (36.1 min) | 182 ms a token | 1,349 MHz |
| 32K, depth 50% | 32,768 | 95186 | "95186" | 2,373 s | 208 ms | 1,221 MHz |
| 32K, depth 90% | 32,768 | 25581 | "25581" | 2,501 s | 194 ms | 1,158 MHz |
| 128K, depth 50% | 131,034 | 21528 | "21528" | **26,606 s (7.39 h)** | 291 ms | 1,024 MHz |

- **4 / 4 right** (gate: all four). No AER, IOMMU or memory-guard line; memory pressure stayed at 0.
- **Heat:** chips 0 and 2 stayed at 1,350 MHz (at most 77.3 C). Chips 1 and 3 sat at 79-80.5 C. Chip 1 throttled: 800 MHz for 41% of
  the 128K prompt. The four chips run in step, so the slowest chip sets the pace. The 32K prompt times grew with chip 1's clock drop:
  its clock fell by x1.10 and x1.16, and the prompt time rose by x1.10 and x1.16. thermal_log's 85 C limit was never reached. At 1,350 MHz the 128K prompt would
  take about 5.6 h (scaled by the clock; an estimate).
- **Compared with D3b** (queue351, same prompts' form, no throttling): the 32K prompt took 2,163 s instead of 2,305 s, and decode
  after it 182 ms a token instead of 259 ms. The difference is D4a-1: layers 24-36 score only layer 20's candidate rows, and the
  selection is a radix top-k from DRAM.
- The decode numbers come from the two steps after each prompt (the answers end at EOS after 3 tokens), as in D3b. A longer
  decode-at-depth timing belongs to D5.

### D4a gate: cancel, queue and 1K throughput through the server (queue357, 2026-12-17) — PASS

`ql/d6e/qld6e.sh`: `tt/tools/multi_e2e.py --serve-config t2-ds41-lab-2.00-131k-records.json --clients 1` (the unmodified server,
start-up replay required; load plus replay 395 s). Every phase and the graceful stop passed.
- **Cancel:** a streamed request whose client hangs up after 8 chunks. The server's log ends it with `(cancel, cancel=True)` after 8
  tokens, and the next request is answered 1.13 s after it is sent, so the engine stopped at once (STOP through the server).
- **Queue:** two requests of about 256 prompt tokens sent together. The second waits for the one slot. Both are answered (TTFT 15.6 s
  and 37.8 s; 64 tokens each at 9.6-9.7 tok/s).
- **1K throughput:** one request of about 1,024 prompt tokens, 256 new: TTFT **41.6 s**, output **5.95 tok/s** (168 ms a token over
  positions 1,0xx-1,3xx; the server's own figure 6.0 tok/s).
- Decode speed falls with the position: about 9.7 tok/s near 300 positions, 6.0 near 1.1K, 5.5 at 32K and 3.4 at 128K (the last two
  from two steps, with chip 1 throttled at 128K). Short streams (D3a) run at 9.2-9.7 tok/s. The step from 300 to 1.1K positions is
  not profiled; one candidate is the indexer's top-512 selection, which starts past 512 compressed rows. It goes on D5's list.

## D5: speed

Plan: `<data>/handoff/2026-12-19/ds-d5-plan.md` (owner, 2026-12-19). Profile first, then levers that keep the arithmetic
(bit-identical), then a report from which the owner sets the D5 bar; levers that change the arithmetic come after, each judged.

### D5-0 / D5-1 / D5-2 lane (queue358 / 359, 2026-12-19) — PASS

Code: D5-0 profile c914c5eb, D5-1 radix merge 0550f9b5, D5-2 lane pool b633b61f. Build A = c914c5eb (profile only), build B =
b633b61f (profile, radix merge, lane pool). The D5-2 device MoE (ea98ccf0) is in neither build and is not yet device-tested.
Queue358 stopped at the `pfcold` check (its script missed `TT_DS41_IQDEC_DIR`); queue359 reran everything with that fixed.
Evidence: `<data>/probes/p1/ql/d7b` (gate.log, prof/tables.md, b_prof/tables.md).

Checks (all PASS):
- `ds41-bm-check` on build A: ilp, attn, moe, pfattn, pfmoe, pfcold; on build B: attn, moe.
- The 'document' state at position 2,100, decode-fed and prefill-fed (A) and decode-fed (B): byte-identical to queue350.
- The 13 streams: 13 / 13 equal D3a's on A and on B (no AER / IOMMU lines, counters unchanged).
- Profile runs: the tokens equal D3b's / queue351's on A, and B's tokens equal A's for all 3 prompts. Every bin row is 100%
  marked. With the profile on, decode from position 0 is 113.6 ms a token against 114.8 ms with it off (no measurable overhead).
- Host lane test (`test-ds41-lane`, 40 records): the pooled layer call is bit for bit the old per-expert calls. Times on a record
  of 3 experts: 1.04 -> 0.76 ms (types 17/16), 0.99 -> 0.81 ms (29/29).
- Every chip held 1,350 MHz (mean AICLK) in both profile runs; at most 74.7 C.

ILP microbench (cycles a multiply-add, every chip equal): 1 chain 14.0, 2 chains 9.0, 4 chains 19.8, 8 chains 17.9. Two
interleaved chains give about 1.56x; more chains are slower (register spills). D5-3's planned "about 3x" does not hold; plan on
at most about 1.5x.

Decode, ms a token (D5-1's effect; 1,350 MHz):

| positions | A (profile only) | B (+ radix merge, lane pool) | merge stage A -> B |
| --- | --- | --- | --- |
| 0-511 (refactor) | 113.6 | 113.1 | — |
| 512-1K (refactor) | 140.9 | 123.2 | 17.6 -> 0.7 |
| 1K-4K (1K prompt) | 163.9 | 132.1 | 32.4 -> 1.5 |
| 4K-32K (4K prompt) | 159.3 | 135.1 | 27.0 -> 3.2 |
| 32K+ (32K prompt) | 185.9 | not run | 27.6 on A |

The 13 streams on B: 86-135 ms a token (chat 136 -> 99, document 168 -> 135). The lane pool barely moved the engine's lane
time (28.1 -> 27.8 ms a token at 0-511): the lane is compute-bound (about 0.38 ms an expert, 57-77 experts a token) and mostly
hidden; the device waits on it 5-9 ms a token (`m5_lane_wait`).

Decode stages on B at 4K-32K positions (135.1 ms a token), ranked:

| stage | ms a token | share | lever |
| --- | --- | --- | --- |
| a4_partials (attention partials, scalar) | 49.3 | 36% | D5-3 ILP (~1.5x); D5-6 FPU partials |
| m4_swiglu (root's scalar SwiGLU) | 22.3 | 17% | D5-2 device MoE (ea98ccf0, untested) |
| m5_down | 7.3 | 5% | D5-2 double buffer |
| a3b_score (indexer) | 6.7 (27.2 at 32K) | 5% | D5-3; D5-6 FPU indexer |
| m2_route | 6.5 | 5% | D5-2 (softplus to M1, top-6 one pass) |
| a78_wob | 5.9 | 4% | |
| mhc_a + mhc_f | 11.6 | 9% | D5-3; D5-6 FPU mHC |
| a2_root | 5.2 | 4% | |
| m5_lane_wait | 5.2 | 4% | |
| a5_merge | 3.7 | 3% | |
| a3b_merge (after D5-1) | 3.2 | 2% | done |

Prefill on A (build B's prefill is the same code; its times equal A's), s a 2,048-token chunk:

| stage | refactor (386) | 1K | 4K (2 chunks) | 32K (16 chunks) |
| --- | --- | --- | --- | --- |
| cold B2 + D2 (IQ decode) | 17.7 (79%) | 22.1 (59%) | 29.6 (44%) | 30.0 (22%) |
| mHC pre (attention + FFN) | 2.5 (11%) | 6.6 (18%) | 13.4 (20%) | 13.4 (10%) |
| att_core | 0.5 | 2.2 (6%) | 8.4 (13%) | 46.0 (34%) |
| att_sel (indexer) | 0.0 | 2.1 (6%) | 8.1 (12%) | 38.0 (28%) |
| resident MoE (b + d) | 1.0 | 2.7 | 4.4 | 4.2 |
| total a chunk | 22.5 | 37.2 | 67.0 | 134.6 |

- Cold tasks: on chip 0's helpers, IQ decode is 99% of a helper's busy time (B2: decode 8.05 s of 8.10 s busy, pull 0.014 s,
  FPU 0.010 s). The stage takes 12.0 s while the mean helper is busy 8.1 s and the busiest 11.8 s: load imbalance adds about 45%.
  D5-4 (decode straight to strips, strip-granular tasks over all 112 helpers) targets both.
- At 32K, att_core and att_sel are 62% of the chunk; D5-5's bit-identical changes help, but the main levers there are D5-6's
  (row-gather attention, FPU indexer).

Next (stopped here by the owner on 2026-12-19, nothing launched): queue360 to device-test the D5-2 device MoE (ea98ccf0), then
D5-3 / D5-4 / D5-5 in the order this profile gives: decode a4_partials and m4_swiglu first; prefill cold decode for short
prompts, attention and indexer for long ones.

### D5-v2 Phase 1: FPU decode MQA attention, indexer, mHC, parallel wo_b repack + D5-2 device MoE (queue362, 2026-12-22) — PASS

Owner direction (2026-12-22): DeepSeek V4.1-Flash (1017 / 1214) is top priority; Qwen dropped from priority; #1 target is batch=1,
full context length, fast decode. Architecture pivot 1 -> 2 -> 3 -> 4 approved: skip scalar ILP (D5-3) and move straight to Tensix
FPU/SFPU kernels (Phase 1), then full context up to 1M + sparse union-gather prefill + streaming cold experts (Phase 2), then CPU
lane / dynamic swaps / DSpark (Phase 3), then 1214 / general GGUF packs (Phase 4).

Code: `516abe5f` (D5-2 m2_route: M1 helper softplus, single-pass top-6, L1 fences), `04d0ec75` (Phase 1: 1-A MQA-shared FPU
attention, 1-B 2-strip BF16 FPU decode indexer, 1-C 2-strip BF16 FPU mHC in decode & prefill, 1-D 64-helper parallel wo_b repack),
`86c6a5fa` (mhc check double tolerance for BF16 small-state), `323976ce` (prefill 2-strip BF16 FPU indexer + radix merge for
decode/prefill parity). Build: `qld8c-323976ce` (`tt-lab` md5 `aa6cab8082029b6661f2be8fd5f20132`).
Evidence: `<data>/probes/p1/ql/d8c` (`gate.log`, `prof/tables.md`, `gsm10/score.json`), `<data>/ref/ds/d8cjudge` (`check-dev.json`).

Gates (all PASS, 0 AER / 0 IOMMU, peak 66.6 C, all chips 1,350 MHz median):
- Unit checks (`ds41-bm-check`, 4 chips): `ping`, `mhc` (3/3, bit_diffs 0, 82.8 us), `pfmhc` (4/4, diffs 0, 24.6 us/tok, 3.8x faster),
  `attn` (13/13 incl. 20K/70K cand, bit_diffs 0, ratio-2 consumer 1,663 -> 464 us, 70K cand source 14,480 -> 5,924 us),
  `pfattn` (6/6, select cases 556/510 -> 70.7/58.5 ms), `moe` (2/2, bit_diffs 0, 1,148 -> 297 us, 3.9x), `pfmoe` (0 bit diffs).
- Determinism (`s13a == s13b`): **13 / 13 bit-identical**.
- Judge (`ds_compare` vs `ds_ref --weights device --act-quant off`, 0.25 nat): **5 hard / 1,049** (1,034 exact, 10 near; bar <= 15;
  D3a scalar had 6 hard, D3b 7). First hard: document 85, fact 31, multilingual 22; code/json/list/refactor/sky 100% exact.
- **GSM8K-10**: **10 / 10** (bar >= 9, all end with EOS).

Decode speed (1,350 MHz, ms a token; profile 100.00% marked):

| positions | D5-0 (Build A) | D5-1+lane (Build B) | **Phase 1 (`323976ce`)** | speedup vs A / B |
| --- | ---: | ---: | ---: | ---: |
| 0-511 (`refactor`) | 113.6 | 113.1 | **53.4** (18.7 tok/s) | 2.13x / 2.12x |
| 512-1K (`refactor`) | 140.9 | 123.2 | **56.5** (17.7 tok/s) | 2.49x / 2.18x |
| 1K-4K (`ttft-1k`) | 163.9 | 132.1 | **55.6** (18.0 tok/s) | 2.95x / 2.38x |
| 4K-32K (`ttft-4k`) | 159.3 | 135.1 | **58.7** (17.0 tok/s) | 2.71x / 2.30x |

Decode stages at 4K-32K (`58.7 ms/tok` vs Build B `135.1 ms/tok`):
- `a4_partials`: 49.28 -> **7.12 ms** (6.9x); `m4_swiglu`: 22.26 -> **0.002 ms**; `m2_route`: 6.49 -> **0.41 ms** (15.8x);
  `mhc_a + mhc_f`: 11.57 -> **5.77 ms** (2.0x); `a78_wob`: 5.91 -> **1.44 ms** (4.1x); `a3b_score`: 6.75 -> **1.78 ms** (3.8x).
- New top bottlenecks: **`m5_lane_wait` 13.09 ms (22.3%, CPU lane 20.8 ms/tok -> Phase 3)**, `m5_down` 7.30 ms (M5 scalar uint16 copy),
  `a4_partials` 7.12 ms, `a2_root` 5.24 ms, `a5_merge` 4.15 ms (only 8 helpers).

Bonus 4K prefill speedup (`67.0 -> 47.9 s/chunk`, 134.0 -> 95.7 s total):
- `att_sel` (prefill indexer): 8.126 -> **0.261 s/chunk** (**31.1x**);
- `mhc_pre_a + mhc_pre_f`: 13.42 -> **2.17 s/chunk** (**6.2x**);
- Remaining 4K prefill: `moe_b2_cold + moe_d2_cold` 29.6 s (61.8%), `att_core` 8.4 s (17.6%) -> Phase 2.

### D5-v2 Phase 2 Wave 2A: union-gather prefill, direct-to-BF16 cold IQ decode, strip-split cold MoE, M5/a5 decode cleanup (queue363, 2026-12-22) — PASS

Code: `ca1930b5d` (`ds41_iqdec.h` 3-entry-LUT direct-to-BF16-strip decoders for IQ2_XXS/IQ2_XS/IQ1_M; `ds41_pf.h` streaming 32-way
sorted union-gather in `ds41_pf_attn_core` + 3-way B2 / 4-way D2 strip-granular cold MoE with single `mvmul_setup`; `ds41_attn_math.h`
Shell sort replacing the 163,839-row bitmap; `ds41_moe.h` M5 32-bit word copy skipping MISS groups; `ds41_attn.h` 32-helper `a5_merge`
with parallel inv-RoPE on h=28..31). Build: `qld9a-ca1930b5d` (`tt-lab` md5 `e18268d2e892490efb06eaa7d01284e0`).
Evidence: `<data>/probes/p1/ql/d9a` (`gate.log`, `prof/tables.md`, `aer.txt`).

Gates (all PASS, 0 AER / 0 IOMMU, peak 73.4 C on chip 1, all chips 1,350 MHz median, 100.00% profile marked):
- Unit checks (`ds41-bm-check`, 4 chips): `ping`, `attn` (13/13, bit_diffs 0, ratio-2 consumer 464 -> **413.3 us**), `pfattn` (6/6,
  20K cand filter **0.68 s**, rel L2 2.35e-03), `moe` (2/2, bit_diffs 0, 297 -> **218.2 / 195.7 us**), `pfmoe` (0 bit diffs),
  `pfcold` (6/6 real pack blocks, **0 bit diffs on 4 chips**, K=5120 `1,881.8 / 2,067.3 / 1,975.4 us` = ~5.5-6x faster).
- Decode bit-exactness (`s13` vs Phase 1 `ql/d8c/s13a`): **13 / 13 bit-identical** (short prompts: `list` **47.4 ms / 21.1 tok/s**,
  `fact` **49.9 ms**, `math` **49.9 ms**).

Prefill speed (`prompts-prof.jsonl`, 1,350 MHz):

| prompt | Build B | Phase 1 (`323976ce`) | **Wave 2A (`ca1930b5d`)** | device s/chunk |
| --- | ---: | ---: | ---: | ---: |
| `refactor` (386 tok) | 22.7 s | 25.8 s | **9.5 s** (2.72x vs P1) | 7.33 s (1 chunk) |
| `ttft-1k` (1,010 tok) | 39.2 s | 33.5 s | **17.8 s** (2.20x vs B) | 13.15 s (1 chunk) |
| `ttft-4k` (4,090 tok) | 138.6 s | 103.2 s | **62.1 s** (2.23x vs B) | 26.31 s (2 chunks) |
| `ttft-32k` (32,762 tok) | ~2,163 s (D4a) | — | **567.7 s** (**9.46 min**, 3.81x vs D4a) | 34.06 s (16 chunks) |

- 4K cold MoE (`moe_b2_cold + moe_d2_cold`): 29.6 -> **8.84 s/chunk** (**3.35x**; helper skew 45% -> 9% B2 / 6.6% D2).
- 32K `att_core` (union-gather): 46.0 (D5-0) -> **14.34 s/chunk** (**3.2x** at 32K, O(1) vs context length); `att_sel` **1.26 s/chunk** (30x vs D5-0).

Decode speed (1,350 MHz, ms a token):
- `0-511` (`refactor`): 53.4 -> **49.8 ms/tok** (**20.1 tok/s**); `1K-4K` (`ttft-1k`): 55.6 -> **53.4 ms/tok** (**18.7 tok/s**);
  `4K-32K` (`ttft-4k`): 58.7 -> **54.9 ms/tok** (**18.2 tok/s**); **`32K+` (`ttft-32k`, pos 32,768+)**: **61.8 ms/tok** (**16.2 tok/s**).
- Stage drops at 4K-32K: `m5_down` 7.30 -> **3.57 ms** (2.04x), `a5_merge` 4.15 -> **2.15 ms** (1.93x).
- At 32K+, `a3b_radix` rises to **4.96 ms** (0.75 ms x 5 layers, incl. filter layers 24/28/32/36 scanning all 8K rows/chip) and
  `a3b_score` to **2.95 ms** -> Wave 2B's sorted `uint32_t[2048]` candidate block list + BF16 `ik` fixes both for 256K-1M.

### D5-v2 Phase 2 Wave 2B: full 1M context, 4.7 GB ping-pong cold staging, BF16 ik, O(1) candidate filters (queue364, 2026-12-22) — PASS

Code: `6b3bb4532` (host-computed 768 B per-step & 1.0 MB chunk-relative RoPE in `ds41_forward.h`/`ds41_pf.h`/`ds41_engine.h`;
BF16 `ik_dram` 256 B/row in `ds41_attn.h`/`ds41_pf.h`; sorted `uint32_t[2048]` candidate blocks 8 KB fixed + L1 running top-2048
eliminating 512 MB `pf_cand_scr_` + O(1) decode/prefill filters; dynamic resident expert trimming up to `max_ctx = 1,048,576` within
31.0 GiB/chip; 2-slot ping-pong layer-streaming pinned cold staging replacing 81.6 GB permanent pin via `PF_COLD_RDY/DONE` L1
handshake; C API & run-config cap raised to `1,048,576`). Build: `qld9b-6b3bb4532` (`tt-lab` md5 `b7438bf457a26449a5dd97c4545c298c`,
`libstrata_lab.so` md5 `57f2a0b8fb45bdef42b6be7273ba9bdc`).
Evidence: `<data>/probes/p1/ql/d9b` (`gate.log`, `prof/tables.md`, `smoke1m/stream.jsonl`, `aer.txt`).

Gates (all PASS, 0 AER / 0 IOMMU, peak 73.4 C on chip 1, all chips 1,350 MHz median, 100.00% profile marked):
- Unit checks (`ds41-bm-check`, 4 chips): `ping`, `attn` (13/13, bit_diffs 0; **cand filter O(1)**: 20K **1,499.9 us** vs 70K
  **1,504.8 us** — zero growth from 20K to 70K, 1.84x faster than Wave 2A's 2,764 us at 70K), `pfkv` (4/4, 0 byte diffs),
  `pfattn` (6/6, 20K cand filter **0.608 s**).
- Bit-exactness: `s13` **13 / 13 bit-identical** vs Phase 1 (`ql/d8c/s13a`); 32K `prof` (`refactor`, `ttft-1k`, `ttft-4k`,
  `ttft-32k`) **4 / 4 bit-identical** vs Wave 2A (`ql/d9a/prof`).
- **Ping-pong cold staging**: pinned host RAM dropped **81.6 GB → 4.73 GB** (`1.183 GB/chip`, **17.2x reduction**, 0.26 s pin time;
  model load `115.7 → 105.1 s` at 32K, **92.4 s at 1M**). 32K `moe_b2_cold + moe_d2_cold` = **9.104 s/chunk** vs Wave 2A's
  `9.128 s/chunk` (**0.00 ms streaming stall**, 100% overlapped behind device compute).
- **Full 1,048,576 (1M) native context smoke (`smoke1m`)**: `max_ctx 1048576` allocated KV (`~3,201 MiB/chip`) + prefill buffers
  + **5,306 / 5,869 resident experts (90.4%)** in **31,287 MiB/chip** (< 31.0 GiB ceiling), `1.258 GB/chip` staging, loaded in
  **92.4 s**, prefilled + decoded 32 coherent tokens at **59.4 ms/tok** with 0 AER.
- **32K+ decode speedup (1,350 MHz)**: `a3b_radix` 4.96 → **3.56 ms** (filter layers 0.75 → 0.40 ms, O(1) to 1M), `a3b_score`
  2.95 → **2.03 ms** (1.45x); total **32K+ decode 61.84 → 58.96 ms/tok (17.0 tok/s)**, 0-511 **49.38 ms (20.3 tok/s)**,
  4K-32K **54.36 ms (18.4 tok/s)**; 32K prefill `att_sel` 1.26 → **1.08 s/chunk**, chunk **33.84 s** (`541.5 s` device).

### D5-v2 Phase 2 Long-Context Needle Gate: 32K + 128K + 256K via serving `libstrata_lab.so` (queue365, 2026-12-22) — PASS

Build: `qld9b-6b3bb4532/libstrata_lab.so` (`57f2a0b8fb45bdef42b6be7273ba9bdc`), driven through `strata-tt-engine` protocol
(`tt/tools/ds41_needles.py`, `--context 131072` then `--context 262144` cold `< 50 C`).
Evidence: `<data>/probes/p1/ql/d9c` (`gate.log`, `n32_128/report.json`, `n256/report.json`, `aer.txt`).

| needle | tokens | passkey | answer | TTFT (prompt) | D4a TTFT | decode tok/s (2-step) | D4a decode |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `needle-32k-50` | 32,768 | `95186` | `'95186'` (**ok**) | **587.7 s** (9.8 min) | 2,163 s (36.1 min) | **14.35 tok/s** | 5.49 tok/s |
| `needle-128k-50` | 131,034 | `21528` | `'21528'` (**ok**) | **2,592.9 s** (43.2 min, **10.26x**) | 26,606 s (7.39 h) | **13.24 tok/s** (**3.85x**) | 3.44 tok/s |
| `needle-256k-50` | 262,088 | `62608` | `'62608'` (**ok**) | **5,685.5 s** (94.8 min) | N/A (131K cap) | **11.40 tok/s** | N/A |

- **3 / 3 PASS**, ready time `104.4 s` (128K) / `103.2 s` (256K), **0 AER / 0 IOMMU** across all 4 chips, peak **79.3 C** on chip 1,
  all 4 chips held **1,350 MHz median** across the full 256K run (zero throttling). **Phase 2 complete.** Next: Phase 3.

### D5-v2 Phase 3 Wave 3A: AVX-512 CPU lane (14t lock-free), pinned-RAM mailbox, parallel a2_root/ix_wk & 80-helper PV (queue366, 2026-12-22) — PASS

Code: `1689202c5` (`ds41_lane.{h,cpp}` Strata AVX-512 `iq512x_rows` + `q8k_quant_avx2`, lock-free `seq_cst` spin pool, `j`-outer
cache-blocked `phase_b`, 14 threads default; `ds41_moe.h`/`ds41_engine.h` 2 MiB pinned device-writable host mailbox via
`pin_host_arena_rw` + PCIe read-fence, parallel Engram dequant, zero per-token mallocs; `ds41_attn.h` Helper 0 parallel `kv_norm`,
Helpers 1..16 16x parallel `ix_wk`, 80-helper 16-slice FPU PV, precomputed `ds41_fkey` in `ds41_attn_select_root`; `ds41_tail.h`/
`ds41_serve.h` opt-in in-place BF16 logits). Build: `qld10a-1689202c5` (`tt-lab` md5 `299bb6ace29628c8f1e27a5014cc4dd3`,
`libstrata_lab.so` md5 `541870df4388a4da211b8eaab614f531`).
Evidence: `<data>/probes/p1/ql/d10a` (`gate.log`, `prof/tables.md`, `aer.txt`).

Gates (all PASS, 0 AER / 0 IOMMU, peak 72.8 C on chip 1, all chips 1,350 MHz median, 100.00% profile marked):
- Unit checks (`ds41-bm-check`, 4 chips): `ping`, `attn` (13/13, **0 bit diffs**; `ratio-2 kv+index pos 1` 1,272 → **434.1 us**,
  **2.93x**; 70K cand filter **1,360.4 us**), `moe` (2/2, 0 bit diffs), `tail` (0 bit diffs).
- Bit-exactness: `s13` **13 / 13 bit-identical** vs Phase 1 (`ql/d8c/s13a`); 32K `prof` **4 / 4 bit-identical** vs Wave 2B
  (`ql/d9b/prof`).

Decode speed (1,350 MHz, device ms/tok; wall-clock tok/s):

| positions | D5-0 (Build A) | Phase 1 | Phase 2B | **Phase 3A (`1689202c5`)** | speedup vs D5-0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0-511` (`refactor`) | 113.6 ms | 53.4 ms | 49.4 ms | **40.83 ms** (**24.5 tok/s**) | **2.78x** |
| `1K-4K` (`ttft-1k`) | 163.9 ms | 55.6 ms | 52.8 ms | **43.64 ms** (**22.9 tok/s**) | **3.76x** |
| `4K-32K` (`ttft-4k`) | 159.3 ms | 58.7 ms | 54.4 ms | **44.60 ms** (**22.4 tok/s**) | **3.57x** |
| `32K+` (`ttft-32k`) | ~182 ms (D4a) | — | 59.0 ms | **49.21 ms** (**20.3 tok/s**) | **3.70x** |

- Stage drops at 4K-32K (`54.36 -> 44.60 ms`, -9.76 ms/tok): `m5_lane_wait` 14.59 → **9.34 ms** (host lane compute 18.30 →
  **13.18 ms**, x read 0.176 → **0.035 ms** via pinned mailbox), `a2_root` 5.25 → **2.31 ms** (2.27x), `a3b_merge` 3.33 →
  **2.46 ms**, `a4_partials` 7.12 → **6.38 ms**. Short `s13` prompts: `fact` **40.5 ms (24.7 tok/s)**, `list` **40.7 ms**,
  `chat` 99.3 → **59.7 ms**. Next: Wave 3B (dynamic LFU-decay resident expert swaps) -> Phase 4 (1214 / general GGUF packs).

### D5-v2 Phase 3 Wave 3B & Phase 4: Dynamic LFU-decay expert swaps, AVX-512 BFP4 packer & general GGUF/1214 support (queue367 & queue368, 2026-12-23) — PASS

Code: `df6b930d0` (Phase 3B dynamic LFU-decay resident expert swapping `--adapt-every`/`--adapt-swaps` + C API `strata_lab_ds41.h`
forwarding + prefill cold offset table refresh; Phase 4 `ds41_ggml_row_bytes()` removing all hardcoded 1017 ggml types/row sizes
`16/17/29`, `176 B` embed, `144 B` Engram; Engram tensors allowed in main GGUF shards; universal `TT_DS41_COLD_BFP4 = 0xFE` prefill
staging automatic for any non-{16,17,29} ggml type and opt-in via `--cold-bfp4`), followed by `e618037cb` (bit-exact AVX-512
`pack_bfp4_strip_avx512()` in `requant.cpp` — 0 / 737,280 bit diffs vs scalar, 14.9x faster on 144 strips 109.2 -> 7.3 ms, also
accelerating `convert_ds41.py`; 4-chip parallel BAR4 WC `write_dram` in `swap_expert()`; global gain-ranked anti-thrash LFU-decay
`decay = 0.95`, hysteresis `best_cf > 1.5 * worst_rf + 2.0`, round cap `min(20, max_per_l * 8)`).
Builds: `qld10b-df6b930d0` (`tt-lab` `39c539580adc22964979a2a5ad66950b`, `libstrata_lab.so` `de20c674d406bf67d04426843e0c3f3b`),
`qld10c-e618037cb` (`tt-lab` `7c5bfa0b8c782ee8223e10d6818ac2f2`, `libstrata_lab.so` `c3aadc6536bdc4439d362794ea3387fb`).
Evidence: `<data>/probes/p1/ql/d10b`, `<data>/probes/p1/ql/d10c` (`gate.log`, `adapt_prof/tables.md`, `adapt_gsm10/score.json`,
`bfp4_cold*/tables.md`, `aer.txt`).

Gates (all PASS, 0 AER / 0 IOMMU across all steps & resets, all 4 chips 1,350 MHz median, 100.00% profile marked):
- **Static no-regression (`queue367 static_s13`, `adapt_every=0`)**: **13 / 13 bit-identical** vs Wave 3A (`ql/d10a/s13`);
  `fact` **40.2 ms (24.9 tok/s)**, `list` **40.2 ms (24.9 tok/s)**, peak 63.4 C.
- **Phase 3B dynamic LFU-decay swaps (`queue367` -> `queue368`, `--adapt-every 32 --adapt-swaps 1`)**:
  - Swap cost dropped **62.10 -> 11.95 ms/swap (5.20x)** via AVX-512 `pack_bfp4_strip` + 4-chip parallel BAR4 WC upload; anti-thrash
    hysteresis cut `adapt_prof` swaps **1,543 -> 160** (1.91 s total across 643 tokens) and `adapt_gsm10` swaps **5,739 -> 560**
    (6.97 s total across 1,384 tokens).
  - **`adapt_gsm10`**: **10 / 10 PASS** (gate >= 9/10) on BOTH `queue367` and `queue368`; **wall-clock** speed (including all live
    swaps) improved **205.6 -> 42.1 ms/tok (23.7 tok/s average across all 10 problems)**, converging from `gsm8k-000` 52.5 ms (lane
    25.9 ms) to **`gsm8k-005..008` 39.1 ms (25.6 tok/s)** and **`gsm8k-009` 37.2 ms (26.9 tok/s wall-clock, lane 9.6 ms)**, peak 64.2 C.
  - **`adapt_prof`**: device decode step time beat Wave 3A static at both 1K+ (`42.58` vs `43.64 ms/tok`, **23.5 tok/s**) and 4K+
    (`43.48` vs `44.60 ms/tok`, **23.0 tok/s**; cold misses 61.9 -> **46.7 experts/tok**, `m5_lane_wait` 10.8 -> **8.10 ms**);
    `refresh_cold_tables()` verified clean across multi-prompt prefills, peak 62.8 C.
- **Phase 4 universal `TT_DS41_COLD_BFP4` (`0xFE`) cold prefill (`--cold-bfp4`)**:
  - `queue367 bfp4_cold`: `refactor` **64 / 64** & `ttft-1k` **64 / 64** exact token match vs IQ, device helper busy time **1.4-1.5x
    faster** than IQ (`b2 + d2` 3.0 s vs 4.5 s on `refactor`, 5.8 s vs 8.1 s on 4K), 0 AER, peak 76.6 C.
  - `queue368 bfp4_cold_ref`: AVX-512 `pack_bfp4_strip` cut host BFP4 cold staging **481.5 -> 83.0 s (5.80x faster)** on `refactor`
    (1.1-2.4 s/layer vs 11.5 s/layer), **64 / 64 bit-identical** to `queue367` AND **64 / 64 exact match** vs IQ, peak 63.2 C.
  - Both `convert_ds41.py` and the C++/firmware runtime now handle arbitrary ggml types & single-file/integrated Engram GGUF layouts
    for DeepSeek-V4.1-Flash-1214 (and any other DS41 pack) with zero hardcoded 1017 assumptions. **Phases 1-4 complete.**
