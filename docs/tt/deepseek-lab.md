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
