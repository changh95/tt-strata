# The ISTA Q2_0 pack: what is in it, and how it maps to the checkpoint (M0 item 11, part 1)

Pack: `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` @ `ed59f92082b1e93c0e96d60a8b11aab089b52f09`, files `Q2_0/...-Q2_0-0000{1,2}-of-00002.gguf`. Downloaded 2026-11-11 with `tt/tools/fetch_pack.sh`; both shards match the sizes
and SHA-256 that Strata pins (`setup.py:390-393`): 37,623,740,192 B and 28,800,138,432 B. Headers read with `tt/tools/gguf_header.py` (device-free; no tensor data read). Both layout checks pass: every tensor starts where the previous one
ended and the data ends at the end of the file, which also confirms the block-size table for every type used here. The tensor tables are kept outside the repo (`/home/ttuser/experiments/strata-data/packs/tables/`).
GGUF `ne` lists the innermost (input) dimension first: `ne=[2560, 640, 512]` is 512 matrices of 640 outputs by 2560 inputs, the same orientation as the checkpoint's `[512, 640, 2560]`.

## Shard 2: the n-gram table
One tensor, `per_layer_token_embd.weight`, `ne=[160, 320001536]`, **IQ4_NL**: 28,800,138,240 B. 320,001,536 rows = 128 checkpoint shards x 2,500,012 rows; a row is 160 values = 5 IQ4_NL blocks of 18 B = **90 B** (BF16: 320 B).
A token gathers 16 rows (8 bigram heads, 8 trigram heads): **1,440 B per token** from the pack instead of 5,120 B from the checkpoint. The same file serves every tier (Q2_0, IQ2_XS, IQ3_XXS, IQ3_S).

## Shard 1: 1,223 tensors, 37.6 GB, by type
| ggml type | tensors | bytes | what |
| --- | ---: | ---: | --- |
| Q2_0 | 202 | 34.05 GB | all routed experts (144 tensors, 11.32 GB per class) and 58 more (parts of attention, GDN and shared experts) |
| BF16 | 483 | 1.48 GB | router, shared-expert gate, hyper-connection weights, indexer, `ssm_alpha/beta`, `ple_value`, `output_hc_*` |
| Q5_K / Q6_K / Q4_K / Q3_K | 16 / 12 / 38 / 91 | 0.52 / 0.08 / 0.23 / 0.77 GB | attention, GDN, shared experts, `output.weight` (Q5_K, 437 MB), `token_embd` (Q3_K, 273 MB) |
| IQ4_XS / IQ4_NL | 56 / 7 | 0.44 / 0.006 GB | attention, GDN, shared experts |
| Q4_0 / Q5_0 / Q8_0 / F16 / F32 | 16 / 7 / 2 / 1 / 292 | small | shared experts; `ple_conv1d` (F16); norms and `ssm_*` scalars (F32) |
No MTP tensors: Strata re-quantizes the MTP head from the original BF16 for every pack (ADR-013). The dequantizers needed on the host: Q2_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, Q4_0, Q5_0, Q8_0, F16, BF16, F32.

## Name map (pack -> checkpoint). *Inferred from names and shapes; confirmed numerically only when the original checkpoint is available.*
| GGUF tensor (`ne`) | types seen | checkpoint tensor (`shape`) |
| --- | --- | --- |
| `blk.L.ffn_gate_exps` `[2560,640,512]`, `ffn_up_exps` same | Q2_0 (48 of 48 layers) | `mlp.experts.gate_up_proj` `[512,1280,2560]` (gate and up fused; **the order inside the 1280 dimension is to be read from the demo's loader**) |
| `blk.L.ffn_down_exps` `[640,2560,512]` | Q2_0 (48) | `mlp.experts.down_proj` `[512,2560,640]` |
| `ffn_gate_inp` `[2560,512]` | BF16 | `mlp.gate.weight` `[512,2560]` (router) |
| `ffn_{gate,up,down}_shexp` `[2560,640]` / `[640,2560]` | mixed Q2_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, Q4_0, Q5_0, Q8_0, IQ4_NL | `mlp.shared_expert.{gate,up,down}_proj.weight` |
| `ffn_gate_inp_shexp` `[2560]` | BF16 | `mlp.shared_expert_gate.weight` `[1,2560]` |
| GDN layers (36): `attn_qkv` `[2560,10240]`, `attn_gate` `[2560,6144]`, `ssm_out` `[6144,2560]` | mixed Q2_0..Q6_K, IQ4_XS | `linear_attn.in_proj_qkv`, `in_proj_z`, `out_proj` |
| GDN: `ssm_alpha`, `ssm_beta` `[2560,48]` (BF16), `ssm_conv1d` `[4,10240]` (F32), `ssm_a`, `ssm_dt.bias` `[48]`, `ssm_norm` `[128]` (F32) | | `in_proj_a`, `in_proj_b`, `conv1d` `[10240,1,4]`, `A_log`, `dt_bias`, `norm`. **`ssm_a` may be stored as `-exp(A_log)` (llama.cpp convention): check against the original** |
| QSA layers (12, layers 3, 7, ..., 47): `attn_q` `[2560,12288]`, `attn_k`, `attn_v` `[2560,512]`, `attn_output` `[6144,2560]`, `attn_q_norm`, `attn_k_norm` `[256]` | mixed | `self_attn.q_proj` (query plus output gate), `k_proj`, `v_proj`, `o_proj`, `q_norm`, `k_norm` |
| QSA indexer: `indexer.q_proj` `[2560,512]` + `indexer.k_proj` `[2560,128]`, `indexer.q_norm`, `indexer.k_norm` `[128]` | BF16 / F32 | `indexer.index_qk_proj` `[640,2560]` (512 + 128 = 640: the pack stores it split) |
| `hc_{attn,ffn}_down` `[10240,320]`, `hc_*_up` `[320,10240]`, `hc_*_inject` `[10240,4]` (BF16), `hc_*_norm` `[10240]` (F32) | | `input_mix_weight_down`, `input_mix_weight_up`, `block_inject_weight` `[4,10240]`, `hc_norm` |
| `output_hc_down`, `output_hc_up`, `output_hc_norm` | BF16 / F32 | the final `hyper_connection_mixer` |
| `blk.1.ple_key` `[2560,10240]` (Q2_0), `ple_value` `[2560,2560]` (BF16), `ple_conv1d` `[4,10240]` (F16), `ple_norm_{query,key,conv}` `[10240]` | | `layers.1.ple.{key_proj,value_proj,conv1d,norm_*}` (layer index 1, the one with the n-gram table) |
| `per_layer_token_embd` `[160, 320001536]` | IQ4_NL | the 128 `ngram_embedding.shard_N.weight` tensors, concatenated row-wise |
| `output.weight` `[2560,248320]`, `token_embd.weight` | Q5_K, Q3_K | `lm_head.weight`, `embed_tokens.weight` |

## What this means for the converter (M1.5)
- All routed experts are plain Q2_0: one fp16 scale per 64 values, codes 0..3, value `(code-1)*d` (`ggml-common.h:187-192`). Converting them needs only that dequantizer, applied per expert row.
- Everything else needs the full list of dequantizers above; all of them have reference code in Strata's `third_party/strata-ggml/ggml/src/ggml-quants.c` (`dequantize_row_`: q2_0 `:439`, q4_0 `:459`, q5_0 `:500`, q8_0 `:553`, q3_K `:1305`, q4_K `:1529`, q5_K `:1731`, q6_K `:1939`, iq4_nl `:2725`, iq4_xs `:2743`; checked).
- The embedding and the head are quantized (Q3_K, Q5_K): the host dequantizes the embedding rows it gathers; the head is dequantized once.

## Checked against the original checkpoint (2026-12-02, P1)
`tt/tools/verify_pack_map.py` compared every mapped tensor of shard 1 with the original BF16 checkpoint (`docs/tt/evidence/p1-pack-map-q2_0-2026-12-02.json`). Two conventions differ from the table above, and `tt/quant/pack_source.py` undoes both:
- Zero-centred norms (`hc_*_norm`, `output_hc_norm`, `attn_{q,k}_norm`, `indexer.{q,k}_norm`, `ple_norm_*`) are stored as weight + 1. `ssm_norm` is stored as is. `ssm_a` is -exp(A_log).
- The Gated DeltaNet value heads are tiled by key head: pack head i is checkpoint head (i % 16) * 3 + i // 16. This reorders the v rows of `attn_qkv` and `ssm_conv1d`, the rows of `attn_gate`, `ssm_alpha`, `ssm_beta`, `ssm_a`, `ssm_dt.bias` and the input columns of `ssm_out`.
After both, float tensors match exactly and quantized tensors match by their bit depth (Q2_0 cosine 0.84-0.94, Q3_K and up 0.92-0.999); gate/up order and every orientation in the table are confirmed.
