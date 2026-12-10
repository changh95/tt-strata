// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Exact CPU reference and device-arithmetic proxy for Qwen3.8-Flash-Next (qwen4_exp).
// Covers GR, GDN (FP32 expm1 decay), QSA + sparse indexer, TP4 MoE, PLE, MTP input fusion, and BFP4/BFP8 strips.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwen38 {

constexpr uint32_t kHidden = 2560u;
constexpr uint32_t kHcCount = 4u;
constexpr uint32_t kResWidth = kHcCount * kHidden; // 10240
constexpr uint32_t kGrRank = 320u;
constexpr uint32_t kVocab = 248320u;
constexpr uint32_t kLayers = 48u;
constexpr uint32_t kGdnLayers = 36u;
constexpr uint32_t kQsaLayers = 12u;

// GDN (36 layers, layer % 4 != 3).
constexpr uint32_t kGdnQkHeads = 16u;
constexpr uint32_t kGdnVHeads = 48u;
constexpr uint32_t kGdnHeadDim = 128u;
constexpr uint32_t kGdnConvK = 4u;
constexpr uint32_t kGdnQkvWidth = 2u * kGdnQkHeads * kGdnHeadDim + kGdnVHeads * kGdnHeadDim; // 10240
constexpr uint32_t kGdnZWidth = kGdnVHeads * kGdnHeadDim;                                    // 6144

// QSA (12 layers + 1 MTP layer).
constexpr uint32_t kQsaQHeads = 24u;
constexpr uint32_t kQsaKvHeads = 2u;
constexpr uint32_t kQsaHeadDim = 256u;
constexpr uint32_t kQsaRopeDim = 64u;
constexpr uint32_t kIdxQHeads = 4u;
constexpr uint32_t kIdxKvHeads = 1u;
constexpr uint32_t kIdxHeadDim = 128u;
constexpr uint32_t kIdxCompress = 4u;
constexpr uint32_t kIdxBudget = 2048u;
constexpr uint32_t kIdxTopBlocks = kIdxBudget / kIdxCompress; // 512

// MoE (48 layers + 1 MTP layer).
constexpr uint32_t kNumExperts = 512u;
constexpr uint32_t kTopK = 10u;
constexpr uint32_t kMoeInter = 640u;
constexpr uint32_t kSharedInter = 640u;
constexpr uint32_t kMoeInterPerChip = kMoeInter / 4u; // 160

// PLE (at checkpoint layer 1, i.e. after layer 1 MLP).
constexpr uint32_t kPleLayer = 1u;
constexpr uint32_t kPleHeads = 16u;
constexpr uint32_t kPleHeadDim = 160u;
constexpr uint32_t kPleConvK = 4u;
constexpr uint32_t kPleConvDilation = 3u;
constexpr uint32_t kPleConvHistSlots = (kPleConvK - 1u) * kPleConvDilation; // 9
constexpr uint64_t kEosTokenId = 248044ull;
constexpr float kRmsEps = 1e-6f;
constexpr double kRopeTheta = 1e7;

// Unpack BF16 bits to FP32.
float bf16_to_f32(uint16_t b);

// Zero-centered RMSNorm: normalized * (1 + weight), grouped in chunks of `group_size` across `total_width`.
void zero_centered_rms_norm(const uint16_t *x, const uint16_t *weight, uint16_t *out, uint32_t total_width,
                            uint32_t group_size, float eps = kRmsEps);

// Plain RMSNorm: normalized * weight (used for GDN output norm over 128 dims).
void plain_rms_norm(const float *x, const uint16_t *weight, float *out, uint32_t width, float eps = kRmsEps);

// Dequantized strip matvec: y[r] = dot(W[r, 0..K), x[0..K)) in FP32, rounded to BF16 (or FP32 out).
void matvec_bfp4_strip_f32(const uint8_t *strips, const float *x, float *y, uint32_t rows, uint32_t cols);
void matvec_bfp8_qstrip_f32(const uint8_t *strips, const float *x, float *y, uint32_t rows, uint32_t cols);
void matvec_bf16_f32(const uint16_t *weight, const float *x, float *y, uint32_t rows, uint32_t cols);

// Gated Residual (4-stream):
//   gr_read: produces block_input [H] and normalized_res [4*H]
void gr_read(const uint16_t *residual, const uint16_t *hc_norm, const float *down_out_320_unused,
             const uint8_t *down_bfp8, const uint8_t *up_bfp8, uint16_t *block_input, uint16_t *norm_res);

// Stream-sharded GR read helper (for chip c owning stream c [H]):
// Computes norm_c [H], partial low_rank [320] F32, and partial inject_logits [4] F32 (if inject_w != nullptr).
void gr_read_stream_part1(const uint16_t *res_c, const uint16_t *hc_norm_c, const uint8_t *down_c_bfp8,
                          const uint16_t *inject_c_bf16, uint16_t *norm_c, float *low_rank_part_320,
                          float *inject_part_4);

// Stream-sharded GR read part 2 (after 4-chip sum of low_rank_320):
// Computes partial block_input [H] F32 for stream c (summed across 4 chips to produce block_input).
void gr_read_stream_part2(const uint16_t *norm_c, const float *low_rank_320, const uint8_t *up_c_bfp8,
                          float *block_input_part_h);

// Stream-sharded GR write (chip c owns stream c [H], uses inject_logits[c] summed across 4 chips):
void gr_write_stream(const uint16_t *block_output, float inject_logit_c, uint16_t *res_c);

// GDN single-head FP32 recurrence with exact expm1 decay:
//   g = -exp(A_log) * softplus(a + dt_bias)
//   alpha_m1 = expm1(g)    // avoids BF16 snapping >0.998 -> 1.0!
//   S = S + alpha_m1 * S   // exact FP32 decay
//   delta = (v - S^T k) * sigmoid(b)
//   S = S + k * delta^T
//   o = S^T (q / sqrt(128))
void gdn_head_step_fp32(float *state_128x128, const float *q_normed, const float *k_normed, const float *v,
                        float log_decay, float beta, float *out_128);

// GDN depthwise causal conv1d (kernel 4, dilation 1, SiLU activation) over `channels` channels.
// `conv_state` is [3, channels] oldest-first (ring slot or shifted).
void gdn_conv1d_silu(const float *x_in, const uint16_t *conv_w_cx4, float *conv_state_3xc, float *x_out,
                     uint32_t channels);

// QSA partial RoPE (rotate-half on first 64 dims of `head_dim`).
void apply_partial_rope(float *vec, uint32_t head_dim, uint32_t rope_dim, uint32_t pos, double theta = kRopeTheta);

// QSA sparse indexer: given current query [4, 128] (post q_layernorm + RoPE) and compressed block keys
// [num_complete_blocks, 128] (post mean-pool-4 + k_layernorm + RoPE at block start), select up to 512 top blocks.
// Returns count of selected blocks (<= 512) written into `selected_blocks`. Ties prefer lower block id.
uint32_t qsa_indexer_select_blocks(const float *q_idx_4x128, const float *k_blocks_bx128, uint32_t num_complete_blocks,
                                   uint32_t *selected_blocks);

// QSA single query head attention over `num_selected` tokens (each with K[256] and V[256]), gated by sigmoid(gate).
void qsa_head_attention(const float *q_256, const float *k_sel, const float *v_sel, uint32_t num_selected,
                        const float *gate_256, float *out_256);

// MoE router: BF16 logits [512] -> FP32 softmax -> top-10 -> renormalized weights.
void moe_router_top10(const float *logits_512, uint32_t top_experts[kTopK], float top_weights[kTopK]);
// tt-strata (Q-L B1b): the same for a layer of n_experts (<= kNumExperts) experts and top_k (<= kTopK); top-10 of 512 is this one.
void moe_router_topk(const float *logits, uint32_t n_experts, uint32_t top_k, uint32_t *top_experts, float *top_weights);

// PLE SplitMix64 n-gram hash spec (exact match to HF / tt-metal reference.py).
struct PleHashSpec {
    uint64_t multipliers[3]{};
    uint64_t head_vocab_sizes[kPleHeads]{};
    uint64_t head_offsets[kPleHeads]{};
    uint64_t total_rows = 0;
};

PleHashSpec build_ple_hash_spec();

// Compute 16 head row indices for `token_id`, updating `prev_tokens[2]` (initialized to {kEosTokenId, kEosTokenId}).
void ple_hash_token(const PleHashSpec &spec, uint64_t token_id, uint64_t prev_tokens[2], uint32_t rows_out[kPleHeads]);

// PLE stream step (chip c owning stream c [H], replicated value [H]):
//   key_norm_c = zero_centered_rms_norm(key_c, norm_key_c)
//   query_norm_c = zero_centered_rms_norm(res_c, norm_query_c)
//   dot = dot(key_norm_c, query_norm_c) / sqrt(H)
//   gate = sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6)))
//   gated_c = value * gate
//   normed_c = zero_centered_rms_norm(gated_c, norm_conv_c)
//   conv_out_c = silu(conv1d(normed_c, conv_w_c, dilation=3, k=4))
//   res_c = res_c + gated_c + conv_out_c
void ple_stream_step(const uint16_t *key_c, const uint16_t *value_h, const uint16_t *norm_key_c,
                     const uint16_t *norm_query_c, const uint16_t *norm_conv_c, const uint16_t *conv_w_cx4,
                     uint16_t *conv_hist_9xc, uint32_t pos, uint16_t *res_c);

// MTP input fusion (4-stream):
//   e = fc_embedding(zero_centered_rms_norm(emb, pre_fc_norm_embedding))
//   h = fc_hidden(zero_centered_rms_norm(hidden_4H, pre_fc_norm_hidden))  // global 10240 norm, shared fc_hidden per
//   stream! out[s] = h[s] + e
void mtp_input_fusion_ref(const uint16_t *emb_h, const uint16_t *hidden_4h, const uint16_t *pre_fc_norm_emb,
                          const uint16_t *pre_fc_norm_hid, const uint8_t *fc_emb_bfp8, const uint8_t *fc_hid_bfp8,
                          uint16_t *out_4h);

// BFP8 KV block pack/unpack (16 tokens x 256 dims = 16 tiles of 16x16, 4352 B per K or V block).
void pack_kv_bfp8_block(const float *tok16_x_256, uint8_t *out_4352);
void unpack_kv_bfp8_block(const uint8_t *in_4352, float *tok16_x_256);

} // namespace qwen38
