// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "qwen38_ref.h"

#include "requant.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace qwen38 {

float bf16_to_f32(uint16_t b) {
    return std::bit_cast<float>(uint32_t(b) << 16);
}

void zero_centered_rms_norm(const uint16_t *x, const uint16_t *weight, uint16_t *out, uint32_t total_width,
                            uint32_t group_size, float eps) {
    const uint32_t groups = total_width / group_size;
    for (uint32_t g = 0; g < groups; ++g) {
        const uint32_t base = g * group_size;
        double sum_sq = 0.0;
        for (uint32_t i = 0; i < group_size; ++i) {
            const float v = bf16_to_f32(x[base + i]);
            sum_sq += double(v) * double(v);
        }
        const float inv_rms = float(1.0 / std::sqrt(sum_sq / double(group_size) + double(eps)));
        for (uint32_t i = 0; i < group_size; ++i) {
            const float v = bf16_to_f32(x[base + i]);
            const float w = 1.0f + bf16_to_f32(weight[base + i]);
            out[base + i] = fp32_to_bf16(v * inv_rms * w);
        }
    }
}

void plain_rms_norm(const float *x, const uint16_t *weight, float *out, uint32_t width, float eps) {
    double sum_sq = 0.0;
    for (uint32_t i = 0; i < width; ++i) {
        sum_sq += double(x[i]) * double(x[i]);
    }
    const float inv_rms = float(1.0 / std::sqrt(sum_sq / double(width) + double(eps)));
    for (uint32_t i = 0; i < width; ++i) {
        out[i] = x[i] * inv_rms * bf16_to_f32(weight[i]);
    }
}

void matvec_bfp4_strip_f32(const uint8_t *strips, const float *x, float *y, uint32_t rows, uint32_t cols) {
    const uint32_t num_strips = rows / 16u;
    const size_t strip_bytes = size_t(cols) * 9u;
    for (uint32_t s = 0; s < num_strips; ++s) {
        const uint8_t *strip = strips + size_t(s) * strip_bytes;
        double acc[16]{};
        for (uint32_t first = 0; first < cols; first += 2048u) {
            const uint32_t count = std::min(2048u, cols - first);
            const uint8_t *chunk = strip + size_t(first) * 9u;
            const uint8_t *exps = chunk;
            const uint8_t *data = chunk + count;
            for (uint32_t tile = 0; tile < count / 16u; ++tile) {
                const uint32_t col0 = first + tile * 16u;
                for (uint32_t r = 0; r < 16u; ++r) {
                    const uint8_t exp = exps[tile * 16u + r];
                    if (!exp) {
                        continue;
                    }
                    const float scale = std::ldexp(1.0f, int(exp) - 127 - 2);
                    const uint8_t *row_dat = data + tile * 128u + r * 8u;
                    double sum = 0.0;
                    for (uint32_t k = 0; k < 16u; ++k) {
                        const uint8_t nib = (k & 1u) ? (row_dat[k >> 1] >> 4) : (row_dat[k >> 1] & 0xFu);
                        const uint32_t mag = nib & 7u;
                        if (mag) {
                            const float w = (nib & 8u) ? -scale * float(mag) : scale * float(mag);
                            sum += double(w) * double(x[col0 + k]);
                        }
                    }
                    acc[r] += sum;
                }
            }
        }
        for (uint32_t r = 0; r < 16u; ++r) {
            y[s * 16u + r] = float(acc[r]);
        }
    }
}

void matvec_bfp8_qstrip_f32(const uint8_t *strips, const float *x, float *y, uint32_t rows, uint32_t cols) {
    const uint32_t num_strips = rows / 16u;
    const size_t strip_bytes = size_t(cols) * 17u;
    for (uint32_t s = 0; s < num_strips; ++s) {
        const uint8_t *strip = strips + size_t(s) * strip_bytes;
        double acc[16]{};
        for (uint32_t first = 0; first < cols; first += 2048u) {
            const uint32_t count = std::min(2048u, cols - first);
            const uint8_t *chunk = strip + size_t(first) * 17u;
            const uint8_t *exps = chunk;
            const uint8_t *data = chunk + count;
            for (uint32_t tile = 0; tile < count / 16u; ++tile) {
                const uint32_t col0 = first + tile * 16u;
                for (uint32_t r = 0; r < 16u; ++r) {
                    const uint8_t exp = exps[tile * 16u + r];
                    if (!exp) {
                        continue;
                    }
                    const float scale = std::ldexp(1.0f, int(exp) - 127 - 6);
                    const uint8_t *row_dat = data + tile * 256u + r * 16u;
                    double sum = 0.0;
                    for (uint32_t k = 0; k < 16u; ++k) {
                        const uint8_t b = row_dat[k];
                        const uint32_t mag = b & 0x7Fu;
                        if (mag) {
                            const float w = (b & 0x80u) ? -scale * float(mag) : scale * float(mag);
                            sum += double(w) * double(x[col0 + k]);
                        }
                    }
                    acc[r] += sum;
                }
            }
        }
        for (uint32_t r = 0; r < 16u; ++r) {
            y[s * 16u + r] = float(acc[r]);
        }
    }
}

void matvec_bf16_f32(const uint16_t *weight, const float *x, float *y, uint32_t rows, uint32_t cols) {
    for (uint32_t r = 0; r < rows; ++r) {
        const uint16_t *wrow = weight + size_t(r) * cols;
        double sum = 0.0;
        for (uint32_t c = 0; c < cols; ++c) {
            sum += double(bf16_to_f32(wrow[c])) * double(x[c]);
        }
        y[r] = float(sum);
    }
}

void gr_read_stream_part1(const uint16_t *res_c, const uint16_t *hc_norm_c, const uint8_t *down_c_bfp8,
                          const uint16_t *inject_c_bf16, uint16_t *norm_c, float *low_rank_part_320,
                          float *inject_part_4) {
    zero_centered_rms_norm(res_c, hc_norm_c, norm_c, kHidden, kHidden, kRmsEps);
    float x[kHidden];
    for (uint32_t i = 0; i < kHidden; ++i) {
        x[i] = bf16_to_f32(norm_c[i]);
    }
    matvec_bfp8_qstrip_f32(down_c_bfp8, x, low_rank_part_320, kGrRank, kHidden);
    if (inject_c_bf16 && inject_part_4) {
        matvec_bf16_f32(inject_c_bf16, x, inject_part_4, kHcCount, kHidden);
    }
}

void gr_read_stream_part2(const uint16_t *norm_c, const float *low_rank_320, const uint8_t *up_c_bfp8,
                          float *block_input_part_h) {
    float act[kGrRank];
    for (uint32_t i = 0; i < kGrRank; ++i) {
        const float v = low_rank_320[i] * 0.25f;
        act[i] = v / (1.0f + std::exp(-v));
    }
    float gate_logits[kHidden];
    matvec_bfp8_qstrip_f32(up_c_bfp8, act, gate_logits, kHidden, kGrRank);
    for (uint32_t i = 0; i < kHidden; ++i) {
        const float g = 1.0f / (1.0f + std::exp(-gate_logits[i]));
        block_input_part_h[i] = 0.25f * g * bf16_to_f32(norm_c[i]);
    }
}

void gr_write_stream(const uint16_t *block_output, float inject_logit_c, uint16_t *res_c) {
    const float coeff = 2.0f / (1.0f + std::exp(-0.25f * inject_logit_c));
    for (uint32_t i = 0; i < kHidden; ++i) {
        res_c[i] = fp32_to_bf16(bf16_to_f32(res_c[i]) + coeff * bf16_to_f32(block_output[i]));
    }
}

void gdn_head_step_fp32(float *state_128x128, const float *q_normed, const float *k_normed, const float *v,
                        float log_decay, float beta, float *out_128) {
    // Critical precision invariant: compute alpha - 1 via expm1 in FP32 so S = S + (alpha - 1) * S
    // never snaps alpha > 0.998 to 1.0 across 55K+ reasoning tokens.
    const float alpha_m1 = std::expm1(log_decay);
    const float q_scale = 1.0f / std::sqrt(float(kGdnHeadDim));

    for (uint32_t col = 0; col < kGdnHeadDim; ++col) {
        float pred = 0.0f;
        for (uint32_t row = 0; row < kGdnHeadDim; ++row) {
            float &s = state_128x128[row * kGdnHeadDim + col];
            s = std::fma(alpha_m1, s, s);
            pred = std::fma(k_normed[row], s, pred);
        }
        const float delta = (v[col] - pred) * beta;
        float res = 0.0f;
        for (uint32_t row = 0; row < kGdnHeadDim; ++row) {
            float &s = state_128x128[row * kGdnHeadDim + col];
            s = std::fma(k_normed[row], delta, s);
            res = std::fma(q_normed[row] * q_scale, s, res);
        }
        out_128[col] = res;
    }
}

void gdn_conv1d_silu(const float *x_in, const uint16_t *conv_w_cx4, float *conv_state_3xc, float *x_out,
                     uint32_t channels) {
    for (uint32_t c = 0; c < channels; ++c) {
        const float s0 = conv_state_3xc[0 * channels + c];
        const float s1 = conv_state_3xc[1 * channels + c];
        const float s2 = conv_state_3xc[2 * channels + c];
        const float s3 = x_in[c];
        const uint16_t *w = conv_w_cx4 + size_t(c) * 4u;
        const float acc =
            s0 * bf16_to_f32(w[0]) + s1 * bf16_to_f32(w[1]) + s2 * bf16_to_f32(w[2]) + s3 * bf16_to_f32(w[3]);
        x_out[c] = acc / (1.0f + std::exp(-acc));
        conv_state_3xc[0 * channels + c] = s1;
        conv_state_3xc[1 * channels + c] = s2;
        conv_state_3xc[2 * channels + c] = s3;
    }
}

void apply_partial_rope(float *vec, uint32_t head_dim, uint32_t rope_dim, uint32_t pos, double theta) {
    (void)head_dim;
    const uint32_t half = rope_dim / 2u;
    for (uint32_t i = 0; i < half; ++i) {
        const double inv_freq = 1.0 / std::pow(theta, double(2u * i) / double(rope_dim));
        const double angle = double(pos) * inv_freq;
        const float c = float(std::cos(angle));
        const float s = float(std::sin(angle));
        const float x0 = vec[i];
        const float x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x1 * c + x0 * s;
    }
}

uint32_t qsa_indexer_select_blocks(const float *q_idx_4x128, const float *k_blocks_bx128, uint32_t num_complete_blocks,
                                   uint32_t *selected_blocks) {
    if (num_complete_blocks == 0u) {
        return 0u;
    }
    const float inv_sqrt_d = 1.0f / std::sqrt(float(kIdxHeadDim));
    std::vector<float> scores(num_complete_blocks);
    for (uint32_t b = 0; b < num_complete_blocks; ++b) {
        const float *kb = k_blocks_bx128 + size_t(b) * kIdxHeadDim;
        float total = 0.0f;
        for (uint32_t h = 0; h < kIdxQHeads; ++h) {
            const float *qh = q_idx_4x128 + size_t(h) * kIdxHeadDim;
            float dot = 0.0f;
            for (uint32_t d = 0; d < kIdxHeadDim; ++d) {
                dot += qh[d] * kb[d];
            }
            if (dot > 0.0f) {
                total += dot;
            }
        }
        scores[b] = total * inv_sqrt_d;
    }
    std::vector<uint32_t> order(num_complete_blocks);
    std::iota(order.begin(), order.end(), 0u);
    const uint32_t keep = std::min(num_complete_blocks, kIdxTopBlocks);
    if (num_complete_blocks > keep) {
        std::partial_sort(order.begin(), order.begin() + keep, order.end(), [&](uint32_t a, uint32_t b) {
            return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
        });
    }
    std::copy_n(order.begin(), keep, selected_blocks);
    return keep;
}

void qsa_head_attention(const float *q_256, const float *k_sel, const float *v_sel, uint32_t num_selected,
                        const float *gate_256, float *out_256) {
    if (num_selected == 0u) {
        std::memset(out_256, 0, kQsaHeadDim * sizeof(float));
        return;
    }
    const float scale = 1.0f / std::sqrt(float(kQsaHeadDim));
    std::vector<float> logits(num_selected);
    float max_l = -std::numeric_limits<float>::infinity();
    for (uint32_t t = 0; t < num_selected; ++t) {
        const float *kt = k_sel + size_t(t) * kQsaHeadDim;
        double dot = 0.0;
        for (uint32_t d = 0; d < kQsaHeadDim; ++d) {
            dot += double(q_256[d]) * double(kt[d]);
        }
        logits[t] = float(dot * scale);
        max_l = std::max(max_l, logits[t]);
    }
    double denom = 0.0;
    double acc[kQsaHeadDim]{};
    for (uint32_t t = 0; t < num_selected; ++t) {
        const double w = std::exp(double(logits[t]) - double(max_l));
        denom += w;
        const float *vt = v_sel + size_t(t) * kQsaHeadDim;
        for (uint32_t d = 0; d < kQsaHeadDim; ++d) {
            acc[d] += w * double(vt[d]);
        }
    }
    const double inv_denom = 1.0 / denom;
    for (uint32_t d = 0; d < kQsaHeadDim; ++d) {
        const double sig = 1.0 / (1.0 + std::exp(-double(gate_256[d])));
        out_256[d] = float(acc[d] * inv_denom * sig);
    }
}

void moe_router_topk(const float *logits, uint32_t n_experts, uint32_t top_k, uint32_t *top_experts, float *top_weights) {
    if (n_experts == 0u || n_experts > kNumExperts || top_k == 0u || top_k > kTopK || top_k > n_experts) {
        throw std::runtime_error("moe_router_topk: bad expert count or top-k");
    }
    float max_l = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < n_experts; ++i) {
        max_l = std::max(max_l, logits[i]);
    }
    double probs[kNumExperts];
    double sum_all = 0.0;
    for (uint32_t i = 0; i < n_experts; ++i) {
        probs[i] = std::exp(double(logits[i]) - double(max_l));
        sum_all += probs[i];
    }
    for (uint32_t i = 0; i < n_experts; ++i) {
        probs[i] /= sum_all;
    }
    uint32_t idx[kNumExperts];
    std::iota(idx, idx + n_experts, 0u);
    std::partial_sort(idx, idx + top_k, idx + n_experts,
                      [&](uint32_t a, uint32_t b) { return probs[a] > probs[b] || (probs[a] == probs[b] && a < b); });
    double top_sum = 0.0;
    for (uint32_t k = 0; k < top_k; ++k) {
        top_experts[k] = idx[k];
        top_sum += probs[idx[k]];
    }
    for (uint32_t k = 0; k < top_k; ++k) {
        top_weights[k] = float(probs[idx[k]] / top_sum);
    }
}

void moe_router_top10(const float *logits_512, uint32_t top_experts[kTopK], float top_weights[kTopK]) {
    moe_router_topk(logits_512, kNumExperts, kTopK, top_experts, top_weights);
}

namespace {

uint64_t splitmix64(uint64_t v) {
    v += 0x9E3779B97F4A7C15ull;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
    return v ^ (v >> 31);
}

bool is_prime_u64(uint64_t v) {
    if (v < 2) {
        return false;
    }
    if ((v & 1u) == 0u) {
        return v == 2;
    }
    for (uint64_t d = 3; d * d <= v; d += 2) {
        if (v % d == 0) {
            return false;
        }
    }
    return true;
}

uint64_t next_prime_u64(uint64_t v) {
    uint64_t c = v + 1;
    while (!is_prime_u64(c)) {
        ++c;
    }
    return c;
}

} // namespace

PleHashSpec build_ple_hash_spec() {
    PleHashSpec spec{};
    constexpr uint64_t max_long = (1ull << 63) - 1ull;
    constexpr uint64_t half_bound = (max_long / kVocab) / 2ull;
    constexpr uint64_t base_seed = 1234ull; // ple_layer_index = 0
    constexpr uint64_t gamma = 0x9E3779B97F4A7C15ull;

    for (uint64_t i = 0; i < 3; ++i) {
        const uint64_t val = base_seed + gamma * (i + 1);
        spec.multipliers[i] = 2ull * (splitmix64(val) % half_bound) + 1ull;
    }
    uint64_t prime = 20000000ull - 1ull;
    uint64_t total = 0;
    for (uint32_t h = 0; h < kPleHeads; ++h) {
        prime = next_prime_u64(prime);
        spec.head_vocab_sizes[h] = prime;
        spec.head_offsets[h] = total;
        total += prime;
    }
    spec.total_rows = ((total + 127ull) / 128ull) * 128ull;
    return spec;
}

void ple_hash_token(const PleHashSpec &spec, uint64_t token_id, uint64_t prev_tokens[2], uint32_t rows_out[kPleHeads]) {
    const uint64_t t0 = token_id;
    const uint64_t t1 = (t0 == kEosTokenId) ? kEosTokenId : prev_tokens[0];
    const uint64_t t2 = (t0 == kEosTokenId || prev_tokens[0] == kEosTokenId) ? kEosTokenId : prev_tokens[1];
    const uint64_t bigram = (t0 * spec.multipliers[0]) ^ (t1 * spec.multipliers[1]);
    const uint64_t trigram = bigram ^ (t2 * spec.multipliers[2]);
    for (uint32_t h = 0; h < kPleHeads; ++h) {
        const int64_t signed_hash = std::bit_cast<int64_t>(h < 8u ? bigram : trigram);
        const int64_t mod = int64_t(spec.head_vocab_sizes[h]);
        int64_t rem = signed_hash % mod;
        if (rem < 0) {
            rem += mod;
        }
        rows_out[h] = uint32_t(spec.head_offsets[h] + uint64_t(rem));
    }
    prev_tokens[1] = prev_tokens[0];
    prev_tokens[0] = token_id;
}

void ple_stream_step(const uint16_t *key_c, const uint16_t *value_h, const uint16_t *norm_key_c,
                     const uint16_t *norm_query_c, const uint16_t *norm_conv_c, const uint16_t *conv_w_cx4,
                     uint16_t *conv_hist_9xc, uint32_t pos, uint16_t *res_c) {
    uint16_t key_norm[kHidden];
    uint16_t query_norm[kHidden];
    zero_centered_rms_norm(key_c, norm_key_c, key_norm, kHidden, kHidden, kRmsEps);
    zero_centered_rms_norm(res_c, norm_query_c, query_norm, kHidden, kHidden, kRmsEps);

    double dot = 0.0;
    for (uint32_t i = 0; i < kHidden; ++i) {
        dot += double(bf16_to_f32(key_norm[i])) * double(bf16_to_f32(query_norm[i]));
    }
    dot /= std::sqrt(double(kHidden));
    const double root = std::sqrt(std::max(std::abs(dot), 1e-6));
    const double gate = 1.0 / (1.0 + std::exp(dot == 0.0 ? 0.0 : (dot < 0.0 ? root : -root)));

    uint16_t gated[kHidden];
    for (uint32_t i = 0; i < kHidden; ++i) {
        gated[i] = fp32_to_bf16(float(double(bf16_to_f32(value_h[i])) * gate));
    }

    uint16_t normed[kHidden];
    zero_centered_rms_norm(gated, norm_conv_c, normed, kHidden, kHidden, kRmsEps);

    const uint32_t slot = pos % kPleConvHistSlots;
    for (uint32_t i = 0; i < kHidden; ++i) {
        const uint16_t *w = conv_w_cx4 + size_t(i) * 4u;
        double sum = double(bf16_to_f32(normed[i])) * double(bf16_to_f32(w[3]));
        for (uint32_t tap = 0; tap < 3u; ++tap) {
            const uint32_t s_idx = (slot + tap * kPleConvDilation) % kPleConvHistSlots;
            sum += double(bf16_to_f32(conv_hist_9xc[size_t(s_idx) * kHidden + i])) * double(bf16_to_f32(w[tap]));
        }
        const float sum_bf16 = bf16_to_f32(fp32_to_bf16(float(sum)));
        const double silu = double(sum_bf16) / (1.0 + std::exp(-double(sum_bf16)));
        const uint16_t conv_out = fp32_to_bf16(float(silu));
        const uint16_t added = fp32_to_bf16(bf16_to_f32(conv_out) + bf16_to_f32(gated[i]));
        res_c[i] = fp32_to_bf16(bf16_to_f32(added) + bf16_to_f32(res_c[i]));
        conv_hist_9xc[size_t(slot) * kHidden + i] = normed[i];
    }
}

void mtp_input_fusion_ref(const uint16_t *emb_h, const uint16_t *hidden_4h, const uint16_t *pre_fc_norm_emb,
                          const uint16_t *pre_fc_norm_hid, const uint8_t *fc_emb_bfp8, const uint8_t *fc_hid_bfp8,
                          uint16_t *out_4h) {
    uint16_t emb_norm[kHidden];
    zero_centered_rms_norm(emb_h, pre_fc_norm_emb, emb_norm, kHidden, kHidden, kRmsEps);
    float emb_f[kHidden], emb_proj[kHidden];
    for (uint32_t i = 0; i < kHidden; ++i) {
        emb_f[i] = bf16_to_f32(emb_norm[i]);
    }
    matvec_bfp8_qstrip_f32(fc_emb_bfp8, emb_f, emb_proj, kHidden, kHidden);

    // pre_fc_norm_hidden is ONE global 10240-wide RMSNorm across all 4 streams!
    uint16_t hid_norm[kResWidth];
    zero_centered_rms_norm(hidden_4h, pre_fc_norm_hid, hid_norm, kResWidth, kResWidth, kRmsEps);

    for (uint32_t s = 0; s < kHcCount; ++s) {
        float h_f[kHidden], h_proj[kHidden];
        for (uint32_t i = 0; i < kHidden; ++i) {
            h_f[i] = bf16_to_f32(hid_norm[s * kHidden + i]);
        }
        matvec_bfp8_qstrip_f32(fc_hid_bfp8, h_f, h_proj, kHidden, kHidden);
        for (uint32_t i = 0; i < kHidden; ++i) {
            out_4h[s * kHidden + i] = fp32_to_bf16(h_proj[i] + emb_proj[i]);
        }
    }
}

void pack_kv_bfp8_block(const float *tok16_x_256, uint8_t *out_4352) {
    // 16 tokens x 256 dims -> 16 tiles of 16x16 (format 8 qstrip layout: 256 exp bytes + 4096 mantissa bytes).
    uint8_t *exps = out_4352;
    uint8_t *data = out_4352 + 256u;
    for (uint32_t tile = 0; tile < 16u; ++tile) {
        for (uint32_t t = 0; t < 16u; ++t) {
            pack_bfp8_section(tok16_x_256 + t * 256u + tile * 16u, exps + tile * 16u + t, data + tile * 256u + t * 16u);
        }
    }
}

void unpack_kv_bfp8_block(const uint8_t *in_4352, float *tok16_x_256) {
    const uint8_t *exps = in_4352;
    const uint8_t *data = in_4352 + 256u;
    for (uint32_t tile = 0; tile < 16u; ++tile) {
        for (uint32_t t = 0; t < 16u; ++t) {
            const uint8_t exp = exps[tile * 16u + t];
            const float scale = exp ? std::ldexp(1.0f, int(exp) - 127 - 6) : 0.0f;
            const uint8_t *row_dat = data + tile * 256u + t * 16u;
            for (uint32_t d = 0; d < 16u; ++d) {
                const uint8_t b = row_dat[d];
                const uint32_t mag = b & 0x7Fu;
                tok16_x_256[t * 256u + tile * 16u + d] =
                    (!exp || !mag) ? 0.0f : ((b & 0x80u) ? -scale * float(mag) : scale * float(mag));
            }
        }
    }
}

} // namespace qwen38
