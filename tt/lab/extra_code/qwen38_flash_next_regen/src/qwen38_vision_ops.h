// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Exact FP32 LayerNorm, gelu_pytorch_tanh, bilinear pos_embed, 2D Vision RoPE, and multi-head attention helpers
// shared by both the 480-core VisionTower and the FP32 PCC verifier.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "qwen38_vision.h"
#include "qwen38_weights.h"

namespace q38vis {

inline void read_vec_f32(const TtqFile &ttq, const std::string &name, std::vector<float> &out) {
    const auto &rec = ttq.require(name);
    size_t n = 1u;
    for (uint32_t i = 0u; i < rec.rank; ++i) {
        n *= size_t(rec.shape[i]);
    }
    out.resize(n);
    q38wt::read_ttq_f32_slice(ttq, rec, 0u, n, out.data());
}

inline Qwen38MatDesc upload_vis_mat_sharded(q38rt::Qwen38Runtime &rt, const TtqFile &ttq, const std::string &name,
                                            uint32_t &out_pad_rows) {
    const auto &rec = ttq.require(name);
    const uint32_t rows = uint32_t(rec.shape[0]);
    const uint32_t cols = uint32_t(rec.shape[1]);
    const uint32_t total_strips = (rows + 15u) / 16u;
    const size_t nc = rt.num_chips();
    const uint32_t strips_per_chip = (total_strips + uint32_t(nc) - 1u) / uint32_t(nc);
    const uint32_t sb = cols * 17u;
    out_pad_rows = strips_per_chip * uint32_t(nc) * 16u - rows;

    const auto *src = (const uint8_t *)ttq.data(rec);
    std::vector<std::vector<uint8_t>> chip_bufs(nc, std::vector<uint8_t>(strips_per_chip * sb, 0u));
    std::vector<const uint8_t *> ptrs(nc);
    for (size_t c = 0; c < nc; ++c) {
        const uint32_t s0 = uint32_t(c) * strips_per_chip;
        if (s0 < total_strips) {
            const uint32_t copy_s = std::min(strips_per_chip, total_strips - s0);
            std::memcpy(chip_bufs[c].data(), src + size_t(s0) * sb, size_t(copy_s) * sb);
        }
        ptrs[c] = chip_bufs[c].data();
    }
    return rt.upload_mat_strips(cols, strips_per_chip, TT_Q38_WFMT_BFP8, ptrs);
}

inline void vis_layernorm(const float *x, const float *w, const float *b, uint32_t n_toks, uint32_t dim, float *y) {
    for (uint32_t t = 0u; t < n_toks; ++t) {
        const float *xp = x + size_t(t) * dim;
        float *yp = y + size_t(t) * dim;
        double mean = 0.0;
        for (uint32_t d = 0u; d < dim; ++d) {
            mean += double(xp[d]);
        }
        mean /= double(dim);
        double var = 0.0;
        for (uint32_t d = 0u; d < dim; ++d) {
            const double df = double(xp[d]) - mean;
            var += df * df;
        }
        const float inv = float(1.0 / std::sqrt(var / double(dim) + 1e-6));
        for (uint32_t d = 0u; d < dim; ++d) {
            yp[d] = (xp[d] - float(mean)) * inv * w[d] + b[d];
        }
    }
}

inline float gelu_pytorch_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

inline void vis_add_pos_embed(const std::vector<float> &pos_embed, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
                              float *hidden) {
    const uint32_t mh = grid_h / kVisMerge;
    const uint32_t mw = grid_w / kVisMerge;
    const uint32_t per_frame = grid_h * grid_w;
    for (uint32_t t = 0u; t < grid_t; ++t) {
        uint32_t idx = t * per_frame;
        for (uint32_t bh = 0u; bh < mh; ++bh) {
            for (uint32_t bw = 0u; bw < mw; ++bw) {
                for (uint32_t ih = 0u; ih < kVisMerge; ++ih) {
                    for (uint32_t iw = 0u; iw < kVisMerge; ++iw) {
                        const uint32_t ph = bh * kVisMerge + ih;
                        const uint32_t pw = bw * kVisMerge + iw;
                        const float fy = (grid_h > 1u) ? (float(ph) * float(kVisPosGrid - 1u) / float(grid_h - 1u)) : 0.0f;
                        const float fx = (grid_w > 1u) ? (float(pw) * float(kVisPosGrid - 1u) / float(grid_w - 1u)) : 0.0f;
                        const uint32_t y0 = std::min(uint32_t(fy), kVisPosGrid - 1u);
                        const uint32_t x0 = std::min(uint32_t(fx), kVisPosGrid - 1u);
                        const uint32_t y1 = std::min(y0 + 1u, kVisPosGrid - 1u);
                        const uint32_t x1 = std::min(x0 + 1u, kVisPosGrid - 1u);
                        const float wy = fy - float(y0), wx = fx - float(x0);
                        const float *p00 = pos_embed.data() + size_t(y0 * kVisPosGrid + x0) * kVisDim;
                        const float *p01 = pos_embed.data() + size_t(y0 * kVisPosGrid + x1) * kVisDim;
                        const float *p10 = pos_embed.data() + size_t(y1 * kVisPosGrid + x0) * kVisDim;
                        const float *p11 = pos_embed.data() + size_t(y1 * kVisPosGrid + x1) * kVisDim;
                        float *hp = hidden + size_t(idx++) * kVisDim;
                        for (uint32_t d = 0u; d < kVisDim; ++d) {
                            const float top = p00[d] * (1.0f - wx) + p01[d] * wx;
                            const float bot = p10[d] * (1.0f - wx) + p11[d] * wx;
                            hp[d] += top * (1.0f - wy) + bot * wy;
                        }
                    }
                }
            }
        }
    }
}

inline void vis_build_2d_rope(uint32_t grid_t, uint32_t grid_h, uint32_t grid_w, std::vector<float> &cos_tbl,
                              std::vector<float> &sin_tbl) {
    constexpr uint32_t kHalf = kVisHeadDim / 2u; // 36
    constexpr uint32_t kAxis = kHalf / 2u;       // 18 (18 height + 18 width)
    const uint32_t n_toks = grid_t * grid_h * grid_w;
    cos_tbl.resize(size_t(n_toks) * kHalf);
    sin_tbl.resize(size_t(n_toks) * kHalf);
    float inv_freq[kAxis];
    for (uint32_t i = 0u; i < kAxis; ++i) {
        inv_freq[i] = std::pow(10000.0f, -float(2u * i) / float(kHalf));
    }
    const uint32_t mh = grid_h / kVisMerge;
    const uint32_t mw = grid_w / kVisMerge;
    uint32_t idx = 0u;
    for (uint32_t t = 0u; t < grid_t; ++t) {
        for (uint32_t bh = 0u; bh < mh; ++bh) {
            for (uint32_t bw = 0u; bw < mw; ++bw) {
                for (uint32_t ih = 0u; ih < kVisMerge; ++ih) {
                    for (uint32_t iw = 0u; iw < kVisMerge; ++iw) {
                        const float ph = float(bh * kVisMerge + ih);
                        const float pw = float(bw * kVisMerge + iw);
                        float *cp = cos_tbl.data() + size_t(idx) * kHalf;
                        float *sp = sin_tbl.data() + size_t(idx) * kHalf;
                        for (uint32_t i = 0u; i < kAxis; ++i) {
                            cp[i] = std::cos(ph * inv_freq[i]);
                            sp[i] = std::sin(ph * inv_freq[i]);
                            cp[kAxis + i] = std::cos(pw * inv_freq[i]);
                            sp[kAxis + i] = std::sin(pw * inv_freq[i]);
                        }
                        ++idx;
                    }
                }
            }
        }
    }
}

inline void vis_apply_rope_and_attn(const float *qkv, const std::vector<float> &cos_tbl,
                                    const std::vector<float> &sin_tbl, uint32_t n_toks, float *attn_out) {
    constexpr uint32_t kHalf = kVisHeadDim / 2u;
    const float scale = 1.0f / std::sqrt(float(kVisHeadDim));
    std::vector<float> q_rot(size_t(n_toks) * kVisDim);
    std::vector<float> k_rot(size_t(n_toks) * kVisDim);
    for (uint32_t t = 0u; t < n_toks; ++t) {
        const float *src = qkv + size_t(t) * 3u * kVisDim;
        const float *cp = cos_tbl.data() + size_t(t) * kHalf;
        const float *sp = sin_tbl.data() + size_t(t) * kHalf;
        for (uint32_t h = 0u; h < kVisHeads; ++h) {
            const float *qs = src + h * kVisHeadDim;
            const float *ks = src + kVisDim + h * kVisHeadDim;
            float *qd = q_rot.data() + size_t(t) * kVisDim + h * kVisHeadDim;
            float *kd = k_rot.data() + size_t(t) * kVisDim + h * kVisHeadDim;
            for (uint32_t i = 0u; i < kHalf; ++i) {
                qd[i] = qs[i] * cp[i] - qs[kHalf + i] * sp[i];
                qd[kHalf + i] = qs[kHalf + i] * cp[i] + qs[i] * sp[i];
                kd[i] = ks[i] * cp[i] - ks[kHalf + i] * sp[i];
                kd[kHalf + i] = ks[kHalf + i] * cp[i] + ks[i] * sp[i];
            }
        }
    }
    std::vector<float> scores(n_toks);
    for (uint32_t h = 0u; h < kVisHeads; ++h) {
        for (uint32_t qi = 0u; qi < n_toks; ++qi) {
            const float *qp = q_rot.data() + size_t(qi) * kVisDim + h * kVisHeadDim;
            float max_s = -1e30f;
            for (uint32_t ki = 0u; ki < n_toks; ++ki) {
                const float *kp = k_rot.data() + size_t(ki) * kVisDim + h * kVisHeadDim;
                float dot = 0.0f;
                for (uint32_t d = 0u; d < kVisHeadDim; ++d) {
                    dot += qp[d] * kp[d];
                }
                const float s = dot * scale;
                scores[ki] = s;
                if (s > max_s) {
                    max_s = s;
                }
            }
            float sum_e = 0.0f;
            for (uint32_t ki = 0u; ki < n_toks; ++ki) {
                scores[ki] = std::exp(scores[ki] - max_s);
                sum_e += scores[ki];
            }
            const float inv_e = 1.0f / sum_e;
            float *op = attn_out + size_t(qi) * kVisDim + h * kVisHeadDim;
            std::memset(op, 0, kVisHeadDim * sizeof(float));
            for (uint32_t ki = 0u; ki < n_toks; ++ki) {
                const float w = scores[ki] * inv_e;
                const float *vp = qkv + size_t(ki) * 3u * kVisDim + 2u * kVisDim + h * kVisHeadDim;
                for (uint32_t d = 0u; d < kVisHeadDim; ++d) {
                    op[d] += w * vp[d];
                }
            }
        }
    }
}

} // namespace q38vis
