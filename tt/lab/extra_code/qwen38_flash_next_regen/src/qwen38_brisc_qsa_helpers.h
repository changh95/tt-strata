// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Helper data structures and LDM-accelerated online-softmax / indexer primitives for QSA.
#pragma once

#include "qwen38_brisc_gr_ple.h"

namespace q38fw {

struct QsaTailState {
    float k[4][TT_Q38_QSA_HEAD_DIM];     // 4096 B
    float v[4][TT_Q38_QSA_HEAD_DIM];     // 4096 B
    float idx_k[4][TT_Q38_IDX_HEAD_DIM]; // 2048 B
};
static_assert(sizeof(QsaTailState) == 10240u);

struct QsaAttnPkt {
    uint32_t selected_count;
    uint32_t tail_count;
    uint32_t use_bfp4;
    uint32_t pad;
    float q[TT_Q38_QSA_Q_HEADS][TT_Q38_QSA_HEAD_DIM]; // 6144 B
    float tail_k[3][TT_Q38_QSA_HEAD_DIM];             // 3072 B
    float tail_v[3][TT_Q38_QSA_HEAD_DIM];             // 3072 B
    uint32_t selected_blocks[TT_Q38_IDX_TOP_BLOCKS];  // 2048 B
};
static_assert(sizeof(QsaAttnPkt) <= 0x4000u);

// Per-head partial (1040 B, 16B aligned) and 32-dim slice partial (144 B, 16B aligned) for 48-worker parallel qsa_red!
struct QsaHeadPartial {
    float m;
    float l;
    uint32_t pad[2];
    float o[TT_Q38_QSA_HEAD_DIM];
};
static_assert(sizeof(QsaHeadPartial) == 1040u);
static_assert(120u * sizeof(QsaHeadPartial) <= 0x20000u); // 124.8 KB <= 128 KB SCRATCH_Y_LOCAL!

struct QsaSlicePartial {
    float m;
    float l;
    float o[16];
    uint32_t pad[2];
};
static_assert(sizeof(QsaSlicePartial) == 80u);

struct QsaIdxCand {
    float score;
    uint32_t blk;
};

static inline bool idx_better(float sa, uint32_t ba, float sb, uint32_t bb) {
    return (sa > sb) || (sa == sb && ba < bb);
}

[[gnu::noinline]] static void qsa_norm_rope_vec(float *vec, const uint16_t *nw, uint32_t dim, const float *rope_cs) {
    float v_ldm[TT_Q38_QSA_HEAD_DIM];
    float sq = 0.0f;
    for (uint32_t d = 0u; d < dim; ++d) {
        const float v = vec[d];
        v_ldm[d] = v;
        sq += v * v;
    }
    const float inv_dim = (dim == 256u) ? (1.0f / 256.0f) : (1.0f / 128.0f);
    const float ir = q38_rsqrtf(sq * inv_dim + kRmsEps);
    for (uint32_t d = 0u; d < dim; ++d) {
        v_ldm[d] = q38_bf16_to_f32(q38_f32_to_bf16(v_ldm[d] * ir * (1.0f + q38_bf16_to_f32(nw[d]))));
    }
    const uint32_t half = TT_Q38_QSA_ROPE_DIM / 2u;
    for (uint32_t i = 0u; i < half; ++i) {
        const float c = rope_cs[i];
        const float s = rope_cs[half + i];
        const float x0 = v_ldm[i];
        const float x1 = v_ldm[i + half];
        v_ldm[i] = x0 * c - x1 * s;
        v_ldm[i + half] = x1 * c + x0 * s;
    }
    for (uint32_t d = 0u; d < dim; ++d) {
        vec[d] = v_ldm[d];
    }
}

static inline void qsa_heap_push(QsaIdxCand *heap, uint32_t &sz, uint32_t cap, float score, uint32_t blk) {
    if (sz < cap) {
        uint32_t cur = sz++;
        heap[cur] = {score, blk};
        while (cur > 0u) {
            const uint32_t par = (cur - 1u) >> 1;
            if (!idx_better(heap[cur].score, heap[cur].blk, heap[par].score, heap[par].blk)) {
                const QsaIdxCand tmp = heap[par];
                heap[par] = heap[cur];
                heap[cur] = tmp;
                cur = par;
            } else {
                break;
            }
        }
        return;
    }
    if (!idx_better(score, blk, heap[0].score, heap[0].blk)) {
        return;
    }
    heap[0] = {score, blk};
    uint32_t cur = 0u;
    for (;;) {
        const uint32_t l = cur * 2u + 1u;
        const uint32_t r = l + 1u;
        uint32_t worst = cur;
        if (l < sz && !idx_better(heap[l].score, heap[l].blk, heap[worst].score, heap[worst].blk)) {
            worst = l;
        }
        if (r < sz && !idx_better(heap[r].score, heap[r].blk, heap[worst].score, heap[worst].blk)) {
            worst = r;
        }
        if (worst == cur) {
            break;
        }
        const QsaIdxCand tmp = heap[cur];
        heap[cur] = heap[worst];
        heap[worst] = tmp;
        cur = worst;
    }
}

// LDM-accelerated single-head online-softmax over `ntoks` (1..4) tokens.
static inline void qsa_head_add_toks(float &mh, float &lh, float o_ldm[TT_Q38_QSA_HEAD_DIM],
                                     const float q_ldm[TT_Q38_QSA_HEAD_DIM], const float *k_blk, const float *v_blk,
                                     uint32_t ntoks) {
    for (uint32_t t = 0u; t < ntoks; ++t) {
        const float *kt = k_blk + t * TT_Q38_QSA_HEAD_DIM;
        const float *vt = v_blk + t * TT_Q38_QSA_HEAD_DIM;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < TT_Q38_QSA_HEAD_DIM; d += 4u) {
            dot += q_ldm[d + 0u] * kt[d + 0u];
            dot += q_ldm[d + 1u] * kt[d + 1u];
            dot += q_ldm[d + 2u] * kt[d + 2u];
            dot += q_ldm[d + 3u] * kt[d + 3u];
        }
        const float s = dot * kInvSqrt256;
        if (lh == 0.0f) {
            mh = s;
            lh = 1.0f;
            for (uint32_t d = 0u; d < TT_Q38_QSA_HEAD_DIM; d += 4u) {
                o_ldm[d + 0u] = vt[d + 0u];
                o_ldm[d + 1u] = vt[d + 1u];
                o_ldm[d + 2u] = vt[d + 2u];
                o_ldm[d + 3u] = vt[d + 3u];
            }
        } else if (s > mh) {
            const float sc = q38_expf(mh - s);
            mh = s;
            lh = lh * sc + 1.0f;
            for (uint32_t d = 0u; d < TT_Q38_QSA_HEAD_DIM; d += 4u) {
                o_ldm[d + 0u] = o_ldm[d + 0u] * sc + vt[d + 0u];
                o_ldm[d + 1u] = o_ldm[d + 1u] * sc + vt[d + 1u];
                o_ldm[d + 2u] = o_ldm[d + 2u] * sc + vt[d + 2u];
                o_ldm[d + 3u] = o_ldm[d + 3u] * sc + vt[d + 3u];
            }
        } else {
            const float w = q38_expf(s - mh);
            lh = lh + w;
            for (uint32_t d = 0u; d < TT_Q38_QSA_HEAD_DIM; d += 4u) {
                o_ldm[d + 0u] = o_ldm[d + 0u] + w * vt[d + 0u];
                o_ldm[d + 1u] = o_ldm[d + 1u] + w * vt[d + 1u];
                o_ldm[d + 2u] = o_ldm[d + 2u] + w * vt[d + 2u];
                o_ldm[d + 3u] = o_ldm[d + 3u] + w * vt[d + 3u];
            }
        }
    }
}

// Branchless 256-entry LDM LUT decoder for 4-tok BFP8 KV block (eliminates 4096 unpredictable branches/block!).
static inline void qsa_init_bfp8_lut(float lut[256]) {
    for (uint32_t i = 0u; i < 128u; ++i) {
        const float v = float(i);
        lut[i] = v;
        lut[128u + i] = -v;
    }
}

[[gnu::noinline]] static void qsa_head_add_bfp8_blk4(float &mh, float &lh, float o_ldm[TT_Q38_QSA_HEAD_DIM],
                                                     const float q_ldm[TT_Q38_QSA_HEAD_DIM],
                                                     const uint8_t *raw_kv_2176, const float bfp8_lut[256]) {
    uint32_t kv_words[TT_Q38_KV_BFP8_BLK_BYTES / 4u]; // 2176 B in 1-cycle LDM!
    const auto *src_w = (const uint32_t *)raw_kv_2176;
    for (uint32_t i = 0u; i < TT_Q38_KV_BFP8_BLK_BYTES / 4u; i += 4u) {
        kv_words[i + 0u] = src_w[i + 0u];
        kv_words[i + 1u] = src_w[i + 1u];
        kv_words[i + 2u] = src_w[i + 2u];
        kv_words[i + 3u] = src_w[i + 3u];
    }
    const auto *kv_b = (const uint8_t *)kv_words;
    const uint8_t *k_exps = kv_b;
    const uint8_t *k_data = kv_b + 64u;
    const uint8_t *v_exps = kv_b + TT_Q38_KV_BFP8_HALF_BYTES;
    const uint8_t *v_data = v_exps + 64u;
    for (uint32_t t = 0u; t < 4u; ++t) {
        float dot = 0.0f;
        const uint32_t sec0 = t * 16u;
        for (uint32_t s = 0u; s < 16u; ++s) {
            const uint8_t exp = k_exps[sec0 + s];
            if (exp <= 6u) {
                continue;
            }
            const float scale = q38_u32_to_f32(uint32_t(exp - 6u) << 23);
            const uint8_t *src = k_data + (sec0 + s) * 16u;
            const float *qp = q_ldm + s * 16u;
            float sdot = 0.0f;
            for (uint32_t i = 0u; i < 16u; i += 4u) {
                sdot += qp[i + 0u] * bfp8_lut[src[i + 0u]];
                sdot += qp[i + 1u] * bfp8_lut[src[i + 1u]];
                sdot += qp[i + 2u] * bfp8_lut[src[i + 2u]];
                sdot += qp[i + 3u] * bfp8_lut[src[i + 3u]];
            }
            dot += sdot * scale;
        }
        const float sc_score = dot * kInvSqrt256;
        if (lh == 0.0f) {
            mh = sc_score;
            lh = 1.0f;
            for (uint32_t s = 0u; s < 16u; ++s) {
                const uint8_t exp = v_exps[sec0 + s];
                float *op = o_ldm + s * 16u;
                if (exp <= 6u) {
                    for (uint32_t i = 0u; i < 16u; i += 4u) {
                        op[i + 0u] = 0.0f;
                        op[i + 1u] = 0.0f;
                        op[i + 2u] = 0.0f;
                        op[i + 3u] = 0.0f;
                    }
                    continue;
                }
                const float scale = q38_u32_to_f32(uint32_t(exp - 6u) << 23);
                const uint8_t *src = v_data + (sec0 + s) * 16u;
                for (uint32_t i = 0u; i < 16u; i += 4u) {
                    op[i + 0u] = scale * bfp8_lut[src[i + 0u]];
                    op[i + 1u] = scale * bfp8_lut[src[i + 1u]];
                    op[i + 2u] = scale * bfp8_lut[src[i + 2u]];
                    op[i + 3u] = scale * bfp8_lut[src[i + 3u]];
                }
            }
        } else if (sc_score > mh) {
            const float o_scale = q38_expf(mh - sc_score);
            mh = sc_score;
            lh = lh * o_scale + 1.0f;
            for (uint32_t s = 0u; s < 16u; ++s) {
                const uint8_t exp = v_exps[sec0 + s];
                float *op = o_ldm + s * 16u;
                if (exp <= 6u) {
                    for (uint32_t i = 0u; i < 16u; i += 4u) {
                        op[i + 0u] = op[i + 0u] * o_scale;
                        op[i + 1u] = op[i + 1u] * o_scale;
                        op[i + 2u] = op[i + 2u] * o_scale;
                        op[i + 3u] = op[i + 3u] * o_scale;
                    }
                    continue;
                }
                const float scale = q38_u32_to_f32(uint32_t(exp - 6u) << 23);
                const uint8_t *src = v_data + (sec0 + s) * 16u;
                for (uint32_t i = 0u; i < 16u; i += 4u) {
                    op[i + 0u] = op[i + 0u] * o_scale + scale * bfp8_lut[src[i + 0u]];
                    op[i + 1u] = op[i + 1u] * o_scale + scale * bfp8_lut[src[i + 1u]];
                    op[i + 2u] = op[i + 2u] * o_scale + scale * bfp8_lut[src[i + 2u]];
                    op[i + 3u] = op[i + 3u] * o_scale + scale * bfp8_lut[src[i + 3u]];
                }
            }
        } else {
            const float v_weight = q38_expf(sc_score - mh);
            lh = lh + v_weight;
            for (uint32_t s = 0u; s < 16u; ++s) {
                const uint8_t exp = v_exps[sec0 + s];
                if (exp <= 6u) {
                    continue;
                }
                const float w_scale = q38_u32_to_f32(uint32_t(exp - 6u) << 23) * v_weight;
                const uint8_t *src = v_data + (sec0 + s) * 16u;
                float *op = o_ldm + s * 16u;
                for (uint32_t i = 0u; i < 16u; i += 4u) {
                    op[i + 0u] = op[i + 0u] + w_scale * bfp8_lut[src[i + 0u]];
                    op[i + 1u] = op[i + 1u] + w_scale * bfp8_lut[src[i + 1u]];
                    op[i + 2u] = op[i + 2u] + w_scale * bfp8_lut[src[i + 2u]];
                    op[i + 3u] = op[i + 3u] + w_scale * bfp8_lut[src[i + 3u]];
                }
            }
        }
    }
}

static inline void qsa_slice_merge_ldm(float &mh, float &lh, float o_ldm[16], const QsaSlicePartial &src) {
    if (src.l == 0.0f) {
        return;
    }
    if (lh == 0.0f) {
        mh = src.m;
        lh = src.l;
        for (uint32_t d = 0u; d < 16u; d += 4u) {
            o_ldm[d + 0u] = src.o[d + 0u];
            o_ldm[d + 1u] = src.o[d + 1u];
            o_ldm[d + 2u] = src.o[d + 2u];
            o_ldm[d + 3u] = src.o[d + 3u];
        }
        return;
    }
    if (src.m > mh) {
        const float sc = q38_expf(mh - src.m);
        mh = src.m;
        lh = lh * sc + src.l;
        for (uint32_t d = 0u; d < 16u; d += 4u) {
            o_ldm[d + 0u] = o_ldm[d + 0u] * sc + src.o[d + 0u];
            o_ldm[d + 1u] = o_ldm[d + 1u] * sc + src.o[d + 1u];
            o_ldm[d + 2u] = o_ldm[d + 2u] * sc + src.o[d + 2u];
            o_ldm[d + 3u] = o_ldm[d + 3u] * sc + src.o[d + 3u];
        }
    } else {
        const float sc = q38_expf(src.m - mh);
        lh = lh + src.l * sc;
        for (uint32_t d = 0u; d < 16u; d += 4u) {
            o_ldm[d + 0u] = o_ldm[d + 0u] + src.o[d + 0u] * sc;
            o_ldm[d + 1u] = o_ldm[d + 1u] + src.o[d + 1u] * sc;
            o_ldm[d + 2u] = o_ldm[d + 2u] + src.o[d + 2u] * sc;
            o_ldm[d + 3u] = o_ldm[d + 3u] + src.o[d + 3u] * sc;
        }
    }
}

static inline void qsa_head_merge_ldm(float &mh, float &lh, float o_ldm[TT_Q38_QSA_HEAD_DIM],
                                      const QsaHeadPartial &src) {
    if (src.l == 0.0f) {
        return;
    }
    if (lh == 0.0f) {
        mh = src.m;
        lh = src.l;
        for (uint32_t d = 0u; d < TT_Q38_QSA_HEAD_DIM; d += 4u) {
            o_ldm[d + 0u] = src.o[d + 0u];
            o_ldm[d + 1u] = src.o[d + 1u];
            o_ldm[d + 2u] = src.o[d + 2u];
            o_ldm[d + 3u] = src.o[d + 3u];
        }
        return;
    }
    if (src.m > mh) {
        const float sc = q38_expf(mh - src.m);
        mh = src.m;
        lh = lh * sc + src.l;
        for (uint32_t d = 0u; d < TT_Q38_QSA_HEAD_DIM; d += 4u) {
            o_ldm[d + 0u] = o_ldm[d + 0u] * sc + src.o[d + 0u];
            o_ldm[d + 1u] = o_ldm[d + 1u] * sc + src.o[d + 1u];
            o_ldm[d + 2u] = o_ldm[d + 2u] * sc + src.o[d + 2u];
            o_ldm[d + 3u] = o_ldm[d + 3u] * sc + src.o[d + 3u];
        }
    } else {
        const float sc = q38_expf(src.m - mh);
        lh = lh + src.l * sc;
        for (uint32_t d = 0u; d < TT_Q38_QSA_HEAD_DIM; d += 4u) {
            o_ldm[d + 0u] = o_ldm[d + 0u] + src.o[d + 0u] * sc;
            o_ldm[d + 1u] = o_ldm[d + 1u] + src.o[d + 1u] * sc;
            o_ldm[d + 2u] = o_ldm[d + 2u] + src.o[d + 2u] * sc;
            o_ldm[d + 3u] = o_ldm[d + 3u] + src.o[d + 3u] * sc;
        }
    }
}

} // namespace q38fw
