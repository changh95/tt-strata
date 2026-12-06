// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// QSA data structures, LDM helpers, FPU 16-block indexer, and Direct Hardware BFP8->Dst UNPACR
// 6-head simultaneous SFPU attention for Track 1 `brisc_qwen38_decode.cpp`.
#pragma once

#include "qwen38_dec_gdn.h"

namespace q38dec {

struct DecQsaTail {
    float k[4][TT_Q38_QSA_HEAD_DIM];     // 4096 B
    float v[4][TT_Q38_QSA_HEAD_DIM];     // 4096 B
    float idx_k[4][TT_Q38_IDX_HEAD_DIM]; // 2048 B
};
static_assert(sizeof(DecQsaTail) == 10240u);

struct DecQsaPkt {
    uint32_t selected_count;
    uint32_t tail_count;
    uint32_t use_bfp4;
    uint32_t async_pack_blk; // 0xFFFFFFFFu = no async pack, else blk = pos >> 2 for helpers 110/111!
    float q[TT_Q38_QSA_Q_HEADS][TT_Q38_QSA_HEAD_DIM]; // 6144 B
    float tail_k[4][TT_Q38_QSA_HEAD_DIM];             // 4096 B (4 tokens for zero-stall slot==3!)
    float tail_v[4][TT_Q38_QSA_HEAD_DIM];             // 4096 B
    uint16_t selected_blocks[TT_Q38_IDX_TOP_BLOCKS];  // 1024 B (supports up to 262,140 tokens!)
};
static_assert(sizeof(DecQsaPkt) <= 0x4000u);

struct DecQsaPart {
    float m;
    float l;
    uint32_t pad[2];
    float o[TT_Q38_QSA_HEAD_DIM];
};
static_assert(sizeof(DecQsaPart) == 1040u);

[[gnu::noinline]] static void dec_qsa_norm_rope(float *vec, const uint16_t *nw, uint32_t dim, const float *rope_cs) {
    float v[TT_Q38_QSA_HEAD_DIM];
    float sq = 0.0f;
    for (uint32_t d = 0u; d < dim; ++d) {
        v[d] = vec[d];
        sq += v[d] * v[d];
    }
    const float inv_dim = (dim == 256u) ? (1.0f / 256.0f) : (1.0f / 128.0f);
    const float ir = q38_rsqrtf(sq * inv_dim + kRmsEps);
    for (uint32_t d = 0u; d < dim; ++d) {
        v[d] = q38_bf16_to_f32(q38_f32_to_bf16(v[d] * ir * (1.0f + q38_bf16_to_f32(nw[d]))));
    }
    constexpr uint32_t kHalf = TT_Q38_QSA_ROPE_DIM / 2u;
    for (uint32_t i = 0u; i < kHalf; ++i) {
        const float c = rope_cs[i];
        const float s = rope_cs[kHalf + i];
        const float x0 = v[i];
        const float x1 = v[i + kHalf];
        v[i] = x0 * c - x1 * s;
        v[i + kHalf] = x1 * c + x0 * s;
    }
    for (uint32_t d = 0u; d < dim; ++d) {
        vec[d] = v[d];
    }
}

// Record Q*K^T (slots 8..15) and V-FMA (slots 16..23) REPLAY bodies ONCE before n_my loop!
// Cuts Pass 1 + Pass 2 BRISC MMIO writes from 864 -> 180/block! Restores Row1 fold (slots 20..27) after attn!
static inline void qsa_record_attn_replays() {
    g_mvmul_cfg.hifi2_dirty = true;
    // Slots 8..15: 4-way Q*K FMA (uses rwc_d = h*16 or h*16 + 8; L4..L7 = K, L0 = acc).
    TTI_REPLAY(8u, 8u, 0u, 1u);
    TTI_SFPLOAD(1u, 3u, 0u, 0u);
    TTI_SFPMAD(4u, 1u, 0u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 2u);
    TTI_SFPMAD(5u, 1u, 0u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 4u);
    TTI_SFPMAD(6u, 1u, 0u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 6u);
    TTI_SFPMAD(7u, 1u, 0u, 0u, 0u);
    // Slots 16..23: 4-tok V-FMA (uses rwc_d = c*2; L4..L7 = wt[h][0..3], L0 = O[h][c]).
    TTI_REPLAY(16u, 8u, 0u, 1u);
    TTI_SFPLOAD(1u, 3u, 0u, 192u);
    TTI_SFPMAD(1u, 4u, 0u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 208u);
    TTI_SFPMAD(1u, 5u, 0u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 224u);
    TTI_SFPMAD(1u, 6u, 0u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 240u);
    TTI_SFPMAD(1u, 7u, 0u, 0u, 0u);
}

static inline void qsa_restore_fold_replay() {
    TTI_REPLAY(20u, 8u, 0u, 1u);
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 2u);
    TTI_SFPLOAD(2u, 3u, 0u, 8u);
    TTI_SFPLOAD(3u, 3u, 0u, 10u);
    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
    TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
    TTI_SFPSTORE(0u, 3u, 0u, 0u);
    TTI_SFPSTORE(1u, 3u, 0u, 2u);
}

// Configure UNPACK0 ONCE for direct hardware BFP8 -> SrcA -> MOVA2D -> FP32 Dst (4 faces = 1088 B)!
static inline void qsa_setup_bfp8_unpack() {
    const uint32_t bfp8 = uint32_t(DataFormat::BFP8);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    wait_tensix(WAIT_UNPACK0 | WAIT_FPU | WAIT_SFPU);
    cfg(1u, (bfp8 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    cfg(64u, (16u << 16) | 0x10u | bfp8);
    cfg(65u, (4u << 16) | 16u);
    cfg(72u, bfp8);
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    TTI_SETC16(5u, 4u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    TTI_DMANOP;
    TTI_SETADCXX(1u, 1023u, 0u);
}

// Fast per-block BFP8 -> FP32 Dst unpack (assumes qsa_setup_bfp8_unpack() already active -> 0 cfg() rewrites!).
static inline void qsa_unpack_bfp8_fast(uint32_t bfp8_1088_l1, uint32_t dst_row) {
    set_base_cfg(L1Base::Unpack0, bfp8_1088_l1);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack0) * 4u);
    FENCE();
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
    TTI_SETADC(1u, 1u, 1u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    for (uint32_t i = 0u; i < 64u; i += 8u) {
        tensix_instruction(TT_OP_MOVA2D(0u, i, 0u, 2u, dst_row + i));
    }
    TTI_CLEARDVALID(1u, 0u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
}

// Process 1..4 tokens across ALL 6 Q-heads simultaneously in Dst:
// Q[6][256] in Dst[0..95], O[6][256] in Dst[96..191], K/V[ntoks][256] unpacked into Dst[192..255]!
// Overlaps V hardware unpack with RV32IMF q38_expf() softmax weights & keeps BFP8 UNPACK0 hot across blocks!
[[gnu::noinline]] static void dec_qsa_sfpu_blk_6h(uint32_t k_addr, uint32_t v_addr, uint32_t red_l1, uint32_t ntoks,
                                                  bool kv_is_bfp8, float mh[6], float lh[6]) {
    if (kv_is_bfp8) {
        qsa_unpack_bfp8_fast(k_addr, 192u);
    } else {
        sfpu_unpack_f32(k_addr, ntoks * 4u, 192u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    }

    for (uint32_t t = 0u; t < ntoks; ++t) {
        const uint32_t kb = 192u + t * 16u;
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u); // rwc_d = 0
        tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, kb + 0u));
        tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, kb + 2u));
        tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, kb + 4u));
        tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, kb + 6u));
        for (uint32_t h = 0u; h < 6u; ++h) {
            const uint32_t idx = t * 6u + h;
            const uint32_t pb = 256u + (idx >> 1) * 4u + (idx & 1u) * 2u;
            TTI_SFPLOADI(0u, 0u, 0u);
            TTI_REPLAY(8u, 8u, 0u, 0u); // rwc_d = h*16!
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, pb - h * 16u));
            TTI_INCRWC(0u, 8u, 0u, 0u);
            TTI_INCRWC(0u, 8u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u); // rwc_d = 0
        tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, kb + 8u));
        tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, kb + 10u));
        tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, kb + 12u));
        tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, kb + 14u));
        TTI_INCRWC(0u, 8u, 0u, 0u); // rwc_d = 8
        for (uint32_t h = 0u; h < 6u; ++h) {
            const uint32_t idx = t * 6u + h;
            const uint32_t pb = 256u + (idx >> 1) * 4u + (idx & 1u) * 2u;
            const uint32_t rwc = h * 16u + 8u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, pb - rwc));
            TTI_REPLAY(8u, 8u, 0u, 0u); // rwc_d = h*16 + 8!
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, pb - rwc));
            TTI_INCRWC(0u, 8u, 0u, 0u);
            TTI_INCRWC(0u, 8u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u); // restore rwc_d = 0
    }

    const uint32_t ng = (ntoks * 6u + 3u) >> 2;
    for (uint32_t g = 0u; g < ng; ++g) {
        const uint32_t base = 256u + g * 8u;
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, base + 0u));
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, base + 2u));
        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, base + 4u));
        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, base + 6u));
        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
        TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
        TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
        TTI_SFPNOP;
        TTI_SFPSHFT2(0u, 0u, 1u, 3u);
        TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
        TTI_SFPNOP;
        TTI_SFPSHFT2(0u, 0u, 1u, 3u);
        TTI_SFPSHFT2(0u, 1u, 1u, 3u);
        TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
        TTI_SFPNOP;
        TTI_SFPSHFT2(0u, 0u, 1u, 3u);
        TTI_SFPSHFT2(0u, 1u, 1u, 3u);
        TTI_SFPSHFT2(0u, 1u, 1u, 3u);
        TTI_SFPSHFT2(0u, 1u, 1u, 3u);
        TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 256u + g * 4u));
    }
    sfpu_pack_blocks(256u, ng, red_l1);
    FENCE();

    // Start V hardware unpack IMMEDIATELY into Dst[192..255] so it overlaps 100% with RV32IMF q38_expf() below!
    if (kv_is_bfp8) {
        qsa_unpack_bfp8_fast(v_addr, 192u);
    } else {
        sfpu_unpack_f32(v_addr, ntoks * 4u, 192u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    }

    const auto *rf = (const float *)red_l1;
    float o_sc[6], wt[6][4];
    for (uint32_t h = 0u; h < 6u; ++h) {
        float sc[4], mb = -1e30f;
        for (uint32_t t = 0u; t < ntoks; ++t) {
            const uint32_t idx = t * 6u + h;
            const float v = rf[(idx >> 2) * 64u + (idx & 3u) * 16u] * kInvSqrt256;
            sc[t] = v;
            if (v > mb) {
                mb = v;
            }
        }
        if (lh[h] == 0.0f) {
            mh[h] = mb;
            o_sc[h] = 0.0f;
            float sum_w = 0.0f;
            for (uint32_t t = 0u; t < ntoks; ++t) {
                const float w = q38_expf(sc[t] - mb);
                wt[h][t] = w;
                sum_w += w;
            }
            lh[h] = sum_w;
        } else if (mb > mh[h]) {
            const float os = q38_expf(mh[h] - mb);
            o_sc[h] = os;
            mh[h] = mb;
            float sum_w = lh[h] * os;
            for (uint32_t t = 0u; t < ntoks; ++t) {
                const float w = q38_expf(sc[t] - mb);
                wt[h][t] = w;
                sum_w += w;
            }
            lh[h] = sum_w;
        } else {
            o_sc[h] = 1.0f;
            float sum_w = lh[h];
            for (uint32_t t = 0u; t < ntoks; ++t) {
                const float w = q38_expf(sc[t] - mh[h]);
                wt[h][t] = w;
                sum_w += w;
            }
            lh[h] = sum_w;
        }
    }

    // Loop-swapped (h outer, c inner) + 8-insn REPLAY(8,8) for ntoks==4 (cuts 528 -> 192 MMIO writes/block!)
    for (uint32_t h = 0u; h < 6u; ++h) {
        for (uint32_t t = 0u; t < ntoks; ++t) {
            const uint32_t bits = q38_f32_to_u32(wt[h][t]);
            tensix_instruction(TT_OP_SFPLOADI(4u + t, 8u, bits >> 16));
            tensix_instruction(TT_OP_SFPLOADI(4u + t, 10u, bits & 0xFFFFu));
        }
        const float os = o_sc[h];
        const bool os_scale = (os != 0.0f && os != 1.0f);
        if (os_scale) {
            sfpu_load_f32_imm<3u>(os);
        }
        const uint32_t h_base = 96u + h * 16u;
        if (ntoks == 4u) {
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u); // rwc_d = 0
            for (uint32_t c = 0u; c < 8u; ++c) {
                if (os == 0.0f) {
                    TTI_SFPLOADI(0u, 0u, 0u);
                } else if (os == 1.0f) {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, h_base));
                } else {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, h_base));
                    TTI_SFPMUL(0u, 3u, 9u, 0u, 0u);
                }
                TTI_REPLAY(16u, 8u, 0u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, h_base));
                TTI_INCRWC(0u, 2u, 0u, 0u); // rwc_d += 2
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u); // restore rwc_d = 0
        } else {
            for (uint32_t c = 0u; c < 8u; ++c) {
                const uint32_t off = c * 2u;
                const uint32_t ob = h_base + off;
                if (os == 0.0f) {
                    TTI_SFPLOADI(0u, 0u, 0u);
                } else if (os == 1.0f) {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, ob));
                } else {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, ob));
                    TTI_SFPMUL(0u, 3u, 9u, 0u, 0u);
                }
                for (uint32_t t = 0u; t < ntoks; ++t) {
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 192u + t * 16u + off));
                    tensix_instruction(TT_OP_SFPMAD(1u, 4u + t, 0u, 0u, 0u));
                }
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, ob));
            }
        }
    }
    wait_tensix(WAIT_SFPU);
}

} // namespace q38dec
