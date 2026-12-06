// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Batched QSA data structures, SFPU norm+RoPE, direct hardware BFP8->Dst UNPACR 6-head
// TTI_REPLAY attention, and 6-way SFPU softmax merge for `brisc_qwen38_batch_mtp.cpp`.
#pragma once

#include "qwen38_bm_gr.h"

namespace q38bm {

constexpr uint32_t kQsaMaxUnion = 2560u; // supports up to R_u=5 x 512 distinct blocks!
constexpr uint32_t kQsaSubQOff = 0x00000u;
constexpr uint32_t kQsaSubTailKvOff = 0x30000u; // B x 16 KB (8 KB tail_k + 8 KB tail_v)
constexpr uint32_t kQsaSubMetaOff = 0x50000u;   // B x sizeof(BmQsaUserMeta) (<= 82432 B, ends at 0x64200)
constexpr uint32_t kQsaSubKvNewOff = 0x50000u;  // R x 2560 B (<= 80 KB; consumed before meta written!)
constexpr uint32_t kQsaSubIdxQOff =
    0x66000u; // B x ceil(R_u/2) x 2048 B (<= 36 KB for B=6,R_u=5; ends <= 0x6F000 < 0x73000!)

struct BmQsaTail {
    float k[4][TT_Q38_QSA_HEAD_DIM];     // 4096 B
    float v[4][TT_Q38_QSA_HEAD_DIM];     // 4096 B
    float idx_k[4][TT_Q38_IDX_HEAD_DIM]; // 2048 B
};
static_assert(sizeof(BmQsaTail) == 10240u);

struct BmQsaUserMeta {
    uint32_t union_cnt;
    uint32_t total_tail_toks;
    uint32_t tail_start[TT_BM_MAX_MTP_K + 1u]; // start index in local_tail_kv[0..7] for token t
    uint32_t tail_len[TT_BM_MAX_MTP_K + 1u];   // number of tail tokens visible to token t
    uint16_t ch_cnt[8];                        // non-zero sum iff entries[] is channel-grouped [ch0][ch1]..[ch7]!
    uint32_t entries[kQsaMaxUnion];            // bits [15:0]=blk, [23:16]=mask (bit t = token t attends)
};
static_assert(sizeof(BmQsaUserMeta) == 10304u);
static_assert(kQsaSubMetaOff + TT_BM_MAX_BATCH * sizeof(BmQsaUserMeta) <= 0x65000u);
static_assert(kQsaSubIdxQOff + 6u * 3u * 2048u <= 0x73000u);
static_assert(kQsaSubIdxQOff + TT_BM_MAX_BATCH * 2u * 2048u <= 0x73000u);

static inline uint32_t bm_qsa_meta_active_bytes(uint32_t ucnt) {
    return (64u + ucnt * 4u + 15u) & ~15u;
}

struct BmQsaPart {
    float m;
    float l;
    uint32_t pad[2];
    float o[TT_Q38_QSA_HEAD_DIM];
};
static_assert(sizeof(BmQsaPart) == 1040u);

// Fast SFPU RMSNorm (1+w) + 32-pair RoPE for Q (256) or idx_q (128).
[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_qsa_norm_rope(uint32_t in_bf16, uint32_t nw_bf16, uint32_t dim,
                                                                      const float *rope_cs, uint32_t out_f32) {
    const uint32_t blocks = dim >> 6;
    sfpu_setup_f32(false);
    sfpu_unpack_bf16_to_dst(in_bf16, dim, 0u);
    sfpu_unpack_bf16_to_dst(nw_bf16, dim, 32u);
    TTI_SFPLOADI(6u, 0u, 0u);
    TTI_SFPLOADI(7u, 0u, 0u);
    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint32_t r = b * 4u;
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
        TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
        TTI_SFPMAD(2u, 2u, 7u, 7u, 0u);
    }
    const float sq = sfpu_reduce_l67_scalar(out_f32, 64u);
    const float inv_dim = (dim == 256u) ? (1.0f / 256.0f) : (1.0f / 128.0f);
    const float ir = q38_rsqrtf(sq * inv_dim + kRmsEps);

    sfpu_load_f32_imm<5u>(ir);
    for (uint32_t b = 0u; b < blocks; ++b) {
        for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
            const uint32_t r = b * 4u + eo;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 32u + r));
            TTI_SFPADD(10u, 1u, 10u, 1u, 0u);
            TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
            TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r));
        }
    }
    sfpu_pack_blocks(0u, blocks, out_f32);
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();

    auto *vp = (float *)out_f32;
    float r_lo[32], r_hi[32], rc[32], rs[32];
    for (uint32_t i = 0u; i < 32u; ++i) {
        r_lo[i] = vp[i];
        r_hi[i] = vp[32u + i];
        rc[i] = rope_cs[i];
        rs[i] = rope_cs[32u + i];
    }
    for (uint32_t i = 0u; i < 32u; ++i) {
        vp[i] = r_lo[i] * rc[i] - r_hi[i] * rs[i];
        vp[32u + i] = r_hi[i] * rc[i] + r_lo[i] * rs[i];
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void qsa_record_attn_replays() {
    g_mvmul_cfg.replay_dirty = true;
    // 32-slot zero-RAW ping-pong REPLAYs: K-dot bank0 (0..7, Dst[192]), K-dot bank1 (8..15, Dst[320]),
    // V-acc bank0 (16..23, Dst[192]), V-acc bank1 (24..31, Dst[320]) — overlaps MOVA2D 100% with SFPU!
    for (uint32_t b = 0u; b < 2u; ++b) {
        const uint32_t d0 = b ? 320u : 192u;
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_REPLAY(b * 8u, 8u, 0u, 1u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPLOAD(4u, 3u, 0u, d0 + 0u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPLOAD(6u, 3u, 0u, d0 + 16u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPMAD(5u, 4u, 0u, 0u, 0u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPLOAD(4u, 3u, 0u, d0 + 32u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPMAD(5u, 6u, 1u, 1u, 0u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPLOAD(6u, 3u, 0u, d0 + 48u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPMAD(5u, 4u, 2u, 2u, 0u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPMAD(5u, 6u, 3u, 3u, 0u));

        PHYS_WR32(TENSIX_INST_BASE, TT_OP_REPLAY(16u + b * 8u, 8u, 0u, 1u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPLOAD(1u, 3u, 0u, d0 + 0u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPLOAD(2u, 3u, 0u, d0 + 16u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPMAD(1u, 4u, 0u, 0u, 0u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPLOAD(1u, 3u, 0u, d0 + 32u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPMUL(2u, 5u, 9u, 2u, 0u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPMAD(1u, 6u, 0u, 0u, 0u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPLOAD(1u, 3u, 0u, d0 + 48u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPMAD(1u, 7u, 2u, 2u, 0u));
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void qsa_setup_bfp8_unpack() {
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
    PHYS_WR32(TENSIX_INST_BASE, TT_OP_SETADCXX(1u, 1023u, 0u));
}

// Split BFP8 unpack into UNPACR (SrcA, overlaps 100% with SFPU!) + MOVA2D commit (Dst[192], 100% race-free!).
[[gnu::noinline, gnu::optimize("Os")]] static void qsa_unpack_bfp8_start(uint32_t bfp8_1088_l1) {
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
    set_base_pipelined(L1Base::Unpack0, bfp8_1088_l1);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
    TTI_SETADC(1u, 1u, 1u, 0u);
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
}

[[gnu::noinline, gnu::optimize("Os")]] static void qsa_unpack_bfp8_commit(uint32_t dst_base = 192u,
                                                                          bool stall_math_sfpu = true,
                                                                          bool wait_sfpu_after = true) {
    if (stall_math_sfpu)
        TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    for (uint32_t i = 0u; i < 64u; i += 8u) {
        tensix_instruction(TT_OP_MOVA2D(0u, i, 0u, 2u, dst_base + i));
    }
    TTI_CLEARDVALID(1u, 0u);
    if (wait_sfpu_after) {
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_sfpu_v_tail_os(uint32_t h_base, uint32_t ntoks,
                                                                         const float wt[4], float os) {
    for (uint32_t t = 0u; t < ntoks; ++t) {
        const uint32_t bits = q38_f32_to_u32(wt[t]);
        tensix_instruction(TT_OP_SFPLOADI(4u + t, 8u, bits >> 16));
        tensix_instruction(TT_OP_SFPLOADI(4u + t, 10u, bits & 0xFFFFu));
    }
    const bool do_scale = (os != 0.0f && os != 1.0f);
    if (do_scale)
        sfpu_load_f32_imm<3u>(os);
    for (uint32_t c = 0u; c < 8u; ++c) {
        const uint32_t off = c * 2u, ob = h_base + off;
        if (os == 0.0f) {
            TTI_SFPLOADI(0u, 0u, 0u);
        } else {
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, ob));
            if (do_scale)
                TTI_SFPMUL(0u, 3u, 9u, 0u, 0u);
        }
        for (uint32_t t = 0u; t < ntoks; ++t) {
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 192u + t * 16u + off));
            tensix_instruction(TT_OP_SFPMAD(1u, 4u + t, 0u, 0u, 0u));
        }
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, ob));
    }
}

// Hot -O2 zero-RAW 4-token interleaved K-dot from Dst[bank ? 320 : 192] + 6-head SHFLSHR1 pack into Dst[256..267]!
[[gnu::noinline, gnu::optimize("O2")]] static void bm_qsa_sfpu_kdot_reduce(uint32_t ntoks, uint32_t bk_idx, uint32_t bank = 0u) {
    const uint32_t rep = TT_OP_REPLAY(bank * 8u, 8u, 0u, 0u);
    for (uint32_t h = 0u; h < 6u; ++h) {
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        TTI_SFPLOADI(0u, 0u, 0u);
        TTI_SFPLOADI(1u, 0u, 0u);
        TTI_SFPLOADI(2u, 0u, 0u);
        TTI_SFPLOADI(3u, 0u, 0u);
        const uint32_t ld_q = TT_OP_SFPLOAD(5u, 3u, 0u, h * 16u);
        for (uint32_t c = 0u; c < 8u; ++c) {
            tensix_instruction(ld_q);
            tensix_instruction(rep);
            TTI_INCRWC(0u, 2u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        if (ntoks < 4u) {
            if (ntoks < 2u)
                TTI_SFPLOADI(1u, 0u, 0u);
            if (ntoks < 3u)
                TTI_SFPLOADI(2u, 0u, 0u);
            TTI_SFPLOADI(3u, 0u, 0u);
        }
        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
        TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
        TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
        sfpu_hreduce8_lreg0();
        TTI_SFPMULI(0x3D80u, 0u, 0u);
        const uint32_t dst_r = 256u + (h >> 1) * 4u + (h & 1u) * 2u;
        if (bk_idx == 0u) {
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dst_r));
        } else {
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, dst_r));
            TTI_SFPNOP;
            TTI_SFPSHFT2(0u, 0u, 2u, 4u);
            TTI_SFPSHFT2(0u, 1u, 1u, 4u);
            TTI_SFPADD(10u, 0u, 2u, 0u, 2u);
            TTI_SFPADD(10u, 1u, 0u, 1u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, dst_r));
        }
    }
}

// Batched N-block (1 <= nblk <= 8 -> up to 32 KV tokens!) 6-head BFP8/FP32 SFPU attention!
// Ping-pongs Dst[192..255] / Dst[320..383] -> overlaps BOTH UNPACR AND MOVA2D 100% behind SFPU!
[[gnu::noinline, gnu::optimize("O2")]] static void bm_qsa_sfpu_blks_6h(const uint32_t *k_addrs, const uint32_t *v_addrs, uint32_t nblk,
                                                  uint32_t red_l1, uint32_t ntoks, bool kv_is_bfp8, float mh[6],
                                                  float lh[6]) {
    if (kv_is_bfp8) {
        qsa_unpack_bfp8_start(k_addrs[0]);
        qsa_unpack_bfp8_commit(192u, true, false);
        qsa_unpack_bfp8_start((nblk > 1u) ? k_addrs[1] : v_addrs[0]);
        for (uint32_t bk = 0u; bk < nblk; ++bk) {
            const uint32_t cur_b = bk & 1u, nxt_b = cur_b ^ 1u;
            TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
            if (bk + 1u < nblk) {
                qsa_unpack_bfp8_commit(nxt_b ? 320u : 192u, bk > 0u, false);
                qsa_unpack_bfp8_start((bk + 2u < nblk) ? k_addrs[bk + 2u] : v_addrs[0]);
            }
            bm_qsa_sfpu_kdot_reduce(ntoks, bk, cur_b);
        }
        sfpu_pack_blocks_async(256u, 3u, red_l1);
        qsa_unpack_bfp8_commit(192u, true, false);
        if (nblk > 1u)
            qsa_unpack_bfp8_start(v_addrs[1]);
    } else {
        TTI_STALLWAIT(STALL_UNPACK, WAIT_SFPU);
        sfpu_unpack_f32_pipelined(k_addrs[0], ntoks * 4u, 192u, true);
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        bm_qsa_sfpu_kdot_reduce(ntoks, 0u, 0u);
        sfpu_pack_blocks_async(256u, 3u, red_l1);
        TTI_STALLWAIT(STALL_UNPACK, WAIT_SFPU);
        sfpu_unpack_f32_pipelined(v_addrs[0], ntoks * 4u, 192u, true);
    }
    wait_tensix(WAIT_PACK);
    FENCE();
    const auto *rf = (const float *)red_l1;
    float ref_m[6], o_sc[6];
    for (uint32_t h = 0u; h < 6u; ++h) {
        const float *rh = rf + (h >> 1) * 64u + (h & 1u);
        float mb = -1e30f;
        if (ntoks == 4u) {
            for (uint32_t bk = 0u; bk < nblk; ++bk) {
                const float *rc = rh + (nblk - 1u - bk) * 2u;
                const float v0 = rc[0], v1 = rc[16], v2 = rc[32], v3 = rc[48];
                const float m01 = (v0 > v1) ? v0 : v1, m23 = (v2 > v3) ? v2 : v3;
                const float m03 = (m01 > m23) ? m01 : m23;
                if (m03 > mb) mb = m03;
            }
        } else {
            for (uint32_t t = 0u; t < ntoks; ++t) {
                if (rh[t * 16u] > mb) mb = rh[t * 16u];
            }
        }
        if (lh[h] == 0.0f) {
            mh[h] = mb;
            ref_m[h] = mb;
            o_sc[h] = 0.0f;
        } else if (mb > mh[h]) {
            const float old_m = mh[h];
            mh[h] = mb;
            ref_m[h] = mb;
            o_sc[h] = q38_expf(old_m - mb);
        } else {
            ref_m[h] = mh[h];
            o_sc[h] = 1.0f;
        }
    }
    if (kv_is_bfp8) {
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    } else {
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    }
    for (uint32_t h = 0u; h < 6u; ++h) {
        const uint32_t dst_r = 256u + (h >> 1) * 4u + (h & 1u) * 2u;
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dst_r));
        sfpu_load_f32_imm<1u>(-ref_m[h]);
        TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
        sfpu_exp_neg_lreg0();
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dst_r));
    }
    sfpu_pack_blocks(256u, 3u, red_l1);
    FENCE();

    float wt[8][6][4];
    for (uint32_t h = 0u; h < 6u; ++h) {
        const float *rh = rf + (h >> 1) * 64u + (h & 1u);
        float sum_w = lh[h] * o_sc[h];
        if (ntoks == 4u) {
            for (uint32_t bk = 0u; bk < nblk; ++bk) {
                const float *rc = rh + (nblk - 1u - bk) * 2u;
                const float w0 = rc[0], w1 = rc[16], w2 = rc[32], w3 = rc[48];
                wt[bk][h][0] = w0;
                wt[bk][h][1] = w1;
                wt[bk][h][2] = w2;
                wt[bk][h][3] = w3;
                sum_w += (w0 + w1) + (w2 + w3);
            }
        } else {
            for (uint32_t t = 0u; t < ntoks; ++t) {
                const float w = rh[t * 16u];
                wt[0][h][t] = w;
                sum_w += w;
            }
        }
        lh[h] = sum_w;
    }
    for (uint32_t bk = 0u; bk < nblk; ++bk) {
        const uint32_t cur_b = bk & 1u, nxt_b = cur_b ^ 1u;
        if (kv_is_bfp8) {
            if (bk > 0u)
                TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
            if (bk + 1u < nblk) {
                qsa_unpack_bfp8_commit(nxt_b ? 320u : 192u, bk > 0u, false);
                if (bk + 2u < nblk)
                    qsa_unpack_bfp8_start(v_addrs[bk + 2u]);
            }
        }
        const uint32_t vrep = TT_OP_REPLAY(16u + cur_b * 8u, 8u, 0u, 0u);
        for (uint32_t h = 0u; h < 6u; ++h) {
            const uint32_t h_base = 96u + h * 16u;
            if (ntoks == 4u) {
                for (uint32_t t = 0u; t < 4u; ++t) {
                    const uint32_t bits = q38_f32_to_u32(wt[bk][h][t]);
                    tensix_instruction(TT_OP_SFPLOADI(4u + t, 8u, bits >> 16));
                    tensix_instruction(TT_OP_SFPLOADI(4u + t, 10u, bits & 0xFFFFu));
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                const uint32_t ld_o = TT_OP_SFPLOAD(0u, 3u, 0u, h_base);
                const uint32_t st_o = TT_OP_SFPSTORE(0u, 3u, 0u, h_base);
                const bool is_z = (bk == 0u && o_sc[h] == 0.0f);
                const bool is_s = (bk == 0u && !is_z && o_sc[h] != 1.0f);
                if (is_s)
                    sfpu_load_f32_imm<3u>(o_sc[h]);
                for (uint32_t c = 0u; c < 8u; ++c) {
                    if (is_z) {
                        TTI_SFPLOADI(0u, 0u, 0u);
                    } else {
                        tensix_instruction(ld_o);
                        if (is_s)
                            TTI_SFPMUL(0u, 3u, 9u, 0u, 0u);
                    }
                    tensix_instruction(vrep);
                    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                    tensix_instruction(st_o);
                    TTI_INCRWC(0u, 2u, 0u, 0u);
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            } else {
                bm_qsa_sfpu_v_tail_os(h_base, ntoks, wt[0][h], o_sc[h]);
            }
        }
    }
}

static inline void bm_qsa_sfpu_blk_6h(uint32_t k_addr, uint32_t v_addr, uint32_t red_l1, uint32_t ntoks,
                                      bool kv_is_bfp8, float mh[6], float lh[6]) {
    bm_qsa_sfpu_blks_6h(&k_addr, &v_addr, 1u, red_l1, ntoks, kv_is_bfp8, mh, lh);
}

} // namespace q38bm
