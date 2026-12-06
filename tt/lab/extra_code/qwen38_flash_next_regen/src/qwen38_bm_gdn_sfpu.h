// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Multi-token single-unpack FP32 Dst GDN recurrence + SFPU 128-dim gated norm for `brisc_qwen38_batch_mtp.cpp`.
// Unpacks each 8 KB GDN state slice ONCE into Dst[0..127], executes all R_u (1..5) consecutive tokens in-place
// with TTI_REPLAY(8,17)+INCRWC(+8), saves async DRAM checkpoints for MTP rollback, and packs state ONCE!
#pragma once

#include "qwen38_bm_gr.h"

namespace q38bm {

static inline void gdn_sfpu_reduce16_to_dst144() {
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint32_t base = 144u + g * 8u;
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, base + 0u));
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, base + 2u));
        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, base + 4u));
        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, base + 6u));
        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
        TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
        TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
        sfpu_hreduce8_lreg0();
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 144u + g * 2u));
    }
}

static inline void gdn_record_pass1_slots() {
    // Slots 0..16 (17 insns): Pass 1 (S = fma(am1, S, S), pred = dot(k, S))!
    TTI_REPLAY(0u, 17u, 0u, 1u);
    TTI_SFPLOADI(0u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 0u);
    TTI_SFPMAD(3u, 1u, 1u, 1u, 0u);
    TTI_SFPSTORE(1u, 3u, 0u, 0u);
    TTI_SFPMAD(4u, 1u, 0u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 2u);
    TTI_SFPMAD(3u, 1u, 1u, 1u, 0u);
    TTI_SFPSTORE(1u, 3u, 0u, 2u);
    TTI_SFPMAD(5u, 1u, 0u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 4u);
    TTI_SFPMAD(3u, 1u, 1u, 1u, 0u);
    TTI_SFPSTORE(1u, 3u, 0u, 4u);
    TTI_SFPMAD(6u, 1u, 0u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 6u);
    TTI_SFPMAD(3u, 1u, 1u, 1u, 0u);
    TTI_SFPSTORE(1u, 3u, 0u, 6u);
    TTI_SFPMAD(7u, 1u, 0u, 0u, 0u);
}

static inline void gdn_record_pass1_replay() {
    g_mvmul_cfg.replay_dirty = true;
    gdn_record_pass1_slots();
    // Slots 17..28 (12 insns): Pass 2A (S = fma(k, delta[v], S))!
    TTI_REPLAY(17u, 12u, 0u, 1u);
    TTI_SFPLOAD(1u, 3u, 0u, 0u);
    TTI_SFPMAD(4u, 3u, 1u, 1u, 0u);
    TTI_SFPSTORE(1u, 3u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 2u);
    TTI_SFPMAD(5u, 3u, 1u, 1u, 0u);
    TTI_SFPSTORE(1u, 3u, 0u, 2u);
    TTI_SFPLOAD(1u, 3u, 0u, 4u);
    TTI_SFPMAD(6u, 3u, 1u, 1u, 0u);
    TTI_SFPSTORE(1u, 3u, 0u, 4u);
    TTI_SFPLOAD(1u, 3u, 0u, 6u);
    TTI_SFPMAD(7u, 3u, 1u, 1u, 0u);
    TTI_SFPSTORE(1u, 3u, 0u, 6u);
}

// Pre-normalize one (row, qkh) pair: unpacks contiguous [k[128], q[128]] BF16 -> L2-norm + q*1/sqrt(128) in FP32
// -> packs 1024 B [k_norm[128 F32], q_norm[128 F32]] into `out_kq_f32`! Assumes sfpu_setup_f32(false) already active.
[[gnu::noinline, gnu::optimize("Os")]] static void gdn_sfpu_prenorm_kq(uint32_t kq_bf16, uint32_t red_l1,
                                                                       uint32_t out_kq_f32) {
    sfpu_unpack_bf16_to_dst(kq_bf16, 256u, 128u);
    auto reduce_sq_4rows = [&](uint32_t base_r, uint32_t dst_sc) {
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, base_r + 0u));
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, base_r + 2u));
        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, base_r + 4u));
        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, base_r + 6u));
        TTI_SFPMUL(0u, 0u, 9u, 0u, 0u);
        TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
        TTI_SFPMAD(2u, 2u, 0u, 0u, 0u);
        TTI_SFPMAD(3u, 3u, 0u, 0u, 0u);
        TTI_SFPMOV(0u, 0u, 1u, 2u);
        TTI_SFPMOV(0u, 0u, 2u, 2u);
        TTI_SFPMOV(0u, 0u, 3u, 2u);
        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
        TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
        TTI_SFPADD(10u, 2u, 0u, 0u, 0u);
        TTI_SFPADD(10u, 3u, 0u, 0u, 0u);
        sfpu_hreduce8_lreg0();
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dst_sc));
    };
    reduce_sq_4rows(128u, 144u);
    reduce_sq_4rows(136u, 148u);
    sfpu_pack_blocks(144u, 2u, red_l1);
    FENCE();
    const auto *red_f = (const float *)red_l1;
    const float ik = q38_rsqrtf(red_f[0] + kRmsEps);
    const float iq = q38_rsqrtf(red_f[64] + kRmsEps) * kInvSqrt128;
    sfpu_load_f32_imm<2u>(ik);
    for (uint32_t off = 0u; off < 8u; off += 2u) {
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 128u + off));
        TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 128u + off));
    }
    sfpu_load_f32_imm<2u>(iq);
    for (uint32_t off = 0u; off < 8u; off += 2u) {
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 136u + off));
        TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 136u + off));
    }
    sfpu_pack_blocks(128u, 4u, out_kq_f32);
    FENCE();
}

struct GdnReplayPkt {
    float k_norm[4][128]; // 2048 B
    uint16_t v[4][16];    // 128 B
    float am1[4];         // 16 B
    float beta[4];        // 16 B
};
static_assert(sizeof(GdnReplayPkt) == 2208u);

// Zero-copy GDN rollback replay for B==1 L1-resident slices: replays `n_toks` (1..4) tokens of Pass 1 + Pass 2A
// on `state_l1` (restored from S_before) bit-for-bit identically without Pass 2B!
[[gnu::noinline, gnu::optimize("Os")]] static void
gdn_sfpu_replay_slice(uint32_t state_l1, uint32_t pkt_l1, uint32_t n_toks, uint32_t red_l1, bool setup_sfpu) {
    if (setup_sfpu) {
        sfpu_setup_f32(false);
    }
    sfpu_unpack_f32(state_l1, 32u, 0u);
    wait_tensix(WAIT_UNPACK0);
    const auto &rp = *(const GdnReplayPkt *)pkt_l1;
    const auto *red_f = (const float *)red_l1;
    for (uint32_t t = 0u; t < n_toks; ++t) {
        if (t > 0u)
            TTI_STALLWAIT(STALL_UNPACK, WAIT_SFPU);
        sfpu_unpack_f32_pipelined(pkt_l1 + t * 512u, 2u, 128u, true);
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        TTI_SFPLOAD(4u, 3u, 0u, 128u);
        TTI_SFPLOAD(5u, 3u, 0u, 130u);
        TTI_SFPLOAD(6u, 3u, 0u, 132u);
        TTI_SFPLOAD(7u, 3u, 0u, 134u);
        sfpu_load_f32_imm<3u>(rp.am1[t]);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        for (uint32_t v = 0u; v < 16u; ++v) {
            const uint32_t pb = 144u + (v >> 1) * 4u + (v & 1u) * 2u;
            TTI_REPLAY(0u, 17u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, pb - v * 8u));
            TTI_INCRWC(0u, 8u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        gdn_sfpu_reduce16_to_dst144();
        sfpu_pack_blocks(144u, 2u, red_l1);
        FENCE();
        const uint16_t *vr = rp.v[t];
        const float bt = rp.beta[t];
        float delta[16];
        for (uint32_t g = 0u; g < 4u; ++g) {
            const float *rg = red_f + (g >> 1) * 64u + (g & 1u);
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint32_t v = g * 4u + r;
                delta[v] = (q38_bf16_to_f32(vr[v]) - rg[r * 16u]) * bt;
            }
        }
        for (uint32_t v = 0u; v < 16u; ++v) {
            sfpu_load_f32_imm<3u>(delta[v]);
            TTI_REPLAY(17u, 12u, 0u, 0u);
            TTI_INCRWC(0u, 8u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    }
    sfpu_pack_blocks(0u, 32u, state_l1);
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

// Execute `R_u` (1..5) consecutive tokens on ONE GDN slice (`state_l1` = 8 KB FP32), unpacking state ONCE!
// Direct Pass 2B keeps Pass 1 (0..16) + Pass 2A (17..28) permanently resident in REPLAY (0 re-recording!),
// and overlaps `kq[t+1]` FP32 unpack with `red_l1` PACR + CPU `o_all/sq_all` extraction!
[[gnu::noinline]] static void gdn_sfpu_step_slice_multi(uint32_t state_l1, const uint32_t *kq_f32_addrs,
                                                        const uint16_t *v_all, const float *am1, const float *beta,
                                                        uint32_t r_u, uint32_t red_l1, uint32_t ckpt_l1,
                                                        uint32_t ckpt_dram_coord, uint32_t ckpt_dram_base,
                                                        uint32_t ckpt_slot_stride, float *o_all, float *sq_all,
                                                        uint32_t &ck_step, bool setup_sfpu = true,
                                                        bool async_pack = false, bool wait_wr8_before_pack = false) {
    if (setup_sfpu) {
        sfpu_setup_f32(false);
    } else if (async_pack) {
        wait_tensix(WAIT_PACK);
    }
    const uint32_t ck_noc = g_cfg.is_silicon ? NOC1_BASE : NOC0_BASE;
    sfpu_unpack_f32(state_l1, 32u, 0u); // Unpack 8 KB state ONCE into Dst[0..127]!
    sfpu_unpack_f32_pipelined(kq_f32_addrs[0], 4u, 128u, true);
    auto *red_f = (const float *)red_l1;

    const bool replay_p2b = (r_u > 1u);
    for (uint32_t t = 0u; t < r_u; ++t) {
        if (replay_p2b && (!setup_sfpu || t > 0u)) {
            gdn_record_pass1_slots();
        }
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        TTI_SFPLOAD(4u, 3u, 0u, 128u);
        TTI_SFPLOAD(5u, 3u, 0u, 130u);
        TTI_SFPLOAD(6u, 3u, 0u, 132u);
        TTI_SFPLOAD(7u, 3u, 0u, 134u);

        // Pass 1 via TTI_REPLAY(0,17) + INCRWC(+8): S = fma(am1[t], S, S), pred[v] = dot(k, S[v])!
        sfpu_load_f32_imm<3u>(am1[t]);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        for (uint32_t v = 0u; v < 16u; ++v) {
            const uint32_t pb = 144u + (v >> 1) * 4u + (v & 1u) * 2u;
            TTI_REPLAY(0u, 17u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, pb - v * 8u));
            TTI_INCRWC(0u, 8u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        gdn_sfpu_reduce16_to_dst144();
        sfpu_pack_blocks(144u, 2u, red_l1);
        FENCE();

        const uint16_t *vr = v_all + t * 16u;
        float delta[16];
        for (uint32_t g = 0u; g < 4u; ++g) {
            const float *rg = red_f + (g >> 1) * 64u + (g & 1u);
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint32_t v = g * 4u + r;
                delta[v] = (q38_bf16_to_f32(vr[v]) - rg[r * 16u]) * beta[t];
            }
        }

        // Pass 2A via TTI_REPLAY(17,12) + INCRWC(+8): S = fma(k, delta[v], S)!
        for (uint32_t v = 0u; v < 16u; ++v) {
            sfpu_load_f32_imm<3u>(delta[v]);
            TTI_REPLAY(17u, 12u, 0u, 0u);
            TTI_INCRWC(0u, 8u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);

        // Pass 2B: o[v] = dot(q, S[v]) — TTI_REPLAY(0,9) on r_u>1 (proven faster on silicon!), direct on r_u==1!
        TTI_SFPLOAD(4u, 3u, 0u, 136u);
        TTI_SFPLOAD(5u, 3u, 0u, 138u);
        TTI_SFPLOAD(6u, 3u, 0u, 140u);
        TTI_SFPLOAD(7u, 3u, 0u, 142u);
        if (replay_p2b) {
            TTI_REPLAY(0u, 9u, 0u, 1u);
            TTI_SFPLOADI(0u, 0u, 0u);
            TTI_SFPLOAD(1u, 3u, 0u, 0u);
            TTI_SFPMAD(4u, 1u, 0u, 0u, 0u);
            TTI_SFPLOAD(1u, 3u, 0u, 2u);
            TTI_SFPMAD(5u, 1u, 0u, 0u, 0u);
            TTI_SFPLOAD(1u, 3u, 0u, 4u);
            TTI_SFPMAD(6u, 1u, 0u, 0u, 0u);
            TTI_SFPLOAD(1u, 3u, 0u, 6u);
            TTI_SFPMAD(7u, 1u, 0u, 0u, 0u);
            for (uint32_t v = 0u; v < 16u; ++v) {
                const uint32_t pb = 144u + (v >> 1) * 4u + (v & 1u) * 2u;
                TTI_REPLAY(0u, 9u, 0u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, pb - v * 8u));
                TTI_INCRWC(0u, 8u, 0u, 0u);
            }
        } else {
            for (uint32_t v = 0u; v < 16u; ++v) {
                const uint32_t db = v * 8u;
                TTI_SFPLOADI(0u, 0u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 0u));
                TTI_SFPMAD(4u, 1u, 0u, 0u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 2u));
                TTI_SFPMAD(5u, 1u, 0u, 0u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 4u));
                TTI_SFPMAD(6u, 1u, 0u, 0u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 6u));
                TTI_SFPMAD(7u, 1u, 0u, 0u, 0u);
                const uint32_t pb = 144u + (v >> 1) * 4u + (v & 1u) * 2u;
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, pb));
            }
        }
        gdn_sfpu_reduce16_to_dst144();
        sfpu_pack_blocks_async(144u, 2u, red_l1);
        if (t + 1u < r_u) {
            // Overlap next token's kq[t+1] FP32 unpack into Dst[128..143] with red_l1 PACR + CPU extraction!
            TTI_STALLWAIT(STALL_UNPACK, WAIT_SFPU);
            sfpu_unpack_f32_pipelined(kq_f32_addrs[t + 1u], 4u, 128u, true);
        }
        wait_tensix(WAIT_PACK);
        FENCE();
        const bool do_ck = (ckpt_dram_base != 0u && t + 1u < r_u && t < 4u);
        const uint32_t n_slots = g_cfg.is_silicon ? 4u : 2u;
        const uint32_t cs = ck_step & (n_slots - 1u);
        if (do_ck) {
            if (ck_step >= n_slots) {
                noc_wait_id(ck_noc, 8u + cs);
            }
            sfpu_pack_blocks_async(0u, 32u, ckpt_l1 + cs * 8192u);
        }
        float sq = 0.0f;
        float *ot = o_all + t * 16u;
        for (uint32_t g = 0u; g < 4u; ++g) {
            const float *rg = red_f + (g >> 1) * 64u + (g & 1u);
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint32_t v = g * 4u + r;
                const float ov = rg[r * 16u];
                ot[v] = ov;
                sq += ov * ov;
            }
        }
        sq_all[t] = sq;

        if (do_ck) {
            wait_tensix(WAIT_PACK);
            FENCE();
            noc_write_async_on(ck_noc, ckpt_dram_coord, ckpt_dram_base + t * ckpt_slot_stride, ckpt_l1 + cs * 8192u,
                               8192u, 8u + cs);
            ++ck_step;
        }
    }
    if (wait_wr8_before_pack) {
        noc_wait_wr_sent(ck_noc, 8u);
    }
    if (async_pack) {
        sfpu_pack_blocks_async(0u, 32u, state_l1);
    } else {
        sfpu_pack_blocks(0u, 32u, state_l1); // Pack final state ONCE!
        TTI_SETADC(1u, 0u, 2u, 0u);
        FENCE();
    }
}

// Batched multi-token SFPU 128-dim GDN head norm + sigmoid gate:
// Processes ALL R_u (1..5) tokens in ONE FP32 unpack, ONE BF16 z unpack (optional if pre-unpacked), and ONE PACR!
// Expects norm_w already unpacked into Dst[80..87] (hoisted ONCE across all owned heads!).
[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_gdn_norm_gate_multi(uint32_t o_f32, uint32_t z_bf16,
                                                                            const float *inv_rms, uint32_t r_u,
                                                                            uint32_t out_bf16, bool z_pre_unpacked) {
    sfpu_restore_unpack_f32();
    sfpu_unpack_f32(o_f32, r_u * 2u, 0u);
    if (!z_pre_unpacked) {
        sfpu_unpack_bf16_to_dst(z_bf16, r_u * 128u, 40u);
    } else {
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    }
    for (uint32_t t = 0u; t < r_u; ++t) {
        const uint32_t ob = t * 8u;
        const uint32_t zb = 40u + t * 8u;
        const float ir = inv_rms[t];
        for (uint32_t b = 0u; b < 2u; ++b) {
            for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                const uint32_t r = b * 4u + eo;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, zb + r));
                sfpu_sigmoid_lreg0();
                sfpu_load_f32_imm<1u>(ir);
                TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 80u + r));
                TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, ob + r));
                TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, ob + r));
            }
        }
    }
    sfpu_pack_blocks(0u, r_u * 2u, out_bf16);
}

} // namespace q38bm
