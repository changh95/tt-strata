// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Dedicated B=1 GDN Linear Attention kernel for `brisc_qwen38_decode.cpp`:
// - 100% L1-resident FP32 state (96 slices/layer x 36L -> 31 x 8 KB = 248 KB/helper on 112 helpers)
// - 100% L1-resident conv1d history (14 KB/helper on 112 helpers) -> ZERO DRAM state traffic!
// - HF repeat_interleave(3) (qkh = vh / 3), FP32 expm1 decay, FP32 Dst SFPU recurrence
// - 2 global PCIe P2P rounds: heads (3072 B/ch) + out_proj (40 blocks x 2 K-halves = 1280 B/ch)
#pragma once

#include "qwen38_dec_gr.h"

namespace q38dec {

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
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 144u + g * 4u));
    }
}

// Single-slice [16 V-cols x 128 K-dims] FP32 Dst recurrence step with fused in-Dst SFPU k/q L2-norm!
// Reads/writes state directly in-place at `state_l1` (8192 B, L1-resident!); k_bf16/q_bf16 unpacked straight to Dst!
[[gnu::noinline]] static float gdn_sfpu_step_slice(uint32_t state_l1, uint32_t k_bf16, uint32_t q_bf16, uint32_t red_l1,
                                                   float am1, float beta, const uint16_t *v_row, float *o_row) {
    sfpu_setup_f32(false);
    sfpu_unpack_f32(state_l1, 32u, 0u);
    // Unpack BF16 k[128] -> Dst[128..135] and q[128] -> Dst[136..143], L2-norm both in-place in Dst!
    sfpu_unpack_bf16_to_dst(k_bf16, 128u, 128u);
    sfpu_unpack_bf16_to_dst(q_bf16, 128u, 136u);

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
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dst_sc));
    };
    reduce_sq_4rows(128u, 144u);
    reduce_sq_4rows(136u, 148u);
    sfpu_pack_blocks(144u, 2u, red_l1);
    FENCE();
    const auto *red_f = (const float *)red_l1;
    const float ik = q38_rsqrtf(red_f[0] + kRmsEps);
    const float iq = q38_rsqrtf(red_f[64] + kRmsEps) * kInvSqrt128;

    // Scale k (Dst[128..135]) by ik in-place AND keep k in L4..L7; scale q (Dst[136..143]) by iq in-place!
    sfpu_load_f32_imm<2u>(iq);
    for (uint32_t off = 0u; off < 8u; off += 2u) {
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 136u + off));
        TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 136u + off));
    }
    sfpu_load_f32_imm<2u>(ik);
    TTI_SFPLOAD(4u, 3u, 0u, 128u);
    TTI_SFPLOAD(5u, 3u, 0u, 130u);
    TTI_SFPLOAD(6u, 3u, 0u, 132u);
    TTI_SFPLOAD(7u, 3u, 0u, 134u);
    TTI_SFPMUL(4u, 2u, 9u, 4u, 0u);
    TTI_SFPMUL(5u, 2u, 9u, 5u, 0u);
    TTI_SFPMUL(6u, 2u, 9u, 6u, 0u);
    TTI_SFPMUL(7u, 2u, 9u, 7u, 0u);
    TTI_SFPSTORE(4u, 3u, 0u, 128u);
    TTI_SFPSTORE(5u, 3u, 0u, 130u);
    TTI_SFPSTORE(6u, 3u, 0u, 132u);
    TTI_SFPSTORE(7u, 3u, 0u, 134u);

    // Pass 1 via TTI_REPLAY(8, 17) + INCRWC(+8): S = fma(am1, S, S), pred[v] = dot(k, S[v]) (L4..L7 = k)!
    g_mvmul_cfg.hifi2_dirty = true;
    sfpu_load_f32_imm<3u>(am1);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u); // rwc_d = 0
    TTI_REPLAY(8u, 17u, 0u, 1u);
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
    for (uint32_t v = 0u; v < 16u; ++v) {
        const uint32_t pb = 144u + (v >> 1) * 4u + (v & 1u) * 2u;
        TTI_REPLAY(8u, 17u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, pb - v * 8u));
        TTI_INCRWC(0u, 8u, 0u, 0u);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u); // restore rwc_d = 0
    // Restore Row1 fold REPLAY (slots 20..27) immediately!
    TTI_REPLAY(20u, 8u, 0u, 1u);
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 2u);
    TTI_SFPLOAD(2u, 3u, 0u, 8u);
    TTI_SFPLOAD(3u, 3u, 0u, 10u);
    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
    TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
    TTI_SFPSTORE(0u, 3u, 0u, 0u);
    TTI_SFPSTORE(1u, 3u, 0u, 2u);
    gdn_sfpu_reduce16_to_dst144();
    sfpu_pack_blocks(144u, 4u, red_l1);
    FENCE();

    float delta[16];
    for (uint32_t g = 0u; g < 4u; ++g) {
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t v = g * 4u + r;
            delta[v] = (q38_bf16_to_f32(v_row[v]) - red_f[g * 64u + r * 16u]) * beta;
        }
    }

    // Pass 2: S = fma(k, delta[v], S), o[v] = dot(q, S[v]).
    TTI_SFPLOAD(4u, 3u, 0u, 128u);
    TTI_SFPLOAD(5u, 3u, 0u, 130u);
    TTI_SFPLOAD(6u, 3u, 0u, 132u);
    TTI_SFPLOAD(7u, 3u, 0u, 134u);
    for (uint32_t v = 0u; v < 16u; ++v) {
        const uint32_t db = v * 8u;
        sfpu_load_f32_imm<3u>(delta[v]);
        TTI_SFPLOADI(0u, 0u, 0u);
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 0u));
        TTI_SFPMAD(4u, 3u, 1u, 1u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, db + 0u));
        TTI_SFPLOAD(2u, 3u, 0u, 136u);
        TTI_SFPMAD(2u, 1u, 0u, 0u, 0u);
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 2u));
        TTI_SFPMAD(5u, 3u, 1u, 1u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, db + 2u));
        TTI_SFPLOAD(2u, 3u, 0u, 138u);
        TTI_SFPMAD(2u, 1u, 0u, 0u, 0u);
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 4u));
        TTI_SFPMAD(6u, 3u, 1u, 1u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, db + 4u));
        TTI_SFPLOAD(2u, 3u, 0u, 140u);
        TTI_SFPMAD(2u, 1u, 0u, 0u, 0u);
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 6u));
        TTI_SFPMAD(7u, 3u, 1u, 1u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, db + 6u));
        TTI_SFPLOAD(2u, 3u, 0u, 142u);
        TTI_SFPMAD(2u, 1u, 0u, 0u, 0u);
        const uint32_t pb = 144u + (v >> 1) * 4u + (v & 1u) * 2u;
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, pb));
    }
    gdn_sfpu_reduce16_to_dst144();
    sfpu_pack_blocks(144u, 4u, red_l1);
    sfpu_pack_blocks(0u, 32u, state_l1);
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();

    float sq = 0.0f;
    for (uint32_t g = 0u; g < 4u; ++g) {
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t v = g * 4u + r;
            const float ov = red_f[g * 64u + r * 16u];
            o_row[v] = ov;
            sq += ov * ov;
        }
    }
    return sq;
}

static inline void gdn_reset_l1_state() {
    if (g_cfg.is_lead) {
        return;
    }
    auto *cp = (uint32_t *)TT_DEC_L1_GDN_CONV_ADDR;
    for (uint32_t i = 0u; i < 4096u; ++i) {
        cp[i] = 0u;
    }
    auto *sp = (uint32_t *)TT_DEC_L1_GDN_STATE_ADDR;
    for (uint32_t i = 0u; i < 31u * 2048u; ++i) {
        sp[i] = 0u;
    }
}

static inline void gdn_prefetch_first(const DecLayerDesc &ld) {
    if (!g_cfg.is_lead && g_cfg.helper_idx < ld.proj_strips) {
        constexpr uint32_t kSb = TT_Q38_DIM * 17u; // 43,520 B
        const uint32_t h = g_cfg.helper_idx;
        noc_read_async(g_cfg.dram_coord[h & 7u], ld.proj_dram_addr + (h >> 3) * kSb, TT_DEC_L1_W_PREFETCH_ADDR, kSb,
                       ID_PREFETCH);
    }
}

[[gnu::noinline]] static void run_gdn_step(const DecLayerDesc &ld, bool prefetched_proj, bool l1_conv_w = false,
                                           const DecGrDesc *next_gr = nullptr) {
    const uint32_t r_proj = ++g_round;
    const uint32_t r_heads = ++g_round;
    const uint32_t r_out = ++g_round;
    const uint32_t blocks = 160u / g_cfg.num_chips;
    const uint32_t out_tasks = blocks * 2u;
    const uint32_t out_half_k = (g_cfg.num_chips * TT_Q38_GDN_V_DIM) / 2u; // 3072 (4ch) or 768 (1ch)
    const uint32_t out_half_bytes = out_half_k * 17u;                      // 52,224 B (4ch) or 13,056 B (1ch)
    constexpr uint32_t kProjSb = TT_Q38_DIM * 17u;                         // 43,520 B
    constexpr uint32_t kParamOff = 0x2200u;                                // inside SUB_BUF after 8256 B proj

    if (g_cfg.is_lead) {
        if (g_cfg.core_idx == 0u) {
            noc_read_async(g_cfg.dram_coord[0], ld.param0_addr, TT_DEC_L1_SUB_BUF_ADDR + kParamOff, 384u, ID_SYNC);
            round_collect(ld.proj_strips, r_proj);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            FENCE();
            mcast_all_src_dst(TT_DEC_L1_ROUND_STAGE_ADDR, TT_DEC_L1_SUB_BUF_ADDR, ld.proj_strips * 32u);
            mcast_all_src_dst(TT_DEC_L1_SUB_BUF_ADDR + kParamOff, TT_DEC_L1_SUB_BUF_ADDR + kParamOff, 384u);
            round_release(r_proj);

            // Global Round 3: 12 gated V heads x 256 B = 3072 B/chip -> 12288 B at SUB_BUF!
            round_gather_equal(TT_Q38_GDN_V_HEADS, TT_DEC_L1_SUB_BUF_ADDR, TT_Q38_GDN_V_HEADS * 256u, r_heads);
            // Global Round 4: 40 out blocks x 32 B = 1280 B/chip -> 5120 B at X_ACT!
            round_gather_equal(blocks, TT_DEC_L1_X_ACT_ADDR, blocks * 32u, r_out);
            wait_round(r_out);
        } else {
            wait_round(r_out);
        }
        return;
    }

    const uint32_t h = g_cfg.helper_idx;
    const uint32_t nh = g_cfg.num_helpers;
    const uint32_t p_cnt = (ld.proj_strips > h) ? ((ld.proj_strips - 1u - h) / nh + 1u) : 0u;
    const uint32_t conv_cnt = (h < 160u) ? ((159u - h) / nh + 1u) : 0u;
    const bool use_l1_cw = l1_conv_w && (nh >= 112u);
    if (conv_cnt > 0u && !use_l1_cw) {
        for (uint32_t i = 0u; i < conv_cnt; ++i) {
            const uint32_t s = h + i * nh;
            noc_read_async(g_cfg.dram_coord[s & 7u], ld.gdn_conv_w_addr + (s >> 3) * 128u,
                           TT_DEC_L1_GDN_PARAMS_ADDR + i * 128u, 128u, ID_SYNC);
        }
    }

    // 1. Fused qkv(160)+z(96)+ab(2) = 258 BFP8-LoFi strips + inline L1-cached conv1d+SiLU overlapped with DRAM!
    if (p_cnt > 0u) {
        mvmul_setup_row1(TT_Q38_WFMT_BFP8, TT_Q38_DIM / 16u, TT_DEC_L1_X_ACT_ADDR, false);
        if (!prefetched_proj) {
            noc_read_async(g_cfg.dram_coord[h & 7u], ld.proj_dram_addr + (h >> 3) * kProjSb, TT_DEC_L1_W_STAGE_ADDR,
                           kProjSb, 0u);
        }
        if (p_cnt > 1u) {
            const uint32_t s1 = h + nh;
            noc_read_async(g_cfg.dram_coord[s1 & 7u], ld.proj_dram_addr + (s1 >> 3) * kProjSb,
                           TT_DEC_L1_W_STAGE_ADDR + TT_DEC_W_SLOT_STRIDE, kProjSb, 1u);
        }
        const uint32_t max_c = (159u / nh) + 1u;
        for (uint32_t i = 0u; i < p_cnt; ++i) {
            const uint32_t s = h + i * nh;
            const uint32_t slot = i & 1u;
            uint32_t stage = TT_DEC_L1_W_STAGE_ADDR + slot * TT_DEC_W_SLOT_STRIDE;
            if (i == 0u && prefetched_proj) {
                noc_wait_id(NOC0_BASE, ID_PREFETCH);
                stage = TT_DEC_L1_W_PREFETCH_ADDR;
            } else {
                noc_wait_id(NOC0_BASE, slot);
            }
            uint32_t nc = 0u, na = 0u, nb = 0u, nslot = slot;
            if (i + 2u < p_cnt) {
                const uint32_t ns = h + (i + 2u) * nh;
                nc = g_cfg.dram_coord[ns & 7u];
                na = ld.proj_dram_addr + (ns >> 3) * kProjSb;
                nb = kProjSb;
                if (i == 0u && prefetched_proj) {
                    nslot = 0u;
                }
            }
            const uint32_t out_l1 = TT_DEC_L1_SCRATCH_ADDR + i * 64u;
            if (i == 0u && prefetched_proj && nb != 0u) {
                mvmul_strip_row1<false>(stage, out_l1, TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP8);
                noc_read_async(nc, na, TT_DEC_L1_W_STAGE_ADDR, nb, 0u);
            } else {
                mvmul_strip_row1<false>(stage, out_l1, TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP8, nc, na, nb, nslot);
            }
            if (s < 160u) {
                if (!use_l1_cw && i == 0u) {
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                    FENCE();
                }
                const uint32_t cw_addr = use_l1_cw ? (TT_DEC_L1_GDN_PARAMS_ADDR + (ld.sub_idx * 2u + i) * 128u)
                                                   : (TT_DEC_L1_GDN_PARAMS_ADDR + i * 128u);
                const auto *cw = (const uint16_t *)cw_addr;
                auto *hist = (float *)(TT_DEC_L1_GDN_CONV_ADDR + (ld.sub_idx * max_c + i) * 192u);
                auto *qkv = (uint16_t *)out_l1;
                for (uint32_t l = 0u; l < 16u; ++l) {
                    const uint16_t *w = cw + l * 4u;
                    float *hp = hist + l * 3u;
                    const float s3 = q38_bf16_to_f32(qkv[l]);
                    const float acc = hp[0] * q38_bf16_to_f32(w[0]) + hp[1] * q38_bf16_to_f32(w[1]) +
                                      hp[2] * q38_bf16_to_f32(w[2]) + s3 * q38_bf16_to_f32(w[3]);
                    qkv[l] = q38_f32_to_bf16(q38_silu(acc));
                    hp[0] = hp[1];
                    hp[1] = hp[2];
                    hp[2] = s3;
                }
            }
            round_contribute(out_l1, TT_DEC_L1_ROUND_STAGE_ADDR + s * 32u, 32u, s, r_proj);
        }
    }
    wait_round(r_proj);

    // Overlap out_proj first half-strip prefetch with recurrence!
    bool prefetched_out = false;
    if (h < out_tasks) {
        noc_read_async(g_cfg.dram_coord[h & 7u], ld.out_dram_addr + (h >> 3) * out_half_bytes,
                       TT_DEC_L1_W_PREFETCH_ADDR, out_half_bytes, ID_PREFETCH);
        prefetched_out = true;
    }

    // 2. 96-slice L1-resident FP32 Dst recurrence (1 slice/helper on silicon, ~2.5 us!).
    const auto *qkv_all = (const uint16_t *)TT_DEC_L1_SUB_BUF_ADDR;
    const auto *ab_all = qkv_all + 256u * 16u;
    const auto *a_log = (const float *)(TT_DEC_L1_SUB_BUF_ADDR + kParamOff);
    const auto *dt_bias = (const float *)(TT_DEC_L1_SUB_BUF_ADDR + kParamOff + 48u);

    const uint32_t first_gs = ld.sub_idx * TT_Q38_GDN_SLICES;
    // Contiguous head buffers: head_o_base[vh][8][16 F32] (6144 B) + head_sq_base[vh*8+cb] (1536 B) -> ZERO copy!
    const uint32_t head_o_base = TT_DEC_L1_SCRATCH_ADDR + 0x4000u;
    const uint32_t head_sq_base = TT_DEC_L1_SCRATCH_ADDR + 0x6000u;
    for (uint32_t sl = 0u; sl < TT_Q38_GDN_SLICES; ++sl) {
        const uint32_t gs = first_gs + sl;
        if ((gs % nh) != h) {
            continue;
        }
        const uint32_t slot = gs / nh;
        const uint32_t vh = sl >> 3;
        const uint32_t cb = sl & 7u;
        const uint32_t qkh = vh / 3u; // HF repeat_interleave(3)
        const uint32_t q_bf16 = TT_DEC_L1_SUB_BUF_ADDR + qkh * 256u;
        const uint32_t k_bf16 = TT_DEC_L1_SUB_BUF_ADDR + (512u + qkh * 128u) * 2u;
        const float a_val = q38_bf16_to_f32(ab_all[vh]);
        const float b_val = q38_bf16_to_f32(ab_all[16u + vh]);
        const float log_decay = -q38_expf(a_log[vh]) * q38_softplus(a_val + dt_bias[vh]);
        const float am1 = q38_expm1f(log_decay);
        const float beta = q38_sigmoid(b_val);

        const bool use_l1 = (slot < 31u);
        const uint32_t st_l1 = use_l1 ? (TT_DEC_L1_GDN_STATE_ADDR + slot * 8192u) : (TT_DEC_L1_SCRATCH_ADDR + 0x8000u);
        if (!use_l1) {
            noc_read_sync(g_cfg.dram_coord[cb], ld.state_addr + vh * 8192u, st_l1, 8192u);
        }
        const uint16_t *v_row = qkv_all + 1024u + vh * 128u + cb * 16u;
        const uint32_t owner_h = (first_gs + vh * 8u) % nh;
        const uint32_t dst_o = head_o_base + vh * 512u + cb * 64u;
        const uint32_t dst_sq = head_sq_base + (vh * 8u + cb) * 16u;
        const uint32_t pkt_out = (owner_h == h) ? dst_o : (TT_DEC_L1_SCRATCH_ADDR + 0x2000u + (sl / nh) * 80u);
        auto *pkt_f = (float *)pkt_out;
        const float sq = gdn_sfpu_step_slice(st_l1, k_bf16, q_bf16, TT_DEC_L1_SCRATCH_ADDR + 0x1800u, am1, beta, v_row,
                                             pkt_f);
        if (!use_l1) {
            noc_write_sync(g_cfg.dram_coord[cb], ld.state_addr + vh * 8192u, st_l1, 8192u);
        }
        if (owner_h == h) {
            *(float *)dst_sq = sq;
        } else {
            pkt_f[16] = sq;
            FENCE_L1();
            const uint32_t noc = (g_cfg.is_silicon && (cb & 1u)) ? NOC1_BASE : NOC0_BASE;
            noc_write_async_on(noc, g_cfg.helper_coords[owner_h], dst_o, pkt_out, 64u, 0u);
            post_sequenced_on(noc, g_cfg.helper_coords[owner_h], dst_sq, pkt_out + 64u, 4u,
                              TT_DEC_L1_HANDOFF_ADDR + (vh * 8u + cb) * 16u, r_heads);
        }
    }

    // Head owners (cb == 0) merge 8 slices directly in-place (ZERO 128-float L1 copy!) -> SFPU norm * sigmoid(z)!
    for (uint32_t vh = 0u; vh < TT_Q38_GDN_V_HEADS; ++vh) {
        if (((first_gs + vh * 8u) % nh) != h) {
            continue;
        }
        float tot_sq = 0.0f;
        for (uint32_t cb = 0u; cb < 8u; ++cb) {
            if (((first_gs + vh * 8u + cb) % nh) != h) {
                wait_exact(TT_DEC_L1_HANDOFF_ADDR + (vh * 8u + cb) * 16u, r_heads);
            }
            tot_sq += *(const float *)(head_sq_base + (vh * 8u + cb) * 16u);
        }
        const float ir = q38_rsqrtf(tot_sq * (1.0f / 128.0f) + kRmsEps);
        const uint32_t out256 = TT_DEC_L1_SCRATCH_ADDR + 0x3000u + vh * 256u;
        sfpu_gdn_norm_gate_128(head_o_base + vh * 512u, TT_DEC_L1_SUB_BUF_ADDR + kParamOff + 96u,
                               TT_DEC_L1_SUB_BUF_ADDR + 160u * 32u + vh * 256u, ir, out256);
        round_contribute(out256, TT_DEC_L1_ROUND_STAGE_ADDR + vh * 256u, 256u, vh, r_heads);
    }
    wait_round(r_heads);

    // 3. out_proj: 40 blocks/chip x 2 K-halves (K=3072 BFP8-LoFi on 4 chips -> 80 tasks, zero-copy half==0)!
    const uint32_t half_parts = TT_DEC_L1_SCRATCH_ADDR + 0x4000u;
    for (uint32_t t = h; t < out_tasks; t += nh) {
        const uint32_t blk = t >> 1;
        const uint32_t half = t & 1u;
        uint32_t stage = TT_DEC_L1_W_STAGE_ADDR;
        if (t == h && prefetched_out) {
            noc_wait_id(NOC0_BASE, ID_PREFETCH);
            stage = TT_DEC_L1_W_PREFETCH_ADDR;
        } else {
            noc_read_async(g_cfg.dram_coord[t & 7u], ld.out_dram_addr + (t >> 3) * out_half_bytes, stage,
                           out_half_bytes, 0u);
            noc_wait_id(NOC0_BASE, 0u);
        }
        mvmul_setup_row1(TT_Q38_WFMT_BFP8, out_half_k / 16u, TT_DEC_L1_SUB_BUF_ADDR + half * out_half_k * 2u, true);
        const uint32_t owner_h = (blk * 2u) % nh;
        const uint32_t dst_p = half_parts + (blk * 2u + half) * 64u;
        const bool use_2seg = (ld.out_is_2seg != 0u && g_cfg.num_chips == 4u);
        if (owner_h == h) {
            mvmul_strip_row1<false>(stage, dst_p, out_half_k / 16u, TT_Q38_WFMT_BFP8, 0u, 0u, 0u, 0u, use_2seg);
        } else {
            const uint32_t out_tmp = TT_DEC_L1_SCRATCH_ADDR + (t / nh) * 64u;
            mvmul_strip_row1<false>(stage, out_tmp, out_half_k / 16u, TT_Q38_WFMT_BFP8, 0u, 0u, 0u, 0u, use_2seg);
            post_sequenced(g_cfg.helper_coords[owner_h], dst_p, out_tmp, 64u,
                           TT_DEC_L1_HANDOFF_ADDR + (blk % 120u) * 16u, r_out);
        }
    }
    for (uint32_t blk = 0u; blk < blocks; ++blk) {
        if (((blk * 2u) % nh) != h) {
            continue;
        }
        if (((blk * 2u + 1u) % nh) != h) {
            wait_exact(TT_DEC_L1_HANDOFF_ADDR + (blk % 120u) * 16u, r_out);
        }
        const auto *p0 = (const float *)(half_parts + (blk * 2u) * 64u);
        const auto *p1 = (const float *)(half_parts + (blk * 2u + 1u) * 64u);
        const uint32_t out32 = TT_DEC_L1_SCRATCH_ADDR + 0x1000u + (blk / nh) * 64u;
        auto *op = (uint16_t *)out32;
        for (uint32_t i = 0u; i < 16u; i += 4u) {
            const float a0 = p0[i + 0u], a1 = p0[i + 1u], a2 = p0[i + 2u], a3 = p0[i + 3u];
            const float b0 = p1[i + 0u], b1 = p1[i + 1u], b2 = p1[i + 2u], b3 = p1[i + 3u];
            op[i + 0u] = q38_f32_to_bf16(a0 + b0);
            op[i + 1u] = q38_f32_to_bf16(a1 + b1);
            op[i + 2u] = q38_f32_to_bf16(a2 + b2);
            op[i + 3u] = q38_f32_to_bf16(a3 + b3);
        }
        round_contribute(out32, TT_DEC_L1_ROUND_STAGE_ADDR + blk * 32u, 32u, blk, r_out);
    }
    if (next_gr) {
        gr_prefetch_down(*next_gr);
    }
    wait_round(r_out);
}

} // namespace q38dec
