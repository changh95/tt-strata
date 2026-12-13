// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Batched Union-Expert MoE (`run_moe_step`, R = 1..32) for Track 2 `brisc_qwen38_batch_mtp.cpp`:
// - Batched 33-strip router + 1-row-per-helper Top-10 overlapped with shared gate_up
// - O(10*R) LUT Unique-Expert Union (`BmMoeUnion`) -> 1-pass unique-expert gate_up reading DRAM ONCE
// - Direct CSR SwiGLU -> 1-shot ERISC1 AG -> 1-pass unique-expert down_proj + shared down_proj!
#pragma once

#include "qwen38_bm_moe_rtr.h"

namespace q38bm {

#if TT_BM_ENABLE_HOST_PULL
[[gnu::noinline, gnu::optimize("Os")]] static uint64_t bm_host_exp_base(const BmLayerDesc &ld, uint32_t enc_e) {
    const auto &gd = *(const BmGlobalDesc *)(TT_BM_L1_LAYERS_ADDR + kBmGlobalOff);
    const uint64_t arena = (uint64_t(gd.host_arena_hi) << 32) | gd.host_arena_lo;
    if (arena == 0u || ld.host_layer_off64 == 0xFFFFFFFFu) {
        return 0ull;
    }
    return arena + (uint64_t(ld.host_layer_off64) << 6) + uint64_t(q38_slot_index(enc_e)) * gd.host_exp_stride;
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_moe_read_dn_miss(const BmLayerDesc &ld, uint32_t enc_e,
                                                                       uint32_t ch, uint32_t b_ch, uint32_t blk_per_ch,
                                                                       uint32_t dn_sb, uint32_t dst_l1, uint32_t id) {
    const uint64_t eb = bm_host_exp_base(ld, enc_e);
    if (eb != 0ull) {
        noc_read_pcie_async(eb + 460800u + uint64_t(ch * blk_per_ch + b_ch) * dn_sb, dst_l1, dn_sb, id);
    }
}
#endif

// Deduplicated gate_up pair / half-K reader (Q-L B2): pulls from host arena on miss when TT_BM_ENABLE_HOST_PULL == 1,
// and saves ~80 B in TT_BM_WITH_TEST_OPS builds by collapsing 9 inline call sites.
[[gnu::noinline, gnu::optimize("Os")]] static void bm_moe_read_gu(const BmLayerDesc &ld, uint32_t enc_e, uint32_t ch,
                                                                  bool is_half, uint32_t dst_l1, uint32_t id) {
    constexpr uint32_t kGuSb = TT_Q38_DIM * 9u;
    constexpr uint32_t kGuHalfSb = kGuSb / 2u;
    constexpr uint32_t kPairBytes = 2u * kGuSb;
    const uint32_t len = is_half ? kGuHalfSb : kPairBytes;
#if TT_BM_ENABLE_HOST_PULL
    if (__builtin_expect(q38_slot_is_miss(enc_e), 0)) {
        const uint64_t eb = bm_host_exp_base(ld, enc_e);
        if (eb != 0ull) {
            const uint64_t off = is_half ? (368640u + uint64_t(ch) * kGuHalfSb) : (uint64_t(ch) * kPairBytes);
            noc_read_pcie_async(eb + off, dst_l1, len, id);
        }
        return;
    }
#endif
    const uint32_t base = is_half ? ld.moe_gu_half_addr : ld.moe_gu_dram_addr;
    noc_read_async_on(NOC0_BASE, g_cfg.dram_coord[ch], base + enc_e * len, dst_l1, len, id);
}

// Fused in-Dst Gate+Up BFP4-LoFi MVMUL + SwiGLU (`SiLU(gate) * up -> BF16`)!
// Unified row1/row8 (-650 B code dedup, 0 speed loss!) with pipelined WRCFG!
[[gnu::noinline]] static void mvmul_pair_swiglu_bf16(uint32_t stg_g, uint32_t stg_u, uint32_t x_addr, uint32_t out_bf16,
                                                     uint32_t k_tiles, uint32_t ar, bool row1) {
    if (g_mvmul_cfg.x_addr != x_addr) {
        set_base_pipelined(L1Base::Unpack1, x_addr);
        g_mvmul_cfg.x_addr = x_addr;
    }
    set_base_pipelined(L1Base::Pack, out_bf16);

    auto run_mvmul_dst0 = [&](uint32_t stage_addr, bool wait_sfpu_before) {
        if (wait_sfpu_before) {
            TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        }
        TTI_ZEROACC(1u, 0u, 0u, 0u, 0u);
        TTI_ZEROACC(1u, 0u, 0u, 0u, 1u);
        TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 10u);
        for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
            const uint32_t rem = k_tiles - first_t;
            const uint32_t ct = (rem < 128u) ? rem : 128u;
            if (first_t > 0u || wait_sfpu_before) {
                TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
            }
            set_cfg_pipelined(65u, (ct << 16) | 16u);
            set_base_pipelined(L1Base::Unpack0, stage_addr + first_t * 144u);
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
            TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            if (row1) {
                for (uint32_t k = 4u; k < ct; k += 4u)
                    TTI_REPLAY(0u, 7u, 0u, 0u);
                TTI_REPLAY(3u, 4u, 0u, 0u);
            } else {
                for (uint32_t k = 4u; k < ct; k += 4u)
                    TTI_REPLAY(8u, 7u, 0u, 0u);
                TTI_REPLAY(11u, 4u, 0u, 0u);
            }
        }
    };

    const uint32_t n_eo = (row1 || ar <= 4u) ? 2u : 4u;
    run_mvmul_dst0(stg_g, false);
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    for (uint32_t i = 0u; i < n_eo; ++i) {
        const uint32_t dr = (i >> 1) * 4u + (i & 1u) * 2u;
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dr));
        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 8u + dr));
        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
        sfpu_silu_lreg0();
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 16u + dr));
    }
    run_mvmul_dst0(stg_u, true);
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    for (uint32_t i = 0u; i < n_eo; ++i) {
        const uint32_t dr = (i >> 1) * 4u + (i & 1u) * 2u;
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dr));
        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 8u + dr));
        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 16u + dr));
        TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dr));
    }
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    if (row1) {
        TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
    } else {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
    }
    wait_tensix(WAIT_PACK);
}

// Fused SFPU 2-part gate + 2-part up sum + SwiGLU -> BF16 for 8-channel perfect-balance s=8,9 half-K strips!
[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_moe_sum2_swiglu_bf16(uint32_t g0_l1, uint32_t g1_l1,
                                                                             uint32_t u0_l1, uint32_t u1_l1,
                                                                             uint32_t out_bf16, uint32_t ar, bool row1,
                                                                             bool do_setup = true) {
    if (do_setup)
        sfpu_setup_f32(true);
    const uint32_t nb = (row1 || ar <= 4u) ? 1u : 2u;
    sfpu_unpack_f32_pipelined(g0_l1, nb, 0u, !do_setup);
    sfpu_unpack_f32_pipelined(g1_l1, nb, 8u, true);
    sfpu_unpack_f32_pipelined(u0_l1, nb, 16u, true);
    sfpu_unpack_f32_pipelined(u1_l1, nb, 24u, true);
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    const uint32_t n_eo = nb * 2u;
    for (uint32_t i = 0u; i < n_eo; ++i) {
        const uint32_t dr = (i >> 1) * 4u + (i & 1u) * 2u;
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dr));
        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 8u + dr));
        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
        TTI_SFPNOP;
        sfpu_silu_lreg0();
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 16u + dr));
        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 24u + dr));
        TTI_SFPADD(10u, 1u, 2u, 1u, 0u);
        TTI_SFPNOP;
        TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
        TTI_SFPNOP;
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dr));
    }
    if (row1) {
        set_base_pipelined(L1Base::Pack, out_bf16);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADC(4u, 0u, 1u, 0u);
        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
        TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
        wait_tensix(WAIT_PACK);
    } else {
        sfpu_pack_blocks(0u, nb, out_bf16);
    }
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void
moe_helper_gate_up_fallback(const BmLayerDesc &ld, const BmMoeUnion &uni, uint32_t rows, uint32_t ng, bool row1,
                            uint32_t out_gstride, uint32_t root_swi_base, uint32_t sw_noc, uint32_t sw_ring,
                            uint32_t &sw_slot) {
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers, nu = uni.n_unique;
    constexpr uint32_t kGuSb = TT_Q38_DIM * 9u;
    for (uint32_t u = 0u; u < nu; ++u) {
        const uint32_t e = uni.exp_id[u];
        const uint32_t ro0 = uni.row_off[u], ro1 = uni.row_off[u + 1u];
        const uint8_t gmask = uni.exp_gmask[u];
        for (uint32_t s = 0u; s < 10u; ++s) {
            if (((u * 10u + s) % nh) != h)
                continue;
            const uint32_t stg = TT_BM_L1_W_STAGE_ADDR;
            if (s < 8u) {
                bm_moe_read_gu(ld, e, s, false, stg, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
                FENCE();
                mvmul_setup(TT_Q38_WFMT_BFP4, TT_Q38_DIM / 16u, TT_BM_L1_X_ACT_ADDR, false, row1);
                for (uint32_t g = 0u; g < ng; ++g) {
                    if (!(gmask & (1u << g)))
                        continue;
                    const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
                    const uint32_t sw_out = sw_ring + (sw_slot++ & 3u) * 256u;
                    if (sw_slot > 4u)
                        noc_wait_wr_sent(sw_noc, 0u);
                    const uint32_t xg = TT_BM_L1_X_ACT_ADDR + g * TT_BM_X_GROUP_STRIDE;
                    mvmul_pair_swiglu_bf16(stg, stg + kGuSb, xg, sw_out, TT_Q38_DIM / 16u, row1 ? 1u : ar, row1);
                    FENCE();
                    for (uint32_t ri = ro0; ri < ro1; ++ri) {
                        const uint32_t r = uni.route_row[ri];
                        if ((r >> 3) == g) {
                            const uint32_t lr = row1 ? 0u : (r & 7u);
                            noc_write_async_on(sw_noc, g_cfg.root_noc0, root_swi_base + ri * 320u + s * 32u,
                                               sw_out + lr * 32u, 32u, 0u);
                        }
                    }
                }
            } else {
                const uint32_t c0 = (s - 8u) * 4u;
                const uint32_t pbuf = TT_BM_L1_SCRATCH_ADDR + 0x05000u;
                const uint32_t pb = ng * out_gstride;
                for (uint32_t k = 0u; k < 4u; ++k) {
                    bm_moe_read_gu(ld, e, c0 + k, true, stg, ID_SYNC);
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                    FENCE();
                    const uint32_t xo = (k & 1u) * (row1 ? 2560u : 20480u);
                    mvmul_setup(TT_Q38_WFMT_BFP4, 80u, TT_BM_L1_X_ACT_ADDR + xo, true, row1);
                    for (uint32_t g = 0u; g < ng; ++g) {
                        if (!(gmask & (1u << g)))
                            continue;
                        const uint32_t xg = TT_BM_L1_X_ACT_ADDR + g * TT_BM_X_GROUP_STRIDE + xo;
                        if (g_mvmul_cfg.x_addr != xg) {
                            set_base_cfg(L1Base::Unpack1, xg);
                            (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack1) * 4u);
                            g_mvmul_cfg.x_addr = xg;
                        }
                        if (row1)
                            mvmul_strip<false, true>(stg, pbuf + k * pb, 80u, TT_Q38_WFMT_BFP4);
                        else
                            mvmul_strip<false, false>(stg, pbuf + k * pb + g * out_gstride, 80u, TT_Q38_WFMT_BFP4);
                    }
                }
                for (uint32_t g = 0u; g < ng; ++g) {
                    if (!(gmask & (1u << g)))
                        continue;
                    const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
                    const uint32_t sw_out = sw_ring + (sw_slot++ & 3u) * 256u;
                    if (sw_slot > 4u)
                        noc_wait_wr_sent(sw_noc, 0u);
                    sfpu_moe_sum2_swiglu_bf16(pbuf + 0u * pb + g * out_gstride, pbuf + 1u * pb + g * out_gstride,
                                              pbuf + 2u * pb + g * out_gstride, pbuf + 3u * pb + g * out_gstride,
                                              sw_out, ar, row1);
                    for (uint32_t ri = ro0; ri < ro1; ++ri) {
                        const uint32_t r = uni.route_row[ri];
                        if ((r >> 3) == g) {
                            const uint32_t lr = row1 ? 0u : (r & 7u);
                            noc_write_async_on(sw_noc, g_cfg.root_noc0, root_swi_base + ri * 320u + s * 32u,
                                               sw_out + lr * 32u, 32u, 0u);
                        }
                    }
                }
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void
moe_shared_swiglu_os(const BmMoeUnion &uni, uint32_t h, uint32_t nh, uint32_t rows, uint32_t ng, bool row1,
                     uint32_t out_gstride, uint32_t sh_base, uint32_t sh_buf, uint32_t sh_stride,
                     uint32_t root_swi_base, uint32_t sw_noc, uint32_t r_rtr) {
    for (uint32_t s = 0u; s < 10u; ++s) {
        if (((sh_base + s) % nh) != h)
            continue;
        if (((sh_base + 10u + s) % nh) != h)
            wait_exact(TT_BM_L1_HANDOFF_ADDR + (204u + s) * 16u, r_rtr);
        const uint32_t g_base = sh_buf + s * sh_stride;
        const uint32_t u_base = sh_buf + (10u + s) * sh_stride;
        const uint32_t u_sc = TT_BM_L1_SCRATCH_ADDR + 0x02000u;
        const uint32_t sw_out = TT_BM_L1_SCRATCH_ADDR + 0x03000u;
        for (uint32_t g = 0u; g < ng; ++g) {
            const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
            const auto *up = (const float *)(u_base + g * out_gstride);
            auto *us = (float *)u_sc;
            for (uint32_t lr = 0u; lr < ar; ++lr) {
                const float sg = uni.sh_gate[g * 8u + lr];
                for (uint32_t l = 0u; l < 16u; ++l)
                    us[lr * 16u + l] = up[lr * 16u + l] * sg;
            }
            noc_wait_wr_sent(sw_noc, 0u);
            sfpu_silu_mul_r8_bf16(g_base + g * out_gstride, u_sc, 1.0f, sw_out, ar, row1);
            for (uint32_t lr = 0u; lr < ar; ++lr) {
                const uint32_t r = g * 8u + lr;
                const uint32_t ridx = uni.n_routes + r;
                noc_write_async_on(sw_noc, g_cfg.root_noc0, root_swi_base + ridx * 320u + s * 32u, sw_out + lr * 32u,
                                   32u, 0u);
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void moe_helper_gate_up(const BmLayerDesc &ld, uint32_t rows, uint32_t r_rtr, uint32_t r_swi,
                                                 uint32_t swi_stride, uint32_t sh_base, uint32_t sh_buf,
                                                 uint32_t sh_stride) {
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const bool row1 = (rows == 1u);
    const uint32_t ng = row1 ? 1u : ((rows + 7u) >> 3);
    const bool by_ch = (nh >= 64u && (nh % 8u) == 0u);
    const uint32_t sub_cnt = nh >> 3;
    const uint32_t out_gstride = row1 ? 64u : 512u;

    const auto &uni = *(const BmMoeUnion *)(TT_BM_L1_SUB_BUF_ADDR + kMoeUnionOff);
    const uint32_t nu = uni.n_unique;
    constexpr uint32_t kGuSb = TT_Q38_DIM * 9u;
    constexpr uint32_t kGuHalfSb = kGuSb / 2u;
    const uint32_t root_swi_base = TT_BM_L1_SUB_BUF_ADDR + g_cfg.chip_idx * swi_stride;
    const uint32_t sw_noc = (g_cfg.is_silicon && (h & 1u)) ? NOC1_BASE : NOC0_BASE;

    // On 480c silicon (by_ch): EVERY expert e puts exact 57,600 B on EVERY channel 0..7 (0.00% channel skew!):
    //   Step 1: s=8,9 half-K strips (11,520 B/exp), 2-deep 3-slot ring in W_STAGE_ADDR[0] + early full pair 0 in [1]!
    //   Step 2: s=ch full pairs (46,080 B/exp) using fused in-Dst mvmul_pair_swiglu_bf16!
    const uint32_t ch = h & 7u, sub = h >> 3;
    const uint32_t rem = by_ch ? (nu % sub_cnt) : 0u;
    const bool light_half = (by_ch && sub_cnt >= 8u && rem > 0u && rem <= ((ng == 1u) ? 6u : 3u));
    const uint32_t h_sh = (sub_cnt >> 1);
    const uint32_t half_step = light_half ? (sub_cnt - rem) : sub_cnt;
    const uint32_t half_sub =
        light_half ? ((sub >= rem) ? (sub - rem) : nu)
                   : ((by_ch && h_sh >= 2u) ? ((sub >= h_sh) ? (sub - h_sh) : (sub + sub_cnt - h_sh)) : sub);
    const uint32_t half_cnt = (by_ch && half_sub < nu) ? (((nu - 1u - half_sub) / half_step) + 1u) : 0u;
    const uint32_t full_cnt = (by_ch && sub < nu) ? (((nu - 1u - sub) / sub_cnt) + 1u) : 0u;
    const uint32_t rd_noc = NOC0_BASE;
    bool pair0_issued = false;
    if (by_ch) {
        if (half_cnt > 0u) {
            bm_moe_read_gu(ld, uni.exp_id[half_sub], ch, true, TT_BM_L1_W_STAGE_ADDR, 0u);
            if (half_cnt > 1u) {
                bm_moe_read_gu(ld, uni.exp_id[half_sub + half_step], ch, true, TT_BM_L1_W_STAGE_ADDR + kGuHalfSb, 1u);
            } else if (full_cnt > 0u) {
                bm_moe_read_gu(ld, uni.exp_id[sub], ch, false, TT_BM_L1_W_STAGE_ADDR + TT_BM_W_SLOT_STRIDE, 3u);
                pair0_issued = true;
            }
        } else if (full_cnt > 0u) {
            bm_moe_read_gu(ld, uni.exp_id[sub], ch, false, TT_BM_L1_W_STAGE_ADDR + TT_BM_W_SLOT_STRIDE, 3u);
            pair0_issued = true;
        }
    }

    // Shared expert SwiGLU (routes K*R .. (K+1)*R - 1), overlapped 100% with half-strip 0's DRAM read!
    moe_shared_swiglu_os(uni, h, nh, rows, ng, row1, out_gstride, sh_base, sh_buf, sh_stride, root_swi_base, sw_noc,
                         r_rtr);

    const uint32_t sw_ring = TT_BM_L1_SCRATCH_ADDR + 0x02000u; // 4 x 256 B rotating SwiGLU output slots!
    uint32_t sw_slot = 0u;
    if (by_ch) {
        if (half_cnt > 0u) {
            // Step 1: s=8 (ch 0..3) / s=9 (ch 4..7) 80-K-tile half-strips -> 1-hop combine on role==3 (ch 3/7)!
            const uint32_t s_h = 8u + (ch >> 2);
            const uint32_t role = ch & 3u;
            const uint32_t owner_h = (sub << 3) | ((ch & 4u) | 3u);
            const uint32_t x_off = (role & 1u) * (row1 ? 2560u : 20480u);
            const uint32_t part_b = ng * out_gstride;
            const uint32_t half_recv = TT_BM_L1_SCRATCH_ADDR + 0x05000u; // 72 KB [0x05000..0x17000) < sh_buf 0x18000!
            const uint32_t raw_slots = 0x12000u / (3u * part_b);
            const uint32_t n_slots = (raw_slots < 30u) ? raw_slots : 30u;
            const uint32_t h_noc = (g_cfg.is_silicon && (role & 1u)) ? NOC1_BASE : NOC0_BASE;
            const bool batch_r3 = (role == 3u) && (half_cnt <= n_slots) &&
                                  ((ng == 1u) ? (half_cnt <= 8u) : (!g_gr32_use_low && half_cnt <= 14u));
            const uint32_t r3_self_base = (ng == 1u) ? (TT_BM_L1_SCRATCH_ADDR + 0x03800u)
                                                     : (TT_BM_L1_SCRATCH_ADDR + 0x24000u); // 28 KB (< 0x130000!)
            if (role != 3u || batch_r3)
                mvmul_setup(TT_Q38_WFMT_BFP4, 80u, TT_BM_L1_X_ACT_ADDR + x_off, true, row1);
            for (uint32_t i = 0u; i < half_cnt; ++i) {
                const uint32_t u = half_sub + i * half_step;
                const uint32_t hslot = i % 3u;
                noc_wait_id(rd_noc, hslot);
                if (i + 2u < half_cnt) {
                    const uint32_t nslot = (i + 2u) % 3u;
                    const uint32_t ne = uni.exp_id[u + 2u * half_step];
                    bm_moe_read_gu(ld, ne, ch, true, TT_BM_L1_W_STAGE_ADDR + nslot * kGuHalfSb, nslot);
                } else if (!pair0_issued && full_cnt > 0u) {
                    const uint32_t e0 = uni.exp_id[sub];
                    bm_moe_read_gu(ld, e0, ch, false, TT_BM_L1_W_STAGE_ADDR + TT_BM_W_SLOT_STRIDE, 3u);
                    pair0_issued = true;
                }
                const uint32_t stg = TT_BM_L1_W_STAGE_ADDR + hslot * kGuHalfSb;
                const uint32_t out_s =
                    batch_r3 ? (r3_self_base + i * part_b) : (TT_BM_L1_SCRATCH_ADDR + 0x04000u + (i & 1u) * 0x800u);
                if (role == 3u && !batch_r3)
                    mvmul_setup(TT_Q38_WFMT_BFP4, 80u, TT_BM_L1_X_ACT_ADDR + x_off, true, row1);
                else if (role != 3u && i >= 2u)
                    noc_wait_wr_sent(h_noc, 0u);
                const uint8_t gmask = uni.exp_gmask[u];
                for (uint32_t g = 0u; g < ng; ++g) {
                    if (!(gmask & (1u << g)))
                        continue;
                    const uint32_t xg = TT_BM_L1_X_ACT_ADDR + g * TT_BM_X_GROUP_STRIDE + x_off;
                    if (g_mvmul_cfg.x_addr != xg) {
                        set_base_pipelined(L1Base::Unpack1, xg);
                        g_mvmul_cfg.x_addr = xg;
                    }
                    if (row1)
                        mvmul_strip<false, true>(stg, out_s, 80u, TT_Q38_WFMT_BFP4);
                    else
                        mvmul_strip<false, false>(stg, out_s + g * out_gstride, 80u, TT_Q38_WFMT_BFP4);
                }
                if (batch_r3)
                    continue;
                const uint32_t slot_i = (i < n_slots) ? i : (i % n_slots);
                const uint32_t seq_i = (r_swi << 6) | (i + 1u);
                if (role != 3u) {
                    if (i >= n_slots)
                        wait_exact(TT_BM_L1_HANDOFF_ADDR + (128u + slot_i) * 16u, (r_swi << 6) | (i - n_slots + 1u));
                    post_sequenced_on(h_noc, g_cfg.helper_coords[owner_h],
                                      half_recv + slot_i * 3u * part_b + role * part_b, out_s, part_b,
                                      TT_BM_L1_HANDOFF_ADDR + (slot_i * 4u + role) * 16u, seq_i);
                } else {
                    for (uint32_t r_src = 0u; r_src < 3u; ++r_src)
                        wait_exact(TT_BM_L1_HANDOFF_ADDR + (slot_i * 4u + r_src) * 16u, seq_i);
                    const uint32_t rbase = half_recv + slot_i * 3u * part_b;
                    const uint32_t ro0 = uni.row_off[u], ro1 = uni.row_off[u + 1u];
                    for (uint32_t g = 0u; g < ng; ++g) {
                        if (!(gmask & (1u << g)))
                            continue;
                        const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
                        const uint32_t sw_out = sw_ring + (sw_slot++ & 3u) * 256u;
                        if (sw_slot > 4u)
                            noc_wait_wr_sent(sw_noc, 0u);
                        sfpu_moe_sum2_swiglu_bf16(
                            rbase + 0u * part_b + g * out_gstride, rbase + 1u * part_b + g * out_gstride,
                            rbase + 2u * part_b + g * out_gstride, out_s + g * out_gstride, sw_out, ar, row1);
                        for (uint32_t ri = ro0; ri < ro1; ++ri) {
                            const uint32_t r = uni.route_row[ri];
                            if ((r >> 3) == g) {
                                const uint32_t lr = row1 ? 0u : (r & 7u);
                                noc_write_1_on(sw_noc, g_cfg.root_noc0, root_swi_base + ri * 320u + s_h * 32u,
                                               sw_out + lr * 32u, 32u, 0u);
                            }
                        }
                    }
                    if (i + n_slots < half_cnt) {
                        const uint32_t ack_l1 = TT_BM_L1_SCRATCH_ADDR + 0x03800u;
                        noc_wait_wr_sent(NOC0_BASE, 0u);
                        *(volatile uint32_t *)ack_l1 = seq_i;
                        FENCE_L1();
                        const uint32_t grp_base = (sub << 3) | (ch & 4u);
                        for (uint32_t r_dst = 0u; r_dst < 3u; ++r_dst) {
                            noc_write_1_on(NOC0_BASE, g_cfg.helper_coords[grp_base + r_dst],
                                           TT_BM_L1_HANDOFF_ADDR + (128u + slot_i) * 16u, ack_l1, 4u, 0u);
                        }
                    }
                }
            }
            if (batch_r3) {
                // Defer batch_r3 SFPU SwiGLU combine until AFTER Step 2 full_cnt MVMULs -> eliminates mid-MVMUL
                // wait_exact stalls AND 1 full SFPU<->MVMUL CFG thrash on ch 3/7!
            }
        }
        if (full_cnt > 0u) {
            // Step 2: s=ch full pairs (46,080 B/exp) via fused in-Dst mvmul_pair_swiglu_bf16 (pair 0 in slot 1, ID 3)!
            mvmul_setup(TT_Q38_WFMT_BFP4, TT_Q38_DIM / 16u, TT_BM_L1_X_ACT_ADDR, false, row1);
            for (uint32_t i = 0u; i < full_cnt; ++i) {
                const uint32_t u = sub + i * sub_cnt;
                const uint32_t slot = (1u + i) & 1u;
                const uint32_t wid = (i == 0u) ? 3u : slot;
                noc_wait_id(rd_noc, wid);
                if (i + 1u < full_cnt) {
                    const uint32_t nslot = slot ^ 1u;
                    const uint32_t ne = uni.exp_id[u + sub_cnt];
                    bm_moe_read_gu(ld, ne, ch, false, TT_BM_L1_W_STAGE_ADDR + nslot * TT_BM_W_SLOT_STRIDE, nslot);
                }
                const uint32_t stg = TT_BM_L1_W_STAGE_ADDR + slot * TT_BM_W_SLOT_STRIDE;
                const uint32_t ro0 = uni.row_off[u], ro1 = uni.row_off[u + 1u];
                const uint8_t gmask = uni.exp_gmask[u];
                for (uint32_t g = 0u; g < ng; ++g) {
                    if (!(gmask & (1u << g)))
                        continue;
                    const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
                    const uint32_t sw_out = sw_ring + (sw_slot++ & 3u) * 256u;
                    if (sw_slot > 4u)
                        noc_wait_wr_sent(sw_noc, 0u);
                    const uint32_t xg = TT_BM_L1_X_ACT_ADDR + g * TT_BM_X_GROUP_STRIDE;
                    mvmul_pair_swiglu_bf16(stg, stg + kGuSb, xg, sw_out, TT_Q38_DIM / 16u, row1 ? 1u : ar, row1);
                    FENCE();
                    for (uint32_t ri = ro0; ri < ro1; ++ri) {
                        const uint32_t r = uni.route_row[ri];
                        if ((r >> 3) == g) {
                            const uint32_t lr = row1 ? 0u : (r & 7u);
                            noc_write_1_on(sw_noc, g_cfg.root_noc0, root_swi_base + ri * 320u + ch * 32u,
                                           sw_out + lr * 32u, 32u, 0u);
                        }
                    }
                }
            }
        }
        if (half_cnt > 0u) {
            const uint32_t s_h = 8u + (ch >> 2);
            const uint32_t role = ch & 3u;
            const uint32_t part_b = ng * out_gstride;
            const uint32_t half_recv = TT_BM_L1_SCRATCH_ADDR + 0x05000u;
            const uint32_t raw_slots = 0x12000u / (3u * part_b);
            const uint32_t n_slots = (raw_slots < 30u) ? raw_slots : 30u;
            const bool batch_r3 = (role == 3u) && (half_cnt <= n_slots) &&
                                  ((ng == 1u) ? (half_cnt <= 8u) : (!g_gr32_use_low && half_cnt <= 14u));
            const uint32_t r3_self_base =
                (ng == 1u) ? (TT_BM_L1_SCRATCH_ADDR + 0x03800u) : (TT_BM_L1_SCRATCH_ADDR + 0x24000u);
            if (batch_r3) {
                bool r3_sfpu = false;
                for (uint32_t i = 0u; i < half_cnt; ++i) {
                    const uint32_t u = half_sub + i * half_step;
                    const uint32_t seq_i = (r_swi << 6) | (i + 1u);
                    for (uint32_t r_src = 0u; r_src < 3u; ++r_src)
                        wait_exact(TT_BM_L1_HANDOFF_ADDR + (i * 4u + r_src) * 16u, seq_i);
                    const uint32_t rbase = half_recv + i * 3u * part_b;
                    const uint32_t out_s = r3_self_base + i * part_b;
                    const uint32_t ro0 = uni.row_off[u], ro1 = uni.row_off[u + 1u];
                    const uint8_t gmask = uni.exp_gmask[u];
                    for (uint32_t g = 0u; g < ng; ++g) {
                        if (!(gmask & (1u << g)))
                            continue;
                        const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
                        const uint32_t sw_out = sw_ring + (sw_slot++ & 3u) * 256u;
                        if (sw_slot > 4u)
                            noc_wait_wr_sent(sw_noc, 0u);
                        sfpu_moe_sum2_swiglu_bf16(
                            rbase + 0u * part_b + g * out_gstride, rbase + 1u * part_b + g * out_gstride,
                            rbase + 2u * part_b + g * out_gstride, out_s + g * out_gstride, sw_out, ar, row1, !r3_sfpu);
                        r3_sfpu = true;
                        for (uint32_t ri = ro0; ri < ro1; ++ri) {
                            const uint32_t r = uni.route_row[ri];
                            if ((r >> 3) == g) {
                                const uint32_t lr = row1 ? 0u : (r & 7u);
                                noc_write_1_on(sw_noc, g_cfg.root_noc0, root_swi_base + ri * 320u + s_h * 32u,
                                               sw_out + lr * 32u, 32u, 0u);
                            }
                        }
                    }
                }
            }
        }
    } else {
        moe_helper_gate_up_fallback(ld, uni, rows, ng, row1, out_gstride, root_swi_base, sw_noc, sw_ring, sw_slot);
    }
    post_sequenced_on(sw_noc, g_cfg.root_noc0, 0u, 0u, 0u, TT_BM_L1_ROUND_SEQ_ADDR + h * 16u, r_swi);
}

[[gnu::noinline, gnu::optimize("Os")]] static void
moe_sh_dn_bf16_rows(uint32_t stg, uint32_t dn_k_tiles, uint32_t wfmt, uint32_t swi_stride, uint32_t n_routes,
                    uint32_t rows, uint32_t local_x0, uint32_t local_x1, uint32_t y_tmp, uint32_t dma_noc,
                    uint32_t dma_me, uint32_t dst_f32, bool accum) {
    auto gather = [&](uint32_t ridx, uint32_t dst_l1, uint32_t id) {
        for (uint32_t c = 0u; c < g_cfg.num_chips; ++c) {
            noc_write_async_on(dma_noc, dma_me, dst_l1 + c * 320u, TT_BM_L1_SUB_BUF_ADDR + c * swi_stride + ridx * 320u,
                               320u, id);
        }
    };
    gather(n_routes, local_x0, 6u);
    mvmul_setup(wfmt, dn_k_tiles, local_x0, true, true);
    auto *dp = (float *)dst_f32;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t p = r & 1u;
        const uint32_t xcur = p ? local_x1 : local_x0;
        const uint32_t xnxt = p ? local_x0 : local_x1;
        const uint32_t id_cur = p ? 7u : 6u;
        const uint32_t id_nxt = p ? 6u : 7u;
        if (r + 1u < rows)
            gather(n_routes + r + 1u, xnxt, id_nxt);
        noc_wait_id(dma_noc, id_cur);
        FENCE();
        if (g_mvmul_cfg.x_addr != xcur) {
            set_base_cfg(L1Base::Unpack1, xcur);
            (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack1) * 4u);
            g_mvmul_cfg.x_addr = xcur;
        }
        mvmul_strip<true, true>(stg, y_tmp, dn_k_tiles, wfmt);
        const auto *yp = (const float *)y_tmp;
        if (accum) {
            for (uint32_t l = 0u; l < 16u; ++l)
                dp[r * 16u + l] += yp[l];
        } else {
            for (uint32_t l = 0u; l < 16u; ++l)
                dp[r * 16u + l] = yp[l];
        }
    }
    FENCE_L1();
}

[[gnu::noinline]] static void moe_down_gather_route(uint32_t dma_noc, uint32_t dma_me, uint32_t swi_stride,
                                                    uint32_t ridx, uint32_t dst_l1, uint32_t id) {
    const uint32_t base = dma_noc + NOC_WRITE_BUF * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL)) {
    }
    PHYS_WR32(base + NOC_RET_ADDR_HI, dma_me);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_AT_LEN_BE, 320u);
    uint32_t src = TT_BM_L1_SUB_BUF_ADDR + ridx * 320u;
    uint32_t dst = dst_l1;
    for (uint32_t c = 0u; c < g_cfg.num_chips; ++c, src += swi_stride, dst += 320u) {
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        while (PHYS_RD32(base + NOC_CMD_CTRL)) {
        }
    }
}

// Cold ttsim-only fallback (`!sh_on_idle`, never called on 480c silicon!) for shared expert inside down_proj!
[[gnu::noinline, gnu::optimize("Os")]] static void
moe_down_sh_fallback_os(const BmLayerDesc &ld, const BmMoeUnion &uni, uint32_t rows, uint32_t swi_stride,
                        uint32_t dn_k_tiles, uint32_t dma_noc, uint32_t dma_me, uint32_t ch, uint32_t b_ch,
                        uint32_t pack_dst, uint32_t &seen_mask) {
    const uint32_t local_x_base = TT_BM_L1_SCRATCH_ADDR + 0x06000u;
    const uint32_t y_tmp = TT_BM_L1_SCRATCH_ADDR + 0x05000u;
    if (ld.sh_dn_wfmt != TT_Q38_WFMT_BF16) {
        noc_read_async(g_cfg.dram_coord[ch], ld.sh_dn_dram_addr + b_ch * ld.sh_dn_strip_bytes, TT_BM_L1_W_STAGE_ADDR,
                       ld.sh_dn_strip_bytes, 0u);
        moe_down_gather_route(dma_noc, dma_me, swi_stride, uni.n_routes, local_x_base, 6u);
        noc_wait_id(NOC0_BASE, 0u);
        mvmul_setup(ld.sh_dn_wfmt, dn_k_tiles, local_x_base, true, true);
        cfg(65u, (dn_k_tiles << 16) | 16u);
        FENCE();
        TTI_DMANOP;
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint32_t p = r & 15u, pn = (r + 1u) & 15u;
            const uint32_t xcur = local_x_base + p * 1280u, xnxt = local_x_base + pn * 1280u;
            const uint32_t id_cur = 6u + (p & 3u), id_nxt = 6u + (pn & 3u);
            if (r >= 14u && (r & 7u) == 7u)
                wait_tensix_fast(WAIT_UNPACK1);
            noc_wait_id(dma_noc, id_cur);
            FENCE();
            if (r + 1u < rows)
                moe_down_gather_route(dma_noc, dma_me, swi_stride, uni.n_routes + r + 1u, xnxt, id_nxt);
            const bool first_rr = !(seen_mask & (1u << r));
            seen_mask |= (1u << r);
            mvmul_strip_r1_acc_dst(TT_BM_L1_W_STAGE_ADDR, xcur, dn_k_tiles, 16u + r * 4u, 1.0f, first_rr, r == 0u);
        }
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
        mvmul_pack_dst_rows_r1(pack_dst, rows, seen_mask);
    } else {
        mvmul_pack_dst_rows_r1(pack_dst, rows, seen_mask);
        noc_read_sync(g_cfg.dram_coord[ch], ld.sh_dn_dram_addr + b_ch * ld.sh_dn_strip_bytes, TT_BM_L1_W_STAGE_ADDR,
                      ld.sh_dn_strip_bytes);
        moe_sh_dn_bf16_rows(TT_BM_L1_W_STAGE_ADDR, dn_k_tiles, ld.sh_dn_wfmt, swi_stride, uni.n_routes, rows,
                            local_x_base, local_x_base + 1280u, y_tmp, dma_noc, dma_me, pack_dst, true);
    }
}

// Core -O2 in-Dst FP32 accumulator for ONE down_proj block slice [u0..u1) + optional shared expert -> pack_dst!
[[gnu::noinline]] static void
moe_down_slice_o2(const BmLayerDesc &ld, const BmMoeUnion &uni, uint32_t rows, uint32_t swi_stride, uint32_t blk_per_ch,
                  uint32_t dn_k_tiles, uint32_t dn_bfp4_sb, uint32_t dma_noc, uint32_t dma_me, uint32_t ch,
                  uint32_t b_ch, uint32_t u0, uint32_t u1, bool has_sh, uint32_t n_pf, uint32_t pack_dst) {
    const uint32_t local_x_base = TT_BM_L1_SCRATCH_ADDR + 0x06000u;
    const uint32_t local_x0 = local_x_base;
    const uint32_t n_u = (u1 > u0) ? (u1 - u0) : 0u;
    const uint32_t pf = (n_pf < n_u) ? n_pf : n_u;
    uint32_t seen_mask = 0u;
    uint32_t p_step = 0u;
    if (n_u > 0u) {
        constexpr uint32_t kDnSlotStride = 6144u;
        for (uint32_t j = pf; j < 4u && j < n_u; ++j) {
            const uint32_t e = uni.exp_id[u0 + j];
            const uint32_t dst_j = TT_BM_L1_W_STAGE_ADDR + (j & 7u) * kDnSlotStride;
#if TT_BM_ENABLE_HOST_PULL
            if (__builtin_expect(q38_slot_is_miss(e), 0)) {
                bm_moe_read_dn_miss(ld, e, ch, b_ch, blk_per_ch, dn_bfp4_sb, dst_j, j & 3u);
            } else
#endif
            {
                noc_read_1_on(NOC0_BASE, g_cfg.dram_coord[ch],
                              ld.moe_dn_dram_addr + (e * blk_per_ch + b_ch) * dn_bfp4_sb, dst_j, dn_bfp4_sb, j & 3u);
            }
        }
        mvmul_setup(TT_Q38_WFMT_BFP4, dn_k_tiles, local_x0, true, true);
        cfg(65u, (dn_k_tiles << 16) | 16u);
        FENCE();
        TTI_DMANOP;
        moe_down_gather_route(dma_noc, dma_me, swi_stride, uni.row_off[u0], local_x0, 6u);
        for (uint32_t j = 0u; j < n_u; ++j) {
            const uint32_t stg = (j < pf) ? (TT_BM_L1_W_PREFETCH_ADDR + j * dn_bfp4_sb)
                                          : (TT_BM_L1_W_STAGE_ADDR + (j & 7u) * kDnSlotStride);
            const uint32_t u = u0 + j;
            const uint32_t ro0 = uni.row_off[u], ro1 = uni.row_off[u + 1u];
            if (j < pf) {
                if (j == 0u)
                    noc_wait_id(NOC0_BASE, 10u);
                else if (j == 1u)
                    noc_wait_id(NOC0_BASE, 11u);
                else if (j == 2u)
                    noc_wait_id(NOC0_BASE, ID_PREFETCH);
            } else {
                noc_wait_id(NOC0_BASE, j & 3u);
            }
            if (j + 4u < n_u && j + 4u >= pf) {
                const uint32_t ne = uni.exp_id[u0 + j + 4u];
                const uint32_t dst_n = TT_BM_L1_W_STAGE_ADDR + ((j + 4u) & 7u) * kDnSlotStride;
#if TT_BM_ENABLE_HOST_PULL
                if (__builtin_expect(q38_slot_is_miss(ne), 0)) {
                    bm_moe_read_dn_miss(ld, ne, ch, b_ch, blk_per_ch, dn_bfp4_sb, dst_n, (j + 4u) & 3u);
                } else
#endif
                {
                    noc_read_1_on(NOC0_BASE, g_cfg.dram_coord[ch],
                                  ld.moe_dn_dram_addr + (ne * blk_per_ch + b_ch) * dn_bfp4_sb, dst_n, dn_bfp4_sb,
                                  (j + 4u) & 3u);
                }
            }
            for (uint32_t ri = ro0; ri < ro1; ++ri) {
                const uint32_t p = p_step & 15u;
                const uint32_t pn = (p_step + 1u) & 15u;
                const uint32_t xcur = local_x_base + p * 1280u;
                const uint32_t xnxt = local_x_base + pn * 1280u;
                const uint32_t id_cur = 6u + (p & 3u);
                const uint32_t id_nxt = 6u + (pn & 3u);
                const bool last_r = (ri + 1u == ro1);
                if (p_step >= 14u && (p_step & 7u) == 7u)
                    wait_tensix_fast(WAIT_UNPACK1);
                noc_wait_id(dma_noc, id_cur);
                FENCE();
                if (!last_r || j + 1u < n_u) {
                    const uint32_t n_ridx = !last_r ? (ri + 1u) : uni.row_off[u + 1u];
                    const uint32_t base = dma_noc + NOC_WRITE_BUF * NOC_CMD_BUF_OFFSET;
                    while (PHYS_RD32(base + NOC_CMD_CTRL)) {
                    }
                    PHYS_WR32(base + NOC_RET_ADDR_HI, dma_me);
                    PHYS_WR32(base + NOC_PACKET_TAG, id_nxt << 10);
                    PHYS_WR32(base + NOC_AT_LEN_BE, 320u);
                    uint32_t src = TT_BM_L1_SUB_BUF_ADDR + n_ridx * 320u, dst = xnxt;
                    for (uint32_t c = 0u; c < g_cfg.num_chips; ++c, src += swi_stride, dst += 320u) {
                        PHYS_WR32(base + NOC_TARG_ADDR_LO, src);
                        PHYS_WR32(base + NOC_RET_ADDR_LO, dst);
                        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
                        while (PHYS_RD32(base + NOC_CMD_CTRL)) {
                        }
                    }
                }
                const uint32_t rr = uni.route_row[ri];
                const bool first_rr = !(seen_mask & (1u << rr));
                seen_mask |= (1u << rr);
                mvmul_strip_r1_acc_dst(stg, xcur, dn_k_tiles, 16u + rr * 4u, uni.route_wt[ri], first_rr, ri == ro0);
                ++p_step;
            }
        }
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    }
    if (__builtin_expect(has_sh, 0)) {
        moe_down_sh_fallback_os(ld, uni, rows, swi_stride, dn_k_tiles, dma_noc, dma_me, ch, b_ch, pack_dst, seen_mask);
    } else {
        mvmul_pack_dst_rows_r1(pack_dst, rows, seen_mask);
    }
}

#if TT_BM_ENABLE_CPU_LANE
inline bool g_lane_p3 = false;
// Q-L B3: add block `blk`'s rows of the host's p3 ([40 blk][R][16] FP32, TT_BM_L1_LANE_P3_ADDR) into the part at `dst`;
// the first call of a layer waits for the root's p3-delivered flag (its value is the union's tag).
[[gnu::noinline, gnu::optimize("Os")]] static void lane_add_p3(uint32_t dst, uint32_t blk, uint32_t rows) {
    if (!g_lane_p3) {
        wait_exact(TT_BM_L1_LANE_FLAG_ADDR, ((const BmMoeUnion *)(TT_BM_L1_SUB_BUF_ADDR + kMoeUnionOff))->pad[1]);
        g_lane_p3 = true;
    }
    auto *pa = (float *)dst;
    const auto *p3 = (const float *)(TT_BM_L1_LANE_P3_ADDR + blk * rows * 64u);
    for (uint32_t i = 0u; i < rows * 16u; ++i) pa[i] += p3[i];
    FENCE_L1(); // the SFPU sum reads the part next
}

// Q-L B3: write `bytes` of L1 at `src` to the lane record at offset `off`: the host's pinned buffer (non-posted NoC writes
// to the PCIe tile, the IOVA's high word in NOC_RET_ADDR_MID, restored to 0 for every other write) or the DRAM ch 0 copy.
[[gnu::noinline, gnu::optimize("Os")]] static void lane_rec_write(uint32_t off, uint32_t src, uint32_t bytes) {
    const auto &gd = *(const BmGlobalDesc *)(TT_BM_L1_LAYERS_ADDR + kBmGlobalOff);
    const bool host = (gd.lane_rec_host_lo | gd.lane_rec_host_hi) != 0u;
    uint64_t a = host ? (((uint64_t(gd.lane_rec_host_hi) << 32) | gd.lane_rec_host_lo) + off) : uint64_t(gd.lane_rec_dram_addr + off);
    auto *b = (volatile uint32_t *)(NOC0_BASE + NOC_WRITE_BUF * NOC_CMD_BUF_OFFSET);
    FENCE_L1();
    while (bytes != 0u) {
        const uint32_t len = (bytes < 16384u) ? bytes : 16384u;
        while (b[NOC_CMD_CTRL >> 2]) {
        }
        b[NOC_TARG_ADDR_LO >> 2] = src;
        b[NOC_RET_ADDR_LO >> 2] = uint32_t(a);
        b[NOC_RET_ADDR_MID >> 2] = uint32_t(a >> 32);
        b[NOC_RET_ADDR_HI >> 2] = host ? TT_BM_PCIE_COORD : g_cfg.dram_coord[0];
        b[NOC_PACKET_TAG >> 2] = ID_LANE << 10;
        b[NOC_AT_LEN_BE >> 2] = len;
        b[NOC_CMD_CTRL >> 2] = 1u;
        src += len;
        a += len;
        bytes -= len;
    }
    while (b[NOC_CMD_CTRL >> 2]) {
    }
    b[NOC_RET_ADDR_MID >> 2] = 0u;
}

// Q-L B3: the record's header goes last: every earlier lane write acked, then (host buffer) a 64 B non-posted read of the
// record fences the posted PCIe writes (a read does not pass them), then the header with its tag.
[[gnu::noinline, gnu::optimize("Os")]] static void lane_rec_header(uint32_t tag) {
    const auto &gd = *(const BmGlobalDesc *)(TT_BM_L1_LAYERS_ADDR + kBmGlobalOff);
    noc_wait_id(NOC0_BASE, ID_LANE);
    if ((gd.lane_rec_host_lo | gd.lane_rec_host_hi) != 0u) {
        noc_read_pcie_async((uint64_t(gd.lane_rec_host_hi) << 32) | gd.lane_rec_host_lo, TT_BM_L1_LANE_FENCE_ADDR, 64u,
                            ID_LANE);
        noc_wait_id(NOC0_BASE, ID_LANE);
    }
    ((BmLaneHdr *)TT_BM_L1_LANE_HDR_ADDR)->tag = tag;
    lane_rec_write(0u, TT_BM_L1_LANE_HDR_ADDR, 64u);
}
#endif

[[gnu::noinline]] static void moe_helper_down_proj(const BmLayerDesc &ld, uint32_t rows, uint32_t r_dn,
                                                   uint32_t swi_stride, uint32_t blocks, uint32_t out_blk_b,
                                                   uint32_t out_chip_g_b, uint32_t out_stride, uint32_t n_pf_dn) {
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const bool row1 = (rows == 1u);
    const uint32_t ng = row1 ? 1u : ((rows + 7u) >> 3);
    const bool by_ch = (nh >= 80u && (nh % 8u) == 0u);
    const uint32_t blk_per_ch = (blocks + 7u) / 8u;
    const uint32_t dn_k = g_cfg.num_chips * TT_Q38_MOE_INTER_CHIP;
    const uint32_t dn_k_tiles = dn_k / 16u;
    const uint32_t dn_bfp4_sb = (dn_k * 9u + 63u) & ~63u;

    const auto &uni = *(const BmMoeUnion *)(TT_BM_L1_SUB_BUF_ADDR + kMoeUnionOff);
    const uint32_t nu = uni.n_unique;
    const bool sh_on_idle = (by_ch && blocks == 40u && nh >= 112u);
    const uint32_t mid_u = moe_split_mid_u(uni, ng, sh_on_idle);
    const uint32_t dn_parts = TT_BM_L1_SCRATCH_ADDR + 0x10000u;
    const uint32_t local_x_base = TT_BM_L1_SCRATCH_ADDR + 0x06000u;
    const uint32_t local_x0 = local_x_base;
    const uint32_t local_x1 = local_x_base + 1280u;
    const uint32_t y_tmp = TT_BM_L1_SCRATCH_ADDR + 0x05000u;
    const uint32_t out_dst_root = (ng == 1u) ? TT_BM_L1_X_ACT_ADDR : TT_BM_L1_SUB_BUF_ADDR;
#if TT_BM_ENABLE_CPU_LANE
    g_lane_p3 = false; // Q-L B3: p3 delivered (waited once per layer, before the first owned block's sum)
#endif
    const uint32_t dma_noc = g_cfg.is_silicon ? NOC1_BASE : NOC0_BASE;
    const uint32_t dma_me = g_cfg.is_silicon ? g_my_noc1 : g_my_noc0;
    const uint32_t acc_bytes = rows * 64u;
    const uint32_t dn_part_str = (sh_on_idle && !row1 && rows < 8u) ? 512u : acc_bytes;

    // On 480c silicon (`sh_on_idle`): helpers 80..111 compute ALL 40 blocks of `sh_dn` IN PARALLEL with routed experts!
    if (sh_on_idle && h >= 80u) {
        const uint32_t sh_idx = h - 80u;
        const uint32_t n_sh = (sh_idx < 8u) ? 2u : 1u;
        for (uint32_t bi = 0u; bi < n_sh; ++bi) {
            const uint32_t blk = sh_idx + bi * 32u;
            const uint32_t ch = blk & 7u;
            const uint32_t stg = TT_BM_L1_W_STAGE_ADDR + bi * TT_BM_W_SLOT_STRIDE;
            if (bi == 0u && n_pf_dn == 0u) {
                noc_read_async(g_cfg.dram_coord[ch], ld.sh_dn_dram_addr + (blk >> 3) * ld.sh_dn_strip_bytes, stg,
                               ld.sh_dn_strip_bytes, bi);
            }
            if (bi == 0u && n_sh > 1u && n_pf_dn < 2u) {
                const uint32_t blk1 = sh_idx + 32u;
                noc_read_async(g_cfg.dram_coord[blk1 & 7u], ld.sh_dn_dram_addr + (blk1 >> 3) * ld.sh_dn_strip_bytes,
                               TT_BM_L1_W_STAGE_ADDR + TT_BM_W_SLOT_STRIDE, ld.sh_dn_strip_bytes, 1u);
            }
            moe_down_gather_route(dma_noc, dma_me, swi_stride, uni.n_routes, local_x0, 6u);
            noc_wait_id(NOC0_BASE, bi);
            if (bi == 0u) {
                mvmul_setup(ld.sh_dn_wfmt, dn_k_tiles, local_x0, true, true);
                cfg(65u, (dn_k_tiles << 16) | 16u);
                FENCE();
                TTI_DMANOP;
            }
            const uint32_t src_p = TT_BM_L1_SCRATCH_ADDR + 0x0C000u + bi * 2048u;
            if (ld.sh_dn_wfmt != TT_Q38_WFMT_BF16) {
                for (uint32_t r = 0u; r < rows; ++r) {
                    const uint32_t p = r & 3u;
                    const uint32_t pn = (r + 1u) & 3u;
                    const uint32_t xcur = local_x_base + p * 1280u;
                    const uint32_t xnxt = local_x_base + pn * 1280u;
                    const uint32_t id_cur = 6u + (p & 1u);
                    const uint32_t id_nxt = 6u + (pn & 1u);
                    if (r >= 3u && (r & 1u) == 1u)
                        wait_tensix(WAIT_UNPACK1);
                    noc_wait_id(dma_noc, id_cur);
                    FENCE();
                    if (r + 1u < rows)
                        moe_down_gather_route(dma_noc, dma_me, swi_stride, uni.n_routes + r + 1u, xnxt, id_nxt);
                    mvmul_strip_r1_acc_dst(stg, xcur, dn_k_tiles, 16u + r * 4u, 1.0f, true, r == 0u);
                }
                wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
                mvmul_pack_dst_rows_r1(src_p, rows, (rows == 32u) ? 0xFFFFFFFFu : ((1u << rows) - 1u));
            } else {
                noc_wait_id(dma_noc, 6u);
                moe_sh_dn_bf16_rows(stg, dn_k_tiles, ld.sh_dn_wfmt, swi_stride, uni.n_routes, rows, local_x0, local_x1,
                                    y_tmp, dma_noc, dma_me, src_p, false);
            }
            const uint32_t owner_h = (blk >> 3) * 8u + ch;
            const uint32_t dst_p = dn_parts + 2u * dn_part_str;
            post_sequenced(g_cfg.helper_coords[owner_h], dst_p, src_p, acc_bytes,
                           TT_BM_L1_HANDOFF_ADDR + (40u + blk) * 16u, r_dn);
        }
        return;
    }

    for (uint32_t b0 = 0u; b0 < blocks; b0 += 40u) {
        const uint32_t b1 = (b0 + 40u < blocks) ? (b0 + 40u) : blocks;
        const uint32_t seq_tag = r_dn + (b0 / 40u);
        for (uint32_t blk = b0; blk < b1; ++blk) {
            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t ch = blk & 7u;
                const uint32_t lb = blk - b0;
                const uint32_t task_h = by_ch ? ((half * 5u + (lb >> 3)) * 8u + ch) : ((blk * 2u + half) % nh);
                if (task_h != h)
                    continue;
                const uint32_t u0 = (half == 0u) ? 0u : mid_u;
                const uint32_t u1 = (half == 0u) ? mid_u : nu;
                const uint32_t owner_h = by_ch ? ((lb >> 3) * 8u + ch) : ((blk * 2u) % nh);
                const uint32_t dst_p =
                    sh_on_idle ? (dn_parts + half * dn_part_str) : (dn_parts + (lb * 2u + half) * acc_bytes);
                const uint32_t src_p = TT_BM_L1_SCRATCH_ADDR + 0x0C000u;
                if (owner_h != h)
                    noc_wait_wr_sent(NOC0_BASE, 0u);
                moe_down_slice_o2(ld, uni, rows, swi_stride, blk_per_ch, dn_k_tiles, dn_bfp4_sb, dma_noc, dma_me, ch,
                                  blk >> 3, u0, u1, (half == 1u && !sh_on_idle), n_pf_dn,
                                  (owner_h == h) ? dst_p : src_p);
                if (owner_h != h) {
                    post_sequenced(g_cfg.helper_coords[owner_h], dst_p, src_p, acc_bytes,
                                   TT_BM_L1_HANDOFF_ADDR + lb * 16u, seq_tag);
                }
            }
        }
        for (uint32_t blk = b0; blk < b1; ++blk) {
            const uint32_t ch = blk & 7u;
            const uint32_t lb = blk - b0;
            const uint32_t owner_h = by_ch ? ((lb >> 3) * 8u + ch) : ((blk * 2u) % nh);
            if (owner_h != h)
                continue;
            const uint32_t peer_h = by_ch ? ((5u + (lb >> 3)) * 8u + ch) : ((blk * 2u + 1u) % nh);
            if (peer_h != h)
                wait_exact(TT_BM_L1_HANDOFF_ADDR + lb * 16u, seq_tag);
            if (sh_on_idle)
                wait_exact(TT_BM_L1_HANDOFF_ADDR + (40u + blk) * 16u, r_dn);
            const uint32_t out_l1 = TT_BM_L1_SCRATCH_ADDR + 0x08000u;
            noc_wait_wr_sent(NOC0_BASE, 0u);
            if (g_cfg.is_silicon)
                noc_wait_wr_sent(NOC1_BASE, 0u);
            const uint32_t p0_a = sh_on_idle ? dn_parts : (dn_parts + ((blk - b0) * 2u) * acc_bytes);
            const uint32_t p1_a =
                sh_on_idle ? (dn_parts + dn_part_str) : (dn_parts + ((blk - b0) * 2u + 1u) * acc_bytes);
            const uint32_t p2_a = dn_parts + 2u * dn_part_str;
#if TT_BM_ENABLE_CPU_LANE
            if (uni.pad[0] != 0u) lane_add_p3(sh_on_idle ? p2_a : p1_a, blk, rows); // Q-L B3: p3 joins before the rounding
#endif
            if (sh_on_idle && !row1 && (rows == 32u || rows <= 8u)) {
                bm_sfpu_sum_parts_bf16(p0_a, p1_a, p2_a, out_l1, (rows + 3u) >> 2, rows, ng);
            } else {
                const auto *p0 = (const float *)p0_a;
                const auto *p1 = (const float *)p1_a;
                const auto *p2 = sh_on_idle ? (const float *)p2_a : nullptr;
                for (uint32_t g = 0u; g < ng; ++g) {
                    const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
                    auto *op = (uint16_t *)(out_l1 + g * out_blk_b);
                    for (uint32_t lr = 0u; lr < ar; ++lr) {
                        const uint32_t r = g * 8u + lr;
                        if (sh_on_idle) {
                            for (uint32_t l = 0u; l < 16u; ++l)
                                op[lr * 16u + l] = q38_f32_to_bf16(p0[r * 16u + l] + p1[r * 16u + l] + p2[r * 16u + l]);
                        } else {
                            for (uint32_t l = 0u; l < 16u; ++l)
                                op[lr * 16u + l] = q38_f32_to_bf16(p0[r * 16u + l] + p1[r * 16u + l]);
                        }
                    }
                    if (!row1) {
                        for (uint32_t lr = ar; lr < 8u; ++lr)
                            for (uint32_t l = 0u; l < 16u; ++l)
                                op[lr * 16u + l] = 0u;
                    }
                }
            }
            FENCE_L1();
            const uint32_t noc = (g_cfg.is_silicon && (blk & 1u)) ? NOC1_BASE : NOC0_BASE;
            for (uint32_t g = 0u; g + 1u < ng; ++g) {
                noc_write_1_on(noc, g_cfg.root_noc0,
                               out_dst_root + g_cfg.chip_idx * out_stride + g * out_chip_g_b + blk * out_blk_b,
                               out_l1 + g * out_blk_b, out_blk_b, 0u);
            }
            post_sequenced_on(noc, g_cfg.root_noc0,
                              out_dst_root + g_cfg.chip_idx * out_stride + (ng - 1u) * out_chip_g_b + blk * out_blk_b,
                              out_l1 + (ng - 1u) * out_blk_b, out_blk_b, TT_BM_L1_ROUND_SEQ_ADDR + blk * 16u, r_dn);
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static uint32_t
run_moe_step(const BmLayerDesc &ld, uint32_t rows, bool prefetched_rtr, const BmGrDesc *next_gr = nullptr) {
    const uint32_t r_rtr = ++g_round;
    const uint32_t r_swi = ++g_round;
    const uint32_t r_dn = g_round + 1u;
    g_round += 4u; // Reserve 4 real round IDs for up to 4 x 40-block chunks on 1-chip!

    const bool row1 = (rows == 1u);
    const uint32_t ng = row1 ? 1u : ((rows + 7u) >> 3);
    const uint32_t blocks = 160u / g_cfg.num_chips;
    // Q-L B1b: K routed routes per row + 1 shared route per row (11 * rows at K = 10).
    const uint32_t top_k = q38_moe_top_k(ld.moe_ek);
    const uint32_t n_routes_tot = (top_k + 1u) * rows;
    const uint32_t swi_stride = (n_routes_tot * 320u + 255u) & ~255u;
    const uint32_t out_blk_b = row1 ? 32u : 256u;
    const uint32_t out_chip_g_b = blocks * out_blk_b;
    const uint32_t out_stride = ng * out_chip_g_b;

    if (g_cfg.is_lead) {
        uint32_t nu_diag = 0u;
        if (g_cfg.core_idx == 0u) {
            const auto *routes = (const BmRowRoute *)(TT_BM_L1_SUB_BUF_ADDR + kMoeRowRouteOff);
            auto &uni = *(BmMoeUnion *)(TT_BM_L1_SUB_BUF_ADDR + kMoeUnionOff);
            uint16_t rk_dst[kMoeMaxRoutes];
            // This layer's expert slot row, read behind the router; the union's exp_id takes the slots.
            const uint32_t slot_row = q38_slot_row_addr(ld.moe_slot_tab_addr, ld.moe_slot_gen_stride, g_expert_gen);
            if (slot_row != 0u) {
                noc_read_async(g_cfg.dram_coord[0], slot_row, TT_BM_L1_SUB_BUF_ADDR + kMoeSlotRowOff,
                               TT_Q38_SLOT_ROW_BYTES, ID_SLOT_ROW);
            }
#if TT_BM_ENABLE_HOST_PULL
            const auto &gd = *(const BmGlobalDesc *)(TT_BM_L1_LAYERS_ADDR + kBmGlobalOff);
            const uint32_t layer_idx = uint32_t(&ld - (const BmLayerDesc *)TT_BM_L1_LAYERS_ADDR);
            const bool log_it =
                (g_cfg.chip_idx == 0u && gd.route_log_dram_addr != 0u && layer_idx < TT_Q38_RLOG_LAYERS);
            uint16_t *rlog_buf = log_it ? (uint16_t *)(TT_BM_L1_SUB_BUF_ADDR + kMoeRouteLogOff) : nullptr;
#else
            uint16_t *rlog_buf = nullptr;
#endif
#if TT_BM_ENABLE_CPU_LANE
            // Q-L B3: the CPU lane runs in this layer only on the 4-chip, >= 112-helper form (owners sum by channel with
            // the shared expert as a third part) and for R <= 16.
            auto *lane_hdr = (BmLaneHdr *)TT_BM_L1_LANE_HDR_ADDR;
            const bool lane = g_bm_cpu_lane && ld.lane_pick_addr != 0u && gd.lane_rec_dram_addr != 0u &&
                              rows <= TT_BM_LANE_MAX_ROWS && g_cfg.num_chips == 4u && g_cfg.num_helpers >= 112u;
            if (lane) {
                noc_read_async(g_cfg.dram_coord[0], ld.lane_pick_addr + (g_expert_gen & 1u) * TT_BM_LANE_ROW_BYTES,
                               TT_BM_L1_LANE_ROW_ADDR, TT_BM_LANE_ROW_BYTES, ID_SLOT_ROW);
                // X_ACT leaves now (it is known before the router), so the host has x when a record comes.
                if (g_cfg.chip_idx == 0u)
                    lane_rec_write(TT_BM_LANE_REC_X_OFF, TT_BM_L1_X_ACT_ADDR, row1 ? (TT_Q38_DIM * 2u) : (ng * TT_BM_X_GROUP_STRIDE));
            }
            lane_hdr->n_cpu = 0u;
            const uint32_t lane_t0 = wall_clock_lo();
#endif
            moe_root_collect_and_build_union(
                routes, rows, top_k, r_rtr, uni, rk_dst,
                slot_row ? (const uint16_t *)(TT_BM_L1_SUB_BUF_ADDR + kMoeSlotRowOff) : nullptr, rlog_buf
#if TT_BM_ENABLE_CPU_LANE
                , lane ? (const uint8_t *)TT_BM_L1_LANE_ROW_ADDR : nullptr, lane_hdr
#endif
            );
            nu_diag = uni.n_unique;
#if TT_BM_ENABLE_CPU_LANE
            const uint32_t n_cpu = lane_hdr->n_cpu;
            const uint32_t lane_tag = (g_bm_cmd_seq << 6) | layer_idx;
            uni.pad[0] = n_cpu; // the owners add p3 only when this is non-zero
            uni.pad[1] = lane_tag;
#endif
            // Release r_rtr IMMEDIATELY without route_wt (38% smaller mcast, 0 softmax on critical path!)
            constexpr uint32_t kRouteWtOff = uint32_t(offsetof(BmMoeUnion, route_wt));
            mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR + kMoeUnionOff, TT_BM_L1_SUB_BUF_ADDR + kMoeUnionOff, kRouteWtOff);
            round_release(r_rtr);
#if TT_BM_ENABLE_CPU_LANE
            // The lane record (chip 0): the rows' routes (top-k ids + raw logits; the host computes the weights) and
            // X_ACT, then the CPU ids; the header (tag) goes last, once these writes are acked (below).
            const bool rec = (n_cpu != 0u) && (g_cfg.chip_idx == 0u);
            if (rec) {
                lane_hdr->layer = layer_idx;
                lane_hdr->rows = rows;
                lane_hdr->n_unique = uni.n_unique;
                lane_hdr->top_k = top_k;
                lane_rec_write(TT_BM_LANE_REC_ROUTES_OFF, TT_BM_L1_SUB_BUF_ADDR + kMoeRowRouteOff,
                               rows * uint32_t(sizeof(BmRowRoute)));
                lane_rec_write(TT_BM_LANE_REC_IDS_OFF, TT_BM_L1_LANE_HDR_ADDR + 64u, 64u);
                lane_rec_header(lane_tag);
            }
#endif

            // Compute bit-exact top-k softmax & mcast route_wt 100% hidden inside r_swi (45-171 us)!
            moe_root_finish_route_wt(routes, rows, top_k, rk_dst, uni);
            mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR + kMoeUnionOff + kRouteWtOff,
                              TT_BM_L1_SUB_BUF_ADDR + kMoeUnionOff + kRouteWtOff, rows * top_k * 4u);
#if TT_BM_ENABLE_HOST_PULL
            if (log_it) {
                const uint32_t rstride = (rows <= 5u) ? TT_Q38_RLOG_STRIDE_SMALL : TT_Q38_RLOG_STRIDE_LARGE;
                // The log's own entry count (rlog[0]): it also lists the CPU lane's experts, which left uni.n_unique (B3).
                const uint32_t n_log = ((const volatile uint16_t *)(TT_BM_L1_SUB_BUF_ADDR + kMoeRouteLogOff))[0];
                const uint32_t rbytes = (4u + n_log * 2u + 63u) & ~63u;
                FENCE_L1();
                noc_write_async(g_cfg.dram_coord[0], gd.route_log_dram_addr + layer_idx * rstride,
                                TT_BM_L1_SUB_BUF_ADDR + kMoeRouteLogOff, (rbytes < rstride) ? rbytes : rstride,
                                ID_SLOT_ROW);
            }
#endif
            round_gather_eth(g_cfg.num_helpers, TT_BM_L1_SUB_BUF_ADDR, swi_stride, r_swi);
#if TT_BM_ENABLE_CPU_LANE
            // Every chip: wait for the host's p3 (its sequence word repeats the tag), hand it to every core, then the flag
            // the owners wait on before their sum (data first: the same ordering round_release uses).
            if (n_cpu != 0u) {
                const uint32_t tw = wall_clock_lo();
                wait_exact(TT_BM_L1_LANE_SEQ_ADDR, lane_tag);
                const uint32_t t_arrive = wall_clock_lo();
                mcast_all_src_dst(TT_BM_L1_LANE_P3_ADDR, TT_BM_L1_LANE_P3_ADDR, rows * 2560u);
                round_release_word(TT_BM_L1_LANE_FLAG_ADDR + 16u, TT_BM_L1_LANE_FLAG_ADDR, lane_tag);
                if (g_cfg.chip_idx == 0u) { // timing words for the host's cost model (B3 F5)
                    auto *tm = (uint32_t *)TT_BM_L1_LANE_TIME_ADDR;
                    tm[0] = n_cpu;
                    tm[1] = lane_hdr->n_miss;
                    tm[2] = t_arrive - tw;      // cycles the root waited for p3
                    tm[3] = t_arrive - lane_t0; // cycles from the MoE stage's start to p3's arrival
                    lane_rec_write(TT_BM_LANE_REC_TIME_OFF + layer_idx * 16u, TT_BM_L1_LANE_TIME_ADDR, 16u);
                }
            }
#endif

            bm_ring_ag_prime((ng == 1u) ? TT_BM_L1_X_ACT_ADDR : TT_BM_L1_SUB_BUF_ADDR, out_stride);
            round_collect(blocks, r_dn);
            if (ng == 1u) {
                bm_ag_and_mcast_root(TT_BM_L1_X_ACT_ADDR, out_stride);
            } else {
                bm_ag_and_mcast_groups_root(out_stride, ng, out_chip_g_b);
            }
            round_release(r_dn);
            wait_round(r_dn);
#if TT_BM_ENABLE_HOST_PULL
            if (log_it) {
                noc_wait_id(NOC0_BASE, ID_SLOT_ROW);
            }
#endif
#if TT_BM_ENABLE_CPU_LANE
            if (lane) noc_wait_id(NOC0_BASE, ID_LANE); // the X / timing writes (the next stage reuses X_ACT)
#endif
        } else {
            wait_round(r_dn);
        }
        return nu_diag;
    }

    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const uint32_t out_gstride = row1 ? 64u : 512u;
    const uint32_t sh_base = (nh >= 112u) ? 92u : 66u;
    const uint32_t sh_stride = ng * out_gstride;
    const uint32_t sh_buf = TT_BM_L1_SCRATCH_ADDR + 0x18000u;

    moe_helper_router(ld, rows, prefetched_rtr, r_rtr);
    for (uint32_t ss = 0u; ss < 20u; ++ss) {
        if (((sh_base + ss) % nh) != h)
            continue;
        uint32_t stage = TT_BM_L1_W_STAGE_ADDR;
        if (prefetched_rtr && nh >= 112u && h >= 92u && h < 112u) {
            noc_wait_id(NOC0_BASE, ID_PREFETCH);
            stage = TT_BM_L1_W_PREFETCH_ADDR;
        } else {
            noc_read_async(g_cfg.dram_coord[ss & 7u], ld.sh_gu_dram_addr + (ss >> 3) * ld.sh_gu_strip_bytes, stage,
                           ld.sh_gu_strip_bytes, 0u);
            noc_wait_id(NOC0_BASE, 0u);
        }
        mvmul_setup(ld.sh_gu_wfmt, TT_Q38_DIM / 16u, TT_BM_L1_X_ACT_ADDR, true, row1);
        const uint32_t out_s = sh_buf + ss * sh_stride;
        mvmul_strip_groups<false>(stage, TT_BM_L1_X_ACT_ADDR, TT_BM_X_GROUP_STRIDE, out_s, out_gstride,
                                  TT_Q38_DIM / 16u, ld.sh_gu_wfmt, rows);
        if (ss >= 10u) {
            const uint32_t g_owner = (sh_base + (ss - 10u)) % nh;
            if (g_owner != h) {
                post_sequenced(g_cfg.helper_coords[g_owner], sh_buf + ss * sh_stride, out_s, sh_stride,
                               TT_BM_L1_HANDOFF_ADDR + (204u + ss - 10u) * 16u, r_rtr);
            }
        }
    }
    wait_round(r_rtr);

    moe_helper_gate_up(ld, rows, r_rtr, r_swi, swi_stride, sh_base, sh_buf, sh_stride);
    // Deep-prefetch up to 6..8 MoE down strips (35..47 KB into W_PREFETCH_ADDR!) during r_swi ERISC1 AG!
    const bool by_ch_dn = (nh >= 80u && (nh % 8u) == 0u);
    const bool sh_on_idle = (by_ch_dn && blocks == 40u && nh >= 112u);
    uint32_t n_pf_dn = 0u;
    if (by_ch_dn && blocks == 40u && (h < 80u || sh_on_idle)) {
        if (h < 80u) {
            const auto &uni = *(const BmMoeUnion *)(TT_BM_L1_SUB_BUF_ADDR + kMoeUnionOff);
            const uint32_t nu = uni.n_unique, mid_u = moe_split_mid_u(uni, ng, sh_on_idle);
            const uint32_t half = (h >= 40u) ? 1u : 0u;
            const uint32_t q = (h - half * 40u) >> 3, ch = h & 7u;
            const uint32_t u0 = half ? mid_u : 0u, u1 = half ? nu : mid_u;
            const uint32_t dn_k = g_cfg.num_chips * TT_Q38_MOE_INTER_CHIP;
            const uint32_t dn_bfp4_sb = (dn_k * 9u + 63u) & ~63u;
            const uint32_t max_pf = 6u;
            for (uint32_t j = 0u; j < max_pf && u0 + j < u1; ++j) {
                const uint32_t e = uni.exp_id[u0 + j];
                const uint32_t rid = (j == 0u) ? 10u : ((j == 1u) ? 11u : ID_PREFETCH);
                const uint32_t dst_pf = TT_BM_L1_W_PREFETCH_ADDR + j * dn_bfp4_sb;
#if TT_BM_ENABLE_HOST_PULL
                if (__builtin_expect(q38_slot_is_miss(e), 0)) {
                    bm_moe_read_dn_miss(ld, e, ch, q, 5u, dn_bfp4_sb, dst_pf, rid);
                } else
#endif
                {
                    noc_read_async(g_cfg.dram_coord[ch], ld.moe_dn_dram_addr + (e * 5u + q) * dn_bfp4_sb, dst_pf,
                                   dn_bfp4_sb, rid);
                }
                ++n_pf_dn;
            }
        } else {
            const uint32_t blk = h - 80u;
            noc_read_async(g_cfg.dram_coord[blk & 7u], ld.sh_dn_dram_addr + (blk >> 3) * ld.sh_dn_strip_bytes,
                           TT_BM_L1_W_STAGE_ADDR, ld.sh_dn_strip_bytes, 0u);
            n_pf_dn = 1u;
            if (blk < 8u) {
                const uint32_t blk1 = blk + 32u;
                noc_read_async(g_cfg.dram_coord[blk1 & 7u], ld.sh_dn_dram_addr + (blk1 >> 3) * ld.sh_dn_strip_bytes,
                               TT_BM_L1_W_STAGE_ADDR + TT_BM_W_SLOT_STRIDE, ld.sh_dn_strip_bytes, 1u);
                n_pf_dn = 2u;
            }
        }
    }
    wait_round(r_swi);

    moe_helper_down_proj(ld, rows, r_dn, swi_stride, blocks, out_blk_b, out_chip_g_b, out_stride, n_pf_dn);
    if (next_gr)
        gr_prefetch_down(*next_gr);
    wait_round(r_dn);
    return 0u;
}

} // namespace q38bm
