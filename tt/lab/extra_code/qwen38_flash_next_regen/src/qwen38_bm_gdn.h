// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Batched GDN Linear Attention (`B` users x `R_u` consecutive tokens/user, R = 1..32) for `brisc_qwen38_batch_mtp.cpp`:
// - Single-read proj(258 strips) + inline batched conv1d/SiLU (L1-resident for B=1, DRAM per-slot for B>1)
// - Parallel B*96 slice recurrence (L1-resident for B=1, channel-aligned DRAM double-buffered for B>1)
// - Parallel B*12 head gated norm -> ERISC1 AG `[chip][group][96 K-tiles]` -> 2-segment ZERO-REPACK out_proj!
#pragma once

#include "qwen38_bm_gdn_sfpu.h"

namespace q38bm {

[[gnu::noinline, gnu::optimize("Os")]] static void gdn_reset_l1_state() {
    if (g_cfg.is_lead) {
        return;
    }
    auto *cp = (uint32_t *)TT_BM_L1_GDN_CONV_ADDR;
    for (uint32_t i = 0u; i < 4096u; ++i) {
        cp[i] = 0u;
    }
    auto *sp = (uint32_t *)TT_BM_L1_GDN_STATE_ADDR;
    for (uint32_t i = 0u; i < 31u * 2048u; ++i) {
        sp[i] = 0u;
    }
}

static inline void gdn_prefetch_first(const BmLayerDesc &ld) {
    if (!g_cfg.is_lead && g_cfg.helper_idx < ld.proj_strips) {
        constexpr uint32_t kSb = TT_Q38_DIM * 17u;
        const uint32_t h = g_cfg.helper_idx;
        noc_read_async(g_cfg.dram_coord[h & 7u], ld.proj_dram_addr + (h >> 3) * kSb, TT_BM_L1_W_PREFETCH_ADDR, kSb,
                       ID_PREFETCH);
    }
}

// Helper: gather 8 strips (128 BF16) for row `r` from `[258 strips][R][16]` SUB_BUF into contiguous 256 B dst!
[[gnu::noinline, gnu::optimize("Os")]] static void gdn_gather_128_bf16(uint32_t strip0, uint32_t row, uint32_t rows,
                                                                       uint32_t dst_l1) {
    auto *dp = (uint32_t *)dst_l1;
    for (uint32_t st = 0u; st < 8u; ++st) {
        const auto *sp = (const uint32_t *)(TT_BM_L1_SUB_BUF_ADDR + ((strip0 + st) * rows + row) * 32u);
        for (uint32_t w = 0u; w < 8u; ++w) {
            dp[st * 8u + w] = sp[w];
        }
    }
}

// 100% SFPU 4-tap conv1d + SiLU on 4 parallel lanes (either 4 tokens of 1 user OR 4 users when R_u==1!).
// Expects w_dup[0..3] (each 4 identical rows of 16 F32) already unpacked in Dst[24, 28, 32, 36].
[[gnu::noinline, gnu::optimize("Os")]] static void
gdn_sfpu_conv4_silu_4rows(uint32_t t0_l1, uint32_t t1_l1, uint32_t t2_l1, uint32_t t3_l1, uint32_t dst_out_row) {
    TTI_STALLWAIT(STALL_UNPACK, WAIT_SFPU);
    sfpu_unpack_f32_pipelined(t0_l1, 1u, 0u, true);
    sfpu_unpack_f32_pipelined(t1_l1, 1u, 4u, true);
    sfpu_unpack_f32_pipelined(t2_l1, 1u, 8u, true);
    sfpu_unpack_f32_pipelined(t3_l1, 1u, 12u, true);
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 0u + eo));
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 24u + eo));
        TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 4u + eo));
        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 28u + eo));
        TTI_SFPMAD(1u, 2u, 0u, 0u, 0u);
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 8u + eo));
        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 32u + eo));
        TTI_SFPMAD(1u, 2u, 0u, 0u, 0u);
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 12u + eo));
        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 36u + eo));
        TTI_SFPMAD(1u, 2u, 0u, 0u, 0u);
        sfpu_silu_lreg0();
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dst_out_row + eo));
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void
gdn_root_lead(const BmLayerDesc &ld, uint32_t rows, uint32_t B, bool row1, uint32_t ng, uint32_t blocks,
              uint32_t head_g_bytes, uint32_t head_stride, uint32_t out_chip_g_b, uint32_t out_stride, uint32_t r_proj,
              uint32_t r_qk, uint32_t r_heads, uint32_t r_out) {
    constexpr uint32_t kParamOff = 0x44000u;
    constexpr uint32_t kGdnKqNormOff = 0x45000u;
    const bool par_ab = (g_cfg.num_helpers >= rows * 8u);
    if (g_cfg.core_idx == 0u) {
        noc_read_async(g_cfg.dram_coord[0], ld.param0_addr, TT_BM_L1_SUB_BUF_ADDR + kParamOff, 384u, ID_SYNC);
        round_collect(ld.proj_strips, r_proj);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        FENCE();
        mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR, TT_BM_L1_SUB_BUF_ADDR, ld.proj_strips * rows * 32u);
        mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR + kParamOff, TT_BM_L1_SUB_BUF_ADDR + kParamOff, 384u);
        round_release(r_proj);

        round_collect(par_ab ? (rows * 8u) : (rows * 4u), r_qk);
        mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR + kGdnKqNormOff, TT_BM_L1_SUB_BUF_ADDR + kGdnKqNormOff, rows * 4224u);
        round_release(r_qk);

        if (!row1 && (rows & 7u) != 0u) {
            const uint32_t g_last = ng - 1u;
            const uint32_t r0 = rows & 7u;
            const uint32_t base_g = TT_BM_L1_SUB_BUF_ADDR + g_cfg.chip_idx * head_stride + g_last * head_g_bytes;
            for (uint32_t kt = 0u; kt < 96u; ++kt) {
                auto *p = (uint32_t *)(base_g + kt * 256u + r0 * 32u);
                for (uint32_t w = 0u; w < (8u - r0) * 8u; ++w)
                    p[w] = 0u;
            }
        }
        round_gather_eth(B * TT_Q38_GDN_V_HEADS, TT_BM_L1_SUB_BUF_ADDR, head_stride, r_heads);

        bm_ring_ag_prime((ng == 1u) ? TT_BM_L1_X_ACT_ADDR : TT_BM_L1_SUB_BUF_ADDR, out_stride);
        round_collect(blocks, r_out);
        if (ng == 1u) {
            bm_ag_and_mcast_root(TT_BM_L1_X_ACT_ADDR, out_stride);
        } else {
            bm_ag_and_mcast_groups_root(out_stride, ng, out_chip_g_b);
        }
        round_release(r_out);
        wait_round(r_out);
    } else {
        wait_round(r_out);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void gdn_conv_r1_path(const BmLayerDesc &ld, const BmCmd &cmd, uint32_t B,
                                                                    uint32_t s, uint32_t i, uint32_t c_slot,
                                                                    bool use_l1_conv, bool use_l1_gdn,
                                                                    uint32_t hist_tmp, uint32_t seq_slot_base,
                                                                    uint32_t out_l1, uint32_t wr_noc) {
    const uint32_t n_ugrp = (B + 3u) >> 2;
    for (uint32_t ug = 0u; ug < n_ugrp; ++ug) {
        const uint32_t u0 = ug * 4u;
        const uint32_t uc = (B - u0 < 4u) ? (B - u0) : 4u;
        const uint32_t tap_base = seq_slot_base + ug * 1024u;
        for (uint32_t lu = 0u; lu < uc; ++lu) {
            const uint32_t u = u0 + lu;
            const uint32_t uslot = cmd.user_slot[u];
            const uint32_t hist_addr =
                use_l1_conv ? (use_l1_gdn ? (TT_BM_L1_GDN_CONV_ADDR + (ld.sub_idx * 2u + i) * 192u)
                                          : (TT_BM_L1_GDN_CONV_B8_ADDR + ((ld.sub_idx * 2u + i) * 8u + uslot) * 192u))
                            : (hist_tmp + c_slot * 1536u + u * 192u);
            const auto *hu = (const uint32_t *)hist_addr;
            const auto *qkv = (const uint16_t *)(out_l1 + u * 32u);
            auto *t0 = (uint32_t *)(tap_base + 0u + lu * 64u);
            auto *t1 = (uint32_t *)(tap_base + 256u + lu * 64u);
            auto *t2 = (uint32_t *)(tap_base + 512u + lu * 64u);
            auto *t3 = (uint32_t *)(tap_base + 768u + lu * 64u);
            auto *hn = (uint32_t *)(use_l1_conv ? hist_addr : (seq_slot_base + 2048u + u * 192u));
            for (uint32_t l = 0u; l < 16u; ++l) {
                const uint32_t h0 = hu[l], h1 = hu[16u + l], h2 = hu[32u + l];
                const uint32_t s3 = uint32_t(qkv[l]) << 16;
                t0[l] = h0;
                t1[l] = h1;
                t2[l] = h2;
                t3[l] = s3;
                hn[l] = h1;
                hn[16u + l] = h2;
                hn[32u + l] = s3;
            }
            if (!use_l1_conv) {
                FENCE_L1();
                noc_write_async_on(wr_noc, g_cfg.dram_coord[s & 7u],
                                   ld.aux_state_addr + uslot * ld.aux_slot_stride + (s >> 3) * 192u,
                                   seq_slot_base + 2048u + u * 192u, 192u, 6u + c_slot);
            }
        }
        FENCE_L1();
        gdn_sfpu_conv4_silu_4rows(tap_base, tap_base + 256u, tap_base + 512u, tap_base + 768u, 40u + ug * 4u);
    }
    sfpu_pack_blocks(40u, n_ugrp, out_l1);
}

// Cold 1-chip ttsim GDN out_proj fallback (never runs on 4-chip 480c silicon!).
[[gnu::noinline, gnu::optimize("Os")]] static void gdn_out_proj_1chip(uint32_t stage, uint32_t half,
                                                                      uint32_t out_half_k, uint32_t head_g_bytes,
                                                                      uint32_t out_dst, uint32_t part_gstride,
                                                                      uint32_t rows, bool row1) {
    const uint32_t x_off = half * (row1 ? 1536u : 12288u);
    mvmul_setup(TT_Q38_WFMT_BFP8, out_half_k / 16u, TT_BM_L1_SUB_BUF_ADDR + x_off, true, row1);
    mvmul_strip_groups<false>(stage, TT_BM_L1_SUB_BUF_ADDR + x_off, head_g_bytes, out_dst, part_gstride,
                              out_half_k / 16u, TT_Q38_WFMT_BFP8, rows);
}

[[gnu::noinline, gnu::optimize("Os")]] static void gdn_helper_out_proj(const BmLayerDesc &ld, uint32_t h, uint32_t nh, uint32_t rows,
                                                  bool row1, uint32_t ng, uint32_t blocks, uint32_t out_half_k,
                                                  uint32_t out_half_bytes, uint32_t head_g_bytes, uint32_t head_stride,
                                                  uint32_t out_blk_b, uint32_t out_chip_g_b, uint32_t out_stride,
                                                  bool prefetched_out, uint32_t r_out) {
    const uint32_t half_parts = TT_BM_L1_SCRATCH_ADDR + 0x10000u;
    const uint32_t part_gstride = row1 ? 64u : 512u;
    const uint32_t part_b = ng * part_gstride;
    const uint32_t out_dst_root = (ng == 1u) ? TT_BM_L1_X_ACT_ADDR : TT_BM_L1_SUB_BUF_ADDR;
    for (uint32_t b0 = 0u; b0 < blocks; b0 += 40u) {
        const uint32_t b1 = (b0 + 40u < blocks) ? (b0 + 40u) : blocks;
        const uint32_t t0 = b0 * 2u, t1 = b1 * 2u;
        const uint32_t seq_tag = r_out + (b0 / 40u);
        for (uint32_t t = t0; t < t1; ++t) {
            if ((t % nh) != h)
                continue;
            const uint32_t blk = t >> 1, half = t & 1u;
            uint32_t stage = TT_BM_L1_W_STAGE_ADDR;
            if (t == h && prefetched_out) {
                noc_wait_id(NOC0_BASE, ID_PREFETCH);
                stage = TT_BM_L1_W_PREFETCH_ADDR;
            } else {
                noc_read_async(g_cfg.dram_coord[t & 7u], ld.out_dram_addr + (t >> 3) * out_half_bytes, stage,
                               out_half_bytes, 0u);
                noc_wait_id(NOC0_BASE, 0u);
            }
            const uint32_t owner_h = (blk * 2u) % nh;
            const uint32_t lidx = (nh >= 80u) ? half : ((blk - b0) * 2u + half);
            const uint32_t dst_p = half_parts + lidx * part_b;
            const uint32_t out_dst = (owner_h == h) ? dst_p : TT_BM_L1_SCRATCH_ADDR;
            if (owner_h != h)
                noc_wait_wr_sent(NOC0_BASE, 0u);
            if (g_cfg.num_chips == 1u) {
                gdn_out_proj_1chip(stage, half, out_half_k, head_g_bytes, out_dst, part_gstride, rows, row1);
            } else {
                const uint32_t c0 = half * 2u, c1 = half * 2u + 1u;
                mvmul_setup(TT_Q38_WFMT_BFP8, 96u, TT_BM_L1_SUB_BUF_ADDR + c0 * head_stride, true, row1);
                for (uint32_t g = 0u; g < ng; ++g) {
                    mvmul_strip_2seg_lofi(stage, TT_BM_L1_SUB_BUF_ADDR + c0 * head_stride + g * head_g_bytes,
                                          TT_BM_L1_SUB_BUF_ADDR + c1 * head_stride + g * head_g_bytes,
                                          out_dst + g * part_gstride, 96u, row1);
                }
            }
            if (owner_h != h) {
                post_sequenced(g_cfg.helper_coords[owner_h], dst_p, out_dst, part_b,
                               TT_BM_L1_HANDOFF_ADDR + (blk - b0) * 16u, seq_tag);
            }
        }
        for (uint32_t blk = b0; blk < b1; ++blk) {
            if (((blk * 2u) % nh) != h)
                continue;
            if (((blk * 2u + 1u) % nh) != h)
                wait_exact(TT_BM_L1_HANDOFF_ADDR + (blk - b0) * 16u, seq_tag);
            const uint32_t out_l1 = TT_BM_L1_SCRATCH_ADDR + 0x0D000u;
            noc_wait_wr_sent(NOC0_BASE, 0u);
            if (g_cfg.is_silicon)
                noc_wait_wr_sent(NOC1_BASE, 0u);
            const uint32_t lbase = (nh >= 80u) ? 0u : ((blk - b0) * 2u);
            if (!row1) {
                bm_sfpu_sum_parts_bf16(half_parts + lbase * part_b, half_parts + (lbase + 1u) * part_b, 0u, out_l1,
                                       ng * 2u, rows, ng);
            } else {
                const auto *p0 = (const float *)(half_parts + lbase * part_b);
                const auto *p1 = (const float *)(half_parts + (lbase + 1u) * part_b);
                auto *op = (uint16_t *)out_l1;
                for (uint32_t i = 0u; i < 16u; ++i)
                    op[i] = q38_f32_to_bf16(p0[i] + p1[i]);
                FENCE_L1();
            }
            const uint32_t noc = (g_cfg.is_silicon && (blk & 1u)) ? NOC1_BASE : NOC0_BASE;
            for (uint32_t g = 0u; g + 1u < ng; ++g) {
                noc_write_1_on(noc, g_cfg.root_noc0,
                               out_dst_root + g_cfg.chip_idx * out_stride + g * out_chip_g_b + blk * out_blk_b,
                               out_l1 + g * out_blk_b, out_blk_b, 0u);
            }
            post_sequenced_on(noc, g_cfg.root_noc0,
                              out_dst_root + g_cfg.chip_idx * out_stride + (ng - 1u) * out_chip_g_b + blk * out_blk_b,
                              out_l1 + (ng - 1u) * out_blk_b, out_blk_b, TT_BM_L1_ROUND_SEQ_ADDR + blk * 16u, r_out);
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void
gdn_helper_proj_conv(const BmLayerDesc &ld, const BmCmd &cmd, uint32_t rows, uint32_t B, uint32_t R_u, bool row1,
                     bool use_l1_gdn, bool save_ckpt, bool prefetched_proj, bool l1_conv_w, uint32_t r_proj) {
    constexpr uint32_t kProjSb = TT_Q38_DIM * 17u;
    const uint32_t h = g_cfg.helper_idx;
    const uint32_t nh = g_cfg.num_helpers;
    // Balanced 112-helper proj schedule: helpers 0..47 do ONLY 2 conv strips (s=h, h+112 -> 0 non-conv strips!),
    // helpers 48..111 do 1 conv strip (s=h) + 1..2 non-conv strips (160..257)! Strip 0 is ALWAYS s=h (matches
    // GR_PF_PROJ!).
    const bool bal112 = (nh == 112u && ld.proj_strips == 258u);
    uint32_t my_strips[40];
    uint32_t p_cnt = 0u, conv_cnt = 0u;
    if (bal112) {
        my_strips[p_cnt++] = h;
        conv_cnt = 1u;
        if (h < 48u) {
            my_strips[p_cnt++] = h + 112u;
            conv_cnt = 2u;
        } else {
            my_strips[p_cnt++] = 160u + (h - 48u);
            if (h < 82u)
                my_strips[p_cnt++] = 224u + (h - 48u);
        }
    } else {
        for (uint32_t s = h; s < ld.proj_strips; s += nh) {
            my_strips[p_cnt++] = s;
            if (s < 160u)
                ++conv_cnt;
        }
    }
    // L1-resident conv_hist for BOTH B=1 (`GDN_CONV` @ 0x168000, 14 KB) AND B>1 (`0x14D000..0x168000`, 108 KB!)
    // on 112-helper silicon -> ZERO DRAM conv_hist reads/writes on 8x1, 4x5, 8x4!
    constexpr uint32_t kGdnConvB8L1Addr =
        TT_BM_L1_GDN_CONV_B8_ADDR; // 36L x 2 strips x 8 users x 192 B = 110,592 B -> ends at 0x168000!
    const bool use_l1_conv = use_l1_gdn || (nh >= 112u);
    auto conv_l1_addr = [&](uint32_t strip_i, uint32_t uslot) -> uint32_t {
        if (use_l1_gdn) {
            return TT_BM_L1_GDN_CONV_ADDR + (ld.sub_idx * 2u + strip_i) * 192u;
        }
        return kGdnConvB8L1Addr + ((ld.sub_idx * 2u + strip_i) * 8u + uslot) * 192u;
    };
    const bool use_l1_cw = l1_conv_w && (nh >= 112u);
    const uint32_t cw_tmp_base = TT_BM_L1_SCRATCH_ADDR + 0x18000u;
    const uint32_t hist_tmp = TT_BM_L1_SCRATCH_ADDR + 0x1A000u; // 2 x B x 192 B
    if (conv_cnt > 0u && !use_l1_cw) {
        uint32_t infl = 0u;
        for (uint32_t i = 0u; i < conv_cnt; ++i) {
            const uint32_t s = my_strips[i];
            noc_read_async(g_cfg.dram_coord[s & 7u], ld.gdn_conv_w_addr + (s >> 3) * 128u, cw_tmp_base + i * 128u, 128u,
                           ID_SYNC);
            if (++infl == 8u) {
                noc_wait_id(NOC0_BASE, ID_SYNC);
                infl = 0u;
            }
        }
    }
    // Move conv_hist prefetch AFTER mvmul loop so 192 B reads never contend with 43.5 KB proj weight reads on NOC0!
    // 1. Single-read proj(258 strips): run ALL mvmuls back-to-back (zero mvmul_setup reloads!),
    //    then run batched 32-lane SFPU conv1d + SiLU over conv_cnt strips!
    if (p_cnt > 0u) {
        mvmul_setup(TT_Q38_WFMT_BFP8, TT_Q38_DIM / 16u, TT_BM_L1_X_ACT_ADDR, false, row1);
        if (!prefetched_proj) {
            const uint32_t s0 = my_strips[0];
            noc_read_async(g_cfg.dram_coord[s0 & 7u], ld.proj_dram_addr + (s0 >> 3) * kProjSb, TT_BM_L1_W_STAGE_ADDR,
                           kProjSb, 0u);
        }
        if (p_cnt > 1u) {
            const uint32_t s1 = my_strips[1];
            noc_read_async(g_cfg.dram_coord[s1 & 7u], ld.proj_dram_addr + (s1 >> 3) * kProjSb,
                           TT_BM_L1_W_STAGE_ADDR + TT_BM_W_SLOT_STRIDE, kProjSb, 1u);
        }
        const uint32_t out_gstride = row1 ? 32u : 256u;
        const uint32_t conv_out_base = TT_BM_L1_SCRATCH_ADDR + 0x04000u; // up to 32 strips x 1024 B
        const uint32_t w_dup_l1 = TT_BM_L1_SCRATCH_ADDR + 0x0C000u;      // 1024 B (4 taps x 4 rows x 16 F32)
        const uint32_t seq_all_l1 = TT_BM_L1_SCRATCH_ADDR + 0x0C400u;    // 2 x 8 x 768 B = 12 KB double-buffered!
        const uint32_t pack_tmp_l1 = TT_BM_L1_SCRATCH_ADDR + 0x0F800u;   // 1024 B
        const uint32_t u_blks = (R_u <= 4u) ? 1u : 2u;
        const uint32_t wr_noc = g_cfg.is_silicon ? NOC1_BASE : NOC0_BASE;
        const uint32_t wr_me = g_cfg.is_silicon ? g_my_noc1 : g_my_noc0;
        const bool overlap_conv0 = bal112 && use_l1_conv && use_l1_cw && (conv_cnt >= 1u) && (p_cnt >= 2u);

        // Inline SFPU 4-tap conv1d + SiLU for ONE conv strip `i` (overlaps strip 0's conv 100% with strip 1 DRAM read!)
        auto run_one_conv = [&](uint32_t i, bool do_sfpu_setup) __attribute__((noinline, optimize("Os"))) {
            const uint32_t s = my_strips[i];
            const uint32_t c_slot = i & 1u;
            const uint32_t out_l1 = conv_out_base + i * 1024u;
            const uint32_t cw_addr =
                use_l1_cw ? (TT_BM_L1_GDN_CW_ADDR + (ld.sub_idx * 2u + i) * 128u) : (cw_tmp_base + i * 128u);
            const auto *cw = (const uint16_t *)cw_addr;
            if (i >= 2u) {
                noc_wait_id(wr_noc, 6u + c_slot);
                if (save_ckpt && ld.aux_ckpt_addr != 0u)
                    noc_wait_id(wr_noc, 8u + c_slot);
            }
            if (!use_l1_conv) {
                noc_wait_id(NOC0_BASE, 10u + c_slot);
                FENCE();
            }
            if (do_sfpu_setup)
                sfpu_setup_f32(true);
            auto *wu = (uint32_t *)w_dup_l1;
            for (uint32_t l = 0u; l < 16u; ++l) {
                const uint32_t w0 = uint32_t(cw[l * 4u + 0u]) << 16;
                const uint32_t w1 = uint32_t(cw[l * 4u + 1u]) << 16;
                const uint32_t w2 = uint32_t(cw[l * 4u + 2u]) << 16;
                const uint32_t w3 = uint32_t(cw[l * 4u + 3u]) << 16;
                wu[0u + l] = wu[16u + l] = wu[32u + l] = wu[48u + l] = w0;
                wu[64u + l] = wu[80u + l] = wu[96u + l] = wu[112u + l] = w1;
                wu[128u + l] = wu[144u + l] = wu[160u + l] = wu[176u + l] = w2;
                wu[192u + l] = wu[208u + l] = wu[224u + l] = wu[240u + l] = w3;
            }
            FENCE_L1();
            sfpu_unpack_f32(w_dup_l1, 4u, 24u);
            wait_tensix(WAIT_UNPACK0);

            const uint32_t seq_slot_base = seq_all_l1 + c_slot * 6144u;
            if (R_u == 1u) {
                gdn_conv_r1_path(ld, cmd, B, s, i, c_slot, use_l1_conv, use_l1_gdn, hist_tmp, seq_slot_base, out_l1,
                                 wr_noc);
            } else {
                uint32_t ck_infl = 0u;
                for (uint32_t u = 0u; u < B; ++u) {
                    const uint32_t seq_u = seq_slot_base + u * 768u;
                    auto *su = (uint32_t *)seq_u;
                    const uint32_t hist_addr =
                        use_l1_conv ? conv_l1_addr(i, cmd.user_slot[u]) : (hist_tmp + c_slot * 1536u + u * 192u);
                    const auto *hu = (const uint32_t *)hist_addr;
                    for (uint32_t w = 0u; w < 48u; ++w)
                        su[w] = hu[w];
                    for (uint32_t t = 0u; t < R_u; ++t) {
                        const auto *qkv = (const uint16_t *)(out_l1 + (u * R_u + t) * 32u);
                        uint32_t *dst_row = su + (3u + t) * 16u;
                        for (uint32_t l = 0u; l < 16u; ++l)
                            dst_row[l] = uint32_t(qkv[l]) << 16;
                    }
                    FENCE_L1();
                    gdn_sfpu_conv4_silu_4rows(seq_u, seq_u + 64u, seq_u + 128u, seq_u + 192u, 40u + u * u_blks * 4u);
                    if (R_u > 4u) {
                        gdn_sfpu_conv4_silu_4rows(seq_u + 256u, seq_u + 320u, seq_u + 384u, seq_u + 448u,
                                                  40u + u * u_blks * 4u + 4u);
                    }
                    if (use_l1_conv) {
                        // Async NOC1 self-DMA updates L1 conv_hist in 0 BRISC cycles while SFPU runs!
                        noc_write_async_on(wr_noc, wr_me, hist_addr, seq_u + R_u * 64u, 192u, 6u + c_slot);
                    } else {
                        noc_write_async_on(wr_noc, g_cfg.dram_coord[s & 7u],
                                           ld.aux_state_addr + cmd.user_slot[u] * ld.aux_slot_stride + (s >> 3) * 192u,
                                           seq_u + R_u * 64u, 192u, 6u + c_slot);
                    }
                    if (save_ckpt && ld.aux_ckpt_addr != 0u && !overlap_conv0) {
                        for (uint32_t t = 0u; t + 1u < R_u && t < 4u; ++t) {
                            noc_write_async_on(wr_noc, g_cfg.dram_coord[s & 7u],
                                               ld.aux_ckpt_addr + (cmd.user_slot[u] * 4u + t) * ld.aux_slot_stride +
                                                   (s >> 3) * 192u,
                                               seq_u + (t + 1u) * 64u, 192u, 8u + c_slot);
                            if (++ck_infl == 8u) {
                                noc_wait_id(wr_noc, 8u + c_slot);
                                ck_infl = 0u;
                            }
                        }
                    }
                }
                if (R_u == 4u || B == 1u) {
                    sfpu_pack_blocks(40u, B * u_blks, out_l1);
                } else {
                    sfpu_pack_blocks(40u, B * u_blks, pack_tmp_l1);
                    FENCE();
                    for (uint32_t u = 0u; u < B; ++u) {
                        const auto *sp = (const uint32_t *)(pack_tmp_l1 + u * u_blks * 128u);
                        auto *dp = (uint32_t *)(out_l1 + u * R_u * 32u);
                        for (uint32_t w = 0u; w < R_u * 8u; ++w)
                            dp[w] = sp[w];
                    }
                }
            }
            FENCE_L1();
            round_contribute(out_l1, TT_BM_L1_SUB_BUF_ADDR + s * (rows * 32u), rows * 32u, s, r_proj);
            if (!use_l1_conv && i + 2u < conv_cnt) {
                const uint32_t sn = my_strips[i + 2u];
                for (uint32_t u = 0u; u < B; ++u) {
                    noc_read_async(g_cfg.dram_coord[sn & 7u],
                                   ld.aux_state_addr + cmd.user_slot[u] * ld.aux_slot_stride + (sn >> 3) * 192u,
                                   hist_tmp + c_slot * 1536u + u * 192u, 192u, 10u + c_slot);
                }
            }
        };

        // On 112-helper silicon with L1 conv_hist + L1 conv_w: overlap strip 0's conv1d+SiLU 100% with strip 1's DRAM
        // read!
        uint32_t nc_idx = 0u;
        for (uint32_t i = 0u; i < p_cnt; ++i) {
            const uint32_t s = my_strips[i];
            const uint32_t slot = i & 1u;
            uint32_t stage = TT_BM_L1_W_STAGE_ADDR + slot * TT_BM_W_SLOT_STRIDE;
            if (i == 0u && prefetched_proj) {
                noc_wait_id(NOC0_BASE, ID_PREFETCH);
                stage = TT_BM_L1_W_PREFETCH_ADDR;
            } else {
                noc_wait_id(NOC0_BASE, slot);
            }
            uint32_t nc = 0u, na = 0u, nb = 0u, nslot = slot;
            if (i + 2u < p_cnt) {
                const uint32_t ns = my_strips[i + 2u];
                nc = g_cfg.dram_coord[ns & 7u];
                na = ld.proj_dram_addr + (ns >> 3) * kProjSb;
                nb = kProjSb;
                if (i == 0u && prefetched_proj) {
                    nslot = 0u;
                }
            }
            const bool is_conv = (s < 160u);
            const uint32_t out_l1 =
                is_conv ? (conv_out_base + i * 1024u) : (TT_BM_L1_SCRATCH_ADDR + (nc_idx++ & 3u) * 1024u);
            if (!is_conv && nc_idx > 4u) {
                noc_wait_wr_sent(NOC0_BASE, 0u);
                if (g_cfg.is_silicon) {
                    noc_wait_wr_sent(NOC1_BASE, 0u);
                }
            }
            if (i == 0u && prefetched_proj && nb != 0u) {
                mvmul_strip_groups<false>(stage, TT_BM_L1_X_ACT_ADDR, TT_BM_X_GROUP_STRIDE, out_l1, out_gstride,
                                          TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP8, rows);
                noc_read_async(nc, na, TT_BM_L1_W_STAGE_ADDR, nb, 0u);
            } else {
                mvmul_strip_groups<false>(stage, TT_BM_L1_X_ACT_ADDR, TT_BM_X_GROUP_STRIDE, out_l1, out_gstride,
                                          TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP8, rows, nc, na, nb, nslot);
            }
            if (!is_conv) {
                round_contribute(out_l1, TT_BM_L1_SUB_BUF_ADDR + s * (rows * 32u), rows * 32u, s, r_proj);
            } else if (overlap_conv0 && i == 0u) {
                // Immediately run conv 0 while strip 1 (43.5 KB) is streaming from DRAM over NOC0!
                run_one_conv(0u, true);
                TTI_SETADC(1u, 0u, 2u, 0u);
                mvmul_setup(TT_Q38_WFMT_BFP8, TT_Q38_DIM / 16u, TT_BM_L1_X_ACT_ADDR, false, row1);
            }
        }
        const uint32_t conv_start = overlap_conv0 ? 1u : 0u;
        if (conv_start < conv_cnt) {
            if (!use_l1_cw)
                noc_wait_id(NOC0_BASE, ID_SYNC);
            if (!use_l1_conv) {
                for (uint32_t ci = 0u; ci < 2u && ci < conv_cnt; ++ci) {
                    const uint32_t sc = my_strips[ci];
                    for (uint32_t u = 0u; u < B; ++u) {
                        noc_read_async(g_cfg.dram_coord[sc & 7u],
                                       ld.aux_state_addr + cmd.user_slot[u] * ld.aux_slot_stride + (sc >> 3) * 192u,
                                       hist_tmp + ci * 1536u + u * 192u, 192u, 10u + ci);
                    }
                }
            }
            sfpu_setup_f32(true);
            for (uint32_t i = conv_start; i < conv_cnt; ++i)
                run_one_conv(i, false);
            TTI_SETADC(1u, 0u, 2u, 0u);
        }
        if (conv_cnt > 0u) {
            if (overlap_conv0 && save_ckpt && ld.aux_ckpt_addr != 0u && R_u > 1u) {
                // Pure-write burst AFTER all proj MVMUL DRAM reads finish -> ZERO GDDR6 R/W turnaround thrashing!
                uint32_t ck_infl = 0u;
                for (uint32_t i = 0u; i < conv_cnt; ++i) {
                    const uint32_t s = my_strips[i];
                    const uint32_t seq_slot_base = seq_all_l1 + (i & 1u) * 6144u;
                    for (uint32_t u = 0u; u < B; ++u) {
                        const uint32_t seq_u = seq_slot_base + u * 768u;
                        for (uint32_t t = 0u; t + 1u < R_u && t < 4u; ++t) {
                            noc_write_async_on(wr_noc, g_cfg.dram_coord[s & 7u],
                                               ld.aux_ckpt_addr + (cmd.user_slot[u] * 4u + t) * ld.aux_slot_stride +
                                                   (s >> 3) * 192u,
                                               seq_u + (t + 1u) * 64u, 192u, 8u);
                            if (++ck_infl == 8u) {
                                noc_wait_id(wr_noc, 8u);
                                ck_infl = 0u;
                            }
                        }
                    }
                }
            }
            noc_wait_id(wr_noc, 6u);
            noc_wait_id(wr_noc, 7u);
            if (save_ckpt && ld.aux_ckpt_addr != 0u) {
                if (overlap_conv0) {
                    // Drain local L1 read of seq_all_l1 only; full DRAM ACK on ID 8 drains at end of run_gdn_step!
                    noc_wait_wr_sent(wr_noc, 8u);
                } else {
                    noc_wait_id(wr_noc, 8u);
                    noc_wait_id(wr_noc, 9u);
                }
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void gdn_helper_qk_prenorm(uint32_t h, uint32_t nh, uint32_t rows,
                                                                         uint32_t kParamOff, uint32_t kGdnKqNormOff,
                                                                         uint32_t kGdnAbOff, uint32_t r_qk) {
    const auto *a_log = (const float *)(TT_BM_L1_SUB_BUF_ADDR + kParamOff);
    const auto *dt_bias = (const float *)(TT_BM_L1_SUB_BUF_ADDR + kParamOff + 48u);
    const uint32_t kq_buf = TT_BM_L1_SCRATCH_ADDR + 0x02000u;
    const uint32_t red_l1 = TT_BM_L1_SCRATCH_ADDR + 0x03000u;
    const uint32_t kq_out = TT_BM_L1_SCRATCH_ADDR + 0x03400u;
    const uint32_t ab_out = TT_BM_L1_SCRATCH_ADDR + 0x03800u;
    const uint32_t n_jobs = rows * 4u;
    const bool par_ab = (nh >= n_jobs * 2u);
    const uint32_t tot_slots = par_ab ? (n_jobs * 2u) : n_jobs;
    bool qk_sfpu_init = false;
    for (uint32_t slot = h; slot < tot_slots; slot += nh) {
        const bool only_ab = par_ab && (slot >= n_jobs);
        const uint32_t job = only_ab ? (slot - n_jobs) : slot;
        const uint32_t r = job >> 2, qkh = job & 3u;
        const uint32_t noc = (g_cfg.is_silicon && (job & 1u)) ? NOC1_BASE : NOC0_BASE;
        if (!only_ab) {
            if (!qk_sfpu_init) {
                sfpu_setup_f32(false);
                qk_sfpu_init = true;
            }
            gdn_gather_128_bf16(32u + qkh * 8u, r, rows, kq_buf);
            gdn_gather_128_bf16(qkh * 8u, r, rows, kq_buf + 256u);
            FENCE_L1();
            if (slot >= nh) {
                noc_wait_wr_sent(NOC0_BASE, 0u);
                if (g_cfg.is_silicon)
                    noc_wait_wr_sent(NOC1_BASE, 0u);
            }
            gdn_sfpu_prenorm_kq(kq_buf, red_l1, kq_out);
            FENCE();
            if (par_ab) {
                post_sequenced_on(noc, g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + kGdnKqNormOff + job * 1024u, kq_out,
                                  1024u, TT_BM_L1_ROUND_SEQ_ADDR + slot * 16u, r_qk);
                continue;
            }
            noc_write_async_on(noc, g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + kGdnKqNormOff + job * 1024u, kq_out, 1024u,
                               0u);
        }
        auto *ab = (float *)ab_out;
        const auto *a_st = (const uint16_t *)(TT_BM_L1_SUB_BUF_ADDR + (256u * rows + r) * 32u);
        const auto *b_st = (const uint16_t *)(TT_BM_L1_SUB_BUF_ADDR + (257u * rows + r) * 32u);
        for (uint32_t j = 0u; j < 3u; ++j) {
            const uint32_t vh = qkh * 3u + j;
            ab[j * 2u + 0u] = q38_expm1f(-q38_expf(a_log[vh]) * q38_softplus(q38_bf16_to_f32(a_st[vh]) + dt_bias[vh]));
            ab[j * 2u + 1u] = q38_sigmoid(q38_bf16_to_f32(b_st[vh]));
        }
        FENCE_L1();
        post_sequenced_on(noc, g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + kGdnAbOff + job * 32u, ab_out, 32u,
                          TT_BM_L1_ROUND_SEQ_ADDR + slot * 16u, r_qk);
    }
}

struct GdnSliceTask {
    uint8_t u;
    uint8_t sl;
    uint16_t l1_slot;
};

[[gnu::noinline, gnu::optimize("Os")]] static uint32_t gdn_build_tasks_os(uint32_t h, uint32_t nh, uint32_t B, bool use_l1_gdn, bool by_ch,
                                                     uint32_t first_gs, uint32_t sub_cnt, GdnSliceTask *tasks) {
    uint32_t n_tasks = 0u;
    const uint32_t total_ch_vh = B * TT_Q38_GDN_V_HEADS;
    if (use_l1_gdn) {
        const uint32_t rem0 = (h + nh - (first_gs % nh)) % nh;
        for (uint32_t sl = rem0; sl < TT_Q38_GDN_SLICES && n_tasks < 128u; sl += nh)
            tasks[n_tasks++] = {0u, uint8_t(sl), uint16_t((first_gs + sl) / nh)};
    } else if (by_ch) {
        const uint32_t ch = h & 7u, sub = h >> 3;
        for (uint32_t ct = sub; ct < total_ch_vh && n_tasks < 128u; ct += sub_cnt) {
            const uint32_t u = ct / TT_Q38_GDN_V_HEADS;
            const uint32_t vh = ct - u * TT_Q38_GDN_V_HEADS;
            tasks[n_tasks++] = {uint8_t(u), uint8_t((vh << 3) | ch), 0xFFFFu};
        }
    } else {
        const uint32_t total_sl = B * TT_Q38_GDN_SLICES;
        for (uint32_t idx = h; idx < total_sl && n_tasks < 128u; idx += nh) {
            const uint32_t u = idx / TT_Q38_GDN_SLICES;
            const uint32_t sl = idx - u * TT_Q38_GDN_SLICES;
            tasks[n_tasks++] = {uint8_t(u), uint8_t(sl), 0xFFFFu};
        }
    }
    return n_tasks;
}

[[gnu::noinline, gnu::optimize("Os")]] static void
gdn_write_replay_pkt_os(uint32_t wr_noc, uint32_t cb, uint32_t ck1_addr, uint32_t rp_l1, uint32_t R_u,
                        const uint32_t *kq_addrs, const uint16_t (*v_all)[16], const float *am1, const float *beta) {
    const uint32_t n_ck = (R_u - 1u < 4u) ? (R_u - 1u) : 4u;
    auto *rp = (GdnReplayPkt *)rp_l1;
    for (uint32_t t = 0u; t < n_ck; ++t) {
        const auto *ks = (const uint32_t *)kq_addrs[t];
        auto *kd = (uint32_t *)rp->k_norm[t];
        for (uint32_t w = 0u; w < 128u; ++w)
            kd[w] = ks[w];
        for (uint32_t l = 0u; l < 16u; ++l)
            rp->v[t][l] = v_all[t][l];
        rp->am1[t] = am1[t];
        rp->beta[t] = beta[t];
    }
    FENCE_L1();
    noc_write_1_on(wr_noc, g_cfg.dram_coord[cb], ck1_addr, rp_l1, sizeof(GdnReplayPkt), 9u);
}

[[gnu::noinline]] static void
gdn_run_owned_head_os(uint32_t u, uint32_t vh, uint32_t h, uint32_t nh, uint32_t rows, uint32_t R_u, bool row1,
                      bool use_l1_gdn, bool by_ch, uint32_t first_gs, uint32_t sub_cnt, uint32_t kParamOff,
                      uint32_t head_o_base, uint32_t head_sq_base, uint32_t head_g_bytes, uint32_t head_stride,
                      uint32_t r_heads, bool &head_sfpu_ready) {
    const uint32_t ct = u * TT_Q38_GDN_V_HEADS + vh;
    const uint32_t lslot = use_l1_gdn ? 0u : (ct / nh);
    const uint32_t sub_ct = by_ch ? (ct % sub_cnt) : 0u;
    const uint32_t ho_stride = R_u * 512u;
    const uint32_t hsq_stride = 8u * 32u;
    const uint32_t z_tmp = TT_BM_L1_SCRATCH_ADDR + 0x0D000u;
    const uint32_t out_tmp = TT_BM_L1_SCRATCH_ADDR + 0x0D800u;
    bool z_pre = false;
    if (use_l1_gdn) {
        if (!head_sfpu_ready) {
            sfpu_setup_f32(true);
            sfpu_unpack_bf16_to_dst(TT_BM_L1_SUB_BUF_ADDR + kParamOff + 96u, 128u, 80u);
            head_sfpu_ready = true;
        }
        for (uint32_t t = 0u; t < R_u; ++t)
            gdn_gather_128_bf16(160u + vh * 8u, u * R_u + t, rows, z_tmp + t * 256u);
        FENCE_L1();
        sfpu_unpack_bf16_to_dst(z_tmp, R_u * 128u, 40u);
        z_pre = true;
    }
    for (uint32_t cb = 0u; cb < 8u; ++cb) {
        const uint32_t sl_owner = use_l1_gdn
                                      ? ((first_gs + vh * 8u + cb) % nh)
                                      : (by_ch ? (sub_ct * 8u + cb) : ((u * TT_Q38_GDN_SLICES + vh * 8u + cb) % nh));
        if (sl_owner != h)
            wait_exact(TT_BM_L1_HANDOFF_ADDR + (lslot * 8u + cb) * 16u, r_heads);
    }
    if (!head_sfpu_ready) {
        sfpu_setup_f32(true);
        sfpu_unpack_bf16_to_dst(TT_BM_L1_SUB_BUF_ADDR + kParamOff + 96u, 128u, 80u);
        head_sfpu_ready = true;
    }
    if (!z_pre) {
        for (uint32_t t = 0u; t < R_u; ++t)
            gdn_gather_128_bf16(160u + vh * 8u, u * R_u + t, rows, z_tmp + t * 256u);
    }
    float ir_vec[TT_BM_MAX_MTP_K + 1u];
    for (uint32_t t = 0u; t < R_u; ++t) {
        float tot_sq = 0.0f;
        for (uint32_t cb = 0u; cb < 8u; ++cb)
            tot_sq += *(const float *)(head_sq_base + lslot * hsq_stride + cb * 32u + t * 4u);
        ir_vec[t] = q38_rsqrtf(tot_sq * (1.0f / 128.0f) + kRmsEps);
    }
    const uint32_t noc = (g_cfg.is_silicon && (ct & 1u)) ? NOC1_BASE : NOC0_BASE;
    noc_wait_wr_sent(NOC0_BASE, 0u);
    if (g_cfg.is_silicon)
        noc_wait_wr_sent(NOC1_BASE, 0u);
    FENCE();
    sfpu_gdn_norm_gate_multi(head_o_base + lslot * ho_stride, z_tmp, ir_vec, R_u, out_tmp, z_pre);
    FENCE();
    if (row1) {
        round_contribute(out_tmp, TT_BM_L1_SUB_BUF_ADDR + g_cfg.chip_idx * head_stride + vh * 256u, 256u, ct, r_heads);
    } else {
        uint32_t infl_w = 0u;
        for (uint32_t t = 0u; t < R_u; ++t) {
            const uint32_t r = u * R_u + t, g = r >> 3, lr = r & 7u;
            const uint32_t o256 = out_tmp + t * 256u;
            const uint32_t dst_g = TT_BM_L1_SUB_BUF_ADDR + g_cfg.chip_idx * head_stride + g * head_g_bytes;
            for (uint32_t kt = 0u; kt < 8u; ++kt) {
                const bool last_w = (t + 1u == R_u) && (kt == 7u);
                const uint32_t d_addr = dst_g + (vh * 8u + kt) * 256u + lr * 32u;
                if (last_w) {
                    post_sequenced_on(noc, g_cfg.root_noc0, d_addr, o256 + kt * 32u, 32u,
                                      TT_BM_L1_ROUND_SEQ_ADDR + ct * 16u, r_heads);
                } else {
                    if (infl_w == 8u) {
                        noc_wait_wr_sent(noc, 0u);
                        infl_w = 0u;
                    }
                    noc_write_1_on(noc, g_cfg.root_noc0, d_addr, o256 + kt * 32u, 32u, 0u);
                    ++infl_w;
                }
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_gdn_step(const BmLayerDesc &ld, const BmCmd &cmd, bool prefetched_proj,
                                           bool l1_conv_w = false, const BmGrDesc *next_gr = nullptr) {
    const uint32_t r_proj = ++g_round;
    const uint32_t r_qk = ++g_round;
    const uint32_t r_heads = ++g_round;
    const uint32_t r_out = g_round + 1u;
    g_round += 4u; // Reserve 4 real round IDs for up to 4 x 40-block chunks on 1-chip!

    const uint32_t rows = cmd.rows;
    const uint32_t B = cmd.batch_size;
    const uint32_t R_u = cmd.rows_per_u;
    const bool row1 = (rows == 1u);
    const uint32_t ng = row1 ? 1u : ((rows + 7u) >> 3);
    const bool use_l1_gdn = (B == 1u) && ((cmd.flags & TT_BM_FLAG_L1_GDN) != 0u) && (g_cfg.num_helpers >= 112u);
    const bool save_ckpt = ((cmd.flags & TT_BM_FLAG_SAVE_CKPT) != 0u) && (R_u > 1u) && (ld.state_ckpt_addr != 0u);

    const uint32_t blocks = 160u / g_cfg.num_chips;
    const uint32_t out_tasks = blocks * 2u;
    const uint32_t out_half_k = (g_cfg.num_chips * TT_Q38_GDN_V_DIM) / 2u;
    const uint32_t out_half_bytes = out_half_k * 17u;
    constexpr uint32_t kParamOff = 0x44000u;                 // strictly above 258 * 32 * 32 B = 0x40800!
    constexpr uint32_t kGdnKqNormOff = 0x45000u;             // rows * 4 * 1024 B (<= 128 KB)
    const uint32_t kGdnAbOff = kGdnKqNormOff + rows * 4096u; // contiguous right after KqNorm -> 1 single mcast!

    const uint32_t head_g_bytes = row1 ? (TT_Q38_GDN_V_HEADS * 256u) : (TT_Q38_GDN_V_HEADS * 2048u); // 3072 or 24576 B!
    const uint32_t head_stride = ng * head_g_bytes; // exact multiple of 256 B (<= 98304 B/chip -> 384 KB total!)
    const uint32_t out_blk_b = row1 ? 32u : 256u;
    const uint32_t out_chip_g_b = blocks * out_blk_b;
    const uint32_t out_stride = ng * out_chip_g_b;

    if (g_cfg.is_lead) {
        gdn_root_lead(ld, rows, B, row1, ng, blocks, head_g_bytes, head_stride, out_chip_g_b, out_stride, r_proj, r_qk,
                      r_heads, r_out);
        return;
    }

    const uint32_t h = g_cfg.helper_idx;
    const uint32_t nh = g_cfg.num_helpers;
    gdn_helper_proj_conv(ld, cmd, rows, B, R_u, row1, use_l1_gdn, save_ckpt, prefetched_proj, l1_conv_w, r_proj);
    wait_round(r_proj);

    // 1b. Pre-normalize [k_norm, q_norm] + [am1, beta] ONCE per (row, qkh) across all helpers (eliminates 24x work!)
    //     Overlaps out_proj + first 2 DRAM GDN state reads right across r_qk!
    gdn_helper_qk_prenorm(h, nh, rows, kParamOff, kGdnKqNormOff, kGdnAbOff, r_qk);
    const bool by_ch = (!use_l1_gdn) && (nh >= 64u && (nh % 8u) == 0u);
    const uint32_t sub_cnt = nh >> 3;
    const uint32_t first_gs = ld.sub_idx * TT_Q38_GDN_SLICES;
    const uint32_t red_l1 = TT_BM_L1_SCRATCH_ADDR + 0x03000u;

    // Head accumulation layout on head owner `(u, vh)`:
    // Put 16 of the 96 head norms on 6-slice helpers h=96..111 (`(96 + ...) % nh`) for better load balance!
    const uint32_t head_o_base = TT_BM_L1_SCRATCH_ADDR + 0x10000u;
    const uint32_t head_sq_base = TT_BM_L1_SCRATCH_ADDR + 0x1E000u;
    const uint32_t ckpt_l1 = TT_BM_L1_SCRATCH_ADDR + 0x04000u; // 4 x 8 KB ring [0x04000..0x0C000) -> 0 wait on 1x5!
    const uint32_t st_dram_base =
        TT_BM_L1_SCRATCH_ADDR + 0x20000u; // B>1 silicon: up to 8 x 8 KB = 64 KB pure R/W burst!
    const uint32_t wr_noc = g_cfg.is_silicon ? NOC1_BASE : NOC0_BASE;

    // On B==1 L1-resident (`use_l1_gdn`, 96 slices on 112 helpers): place all 12 head owners on the 12 IDLE helpers
    // `(first_gs + 96 + vh) % nh`! Zero overlap with slice helpers -> pre-unpack norm_w + z_tmp while slices run!
    auto head_owner = [&](uint32_t u, uint32_t vh) -> uint32_t {
        return use_l1_gdn ? ((first_gs + TT_Q38_GDN_SLICES + vh) % nh) : ((u * TT_Q38_GDN_V_HEADS + vh) % nh);
    };
    auto head_local_slot = [&](uint32_t u, uint32_t vh) -> uint32_t {
        return use_l1_gdn ? 0u : ((u * TT_Q38_GDN_V_HEADS + vh) / nh);
    };

    // Strided per-channel ct assignment (full GDDR6 bank-group parallelism!) + out_proj first + 2-deep sliding pure
    // reads!
    bool prefetched_out = false;
    if (h < out_tasks) {
        noc_read_async(g_cfg.dram_coord[h & 7u], ld.out_dram_addr + (h >> 3) * out_half_bytes, TT_BM_L1_W_PREFETCH_ADDR,
                       out_half_bytes, ID_PREFETCH);
        prefetched_out = true;
    }
    GdnSliceTask tasks[128];
    const uint32_t total_ch_vh = B * TT_Q38_GDN_V_HEADS;
    const uint32_t n_tasks = gdn_build_tasks_os(h, nh, B, use_l1_gdn, by_ch, first_gs, sub_cnt, tasks);

    static constexpr uint8_t kGdnRdIds[8] = {7u, 8u, 9u, 10u, 11u, 13u, 14u, 15u};
    const bool pure_rw_burst = (!use_l1_gdn) && (nh >= 80u) && (n_tasks > 0u) && (n_tasks <= 8u);
    const uint32_t gdn_rd_noc = (g_cfg.is_silicon && by_ch && ((h >> 3) & 1u)) ? NOC1_BASE : NOC0_BASE;
    auto task_dram_addr = [&](uint32_t idx) -> uint32_t {
        const uint32_t u = tasks[idx].u, vh = tasks[idx].sl >> 3;
        return ld.state_addr + cmd.user_slot[u] * ld.state_slot_stride + vh * 8192u;
    };
    auto start_state_read = [&](uint32_t idx, uint32_t buf_i, uint32_t rd_id) {
        const uint32_t cb = tasks[idx].sl & 7u;
        noc_read_async_on(gdn_rd_noc, g_cfg.dram_coord[cb], task_dram_addr(idx), st_dram_base + buf_i * 8192u, 8192u,
                          rd_id);
    };
    // Issue out_proj FIRST (finishes during r_qk); on pure_rw_burst issue ALL n_tasks pure reads UP FRONT
    // so reads finish BEFORE ckpt/final DRAM writes begin (zero GDDR6 R/W turnaround thrashing!).
    if (n_tasks > 0u) {
        gdn_record_pass1_replay();
        if (pure_rw_burst) {
            for (uint32_t k = 0u; k < n_tasks; ++k)
                start_state_read(k, k, kGdnRdIds[k]);
        } else if (!use_l1_gdn) {
            start_state_read(0u, 0u, 10u);
            if (n_tasks > 1u)
                start_state_read(1u, 1u, 11u);
        }
    }
    wait_round(r_qk);
    if (pure_rw_burst) {
        for (uint32_t k = 0u; k < n_tasks; ++k)
            noc_wait_id(gdn_rd_noc, kGdnRdIds[k]);
        FENCE();
    }

    uint32_t ck_step = 0u;
    for (uint32_t k = 0u; k < n_tasks; ++k) {
        const uint32_t u = tasks[k].u, sl = tasks[k].sl;
        const uint32_t vh = sl >> 3, cb = sl & 7u;
        const uint32_t qkh = vh / 3u;
        const uint32_t vh_in_qk = vh - qkh * 3u;
        uint16_t v_all[TT_BM_MAX_MTP_K + 1u][16];
        uint32_t kq_addrs[TT_BM_MAX_MTP_K + 1u];
        float am1[TT_BM_MAX_MTP_K + 1u], beta[TT_BM_MAX_MTP_K + 1u];
        for (uint32_t t = 0u; t < R_u; ++t) {
            const uint32_t r = u * R_u + t;
            const uint32_t job = r * 4u + qkh;
            kq_addrs[t] = TT_BM_L1_SUB_BUF_ADDR + kGdnKqNormOff + job * 1024u;
            const auto *ab = (const float *)(TT_BM_L1_SUB_BUF_ADDR + kGdnAbOff + job * 32u);
            am1[t] = ab[vh_in_qk * 2u + 0u];
            beta[t] = ab[vh_in_qk * 2u + 1u];
            const auto *vr = (const uint16_t *)(TT_BM_L1_SUB_BUF_ADDR + ((64u + vh * 8u + cb) * rows + r) * 32u);
            for (uint32_t l = 0u; l < 16u; ++l)
                v_all[t][l] = vr[l];
        }
        const bool in_l1 = use_l1_gdn && (tasks[k].l1_slot < 31u);
        const uint32_t cur_b = pure_rw_burst ? k : (k % 3u);
        const uint32_t rd_id = 10u + (k & 1u);
        const uint32_t wr_id = 6u + (k & 1u);
        const uint32_t st_l1 =
            in_l1 ? (TT_BM_L1_GDN_STATE_ADDR + uint32_t(tasks[k].l1_slot) * 8192u) : (st_dram_base + cur_b * 8192u);
        const uint32_t uslot = cmd.user_slot[u];
        if (!in_l1 && !pure_rw_burst) {
            if (use_l1_gdn) {
                noc_read_sync(g_cfg.dram_coord[cb], ld.state_addr + uslot * ld.state_slot_stride + vh * 8192u, st_l1,
                              8192u);
            } else {
                noc_wait_id(gdn_rd_noc, rd_id);
            }
        }
        float o_all[(TT_BM_MAX_MTP_K + 1u) * 16u];
        float sq_all[TT_BM_MAX_MTP_K + 1u];
        const bool use_sbefore = (in_l1 || (pure_rw_burst && by_ch && nh >= 112u)) && save_ckpt;
        if (use_sbefore) {
            const uint32_t ck0_addr = ld.state_ckpt_addr + (uslot * 4u) * ld.state_slot_stride + vh * 8192u;
            const uint32_t ck1_addr = ck0_addr + ld.state_slot_stride;
            noc_write_1_on(wr_noc, g_cfg.dram_coord[cb], ck0_addr, st_l1, 8192u, 8u);
            if (!in_l1) {
                const uint32_t n_ck = (R_u - 1u < 4u) ? (R_u - 1u) : 4u;
                // B>1 pure_rw_burst: direct k_norm[t] DRAM writes (zero CPU copy, 3x fewer DRAM bytes!)
                const uint32_t rid_k = 9u + (k & 1u);
                if (k >= 2u)
                    noc_wait_id(wr_noc, rid_k);
                const uint32_t meta_l1 = ckpt_l1 + k * 256u;
                auto *v_dst = (uint16_t *)meta_l1;
                auto *am_dst = (float *)(meta_l1 + 128u);
                auto *bt_dst = (float *)(meta_l1 + 144u);
                for (uint32_t t = 0u; t < n_ck; ++t) {
                    noc_write_1_on(wr_noc, g_cfg.dram_coord[cb], ck1_addr + t * 512u, kq_addrs[t], 512u, rid_k);
                    for (uint32_t l = 0u; l < 16u; ++l)
                        v_dst[t * 16u + l] = v_all[t][l];
                    am_dst[t] = am1[t];
                    bt_dst[t] = beta[t];
                }
                FENCE_L1();
                noc_write_1_on(wr_noc, g_cfg.dram_coord[cb], ck1_addr + 2048u, meta_l1, 160u, rid_k);
            }
            ++ck_step;
        }
        const uint32_t ck_base =
            (save_ckpt && !use_sbefore) ? (ld.state_ckpt_addr + (uslot * 4u) * ld.state_slot_stride + vh * 8192u) : 0u;
        gdn_sfpu_step_slice_multi(st_l1, kq_addrs, &v_all[0][0], am1, beta, R_u, red_l1, ckpt_l1, g_cfg.dram_coord[cb],
                                  ck_base, ld.state_slot_stride, o_all, sq_all, ck_step, k == 0u,
                                  pure_rw_burst || in_l1, use_sbefore);
        if (!in_l1 && !pure_rw_burst) {
            if (use_l1_gdn) {
                noc_write_sync(g_cfg.dram_coord[cb], ld.state_addr + uslot * ld.state_slot_stride + vh * 8192u, st_l1,
                               8192u);
            } else {
                noc_wait_id(wr_noc, wr_id);
                noc_write_async_on(wr_noc, g_cfg.dram_coord[cb],
                                   ld.state_addr + uslot * ld.state_slot_stride + vh * 8192u, st_l1, 8192u, wr_id);
                if (k + 2u < n_tasks) {
                    if (k >= 1u)
                        noc_wait_id(wr_noc, 6u + ((k - 1u) & 1u));
                    start_state_read(k + 2u, (k + 2u) % 3u, rd_id);
                }
            }
        }
        const uint32_t oh = head_owner(u, vh);
        const uint32_t lslot = head_local_slot(u, vh);
        const uint32_t ho_stride = R_u * 512u;
        const uint32_t hsq_stride = 8u * 32u;
        if (oh == h) {
            for (uint32_t t = 0u; t < R_u; ++t) {
                auto *dp = (float *)(head_o_base + lslot * ho_stride + t * 512u + cb * 64u);
                for (uint32_t l = 0u; l < 16u; ++l)
                    dp[l] = o_all[t * 16u + l];
                *(float *)(head_sq_base + lslot * hsq_stride + cb * 32u + t * 4u) = sq_all[t];
            }
        } else {
            const uint32_t pkt_l1 =
                TT_BM_L1_SCRATCH_ADDR + 0x0C000u; // strictly above 32 KB ckpt_l1 [0x04000..0x0C000)!
            const uint32_t noc = (g_cfg.is_silicon && (cb & 1u)) ? NOC1_BASE : NOC0_BASE;
            if (k > 0u) {
                noc_wait_wr_sent(NOC0_BASE, 0u);
                if (g_cfg.is_silicon)
                    noc_wait_wr_sent(NOC1_BASE, 0u);
            }
            for (uint32_t t = 0u; t < R_u; ++t) {
                auto *pf = (float *)(pkt_l1 + t * 64u);
                for (uint32_t l = 0u; l < 16u; ++l)
                    pf[l] = o_all[t * 16u + l];
            }
            auto *sf = (float *)(pkt_l1 + R_u * 64u);
            for (uint32_t t = 0u; t < R_u; ++t)
                sf[t] = sq_all[t];
            FENCE_L1();
            for (uint32_t t = 0u; t < R_u; ++t) {
                noc_write_1_on(noc, g_cfg.helper_coords[oh], head_o_base + lslot * ho_stride + t * 512u + cb * 64u,
                               pkt_l1 + t * 64u, 64u, 0u);
            }
            post_sequenced_on(noc, g_cfg.helper_coords[oh], head_sq_base + lslot * hsq_stride + cb * 32u,
                              pkt_l1 + R_u * 64u, R_u * 4u, TT_BM_L1_HANDOFF_ADDR + (lslot * 8u + cb) * 16u, r_heads);
        }
        if (use_sbefore && in_l1) {
            const uint32_t ck1_addr = ld.state_ckpt_addr + (uslot * 4u + 1u) * ld.state_slot_stride + vh * 8192u;
            gdn_write_replay_pkt_os(wr_noc, cb, ck1_addr, ckpt_l1 + (k & 1u) * 2304u, R_u, kq_addrs, v_all, am1, beta);
        }
    }
    if (pure_rw_burst) {
        if (save_ckpt) {
            noc_wait_wr_sent(wr_noc, 9u);
            noc_wait_wr_sent(wr_noc, 10u);
        }
        // Wait for last async state pack, then fire pure NOC1 state writebacks (ckpt writes overlap head + out_proj!)
        wait_tensix(WAIT_PACK);
        TTI_SETADC(1u, 0u, 2u, 0u);
        FENCE();
        for (uint32_t k = 0u; k < n_tasks; ++k) {
            const uint32_t cb = tasks[k].sl & 7u;
            noc_write_1_on(wr_noc, g_cfg.dram_coord[cb], task_dram_addr(k), st_dram_base + k * 8192u, 8192u, 6u);
        }
    } else if (!use_l1_gdn && n_tasks > 0u) {
        noc_wait_id(wr_noc, 6u);
        noc_wait_id(wr_noc, 7u);
    }

    bool head_sfpu_ready = false;
    if (use_l1_gdn) {
        for (uint32_t vh = 0u; vh < TT_Q38_GDN_V_HEADS; ++vh) {
            if (head_owner(0u, vh) == h)
                gdn_run_owned_head_os(0u, vh, h, nh, rows, R_u, row1, use_l1_gdn, by_ch, first_gs, sub_cnt, kParamOff,
                                      head_o_base, head_sq_base, head_g_bytes, head_stride, r_heads, head_sfpu_ready);
        }
        if (n_tasks > 0u) {
            wait_tensix(WAIT_PACK);
            TTI_SETADC(1u, 0u, 2u, 0u);
            FENCE();
        }
    } else {
        for (uint32_t slot = h; slot < total_ch_vh; slot += nh) {
            const uint32_t u = slot / TT_Q38_GDN_V_HEADS;
            const uint32_t vh = slot - u * TT_Q38_GDN_V_HEADS;
            gdn_run_owned_head_os(u, vh, h, nh, rows, R_u, row1, use_l1_gdn, by_ch, first_gs, sub_cnt, kParamOff,
                                  head_o_base, head_sq_base, head_g_bytes, head_stride, r_heads, head_sfpu_ready);
        }
    }
    if (head_sfpu_ready) {
        TTI_SETADC(1u, 0u, 2u, 0u);
        FENCE();
    }
    wait_round(r_heads);

    // 3. out_proj: 40 blocks/chip (chunked by 40 for 1-chip ttsim) x 2 K-halves using ZERO-REPACK 2-segment mvmul!
    gdn_helper_out_proj(ld, h, nh, rows, row1, ng, blocks, out_half_k, out_half_bytes, head_g_bytes, head_stride,
                        out_blk_b, out_chip_g_b, out_stride, prefetched_out, r_out);
    if (ck_step > 0u || (save_ckpt && ld.aux_ckpt_addr != 0u)) {
        noc_wait_id(wr_noc, 8u);
        noc_wait_id(wr_noc, 9u);
        if (g_cfg.is_silicon) {
            noc_wait_id(wr_noc, 10u);
            noc_wait_id(wr_noc, 11u);
        }
    }
    if (pure_rw_burst) {
        noc_wait_id(wr_noc, 6u);
    }
    if (next_gr) {
        gr_prefetch_down(*next_gr);
    }
    wait_round(r_out);
}

} // namespace q38bm
