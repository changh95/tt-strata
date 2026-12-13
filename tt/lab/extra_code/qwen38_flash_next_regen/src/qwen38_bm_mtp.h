// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Autonomous On-Device MTP-3/4 (`B = 1..8` users!):
// - Fast 4-stream `mtp_input_fusion` (global 10240-dim norm on Leads + single-read sharded fc_emb & fc_hid)
// - `run_mtp_prefill` (prefill Layer 48 QSA KV cache during prompt prefill & bonus-token steps)
// - `run_mtp_draft` (K=1..4 steps on Layer 48 for B=1..8 users in ONE batched pass per draft step!)
// - `run_rollback_ckpt` (parallel per-user rollback of GDN L1/DRAM state, conv, QSA tail, PLE hist & Layer 48 tail!)
#pragma once

#include "qwen38_bm_head.h"

namespace q38bm {

// Extract 1 row per user (`user_row[u]` out of `prev_rows`, e.g. last accepted row of each user!) from Leads'
// resident FP32 H_res `[G_prev][80][8][16]` into compact `[B][80][16]` (flat if B==1, tiled `[80][8][16]` if B=2..8)!
// Wait: if `save_backup` is true (bonus-token MTP prefill!), backs up `backup_row[u]` into `LEAD_EXTRA` first!
[[gnu::noinline, gnu::optimize("Os")]] static void
bm_hres_select_rows(uint32_t prev_rows, uint32_t new_rows, const uint32_t *src_row_idx, uint32_t ttsim_hres_dram) {
    const bool prev_r1 = (prev_rows == 1u);
    const bool new_r1 = (new_rows == 1u);
    if (prev_r1 && new_r1 && src_row_idx[0] == 0u)
        return;
    if (gr32_enabled()) {
        if (!gr32_is_owner())
            return;
        uint32_t s = 0u, q = 0u;
        gr32_my_sq(s, q);
        const uint32_t h_base = gr32_hres_addr(q);
        // Safe temp buffer: 5 KB (10 strips x 8 rows x 64 B) on LEAD_NORM_ADDR or Helper SCRATCH+0x01000!
        const uint32_t tmp_h = (q == 0u || q == 8u) ? TT_BM_L1_LEAD_NORM_ADDR : (TT_BM_L1_SCRATCH_ADDR + 0x01000u);
        if (new_r1) {
            const uint32_t sr = src_row_idx[0];
            auto *dp = (uint32_t *)tmp_h;
            if (prev_r1) {
                const auto *sp = (const uint32_t *)h_base;
                for (uint32_t i = 0u; i < 160u; ++i)
                    dp[i] = sp[i];
            } else {
                const uint32_t g = sr >> 3, lr = sr & 7u;
                for (uint32_t st = 0u; st < 10u; ++st) {
                    const auto *sp = (const uint32_t *)(h_base + g * 5120u + (st * 8u + lr) * 64u);
                    for (uint32_t l = 0u; l < 16u; ++l)
                        dp[st * 16u + l] = sp[l];
                }
            }
            auto *hd = (uint32_t *)h_base;
            for (uint32_t i = 0u; i < 160u; ++i)
                hd[i] = dp[i];
        } else {
            auto *dp = (uint32_t *)tmp_h;
            for (uint32_t i = 0u; i < 10u * 128u; ++i)
                dp[i] = 0u;
            for (uint32_t nr = 0u; nr < new_rows; ++nr) {
                const uint32_t sr = src_row_idx[nr];
                const uint32_t g = sr >> 3, lr = sr & 7u;
                for (uint32_t st = 0u; st < 10u; ++st) {
                    const auto *sp = prev_r1 ? (const uint32_t *)(h_base + st * 64u)
                                             : (const uint32_t *)(h_base + g * 5120u + (st * 8u + lr) * 64u);
                    for (uint32_t l = 0u; l < 16u; ++l)
                        dp[(st * 8u + nr) * 16u + l] = sp[l];
                }
            }
            auto *hd = (uint32_t *)h_base;
            for (uint32_t i = 0u; i < 10u * 128u; ++i)
                hd[i] = dp[i];
        }
        return;
    }
    if (!g_cfg.is_lead || g_cfg.core_idx != 0u)
        return;
    const uint32_t tmp_h = TT_BM_L1_LEAD_NORM_ADDR; // 80 KB free between ops!
    if (true) {
        // 1-lead ttsim: read from DRAM (if prev_rows > 1) and write to L1 (if new_rows == 1) or DRAM!
        for (uint32_t s = 0u; s < 4u; ++s) {
            if (new_r1) {
                const uint32_t sr = src_row_idx[0], g = sr >> 3, lr = sr & 7u;
                auto *hd = (float *)(TT_BM_L1_LEAD_HRES_ADDR + s * 10240u);
                if (!prev_r1) {
                    for (uint32_t half = 0u; half < 2u; ++half) {
                        noc_read_sync(g_cfg.dram_coord[s], ttsim_hres_dram + (g * 2u + half) * 40960u, tmp_h, 40960u);
                        for (uint32_t st = 0u; st < 80u; ++st) {
                            const auto *sp = (const float *)(tmp_h + (st * 8u + lr) * 64u);
                            for (uint32_t l = 0u; l < 16u; ++l)
                                hd[(half * 80u + st) * 16u + l] = sp[l];
                        }
                    }
                }
            } else {
                for (uint32_t half = 0u; half < 2u; ++half) {
                    auto *dp = (float *)tmp_h;
                    for (uint32_t i = 0u; i < 80u * 128u; ++i)
                        dp[i] = 0.0f;
                    for (uint32_t nr = 0u; nr < new_rows; ++nr) {
                        const uint32_t sr = src_row_idx[nr], g = sr >> 3, lr = sr & 7u;
                        const uint32_t src_b = TT_BM_L1_LEAD_EXTRA_ADDR + 0x10000u;
                        if (prev_r1) {
                            const auto *sp = (const float *)(TT_BM_L1_LEAD_HRES_ADDR + s * 10240u + half * 5120u);
                            for (uint32_t st = 0u; st < 80u; ++st)
                                for (uint32_t l = 0u; l < 16u; ++l)
                                    dp[(st * 8u + nr) * 16u + l] = sp[st * 16u + l];
                        } else {
                            noc_read_sync(g_cfg.dram_coord[s], ttsim_hres_dram + (g * 2u + half) * 40960u, src_b,
                                          40960u);
                            for (uint32_t st = 0u; st < 80u; ++st) {
                                const auto *sp = (const float *)(src_b + (st * 8u + lr) * 64u);
                                for (uint32_t l = 0u; l < 16u; ++l)
                                    dp[(st * 8u + nr) * 16u + l] = sp[l];
                            }
                        }
                    }
                    FENCE_L1();
                    noc_write_sync(g_cfg.dram_coord[s], ttsim_hres_dram + half * 40960u, tmp_h, 40960u);
                }
            }
        }
    }
}

// Fast SFPU norm_2560(bf16_in) * (1 + nw_bf16) -> out_bf16 (used in bm_mtp_input_fusion: ~4 us vs 35 us scalar!).
[[gnu::noinline, gnu::optimize("Os")]] static void bm_sfpu_norm_2560_bf16(uint32_t in_bf16, uint32_t nw_bf16,
                                                                          uint32_t out_bf16, uint32_t tmp_sc) {
    sfpu_setup_f32(false);
    TTI_SFPLOADI(6u, 0u, 0u);
    TTI_SFPLOADI(7u, 0u, 0u);
    for (uint32_t b0 = 0u; b0 < 40u; b0 += 16u) {
        const uint32_t nb = (40u - b0 < 16u) ? (40u - b0) : 16u;
        sfpu_unpack_bf16_to_dst(in_bf16 + b0 * 128u, nb * 64u, 0u);
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint32_t r = b * 4u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
            TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
            TTI_SFPMAD(2u, 2u, 7u, 7u, 0u);
        }
        wait_tensix(WAIT_SFPU);
    }
    const float sq = sfpu_reduce_l67_scalar(tmp_sc, 80u);
    const float ir = q38_rsqrtf(sq * (1.0f / float(TT_Q38_DIM)) + kRmsEps);
    sfpu_setup_f32(true);
    sfpu_load_f32_imm<5u>(ir);
    for (uint32_t b0 = 0u; b0 < 40u; b0 += 16u) {
        const uint32_t nb = (40u - b0 < 16u) ? (40u - b0) : 16u;
        sfpu_unpack_bf16_to_dst(in_bf16 + b0 * 128u, nb * 64u, 0u);
        sfpu_unpack_bf16_to_dst(nw_bf16 + b0 * 128u, nb * 64u, 64u);
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint32_t r = b * 4u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 64u + r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 64u + r + 2u));
            TTI_SFPADD(10u, 1u, 10u, 1u, 0u);
            TTI_SFPADD(10u, 3u, 10u, 3u, 0u);
            TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
            TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
            TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            TTI_SFPMUL(2u, 3u, 9u, 2u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, r + 2u));
        }
        sfpu_pack_blocks(0u, nb, out_bf16 + b0 * 128u);
    }
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void
bm_mtp_load_fused_strips(uint32_t s, uint32_t st0, uint32_t nst, uint32_t blocks, uint32_t ag_stride,
                         uint32_t out_chip_b, uint32_t row_b, uint32_t rows, bool row1, uint32_t dst_f32) {
    auto *du = (uint32_t *)dst_f32;
    for (uint32_t lst = 0u; lst < nst; ++lst) {
        const uint32_t gs = st0 + lst;
        const uint32_t c = gs / blocks, b = gs - c * blocks;
        const auto *sp = (const uint16_t *)(TT_BM_L1_SUB_BUF_ADDR + c * ag_stride + s * out_chip_b + b * row_b);
        if (row1) {
            for (uint32_t l = 0u; l < 16u; ++l)
                du[lst * 16u + l] = uint32_t(sp[l]) << 16;
        } else {
            for (uint32_t r = 0u; r < rows; ++r)
                for (uint32_t l = 0u; l < 16u; ++l)
                    du[(lst * 8u + r) * 16u + l] = uint32_t(sp[r * 16u + l]) << 16;
            for (uint32_t r = rows; r < 8u; ++r)
                for (uint32_t l = 0u; l < 16u; ++l)
                    du[(lst * 8u + r) * 16u + l] = 0u;
        }
    }
    FENCE_L1();
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_mtp_norm_1emb_os(const BmGlobalDesc &gd, uint32_t tok,
                                                                       uint32_t nw_l1, uint32_t emb_tmp,
                                                                       uint32_t emb_out, uint32_t tmp_sc,
                                                                       bool load_nw) {
    if (load_nw)
        noc_read_async(g_cfg.dram_coord[0], gd.mtp_pre_norm_emb, nw_l1, 5120u, ID_SYNC);
    noc_read_async(g_cfg.dram_coord[tok & 7u], gd.embed_dram_addr + (tok >> 3) * 5120u, emb_tmp, 5120u, ID_SYNC);
    noc_wait_id(NOC0_BASE, ID_SYNC);
    FENCE();
    bm_sfpu_norm_2560_bf16(emb_tmp, nw_l1, emb_out, tmp_sc);
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_mtp_pack_emb_row_os(uint32_t src_r, uint32_t r) {
    for (uint32_t st = 0u; st < 160u; ++st) {
        const auto *sp = (const uint32_t *)(src_r + st * 32u);
        auto *dp = (uint32_t *)(TT_BM_L1_X_ACT_ADDR + (st * 8u + r) * 32u);
        for (uint32_t w = 0u; w < 8u; ++w)
            dp[w] = sp[w];
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_mtp_mvmul_row_os(uint32_t stage, uint32_t out_l1, bool row1) {
    if (row1)
        mvmul_strip<false, true>(stage, out_l1, TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP8);
    else
        mvmul_strip<false, false>(stage, out_l1, TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP8);
}

// TTSim 1-lead fallback for bm_mtp_input_fusion (`Os` -> keeps silicon path compact!).
[[gnu::noinline, gnu::optimize("Os")]] static void
bm_mtp_input_fusion_ttsim_os(const BmGlobalDesc &gd, uint32_t rows, bool row1, uint32_t hid_stride, uint32_t blocks,
                             uint32_t ag_stride, uint32_t out_chip_b, uint32_t row_b, uint32_t r_emb, uint32_t r_proj) {
    if (g_cfg.core_idx == 0u) {
        const uint32_t nw_l1 = TT_BM_L1_LEAD_EXTRA_ADDR + 0x08000u;
        const uint32_t tmp_l1 = TT_BM_L1_LEAD_EXTRA_ADDR + 0x0A000u;
        float sq_tot[8]{};
        for (uint32_t s = 0u; s < 4u; ++s) {
            if (row1) {
                const uint32_t h0 = TT_BM_L1_LEAD_HRES_ADDR + s * 10240u;
                sq_tot[0] += sfpu_gr_write_sumsq_half_r1(h0, TT_BM_L1_X_ACT_ADDR, 0.0f, false, tmp_l1);
                sq_tot[0] += sfpu_gr_write_sumsq_half_r1(h0 + 5120u, TT_BM_L1_X_ACT_ADDR, 0.0f, false, tmp_l1);
            } else {
                float zcf[8]{}, sq[8]{};
                for (uint32_t half = 0u; half < 2u; ++half) {
                    noc_read_sync(g_cfg.dram_coord[s], gd.ttsim_hres_addr + half * 40960u, TT_BM_L1_LEAD_HRES_ADDR,
                                  40960u);
                    sfpu_gr_write_sumsq_half_r8(TT_BM_L1_LEAD_HRES_ADDR, TT_BM_L1_X_ACT_ADDR, zcf, false, rows,
                                                tmp_l1, sq);
                    for (uint32_t r = 0u; r < rows; ++r)
                        sq_tot[r] += sq[r];
                }
            }
        }
        float ir[8]{};
        for (uint32_t r = 0u; r < rows; ++r)
            ir[r] = q38_rsqrtf(sq_tot[r] * (1.0f / 10240.0f) + kRmsEps);
        for (uint32_t s = 0u; s < 4u; ++s) {
            noc_read_sync(g_cfg.dram_coord[s], gd.mtp_pre_norm_hid, nw_l1, 5120u);
            if (row1) {
                const uint32_t h0 = TT_BM_L1_LEAD_HRES_ADDR + s * 10240u;
                (void)sfpu_gr_write_sumsq_half_r1(h0, TT_BM_L1_X_ACT_ADDR, 0.0f, false, tmp_l1);
                sfpu_gr_norm_half_r1(nw_l1, TT_BM_L1_SUB_BUF_ADDR + s * 5120u, ir[0]);
                (void)sfpu_gr_write_sumsq_half_r1(h0 + 5120u, TT_BM_L1_X_ACT_ADDR, 0.0f, false, tmp_l1);
                sfpu_gr_norm_half_r1(nw_l1 + 2560u, TT_BM_L1_SUB_BUF_ADDR + s * 5120u + 2560u, ir[0]);
            } else {
                for (uint32_t half = 0u; half < 2u; ++half) {
                    noc_read_sync(g_cfg.dram_coord[s], gd.ttsim_hres_addr + half * 40960u, TT_BM_L1_LEAD_HRES_ADDR,
                                  40960u);
                    sfpu_gr_norm_half_r8(TT_BM_L1_LEAD_HRES_ADDR, nw_l1 + half * 2560u,
                                         TT_BM_L1_SUB_BUF_ADDR + s * hid_stride + half * 20480u, ir, rows, tmp_l1);
                }
            }
        }
        mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR, TT_BM_L1_SUB_BUF_ADDR, 4u * hid_stride);
        round_release(r_emb);
        round_gather_eth(blocks, TT_BM_L1_SUB_BUF_ADDR, ag_stride, r_proj);
    }
    wait_round(r_proj);
    if (g_cfg.core_idx == 0u) {
        for (uint32_t s = 0u; s < 4u; ++s) {
            if (row1) {
                bm_mtp_load_fused_strips(s, 0u, 80u, blocks, ag_stride, out_chip_b, row_b, rows, true,
                                         TT_BM_L1_LEAD_HRES_ADDR + s * 10240u);
                bm_mtp_load_fused_strips(s, 80u, 80u, blocks, ag_stride, out_chip_b, row_b, rows, true,
                                         TT_BM_L1_LEAD_HRES_ADDR + s * 10240u + 5120u);
            } else {
                for (uint32_t half = 0u; half < 2u; ++half) {
                    bm_mtp_load_fused_strips(s, half * 80u, 80u, blocks, ag_stride, out_chip_b, row_b, rows, false,
                                             TT_BM_L1_LEAD_HRES_ADDR);
                    noc_write_sync(g_cfg.dram_coord[s], gd.ttsim_hres_addr + half * 40960u, TT_BM_L1_LEAD_HRES_ADDR,
                                   40960u);
                }
            }
        }
    }
}

// Fast 4-stream MTP input fusion for `rows` (1..8):
//   e = fc_emb(norm_2560(emb(toks)))            [shared across all 4 streams; parallel SFPU on Leads 0..rows-1!]
//   h[s] = fc_hid(global_norm_10240(H_res)[s])  [4 streams x rows -> 1 weight read of fc_hid!]
//   H_res[s] = bf16(h[s] + e)
[[gnu::noinline, gnu::optimize("Os")]] static void
bm_mtp_input_fusion(const BmGlobalDesc &gd, const int32_t *toks, uint32_t rows, const BmGrDesc *next_gr = nullptr) {
    const uint32_t r_emb = ++g_round;
    const uint32_t r_proj = ++g_round;
    const bool row1 = (rows == 1u);
    const uint32_t blocks = 160u / g_cfg.num_chips;
    constexpr uint32_t kSb = TT_Q38_DIM * 17u;
    const uint32_t row_b = row1 ? 32u : 256u; // bytes per strip per stream (32 B or 256 B)
    const uint32_t out_chip_b = blocks * row_b;
    const uint32_t ag_stride = (4u * out_chip_b + 255u) & ~255u; // 4 streams: [0..3]=bf16(fc_hid(s)+fc_emb)!

    const bool use_gr32 = gr32_enabled();
    const uint32_t hid_stride = row1 ? 5120u : TT_BM_X_GROUP_STRIDE;

    // 1. Token embeddings norm_2560(pre_fc_norm_emb) -> X_ACT:
    //    On 480c row1 (1x4/1x5 draft): offload to idle Helper 40 -> 100% overlapped behind Lead 0's gr64 norm!
    const bool offload_emb_h40 = (use_gr32 && row1 && g_cfg.num_helpers >= 56u);
    if (offload_emb_h40 && !g_cfg.is_lead && g_cfg.helper_idx == 40u) {
        const uint32_t nw_emb_l1 = TT_BM_L1_SCRATCH_ADDR + 0x04000u;
        const uint32_t emb_tmp = TT_BM_L1_SCRATCH_ADDR + 0x06000u;
        const uint32_t emb_out = TT_BM_L1_SCRATCH_ADDR + 0x08000u;
        const uint32_t tmp_sc = TT_BM_L1_SCRATCH_ADDR + 0x0A000u;
        bm_mtp_norm_1emb_os(gd, uint32_t(toks[0]), nw_emb_l1, emb_tmp, emb_out, tmp_sc, true);
        post_sequenced(g_cfg.root_noc0, TT_BM_L1_X_ACT_ADDR, emb_out, 5120u, TT_BM_L1_HANDOFF_ADDR + 32u * 16u, r_emb);
    }
    if (g_cfg.is_lead && !offload_emb_h40) {
        const uint32_t nw_emb_l1 = TT_BM_L1_LEAD_EXTRA_ADDR + 0x02000u;
        const uint32_t emb_tmp = TT_BM_L1_LEAD_EXTRA_ADDR + 0x04000u;
        const uint32_t emb_out = TT_BM_L1_LEAD_EXTRA_ADDR + 0x05800u;
        const uint32_t tmp_sc = TT_BM_L1_LEAD_EXTRA_ADDR + 0x07000u;
        if (g_cfg.num_leads >= 8u) {
            if (g_cfg.core_idx < rows) {
                const uint32_t r = g_cfg.core_idx;
                bm_mtp_norm_1emb_os(gd, uint32_t(toks[r]), nw_emb_l1, emb_tmp, row1 ? TT_BM_L1_X_ACT_ADDR : emb_out,
                                    tmp_sc, true);
                if (!row1 && r > 0u) {
                    post_sequenced(g_cfg.root_noc0, TT_BM_L1_LEAD_EXTRA_ADDR + 0x0E000u + r * 5120u, emb_out, 5120u,
                                   TT_BM_L1_HANDOFF_ADDR + (32u + r) * 16u, r_emb);
                }
            }
            if (g_cfg.core_idx == 0u) {
                if (!row1) {
                    auto *xd = (uint32_t *)TT_BM_L1_X_ACT_ADDR;
                    for (uint32_t w = 0u; w < TT_BM_X_GROUP_STRIDE / 4u; ++w)
                        xd[w] = 0u;
                    for (uint32_t r = 1u; r < rows; ++r)
                        wait_exact(TT_BM_L1_HANDOFF_ADDR + (32u + r) * 16u, r_emb);
                    for (uint32_t r = 0u; r < rows; ++r) {
                        const uint32_t src_r = (r == 0u) ? emb_out : (TT_BM_L1_LEAD_EXTRA_ADDR + 0x0E000u + r * 5120u);
                        bm_mtp_pack_emb_row_os(src_r, r);
                    }
                    FENCE_L1();
                }
                mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, row1 ? 5120u : TT_BM_X_GROUP_STRIDE);
            }
        } else if (g_cfg.core_idx == 0u) {
            noc_read_sync(g_cfg.dram_coord[0], gd.mtp_pre_norm_emb, nw_emb_l1, 5120u);
            if (!row1) {
                auto *xd = (uint32_t *)TT_BM_L1_X_ACT_ADDR;
                for (uint32_t w = 0u; w < TT_BM_X_GROUP_STRIDE / 4u; ++w)
                    xd[w] = 0u;
            }
            for (uint32_t r = 0u; r < rows; ++r) {
                bm_mtp_norm_1emb_os(gd, uint32_t(toks[r]), nw_emb_l1, emb_tmp, row1 ? TT_BM_L1_X_ACT_ADDR : emb_out,
                                    tmp_sc, false);
                if (!row1)
                    bm_mtp_pack_emb_row_os(emb_out, r);
            }
            FENCE_L1();
            mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, row1 ? 5120u : TT_BM_X_GROUP_STRIDE);
        }
    }

    // 2. Global 10240-dim RMSNorm across ALL 4 streams of H_res -> SUB_BUF[s * hid_stride]!
    if (use_gr32 && gr32_is_owner()) {
        uint32_t s = 0u, q = 0u;
        gr32_my_sq(s, q);
        const uint32_t id = gr32_owner_id(s, q);
        const bool is_lead_q = (q == 0u || q == 8u);
        const uint32_t h_base = gr32_hres_addr(q);
        const uint32_t n_base = gr32_norm_addr(q);
        const uint32_t tmp_l1 = gr32_tmp_addr(q);
        const uint32_t peer_rx = tmp_l1 + 0x400u;
        const uint32_t peer_tx = tmp_l1 + 0x780u;
        const uint32_t nw_l1 = is_lead_q ? (tmp_l1 + 0x800u) : gr32_nw_addr(q);
        noc_read_async(g_cfg.dram_coord[s], gd.mtp_pre_norm_hid + q * 320u, nw_l1, 320u, 10u);
        float sq[8]{};
        if (row1) {
            sq[0] = gr64_write_sumsq_r1(h_base, TT_BM_L1_X_ACT_ADDR, 0.0f, false, tmp_l1);
        } else {
            float zcf[8]{};
            sfpu_gr_write_sumsq_half_r8(h_base, TT_BM_L1_X_ACT_ADDR, zcf, false, rows, tmp_l1, sq, 10u);
        }
        const uint32_t vec_b = rows * 4u;
        float ir_all[8]{};
        if (is_lead_q) {
            for (uint32_t p = 1u; p <= 7u; ++p)
                wait_exact(TT_BM_L1_HANDOFF_ADDR + p * 16u, r_emb);
            float sum8[8]{};
            for (uint32_t r = 0u; r < rows; ++r) {
                float tot = sq[r];
                for (uint32_t p = 0u; p < 7u; ++p)
                    tot += *(const float *)(peer_rx + p * 128u + r * 4u);
                sum8[r] = tot;
            }
            const uint32_t sq_slot = TT_BM_L1_LEAD_EXTRA_ADDR + 0x0C000u;
            if (g_cfg.core_idx > 0u) {
                auto *tp = (float *)peer_tx;
                for (uint32_t r = 0u; r < rows; ++r)
                    tp[r] = sum8[r];
                FENCE_L1();
                post_sequenced(g_cfg.root_noc0, sq_slot + g_cfg.core_idx * 32u, peer_tx, vec_b,
                               TT_BM_L1_HANDOFF_ADDR + (16u + g_cfg.core_idx) * 16u, r_emb);
                wait_exact(TT_BM_L1_HANDOFF_ADDR + 24u * 16u, r_emb);
                const uint32_t ir_src = sq_slot + 512u;
                const auto *rp = (const float *)ir_src;
                for (uint32_t r = 0u; r < rows; ++r)
                    ir_all[r] = rp[r];
                post_seq_prime(r_emb);
                for (uint32_t k = 1u; k <= 7u; ++k) {
                    const uint32_t cq = q + k;
                    const uint32_t noc = (g_cfg.is_silicon && (k & 1u)) ? NOC1_BASE : NOC0_BASE;
                    post_sequenced_primed_on(noc, gr32_owner_coord(s, cq), gr32_tmp_addr(cq) + 0x400u, ir_src, vec_b,
                                             TT_BM_L1_HANDOFF_ADDR + 24u * 16u);
                }
            } else {
                for (uint32_t r = 0u; r < rows; ++r)
                    ((float *)sq_slot)[r] = sum8[r];
                for (uint32_t l = 1u; l < 8u; ++l)
                    wait_exact(TT_BM_L1_HANDOFF_ADDR + (16u + l) * 16u, r_emb);
                auto *ir_out = (float *)(sq_slot + 512u);
                for (uint32_t r = 0u; r < rows; ++r) {
                    float tot = 0.0f;
                    for (uint32_t l = 0u; l < 8u; ++l)
                        tot += *(const float *)(sq_slot + l * 32u + r * 4u);
                    const float ir = q38_rsqrtf(tot * (1.0f / 10240.0f) + kRmsEps);
                    ir_all[r] = ir;
                    ir_out[r] = ir;
                }
                FENCE_L1();
                for (uint32_t l = 1u; l < 8u; ++l) {
                    post_sequenced(g_cfg.lead_coords[l], sq_slot + 512u, sq_slot + 512u, vec_b,
                                   TT_BM_L1_HANDOFF_ADDR + 24u * 16u, r_emb);
                }
                noc_wait_id(NOC0_BASE, 0u);
                post_seq_prime(r_emb);
                for (uint32_t cq = 1u; cq <= 7u; ++cq) {
                    const uint32_t noc = (g_cfg.is_silicon && (cq & 1u)) ? NOC1_BASE : NOC0_BASE;
                    post_sequenced_primed_on(noc, gr32_owner_coord(0u, cq), gr32_tmp_addr(cq) + 0x400u, sq_slot + 512u,
                                             vec_b, TT_BM_L1_HANDOFF_ADDR + 24u * 16u);
                }
            }
        } else {
            auto *tp = (float *)peer_tx;
            for (uint32_t r = 0u; r < rows; ++r)
                tp[r] = sq[r];
            FENCE_L1();
            const uint32_t par_q = (q < 8u) ? 0u : 8u;
            const uint32_t slot = q - par_q;
            const uint32_t noc = (g_cfg.is_silicon && (slot & 1u)) ? NOC1_BASE : NOC0_BASE;
            post_sequenced_on(noc, gr32_owner_coord(s, par_q), gr32_tmp_addr(par_q) + 0x400u + (slot - 1u) * 128u,
                              peer_tx, vec_b, TT_BM_L1_HANDOFF_ADDR + slot * 16u, r_emb);
            wait_exact(TT_BM_L1_HANDOFF_ADDR + 24u * 16u, r_emb);
            const auto *rp = (const float *)peer_rx;
            for (uint32_t r = 0u; r < rows; ++r)
                ir_all[r] = rp[r];
        }
        noc_wait_id(NOC0_BASE, 10u);
        auto *nw_pad = (uint32_t *)(nw_l1 + 320u);
        for (uint32_t w = 0u; w < 16u; ++w)
            nw_pad[w] = 0u;
        FENCE_L1();
        if (row1) {
            gr64_norm_r1(h_base, nw_l1, n_base, ir_all[0]);
        } else {
            sfpu_gr_norm_half_r8(h_base, nw_l1, n_base, ir_all, rows, tmp_l1, 10u);
        }
        const uint32_t sl_b = row1 ? 320u : 2560u;
        const uint32_t dst_off = s * hid_stride + q * sl_b;
        if (id == 0u) {
            noc_write_sync(g_my_noc0, TT_BM_L1_SUB_BUF_ADDR + dst_off, n_base, sl_b);
            for (uint32_t l = 1u; l < 64u; ++l)
                wait_exact(TT_BM_L1_ROUND_SEQ_ADDR + l * 16u, r_emb);
            if (offload_emb_h40) {
                wait_exact(TT_BM_L1_HANDOFF_ADDR + 32u * 16u, r_emb);
                mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, 5120u);
            }
            mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR, TT_BM_L1_SUB_BUF_ADDR, 4u * hid_stride);
            round_release(r_emb);
            round_gather_eth(blocks, TT_BM_L1_SUB_BUF_ADDR, ag_stride, r_proj);
            wait_round(r_proj);
        } else {
            round_contribute(n_base, TT_BM_L1_SUB_BUF_ADDR + dst_off, sl_b, id, r_emb);
            if (next_gr)
                gr_prefetch_down(*next_gr);
            wait_round(r_proj);
        }
        // Load own 10 fused strips [q*10 .. q*10+9] from SUB_BUF into FP32 H_res!
        bm_mtp_load_fused_strips(s, q * 10u, 10u, blocks, ag_stride, out_chip_b, row_b, rows, row1, h_base);
        return;
    }

    if (g_cfg.is_lead) {
        bm_mtp_input_fusion_ttsim_os(gd, rows, row1, hid_stride, blocks, ag_stride, out_chip_b, row_b, r_emb, r_proj);
        return;
    }

    // Helpers: prefetch fc_emb & fc_hid DURING r_emb (100% overlapped with 64-core global norm!),
    // then compute fc_emb + fc_hid(s=0..3) -> contribute!
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const uint32_t y_emb = TT_BM_L1_SCRATCH_ADDR;
    const uint32_t y_hid = TT_BM_L1_SCRATCH_ADDR + 0x01000u;
    const uint32_t out_l1 = TT_BM_L1_SCRATCH_ADDR + 0x02000u;
    const uint32_t work_nh = use_gr32 ? 56u : nh;
    const bool pf_fc = (!use_gr32 || h < 56u) && (h < blocks);
    if (pf_fc) {
        noc_read_async(g_cfg.dram_coord[h & 7u], gd.mtp_fc_emb_addr + (h >> 3) * kSb, TT_BM_L1_W_STAGE_ADDR, kSb, 0u);
        noc_read_async(g_cfg.dram_coord[h & 7u], gd.mtp_fc_hid_addr + (h >> 3) * kSb,
                       TT_BM_L1_W_STAGE_ADDR + TT_BM_W_SLOT_STRIDE, kSb, 1u);
    }
    wait_round(r_emb);
    for (uint32_t b = h; b < blocks; b += work_nh) {
        if (!(b == h && pf_fc)) {
            noc_read_async(g_cfg.dram_coord[b & 7u], gd.mtp_fc_emb_addr + (b >> 3) * kSb, TT_BM_L1_W_STAGE_ADDR, kSb,
                           0u);
            noc_read_async(g_cfg.dram_coord[b & 7u], gd.mtp_fc_hid_addr + (b >> 3) * kSb,
                           TT_BM_L1_W_STAGE_ADDR + TT_BM_W_SLOT_STRIDE, kSb, 1u);
        }
        noc_wait_id(NOC0_BASE, 0u);
        mvmul_setup(TT_Q38_WFMT_BFP8, TT_Q38_DIM / 16u, TT_BM_L1_X_ACT_ADDR, true, row1);
        bm_mtp_mvmul_row_os(TT_BM_L1_W_STAGE_ADDR, y_emb, row1);
        noc_wait_id(NOC0_BASE, 1u);
        noc_wait_wr_sent(NOC0_BASE, 0u);
        if (g_cfg.is_silicon)
            noc_wait_wr_sent(NOC1_BASE, 0u);
        const uint32_t noc = (g_cfg.is_silicon && (b & 1u)) ? NOC1_BASE : NOC0_BASE;
        const auto *ep = (const float *)y_emb;
        mvmul_setup(TT_Q38_WFMT_BFP8, TT_Q38_DIM / 16u, TT_BM_L1_SUB_BUF_ADDR, true, row1);
        for (uint32_t s = 0u; s < 4u; ++s) {
            if (s > 0u) {
                TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK1);
                const uint32_t xa = TT_BM_L1_SUB_BUF_ADDR + s * hid_stride;
                set_base_pipelined(L1Base::Unpack1, xa);
                g_mvmul_cfg.x_addr = xa;
            }
            bm_mtp_mvmul_row_os(TT_BM_L1_W_STAGE_ADDR + TT_BM_W_SLOT_STRIDE, y_hid, row1);
            const auto *hp = (const float *)y_hid;
            auto *op = (uint16_t *)(out_l1 + s * row_b);
            const uint32_t ne = row1 ? 16u : (rows * 16u);
            for (uint32_t i = 0u; i < ne; ++i)
                op[i] = q38_f32_to_bf16(hp[i] + ep[i]);
            if (!row1) {
                for (uint32_t i = ne; i < 128u; ++i)
                    op[i] = 0u;
            }
            FENCE_L1();
            const uint32_t da = TT_BM_L1_SUB_BUF_ADDR + g_cfg.chip_idx * ag_stride + s * out_chip_b + b * row_b;
            if (s == 3u) {
                post_sequenced_on(noc, g_cfg.root_noc0, da, out_l1 + s * row_b, row_b,
                                  TT_BM_L1_ROUND_SEQ_ADDR + b * 16u, r_proj);
            } else {
                noc_write_async_on(noc, g_cfg.root_noc0, da, out_l1 + s * row_b, row_b, 0u);
            }
        }
    }
    if (next_gr)
        gr_prefetch_down(*next_gr);
    wait_round(r_proj);
}

// Parallel per-user MTP checkpoint rollback across all 120 cores (double-buffered async DRAM R/W -> ~0.2 ms!):
[[gnu::noinline, gnu::optimize("Os")]] static void run_rollback_ckpt(const BmLayerDesc *layers, const BmPleDesc &ple,
                                                                     const BmCmd &cmd) {
    const uint32_t B = cmd.batch_size;
    const uint32_t max_l = cmd.layer_end;
    const bool l1_gdn = (B == 1u) && ((cmd.flags & TT_BM_FLAG_L1_GDN) != 0u) && (g_cfg.num_helpers >= 112u);
    const uint32_t wr_noc = g_cfg.is_silicon ? NOC1_BASE : NOC0_BASE;

    if (g_cfg.is_lead) {
        // Parallel QSA tail rollback across Leads 0..B-1 (or all 8 Leads split across 13 QSA layers when B==1!) + PLE!
        const bool par_qsa = (g_cfg.num_leads >= 8u);
        const bool split_qsa_b1 = (par_qsa && B == 1u);
        const uint32_t u_lo =
            split_qsa_b1 ? 0u : (par_qsa ? (g_cfg.core_idx < B ? g_cfg.core_idx : B) : (g_cfg.core_idx == 0u ? 0u : B));
        const uint32_t u_hi =
            split_qsa_b1 ? 1u
                         : (par_qsa ? (g_cfg.core_idx < B ? g_cfg.core_idx + 1u : B) : (g_cfg.core_idx == 0u ? B : B));
        for (uint32_t u = u_lo; u < u_hi; ++u) {
            const uint32_t ck = cmd.user_rb_slot[u];
            if (ck >= 4u)
                continue;
            const uint32_t uslot = cmd.user_slot[u];
            uint32_t q_idx = 0u, q_seen = 0u;
            for (uint32_t l = 0u; l <= max_l; ++l) {
                if (l == max_l && !(cmd.arg1 & (1u << u)))
                    continue;
                const uint32_t li = (l == max_l) ? 48u : l;
                if (layers[li].is_qsa && layers[li].aux_ckpt_addr != 0u) {
                    const uint32_t qs = q_seen++;
                    // Balance B==1: Leads 4..7 (no PLE!) take 8 QSA layers (2 each), Leads 0..3 take PLE + 1..2 QSA!
                    if (split_qsa_b1) {
                        const uint32_t owner_l = (qs < 8u) ? (4u + (qs & 3u)) : ((qs - 8u) & 3u);
                        if (g_cfg.core_idx != owner_l)
                            continue;
                    }
                    const uint32_t sl = q_idx & 1u;
                    const uint32_t buf = TT_BM_L1_LEAD_EXTRA_ADDR + sl * 10240u;
                    const uint32_t tch = uslot & 7u, tslot = uslot >> 3;
                    noc_wait_id(wr_noc, 6u + sl);
                    noc_read_sync(g_cfg.dram_coord[tch],
                                  layers[li].aux_ckpt_addr + (tslot * 4u + ck) * sizeof(BmQsaTail), buf,
                                  sizeof(BmQsaTail));
                    noc_write_async_on(wr_noc, g_cfg.dram_coord[tch],
                                       layers[li].aux_state_addr + tslot * sizeof(BmQsaTail), buf, sizeof(BmQsaTail),
                                       6u + sl);
                    ++q_idx;
                }
            }
            noc_wait_id(wr_noc, 6u);
            noc_wait_id(wr_noc, 7u);
        }
        if (ple.enabled && ple.ple_ckpt_addr != 0u) {
            const uint32_t s_lo = (g_cfg.num_leads >= 4u) ? (g_cfg.core_idx < 4u ? g_cfg.core_idx : 4u) : 0u;
            const uint32_t s_hi = (g_cfg.num_leads >= 4u) ? (g_cfg.core_idx < 4u ? g_cfg.core_idx + 1u : 4u) : 4u;
            for (uint32_t s = s_lo; s < s_hi; ++s) {
                for (uint32_t u = 0u; u < B; ++u) {
                    const uint32_t ck = cmd.user_rb_slot[u];
                    if (ck >= 4u)
                        continue;
                    const uint32_t uslot = cmd.user_slot[u];
                    noc_read_sync(g_cfg.dram_coord[s], ple.ple_ckpt_addr + (uslot * 4u + ck) * 46080u,
                                  TT_BM_L1_LEAD_EXTRA_ADDR + 0x06000u, 46080u);
                    noc_write_sync(g_cfg.dram_coord[s], ple.conv_hist_addr + uslot * 46080u,
                                   TT_BM_L1_LEAD_EXTRA_ADDR + 0x06000u, 46080u);
                }
            }
        }
        const uint32_t r_rb = ++g_round;
        const uint32_t wait_leads =
            split_qsa_b1 ? 8u : (par_qsa ? ((B > 4u) ? B : 4u) : (g_cfg.num_leads >= 4u ? 4u : 1u));
        if (g_cfg.core_idx == 0u) {
            for (uint32_t l = 1u; l < wait_leads; ++l)
                wait_exact(TT_BM_L1_HANDOFF_ADDR + l * 16u, r_rb);
            round_barrier_all(g_cfg.num_helpers, r_rb);
        } else {
            if (g_cfg.core_idx < wait_leads)
                post_sequenced(g_cfg.root_noc0, 0u, 0u, 0u, TT_BM_L1_HANDOFF_ADDR + g_cfg.core_idx * 16u, r_rb);
            wait_round(r_rb);
        }
        return;
    }

    // Helpers restore ALL 36 GDN layers' state + conv_hist with true 3-buffer overlapped DRAM R/W pipelining!
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const bool by_ch = (!l1_gdn) && (nh >= 64u && (nh % 8u) == 0u);
    const uint32_t ch = h & 7u, sub = h >> 3, sub_cnt = nh >> 3;
    const uint32_t max_c = (159u / nh) + 1u;
    if (l1_gdn) {
        const uint32_t ck = cmd.user_rb_slot[0];
        if (ck < 4u) {
            const uint32_t uslot = cmd.user_slot[0];
            struct L1RbSl {
                uint32_t cb;
                uint32_t ck0_dram;
                uint32_t slot_stride;
                uint32_t st_l1;
            };
            L1RbSl sls[32];
            uint32_t n_sl = 0u;
            uint32_t infl_cv = 0u;
            for (uint32_t l = 0u; l < max_l; ++l) {
                const BmLayerDesc &ld = layers[l];
                if (ld.is_qsa)
                    continue;
                if (ld.state_ckpt_addr != 0u) {
                    const uint32_t first_gs = ld.sub_idx * TT_Q38_GDN_SLICES;
                    for (uint32_t sl = 0u; sl < TT_Q38_GDN_SLICES; ++sl) {
                        const uint32_t gs = first_gs + sl;
                        if ((gs % nh) != h)
                            continue;
                        const uint32_t l1_slot = gs / nh;
                        if (l1_slot < 31u && n_sl < 32u) {
                            const uint32_t vh = sl >> 3, cb = sl & 7u;
                            sls[n_sl++] = {cb, ld.state_ckpt_addr + (uslot * 4u) * ld.state_slot_stride + vh * 8192u,
                                           ld.state_slot_stride, TT_BM_L1_GDN_STATE_ADDR + l1_slot * 8192u};
                        }
                    }
                }
                if (ld.aux_ckpt_addr != 0u) {
                    for (uint32_t i = 0u; h + i * nh < 160u; ++i) {
                        const uint32_t s = h + i * nh;
                        noc_read_async(g_cfg.dram_coord[s & 7u],
                                       ld.aux_ckpt_addr + (uslot * 4u + ck) * ld.aux_slot_stride + (s >> 3) * 192u,
                                       TT_BM_L1_GDN_CONV_ADDR + (ld.sub_idx * max_c + i) * 192u, 192u, 13u);
                        if (++infl_cv == 8u) {
                            noc_wait_id(NOC0_BASE, 13u);
                            infl_cv = 0u;
                        }
                    }
                }
            }
            if (n_sl > 0u) {
                const uint32_t red_l1 = TT_BM_L1_SCRATCH_ADDR + 0x01000u;
                const uint32_t pkt_base = TT_BM_L1_SCRATCH_ADDR + 0x02000u; // 2 x 2304 B ping-pong!
                gdn_record_pass1_replay();
                auto start_rb_read = [&](uint32_t idx, uint32_t slot) {
                    const auto &x = sls[idx];
                    noc_read_async(g_cfg.dram_coord[x.cb], x.ck0_dram, x.st_l1, 8192u, 10u + slot);
                    noc_read_async(g_cfg.dram_coord[x.cb], x.ck0_dram + x.slot_stride, pkt_base + slot * 2304u,
                                   sizeof(GdnReplayPkt), 10u + slot);
                };
                start_rb_read(0u, 0u);
                for (uint32_t i = 0u; i < n_sl; ++i) {
                    const uint32_t cur = i & 1u;
                    if (i + 1u < n_sl)
                        start_rb_read(i + 1u, cur ^ 1u);
                    noc_wait_id(NOC0_BASE, 10u + cur);
                    FENCE();
                    gdn_sfpu_replay_slice(sls[i].st_l1, pkt_base + cur * 2304u, ck + 1u, red_l1, i == 0u);
                }
            }
            noc_wait_id(NOC0_BASE, 13u);
        }
    } else if (nh >= 112u && by_ch) {
        // B > 1 480c silicon: overlapped 2-bank S_before + GdnReplayPkt SFPU replay + async DRAM writeback!
        const uint32_t red_l1 = TT_BM_L1_SCRATCH_ADDR + 0x08000u;
        bool has_pend = false, first_rb = true;
        uint32_t p_bank = 0u, p_ck = 0u, p_cb = 0u, p_dst = 0u, next_bank = 0u, infl_conv_l1 = 0u;
        auto finish_pend = [&]() {
            const uint32_t buf = TT_BM_L1_SCRATCH_ADDR + p_bank * 0x4000u;
            const uint32_t pkt = buf + 0x2000u;
            noc_wait_id(NOC0_BASE, 10u + p_bank);
            FENCE();
            if (first_rb) {
                gdn_record_pass1_replay();
            }
            gdn_sfpu_replay_slice(buf, pkt, p_ck + 1u, red_l1, first_rb);
            first_rb = false;
            noc_write_async_on(wr_noc, g_cfg.dram_coord[p_cb], p_dst, buf, 8192u, 6u + p_bank);
            has_pend = false;
        };
        for (uint32_t l = 0u; l < max_l; ++l) {
            const BmLayerDesc &ld = layers[l];
            if (ld.is_qsa)
                continue;
            for (uint32_t u = 0u; u < B; ++u) {
                const uint32_t ck = cmd.user_rb_slot[u];
                if (ck >= 4u)
                    continue;
                const uint32_t uslot = cmd.user_slot[u];
                if (ld.state_ckpt_addr != 0u) {
                    for (uint32_t vh = 0u; vh < TT_Q38_GDN_V_HEADS; ++vh) {
                        if (((u * TT_Q38_GDN_V_HEADS + vh) % sub_cnt) != sub)
                            continue;
                        const uint32_t bank = next_bank;
                        next_bank ^= 1u;
                        noc_wait_id(wr_noc, 6u + bank);
                        const uint32_t buf = TT_BM_L1_SCRATCH_ADDR + bank * 0x4000u;
                        const uint32_t pkt = buf + 0x2000u;
                        const uint32_t ck0 = ld.state_ckpt_addr + (uslot * 4u) * ld.state_slot_stride + vh * 8192u;
                        noc_read_async(g_cfg.dram_coord[ch], ck0, buf, 8192u, 10u + bank);
                        noc_read_async(g_cfg.dram_coord[ch], ck0 + ld.state_slot_stride, pkt, sizeof(GdnReplayPkt),
                                       10u + bank);
                        if (has_pend)
                            finish_pend();
                        p_bank = bank;
                        p_ck = ck;
                        p_cb = ch;
                        p_dst = ld.state_addr + uslot * ld.state_slot_stride + vh * 8192u;
                        has_pend = true;
                    }
                }
                if (ld.aux_ckpt_addr != 0u) {
                    constexpr uint32_t kGdnConvB8L1Addr = TT_BM_L1_GDN_CONV_B8_ADDR;
                    for (uint32_t i = 0u; h + i * nh < 160u; ++i) {
                        const uint32_t s = h + i * nh;
                        noc_read_async(g_cfg.dram_coord[s & 7u],
                                       ld.aux_ckpt_addr + (uslot * 4u + ck) * ld.aux_slot_stride + (s >> 3) * 192u,
                                       kGdnConvB8L1Addr + ((ld.sub_idx * 2u + i) * 8u + uslot) * 192u, 192u, 13u);
                        if (++infl_conv_l1 == 8u) {
                            noc_wait_id(NOC0_BASE, 13u);
                            infl_conv_l1 = 0u;
                        }
                    }
                }
            }
        }
        if (has_pend)
            finish_pend();
        noc_wait_id(NOC0_BASE, 13u);
        noc_wait_id(wr_noc, 6u);
        noc_wait_id(wr_noc, 7u);
    } else {
        // ttsim / non-112h fallback DRAM rollback (never executes on 480c silicon!).
        const uint32_t buf = TT_BM_L1_SCRATCH_ADDR;
        for (uint32_t l = 0u; l < max_l; ++l) {
            const BmLayerDesc &ld = layers[l];
            if (ld.is_qsa) continue;
            for (uint32_t u = 0u; u < B; ++u) {
                const uint32_t ck = cmd.user_rb_slot[u];
                if (ck >= 4u) continue;
                const uint32_t uslot = cmd.user_slot[u];
                if (ld.state_ckpt_addr != 0u) {
                    for (uint32_t sl = 0u; sl < TT_Q38_GDN_SLICES; ++sl) {
                        if (((u * TT_Q38_GDN_SLICES + sl) % nh) != h) continue;
                        const uint32_t vh = sl >> 3, cb = sl & 7u;
                        noc_read_sync(g_cfg.dram_coord[cb],
                                      ld.state_ckpt_addr + (uslot * 4u + ck) * ld.state_slot_stride + vh * 8192u, buf,
                                      8192u);
                        noc_write_sync(g_cfg.dram_coord[cb], ld.state_addr + uslot * ld.state_slot_stride + vh * 8192u,
                                       buf, 8192u);
                    }
                }
                if (ld.aux_ckpt_addr != 0u) {
                    for (uint32_t i = 0u; h + i * nh < 160u; ++i) {
                        const uint32_t s = h + i * nh;
                        noc_read_sync(g_cfg.dram_coord[s & 7u],
                                      ld.aux_ckpt_addr + (uslot * 4u + ck) * ld.aux_slot_stride + (s >> 3) * 192u, buf,
                                      192u);
                        noc_write_sync(g_cfg.dram_coord[s & 7u],
                                       ld.aux_state_addr + uslot * ld.aux_slot_stride + (s >> 3) * 192u, buf, 192u);
                    }
                }
            }
        }
    }
    const uint32_t r_rb = ++g_round;
    round_contribute(0u, 0u, 0u, h, r_rb);
    wait_round(r_rb);
}

} // namespace q38bm
