// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Batched PLE (Layer 1, B = 1..8 users x R_u = 1..5 tokens, R <= 32) for `brisc_qwen38_batch_mtp.cpp`:
// - Async host-overlapped PLE embedding upload (Chip 0 Root -> ERISC1 broadcast to all 4 chips!)
// - Single-read batched key_proj (160 strips/chip) & val_proj (40 strips/chip) across all R rows
// - 32-wide FP32 Tensix SFPU per-(user, token) stream update on Leads 0..3 + per-slot DRAM conv_hist & MTP ckpts!
#pragma once

#include "qwen38_bm_moe.h"

namespace q38bm {

// 100% SFPU PLE update for ONE token of stream `s` on Lead `s` (flat 2560 FP32 `hres_f32`, `[9][2560]` BF16 `hist_l1`).
[[gnu::noinline, gnu::optimize("Os")]] static void
bm_ple_sfpu_update_1tok(uint32_t pos, uint32_t hres_f32, uint32_t hist_l1, uint32_t key_bf16, uint32_t val_bf16,
                        uint32_t nk_l1, uint32_t nq_l1, uint32_t nc_l1, uint32_t cw_l1, uint32_t tmp_l1,
                        bool wait_hist_ck = false) {
    const uint32_t gated_l1 = tmp_l1;
    const uint32_t tmp_sc = tmp_l1 + 5120u;
    constexpr uint32_t kBlocks = TT_Q38_DIM >> 6; // 40

    // Pass 1: k_sq & q_sq
    sfpu_setup_f32(false);
    TTI_SFPLOADI(6u, 0u, 0u);
    TTI_SFPLOADI(7u, 0u, 0u);
    for (uint32_t b0 = 0u; b0 < kBlocks; b0 += 16u) {
        const uint32_t nb = (kBlocks - b0 < 16u) ? (kBlocks - b0) : 16u;
        sfpu_unpack_f32(hres_f32 + b0 * 256u, nb, 0u);
        sfpu_unpack_bf16_to_dst(key_bf16 + b0 * 128u, nb * 64u, 64u);
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint32_t r = b * 4u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 64u + r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 64u + r + 2u));
            TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
            TTI_SFPMAD(1u, 1u, 6u, 6u, 0u);
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, r + 2u));
            TTI_SFPMAD(2u, 2u, 7u, 7u, 0u);
            TTI_SFPMAD(3u, 3u, 7u, 7u, 0u);
        }
        wait_tensix(WAIT_SFPU);
        sfpu_restore_unpack_f32();
    }
    TTI_SFPSTORE(7u, 3u, 0u, 4u);
    TTI_SFPLOADI(7u, 0u, 0u);
    const float k_sq = sfpu_reduce_l67_scalar(tmp_sc);
    TTI_SFPLOAD(6u, 3u, 0u, 4u);
    TTI_SFPLOADI(7u, 0u, 0u);
    const float q_sq = sfpu_reduce_l67_scalar(tmp_sc);
    const float ik = q38_rsqrtf(k_sq * (1.0f / float(TT_Q38_DIM)) + kRmsEps);
    const float iq = q38_rsqrtf(q_sq * (1.0f / float(TT_Q38_DIM)) + kRmsEps);

    // Pass 2: dot(kn, qn) -> gate
    sfpu_setup_f32(false);
    sfpu_load_f32_imm<4u>(ik);
    sfpu_load_f32_imm<5u>(iq);
    TTI_SFPLOADI(6u, 0u, 0u);
    TTI_SFPLOADI(7u, 0u, 0u);
    for (uint32_t b0 = 0u; b0 < kBlocks; b0 += 16u) {
        const uint32_t nb = (kBlocks - b0 < 16u) ? (kBlocks - b0) : 16u;
        sfpu_unpack_f32(hres_f32 + b0 * 256u, nb, 0u);
        sfpu_unpack_bf16_to_dst(key_bf16 + b0 * 128u, nb * 64u, 64u);
        sfpu_unpack_bf16_to_dst(nk_l1 + b0 * 128u, nb * 64u, 128u);
        sfpu_unpack_bf16_to_dst(nq_l1 + b0 * 128u, nb * 64u, 192u);
        for (uint32_t b = 0u; b < nb; ++b) {
            for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                const uint32_t r = b * 4u + eo;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 64u + r));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 128u + r));
                TTI_SFPADD(10u, 1u, 10u, 1u, 0u);
                TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
                TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r));
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 192u + r));
                TTI_SFPADD(10u, 3u, 10u, 3u, 0u);
                TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
                TTI_SFPMUL(2u, 3u, 9u, 2u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 2u, 2u, 1u);
                if (eo == 0u)
                    TTI_SFPMAD(0u, 2u, 6u, 6u, 0u);
                else
                    TTI_SFPMAD(0u, 2u, 7u, 7u, 0u);
            }
        }
        wait_tensix(WAIT_SFPU);
        sfpu_restore_unpack_f32();
    }
    const float dot = sfpu_reduce_l67_scalar(tmp_sc) * kInvSqrt2560;
    const float ad = q38_fabsf(dot);
    const float root = q38_sqrtf(ad > 1e-6f ? ad : 1e-6f);
    const float gate = q38_sigmoid(dot == 0.0f ? 0.0f : (dot < 0.0f ? -root : root));

    // Pass 3: gated = bf16(val * gate) + g_sq
    sfpu_setup_f32(true);
    sfpu_load_f32_imm<5u>(gate);
    TTI_SFPLOADI(6u, 0u, 0u);
    TTI_SFPLOADI(7u, 0u, 0u);
    for (uint32_t b0 = 0u; b0 < kBlocks; b0 += 16u) {
        const uint32_t nb = (kBlocks - b0 < 16u) ? (kBlocks - b0) : 16u;
        sfpu_unpack_bf16_to_dst(val_bf16 + b0 * 128u, nb * 64u, 0u);
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint32_t r = b * 4u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
            TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
            TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 2u, 2u, 1u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, r + 2u));
            TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
            TTI_SFPMAD(2u, 2u, 7u, 7u, 0u);
        }
        sfpu_pack_blocks(0u, nb, gated_l1 + b0 * 128u);
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_FPU);
    cfg(1u, (uint32_t(DataFormat::BF16) << 17) | (uint32_t(DataFormat::BF16) << 21) |
                (uint32_t(DataFormat::FP32) << 25) | (1u << 29));
    cfg(70u, 0x00000001u);
    cfg(12u, 64u << 16);
    const float g_sq = sfpu_reduce_l67_scalar(tmp_sc);
    const float ig = q38_rsqrtf(g_sq * (1.0f / float(TT_Q38_DIM)) + kRmsEps);

    // Pass 4: nb + 4-tap dilated conv1d + SiLU + H_res update!
    const uint32_t slot = pos % TT_Q38_PLE_CONV_SLOTS;
    const uint32_t taps[3] = {(slot + 0u) % TT_Q38_PLE_CONV_SLOTS, (slot + 3u) % TT_Q38_PLE_CONV_SLOTS,
                              (slot + 6u) % TT_Q38_PLE_CONV_SLOTS};
    sfpu_setup_f32(false);
    for (uint32_t b0 = 0u; b0 < kBlocks; b0 += 16u) {
        const uint32_t nb = (kBlocks - b0 < 16u) ? (kBlocks - b0) : 16u;
        const uint32_t boff = b0 * 128u;
        sfpu_unpack_bf16_to_dst(gated_l1 + boff, nb * 64u, 0u);
        sfpu_unpack_bf16_to_dst(nc_l1 + boff, nb * 64u, 64u);
        sfpu_unpack_bf16_to_dst(cw_l1 + 3u * 5120u + boff, nb * 64u, 128u);
        sfpu_load_f32_imm<5u>(ig);
        for (uint32_t b = 0u; b < nb; ++b) {
            for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                const uint32_t r = b * 4u + eo;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 64u + r));
                TTI_SFPADD(10u, 1u, 10u, 1u, 0u);
                TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 64u + r));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 128u + r));
                TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r));
            }
        }
        for (uint32_t tp = 0u; tp < 3u; ++tp) {
            sfpu_unpack_bf16_to_dst(hist_l1 + taps[tp] * 5120u + boff, nb * 64u, 128u);
            sfpu_unpack_bf16_to_dst(cw_l1 + tp * 5120u + boff, nb * 64u, 192u);
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint32_t r = b * 4u;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 128u + r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 192u + r + 0u));
                TTI_SFPMAD(1u, 2u, 0u, 0u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 2u));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 128u + r + 2u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 192u + r + 2u));
                TTI_SFPMAD(1u, 2u, 0u, 0u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 2u));
            }
        }
        wait_tensix(WAIT_UNPACK0 | WAIT_FPU);
        if (b0 == 0u && wait_hist_ck) {
            noc_wait_id(NOC0_BASE, 8u);
        }
        cfg(1u, (uint32_t(DataFormat::BF16) << 17) | (uint32_t(DataFormat::BF16) << 21) |
                    (uint32_t(DataFormat::BF16) << 25) | (1u << 29));
        cfg(70u, 0x00000551u);
        cfg(12u, 32u << 16);
        sfpu_pack_blocks(64u, nb, hist_l1 + slot * 5120u + boff);

        sfpu_setup_f32(false);
        sfpu_unpack_f32(hres_f32 + b0 * 256u, nb, 128u);
        sfpu_unpack_bf16_to_dst(gated_l1 + boff, nb * 64u, 192u);
        for (uint32_t b = 0u; b < nb; ++b) {
            for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                const uint32_t r = b * 4u + eo;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r));
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                sfpu_silu_lreg0();
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 192u + r));
                TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 128u + r));
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r));
            }
        }
        sfpu_pack_blocks(0u, nb, hres_f32 + b0 * 256u);
    }
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void
ple_write_3slots(uint32_t s, const uint32_t my_sl[3], uint32_t hist_l1, uint32_t dst_base, uint32_t &ck_infl) {
    if (ck_infl + 3u > 8u) {
        noc_wait_id(NOC0_BASE, 8u);
        ck_infl = 0u;
    }
    for (uint32_t j = 0u; j < 3u; ++j) {
        const uint32_t off = my_sl[j] * 5120u;
        noc_write_async(g_cfg.dram_coord[s], dst_base + off, hist_l1 + off, 5120u, 8u);
    }
    ck_infl += 3u;
}

[[gnu::noinline, gnu::optimize("Os")]] static void ple_gather_kv_1tok(uint32_t s, uint32_t lr, uint32_t rc,
                                                                      uint32_t k_slice, uint32_t v_slice,
                                                                      uint32_t val_strips, uint32_t k1_bf16,
                                                                      uint32_t v1_bf16) {
    auto *kp = (uint32_t *)k1_bf16;
    for (uint32_t st = 0u; st < 160u; ++st) {
        const auto *sp = (const uint32_t *)(TT_BM_L1_SUB_BUF_ADDR + s * k_slice + (st * rc + lr) * 32u);
        for (uint32_t w = 0u; w < 8u; ++w)
            kp[st * 8u + w] = sp[w];
    }
    auto *vp = (uint32_t *)v1_bf16;
    for (uint32_t c = 0u; c < g_cfg.num_chips; ++c) {
        for (uint32_t st = 0u; st < val_strips; ++st) {
            const auto *sp = (const uint32_t *)(TT_BM_L1_SUB_BUF_ADDR + 0x54000u + c * v_slice + (st * rc + lr) * 32u);
            for (uint32_t w = 0u; w < 8u; ++w)
                vp[(c * val_strips + st) * 8u + w] = sp[w];
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void ple_copy_hres_rows(uint32_t hres_base, uint32_t flat_base,
                                                                      uint32_t flat_stride, uint32_t r0, uint32_t rc,
                                                                      uint32_t ns_own, uint32_t h_gstr, bool row1,
                                                                      bool to_flat) {
    for (uint32_t lr = 0u; lr < rc; ++lr) {
        const uint32_t r = r0 + lr, gr = r >> 3, rr = r & 7u;
        auto *fp = (uint32_t *)(flat_base + lr * flat_stride);
        if (row1) {
            auto *hp = (uint32_t *)hres_base;
            for (uint32_t w = 0u; w < ns_own * 16u; ++w) {
                if (to_flat)
                    fp[w] = hp[w];
                else
                    hp[w] = fp[w];
            }
        } else {
            const uint32_t hbase = hres_base + gr * h_gstr;
            for (uint32_t st = 0u; st < ns_own; ++st) {
                auto *hp = (uint32_t *)(hbase + (st * 8u + rr) * 64u);
                for (uint32_t l = 0u; l < 16u; ++l) {
                    if (to_flat)
                        fp[st * 16u + l] = hp[l];
                    else
                        hp[l] = fp[st * 16u + l];
                }
            }
        }
    }
    FENCE_L1();
}

// Run Layer 1 Batched PLE (`B` users x `R_u` consecutive tokens, `R <= 32`):
[[gnu::noinline, gnu::optimize("Os")]] static void ple_pass_users_os(uint32_t B, uint32_t R_u, uint32_t r0, uint32_t r1,
                                                                     uint32_t ng, uint32_t nh, uint32_t &u_first,
                                                                     uint32_t &u_cnt, bool &mod3_ple,
                                                                     uint32_t &ple_workers) {
    u_first = B;
    uint32_t u_last = 0u;
    for (uint32_t u = 0u; u < B; ++u) {
        if ((u + 1u) * R_u > r0 && u * R_u < r1) {
            if (u < u_first)
                u_first = u;
            u_last = u + 1u;
        }
    }
    u_cnt = u_last - u_first;
    mod3_ple = (R_u > 1u) && (ng <= 2u || (16u % R_u) == 0u) && (nh >= 12u * u_cnt) && (12u * u_cnt <= 56u);
    ple_workers = mod3_ple ? (12u * u_cnt) : (4u * u_cnt);
}

[[gnu::noinline, gnu::optimize("Os")]] static void ple_read_weights_os(uint32_t s, const BmPleDesc &ple, uint32_t nk_l1,
                                                                       uint32_t nq_l1, uint32_t nc_l1, uint32_t cw_l1) {
    noc_read_async(g_cfg.dram_coord[s], ple.norm_key_addr, nk_l1, 5120u, ID_SYNC);
    noc_read_async(g_cfg.dram_coord[s], ple.norm_query_addr, nq_l1, 5120u, ID_SYNC);
    noc_read_async(g_cfg.dram_coord[s], ple.norm_conv_addr, nc_l1, 5120u, ID_SYNC);
    noc_read_async(g_cfg.dram_coord[s], ple.conv_w_addr, cw_l1, 20480u, ID_SYNC);
}

// Host uploaded tiled [G][160][8][16] BF16 (or flat [2560] for R=1) to Chip 0 Root's TT_BM_L1_PLE_EMB_ADDR!
[[gnu::noinline, gnu::optimize("Os")]] static void run_ple_step(const BmPleDesc &ple, const BmCmd &cmd, bool do_write,
                                                                const float *prev_inj, uint32_t ple_wait_seq = 0u,
                                                                uint32_t ttsim_hres_dram = 0u) {
    const uint32_t rows = cmd.rows, B = cmd.batch_size, R_u = cmd.rows_per_u;
    const bool row1 = (rows == 1u);
    const uint32_t ng = row1 ? 1u : ((rows + 7u) >> 3);
    const bool save_ckpt = ((cmd.flags & TT_BM_FLAG_SAVE_CKPT) != 0u) && (R_u > 1u);
    const uint32_t emb_bytes = row1 ? (TT_Q38_DIM * 2u) : (ng * TT_BM_X_GROUP_STRIDE);

    const uint32_t r_bcast = ++g_round;
    constexpr uint32_t kSb = TT_Q38_DIM * 17u;
    const uint32_t key_strips = 640u / g_cfg.num_chips; // 160 (4ch) or 640 (1ch)
    const uint32_t val_strips = 160u / g_cfg.num_chips; // 40 (4ch) or 160 (1ch)
    const uint32_t k_chunks = key_strips / 160u;
    const uint32_t rk_base = g_round + 1u;
    g_round += k_chunks;
    const uint32_t rv = ++g_round;
    const uint32_t r_go = ++g_round;
    const uint32_t r_done = ++g_round;
    const uint32_t r_post = ++g_round;
    const uint32_t r_p2_base = g_round + 1u;
    g_round += 12u; // reserve rounds for 2nd macro-pass when ng > 2!
    const bool use_gr32 = gr32_enabled();
    const bool par_ple_helpers = use_gr32 || (g_cfg.num_leads >= 8u && g_cfg.num_helpers >= 32u && B >= 2u);

    // 1. Apply pending Layer 0 MoE GR Write to H_res[0..3] across all 64 owners (or 1-lead ttsim), sync before X_ACT mcast!
    if (do_write) {
        bm_apply_final_gr_write(rows, prev_inj, ttsim_hres_dram);
        if (use_gr32 && gr32_is_owner()) {
            uint32_t s = 0u, q = 0u;
            gr32_my_sq(s, q);
            const uint32_t id = gr32_owner_id(s, q);
            if (id > 0u) round_contribute(0u, 0u, 0u, id, r_bcast);
            else for (uint32_t l = 1u; l < 64u; ++l) wait_exact(TT_BM_L1_ROUND_SEQ_ADDR + l * 16u, r_bcast);
        }
    }

    if (g_cfg.is_lead) {
        // 2. Broadcast host-uploaded PLE embedding from Chip 0 Root to all chips' X_ACT!
        if (g_cfg.core_idx == 0u) {
            if (g_cfg.chip_idx == 0u && ple_wait_seq != 0u) {
                wait_exact(TT_BM_L1_PLE_SEQ_ADDR, ple_wait_seq);
            }
            // Chip 0 sends emb_bytes via ERISC1 AG into SUB_BUF (1 or 2 chunks of <= 80 KB)!
            const uint32_t n_ch = (emb_bytes > 81920u) ? 2u : 1u;
            for (uint32_t ch_i = 0u; ch_i < n_ch; ++ch_i) {
                const uint32_t off = ch_i * 81920u;
                const uint32_t len = (emb_bytes - off < 81920u) ? (emb_bytes - off) : 81920u;
                if (g_cfg.chip_idx == 0u)
                    noc_write_sync(g_my_noc0, TT_BM_L1_SUB_BUF_ADDR, TT_BM_L1_PLE_EMB_ADDR + off, len);
                if (g_cfg.num_chips > 1u)
                    bm_ring_ag_root(TT_BM_L1_SUB_BUF_ADDR, (len + 255u) & ~255u);
                mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR, TT_BM_L1_X_ACT_ADDR + off, len);
                if (ch_i + 1u < n_ch) {
                    while (PHYS_RD32(NOC0_BASE + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
                    }
                    noc_wait_wr_sent(NOC0_BASE, ID_CAST);
                    if (g_cfg.is_silicon) {
                        while (PHYS_RD32(NOC1_BASE + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
                        }
                        noc_wait_wr_sent(NOC1_BASE, ID_CAST);
                    }
                }
            }
            round_release(r_bcast);
        }

        // 3. Process key_proj & val_proj in macro-passes of <= 16 rows (g0 = 0, then g0 = 2 if ng > 2)!
        //    Each macro-pass outputs row-major key[4][r_cnt][2560 BF16] (<= 320 KB) at SUB_BUF+0
        //    and val[r_cnt][2560 BF16] (<= 80 KB) at SUB_BUF+0x50000!
        for (uint32_t pass = 0u; pass < (ng > 2u ? 2u : 1u); ++pass) {
            const uint32_t g0 = pass * 2u;
            const uint32_t r0 = g0 * 8u;
            const uint32_t r1 = (r0 + 16u < rows) ? (r0 + 16u) : rows;
            const uint32_t rc = r1 - r0;
            const uint32_t rk0 = (pass == 0u) ? rk_base : r_p2_base;
            const uint32_t rv_p = (pass == 0u) ? rv : (r_p2_base + k_chunks);
            const uint32_t rgo_p = (pass == 0u) ? r_go : (r_p2_base + k_chunks + 1u);
            const uint32_t rd_p = (pass == 0u) ? r_done : (r_p2_base + k_chunks + 2u);
            const uint32_t rpost_p = (pass == 0u) ? r_post : (r_p2_base + k_chunks + 3u);
            const uint32_t k_slice = (160u * rc * 32u + 255u) & ~255u;
            const uint32_t v_slice = (val_strips * rc * 32u + 255u) & ~255u;

            for (uint32_t ck = 0u; ck < k_chunks; ++ck) {
                if (g_cfg.core_idx == 0u) {
                    round_gather_eth(160u, TT_BM_L1_SUB_BUF_ADDR + ck * k_slice, k_slice, rk0 + ck);
                }
            }
            if (g_cfg.core_idx == 0u) {
                round_gather_eth(val_strips, TT_BM_L1_SUB_BUF_ADDR + 0x54000u, v_slice, rv_p);
                wait_round(rv_p);
            } else {
                wait_round(rv_p);
            }

            if (par_ple_helpers) {
                uint32_t u_first = 0u, u_cnt = 0u, ple_workers = 0u;
                bool mod3_ple = false;
                ple_pass_users_os(B, R_u, r0, r1, ng, g_cfg.num_helpers, u_first, u_cnt, mod3_ple, ple_workers);
                const uint32_t ns_own = use_gr32 ? 10u : 80u;
                const uint32_t h_gstr = use_gr32 ? 5120u : 40960u;
                ple_copy_hres_rows(TT_BM_L1_LEAD_HRES_ADDR, TT_BM_L1_LEAD_NORM_ADDR, 5120u, r0, rc, ns_own, h_gstr,
                                   row1, true);
                if (g_cfg.core_idx > 0u) {
                    if (use_gr32) {
                        uint32_t s = 0u, q = 0u;
                        gr32_my_sq(s, q);
                        round_contribute(0u, 0u, 0u, gr32_owner_id(s, q), rgo_p);
                    } else {
                        post_sequenced(g_cfg.root_noc0, 0u, 0u, 0u, TT_BM_L1_HANDOFF_ADDR + g_cfg.core_idx * 16u,
                                       rgo_p);
                    }
                    wait_round(rd_p);
                } else {
                    if (use_gr32) {
                        for (uint32_t l = 1u; l < 64u; ++l)
                            wait_exact(TT_BM_L1_ROUND_SEQ_ADDR + l * 16u, rgo_p);
                    } else {
                        for (uint32_t l = 1u; l < 8u; ++l)
                            wait_exact(TT_BM_L1_HANDOFF_ADDR + l * 16u, rgo_p);
                    }
                    round_release(rgo_p);
                    round_collect(ple_workers, rd_p);
                    round_release(rd_p);
                    wait_round(rd_p);
                }
                ple_copy_hres_rows(TT_BM_L1_LEAD_HRES_ADDR, TT_BM_L1_LEAD_NORM_ADDR, 5120u, r0, rc, ns_own, h_gstr,
                                   row1, false);
                if (use_gr32) {
                    if (g_cfg.core_idx > 0u) {
                        uint32_t s = 0u, q = 0u;
                        gr32_my_sq(s, q);
                        round_contribute(0u, 0u, 0u, gr32_owner_id(s, q), rpost_p);
                        wait_round(rpost_p);
                    } else {
                        for (uint32_t l = 1u; l < 64u; ++l)
                            wait_exact(TT_BM_L1_ROUND_SEQ_ADDR + l * 16u, rpost_p);
                        round_release(rpost_p);
                        wait_round(rpost_p);
                    }
                }
                continue;
            }

            // Leads 0..3 & 4..7 update streams 0..3 IN PARALLEL (split users 50/50 when >=2 users in pass)!
            auto update_stream_range = [&](uint32_t s, uint32_t hres_half0, uint32_t hres_half1, uint32_t u_lo,
                                           uint32_t u_hi) __attribute__((noinline, optimize("Os"))) {
                const uint32_t work = TT_BM_L1_LEAD_EXTRA_ADDR + 0x04000u; // 116 KB scratch on Lead!
                const uint32_t nk_l1 = work;
                const uint32_t nq_l1 = nk_l1 + 5120u;
                const uint32_t nc_l1 = nq_l1 + 5120u;
                const uint32_t cw_l1 = nc_l1 + 5120u;     // 20480 B
                const uint32_t hist_l1 = cw_l1 + 20480u;  // 46080 B
                const uint32_t h1_f32 = hist_l1 + 46080u; // 10240 B flat 1-tok H_res
                const uint32_t k1_bf16 = h1_f32 + 10240u; // 5120 B
                const uint32_t v1_bf16 = k1_bf16 + 5120u; // 5120 B
                const uint32_t tmp_l1 = v1_bf16 + 5120u;  // 6 KB -> total ~116 KB <= 148 KB!
                ple_read_weights_os(s, ple, nk_l1, nq_l1, nc_l1, cw_l1);
                noc_wait_id(NOC0_BASE, ID_SYNC);
                FENCE();

                for (uint32_t u = u_lo; u < u_hi; ++u) {
                    const uint32_t ur0 = u * R_u, ur1 = ur0 + R_u;
                    if (ur1 <= r0 || ur0 >= r1)
                        continue;
                    const uint32_t uslot = cmd.user_slot[u];
                    noc_read_sync(g_cfg.dram_coord[s], ple.conv_hist_addr + uslot * 46080u, hist_l1, 46080u);
                    for (uint32_t t = 0u; t < R_u; ++t) {
                        const uint32_t r = ur0 + t;
                        if (r < r0 || r >= r1)
                            continue;
                        const uint32_t lr = r - r0;
                        ple_gather_kv_1tok(s, lr, rc, k_slice, v_slice, val_strips, k1_bf16, v1_bf16);
                        ple_copy_hres_rows(hres_half0, h1_f32, 5120u, r, 1u, 80u, 40960u, row1, true);
                        ple_copy_hres_rows(hres_half1, h1_f32 + 5120u, 5120u, r, 1u, 80u, 40960u, row1, true);
                        bm_ple_sfpu_update_1tok(cmd.user_pos[u] + t, h1_f32, hist_l1, k1_bf16, v1_bf16, nk_l1, nq_l1,
                                                nc_l1, cw_l1, tmp_l1);
                        ple_copy_hres_rows(hres_half0, h1_f32, 5120u, r, 1u, 80u, 40960u, row1, false);
                        ple_copy_hres_rows(hres_half1, h1_f32 + 5120u, 5120u, r, 1u, 80u, 40960u, row1, false);
                        if (save_ckpt && ple.ple_ckpt_addr != 0u && t + 1u < R_u && t < 4u) {
                            noc_write_sync(g_cfg.dram_coord[s], ple.ple_ckpt_addr + (uslot * 4u + t) * 46080u, hist_l1,
                                           46080u);
                        }
                    }
                    noc_write_sync(g_cfg.dram_coord[s], ple.conv_hist_addr + uslot * 46080u, hist_l1, 46080u);
                }
            };

            if (g_cfg.core_idx == 0u) {
                for (uint32_t s = 0u; s < 4u; ++s) {
                    if (row1) {
                        const uint32_t h0 = TT_BM_L1_LEAD_HRES_ADDR + s * 10240u;
                        update_stream_range(s, h0, h0 + 5120u, 0u, B);
                    } else {
                        const uint32_t gcnt = (r1 - r0 + 7u) >> 3;
                        for (uint32_t gi = 0u; gi < gcnt; ++gi) {
                            noc_read_sync(g_cfg.dram_coord[s], ttsim_hres_dram + ((g0 + gi) * 2u + 0u) * 40960u,
                                          TT_BM_L1_LEAD_HRES_ADDR + gi * 40960u, 40960u);
                            noc_read_sync(g_cfg.dram_coord[s], ttsim_hres_dram + ((g0 + gi) * 2u + 1u) * 40960u,
                                          TT_BM_L1_LEAD_NORM_ADDR + gi * 40960u, 40960u);
                        }
                        update_stream_range(s, TT_BM_L1_LEAD_HRES_ADDR - g0 * 40960u,
                                            TT_BM_L1_LEAD_NORM_ADDR - g0 * 40960u, 0u, B);
                        for (uint32_t gi = 0u; gi < gcnt; ++gi) {
                            noc_write_sync(g_cfg.dram_coord[s], ttsim_hres_dram + ((g0 + gi) * 2u + 0u) * 40960u,
                                           TT_BM_L1_LEAD_HRES_ADDR + gi * 40960u, 40960u);
                            noc_write_sync(g_cfg.dram_coord[s], ttsim_hres_dram + ((g0 + gi) * 2u + 1u) * 40960u,
                                           TT_BM_L1_LEAD_NORM_ADDR + gi * 40960u, 40960u);
                        }
                    }
                }
                round_release(rd_p);
            }
        }
        return;
    }

    // Helpers compute key_proj & val_proj per macro-pass (<= 16 rows)!
    wait_round(r_bcast);
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const uint32_t out_gstride = row1 ? 32u : 256u;
    for (uint32_t pass = 0u; pass < (ng > 2u ? 2u : 1u); ++pass) {
        const uint32_t g0 = pass * 2u;
        const uint32_t r0 = g0 * 8u;
        const uint32_t r1 = (r0 + 16u < rows) ? (r0 + 16u) : rows;
        const uint32_t rc = r1 - r0;
        const uint32_t rk0 = (pass == 0u) ? rk_base : r_p2_base;
        const uint32_t rv_p = (pass == 0u) ? rv : (r_p2_base + k_chunks);
        const uint32_t rgo_p = (pass == 0u) ? r_go : (r_p2_base + k_chunks + 1u);
        const uint32_t rd_p = (pass == 0u) ? r_done : (r_p2_base + k_chunks + 2u);
        const uint32_t rpost_p = (pass == 0u) ? r_post : (r_p2_base + k_chunks + 3u);
        const uint32_t k_slice = (160u * rc * 32u + 255u) & ~255u;
        const uint32_t v_slice = (val_strips * rc * 32u + 255u) & ~255u;
        const uint32_t x_base = TT_BM_L1_X_ACT_ADDR + (row1 ? 0u : (g0 * TT_BM_X_GROUP_STRIDE));

        mvmul_setup(TT_Q38_WFMT_BFP8, TT_Q38_DIM / 16u, x_base, false, row1);
        for (uint32_t ck = 0u; ck < k_chunks; ++ck) {
            for (uint32_t ls = h; ls < 160u; ls += nh) {
                const uint32_t gs = ck * 160u + ls;
                noc_read_sync(g_cfg.dram_coord[gs & 7u], ple.key_proj_addr + (gs >> 3) * kSb, TT_BM_L1_W_STAGE_ADDR,
                              kSb);
                const uint32_t out_l1 = TT_BM_L1_SCRATCH_ADDR;
                noc_wait_wr_sent(NOC0_BASE, 0u);
                if (g_cfg.is_silicon)
                    noc_wait_wr_sent(NOC1_BASE, 0u);
                mvmul_strip_groups<false>(TT_BM_L1_W_STAGE_ADDR, x_base, TT_BM_X_GROUP_STRIDE, out_l1, out_gstride,
                                          TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP8, rc);
                round_contribute(out_l1, TT_BM_L1_SUB_BUF_ADDR + (ck + g_cfg.chip_idx) * k_slice + ls * (rc * 32u),
                                 rc * 32u, ls, rk0 + ck);
            }
            if (ck + 1u == k_chunks && h < val_strips) {
                noc_read_async(g_cfg.dram_coord[h & 7u], ple.val_proj_addr + (h >> 3) * kSb, TT_BM_L1_W_PREFETCH_ADDR,
                               kSb, ID_PREFETCH);
            }
            wait_round(rk0 + ck);
        }
        for (uint32_t ls = h; ls < val_strips; ls += nh) {
            uint32_t stage = TT_BM_L1_W_STAGE_ADDR;
            if (ls == h) {
                noc_wait_id(NOC0_BASE, ID_PREFETCH);
                stage = TT_BM_L1_W_PREFETCH_ADDR;
            } else {
                noc_read_sync(g_cfg.dram_coord[ls & 7u], ple.val_proj_addr + (ls >> 3) * kSb, stage, kSb);
            }
            const uint32_t out_l1 = TT_BM_L1_SCRATCH_ADDR;
            noc_wait_wr_sent(NOC0_BASE, 0u);
            if (g_cfg.is_silicon)
                noc_wait_wr_sent(NOC1_BASE, 0u);
            mvmul_strip_groups<false>(stage, x_base, TT_BM_X_GROUP_STRIDE, out_l1, out_gstride, TT_Q38_DIM / 16u,
                                      TT_Q38_WFMT_BFP8, rc);
            round_contribute(out_l1, TT_BM_L1_SUB_BUF_ADDR + 0x54000u + g_cfg.chip_idx * v_slice + ls * (rc * 32u),
                             rc * 32u, ls, rv_p);
        }
        wait_round(rv_p);
        if (par_ple_helpers) {
            uint32_t u_first = 0u, u_cnt = 0u, ple_workers = 0u;
            bool mod3_ple = false;
            ple_pass_users_os(B, R_u, r0, r1, ng, nh, u_first, u_cnt, mod3_ple, ple_workers);
            if (h < ple_workers) {
                const uint32_t m = mod3_ple ? (h % 3u) : 0u;
                const uint32_t su = mod3_ple ? (h / 3u) : h;
                const uint32_t s = su / u_cnt;
                const uint32_t u = u_first + (su - s * u_cnt);
                const uint32_t uslot = cmd.user_slot[u];
                const uint32_t pos0 = cmd.user_pos[u];
                const uint32_t my_sl[3] = {(pos0 + m) % 9u, (pos0 + m + 3u) % 9u, (pos0 + m + 6u) % 9u};
                // 116 KB scratch at SCRATCH+0x01000..0x1E000 (strictly < 0x120000 -> safe for BOTH B=1 AND B>1!).
                const uint32_t work = TT_BM_L1_SCRATCH_ADDR + 0x01000u;
                const uint32_t nk_l1 = work;
                const uint32_t nq_l1 = nk_l1 + 5120u;
                const uint32_t nc_l1 = nq_l1 + 5120u;
                const uint32_t cw_l1 = nc_l1 + 5120u;
                const uint32_t hist_l1 = cw_l1 + 20480u;
                const uint32_t h1_f32 = hist_l1 + 46080u;
                const uint32_t k1_bf16 = h1_f32 + 10240u;
                const uint32_t v1_bf16 = k1_bf16 + 5120u;
                const uint32_t tmp_l1 = v1_bf16 + 5120u;
                const uint32_t wr_noc = g_cfg.is_silicon ? NOC1_BASE : NOC0_BASE;
                ple_read_weights_os(s, ple, nk_l1, nq_l1, nc_l1, cw_l1);
                if (mod3_ple) {
                    for (uint32_t j = 0u; j < 3u; ++j) {
                        const uint32_t off = my_sl[j] * 5120u;
                        noc_read_async(g_cfg.dram_coord[s], ple.conv_hist_addr + uslot * 46080u + off, hist_l1 + off,
                                       5120u, 10u);
                    }
                } else {
                    noc_read_async(g_cfg.dram_coord[s], ple.conv_hist_addr + uslot * 46080u, hist_l1, 46080u, 10u);
                }
                wait_round(rgo_p);
                noc_wait_id(NOC0_BASE, ID_SYNC);
                noc_wait_id(NOC0_BASE, 10u);
                FENCE();
                uint32_t ck_infl = 0u;
                bool hist_ck_infl = false;
                if (mod3_ple && save_ckpt && ple.ple_ckpt_addr != 0u) {
                    for (uint32_t ck = 0u; ck < m && ck + 1u < R_u && ck < 4u; ++ck) {
                        ple_write_3slots(s, my_sl, hist_l1, ple.ple_ckpt_addr + (uslot * 4u + ck) * 46080u, ck_infl);
                    }
                    hist_ck_infl = (ck_infl > 0u);
                }
                const uint32_t t_step = mod3_ple ? 3u : 1u;
                for (uint32_t t = m; t < R_u; t += t_step) {
                    const uint32_t r = u * R_u + t;
                    if (r < r0 || r >= r1)
                        continue;
                    const uint32_t lr = r - r0;
                    noc_wait_id(wr_noc, 6u);
                    noc_read_async(g_cfg.lead_coords[s], TT_BM_L1_LEAD_NORM_ADDR + lr * 5120u, h1_f32, 5120u, ID_SYNC);
                    noc_read_async(g_cfg.lead_coords[s + 4u], TT_BM_L1_LEAD_NORM_ADDR + lr * 5120u, h1_f32 + 5120u,
                                   5120u, ID_SYNC);
                    ple_gather_kv_1tok(s, lr, rc, k_slice, v_slice, val_strips, k1_bf16, v1_bf16);
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                    FENCE_L1();
                    bm_ple_sfpu_update_1tok(pos0 + t, h1_f32, hist_l1, k1_bf16, v1_bf16, nk_l1, nq_l1, nc_l1, cw_l1,
                                            tmp_l1, hist_ck_infl);
                    if (hist_ck_infl) {
                        ck_infl = 0u;
                        hist_ck_infl = false;
                    }
                    FENCE();
                    noc_write_async_on(wr_noc, g_cfg.lead_coords[s], TT_BM_L1_LEAD_NORM_ADDR + lr * 5120u, h1_f32,
                                       5120u, 6u);
                    noc_write_async_on(wr_noc, g_cfg.lead_coords[s + 4u], TT_BM_L1_LEAD_NORM_ADDR + lr * 5120u,
                                       h1_f32 + 5120u, 5120u, 6u);
                    if (save_ckpt && ple.ple_ckpt_addr != 0u) {
                        if (mod3_ple) {
                            for (uint32_t ck = t; ck < t + 3u && ck + 1u < R_u && ck < 4u; ++ck) {
                                ple_write_3slots(s, my_sl, hist_l1, ple.ple_ckpt_addr + (uslot * 4u + ck) * 46080u,
                                                 ck_infl);
                            }
                            hist_ck_infl = (ck_infl > 0u);
                        } else if (t + 1u < R_u && t < 4u) {
                            noc_write_async(g_cfg.dram_coord[s], ple.ple_ckpt_addr + (uslot * 4u + t) * 46080u, hist_l1,
                                            46080u, 8u);
                            hist_ck_infl = true;
                        }
                    }
                }
                if (mod3_ple) {
                    ple_write_3slots(s, my_sl, hist_l1, ple.conv_hist_addr + uslot * 46080u, ck_infl);
                } else {
                    noc_write_async(g_cfg.dram_coord[s], ple.conv_hist_addr + uslot * 46080u, hist_l1, 46080u, 8u);
                }
                noc_wait_id(NOC0_BASE, 8u);
                noc_wait_id(wr_noc, 6u);
                round_contribute(0u, 0u, 0u, h, rd_p);
            } else if (use_gr32 && gr32_is_owner()) {
                uint32_t s = 0u, q = 0u;
                gr32_my_sq(s, q);
                const uint32_t id = gr32_owner_id(s, q);
                const uint32_t lead_dst = g_cfg.lead_coords[s + ((q >= 8u) ? 4u : 0u)];
                const uint32_t q_off = (q & 7u) * 640u;
                const uint32_t h_base = gr32_hres_addr(q);
                const uint32_t flat_tmp = TT_BM_L1_SCRATCH_ADDR + 0x01000u; // rc * 640 B (<= 10 KB)
                ple_copy_hres_rows(h_base, flat_tmp, 640u, r0, rc, 10u, 5120u, row1, true);
                for (uint32_t lr = 0u; lr < rc; ++lr) {
                    noc_write_async(lead_dst, TT_BM_L1_LEAD_NORM_ADDR + lr * 5120u + q_off, flat_tmp + lr * 640u, 640u,
                                    ID_SYNC);
                    if ((lr & 7u) == 7u)
                        noc_wait_id(NOC0_BASE, ID_SYNC);
                }
                noc_wait_id(NOC0_BASE, ID_SYNC);
                round_contribute(0u, 0u, 0u, id, rgo_p);
                wait_round(rd_p);
                for (uint32_t lr = 0u; lr < rc; ++lr) {
                    noc_read_async(lead_dst, TT_BM_L1_LEAD_NORM_ADDR + lr * 5120u + q_off, flat_tmp + lr * 640u, 640u,
                                   ID_SYNC);
                    if ((lr & 7u) == 7u)
                        noc_wait_id(NOC0_BASE, ID_SYNC);
                }
                noc_wait_id(NOC0_BASE, ID_SYNC);
                FENCE();
                ple_copy_hres_rows(h_base, flat_tmp, 640u, r0, rc, 10u, 5120u, row1, false);
                round_contribute(0u, 0u, 0u, id, rpost_p);
                wait_round(rpost_p);
                continue;
            } else {
                wait_round(rgo_p);
            }
            wait_round(rd_p);
            if (use_gr32)
                wait_round(rpost_p);
        } else {
            wait_round(rd_p);
        }
    }
}

} // namespace q38bm
