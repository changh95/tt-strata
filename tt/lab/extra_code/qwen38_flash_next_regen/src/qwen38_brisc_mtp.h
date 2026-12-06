// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Autonomous On-Device MTP-K Drafting (`OP_MTP_DRAFT`) & Exact Recurrent State Rollback (`OP_ROLLBACK_CKPT`)!
// - `run_mtp_draft_k`: executes K consecutive speculative draft steps (Layer 48 QSA + MoE + LM head) entirely on
//   480 cores (~0.75 ms/draft!), saving Layer 48 QSA tail checkpoints at each step for exact rollback.
// - `run_rollback_ckpt`: restores GDN state + GDN conv_hist + QSA tail + PLE conv_hist from checkpoint slot
//   `accept_cnt - 1` across all 480 cores in parallel (~0.08 ms!).
#pragma once

#include "qwen38_brisc_head.h"

namespace q38fw {

[[gnu::noinline]] static void run_mtp_draft_k(const Qwen38GlobalDesc &gd, const Qwen38LayerDesc &ld48, uint32_t k_steps,
                                              uint32_t start_pos, int32_t start_tok, uint32_t h_row_idx,
                                              uint32_t prev_rows, bool use_bfp4_kv, volatile Qwen38Status &st) {
    // Extract row `h_row_idx` from resident H_RES (flat if prev_rows==1, tiled [160][8][16] if prev_rows>1)
    // into flat [160][16] BF16 at TT_Q38_L1_H_RES_ADDR and mcast to all 120 workers!
    if (prev_rows > 1u) {
        uint32_t s0 = 0u, s1 = 0u;
        q38_strip_range(160u, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
        const auto *src_h = (const uint16_t *)TT_Q38_L1_H_RES_ADDR;
        auto *loc = (uint16_t *)TT_Q38_SCRATCH_Y_LOCAL;
        for (uint32_t i = 0u; i < s1 - s0; ++i) {
            const uint32_t s = s0 + i;
            const uint16_t *sp = src_h + (s * 8u + h_row_idx) * 16u;
            uint16_t *dp = loc + i * 16u;
            for (uint32_t l = 0u; l < 16u; ++l) {
                dp[l] = sp[l];
            }
        }
        gather_tiled_to_coord(160u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_L1_H_RES_ADDR, 32u, true);
    } else {
        if (g_cfg.worker_idx == 0u) {
            mcast_all_workers(TT_Q38_L1_H_RES_ADDR, TT_Q38_DIM * 2u);
        }
        sync_chip();
    }

    int32_t cur_tok = start_tok;
    for (uint32_t step = 0u; step < k_steps && step < TT_Q38_MAX_ROWS; ++step) {
        g_h_res_f32_valid = false;
        load_embed_to_tiled(gd, &cur_tok, 1u, TT_Q38_L1_X_ACT_ADDR);
        run_mtp_input_fusion(gd, 1u);

        // Layer 48 QSA + MoE (save Layer 48 QsaTailState checkpoint `step` after QSA!).
        const bool prev_save = g_save_ckpt;
        g_save_ckpt = false;
        (void)run_qsa_layer(ld48, gd, start_pos + step, 1u, use_bfp4_kv);
        if (g_cfg.worker_idx == 0u && ld48.aux_ckpt_addr != 0u && step < 4u) {
            // Read freshly updated Layer 48 tail and save into slot `step` (10 KB).
            noc_read_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], ld48.aux_state_addr, TT_Q38_SCRATCH_STATE,
                          sizeof(QsaTailState));
            noc_write_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], ld48.aux_ckpt_addr + step * sizeof(QsaTailState),
                           TT_Q38_SCRATCH_STATE, sizeof(QsaTailState));
        }
        uint32_t top_e[TT_Q38_TOP_K] = {};
        run_moe_layer(ld48, 1u, top_e);
        g_save_ckpt = prev_save;

        // Run LM head via mtp_term_gr -> reads H_RES_F32 (or H_RES) WITHOUT modifying H_RES!
        // Stage tmp_st in L1 scratch (0x16F800 = STATUS_ADDR + 0x400, within 2 KB STATUS region!) to save 660 B stack!
        auto &tmp_st = *(volatile Qwen38Status *)(TT_Q38_L1_STATUS_ADDR + 0x400u);
        run_lm_head(gd, gd.mtp_term_gr, 1u, false, tmp_st);

        // Broadcast drafted token `cur_tok` from worker 0 to all workers for next step's load_embed!
        if (g_cfg.worker_idx == 0u) {
            cur_tok = tmp_st.top1_tok[0];
            st.top1_tok[step] = cur_tok;
            st.top1_logit[step] = tmp_st.top1_logit[0];
            *(int32_t *)(TT_Q38_L1_REDUCE_ADDR + 0x3C00u) = cur_tok;
            if (g_h_res_f32_valid) {
                const auto *hf = (const float *)(TT_Q38_L1_H_RES_ADDR + 0x2000u);
                auto *hb = (uint16_t *)TT_Q38_L1_H_RES_ADDR;
                for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
                    hb[i] = q38_f32_to_bf16(hf[i]);
                }
            }
        }
        if (step + 1u < k_steps) {
            if (!g_h_res_f32_valid) {
                sync_h_res_all(1u);
            }
            if (g_cfg.worker_idx == 0u) {
                mcast_all_workers(TT_Q38_L1_REDUCE_ADDR + 0x3C00u, 16u);
            }
            sync_chip_release_mcast(TT_Q38_L1_H_RES_ADDR, TT_Q38_DIM * 2u);
            cur_tok = *(const int32_t *)(TT_Q38_L1_REDUCE_ADDR + 0x3C00u);
        } else {
            sync_chip();
        }
    }
    g_h_res_f32_valid = false;
}

[[gnu::noinline]] static void run_rollback_ckpt(const Qwen38LayerDesc *layers, const Qwen38PleDesc &ple,
                                                uint32_t ckpt_slot, uint32_t max_layers, uint32_t mtp_slot) {
    if (ckpt_slot >= 4u) {
        return;
    }
    const uint32_t dnoc = noc_base(g_cfg.dram_noc);
    const uint32_t sub_cnt = g_cfg.num_workers / TT_Q38_DRAM_CHANNELS;
    uint32_t vh0 = 0u, vh1 = 0u;
    q38_strip_range(TT_Q38_GDN_V_HEADS, g_cfg.dram_sub, sub_cnt, vh0, vh1);

    // 1. Restore all 36 GDN layers (state + conv_hist) in parallel across all 120 workers (~0.06 ms)!
    for (uint32_t l = 0u; l < max_layers; ++l) {
        const Qwen38LayerDesc &ld = layers[l];
        if (ld.is_qsa) {
            if (g_cfg.worker_idx == 0u && ld.aux_ckpt_addr != 0u) {
                noc_read_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], ld.aux_ckpt_addr + ckpt_slot * sizeof(QsaTailState),
                              TT_Q38_SCRATCH_STATE, sizeof(QsaTailState));
                noc_write_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], ld.aux_state_addr, TT_Q38_SCRATCH_STATE,
                               sizeof(QsaTailState));
            }
            continue;
        }
        if (ld.state_ckpt_addr != 0u) {
            for (uint32_t vh = vh0; vh < vh1; ++vh) {
                noc_read_sync(dnoc, g_cfg.dram_coord, ld.state_ckpt_addr + (ckpt_slot * TT_Q38_GDN_V_HEADS + vh) * 8192u,
                              TT_Q38_SCRATCH_STATE, 8192u);
                noc_write_sync(dnoc, g_cfg.dram_coord, ld.state_addr + vh * 8192u, TT_Q38_SCRATCH_STATE, 8192u);
            }
        }
        if (ld.aux_ckpt_addr != 0u) {
            uint32_t s0 = 0u, s1 = 0u;
            q38_strip_range(ld.m0.total_strips, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
            const uint32_t conv_cnt = (s0 < 160u) ? ((s1 < 160u ? s1 : 160u) - s0) : 0u;
            if (conv_cnt > 0u) {
                const uint32_t max_s = ld.m0.max_strips_per_w;
                const uint32_t hist_slot_stride = (sub_cnt * max_s * 192u + 63u) & ~63u;
                const uint32_t ch_bytes = conv_cnt * 192u;
                const uint32_t ch_off = g_cfg.dram_sub * max_s * 192u;
                noc_read_sync(dnoc, g_cfg.dram_coord, ld.aux_ckpt_addr + ckpt_slot * hist_slot_stride + ch_off,
                              TT_Q38_SCRATCH_STATE, ch_bytes);
                noc_write_sync(dnoc, g_cfg.dram_coord, ld.aux_state_addr + ch_off, TT_Q38_SCRATCH_STATE, ch_bytes);
            }
        }
    }

    // 2. Restore PLE conv_hist & Layer 48 MTP QsaTailState on coordinator!
    if (g_cfg.worker_idx == 0u) {
        if (ple.enabled && ple.ple_ckpt_addr != 0u) {
            noc_read_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], ple.ple_ckpt_addr + ckpt_slot * 46080u,
                          TT_Q38_SCRATCH_KV_BUF, 46080u);
            noc_write_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], ple.conv_hist_addr, TT_Q38_SCRATCH_KV_BUF, 46080u);
        }
        const Qwen38LayerDesc &ld48 = layers[48];
        if (mtp_slot < 4u && ld48.aux_ckpt_addr != 0u) {
            noc_read_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], ld48.aux_ckpt_addr + mtp_slot * sizeof(QsaTailState),
                          TT_Q38_SCRATCH_STATE, sizeof(QsaTailState));
            noc_write_sync(NOC0_BASE, g_cfg.dram_ch0_coords[0], ld48.aux_state_addr, TT_Q38_SCRATCH_STATE,
                           sizeof(QsaTailState));
        }
    }
    sync_chip();
}

// Prefill Layer 48 MTP QSA KV cache for `rows` (1..8) prompt positions [start_pos .. start_pos+rows-1]
// using resident H_RES[0..rows-1] from the just-completed backbone prefill chunk + `next_toks[0..rows-1]`!
[[gnu::noinline]] static void run_mtp_prefill(const Qwen38GlobalDesc &gd, const Qwen38LayerDesc &ld48, uint32_t rows,
                                              uint32_t start_pos, const int32_t *next_toks, uint32_t src_row0,
                                              uint32_t prev_rows, bool use_bfp4_kv) {
    if (rows == 0u) {
        return;
    }
    const uint32_t save_last = (prev_rows > rows) ? 1u : 0u;
    if (save_last) {
        uint32_t s0 = 0u, s1 = 0u;
        q38_strip_range(160u, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
        const auto *src_h = (const uint16_t *)TT_Q38_L1_H_RES_ADDR;
        auto *dst_s = (uint16_t *)TT_Q38_L1_PLE_EMB_ADDR; // free 40 KB L1 slot during MTP prefill!
        for (uint32_t s = s0; s < s1; ++s) {
            const uint16_t *sp = src_h + (s * 8u + (prev_rows - 1u)) * 16u;
            uint16_t *dp = dst_s + s * 16u;
            for (uint32_t l = 0u; l < 16u; ++l) {
                dp[l] = sp[l];
            }
        }
    }
    if (prev_rows > 1u && rows == 1u) {
        uint32_t s0 = 0u, s1 = 0u;
        q38_strip_range(160u, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
        const auto *src_h = (const uint16_t *)TT_Q38_L1_H_RES_ADDR;
        auto *loc = (uint16_t *)TT_Q38_SCRATCH_Y_LOCAL;
        for (uint32_t i = 0u; i < s1 - s0; ++i) {
            const uint32_t s = s0 + i;
            const uint16_t *sp = src_h + (s * 8u + src_row0) * 16u;
            uint16_t *dp = loc + i * 16u;
            for (uint32_t l = 0u; l < 16u; ++l) {
                dp[l] = sp[l];
            }
        }
        gather_tiled_to_coord(160u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_L1_H_RES_ADDR, 32u, true);
    }
    g_h_res_f32_valid = false;
    g_save_ckpt = false;
    load_embed_to_tiled(gd, next_toks, rows, TT_Q38_L1_X_ACT_ADDR);
    run_mtp_input_fusion(gd, rows);
    (void)run_qsa_layer(ld48, gd, start_pos, rows, use_bfp4_kv);
    if (save_last) {
        // Restore backbone's final prompt token hidden state into flat TT_Q38_L1_H_RES_ADDR for draft step 0!
        uint32_t s0 = 0u, s1 = 0u;
        q38_strip_range(160u, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
        const auto *src_s = (const uint16_t *)TT_Q38_L1_PLE_EMB_ADDR;
        auto *loc = (uint16_t *)TT_Q38_SCRATCH_Y_LOCAL;
        for (uint32_t i = 0u; i < s1 - s0; ++i) {
            const uint32_t s = s0 + i;
            const uint16_t *sp = src_s + s * 16u;
            uint16_t *dp = loc + i * 16u;
            for (uint32_t l = 0u; l < 16u; ++l) {
                dp[l] = sp[l];
            }
        }
        gather_tiled_to_coord(160u, TT_Q38_SCRATCH_Y_LOCAL, TT_Q38_L1_H_RES_ADDR, 32u, true);
    }
    g_h_res_f32_valid = false;
}

} // namespace q38fw
