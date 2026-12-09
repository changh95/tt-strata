// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Autonomous On-Device MTP Draft (`B = 1..8` users x `K = 1..4` steps!), MTP Prefill (incl. bonus-token sync),
// and Full 48-Layer Forward Pass (`run_forward_full`) for Track 2 `brisc_qwen38_batch_mtp.cpp`.
#pragma once

#include "qwen38_bm_mtp.h"

namespace q38bm {

// Prefill Layer 48 MTP QSA KV cache for `cmd.rows` (1..8, B users x R_u tokens) using resident H_res rows
// `cmd.user_rb_slot[0..rows-1]` (out of `cmd.arg0` = prev_rows)!
// If `cmd.arg1 != 0`: preserves backup rows `cmd.user_rb_slot[u]`? Better: host passes `save_rows` in `cmd.arg1`
// and backup row indices packed in `cmd.arg2` (4 bits per user) so bonus-token prefill restores H_res for draft!
[[gnu::noinline, gnu::optimize("Os")]] static void run_mtp_prefill(const BmGlobalDesc &gd, const BmLayerDesc &ld48,
                                                                   const BmCmd &cmd) {
    const uint32_t rows = cmd.rows;
    const uint32_t prev_rows = cmd.arg0 ? cmd.arg0 : rows;
    const bool restore_after = (cmd.arg1 != 0u);
    const uint32_t B_rest = cmd.arg1;
    // If restore_after: save `B_rest` rows of H_res on all 32 owners (or 8 Leads) into gr32_bak_addr(q)!
    if (restore_after && gr32_is_owner()) {
        uint32_t s = 0u, q = 0u;
        gr32_my_sq(s, q);
        const uint32_t h_base = gr32_hres_addr(q);
        const uint32_t bak = gr32_bak_addr(q);
        const bool prev_r1 = (prev_rows == 1u);
        for (uint32_t u = 0u; u < B_rest; ++u) {
            const uint32_t word = (u < 4u) ? cmd.arg2 : cmd.arg3;
            const uint32_t sr = (word >> ((u & 3u) * 8u)) & 0xFFu;
            const uint32_t g = sr >> 3, lr = sr & 7u;
            auto *dp = (uint32_t *)(bak + u * 640u);
            for (uint32_t st = 0u; st < 10u; ++st) {
                const auto *sp = prev_r1 ? (const uint32_t *)(h_base + st * 64u)
                                         : (const uint32_t *)(h_base + g * 5120u + (st * 8u + lr) * 64u);
                for (uint32_t l = 0u; l < 16u; ++l)
                    dp[st * 16u + l] = sp[l];
            }
        }
    } else if (restore_after && !gr32_enabled() && g_cfg.is_lead && g_cfg.core_idx == 0u) {
        // 1-lead ttsim fallback: save B_rest rows into DRAM ttsim_norm_addr+40960 (or L1 LEAD_HCNW for B_rest==1)!
        const bool prev_r1 = (prev_rows == 1u);
        for (uint32_t s = 0u; s < 4u; ++s) {
            if (prev_r1) {
                noc_write_sync(g_cfg.dram_coord[s], gd.ttsim_norm_addr + 40960u, TT_BM_L1_LEAD_HRES_ADDR + s * 10240u,
                               10240u);
            } else {
                const uint32_t row_buf = TT_BM_L1_LEAD_HCNW_ADDR;
                for (uint32_t u = 0u; u < B_rest; ++u) {
                    const uint32_t word = (u < 4u) ? cmd.arg2 : cmd.arg3;
                    const uint32_t sr = (word >> ((u & 3u) * 8u)) & 0xFFu;
                    const uint32_t g = sr >> 3, lr = sr & 7u;
                    auto *dp = (uint32_t *)row_buf;
                    for (uint32_t half = 0u; half < 2u; ++half) {
                        noc_read_sync(g_cfg.dram_coord[s], gd.ttsim_hres_addr + (g * 2u + half) * 40960u,
                                      TT_BM_L1_LEAD_HRES_ADDR, 40960u);
                        const auto *sp = (const uint32_t *)TT_BM_L1_LEAD_HRES_ADDR;
                        for (uint32_t st = 0u; st < 80u; ++st)
                            for (uint32_t l = 0u; l < 16u; ++l)
                                dp[(half * 80u + st) * 16u + l] = sp[(st * 8u + lr) * 16u + l];
                    }
                    FENCE();
                    noc_write_sync(g_cfg.dram_coord[s], gd.ttsim_norm_addr + 40960u + u * 10240u, row_buf, 10240u);
                }
            }
        }
    }
    uint32_t src_rows[8]{};
    for (uint32_t r = 0u; r < rows; ++r)
        src_rows[r] = cmd.user_rb_slot[r];
    bm_hres_select_rows(prev_rows, rows, src_rows, gd.ttsim_hres_addr);

    bm_mtp_input_fusion(gd, cmd.token_ids, rows);

    // Run Layer 48 Attn GR + QSA (updates Layer 48 QSA KV cache & tail!).
    float zero_inj[TT_BM_MAX_ROWS * 4u]{};
    run_gr_step(ld48.attn_gr, rows, false, zero_inj, nullptr, GR_PF_PROJ, ld48.proj_dram_addr, ld48.proj_strips,
                TT_Q38_DIM * 17u, 0xFFFFFFFFu, false, gd.ttsim_hres_addr, gd.ttsim_norm_addr);
    BmCmd qcmd = cmd;
    qcmd.flags &= ~TT_BM_FLAG_SAVE_CKPT;
    (void)run_qsa_step(ld48, gd, qcmd, true, nullptr, -1, true);

    if (restore_after && gr32_is_owner()) {
        uint32_t s = 0u, q = 0u;
        gr32_my_sq(s, q);
        const uint32_t h_base = gr32_hres_addr(q);
        const uint32_t bak = gr32_bak_addr(q);
        if (B_rest == 1u) {
            auto *hd = (uint32_t *)h_base;
            const auto *sp = (const uint32_t *)bak;
            for (uint32_t i = 0u; i < 160u; ++i)
                hd[i] = sp[i];
        } else {
            auto *hd = (uint32_t *)h_base;
            for (uint32_t i = 0u; i < 10u * 128u; ++i)
                hd[i] = 0u;
            for (uint32_t u = 0u; u < B_rest; ++u) {
                const auto *sp = (const uint32_t *)(bak + u * 640u);
                for (uint32_t st = 0u; st < 10u; ++st)
                    for (uint32_t l = 0u; l < 16u; ++l)
                        hd[(st * 8u + u) * 16u + l] = sp[st * 16u + l];
            }
        }
    } else if (restore_after && !gr32_enabled() && g_cfg.is_lead && g_cfg.core_idx == 0u) {
        for (uint32_t s = 0u; s < 4u; ++s) {
            if (B_rest == 1u) {
                noc_read_sync(g_cfg.dram_coord[s], gd.ttsim_norm_addr + 40960u, TT_BM_L1_LEAD_HRES_ADDR + s * 10240u,
                              10240u);
            } else {
                const uint32_t row_buf = TT_BM_L1_LEAD_HCNW_ADDR;
                for (uint32_t half = 0u; half < 2u; ++half) {
                    auto *hd = (uint32_t *)TT_BM_L1_LEAD_HRES_ADDR;
                    for (uint32_t w = 0u; w < 80u * 128u; ++w)
                        hd[w] = 0u;
                    for (uint32_t u = 0u; u < B_rest; ++u) {
                        noc_read_sync(g_cfg.dram_coord[s], gd.ttsim_norm_addr + 40960u + u * 10240u + half * 5120u,
                                      row_buf, 5120u);
                        const auto *sp = (const uint32_t *)row_buf;
                        for (uint32_t st = 0u; st < 80u; ++st)
                            for (uint32_t l = 0u; l < 16u; ++l)
                                hd[(st * 8u + u) * 16u + l] = sp[st * 16u + l];
                    }
                    FENCE();
                    noc_write_sync(g_cfg.dram_coord[s], gd.ttsim_hres_addr + half * 40960u, TT_BM_L1_LEAD_HRES_ADDR,
                                   40960u);
                }
            }
        }
    }
}

// Autonomous On-Device MTP-K Drafting for B = 1..8 users (`cmd.batch_size` users x `cmd.arg0` = K draft steps!):
// - `cmd.arg1` = prev_rows (rows of backbone H_res currently resident on Leads)
// - `cmd.user_rb_slot[u]` = row index in prev_rows holding user u's last accepted backbone hidden state!
// - `cmd.user_pos[u]` = MTP starting pos (`backbone_pos - 1`) for user u
// - `cmd.token_ids[u]` = current accepted token for user u
// - Outputs drafted tokens in `st.top1_tok[u * K + step]` and logits in `st.top1_logit[u * K + step]`!
// - Saves Layer 48 QsaTail checkpoint after each draft step `step` into slot `uslot * 4 + step`!
[[gnu::noinline, gnu::optimize("Os")]] static void run_mtp_draft(const BmGlobalDesc &gd, const BmLayerDesc &ld48,
                                                                 const BmCmd &cmd, volatile BmStatus &st) {
    const uint32_t B = cmd.batch_size;
    const uint32_t K = cmd.arg0;
    const uint32_t prev_rows = cmd.arg1 ? cmd.arg1 : B;
    const uint32_t step_offset = cmd.arg3; // 0 for autonomous greedy K steps; 0..K-1 for host-sampled K=1 steps!
    const bool need_top32 = (cmd.flags & TT_BM_FLAG_NEED_TOP32) != 0u;

    if (step_offset == 0u) {
        bm_hres_select_rows(prev_rows, B, cmd.user_rb_slot, gd.ttsim_hres_addr);
    }

    int32_t cur_toks[TT_BM_MAX_BATCH]{};
    for (uint32_t u = 0u; u < B; ++u)
        cur_toks[u] = cmd.token_ids[u];

    for (uint32_t step = 0u; step < K && (step_offset + step) < TT_BM_MAX_MTP_K; ++step) {
        bm_mtp_input_fusion(gd, cur_toks, B, &ld48.attn_gr);

        float zero_inj[TT_BM_MAX_BATCH * 4u]{};
        float inj0[TT_BM_MAX_BATCH * 4u]{};
        float inj1[TT_BM_MAX_BATCH * 4u]{};
        run_gr_step(ld48.attn_gr, B, false, zero_inj, inj0, GR_PF_PROJ, ld48.proj_dram_addr, ld48.proj_strips,
                    TT_Q38_DIM * 17u, 97u, true, gd.ttsim_hres_addr, gd.ttsim_norm_addr);

        BmCmd qcmd = cmd;
        qcmd.rows = B;
        qcmd.batch_size = B;
        qcmd.rows_per_u = 1u;
        qcmd.flags &= ~TT_BM_FLAG_SAVE_CKPT;
        for (uint32_t u = 0u; u < B; ++u)
            qcmd.user_pos[u] = cmd.user_pos[u] + step;
        // Save Layer 48 QsaTail checkpoint `step_offset + step` DIRECTLY inside run_qsa_step (0 extra sync DRAM R+W)!
        (void)run_qsa_step(ld48, gd, qcmd, true, &ld48.mlp_gr, int32_t(step_offset + step));

        const uint32_t rtr_st48 = (ld48.router_wfmt == TT_Q38_WFMT_BF16) ? 66u : 33u;
        run_gr_step(ld48.mlp_gr, B, true, inj0, inj1, GR_PF_MOE_RTR, ld48.router_dram_addr, rtr_st48,
                    ld48.router_half_bytes, 98u, true, gd.ttsim_hres_addr, gd.ttsim_norm_addr,
                    ld48.sh_gu_dram_addr, ld48.sh_gu_strip_bytes);
        (void)run_moe_step(ld48, B, true, &gd.mtp_term_gr);

        // Apply Layer 48 MoE GR Write into H_res AND run mtp_term_gr + Hybrid BFP8/BFP4 Draft LM Head!
        // Hot 16,384 + 512 special tokens stay exact BFP8; rare tokens 16,384..247,807 are BFP4.
        // Verify ALWAYS runs exact BFP8 + exact speculative rejection sampling -> 100% identical target distribution!
        const bool no_pen = ((qcmd.flags & (TT_BM_FLAG_PEN_PRESENCE | TT_BM_FLAG_PEN_REPETITION)) == 0u);
        const bool draft_hyb = no_pen && (g_cfg.num_chips == 4u) && (gd.lm_head_strips == 3880u) &&
                               (gd.lm_head_draft_bfp8_addr != 0u) && (gd.lm_head_draft_addr != 0u);
        const uint32_t d_head_addr = draft_hyb ? gd.lm_head_draft_bfp8_addr : gd.lm_head_addr;
        const uint32_t d_head_strips = draft_hyb ? TT_BM_DRAFT_HOT : gd.lm_head_strips;
        run_gr_step(gd.mtp_term_gr, B, true, inj1, nullptr, GR_PF_LM_HEAD, d_head_addr, d_head_strips,
                    TT_Q38_DIM * 17u, 99u, true, gd.ttsim_hres_addr, gd.ttsim_norm_addr);
        // Stage tmp status in LEAD_EXTRA + 0x1C000 (100% outside BmStatus & 8-ch top32 collect!)
        auto &tmp_st = *(volatile BmStatus *)(TT_BM_L1_LEAD_EXTRA_ADDR + 0x1C000u);
        const bool has_next_step = (step + 1u < K && (step_offset + step + 1u) < TT_BM_MAX_MTP_K);
        run_lm_head_step(gd, qcmd, B, true, need_top32, tmp_st, draft_hyb, has_next_step);

        if (g_cfg.core_idx == 0u) {
            for (uint32_t u = 0u; u < B; ++u) {
                const int32_t tk = tmp_st.top1_tok[u];
                cur_toks[u] = tk;
                st.top1_tok[u * K + step] = tk;
                st.top1_logit[u * K + step] = tmp_st.top1_logit[u];
            }
        } else if (has_next_step) {
            const auto *tb = (const int32_t *)TT_BM_L1_SUB_BUF_ADDR;
            for (uint32_t u = 0u; u < B; ++u)
                cur_toks[u] = tb[u];
        }
    }
}

// Full 48-layer forward pass (`B = 1..8` users x `R_u = 1..5` tokens, `R <= 32`)!
[[gnu::noinline, gnu::optimize("Os")]] static void run_forward_full(const BmLayerDesc *all_layers,
                                                                    const BmGlobalDesc &gd, const BmPleDesc &ple,
                                                                    const BmCmd &cmd, volatile BmStatus &st) {
    if (cmd.flags & TT_BM_FLAG_RESET_STATE) {
        gdn_reset_l1_state();
        ++g_round;
        if (!g_cfg.is_lead) {
            round_contribute(0u, 0u, 0u, g_cfg.helper_idx, g_round);
            wait_round(g_round);
        } else if (g_cfg.core_idx == 0u) {
            round_barrier_all(g_cfg.num_helpers, g_round);
        } else {
            wait_round(g_round);
        }
    }
    const uint32_t rows = cmd.rows;
    const uint32_t t_all0 = wall_clock_lo();
#if TT_BM_ENABLE_HOST_PULL
    g_p2p_cycles = 0u;
#endif
    bm_trace(1u, 0xFFFFu);
    bm_load_embed_to_hres(gd, cmd.token_ids, rows, (cmd.flags & TT_BM_FLAG_HOST_EMBED) != 0u);

    bool has_pending_write = false;
    bool attn_gr_prefetched = false;
    float prev_inj[TT_BM_MAX_ROWS * 4u]{};
    float next_inj[TT_BM_MAX_ROWS * 4u]{};
    uint32_t last_nu = 0u;

    for (uint32_t l = cmd.layer_start; l < cmd.layer_end; ++l) {
        bm_trace(1u, l);
        if (l == TT_Q38_PLE_LAYER && ple.enabled && (cmd.flags & TT_BM_FLAG_RUN_PLE)) {
            const uint32_t tp = wall_clock_lo();
            run_ple_step(ple, cmd, has_pending_write, prev_inj, (cmd.flags & TT_BM_FLAG_PLE_ASYNC) ? cmd.seq : 0u,
                         gd.ttsim_hres_addr);
            has_pending_write = false;
            attn_gr_prefetched = false;
            if (g_cfg.core_idx == 0u)
                st.stage_cycles[4] += wall_clock_lo() - tp;
        }
        const BmLayerDesc &ld = all_layers[l];
        const uint32_t tg0 = wall_clock_lo();
        run_gr_step(ld.attn_gr, rows, has_pending_write, prev_inj, next_inj, GR_PF_PROJ, ld.proj_dram_addr,
                    ld.proj_strips, TT_Q38_DIM * 17u, l * 2u, attn_gr_prefetched, gd.ttsim_hres_addr,
                    gd.ttsim_norm_addr);
        attn_gr_prefetched = false;
        const uint32_t tg1 = wall_clock_lo();
        if (g_cfg.core_idx == 0u)
            st.stage_cycles[0] += tg1 - tg0;

        if (ld.is_qsa) {
            const uint32_t sel = run_qsa_step(ld, gd, cmd, true, &ld.mlp_gr);
            if (g_cfg.core_idx == 0u) {
                st.stage_cycles[2] += wall_clock_lo() - tg1;
                st.qsa_selected_blocks = sel;
            }
        } else {
            run_gdn_step(ld, cmd, true, true, &ld.mlp_gr);
            if (g_cfg.core_idx == 0u)
                st.stage_cycles[1] += wall_clock_lo() - tg1;
        }

        const uint32_t tg2 = wall_clock_lo();
        const uint32_t rtr_st = (ld.router_wfmt == TT_Q38_WFMT_BF16) ? 66u : 33u;
        run_gr_step(ld.mlp_gr, rows, true, next_inj, prev_inj, GR_PF_MOE_RTR, ld.router_dram_addr, rtr_st,
                    ld.router_half_bytes, l * 2u + 1u, true, gd.ttsim_hres_addr, gd.ttsim_norm_addr, ld.sh_gu_dram_addr,
                    ld.sh_gu_strip_bytes);
        const uint32_t tg3 = wall_clock_lo();
        if (g_cfg.core_idx == 0u)
            st.stage_cycles[0] += tg3 - tg2;

        const BmGrDesc *next_gr = nullptr;
        if (l + 1u < cmd.layer_end) {
            const bool next_is_ple = (l + 1u == TT_Q38_PLE_LAYER && ple.enabled && (cmd.flags & TT_BM_FLAG_RUN_PLE));
            if (!next_is_ple) {
                next_gr = &all_layers[l + 1u].attn_gr;
                attn_gr_prefetched = true;
            }
        } else if (cmd.flags & TT_BM_FLAG_COMPUTE_HEAD) {
            next_gr = &gd.term_gr;
            attn_gr_prefetched = true;
        }
        last_nu = run_moe_step(ld, rows, true, next_gr);
        has_pending_write = true;
        if (g_cfg.core_idx == 0u) {
            st.stage_cycles[3] += wall_clock_lo() - tg3;
            st.moe_unique_experts += last_nu;
        }
    }

    if (cmd.flags & TT_BM_FLAG_COMPUTE_HEAD) {
        const uint32_t th0 = wall_clock_lo();
        bm_trace(2u, 11u);
        run_gr_step(gd.term_gr, rows, has_pending_write, prev_inj, nullptr, GR_PF_LM_HEAD, gd.lm_head_addr,
                    gd.lm_head_strips, TT_Q38_DIM * 17u, 96u, attn_gr_prefetched, gd.ttsim_hres_addr,
                    gd.ttsim_norm_addr);
        run_lm_head_step(gd, cmd, rows, true, (cmd.flags & TT_BM_FLAG_NEED_TOP32) != 0u, st);
        if (g_cfg.core_idx == 0u)
            st.stage_cycles[6] += wall_clock_lo() - th0;
    } else if (has_pending_write) {
        // Ensure H_res has Layer 47 MoE GR Write applied even when COMPUTE_HEAD is false (e.g. prompt prefill)!
        bm_apply_final_gr_write(rows, prev_inj, gd.ttsim_hres_addr);
        ++g_round;
        if (!g_cfg.is_lead) {
            round_contribute(0u, 0u, 0u, g_cfg.helper_idx, g_round);
            wait_round(g_round);
        } else if (g_cfg.core_idx == 0u) {
            round_barrier_all(g_cfg.num_helpers, g_round);
        } else {
            wait_round(g_round);
        }
    }
    if (g_cfg.core_idx == 0u) {
        st.total_cycles = wall_clock_lo() - t_all0;
#if TT_BM_ENABLE_HOST_PULL
        st.stage_cycles[5] = g_p2p_cycles;
#endif
    }
}

} // namespace q38bm
