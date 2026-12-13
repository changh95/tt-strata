// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Full Batched QSA step (`run_qsa_step`, B = 1..8 users x R_u = 1..5 tokens, R <= 32) for `brisc_qwen38_batch_mtp.cpp`:
// - Single-read proj(264) -> 1-pass R-row norm+RoPE -> parallel per-user tail/KV/ckpt + single-read idx_k union
// - Single-read KV union 6-head TTI_REPLAY SFPU attention -> parallel B*6 merge -> ERISC1 AG -> zero-repack o_proj!
#pragma once

#include "qwen38_bm_gdn.h"
#include "qwen38_bm_qsa_par.h"

namespace q38bm {

static inline void qsa_prefetch_first(const BmLayerDesc &ld) {
    if (!g_cfg.is_lead && g_cfg.helper_idx < ld.proj_strips) {
        constexpr uint32_t kSb = TT_Q38_DIM * 17u;
        const uint32_t h = g_cfg.helper_idx;
        noc_read_async(g_cfg.dram_coord[h & 7u], ld.proj_dram_addr + (h >> 3) * kSb, TT_BM_L1_W_PREFETCH_ADDR, kSb,
                       ID_PREFETCH);
    }
}

static inline void qsa_gather_strips_bf16(uint32_t strip0, uint32_t nst, uint32_t row, uint32_t rows, uint32_t dst_l1) {
    auto *dp = (uint32_t *)dst_l1;
    for (uint32_t st = 0u; st < nst; ++st) {
        const auto *sp = (const uint32_t *)(TT_BM_L1_SUB_BUF_ADDR + ((strip0 + st) * rows + row) * 32u);
        for (uint32_t w = 0u; w < 8u; ++w)
            dp[st * 8u + w] = sp[w];
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void qsa_build_user_union(uint16_t (*tok_sel)[TT_Q38_IDX_TOP_BLOCKS],
                                                                        const uint32_t tok_cnt[], uint32_t R_u,
                                                                        BmQsaUserMeta &meta) {
    // 2-level zero-init hierarchical bitmap in dead Root LEAD_EXTRA [0x00000..0x12000) (< 0x1A000 ikn_priv):
    // covers ALL 65536 uint16_t block IDs in O(R_u * 512) insert + O(union_cnt) sorted emit (!use_ch path).
    uint32_t lvl1[64]{};
    auto *lvl0 = (uint32_t *)(TT_BM_L1_LEAD_EXTRA_ADDR);
    auto *mask = (uint8_t *)(TT_BM_L1_LEAD_EXTRA_ADDR + 0x02000u);
    uint32_t max_w1 = 0u;
    for (uint32_t t = 0u; t < R_u; ++t) {
        const uint8_t tbit = uint8_t(1u << t);
        const uint32_t n = tok_cnt[t];
        const uint16_t *src = tok_sel[t];
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t b = src[i];
            const uint32_t w = b >> 5, w1 = w >> 5;
            const uint32_t b1 = 1u << (w & 31u), b0 = 1u << (b & 31u);
            if (w1 > max_w1)
                max_w1 = w1;
            uint32_t lw;
            if ((lvl1[w1] & b1) == 0u) {
                lvl1[w1] |= b1;
                lw = 0u;
            } else {
                lw = lvl0[w];
            }
            if ((lw & b0) == 0u) {
                lvl0[w] = lw | b0;
                mask[b] = tbit;
            } else {
                mask[b] |= tbit;
            }
        }
    }
    uint32_t uc = 0u;
    for (uint32_t w1 = 0u; w1 <= max_w1; ++w1) {
        uint32_t m1 = lvl1[w1];
        while (m1) {
            const uint32_t j1 = uint32_t(__builtin_ctz(m1));
            m1 &= m1 - 1u;
            const uint32_t w = (w1 << 5) | j1;
            uint32_t m0 = lvl0[w];
            const uint32_t b_base = w << 5;
            while (m0) {
                const uint32_t j0 = uint32_t(__builtin_ctz(m0));
                m0 &= m0 - 1u;
                const uint32_t b = b_base | j0;
                if (uc < kQsaMaxUnion) {
                    meta.entries[uc++] = b | (uint32_t(mask[b]) << 16);
                }
            }
        }
    }
    meta.union_cnt = uc;
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_send_tail_kv_os(uint32_t u, uint32_t B, bool par_u_qsa,
                                                                          uint32_t t_bytes, uint32_t src_tkv,
                                                                          uint32_t r_pkt) {
    if (t_bytes == 0u)
        return;
    const uint32_t tu_h = par_u_qsa ? bm_qsa_par_tail_owner(u, B, g_cfg.num_helpers) : ((g_cfg.num_helpers - 1u) - u);
    const uint32_t dst_h = g_cfg.helper_coords[tu_h];
    const uint32_t dst_tkv = TT_BM_L1_SUB_BUF_ADDR + kQsaSubTailKvOff + u * 16384u;
    noc_write_async(dst_h, dst_tkv, src_tkv, t_bytes, 0u);
    post_sequenced(dst_h, dst_tkv + 8192u, src_tkv + 8192u, t_bytes, TT_BM_L1_HANDOFF_ADDR + kQsaTailHandoffSlot * 16u,
                   r_pkt);
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_mcast_tail_u_os(uint32_t u, uint32_t total_tail_toks) {
    const uint32_t t_bytes = total_tail_toks * 1024u;
    if (t_bytes > 0u) {
        const uint32_t tk_off = TT_BM_L1_SUB_BUF_ADDR + kQsaSubTailKvOff + u * 16384u;
        mcast_all_src_dst(tk_off, tk_off, t_bytes);
        mcast_all_src_dst(tk_off + 8192u, tk_off + 8192u, t_bytes);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static uint32_t run_qsa_step(const BmLayerDesc &ld, const BmGlobalDesc &gd,
                                                                    const BmCmd &cmd, bool prefetched_proj,
                                                                    const BmGrDesc *next_gr = nullptr,
                                                                    int32_t draft_ckpt_slot = -1,
                                                                    bool kv_only = false) {
    const uint32_t rows = cmd.rows, B = cmd.batch_size, R_u = cmd.rows_per_u;
    const bool row1 = (rows == 1u);
    const uint32_t ng = row1 ? 1u : ((rows + 7u) >> 3);
    const bool use_bfp4 = (cmd.flags & TT_BM_FLAG_KV_BFP4) != 0u;
    const bool save_ckpt = ((cmd.flags & TT_BM_FLAG_SAVE_CKPT) != 0u) && (R_u > 1u);

    const uint32_t r_proj = ++g_round;
    const uint32_t r_prep = ++g_round;
    const uint32_t r_tail_done = ++g_round;
    const uint32_t r_idx_base = g_round + 1u;
    g_round += TT_BM_MAX_BATCH * 28u; // Reserve 28 batched radix rounds per potential long-ctx user!
    const uint32_t r_pkt = ++g_round;
    const uint32_t r_tok_base = g_round + 1u;
    g_round += TT_BM_MAX_MTP_K + 1u;
    const uint32_t r_heads = ++g_round;
    const uint32_t r_out = g_round + 1u;
    g_round += 4u; // Reserve 4 real round IDs for up to 4 x 40-block chunks on 1-chip!

    const uint32_t blocks = 160u / g_cfg.num_chips;
    const uint32_t out_tasks = blocks * 2u;
    const uint32_t out_half_k = (g_cfg.num_chips * TT_Q38_QSA_Q_DIM) / 2u;
    const uint32_t out_half_bytes = out_half_k * 17u;
    constexpr uint32_t kProjSb = TT_Q38_DIM * 17u;
    constexpr uint32_t kParamOff = 0x44000u; // 1536 B param0 + R * 256 B rope (<= 9.7 KB, < 0x50000!)

    const uint32_t head_g_bytes = row1 ? (6u * 512u) : (96u * 256u); // 3072 or 24576 B!
    const uint32_t head_stride = ng * head_g_bytes;
    const uint32_t out_blk_b = row1 ? 32u : 256u;
    const uint32_t out_chip_g_b = blocks * out_blk_b;
    const uint32_t out_stride = ng * out_chip_g_b;

    bool any_idx = false;
    bool u_need_idx[TT_BM_MAX_BATCH]{};
    if (!kv_only) {
        for (uint32_t u = 0u; u < B; ++u) {
            const uint32_t end_blk = (cmd.user_pos[u] + R_u) >> 2;
            u_need_idx[u] = (end_blk > TT_Q38_IDX_TOP_BLOCKS);
            any_idx = any_idx || u_need_idx[u];
        }
    }

    // Radix & tail scratch addresses on Root (in LEAD_EXTRA, completely outside SUB_BUF Q/tail/meta/idx_q!):
    // Layout on Root LEAD_EXTRA [0x147000..0x16FC00):
    //   0x00000..0x14200: meta_tmp[8] (82432 B); dead during radix -> reused as radix/emit stage (<= 82.3 KB) & union
    //   bitmap 0x1A000..0x1A200: ikn_priv (256 B); 0x1A400..0x20400: tail_tmp (24 KB); 0x20400..0x21800:
    //   tok_sel[5][512] (!use_ch)
    const uint32_t rdx_msg_l1 =
        TT_BM_L1_SUB_BUF_ADDR + 0x65000u; // 160 B mcast-visible (between meta end 0x64200 & idx_q 0x66000)!
    const uint32_t ikn_priv = TT_BM_L1_LEAD_EXTRA_ADDR + 0x1A000u;
    const bool par_tail_leads = (g_cfg.num_leads >= 8u && g_cfg.num_helpers >= B && B > 1u && B <= 8u);
    const bool par_u_qsa = bm_qsa_par_can_enable(cmd, g_cfg.num_helpers);
    const bool can_defer_tail = (B == 1u || par_tail_leads);

    if (g_cfg.is_lead) {
        uint32_t sel_diag = 0u;
        if (g_cfg.core_idx == 0u) {
            noc_read_async(g_cfg.dram_coord[0], ld.param0_addr, TT_BM_L1_SUB_BUF_ADDR + kParamOff, 1536u, ID_SYNC);
            uint32_t infl = 1u;
            for (uint32_t u = 0u; u < B; ++u) {
                for (uint32_t t = 0u; t < R_u; ++t) {
                    const uint32_t r = u * R_u + t;
                    noc_read_async(g_cfg.dram_coord[0], gd.rope_addr + (cmd.user_pos[u] + t) * 256u,
                                   TT_BM_L1_SUB_BUF_ADDR + kParamOff + 1536u + r * 256u, 256u, ID_SYNC);
                    if (++infl == 8u) {
                        noc_wait_id(NOC0_BASE, ID_SYNC);
                        infl = 0u;
                    }
                }
            }
            round_collect(ld.proj_strips, r_proj);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            FENCE();
            mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR, TT_BM_L1_SUB_BUF_ADDR, ld.proj_strips * rows * 32u);
            mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR + kParamOff, TT_BM_L1_SUB_BUF_ADDR + kParamOff,
                              1536u + rows * 256u);
            round_release(r_proj);

            // Prefetch user 0's BmQsaTail (10 KB) from DRAM OVERLAPPED 100% with helpers' r_prep!
            const uint32_t tail_tmp = TT_BM_L1_LEAD_EXTRA_ADDR + 0x1A400u; // 24 KB!
            const uint32_t us0 = cmd.user_slot[0];
            noc_read_async(g_cfg.dram_coord[us0 & 7u], ld.aux_state_addr + (us0 >> 3) * sizeof(BmQsaTail), tail_tmp,
                           sizeof(BmQsaTail), 10u);

            // Copy ikn_w (256 B) to private LEAD_EXTRA before r_prep overwrites SUB_BUF!
            const auto *ik_s = (const uint32_t *)(TT_BM_L1_SUB_BUF_ADDR + kParamOff + 1280u);
            auto *ik_d = (uint32_t *)ikn_priv;
            for (uint32_t w = 0u; w < 64u; ++w)
                ik_d[w] = ik_s[w];
            FENCE_L1();

            // Zero unused rows 4..7 of last odd idx_q pass OVERLAPPED while helpers run r_prep (0 us!)
            const uint32_t iq_npass = (R_u + 1u) >> 1;
            const uint32_t iq_u_bytes = iq_npass * 2048u;
            if (any_idx && (R_u & 1u) != 0u) {
                for (uint32_t u = 0u; u < B; ++u) {
                    const uint32_t base_p =
                        TT_BM_L1_SUB_BUF_ADDR + kQsaSubIdxQOff + u * iq_u_bytes + (iq_npass - 1u) * 2048u;
                    for (uint32_t kt = 0u; kt < 8u; ++kt) {
                        auto *z = (uint32_t *)(base_p + kt * 256u + 128u);
                        for (uint32_t w = 0u; w < 32u; ++w)
                            z[w] = 0u;
                    }
                }
            }
            const uint32_t prep_jobs = kv_only ? rows : (rows * (any_idx ? 11u : 7u));
            round_collect(prep_jobs, r_prep);

            auto *meta_tmp = (BmQsaUserMeta *)TT_BM_L1_LEAD_EXTRA_ADDR;
            auto *meta_dst = (BmQsaUserMeta *)(TT_BM_L1_SUB_BUF_ADDR + kQsaSubMetaOff);
            const bool early_idx_b1 = any_idx && (B == 1u);
            const bool early_idx_par = par_u_qsa && par_tail_leads && any_idx;
            if (early_idx_b1 || early_idx_par) {
                // Early idx_k commit -> release r_tail_done so ALL 112 helpers launch score_idx+radix IMMEDIATELY
                // overlapped 100% with 196 KB Q mcast + BFP8 KV pack/write + aux_ckpt!
                if (early_idx_par) {
                    for (uint32_t u = 1u; u < B; ++u)
                        post_sequenced(g_cfg.lead_coords[u], 0u, 0u, 0u, TT_BM_L1_HANDOFF_ADDR + u * 16u, r_prep);
                }
                noc_wait_id(NOC0_BASE, 10u);
                FENCE();
                bm_qsa_write_idx_k_early(ld, gd, cmd.user_slot[0], cmd.user_pos[0], R_u,
                                         TT_BM_L1_SUB_BUF_ADDR + kQsaSubKvNewOff, ikn_priv, tail_tmp);
                if (early_idx_par) {
                    for (uint32_t u = 1u; u < B; ++u)
                        wait_exact(TT_BM_L1_HANDOFF_ADDR + (16u + u) * 16u, r_tail_done);
                }
                mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR + kQsaSubIdxQOff, TT_BM_L1_SUB_BUF_ADDR + kQsaSubIdxQOff,
                                  B * iq_u_bytes);
                round_release(r_tail_done);
            }
            // Overlap Q multicast (30..196 KB) with tail updates (or 8K/32K/128K score_idx+radix)!
            if (!kv_only)
                mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR + kQsaSubQOff, TT_BM_L1_SUB_BUF_ADDR + kQsaSubQOff,
                                  rows * 6144u);
            if (early_idx_b1) {
                auto &m0_priv = *(BmQsaUserMeta *)(tail_tmp + 0x5200u);
                bm_qsa_update_user_tail(ld, gd, cmd.user_slot[0], cmd.user_pos[0], R_u, use_bfp4, save_ckpt,
                                        TT_BM_L1_SUB_BUF_ADDR + kQsaSubKvNewOff, ikn_priv, tail_tmp,
                                        TT_BM_L1_SUB_BUF_ADDR + kQsaSubTailKvOff, m0_priv, true, can_defer_tail,
                                        draft_ckpt_slot, true);
                noc_write_sync(g_my_noc0, TT_BM_L1_SUB_BUF_ADDR + kQsaSubMetaOff, tail_tmp + 0x5200u, 64u);
            } else {
                if (par_tail_leads) {
                    if (!early_idx_par) {
                        for (uint32_t u = 1u; u < B; ++u) {
                            post_sequenced(g_cfg.lead_coords[u], 0u, 0u, 0u, TT_BM_L1_HANDOFF_ADDR + u * 16u, r_prep);
                        }
                    }
                    bm_qsa_update_user_tail(ld, gd, cmd.user_slot[0], cmd.user_pos[0], R_u, use_bfp4, save_ckpt,
                                            TT_BM_L1_SUB_BUF_ADDR + kQsaSubKvNewOff, ikn_priv, tail_tmp,
                                            TT_BM_L1_SUB_BUF_ADDR + kQsaSubTailKvOff, meta_tmp[0], true,
                                            !kv_only && can_defer_tail, draft_ckpt_slot, early_idx_par);
                    if (kv_only) {
                        for (uint32_t u = 1u; u < B; ++u)
                            wait_exact(TT_BM_L1_HANDOFF_ADDR + (8u + u) * 16u, r_out);
                        round_release(r_out);
                        wait_round(r_out);
                        return 0u;
                    }
                    const uint32_t t0_bytes = meta_tmp[0].total_tail_toks * 1024u;
                    bm_qsa_send_tail_kv_os(0u, B, par_u_qsa, t0_bytes, TT_BM_L1_SUB_BUF_ADDR + kQsaSubTailKvOff, r_pkt);
                    for (uint32_t u = 1u; u < B; ++u) {
                        wait_exact(TT_BM_L1_HANDOFF_ADDR + u * 16u, r_prep);
                    }
                    if (t0_bytes > 0u) {
                        noc_wait_wr_sent(NOC0_BASE, 0u);
                    }
                } else {
                    for (uint32_t u = 0u; u < B; ++u) {
                        bm_qsa_update_user_tail(ld, gd, cmd.user_slot[u], cmd.user_pos[u], R_u, use_bfp4, save_ckpt,
                                                TT_BM_L1_SUB_BUF_ADDR + kQsaSubKvNewOff + (u * R_u) * 2560u, ikn_priv,
                                                tail_tmp, TT_BM_L1_SUB_BUF_ADDR + kQsaSubTailKvOff + u * 16384u,
                                                meta_tmp[u], u == 0u, !kv_only && can_defer_tail, draft_ckpt_slot);
                    }
                    if (kv_only) {
                        round_release(r_out);
                        wait_round(r_out);
                        return 0u;
                    }
                }
                if (par_u_qsa) {
                    if (!par_tail_leads) {
                        for (uint32_t u = 0u; u < B; ++u)
                            bm_qsa_mcast_tail_u_os(u, meta_tmp[u].total_tail_toks);
                    }
                    if (any_idx && !early_idx_par) {
                        mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR + kQsaSubIdxQOff,
                                          TT_BM_L1_SUB_BUF_ADDR + kQsaSubIdxQOff, B * iq_u_bytes);
                    }
                    sel_diag = u_need_idx[0] ? TT_Q38_IDX_TOP_BLOCKS : ((cmd.user_pos[0] + R_u) >> 2);
                } else {
                    for (uint32_t u = 0u; u < B; ++u) {
                        const uint32_t act_b = bm_qsa_meta_active_bytes(meta_tmp[u].union_cnt);
                        noc_write_async(g_my_noc0, TT_BM_L1_SUB_BUF_ADDR + kQsaSubMetaOff + u * sizeof(BmQsaUserMeta),
                                        TT_BM_L1_LEAD_EXTRA_ADDR + u * sizeof(BmQsaUserMeta), act_b, ID_SYNC);
                    }
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                    FENCE();
                    if (any_idx) {
                        mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR + kQsaSubIdxQOff,
                                          TT_BM_L1_SUB_BUF_ADDR + kQsaSubIdxQOff, B * iq_u_bytes);
                        round_release(r_tail_done);
                    }
                }
            }
            if (!par_u_qsa) {
                if (any_idx) {
                    const bool direct_tok = (B == 1u && g_cfg.num_helpers >= 112u);
                    auto *tok_sel = (uint16_t (*)[TT_Q38_IDX_TOP_BLOCKS])(TT_BM_L1_LEAD_EXTRA_ADDR + 0x20400u);
                    for (uint32_t u = 0u; u < B; ++u) {
                        if (!u_need_idx[u])
                            continue;
                        uint32_t tok_cnt[TT_BM_MAX_MTP_K + 1u]{};
                        if (!bm_qsa_radix_user_root(r_idx_base + u * 28u, cmd.user_pos[u], R_u, rdx_msg_l1,
                                                    TT_BM_L1_LEAD_EXTRA_ADDR, tok_sel, tok_cnt, meta_dst[u],
                                                    direct_tok)) {
                            qsa_build_user_union(tok_sel, tok_cnt, R_u, meta_dst[u]);
                            for (uint32_t c = 0u; c < 8u; ++c)
                                meta_dst[u].ch_cnt[c] = 0u;
                        }
                    }
                }
                sel_diag = meta_dst[0].union_cnt;
                for (uint32_t u = 0u; u < B; ++u) {
                    if (!par_tail_leads)
                        bm_qsa_mcast_tail_u_os(u, meta_dst[u].total_tail_toks);
                    const uint32_t m_off = TT_BM_L1_SUB_BUF_ADDR + kQsaSubMetaOff + u * sizeof(BmQsaUserMeta);
                    mcast_all_src_dst(m_off, m_off, bm_qsa_meta_active_bytes(meta_dst[u].union_cnt));
                }
            }
            round_release(r_pkt);

            // Finish deferred idx_k + aux_ckpt + dram_tail writes OVERLAPPED 100% with helpers' r_heads!
            if (can_defer_tail) {
                bm_qsa_finish_tail_deferred(ld, gd, ikn_priv, tail_tmp);
            }

            // Zero unused rows in chip_idx's r_heads slice if rows % 8 != 0!
            if (!row1 && (rows & 7u) != 0u) {
                const uint32_t g_last = ng - 1u, r0 = rows & 7u;
                const uint32_t base_g = TT_BM_L1_SUB_BUF_ADDR + g_cfg.chip_idx * head_stride + g_last * head_g_bytes;
                for (uint32_t kt = 0u; kt < 96u; ++kt) {
                    auto *p = (uint32_t *)(base_g + kt * 256u + r0 * 32u);
                    for (uint32_t w = 0u; w < (8u - r0) * 8u; ++w)
                        p[w] = 0u;
                }
            }
            const bool one_wave_b1 = (B == 1u && R_u > 1u && g_cfg.num_helpers >= 112u);
            if (par_u_qsa || one_wave_b1) {
                round_gather_eth(B * R_u * 6u, TT_BM_L1_SUB_BUF_ADDR, head_stride, r_heads);
            } else {
                for (uint32_t t = 0u; t + 1u < R_u; ++t) {
                    round_collect(B * 6u, r_tok_base + t);
                    round_release(r_tok_base + t);
                }
                round_gather_eth(B * 6u, TT_BM_L1_SUB_BUF_ADDR, head_stride, r_heads);
            }

            bm_ring_ag_prime((ng == 1u) ? TT_BM_L1_X_ACT_ADDR : TT_BM_L1_SUB_BUF_ADDR, out_stride);
            round_collect(blocks, r_out);
            if (ng == 1u) {
                bm_ag_and_mcast_root(TT_BM_L1_X_ACT_ADDR, out_stride);
            } else {
                bm_ag_and_mcast_groups_root(out_stride, ng, out_chip_g_b);
            }
            if (par_tail_leads && can_defer_tail) {
                for (uint32_t u = 1u; u < B; ++u)
                    wait_exact(TT_BM_L1_HANDOFF_ADDR + (8u + u) * 16u, r_out);
            }
            round_release(r_out);
            wait_round(r_out);
        } else {
            if (par_tail_leads && g_cfg.core_idx < B) {
                const uint32_t u = g_cfg.core_idx;
                const uint32_t meta_loc = TT_BM_L1_LEAD_EXTRA_ADDR;
                const uint32_t tkv_loc = TT_BM_L1_LEAD_EXTRA_ADDR + 0x03000u;
                const uint32_t kvn_loc = TT_BM_L1_LEAD_EXTRA_ADDR + 0x07000u;
                const uint32_t ikn_loc = TT_BM_L1_LEAD_EXTRA_ADDR + 0x0A400u;
                const uint32_t tmp_loc = TT_BM_L1_LEAD_EXTRA_ADDR + 0x0A800u;
                const uint32_t us = cmd.user_slot[u];
                noc_read_async(g_cfg.dram_coord[us & 7u], ld.aux_state_addr + (us >> 3) * sizeof(BmQsaTail), tmp_loc,
                               sizeof(BmQsaTail), 10u);
                wait_exact(TT_BM_L1_HANDOFF_ADDR + u * 16u, r_prep);
                noc_read_async(g_cfg.root_noc0, ikn_priv, ikn_loc, 256u, ID_SYNC);
                noc_read_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + kQsaSubKvNewOff + (u * R_u) * 2560u, kvn_loc,
                               R_u * 2560u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
                FENCE();
                const bool early_idx_par = par_u_qsa && any_idx;
                if (early_idx_par) {
                    noc_wait_id(NOC0_BASE, 10u);
                    FENCE();
                    bm_qsa_write_idx_k_early(ld, gd, us, cmd.user_pos[u], R_u, kvn_loc, ikn_loc, tmp_loc);
                    post_sequenced(g_cfg.root_noc0, 0u, 0u, 0u, TT_BM_L1_HANDOFF_ADDR + (16u + u) * 16u, r_tail_done);
                }
                auto &ml = *(BmQsaUserMeta *)meta_loc;
                bm_qsa_update_user_tail(ld, gd, us, cmd.user_pos[u], R_u, use_bfp4, save_ckpt, kvn_loc, ikn_loc,
                                        tmp_loc, tkv_loc, ml, true, !kv_only && can_defer_tail, draft_ckpt_slot,
                                        early_idx_par);
                FENCE_L1();
                if (kv_only) {
                    post_sequenced(g_cfg.root_noc0, 0u, 0u, 0u, TT_BM_L1_HANDOFF_ADDR + (8u + u) * 16u, r_out);
                    wait_round(r_out);
                    return 0u;
                }
                bm_qsa_send_tail_kv_os(u, B, par_u_qsa, ml.total_tail_toks * 1024u, tkv_loc, r_pkt);
                if (par_u_qsa) {
                    post_sequenced(g_cfg.root_noc0, 0u, 0u, 0u, TT_BM_L1_HANDOFF_ADDR + u * 16u, r_prep);
                } else {
                    const uint32_t act_b = bm_qsa_meta_active_bytes(ml.union_cnt);
                    post_sequenced(g_cfg.root_noc0, TT_BM_L1_LEAD_EXTRA_ADDR + u * sizeof(BmQsaUserMeta), meta_loc,
                                   act_b, TT_BM_L1_HANDOFF_ADDR + u * 16u, r_prep);
                }
                if (can_defer_tail) {
                    bm_qsa_finish_tail_deferred(ld, gd, ikn_loc, tmp_loc);
                    post_sequenced(g_cfg.root_noc0, 0u, 0u, 0u, TT_BM_L1_HANDOFF_ADDR + (8u + u) * 16u, r_out);
                }
            }
            wait_round(r_out);
        }
        return sel_diag;
    }

    // Helpers:
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const uint32_t p_cnt = (ld.proj_strips > h) ? ((ld.proj_strips - 1u - h) / nh + 1u) : 0u;
    if (p_cnt > 0u) {
        mvmul_setup(TT_Q38_WFMT_BFP8, TT_Q38_DIM / 16u, TT_BM_L1_X_ACT_ADDR, false, row1);
        if (!prefetched_proj) {
            noc_read_async(g_cfg.dram_coord[h & 7u], ld.proj_dram_addr + (h >> 3) * kProjSb, TT_BM_L1_W_STAGE_ADDR,
                           kProjSb, 0u);
        }
        if (p_cnt > 1u) {
            const uint32_t s1 = h + nh;
            noc_read_async(g_cfg.dram_coord[s1 & 7u], ld.proj_dram_addr + (s1 >> 3) * kProjSb,
                           TT_BM_L1_W_STAGE_ADDR + TT_BM_W_SLOT_STRIDE, kProjSb, 1u);
        }
        const uint32_t out_gstride = row1 ? 32u : 256u;
        for (uint32_t i = 0u; i < p_cnt; ++i) {
            const uint32_t s = h + i * nh, slot = i & 1u;
            uint32_t stage = TT_BM_L1_W_STAGE_ADDR + slot * TT_BM_W_SLOT_STRIDE;
            if (i == 0u && prefetched_proj) {
                noc_wait_id(NOC0_BASE, ID_PREFETCH);
                stage = TT_BM_L1_W_PREFETCH_ADDR;
            } else {
                noc_wait_id(NOC0_BASE, slot);
            }
            uint32_t nc = 0u, na = 0u, nb = 0u, nslot = slot;
            if (i + 2u < p_cnt) {
                const uint32_t ns = h + (i + 2u) * nh;
                nc = g_cfg.dram_coord[ns & 7u];
                na = ld.proj_dram_addr + (ns >> 3) * kProjSb;
                nb = kProjSb;
                if (i == 0u && prefetched_proj)
                    nslot = 0u;
            }
            const uint32_t out_l1 = TT_BM_L1_SCRATCH_ADDR + (i & 3u) * 1024u;
            if (i >= 4u) {
                noc_wait_wr_sent(NOC0_BASE, 0u);
                if (g_cfg.is_silicon)
                    noc_wait_wr_sent(NOC1_BASE, 0u);
            }
            if (i == 0u && prefetched_proj && nb != 0u) {
                mvmul_strip_groups<false>(stage, TT_BM_L1_X_ACT_ADDR, TT_BM_X_GROUP_STRIDE, out_l1, out_gstride,
                                          TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP8, rows);
                noc_read_async(nc, na, TT_BM_L1_W_STAGE_ADDR, nb, 0u);
            } else {
                mvmul_strip_groups<false>(stage, TT_BM_L1_X_ACT_ADDR, TT_BM_X_GROUP_STRIDE, out_l1, out_gstride,
                                          TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP8, rows, nc, na, nb, nslot);
            }
            round_contribute(out_l1, TT_BM_L1_SUB_BUF_ADDR + s * (rows * 32u), rows * 32u, s, r_proj);
        }
    }
    wait_round(r_proj);

    // Save this helper's own gate slices BEFORE r_pkt overwrites SUB_BUF!
    // Keep saved_gate at SCRATCH+0x4F000 (0x14C000..0x14D000 -> strictly < 0x14D000 B>1 L1 GDN conv_hist!).
    const uint32_t saved_gate_l1 =
        TT_BM_L1_SCRATCH_ADDR + ((B == 1u) ? 0x25000u : ((par_u_qsa || nh >= 112u) ? 0x4F000u : 0x54000u));
    const bool one_wave_b1 = (B == 1u && R_u > 1u && nh >= 112u);
    if (kv_only) {
    } else if (par_u_qsa) {
        for (uint32_t gid = h, lslot = 0u; gid < B * R_u * 6u; gid += nh, ++lslot) {
            const uint32_t r = gid / 6u, qh = gid - r * 6u;
            qsa_gather_strips_bf16(96u + qh * 16u, 16u, r, rows, saved_gate_l1 + lslot * 512u);
        }
    } else if (one_wave_b1) {
        if (h < R_u * 6u) {
            const uint32_t t = h / 6u, qh = h - t * 6u;
            qsa_gather_strips_bf16(96u + qh * 16u, 16u, t, rows, saved_gate_l1);
        }
    } else {
        for (uint32_t gid = h; gid < B * 6u; gid += nh) {
            const uint32_t u = gid / 6u, qh = gid - u * 6u, lslot = gid / nh;
            for (uint32_t t = 0u; t < R_u; ++t) {
                qsa_gather_strips_bf16(96u + qh * 16u, 16u, u * R_u + t, rows,
                                       saved_gate_l1 + (lslot * R_u + t) * 512u);
            }
        }
    }

    // 2. 1-pass parallel SFPU norm+RoPE across ALL R rows!
    const uint32_t jobs_per_r = kv_only ? 1u : (any_idx ? 11u : 7u);
    const uint32_t prep_jobs = rows * jobs_per_r;
    const uint32_t qn_w = TT_BM_L1_SUB_BUF_ADDR + kParamOff;
    const uint32_t kn_w = qn_w + 512u, iqn_w = kn_w + 512u;
    const uint32_t in_tmp = TT_BM_L1_SCRATCH_ADDR;
    const uint32_t out_tmp = TT_BM_L1_SCRATCH_ADDR + 0x1000u;
    for (uint32_t job = h; job < prep_jobs; job += nh) {
        const uint32_t r = kv_only ? job : (job / jobs_per_r);
        const uint32_t jt = kv_only ? 6u : (job - r * jobs_per_r);
        const auto *rope_r = (const float *)(TT_BM_L1_SUB_BUF_ADDR + kParamOff + 1536u + r * 256u);
        noc_wait_wr_sent(NOC0_BASE, 0u);
        if (g_cfg.is_silicon)
            noc_wait_wr_sent(NOC1_BASE, 0u);
        if (jt < 6u) {
            qsa_gather_strips_bf16(jt * 16u, 16u, r, rows, in_tmp);
            FENCE_L1();
            sfpu_qsa_norm_rope(in_tmp, qn_w, 256u, rope_r, out_tmp);
            round_contribute(out_tmp, TT_BM_L1_SUB_BUF_ADDR + kQsaSubQOff + r * 6144u + jt * 1024u, 1024u, job, r_prep);
        } else if (jt == 6u) {
            qsa_gather_strips_bf16(192u, 16u, r, rows, in_tmp);
            qsa_gather_strips_bf16(208u, 16u, r, rows, in_tmp + 512u);
            qsa_gather_strips_bf16(256u, 8u, r, rows, in_tmp + 1024u);
            FENCE_L1();
            sfpu_qsa_norm_rope(in_tmp, kn_w, 256u, rope_r, out_tmp);
            sfpu_setup_f32(false);
            sfpu_unpack_bf16_to_dst(in_tmp + 512u, 256u, 0u);
            sfpu_unpack_bf16_to_dst(in_tmp + 1024u, 128u, 16u);
            TTI_STALLWAIT(STALL_PACK, WAIT_FPU);
            sfpu_pack_blocks(0u, 6u, out_tmp + 1024u);
            TTI_SETADC(1u, 0u, 2u, 0u);
            FENCE();
            round_contribute(out_tmp, TT_BM_L1_SUB_BUF_ADDR + kQsaSubKvNewOff + r * 2560u, 2560u, job, r_prep);
        } else {
            const uint32_t ih = jt - 7u;
            qsa_gather_strips_bf16(224u + ih * 8u, 8u, r, rows, in_tmp);
            FENCE_L1();
            sfpu_qsa_norm_rope(in_tmp, iqn_w, 128u, rope_r, out_tmp);
            const auto *fp = (const float *)out_tmp;
            const uint32_t bf_l1 = out_tmp + 512u;
            auto *bp = (uint16_t *)bf_l1;
            for (uint32_t d = 0u; d < 128u; d += 4u) {
                const float f0 = fp[d + 0u], f1 = fp[d + 1u], f2 = fp[d + 2u], f3 = fp[d + 3u];
                bp[d + 0u] = q38_f32_to_bf16(f0);
                bp[d + 1u] = q38_f32_to_bf16(f1);
                bp[d + 2u] = q38_f32_to_bf16(f2);
                bp[d + 3u] = q38_f32_to_bf16(f3);
            }
            FENCE_L1();
            const uint32_t u = r / R_u, t = r - u * R_u;
            const uint32_t iq_u_bytes = ((R_u + 1u) >> 1) * 2048u;
            const uint32_t dst_b =
                TT_BM_L1_SUB_BUF_ADDR + kQsaSubIdxQOff + u * iq_u_bytes + (t >> 1) * 2048u + ((t & 1u) * 4u + ih) * 32u;
            const uint32_t noc = (g_cfg.is_silicon && (job & 1u)) ? NOC1_BASE : NOC0_BASE;
            for (uint32_t kt = 0u; kt < 7u; ++kt)
                noc_write_async_on(noc, g_cfg.root_noc0, dst_b + kt * 256u, bf_l1 + kt * 32u, 32u, 0u);
            post_sequenced_on(noc, g_cfg.root_noc0, dst_b + 7u * 256u, bf_l1 + 7u * 32u, 32u,
                              TT_BM_L1_ROUND_SEQ_ADDR + job * 16u, r_prep);
        }
    }
    if (kv_only) {
        wait_round(r_out);
        return 0u;
    }

    const bool prefetched_out = (h < out_tasks);
    if (par_u_qsa) {
        const bool early_idx_par = par_tail_leads && any_idx;
        wait_round(early_idx_par ? r_tail_done : r_pkt);
        bm_qsa_par_helper_run(ld, cmd, use_bfp4, r_idx_base, r_pkt, r_heads, head_g_bytes, head_stride, out_tasks,
                              out_half_bytes, saved_gate_l1, par_tail_leads, early_idx_par);
    } else {
        if (any_idx) {
            wait_round(r_tail_done);
            // Key buffers live in SCRATCH + 0x10000 (5 tokens x 2048 keys x 4 B = 40 KB <= 100 KB; < 0x25000 saved_gate!).
            constexpr uint32_t kKeyStr = 2048u;
            const uint32_t iq_u_bytes = ((R_u + 1u) >> 1) * 2048u;
            auto *my_keys = (uint32_t *)(TT_BM_L1_SCRATCH_ADDR + 0x10000u);
            auto *my_blks = (uint16_t *)(TT_BM_L1_SCRATCH_ADDR + 0x22000u);
            const bool direct_tok = (B == 1u && nh >= 112u);
            for (uint32_t u = 0u; u < B; ++u) {
                if (!u_need_idx[u])
                    continue;
                const uint32_t max_c = (cmd.user_pos[u] + R_u) >> 2;
                BmIdxPass0 p0;
                const uint32_t n_sc = bm_qsa_score_idx_user(ld.idx_k_addr + cmd.user_slot[u] * ld.aux_slot_stride,
                                                            TT_BM_L1_SUB_BUF_ADDR + kQsaSubIdxQOff + u * iq_u_bytes,
                                                            cmd.user_pos[u], R_u, max_c, my_keys, kKeyStr, my_blks, p0);
                bm_qsa_radix_user_helper(my_keys, kKeyStr, my_blks, n_sc, cmd.user_pos[u], R_u, r_idx_base + u * 28u,
                                         rdx_msg_l1, TT_BM_L1_LEAD_EXTRA_ADDR, p0, direct_tok);
            }
        }
        wait_round(r_pkt);

        // 3. Single-read KV union 6-head SFPU attention + parallel B*6 merge + o_proj prefetch!
        bm_qsa_attn_and_merge(ld, cmd, use_bfp4, r_tok_base, r_heads, head_g_bytes, head_stride, out_tasks,
                              out_half_bytes, saved_gate_l1, par_tail_leads, r_pkt);
    }
    wait_round(r_heads);

    // 4. o_proj: 40 blocks/chip x 2 K-halves (shared -O2 gdn_helper_out_proj -> saves ~1 KB ELF + full -O2!)
    gdn_helper_out_proj(ld, h, nh, rows, row1, ng, blocks, out_half_k, out_half_bytes, head_g_bytes, head_stride,
                        out_blk_b, out_chip_g_b, out_stride, prefetched_out, r_out);
    if (next_gr)
        gr_prefetch_down(*next_gr);
    wait_round(r_out);
    return 0u;
}

} // namespace q38bm
