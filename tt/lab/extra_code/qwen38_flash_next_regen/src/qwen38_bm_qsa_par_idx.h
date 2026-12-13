// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// User-partitioned parallel multi-user QSA indexer, autonomous team radix, and direct per-token emit
// (`B = 2..8`, `R_u = 1..5`): eliminates 8x serial user radix + Root bottleneck + 82 KB meta mcast!
#pragma once

#include "qwen38_bm_qsa_attn.h"

namespace q38bm {

[[gnu::noinline, gnu::optimize("Os")]] static void bm_drain_both_nocs_os() {
    noc_wait_wr_sent(NOC0_BASE, 0u);
    if (g_cfg.is_silicon)
        noc_wait_wr_sent(NOC1_BASE, 0u);
}

// Partition `nh` helpers evenly across `B` users (`u_nh >= floor(nh / B)` per user, contiguous!).
[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_par_user_team(uint32_t u, uint32_t B, uint32_t nh,
                                                                        uint32_t &h0, uint32_t &u_nh) {
    const uint32_t q = nh / B, r = nh % B;
    if (u < r) {
        u_nh = q + 1u;
        h0 = u * (q + 1u);
    } else {
        u_nh = q;
        h0 = r * (q + 1u) + (u - r) * q;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_par_helper_team(uint32_t h, uint32_t B, uint32_t nh,
                                                                          uint32_t &my_u, uint32_t &h0, uint32_t &u_nh,
                                                                          uint32_t &lh) {
    const uint32_t q = nh / B, r = nh % B, big = r * (q + 1u);
    if (h < big) {
        u_nh = q + 1u;
        my_u = h / u_nh;
        h0 = my_u * u_nh;
    } else {
        u_nh = q;
        my_u = r + (h - big) / q;
        h0 = big + (my_u - r) * q;
    }
    lh = h - h0;
}

static inline uint32_t bm_qsa_par_tail_owner(uint32_t u, uint32_t B, uint32_t nh) {
    uint32_t h0 = 0u, u_nh = 0u;
    bm_qsa_par_user_team(u, B, nh, h0, u_nh);
    return h0 + u_nh - 1u;
}

// Exact contiguous [glo, ghi) block-eval slice owned by local helper `lh` in [0, u_nh).
// Gives `u_tail_owner` (lh == u_nh - 1) 6 fewer blocks when tot_b >= 256 so <=3 extra tail tokens hide 100%!
[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_par_lh_bounds(uint32_t lh, uint32_t u_nh, uint32_t tot_b,
                                                                        uint32_t &glo, uint32_t &ghi) {
    if (tot_b >= 256u && u_nh >= 8u) {
        const uint32_t eff_b = tot_b + 6u;
        glo = (lh * eff_b) / u_nh;
        ghi = ((lh + 1u) * eff_b) / u_nh;
        if (glo > tot_b) glo = tot_b;
        if (ghi > tot_b) ghi = tot_b;
    } else {
        glo = (lh * tot_b) / u_nh;
        ghi = ((lh + 1u) * tot_b) / u_nh;
    }
}

// Exact half-open local-helper range [lh_lo, lh_hi) overlapping token block range [p0, p1) in [0, tot_b).
[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_par_tok_lh_range(uint32_t p0, uint32_t p1, uint32_t tot_b,
                                                                           uint32_t u_nh, uint32_t &lh_lo,
                                                                           uint32_t &lh_hi) {
    lh_lo = u_nh;
    lh_hi = 0u;
    if (p0 >= p1 || tot_b == 0u)
        return;
    for (uint32_t lh = 0u; lh < u_nh; ++lh) {
        uint32_t glo = 0u, ghi = 0u;
        bm_qsa_par_lh_bounds(lh, u_nh, tot_b, glo, ghi);
        if (glo < p1 && ghi > p0) {
            if (lh < lh_lo)
                lh_lo = lh;
            lh_hi = lh + 1u;
        }
    }
}

static inline bool bm_qsa_par_can_enable(const BmCmd &cmd, uint32_t nh) {
    const uint32_t B = cmd.batch_size, R_u = cmd.rows_per_u;
    if (B < 2u || B > TT_BM_MAX_BATCH || nh < 7u)
        return false;
    const uint32_t min_unh = nh / B;
    if (min_unh < R_u || min_unh < 2u || ((B * R_u * 6u + nh - 1u) / nh) > 8u)
        return false;
    const uint32_t max_blks_lim = (min_unh * 2048u > 128u) ? (min_unh * 2048u - 128u) : 0u;
    for (uint32_t u = 0u; u < B; ++u) {
        const uint32_t end_blk = (cmd.user_pos[u] + R_u) >> 2;
        if (end_blk > TT_Q38_IDX_TOP_BLOCKS && end_blk > max_blks_lim)
            return false;
    }
    return true;
}

// Autonomous u_nh-helper team radix + direct per-token emit -> unicast [sub_lo, sub_hi) blocks to attention helpers!
[[gnu::noinline, gnu::optimize("Os")]] static void
bm_qsa_radix_emit_par(const uint32_t *my_keys_base, uint32_t key_str, const uint16_t *my_blks, uint32_t n_sc,
                      uint32_t pos0, uint32_t R_u, uint32_t u_h0, uint32_t u_nh, uint32_t lh, uint32_t r_base,
                      const BmIdxPass0 &p0, const uint32_t pref[TT_BM_MAX_MTP_K + 2u], uint32_t rx_tok_blks) {
    const bool sorted_in = (u_nh >= 8u);
    constexpr uint32_t kTokStr = 80u;
    constexpr uint32_t kTokChStr = 1536u;
    // Strictly disjoint inside W_STAGE (128 KB): emit_rx [0..0x15000), pass_rx [0x16000..0x17200), msg_rx [0x1E000..).
    const uint32_t emit_rx = TT_BM_L1_W_STAGE_ADDR;
    const uint32_t pass_rx = TT_BM_L1_W_STAGE_ADDR + 0x16000u;
    const uint32_t msg_rx = TT_BM_L1_W_STAGE_ADDR + 0x1E000u;
    const uint32_t stg_pkt = TT_BM_L1_W_PREFETCH_ADDR;
    const uint32_t msg_tx = TT_BM_L1_W_PREFETCH_ADDR + 0x02000u;
    const uint32_t tok_final = TT_BM_L1_W_PREFETCH_ADDR + 0x03000u;
    auto *eq_buf = (uint16_t *)(TT_BM_L1_W_PREFETCH_ADDR + 0x04800u);
    auto *act_base = (uint16_t *)(TT_BM_L1_SCRATCH_ADDR + 0x04000u);

    uint32_t nc[TT_BM_MAX_MTP_K + 1u]{}, eff_n[TT_BM_MAX_MTP_K + 1u]{}, n_act[TT_BM_MAX_MTP_K + 1u]{};
    BmIdxRadix msg[TT_BM_MAX_MTP_K + 1u]{};
    for (uint32_t t = 0u; t < R_u; ++t) {
        nc[t] = (pos0 + t + 1u) >> 2;
        uint32_t en = n_sc;
        if (sorted_in) {
            while (en > 0u && my_blks[en - 1u] >= nc[t])
                --en;
        }
        eff_n[t] = en;
        if (nc[t] <= TT_Q38_IDX_TOP_BLOCKS)
            msg[t].done = 3u;
    }

    uint32_t m_prefix = 0u, m_need = TT_Q38_IDX_TOP_BLOCKS, m_above = 0u;
    for (uint32_t pass = 0u; pass < 9u; ++pass) {
        const uint32_t r_cnt = r_base + pass * 2u, r_bcast = r_cnt + 1u;
        uint32_t hw[TT_BM_MAX_MTP_K + 1u][16];
        uint32_t loc_min[TT_BM_MAX_MTP_K + 1u], loc_max[TT_BM_MAX_MTP_K + 1u];
        bm_qsa_radix_build_pass_pkts_os(pass, R_u, sorted_in, my_keys_base, key_str, my_blks, nc, eff_n, n_act,
                                        act_base, msg, p0, stg_pkt, hw, loc_min, loc_max);
        post_seq_prime(r_cnt);
        for (uint32_t t = 0u; t < R_u; ++t) {
            if (msg[t].done != 0u || lh == t)
                continue;
            const uint32_t noc = (g_cfg.is_silicon && (((lh ^ t) & 1u) != 0u)) ? NOC1_BASE : NOC0_BASE;
            post_sequenced_primed_on(noc, g_cfg.helper_coords[u_h0 + t], pass_rx + lh * kTokStr, stg_pkt + t * kTokStr,
                                     kTokStr, TT_BM_L1_HANDOFF_ADDR + lh * 16u);
        }
        if (lh < R_u && msg[lh].done == 0u) {
            const BmIdxRadix m_next = bm_qsa_radix_master_decide_o2(pass, stg_pkt + lh * kTokStr, pass_rx, r_cnt,
                                                                    nc[lh], 64u, m_prefix, m_need, m_above, msg[lh],
                                                                    u_nh, 0u, lh);
            msg[lh] = m_next;
            *(BmIdxRadix *)msg_tx = m_next;
            bm_drain_both_nocs_os();
            FENCE_L1();
            post_seq_prime(r_bcast);
            uint32_t infl0 = 0u, infl1 = 0u;
            for (uint32_t p = 0u; p < u_nh; ++p) {
                if (p == lh)
                    continue;
                const bool n1 = g_cfg.is_silicon && ((p & 1u) != 0u);
                const uint32_t noc = n1 ? NOC1_BASE : NOC0_BASE;
                uint32_t &infl = n1 ? infl1 : infl0;
                if (infl == 8u) {
                    noc_wait_wr_sent(noc, 0u);
                    infl = 0u;
                }
                post_sequenced_primed_on(noc, g_cfg.helper_coords[u_h0 + p], msg_rx + lh * sizeof(BmIdxRadix), msg_tx,
                                         sizeof(BmIdxRadix), TT_BM_L1_HANDOFF_ADDR + (60u + lh) * 16u);
                ++infl;
            }
        }
        bool all_done = true;
        for (uint32_t t = 0u; t < R_u; ++t) {
            if (msg[t].done == 0u && lh != t) {
                wait_exact(TT_BM_L1_HANDOFF_ADDR + (60u + t) * 16u, r_bcast);
                msg[t] = ((const BmIdxRadix *)msg_rx)[t];
            }
            if (msg[t].done == 0u)
                all_done = false;
        }
        bm_drain_both_nocs_os();
        if (all_done)
            break;
    }

    // Direct per-token emit -> Token Master lh == t assembles + Quickselects -> unicasts slices to attention helpers!
    const uint32_t r_emit = r_base + 18u, r_deliv = r_base + 19u;
    post_seq_prime(r_emit);
    for (uint32_t t = 0u; t < R_u; ++t) {
        if (msg[t].done != 1u && msg[t].done != 4u)
            continue;
        const uint32_t t_pkt = stg_pkt + t * kTokChStr;
        const uint32_t t_bytes = bm_qsa_radix_build_emit_pkt_os(
            my_keys_base + t * key_str, my_blks, eff_n[t], sorted_in ? 0xFFFFFFFFu : nc[t], msg[t], t_pkt, eq_buf);
        if (lh != t) {
            const uint32_t noc = (g_cfg.is_silicon && (((lh ^ t) & 1u) != 0u)) ? NOC1_BASE : NOC0_BASE;
            post_sequenced_primed_on(noc, g_cfg.helper_coords[u_h0 + t], emit_rx + lh * kTokChStr, t_pkt, t_bytes,
                                     TT_BM_L1_HANDOFF_ADDR + lh * 16u);
        }
    }
    const uint32_t tot_b = pref[R_u];
    if (lh < R_u) {
        auto *dst_b = (uint16_t *)tok_final;
        bm_qsa_direct_tok_master_o2(stg_pkt + lh * kTokChStr, emit_rx, r_emit, nc[lh], msg[lh], dst_b, u_nh, 0u, lh);
        bm_drain_both_nocs_os();
        FENCE_L1();
        const uint32_t p0_t = pref[lh], p1_t = pref[lh + 1u];
        uint32_t lh_lo = 0u, lh_hi = 0u;
        bm_qsa_par_tok_lh_range(p0_t, p1_t, tot_b, u_nh, lh_lo, lh_hi);
        const uint32_t send_b = ((p1_t - p0_t) * 2u + 15u) & ~15u;
        post_seq_prime(r_deliv);
        uint32_t infl0 = 0u, infl1 = 0u;
        for (uint32_t dst_lh = lh_lo; dst_lh < lh_hi; ++dst_lh) {
            uint32_t glo = 0u, ghi = 0u;
            bm_qsa_par_lh_bounds(dst_lh, u_nh, tot_b, glo, ghi);
            const uint32_t slot = (glo < p0_t) ? 1u : 0u;
            const uint32_t dst_a = rx_tok_blks + slot * 1024u;
            if (dst_lh == lh) {
                bm_copy_u16_4x((uint16_t *)dst_a, dst_b, p1_t - p0_t);
            } else {
                const bool n1 = g_cfg.is_silicon && ((dst_lh & 1u) != 0u);
                const uint32_t noc = n1 ? NOC1_BASE : NOC0_BASE;
                uint32_t &infl = n1 ? infl1 : infl0;
                if (infl == 8u) {
                    noc_wait_wr_sent(noc, 0u);
                    infl = 0u;
                }
                post_sequenced_primed_on(noc, g_cfg.helper_coords[u_h0 + dst_lh], dst_a, tok_final, send_b,
                                         TT_BM_L1_HANDOFF_ADDR + (70u + lh) * 16u);
                ++infl;
            }
        }
    }
    // Wait for our own 1..2 overlapped tokens' block lists to arrive into rx_tok_blks[0..1]!
    uint32_t my_glo = 0u, my_ghi = 0u;
    bm_qsa_par_lh_bounds(lh, u_nh, tot_b, my_glo, my_ghi);
    for (uint32_t t = 0u; t < R_u; ++t) {
        if (pref[t] < my_ghi && pref[t + 1u] > my_glo && lh != t)
            wait_exact(TT_BM_L1_HANDOFF_ADDR + (70u + t) * 16u, r_deliv);
    }
    bm_drain_both_nocs_os();
    FENCE();
}

} // namespace q38bm
