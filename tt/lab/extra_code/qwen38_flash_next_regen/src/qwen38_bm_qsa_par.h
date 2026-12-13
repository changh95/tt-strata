// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// User-partitioned parallel multi-user QSA attention + 1-wave low-fan-in merge (`B = 2..8`, `R_u = 1..5`):
// - Unpacks Q ONCE and packs O ONCE per token across continuous 2-ID ping-pong 8-block SHFLSHR1 SFPU!
// - 1-wave merge across 112 helpers (<= 5 partials/head on 8x4 vs 112 partials x 4 waves -> 10x faster merge!).
#pragma once

#include "qwen38_bm_qsa_mm32.h"
#include "qwen38_bm_qsa_par_idx.h"

namespace q38bm {

// Continuous 2-ID ping-pong 8-block SHFLSHR1 SFPU attention for ONE token `t` across ALL `n_blks` blocks (+ optional fused tail)!
// Unpacks Q ONCE and packs O ONCE -> ZERO intermediate O unpack/pack between 32-block batches!
[[gnu::noinline, gnu::optimize("Os")]] static void
bm_qsa_par_run_tok_attn(uint32_t dram_u, uint32_t blk_bytes, uint32_t half_bytes, bool use_bfp4, bool allow_mm32,
                        const uint16_t *blks, uint32_t n_blks, uint32_t q_tok_l1, uint32_t tail_kv_u,
                        uint32_t tail_start, uint32_t tail_len, uint32_t o_part_l1, uint32_t raw_batch, uint32_t red_l1,
                        uint32_t kv_f32, uint32_t kv_rd_noc, float mh[6], float lh[6]) {
    constexpr uint32_t kPartB = sizeof(BmQsaPart);
    for (uint32_t qh = 0u; qh < 6u; ++qh) {
        mh[qh] = -1e30f;
        lh[qh] = 0.0f;
    }
    const bool use_mm32 = (!use_bfp4 && allow_mm32 && n_blks > 0u);
    if (use_mm32) {
        bm_qsa_mm32_run_tok(dram_u, blks, n_blks, q_tok_l1, o_part_l1, kv_rd_noc, mh, lh);
        if (tail_len > 0u) {
            qsa_record_attn_replays();
            sfpu_setup_f32(false);
            sfpu_unpack_f32(q_tok_l1, 24u, 0u);
            wait_tensix(WAIT_UNPACK0);
            bm_qsa_unpack_o_6h_os(o_part_l1);
            bm_qsa_run_tail_6h_os(tail_kv_u, tail_start, tail_len, red_l1, mh, lh);
            bm_qsa_pack_o_6h_os(o_part_l1);
        }
        for (uint32_t qh = 0u; qh < 6u; ++qh) {
            auto *p = (BmQsaPart *)(o_part_l1 + qh * kPartB);
            p->m = mh[qh];
            p->l = lh[qh];
        }
        return;
    }
    sfpu_setup_f32(false);
    sfpu_unpack_f32(q_tok_l1, 24u, 0u);
    wait_tensix(WAIT_UNPACK0);

    if (n_blks > 0u) {
        if (!use_bfp4)
            qsa_setup_bfp8_unpack();
        // 2-slot x 8-block (16 x 2176 B = 34.8 KB) continuous ping-pong DRAM read ring!
        const uint32_t step = use_bfp4 ? 4u : 8u;
        uint32_t rd_sent = 0u;
        auto issue_chunk = [&](uint32_t slot, uint32_t id) __attribute__((optimize("Os"))) -> uint32_t {
            const uint32_t c0 = rd_sent;
            const uint32_t lim = (rd_sent + step < n_blks) ? (rd_sent + step) : n_blks;
            for (; rd_sent < lim; ++rd_sent) {
                const uint32_t blk = blks[rd_sent];
                const uint32_t l1 = raw_batch + (slot * 8u + (rd_sent - c0)) * blk_bytes;
                noc_read_async_on(kv_rd_noc, g_cfg.dram_coord[blk & 7u], dram_u + (blk >> 3) * blk_bytes, l1, blk_bytes,
                                  id);
            }
            return lim - c0;
        };
        uint32_t cur_n = issue_chunk(0u, 0u);
        uint32_t cur_slot = 0u, nxt_n = 0u;
        if (rd_sent < n_blks)
            nxt_n = issue_chunk(1u, 1u);

        while (cur_n > 0u) {
            noc_wait_id(kv_rd_noc, cur_slot);
            FENCE();
            const uint32_t base_l1 = raw_batch + cur_slot * 8u * blk_bytes;
            if (use_bfp4) {
                for (uint32_t bi = 0u; bi < cur_n; ++bi) {
                    const uint32_t cur = base_l1 + bi * blk_bytes;
                    bm_qsa_unpack_bfp4_pair(cur, half_bytes, kv_f32);
                    FENCE_L1(); // tt-strata Q-L U1-1: the unpacker reads what the core just dequantized.
                    bm_qsa_sfpu_blk_6h(kv_f32, kv_f32 + 4096u, red_l1, 4u, false, mh, lh);
                }
            } else {
                uint32_t k_ptrs[8], v_ptrs[8];
                for (uint32_t bi = 0u; bi < cur_n; ++bi) {
                    const uint32_t cur = base_l1 + bi * blk_bytes;
                    k_ptrs[bi] = cur;
                    v_ptrs[bi] = cur + half_bytes;
                }
                bm_qsa_sfpu_blks_6h(k_ptrs, v_ptrs, cur_n, red_l1, 4u, true, mh, lh);
            }
            const uint32_t done_slot = cur_slot;
            cur_slot ^= 1u;
            cur_n = nxt_n;
            nxt_n = (rd_sent < n_blks) ? issue_chunk(done_slot, done_slot) : 0u;
        }
    }

    if (tail_len > 0u) {
        if (n_blks > 0u && !use_bfp4) {
            wait_tensix(WAIT_SFPU);
            sfpu_setup_f32(false);
        }
        bm_qsa_run_tail_6h_os(tail_kv_u, tail_start, tail_len, red_l1, mh, lh);
    }

    bm_qsa_pack_o_6h_os(o_part_l1);
    for (uint32_t qh = 0u; qh < 6u; ++qh) {
        auto *p = (BmQsaPart *)(o_part_l1 + qh * kPartB);
        p->m = mh[qh];
        p->l = lh[qh];
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_par_build_pref_os(uint32_t pos0, uint32_t R_u,
                                                                            uint32_t pref[TT_BM_MAX_MTP_K + 2u]) {
    pref[0] = 0u;
    for (uint32_t t = 0u; t < R_u; ++t) {
        const uint32_t nc_t = (pos0 + t + 1u) >> 2;
        pref[t + 1u] = pref[t] + ((nc_t < TT_Q38_IDX_TOP_BLOCKS) ? nc_t : TT_Q38_IDX_TOP_BLOCKS);
    }
}

// Unified helper entry for user-partitioned multi-user QSA (Stage 1 Indexer/Radix + Stage 2 Attn + Stage 3 1-Wave Merge)!
[[gnu::noinline, gnu::optimize("Os")]] static void
bm_qsa_par_helper_run(const BmLayerDesc &ld, const BmCmd &cmd, bool use_bfp4, uint32_t r_idx_base, uint32_t r_pkt,
                      uint32_t r_heads, uint32_t head_g_bytes, uint32_t head_stride, uint32_t out_tasks,
                      uint32_t out_half_bytes, uint32_t saved_gate_l1, bool par_tail_unicast, bool wait_pkt_after_idx) {
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const uint32_t B = cmd.batch_size, R_u = cmd.rows_per_u;
    const bool row1 = (cmd.rows == 1u);
    const uint32_t blk_bytes = use_bfp4 ? TT_Q38_KV_BFP4_BLK_BYTES : TT_Q38_KV_BFP8_BLK_BYTES;
    const uint32_t half_bytes = use_bfp4 ? TT_Q38_KV_BFP4_HALF_BYTES : TT_Q38_KV_BFP8_HALF_BYTES;

    uint32_t my_u = 0u, u_h0 = 0u, u_nh = 0u, lh = 0u;
    bm_qsa_par_helper_team(h, B, nh, my_u, u_h0, u_nh, lh);

    const uint32_t pos0 = cmd.user_pos[my_u];
    const uint32_t pre_tail = pos0 & 3u;
    const uint32_t end_blk = (pos0 + R_u) >> 2;
    const bool need_idx = (end_blk > TT_Q38_IDX_TOP_BLOCKS);
    uint32_t pref[TT_BM_MAX_MTP_K + 2u];
    bm_qsa_par_build_pref_os(pos0, R_u, pref);
    uint32_t t_len[TT_BM_MAX_MTP_K + 1u]{}, t_start[TT_BM_MAX_MTP_K + 1u]{};
    for (uint32_t t = 0u; t < R_u; ++t) {
        t_len[t] = (pos0 + t + 1u) & 3u;
        t_start[t] = (t_len[t] > 0u) ? (pre_tail + t + 1u - t_len[t]) : 0u;
    }
    const uint32_t tot_b = pref[R_u];
    const uint32_t rx_tok_blks = TT_BM_L1_SCRATCH_ADDR + 0x24000u; // 2 x 1024 B

    // Stage 1: Autonomous u_nh-helper score + radix + direct per-token emit (if this user needs sparse selection!).
    if (need_idx) {
        constexpr uint32_t kKeyStr = 2048u;
        const uint32_t iq_u_bytes = ((R_u + 1u) >> 1) * 2048u;
        auto *my_keys = (uint32_t *)(TT_BM_L1_SCRATCH_ADDR + 0x10000u);
        auto *my_blks = (uint16_t *)(TT_BM_L1_SCRATCH_ADDR + 0x22000u);
        BmIdxPass0 p0;
        const uint32_t n_sc = bm_qsa_score_idx_user(ld.idx_k_addr + cmd.user_slot[my_u] * ld.aux_slot_stride,
                                                    TT_BM_L1_SUB_BUF_ADDR + kQsaSubIdxQOff + my_u * iq_u_bytes, pos0,
                                                    R_u, end_blk, my_keys, kKeyStr, my_blks, p0, lh, u_nh);
        bm_qsa_radix_emit_par(my_keys, kKeyStr, my_blks, n_sc, pos0, R_u, u_h0, u_nh, lh, r_idx_base, p0, pref,
                              rx_tok_blks);
    }
    if (wait_pkt_after_idx)
        wait_round(r_pkt);

    // Stage 2: Continuous 2-ID ping-pong 8-block SHFLSHR1 attention for our 0..2 overlapped tokens (+ tail on u_nh-1)!
    constexpr uint32_t kPartB = sizeof(BmQsaPart);
    constexpr uint32_t kTokPartB = 6u * kPartB;
    const uint32_t o_acc_l1 = TT_BM_L1_SCRATCH_ADDR;
    const uint32_t merge_recv = TT_BM_L1_SCRATCH_ADDR + 0x28000u;
    const uint32_t raw_batch = TT_BM_L1_W_STAGE_ADDR;
    const uint32_t red_l1 = TT_BM_L1_W_STAGE_ADDR + 0x11000u;
    const uint32_t kv_f32 = TT_BM_L1_W_STAGE_ADDR + 0x12000u;
    const uint32_t exp_l1 = TT_BM_L1_W_STAGE_ADDR + 0x16000u;
    const uint32_t out512 = TT_BM_L1_W_STAGE_ADDR + 0x16400u;
    const uint32_t dram_u = ld.state_addr + cmd.user_slot[my_u] * ld.state_slot_stride;
    const uint32_t q_user_l1 = TT_BM_L1_SUB_BUF_ADDR + kQsaSubQOff + (my_u * R_u) * 6144u;
    const uint32_t tail_kv_u = TT_BM_L1_SUB_BUF_ADDR + kQsaSubTailKvOff + my_u * 16384u;
    // Keep bulk DRAM KV reads strictly on NOC0 (Blackhole NoC1 bulk-read + write deadlock hazard!).
    constexpr uint32_t kv_rd_noc = NOC0_BASE;

    const bool is_tail_own = (lh + 1u == u_nh);
    bool tail_waited = false;
    auto ensure_tail = [&]() {
        if (!tail_waited && par_tail_unicast && (pre_tail + R_u > 0u)) {
            wait_exact(TT_BM_L1_HANDOFF_ADDR + kQsaTailHandoffSlot * 16u, r_pkt);
            tail_waited = true;
        }
    };

    uint32_t my_glo = 0u, my_ghi = 0u;
    bm_qsa_par_lh_bounds(lh, u_nh, tot_b, my_glo, my_ghi);
    bool replays_rec = false;
    uint32_t n_sent = 0u;
    uint32_t sent_t[6]{}, sent_cidx[6]{}, sent_part_l1[6]{};
    float sent_l[6][6]{};

    for (uint32_t t = 0u; t < R_u; ++t) {
        uint32_t lh_lo = 0u, lh_hi = 0u;
        bm_qsa_par_tok_lh_range(pref[t], pref[t + 1u], tot_b, u_nh, lh_lo, lh_hi);
        const bool has_blk = (lh >= lh_lo && lh < lh_hi);
        const bool do_tail = is_tail_own && (t_len[t] > 0u);
        if (!has_blk && !do_tail)
            continue;
        if (do_tail)
            ensure_tail();
        uint16_t loc_blks[TT_Q38_IDX_TOP_BLOCKS];
        uint32_t nb = 0u;
        if (has_blk) {
            const uint32_t sub_lo = (my_glo > pref[t]) ? (my_glo - pref[t]) : 0u;
            const uint32_t sub_hi = ((my_ghi < pref[t + 1u]) ? my_ghi : pref[t + 1u]) - pref[t];
            nb = sub_hi - sub_lo;
            const uint32_t rot = (nb > 0u) ? (((h & 7u) * nb) >> 3) : 0u;
            if (need_idx) {
                const uint32_t rslot = (my_glo < pref[t]) ? 1u : 0u;
                const auto *src_b = (const uint16_t *)(rx_tok_blks + rslot * 1024u) + sub_lo;
                for (uint32_t k = 0u; k < nb; ++k) {
                    const uint32_t sk = (k + rot < nb) ? (k + rot) : (k + rot - nb);
                    loc_blks[k] = src_b[sk];
                }
            } else {
                for (uint32_t k = 0u; k < nb; ++k) {
                    const uint32_t sk = (k + rot < nb) ? (k + rot) : (k + rot - nb);
                    loc_blks[k] = uint16_t(sub_lo + sk);
                }
            }
        }
        const bool tok_mm32 = (!use_bfp4 && need_idx && nb > 0u);
        if (!replays_rec && !tok_mm32) {
            qsa_record_attn_replays();
            replays_rec = true;
        }
        const uint32_t out_p = o_acc_l1 + n_sent * kTokPartB;
        float mh_t[6];
        bm_qsa_par_run_tok_attn(dram_u, blk_bytes, half_bytes, use_bfp4, need_idx, loc_blks, nb, q_user_l1 + t * 6144u,
                                tail_kv_u, do_tail ? t_start[t] : 0u, do_tail ? t_len[t] : 0u, out_p, raw_batch, red_l1,
                                kv_f32, kv_rd_noc, mh_t, sent_l[n_sent]);
        if (tok_mm32)
            replays_rec = do_tail;
        sent_t[n_sent] = t;
        sent_cidx[n_sent] = has_blk ? (lh - lh_lo) : ((lh_lo < lh_hi) ? (lh_hi - lh_lo) : 0u);
        sent_part_l1[n_sent] = out_p;
        ++n_sent;
    }
    FENCE_L1();

    // Overlap o_proj strip 0 prefetch with 1-wave merge!
    if (h < out_tasks) {
        noc_read_async(g_cfg.dram_coord[h & 7u], ld.out_dram_addr + (h >> 3) * out_half_bytes, TT_BM_L1_W_PREFETCH_ADDR,
                       out_half_bytes, ID_PREFETCH);
    }

    // Stage 3: 1-Wave Low-Fan-In Parallel Merge across all B * R_u * 6 heads!
    const uint32_t total_gids = B * R_u * 6u;
    const uint32_t slot_cap = (total_gids <= nh) ? 64u : 16u;
    post_seq_prime(r_heads);
    uint32_t infl0 = 0u, infl1 = 0u;
    for (uint32_t si = 0u; si < n_sent; ++si) {
        const uint32_t r_tok = my_u * R_u + sent_t[si];
        const uint32_t ci = sent_cidx[si];
        for (uint32_t qh = 0u; qh < 6u; ++qh) {
            const uint32_t gid = r_tok * 6u + qh;
            const uint32_t dst_h = (gid < nh) ? gid : (gid % nh);
            if (dst_h == h)
                continue;
            const uint32_t lslot = (gid < nh) ? 0u : (gid / nh);
            const uint32_t m_idx = lslot * slot_cap + ci;
            const bool n1 = g_cfg.is_silicon && (((qh ^ h) & 1u) != 0u);
            const uint32_t noc = n1 ? NOC1_BASE : NOC0_BASE;
            uint32_t &infl = n1 ? infl1 : infl0;
            if (infl == 8u) {
                noc_wait_wr_sent(noc, 0u);
                infl = 0u;
            }
            const uint32_t sb = (sent_l[si][qh] > 0.0f) ? kPartB : 16u;
            post_sequenced_primed_on(noc, g_cfg.helper_coords[dst_h], merge_recv + m_idx * kPartB,
                                     sent_part_l1[si] + qh * kPartB, sb, TT_BM_L1_HANDOFF_ADDR + (80u + m_idx) * 16u);
            ++infl;
        }
    }
    bm_drain_both_nocs_os();

    for (uint32_t gid = h, lslot = 0u; gid < total_gids; gid += nh, ++lslot) {
        const uint32_t r = gid / 6u, qh = gid - r * 6u;
        const uint32_t u = r / R_u, t = r - u * R_u;
        uint32_t h0_u = 0u, unh_u = 0u;
        bm_qsa_par_user_team(u, B, nh, h0_u, unh_u);
        const uint32_t upos0 = cmd.user_pos[u];
        uint32_t upref[TT_BM_MAX_MTP_K + 2u];
        bm_qsa_par_build_pref_os(upos0, R_u, upref);
        uint32_t lh_lo = 0u, lh_hi = 0u;
        bm_qsa_par_tok_lh_range(upref[t], upref[t + 1u], upref[R_u], unh_u, lh_lo, lh_hi);
        const uint32_t n_blk_c = (lh_lo < lh_hi) ? (lh_hi - lh_lo) : 0u;
        const bool extra_tail = (((upos0 + t + 1u) & 3u) > 0u) && !(lh_lo < lh_hi && lh_hi == unh_u);
        const uint32_t n_c = n_blk_c + (extra_tail ? 1u : 0u);

        uint32_t act_o[64];
        float act_m[64], act_l[64];
        uint32_t n_act = 0u;
        float m_max = -1e30f;
        for (uint32_t ci = 0u; ci < n_c; ++ci) {
            const uint32_t src_h = h0_u + ((ci < n_blk_c) ? (lh_lo + ci) : (unh_u - 1u));
            const uint32_t m_idx = lslot * slot_cap + ci;
            uint32_t p_addr = merge_recv + m_idx * kPartB;
            if (src_h == h) {
                for (uint32_t si = 0u; si < n_sent; ++si) {
                    if (sent_t[si] == t) {
                        p_addr = sent_part_l1[si] + qh * kPartB;
                        break;
                    }
                }
            } else {
                wait_exact(TT_BM_L1_HANDOFF_ADDR + (80u + m_idx) * 16u, r_heads);
            }
            const auto &src = *(const BmQsaPart *)p_addr;
            if (src.l == 0.0f)
                continue;
            act_o[n_act] = p_addr + uint32_t(offsetof(BmQsaPart, o));
            act_m[n_act] = src.m;
            act_l[n_act] = src.l;
            if (src.m > m_max)
                m_max = src.m;
            ++n_act;
        }
        bm_qsa_finish_head_send_os(act_o, act_m, act_l, n_act, m_max, exp_l1, saved_gate_l1 + lslot * 512u, out512,
                                   true, row1, head_stride, head_g_bytes, r, qh, gid, r_heads);
    }
}

} // namespace q38bm
