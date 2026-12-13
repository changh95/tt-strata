// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Single-read KV union 6-head TTI_REPLAY SFPU attention + parallel B*6 merge for `brisc_qwen38_batch_mtp.cpp`.
#pragma once

#include "qwen38_bm_qsa_tail.h"

namespace q38bm {

[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_unpack_bfp4_pair(uint32_t cur, uint32_t half_bytes,
                                                                           uint32_t kv_f32) {
    q38_unpack_kv4_bfp4_half((const uint8_t *)cur, (float *)kv_f32);
    q38_unpack_kv4_bfp4_half((const uint8_t *)(cur + half_bytes), (float *)(kv_f32 + 4096u));
}

[[gnu::noinline, gnu::optimize("Os")]] static uint32_t
bm_qsa_collect_my_blks(const BmQsaUserMeta &meta, uint32_t h, uint32_t nh, uint16_t *my_blks, uint8_t *my_mask) {
    const uint32_t ucnt = meta.union_cnt;
    uint32_t n_my = 0u;
    for (uint32_t i = h; i < ucnt && n_my < 1024u; i += nh) {
        const uint32_t e = meta.entries[i];
        my_blks[n_my] = uint16_t(e & 0xFFFFu);
        my_mask[n_my] = uint8_t((e >> 16) & 0xFFu);
        ++n_my;
    }
    return n_my;
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_gate_pack_out512(uint32_t gate_src, float inv_l,
                                                                           uint32_t out512, bool wait_wr) {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    wait_tensix(WAIT_UNPACK0 | WAIT_FPU);
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (bf16 << 25) | (1u << 29));
    cfg(70u, 0x00000551u);
    cfg(12u, 32u << 16);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 70u * 4u);
    sfpu_unpack_bf16_to_dst(gate_src, 256u, 16u);
    for (uint32_t b = 0u; b < 4u; ++b) {
        for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
            const uint32_t dr = b * 4u + eo;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 16u + dr));
            sfpu_sigmoid_lreg0();
            sfpu_load_f32_imm<1u>(inv_l);
            TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, dr));
            TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dr));
        }
    }
    if (wait_wr) {
        noc_wait_wr_sent(NOC0_BASE, 0u);
        if (g_cfg.is_silicon)
            noc_wait_wr_sent(NOC1_BASE, 0u);
    }
    sfpu_pack_blocks(0u, 4u, out512);
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_send_out512_r(uint32_t out512, uint32_t dst_g, uint32_t qh,
                                                                        uint32_t lr, uint32_t slot, uint32_t r_seq,
                                                                        uint32_t noc) {
    for (uint32_t kt = 0u; kt < 16u; ++kt) {
        const uint32_t da = dst_g + (qh * 16u + kt) * 256u + lr * 32u;
        if (kt == 15u) {
            post_sequenced_on(noc, g_cfg.root_noc0, da, out512 + kt * 32u, 32u, TT_BM_L1_ROUND_SEQ_ADDR + slot * 16u,
                              r_seq);
        } else {
            noc_write_1_on(noc, g_cfg.root_noc0, da, out512 + kt * 32u, 32u, 0u);
            if (kt == 7u)
                noc_wait_wr_sent(noc, 0u);
        }
    }
}

// Shared merge-finish + gate + out512 send (`Os` -> deduplicates b1_merge, batch_merge & par_helper!).
[[gnu::noinline, gnu::optimize("Os")]] static void
bm_qsa_finish_head_send_os(const uint32_t *act_o, const float *act_m, const float *act_l, uint32_t n_act, float m_max,
                           uint32_t exp_l1, uint32_t gate_l1, uint32_t out512, bool sync_wr, bool row1,
                           uint32_t head_stride, uint32_t head_g_bytes, uint32_t r, uint32_t qh, uint32_t gid,
                           uint32_t sig_seq) {
    float tot_l = 0.0f;
    if (n_act == 1u) {
        sfpu_setup_f32(false);
        sfpu_unpack_f32(act_o[0], 4u, 0u);
        wait_tensix(WAIT_UNPACK0);
        tot_l = act_l[0];
    } else if (n_act > 1u) {
        tot_l = bm_qsa_sfpu_merge_slots(act_o, act_m, act_l, n_act, m_max, exp_l1);
    }
    const float inv_l = (tot_l > 0.0f) ? q38_recipf(tot_l) : 0.0f;
    bm_qsa_gate_pack_out512(gate_l1, inv_l, out512, sync_wr);
    const uint32_t noc = (g_cfg.is_silicon && (gid & 1u)) ? NOC1_BASE : NOC0_BASE;
    if (!sync_wr)
        noc_wait_wr_sent(noc, 0u);
    if (row1) {
        post_sequenced_on(noc, g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + g_cfg.chip_idx * head_stride + qh * 512u,
                          out512, 512u, TT_BM_L1_ROUND_SEQ_ADDR + gid * 16u, sig_seq);
    } else {
        const uint32_t g = r >> 3, lr = r & 7u;
        bm_qsa_send_out512_r(out512, TT_BM_L1_SUB_BUF_ADDR + g_cfg.chip_idx * head_stride + g * head_g_bytes, qh, lr,
                             gid, sig_seq, noc);
    }
}

// Unified B==1 R_u>1 112-helper 1-wave merge (`tok_par_b1` for u_cnt<=20, `tok_grp_b1` for u_cnt>20!).
[[gnu::noinline, gnu::optimize("Os")]] static void
bm_qsa_b1_merge_os(const BmQsaUserMeta &meta0, bool tok_grp_b1, uint32_t t_my, uint32_t tg_slot, uint32_t tg_cnt,
                   uint32_t R_u, bool u_act0, uint32_t o_acc_l1, uint32_t merge_recv, uint32_t exp_l1, uint32_t out512,
                   uint32_t saved_gate_l1, uint32_t head_stride, uint32_t r_heads,
                   const float lh0[TT_BM_MAX_MTP_K + 1u][6], uint32_t *act_o, float *act_m, float *act_l) {
    constexpr uint32_t kPartB = sizeof(BmQsaPart);
    constexpr uint32_t kTokPartB = 6u * kPartB;
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const uint32_t u_cnt0 = meta0.union_cnt, u_tail0 = meta0.total_tail_toks;
    const uint32_t ngid = R_u * 6u;

    const bool is_tail_h = (!tok_grp_b1) && (u_tail0 > 0u) && (h >= nh - R_u);
    const bool do_send = tok_grp_b1 || (u_act0 && (is_tail_h || h < u_cnt0 * R_u));
    if (do_send) {
        const uint32_t ts = tok_grp_b1 ? t_my : (is_tail_h ? ((nh - 1u) - h) : (h % R_u));
        const uint32_t sl = tok_grp_b1 ? tg_slot : (is_tail_h ? u_cnt0 : (h / R_u));
        const uint32_t o_ut = o_acc_l1 + ts * kTokPartB;
        const uint32_t dst_addr = merge_recv + sl * kPartB;
        post_seq_prime(r_heads);
        for (uint32_t qh = 0u; qh < 6u; ++qh) {
            const uint32_t dst_h = ts * 6u + qh;
            if (dst_h == h)
                continue;
            const uint32_t noc = (g_cfg.is_silicon && (((qh ^ h) & 1u) != 0u)) ? NOC1_BASE : NOC0_BASE;
            const uint32_t sb = (lh0[ts][qh] > 0.0f) ? kPartB : 16u;
            post_sequenced_primed_on(noc, g_cfg.helper_coords[dst_h], dst_addr, o_ut + qh * kPartB, sb,
                                     TT_BM_L1_HANDOFF_ADDR + sl * 16u);
        }
    }
    if (h >= ngid)
        return;

    const uint32_t t = h / 6u, qh = h - t * 6u;
    uint32_t n_act = 0u;
    float m_max = -1e30f;
    if (tok_grp_b1) {
        for (uint32_t ls = 0u; ls < tg_cnt; ++ls) {
            uint32_t p_addr = merge_recv + ls * kPartB;
            if (ls == qh) {
                p_addr = o_acc_l1 + t * kTokPartB + qh * kPartB;
            } else {
                wait_exact(TT_BM_L1_HANDOFF_ADDR + ls * 16u, r_heads);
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
    } else {
        const uint32_t n_sl = u_cnt0 + ((u_tail0 > 0u) ? 1u : 0u);
        for (uint32_t sl = 0u; sl < n_sl; ++sl) {
            if (sl < u_cnt0 && ((meta0.entries[sl] >> (16u + t)) & 1u) == 0u)
                continue;
            const uint32_t wi = (sl < u_cnt0) ? (sl * R_u + t) : ((nh - 1u) - t);
            uint32_t p_addr = merge_recv + sl * kPartB;
            if (wi == h) {
                p_addr = o_acc_l1 + t * kTokPartB + qh * kPartB;
            } else {
                wait_exact(TT_BM_L1_HANDOFF_ADDR + sl * 16u, r_heads);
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
    }
    bm_qsa_finish_head_send_os(act_o, act_m, act_l, n_act, m_max, exp_l1, saved_gate_l1, out512, false, false,
                               head_stride, 0u, t, qh, h, r_heads);
}

// Compute single-read KV union attention for ALL B users x R_u tokens, then merge in R_u parallel waves
// across B*6 merge helpers (1 wave for R_u=1, 4 waves for R_u=4) directly into Root's ERISC1 AG SUB_BUF!
// Batched multi-user / R_u==1 parallel merge (`Os` -> clean split from bm_qsa_attn_and_merge!).
[[gnu::noinline, gnu::optimize("Os")]] static void
bm_qsa_batch_merge_os(uint32_t B, uint32_t R_u, bool row1, bool split_tail_b1, const bool u_active[TT_BM_MAX_BATCH],
                      const uint32_t u_cnt[TT_BM_MAX_BATCH], const uint32_t u_tail_tot[TT_BM_MAX_BATCH],
                      const uint32_t u_tail_own[TT_BM_MAX_BATCH], uint32_t o_acc_l1, uint32_t merge_recv,
                      uint32_t exp_l1, uint32_t out512, uint32_t saved_gate_l1, uint32_t head_g_bytes,
                      uint32_t head_stride, uint32_t r_tok_base, uint32_t r_heads,
                      const float lh[TT_BM_MAX_BATCH][TT_BM_MAX_MTP_K + 1u][6], uint32_t *act_o, float *act_m,
                      float *act_l) {
    constexpr uint32_t kPartB = sizeof(BmQsaPart);
    constexpr uint32_t kTokPartB = 6u * kPartB;
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    auto wi_active_u = [&](uint32_t u, uint32_t wi) -> bool {
        if (u_tail_tot[u] > 0u && (split_tail_b1 ? (wi >= nh - R_u) : (wi == u_tail_own[u])))
            return true;
        return wi < u_cnt[u];
    };
    for (uint32_t t = 0u; t < R_u; ++t) {
        const uint32_t tok_seq = r_tok_base + t;
        post_seq_prime(tok_seq);
        uint32_t infl0 = 0u, infl1 = 0u;
        for (uint32_t u = 0u; u < B; ++u) {
            if (!u_active[u])
                continue;
            const uint32_t o_ut = o_acc_l1 + (u * R_u + t) * kTokPartB;
            for (uint32_t qh = 0u; qh < 6u; ++qh) {
                const uint32_t gid = u * 6u + qh;
                const uint32_t dst_h = (gid < nh) ? gid : (gid % nh);
                if (dst_h == h)
                    continue;
                const uint32_t lslot = (gid < nh) ? 0u : (gid / nh);
                const uint32_t dst_addr = merge_recv + (lslot * nh + h) * kPartB;
                const bool use_n1 = g_cfg.is_silicon && (((qh ^ h) & 1u) != 0u);
                const uint32_t noc = use_n1 ? NOC1_BASE : NOC0_BASE;
                uint32_t &infl = use_n1 ? infl1 : infl0;
                if (infl == 8u) {
                    noc_wait_wr_sent(noc, 0u);
                    infl = 0u;
                }
                const uint32_t sb = (lh[u][t][qh] > 0.0f) ? kPartB : 16u;
                post_sequenced_primed_on(noc, g_cfg.helper_coords[dst_h], dst_addr, o_ut + qh * kPartB, sb,
                                         TT_BM_L1_HANDOFF_ADDR + (lslot * nh + h) * 16u);
                ++infl;
            }
        }
        for (uint32_t gid = h; gid < B * 6u; gid += nh) {
            const uint32_t u = gid / 6u, qh = gid - u * 6u, lslot = (gid < nh) ? 0u : (gid / nh);
            const uint32_t r = u * R_u + t;
            uint32_t n_act = 0u;
            float m_max = -1e30f;
            const uint32_t base_l = merge_recv + lslot * nh * kPartB;
            for (uint32_t wi = 0u; wi < nh; ++wi) {
                if (!wi_active_u(u, wi))
                    continue;
                uint32_t p_addr = base_l + wi * kPartB;
                if (wi == h) {
                    p_addr = o_acc_l1 + (u * R_u + t) * kTokPartB + qh * kPartB;
                } else {
                    wait_exact(TT_BM_L1_HANDOFF_ADDR + (lslot * nh + wi) * 16u, tok_seq);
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
            const bool is_last_t = (t + 1u == R_u);
            bm_qsa_finish_head_send_os(act_o, act_m, act_l, n_act, m_max, exp_l1,
                                       saved_gate_l1 + (lslot * R_u + t) * 512u, out512, true, row1, head_stride,
                                       head_g_bytes, r, qh, gid, is_last_t ? r_heads : tok_seq);
        }
        if (t + 1u < R_u) {
            wait_round(tok_seq);
        }
    }
}

// Shared 6-head QSA O-acc pack / unpack / tail helpers (`Os` -> deduplicates qsa_attn.h & qsa_par.h!).
[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_unpack_o_6h_os(uint32_t o_tok) {
    constexpr uint32_t kPartB = sizeof(BmQsaPart);
    for (uint32_t qh = 0u; qh < 6u; ++qh) {
        sfpu_unpack_f32(o_tok + qh * kPartB + 16u, 4u, 96u + qh * 16u);
        wait_tensix(WAIT_UNPACK0);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_pack_o_6h_os(uint32_t o_tok) {
    constexpr uint32_t kPartB = sizeof(BmQsaPart);
    for (uint32_t qh = 0u; qh < 5u; ++qh)
        sfpu_pack_blocks_async(96u + qh * 16u, 4u, o_tok + qh * kPartB + 16u);
    sfpu_pack_blocks(96u + 5u * 16u, 4u, o_tok + 5u * kPartB + 16u);
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_run_tail_6h_os(uint32_t tail_kv_u, uint32_t ts, uint32_t tlen,
                                                                         uint32_t red_l1, float mh[6], float lh[6]) {
    for (uint32_t off = 0u; off < tlen; off += 4u) {
        const uint32_t nt = (tlen - off < 4u) ? (tlen - off) : 4u;
        bm_qsa_sfpu_blk_6h(tail_kv_u + (ts + off) * 1024u, tail_kv_u + 8192u + (ts + off) * 1024u, red_l1, nt, false,
                           mh, lh);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void
bm_qsa_attn_and_merge(const BmLayerDesc &ld, const BmCmd &cmd, bool use_bfp4, uint32_t r_tok_base, uint32_t r_heads,
                      uint32_t head_g_bytes, uint32_t head_stride, uint32_t out_tasks, uint32_t out_half_bytes,
                      uint32_t saved_gate_l1, bool par_tail_unicast = false, uint32_t r_pkt = 0u) {
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const uint32_t B = cmd.batch_size, R_u = cmd.rows_per_u, rows = cmd.rows;
    const bool row1 = (rows == 1u);
    const uint32_t blk_bytes = use_bfp4 ? TT_Q38_KV_BFP4_BLK_BYTES : TT_Q38_KV_BFP8_BLK_BYTES;
    const uint32_t half_bytes = use_bfp4 ? TT_Q38_KV_BFP4_HALF_BYTES : TT_Q38_KV_BFP8_HALF_BYTES;

    // L1 scratch layout (100% disjoint from L1 GDN_STATE @ 0x12A000 when B==1, and 0 raw_batch/merge_recv overlap!):
    //   o_acc holds BmQsaPart directly (`6 * 1040 = 6240 B/tok`) -> ZERO copy & ZERO noc_wait_wr_sent during send!
    //   SCRATCH: B==1 -> o_acc [0..0x79E0), merge_recv [0x8000..0x24800), saved_gate [0x25000..0x27800) (< 0x2C000)
    //            B>1  -> o_acc [0..0x30C00), merge_recv [0x31000..0x4EC00), saved_gate [0x54000..0x5A000)
    constexpr uint32_t kPartB = sizeof(BmQsaPart); // 1040 B
    constexpr uint32_t kTokPartB = 6u * kPartB;    // 6240 B
    const uint32_t o_acc_l1 = TT_BM_L1_SCRATCH_ADDR;
    const uint32_t merge_recv = TT_BM_L1_SCRATCH_ADDR + ((B == 1u) ? 0x08000u : 0x31000u);
    const uint32_t raw_batch = TT_BM_L1_W_STAGE_ADDR;               // 32 x 2176 B = 69.6 KB (< 0x11000)
    const uint32_t red_l1 = TT_BM_L1_W_STAGE_ADDR + 0x11000u;       // 2 KB
    const uint32_t kv_f32 = TT_BM_L1_W_STAGE_ADDR + 0x12000u;       // 8 KB
    const uint32_t exp_l1 = TT_BM_L1_W_STAGE_ADDR + 0x16000u;       // 256 B
    const uint32_t out512 = TT_BM_L1_W_STAGE_ADDR + 0x16400u;       // 512 B
    auto *my_blks = (uint16_t *)(TT_BM_L1_W_STAGE_ADDR + 0x17000u); // up to 1024 blocks/helper (2 KB)
    auto *my_mask = (uint8_t *)(TT_BM_L1_W_STAGE_ADDR + 0x17800u);  // 1 KB (ends at 0x17C00 <= 0x20000!)

    float mh[TT_BM_MAX_BATCH][TT_BM_MAX_MTP_K + 1u][6];
    float lh[TT_BM_MAX_BATCH][TT_BM_MAX_MTP_K + 1u][6];
    bool u_active[TT_BM_MAX_BATCH]{};
    bool replays_recorded = false;

    const bool split_tail_b1 = (B == 1u && R_u > 1u && !par_tail_unicast && nh >= 32u);
    const auto &meta0 = *(const BmQsaUserMeta *)(TT_BM_L1_SUB_BUF_ADDR + kQsaSubMetaOff);
    // Short B==1 MTP (u_cnt <= 20): 1 (blk, t) per helper; Long B==1 MTP (u_cnt > 20, nh >= 112): token-grouped!
    const bool tok_par_b1 = split_tail_b1 && (nh >= 112u) && (meta0.union_cnt <= 20u);
    const bool tok_grp_b1 = split_tail_b1 && (nh >= 112u) && !tok_par_b1;
    uint32_t tg_t_my = 0u, tg_slot = 0u, tg_cnt = 0u;
    if (tok_grp_b1) {
        const uint32_t base_m = R_u * 6u;
        const uint32_t extra = nh - base_m, eq = extra / R_u, er = extra % R_u;
        if (h < base_m) {
            tg_t_my = h / 6u;
            tg_slot = h - tg_t_my * 6u;
        } else {
            const uint32_t eh = h - base_m, big_end = er * (eq + 1u);
            if (eh < big_end) {
                tg_t_my = eh / (eq + 1u);
                tg_slot = 6u + (eh - tg_t_my * (eq + 1u));
            } else {
                const uint32_t rem_eh = eh - big_end;
                tg_t_my = er + rem_eh / eq;
                tg_slot = 6u + (rem_eh - (tg_t_my - er) * eq);
            }
        }
        tg_cnt = 6u + eq + ((tg_t_my < er) ? 1u : 0u);
    }
    // 1. Attention pass over ALL B users!
    for (uint32_t u = 0u; u < B; ++u) {
        for (uint32_t t = 0u; t < R_u; ++t) {
            for (uint32_t qh = 0u; qh < 6u; ++qh) {
                mh[u][t][qh] = -1e30f;
                lh[u][t][qh] = 0.0f;
            }
        }
        const auto &meta = *(const BmQsaUserMeta *)(TT_BM_L1_SUB_BUF_ADDR + kQsaSubMetaOff + u * sizeof(BmQsaUserMeta));
        const uint32_t tail_owner = (nh - 1u) - (u % nh);
        uint32_t n_my = 0u;
        if (tok_grp_b1 || (B == 1u && R_u == 1u && meta.ch_cnt[7] == 0xFFFFu)) {
            const uint32_t t_sel = tok_grp_b1 ? tg_t_my : 0u;
            const uint32_t sl_sel = tok_grp_b1 ? tg_slot : h;
            const uint32_t st_sel = tok_grp_b1 ? tg_cnt : nh;
            const uint8_t tbit = uint8_t(1u << t_sel);
            if (meta.ch_cnt[7] == 0xFFFFu) {
                // Direct per-token u16 lists: O(23/5) zero-union collect + 8-channel DRAM start rotation!
                const auto *tblks = (const uint16_t *)meta.entries + t_sel * 512u;
                const uint32_t t_cnt = meta.ch_cnt[t_sel];
                uint16_t tmp_b[64];
                uint32_t cnt = 0u;
                for (uint32_t i = sl_sel; i < t_cnt && cnt < 64u; i += st_sel)
                    tmp_b[cnt++] = tblks[i];
                const uint32_t rot = (cnt > 0u) ? (((h & 7u) * cnt) >> 3) : 0u;
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const uint32_t src_k = (k + rot < cnt) ? (k + rot) : (k + rot - cnt);
                    my_blks[k] = tmp_b[src_k];
                    my_mask[k] = tbit;
                }
                n_my = cnt;
            } else {
                uint32_t seen = 0u;
                for (uint32_t i = 0u; i < meta.union_cnt; ++i) {
                    const uint32_t e = meta.entries[i];
                    if (uint8_t((e >> 16) & 0xFFu) & tbit) {
                        if (seen == tg_slot && n_my < 1024u) {
                            my_blks[n_my] = uint16_t(e & 0xFFFFu);
                            my_mask[n_my] = tbit;
                            ++n_my;
                        }
                        if (++seen == tg_cnt)
                            seen = 0u;
                    }
                }
            }
        } else if (tok_par_b1) {
            const uint32_t b_idx = h / R_u, t_own = h - b_idx * R_u;
            if (b_idx < meta.union_cnt) {
                const uint32_t e = meta.entries[b_idx];
                const uint8_t tbit = uint8_t(1u << t_own);
                if (uint8_t((e >> 16) & 0xFFu) & tbit) {
                    my_blks[0] = uint16_t(e & 0xFFFFu);
                    my_mask[0] = tbit;
                    n_my = 1u;
                }
            }
        } else {
            n_my = bm_qsa_collect_my_blks(meta, h, nh, my_blks, my_mask);
        }
        const bool do_tail = (meta.total_tail_toks > 0u) &&
                             (tok_grp_b1 ? (tg_slot + 1u == tg_cnt) : (split_tail_b1 ? (h >= nh - R_u) : (h == tail_owner)));
        u_active[u] = (n_my > 0u || do_tail);
        if (!u_active[u]) {
            if (tok_grp_b1) {
                const uint32_t o_tok = o_acc_l1 + tg_t_my * kTokPartB;
                for (uint32_t qh = 0u; qh < 6u; ++qh) {
                    auto *p = (BmQsaPart *)(o_tok + qh * kPartB);
                    p->m = -1e30f;
                    p->l = 0.0f;
                }
            }
            continue;
        }
        if (!replays_recorded) {
            qsa_record_attn_replays();
            replays_recorded = true;
        }

        const uint32_t uslot = cmd.user_slot[u];
        const uint32_t q_user_l1 = TT_BM_L1_SUB_BUF_ADDR + kQsaSubQOff + (u * R_u) * 6144u;
        const uint32_t o_user_l1 = o_acc_l1 + (u * R_u) * kTokPartB;
        const uint32_t tail_kv_u = TT_BM_L1_SUB_BUF_ADDR + kQsaSubTailKvOff + u * 16384u;

        // Keep bulk DRAM KV reads strictly on NOC0 (Blackhole NoC1 bulk-read/write deadlock hazard!).
        constexpr uint32_t kv_rd_noc = NOC0_BASE;
        bool tail_fused = false;
        for (uint32_t b0 = 0u; b0 < n_my; b0 += 32u) {
            const uint32_t nb = (n_my - b0 < 32u) ? (n_my - b0) : 32u;
            const uint32_t dram_u = ld.state_addr + uslot * ld.state_slot_stride;
            // Dual-NoC 2-ID ping-pong KV DRAM prefetch: fetch chunk 0 (<=8 blks) on ID 0 + chunk 1 (<=8) on ID 1!
            const uint32_t pre = tok_grp_b1 ? ((nb < 8u) ? nb : 8u) : ((nb < 4u) ? nb : 4u);
            const uint32_t step_c = 8u;
            uint32_t rd_done = 0u, rd_sent = 0u, infl_end = 0u, infl_id = 1u;
            auto issue_blk_chunk = [&](uint32_t lim, uint32_t id) {
                for (; rd_sent < lim; ++rd_sent) {
                    const uint32_t blk = my_blks[b0 + rd_sent];
                    noc_read_async_on(kv_rd_noc, g_cfg.dram_coord[blk & 7u], dram_u + (blk >> 3) * blk_bytes,
                                      raw_batch + rd_sent * blk_bytes, blk_bytes, id);
                }
            };
            issue_blk_chunk(pre, 0u);
            if (rd_sent < nb) {
                const uint32_t lim1 = (rd_sent + step_c < nb) ? (rd_sent + step_c) : nb;
                issue_blk_chunk(lim1, 1u);
                infl_end = rd_sent;
                infl_id = 1u;
            }
            noc_wait_id(kv_rd_noc, 0u);
            FENCE();
            rd_done = pre;

            for (uint32_t t = 0u; t < R_u; ++t) {
                const uint8_t tbit = uint8_t(1u << t);
                uint8_t t_idx[32];
                uint32_t nt_j = 0u;
                for (uint32_t j = 0u; j < nb; ++j) {
                    if (my_mask[b0 + j] & tbit)
                        t_idx[nt_j++] = uint8_t(j);
                }
                if (nt_j == 0u)
                    continue;
                const uint32_t o_tok = o_user_l1 + t * kTokPartB;
                sfpu_setup_f32(false);
                sfpu_unpack_f32(q_user_l1 + t * 6144u, 24u, 0u);
                wait_tensix(WAIT_UNPACK0);
                if (lh[u][t][0] > 0.0f)
                    bm_qsa_unpack_o_6h_os(o_tok);
                if (!use_bfp4)
                    qsa_setup_bfp8_unpack();
                auto wait_ready = [&](uint32_t j_need) {
                    while (j_need >= rd_done) {
                        noc_wait_id(kv_rd_noc, infl_id);
                        FENCE();
                        rd_done = infl_end;
                        if (rd_sent < nb) {
                            infl_id ^= 1u;
                            const uint32_t nlim = (rd_sent + step_c < nb) ? (rd_sent + step_c) : nb;
                            issue_blk_chunk(nlim, infl_id);
                            infl_end = rd_sent;
                        }
                    }
                };
                for (uint32_t k = 0u; k < nt_j;) {
                    if (use_bfp4) {
                        const uint32_t j0 = t_idx[k++];
                        wait_ready(j0);
                        const uint32_t cur0 = raw_batch + j0 * blk_bytes;
                        bm_qsa_unpack_bfp4_pair(cur0, half_bytes, kv_f32);
                        FENCE_L1(); // tt-strata Q-L U1-1: the unpacker reads what the core just dequantized.
                        bm_qsa_sfpu_blk_6h(kv_f32, kv_f32 + 4096u, red_l1, 4u, false, mh[u][t], lh[u][t]);
                    } else {
                        const uint32_t chunk = (nt_j - k < 8u) ? (nt_j - k) : 8u;
                        wait_ready(t_idx[k + chunk - 1u]);
                        uint32_t k_ptrs[8], v_ptrs[8];
                        for (uint32_t bi = 0u; bi < chunk; ++bi) {
                            const uint32_t cur = raw_batch + uint32_t(t_idx[k + bi]) * blk_bytes;
                            k_ptrs[bi] = cur;
                            v_ptrs[bi] = cur + half_bytes;
                        }
                        bm_qsa_sfpu_blks_6h(k_ptrs, v_ptrs, chunk, red_l1, 4u, true, mh[u][t], lh[u][t]);
                        k += chunk;
                    }
                }
                if (do_tail && tok_grp_b1 && b0 + nb == n_my && t == tg_t_my && !par_tail_unicast) {
                    const uint32_t tlen = meta.tail_len[t];
                    if (tlen > 0u) {
                        if (!use_bfp4) {
                            wait_tensix(WAIT_SFPU);
                            sfpu_setup_f32(false);
                        }
                        bm_qsa_run_tail_6h_os(tail_kv_u, meta.tail_start[t], tlen, red_l1, mh[u][t], lh[u][t]);
                    }
                    tail_fused = true;
                }
                bm_qsa_pack_o_6h_os(o_tok);
            }
            if (rd_done < rd_sent) {
                noc_wait_id(kv_rd_noc, infl_id);
                FENCE();
            }
        }
        if (do_tail && !tail_fused) {
            if (!replays_recorded) {
                qsa_record_attn_replays();
                replays_recorded = true;
            }
            if (par_tail_unicast) {
                wait_exact(TT_BM_L1_HANDOFF_ADDR + kQsaTailHandoffSlot * 16u, r_pkt);
            }
            const uint32_t t_lo = tok_grp_b1 ? tg_t_my : (split_tail_b1 ? ((nh - 1u) - h) : 0u);
            const uint32_t t_hi = (tok_grp_b1 || split_tail_b1) ? (t_lo + 1u) : R_u;
            for (uint32_t t = t_lo; t < t_hi; ++t) {
                const uint32_t tlen = meta.tail_len[t];
                if (tlen == 0u)
                    continue;
                const uint32_t o_tok = o_user_l1 + t * kTokPartB;
                sfpu_setup_f32(false);
                sfpu_unpack_f32(q_user_l1 + t * 6144u, 24u, 0u);
                wait_tensix(WAIT_UNPACK0);
                if (lh[u][t][0] > 0.0f)
                    bm_qsa_unpack_o_6h_os(o_tok);
                bm_qsa_run_tail_6h_os(tail_kv_u, meta.tail_start[t], tlen, red_l1, mh[u][t], lh[u][t]);
                bm_qsa_pack_o_6h_os(o_tok);
            }
        }
        // Populate (m, l) headers directly inside o_acc_l1 once so all sends are ZERO-COPY!
        for (uint32_t t = 0u; t < R_u; ++t) {
            const uint32_t o_tok = o_user_l1 + t * kTokPartB;
            for (uint32_t qh = 0u; qh < 6u; ++qh) {
                auto *p = (BmQsaPart *)(o_tok + qh * kPartB);
                p->m = mh[u][t][qh];
                p->l = lh[u][t][qh];
            }
        }
    }
    FENCE_L1();

    // Overlap o_proj first half-strip prefetch with merge (AFTER KV reads finish -> zero KV head-of-line stall!).
    if (h < out_tasks) {
        noc_read_async(g_cfg.dram_coord[h & 7u], ld.out_dram_addr + (h >> 3) * out_half_bytes, TT_BM_L1_W_PREFETCH_ADDR,
                       out_half_bytes, ID_PREFETCH);
    }

    // Precompute active contributor counts per user!
    uint32_t u_cnt[TT_BM_MAX_BATCH]{};
    uint32_t u_tail_tot[TT_BM_MAX_BATCH]{};
    uint32_t u_tail_own[TT_BM_MAX_BATCH]{};
    const bool direct_b1_r1 = (B == 1u && R_u == 1u && meta0.ch_cnt[7] == 0xFFFFu);
    for (uint32_t u = 0u; u < B; ++u) {
        const auto &meta = *(const BmQsaUserMeta *)(TT_BM_L1_SUB_BUF_ADDR + kQsaSubMetaOff + u * sizeof(BmQsaUserMeta));
        u_cnt[u] = (direct_b1_r1 && u == 0u) ? meta.ch_cnt[0] : meta.union_cnt;
        u_tail_tot[u] = meta.total_tail_toks;
        u_tail_own[u] = (nh - 1u) - (u % nh);
    }
    uint32_t act_o[TT_BM_MAX_HELPERS];
    float act_m[TT_BM_MAX_HELPERS], act_l[TT_BM_MAX_HELPERS];
    const bool one_wave_b1 = (B == 1u && R_u > 1u && nh >= 112u);
    if (one_wave_b1) {
        bm_qsa_b1_merge_os(meta0, tok_grp_b1, tg_t_my, tg_slot, tg_cnt, R_u, u_active[0], o_acc_l1, merge_recv, exp_l1,
                           out512, saved_gate_l1, head_stride, r_heads, lh[0], act_o, act_m, act_l);
        return;
    }
    bm_qsa_batch_merge_os(B, R_u, row1, split_tail_b1, u_active, u_cnt, u_tail_tot, u_tail_own, o_acc_l1, merge_recv,
                          exp_l1, out512, saved_gate_l1, head_g_bytes, head_stride, r_tok_base, r_heads, lh, act_o,
                          act_m, act_l);
}

} // namespace q38bm
