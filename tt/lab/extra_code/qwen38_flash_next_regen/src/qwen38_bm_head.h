// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Batched Embedding loader & 112-helper 474 GB/s single-read Batched LM Head (R = 1..32)
// with 2-stage parallel row-distributed LDM O(32) top-32 merge, exact ShardedStripMask penalties
// (incl. speculative prefix), and optional full-vocab LSE!
#pragma once

#include "qwen38_bm_head_pen.h"

namespace q38bm {

[[gnu::noinline, gnu::optimize("Os")]] static uint32_t bm_head_read_gram_ondemand(const BmGlobalDesc &gd, uint32_t r,
                                                                                   uint32_t s, uint32_t mask_ch_b) {
    const uint32_t q = s >> 3;
    const uint32_t q_even = q & ~1u;
    const uint32_t tmp = TT_BM_L1_SCRATCH_ADDR + 0x01FC0u;
    noc_read_sync(g_cfg.dram_coord[s & 7u], gd.grammar_mask_dram_addr + r * mask_ch_b + q_even * 2u, tmp, 4u);
    const uint32_t w = *(const volatile uint32_t *)tmp;
    return (q & 1u) ? (w >> 16) : (w & 0xFFFFu);
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_head_load_masks(const BmGlobalDesc &gd, const BmCmd &cmd,
                                                                      uint32_t B, uint32_t rows, bool by_ch, uint32_t h,
                                                                      uint32_t mask_ch_b, bool has_pres, bool has_rep,
                                                                      bool load_gram, uint32_t gen_mask_l1,
                                                                      uint32_t ctx_mask_l1, uint32_t gram_mask_l1) {
    uint32_t infl = 0u;
    auto rd_m = [&](uint32_t c, uint32_t daddr, uint32_t l1) {
        noc_read_async(g_cfg.dram_coord[c], daddr, l1, mask_ch_b, ID_SYNC);
        if (++infl == 8u) {
            noc_wait_id(NOC0_BASE, ID_SYNC);
            infl = 0u;
        }
    };
    const uint32_t c0 = by_ch ? (h & 7u) : 0u;
    const uint32_t c1 = by_ch ? (c0 + 1u) : 8u;
    if (has_pres || has_rep) {
        for (uint32_t u = 0u; u < B; ++u) {
            const uint32_t off = cmd.user_slot[u] * mask_ch_b;
            for (uint32_t c = c0; c < c1; ++c) {
                const uint32_t idx = by_ch ? u : (u * 8u + c);
                if (has_pres) rd_m(c, gd.gen_mask_dram_addr + off, gen_mask_l1 + idx * mask_ch_b);
                if (has_rep) rd_m(c, gd.ctx_mask_dram_addr + off, ctx_mask_l1 + idx * mask_ch_b);
            }
        }
    }
    if (load_gram) {
        for (uint32_t r = 0u; r < rows; ++r) {
            if ((cmd.grammar_row_mask & (1u << r)) == 0u) continue;
            const uint32_t off = r * mask_ch_b;
            for (uint32_t c = c0; c < c1; ++c) {
                const uint32_t idx = by_ch ? r : (r * 8u + c);
                rd_m(c, gd.grammar_mask_dram_addr + off, gram_mask_l1 + idx * mask_ch_b);
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static const float *
bm_head_apply_pen_row(const float *yr, float y_pen[16], const BmGlobalDesc &gd, const BmCmd &cmd, uint32_t r,
                      uint32_t R_u, uint32_t s, uint32_t i, bool by_ch, uint32_t per_ch_u16, bool has_pres,
                      bool has_rep, bool has_gram, bool gram_preload, const uint16_t *gen_m, const uint16_t *ctx_m,
                      const uint16_t *gram_m, bool strip_spec, const BmSpecHit *spec_hits, uint32_t n_spec_hits,
                      uint32_t &out_am) {
    out_am = 0xFFFFu;
    if (has_gram && ((cmd.grammar_row_mask & (1u << r)) != 0u)) {
        if (gram_preload) {
            const uint32_t gidx = by_ch ? (r * per_ch_u16 + (s >> 3)) : ((r * 8u + (s & 7u)) * per_ch_u16 + (s >> 3));
            out_am = uint32_t(gram_m[gidx]);
        } else {
            out_am = bm_head_read_gram_ondemand(gd, r, s, per_ch_u16 * 2u);
        }
        if (out_am == 0u) return nullptr;
    }
    const uint32_t u = (R_u == 1u) ? r : (r / R_u);
    const uint32_t t = (R_u == 1u) ? 0u : (r - u * R_u);
    const uint32_t midx = by_ch ? (u * per_ch_u16 + (s >> 3)) : ((u * 8u + (s & 7u)) * per_ch_u16 + (s >> 3));
    uint32_t gm = has_pres ? uint32_t(gen_m[midx]) : 0u;
    uint32_t cm = has_rep ? uint32_t(ctx_m[midx]) : 0u;
    if (strip_spec) {
        const uint8_t tbit = uint8_t(1u << t);
        for (uint32_t hi = 0u; hi < n_spec_hits; ++hi) {
            if (spec_hits[hi].local_i == i && spec_hits[hi].u == u && (spec_hits[hi].row_mask & tbit)) {
                if (has_pres) gm |= spec_hits[hi].bit;
                if (has_rep) cm |= spec_hits[hi].bit;
            }
        }
    }
    gm &= out_am;
    cm &= out_am;
    if ((gm | cm) == 0u && out_am == 0xFFFFu)
        return yr;
    for (uint32_t l = 0u; l < 16u; ++l)
        y_pen[l] = yr[l];
    while (cm != 0u) {
        const uint32_t l = uint32_t(__builtin_ctz(cm));
        cm &= cm - 1u;
        const float v = y_pen[l];
        y_pen[l] = (v > 0.0f) ? (v * cmd.inv_repetition_penalty) : (v * cmd.repetition_penalty);
    }
    while (gm != 0u) {
        const uint32_t l = uint32_t(__builtin_ctz(gm));
        gm &= gm - 1u;
        y_pen[l] -= cmd.presence_penalty;
    }
    uint32_t dm = (~out_am) & 0xFFFFu;
    while (dm != 0u) {
        const uint32_t l = uint32_t(__builtin_ctz(dm));
        dm &= dm - 1u;
        y_pen[l] = -1e30f;
    }
    return y_pen;
}

[[gnu::noinline, gnu::optimize("Os")]] static void
bm_head_scan_top1_gram(const float *yr, uint32_t am, uint32_t tok0, int32_t &bk, int32_t &bt, float &bv) {
    while (am != 0u) {
        const uint32_t l = uint32_t(__builtin_ctz(am));
        am &= am - 1u;
        const float v = yr[l];
        const int32_t vk = bm_head_sort_key(v);
        const int32_t tk = int32_t(tok0 + l);
        if (vk > bk || (vk == bk && tk < bt)) {
            bk = vk;
            bt = tk;
            bv = v;
        }
    }
}

[[gnu::noinline]] static void bm_head_s1_fold_o2(const BmRowPkt &pkt, float hv[32], int32_t ht[32], float &vc,
                                                 int32_t &tc) {
    for (uint32_t hf = 0u; hf < 2u; ++hf) {
        const float *pv = pkt.val + hf * 16u;
        if (!(bm_row16_max_f32(pv) >= vc))
            continue;
        const int32_t *pt = pkt.tok + hf * 16u;
        for (uint32_t k = 0u; k < 16u; ++k) {
            const float v = pv[k];
            if (__builtin_expect(v >= vc, 0)) {
                const int32_t tk = pt[k];
                if (v > vc || tk < tc) {
                    bm_heap_sift_down_soa(hv, ht, 0u, v, tk);
                    vc = hv[0];
                    tc = ht[0];
                }
            }
        }
    }
}

// 2-stage parallel row-distributed LDM O(32) merge across 112 helpers -> Root's SUB_BUF[chip_idx]!
// Stage 1: 14 helpers/ch send row r (272 B) to owner `(r % 14)*8 + ch` (<=3 rows/core!).
// Stage 2: 8 channel owners send merged row r (272 B) to Final Row Leader `h = r` (1 row/core!) -> Root SUB_BUF!
[[gnu::noinline, gnu::optimize("Os")]] static void bm_head_par_merge_top32(uint32_t w32_l1, uint32_t rows,
                                                                           uint32_t pkt_bytes, bool need_lse,
                                                                           float inv_t, uint32_t r_s1, uint32_t r_s2,
                                                                           uint32_t r_top) {
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const uint32_t ch = h & 7u, sub = h >> 3, sub_cnt = nh >> 3;
    const uint32_t s1_rx = TT_BM_L1_SCRATCH_ADDR + 0x15200u;  // 3 * 14 * 272 B = 11.4 KB (< 0x118000!)
    const uint32_t s1_out = TT_BM_L1_SCRATCH_ADDR + 0x18200u; // 3 * 272 B = 816 B
    const uint32_t s2_tx = TT_BM_L1_SCRATCH_ADDR + 0x19000u;  // 272 B
    const uint32_t s2_rx = TT_BM_L1_SCRATCH_ADDR + 0x1B000u;  // 8 * 272 B = 2.1 KB (ends < 0x120000!)
    const auto *w32 = (const BmRowTop32 *)w32_l1;
    const auto *wlse = (const BmRowLse *)(w32_l1 + rows * sizeof(BmRowTop32));

    // Stage 1 scatter: pack row r (+ lse if needed) and send to `(r % sub_cnt) * 8 + ch`!
    post_seq_prime(r_s1);
    uint32_t infl0 = 0u, infl1 = 0u;
    const uint32_t send_b = need_lse ? sizeof(BmRowPkt) : sizeof(BmRowTop32);
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t osub = r % sub_cnt;
        if (osub == sub)
            continue;
        const uint32_t slot = r / sub_cnt;
        const uint32_t dst_h = osub * 8u + ch;
        const uint32_t dst_a = s1_rx + (slot * sub_cnt + sub) * sizeof(BmRowPkt);
        const bool use_n1 = g_cfg.is_silicon && ((r & 1u) != 0u);
        const uint32_t noc = use_n1 ? NOC1_BASE : NOC0_BASE;
        uint32_t &infl = use_n1 ? infl1 : infl0;
        const uint32_t max_infl = need_lse ? 4u : 8u;
        if (infl == max_infl) {
            noc_wait_id(noc, 0u);
            noc_wait_id(noc, ID_SEQ);
            infl = 0u;
        }
        if (need_lse) {
            noc_write_async_on(noc, g_cfg.helper_coords[dst_h], dst_a, w32_l1 + r * sizeof(BmRowTop32),
                               sizeof(BmRowTop32), 0u);
            post_sequenced_primed_on(noc, g_cfg.helper_coords[dst_h], dst_a + sizeof(BmRowTop32),
                                     w32_l1 + rows * sizeof(BmRowTop32) + r * sizeof(BmRowLse), sizeof(BmRowLse),
                                     TT_BM_L1_HANDOFF_ADDR + (slot * sub_cnt + sub) * 16u);
        } else {
            post_sequenced_primed_on(noc, g_cfg.helper_coords[dst_h], dst_a, w32_l1 + r * sizeof(BmRowTop32), send_b,
                                     TT_BM_L1_HANDOFF_ADDR + (slot * sub_cnt + sub) * 16u);
        }
        ++infl;
    }
    noc_wait_id(NOC0_BASE, 0u);
    noc_wait_id(NOC0_BASE, ID_SEQ);
    if (g_cfg.is_silicon) {
        noc_wait_id(NOC1_BASE, 0u);
        noc_wait_id(NOC1_BASE, ID_SEQ);
    }

    // Stage 1 merge for owned rows `r = sub, sub + sub_cnt, ...` in 1-cycle LDM using native min-heap (ZERO pre-sort!),
    // then sort ONLY the 2..3 owned rows ONCE before sending to Final Row Leader `h = r`!
    for (uint32_t r = sub, slot = 0u; r < rows; r += sub_cnt, ++slot) {
        float hv[32];
        int32_t ht[32];
        for (uint32_t k = 0u; k < 32u; ++k) {
            hv[k] = w32[r].val[k];
            ht[k] = w32[r].tok[k];
        }
        float vc = hv[0];
        int32_t tc = ht[0];
        float lm = need_lse ? wlse[r].m : -1e30f;
        float ls = need_lse ? wlse[r].s : 0.0f;
        for (uint32_t s = 0u; s < sub_cnt; ++s) {
            if (s == sub)
                continue;
            wait_exact(TT_BM_L1_HANDOFF_ADDR + (slot * sub_cnt + s) * 16u, r_s1);
            const auto &pkt = *(const BmRowPkt *)(s1_rx + (slot * sub_cnt + s) * sizeof(BmRowPkt));
            bm_head_s1_fold_o2(pkt, hv, ht, vc, tc);
            if (need_lse)
                bm_lse_merge(lm, ls, pkt.lse_m, pkt.lse_s, inv_t);
        }
        const uint32_t out_a = s1_out + slot * sizeof(BmRowPkt);
        auto &op = *(BmRowPkt *)out_a;
        bm_heap_to_row32_soa(hv, ht, *(BmRowTop32 *)&op);
        op.lse_m = lm;
        op.lse_s = ls;
        FENCE_L1();
        if (r != h) {
            const uint32_t noc = (g_cfg.is_silicon && (ch & 1u)) ? NOC1_BASE : NOC0_BASE;
            post_sequenced_on(noc, g_cfg.helper_coords[r], s2_rx + ch * sizeof(BmRowPkt), out_a, send_b,
                              TT_BM_L1_HANDOFF_ADDR + (48u + ch) * 16u, r_s2);
        }
    }

    // Stage 2: Final Row Leader `h = r` (`0..rows-1`) merges 8 channels in LDM -> writes directly to Root SUB_BUF!
    if (h < rows) {
        const uint32_t r = h;
        const uint32_t self_slot = r / sub_cnt;
        const bool self_owned = ((r % sub_cnt) == sub);
        float lv[32];
        int32_t lt[32];
        float lm = -1e30f, ls = 0.0f;
        for (uint32_t k = 0u; k < 32u; ++k) {
            lv[k] = -1e30f;
            lt[k] = 0x7FFFFFFF;
        }
        for (uint32_t c = 0u; c < 8u; ++c) {
            uint32_t pa = s2_rx + c * sizeof(BmRowPkt);
            if (self_owned && c == ch) {
                pa = s1_out + self_slot * sizeof(BmRowPkt);
            } else {
                wait_exact(TT_BM_L1_HANDOFF_ADDR + (48u + c) * 16u, r_s2);
            }
            const auto &pkt = *(const BmRowPkt *)pa;
            bm_merge_row32_ldm(lv, lt, *(const BmRowTop32 *)&pkt);
            if (need_lse)
                bm_lse_merge(lm, ls, pkt.lse_m, pkt.lse_s, inv_t);
        }
        auto &tx = *(BmRowPkt *)s2_tx;
        for (uint32_t k = 0u; k < 32u; ++k) {
            tx.val[k] = lv[k];
            tx.tok[k] = lt[k];
        }
        tx.lse_m = lm;
        tx.lse_s = ls;
        FENCE_L1();
        const uint32_t root_base = TT_BM_L1_SUB_BUF_ADDR + g_cfg.chip_idx * pkt_bytes;
        const uint32_t noc = (g_cfg.is_silicon && (r & 1u)) ? NOC1_BASE : NOC0_BASE;
        if (need_lse) {
            noc_write_async_on(noc, g_cfg.root_noc0, root_base + r * sizeof(BmRowTop32), s2_tx, sizeof(BmRowTop32), 0u);
            post_sequenced_on(noc, g_cfg.root_noc0, root_base + rows * sizeof(BmRowTop32) + r * sizeof(BmRowLse),
                              s2_tx + sizeof(BmRowTop32), sizeof(BmRowLse), TT_BM_L1_ROUND_SEQ_ADDR + r * 16u, r_top);
        } else {
            post_sequenced_on(noc, g_cfg.root_noc0, root_base + r * sizeof(BmRowTop32), s2_tx, sizeof(BmRowTop32),
                              TT_BM_L1_ROUND_SEQ_ADDR + r * 16u, r_top);
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void
bm_load_embed_fallback(const BmGlobalDesc &gd, const int32_t *token_ids, uint32_t rows, bool host_embed) {
    const bool row1 = (rows == 1u);
    const uint32_t ng = row1 ? 1u : ((rows + 7u) >> 3);
    const uint32_t xb = row1 ? (TT_Q38_DIM * 2u) : (ng * TT_BM_X_GROUP_STRIDE);
    ++g_round;
    if (g_cfg.core_idx == 0u) {
        if (!host_embed && gd.embed_dram_addr != 0u) {
            if (row1) {
                const uint32_t tok = uint32_t(token_ids[0]);
                noc_read_sync(g_cfg.dram_coord[tok & 7u], gd.embed_dram_addr + (tok >> 3) * (TT_Q38_DIM * 2u),
                              TT_BM_L1_X_ACT_ADDR, TT_Q38_DIM * 2u);
            } else {
                auto *dst = (uint32_t *)TT_BM_L1_X_ACT_ADDR;
                for (uint32_t w = 0u; w < xb / 4u; ++w)
                    dst[w] = 0u;
                const uint32_t row_tmp0 = TT_BM_L1_SUB_BUF_ADDR;
                const uint32_t row_tmp1 = TT_BM_L1_SUB_BUF_ADDR + 5120u;
                const uint32_t tok0 = uint32_t(token_ids[0]);
                noc_read_async(g_cfg.dram_coord[tok0 & 7u], gd.embed_dram_addr + (tok0 >> 3) * (TT_Q38_DIM * 2u),
                               row_tmp0, TT_Q38_DIM * 2u, 0u);
                for (uint32_t r = 0u; r < rows; ++r) {
                    const uint32_t cur = r & 1u;
                    const uint32_t row_tmp = cur ? row_tmp1 : row_tmp0;
                    if (r + 1u < rows) {
                        const uint32_t tokn = uint32_t(token_ids[r + 1u]);
                        noc_read_async(g_cfg.dram_coord[tokn & 7u],
                                       gd.embed_dram_addr + (tokn >> 3) * (TT_Q38_DIM * 2u), cur ? row_tmp0 : row_tmp1,
                                       TT_Q38_DIM * 2u, cur ^ 1u);
                    }
                    noc_wait_id(NOC0_BASE, cur);
                    FENCE();
                    const uint32_t g = r >> 3, lr = r & 7u;
                    const auto *sp = (const uint32_t *)row_tmp;
                    for (uint32_t st = 0u; st < 160u; ++st) {
                        auto *dp = (uint32_t *)(TT_BM_L1_X_ACT_ADDR + g * TT_BM_X_GROUP_STRIDE + (st * 8u + lr) * 32u);
                        for (uint32_t w = 0u; w < 8u; ++w)
                            dp[w] = sp[st * 8u + w];
                    }
                }
                FENCE_L1();
            }
        }
        mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, xb);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
    gr_init_hres_from_xact(rows, gd.ttsim_hres_addr);
}

// Fast 64-core parallel direct-DRAM embedding load into gr64 owners' H_res (ZERO 160 KB mcast or Root transpose!).
[[gnu::noinline, gnu::optimize("Os")]] static void
bm_load_embed_to_hres(const BmGlobalDesc &gd, const int32_t *token_ids, uint32_t rows, bool host_embed) {
    if (!gr32_enabled() || host_embed || gd.embed_dram_addr == 0u) {
        bm_load_embed_fallback(gd, token_ids, rows, host_embed);
        return;
    }
    if (!gr32_is_owner())
        return;
    const bool row1 = (rows == 1u);
    const uint32_t ng = row1 ? 1u : ((rows + 7u) >> 3);
    uint32_t s = 0u, q = 0u;
    gr32_my_sq(s, q);
    const uint32_t h_base = gr32_hres_addr(q);
    const uint32_t emb_buf = gr32_norm_addr(q); // >= 2560 B on ALL 64 owners (<= 8 rows x 320 B!)
    if (row1) {
        const uint32_t tok = uint32_t(token_ids[0]);
        noc_read_sync(g_cfg.dram_coord[tok & 7u], gd.embed_dram_addr + (tok >> 3) * (TT_Q38_DIM * 2u) + q * 320u,
                      emb_buf, 320u);
        const auto *sp = (const uint32_t *)emb_buf;
        auto *dp = (uint32_t *)h_base;
        for (uint32_t i = 0u; i < 80u; ++i) {
            const uint32_t w = sp[i];
            dp[i * 2u] = w << 16;
            dp[i * 2u + 1u] = w & 0xFFFF0000u;
        }
    } else {
        for (uint32_t g = 0u; g < ng; ++g) {
            const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
            for (uint32_t lr = 0u; lr < ar; ++lr) {
                const uint32_t tok = uint32_t(token_ids[g * 8u + lr]);
                noc_read_async(g_cfg.dram_coord[tok & 7u],
                               gd.embed_dram_addr + (tok >> 3) * (TT_Q38_DIM * 2u) + q * 320u, emb_buf + lr * 320u,
                               320u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            FENCE();
            auto *hd = (uint32_t *)(h_base + g * 5120u);
            for (uint32_t st = 0u; st < 10u; ++st) {
                for (uint32_t lr = 0u; lr < ar; ++lr) {
                    const auto *sp = (const uint32_t *)(emb_buf + lr * 320u + st * 32u);
                    auto *dp = hd + (st * 8u + lr) * 16u;
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        const uint32_t v = sp[w];
                        dp[w * 2u] = v << 16;
                        dp[w * 2u + 1u] = v & 0xFFFF0000u;
                    }
                }
                for (uint32_t lr = ar; lr < 8u; ++lr) {
                    auto *dp = hd + (st * 8u + lr) * 16u;
                    for (uint32_t l = 0u; l < 16u; ++l)
                        dp[l] = 0u;
                }
            }
        }
    }
}

static inline void lm_head_prefetch_first(const BmGlobalDesc &gd) {
    if (!g_cfg.is_lead && g_cfg.helper_idx < gd.lm_head_strips) {
        constexpr uint32_t kSb = TT_Q38_DIM * 17u;
        const uint32_t h = g_cfg.helper_idx;
        noc_read_async(g_cfg.dram_coord[h & 7u], gd.lm_head_addr + (h >> 3) * kSb, TT_BM_L1_W_PREFETCH_ADDR, kSb,
                       ID_PREFETCH);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void
bm_head_merge_chips_row_os(uint32_t r, uint32_t rows, uint32_t pkt_bytes, bool need_lse, float inv_t, BmRowTop32 &dst,
                           float &out_lm, float &out_ls) {
    float lv[32];
    int32_t lt[32];
    const auto &c0 = ((const BmRowTop32 *)TT_BM_L1_SUB_BUF_ADDR)[r];
    for (uint32_t k = 0u; k < 32u; ++k) {
        lv[k] = c0.val[k];
        lt[k] = c0.tok[k];
    }
    float lm = need_lse ? ((const BmRowLse *)(TT_BM_L1_SUB_BUF_ADDR + rows * 256u))[r].m : -1e30f;
    float ls = need_lse ? ((const BmRowLse *)(TT_BM_L1_SUB_BUF_ADDR + rows * 256u))[r].s : 0.0f;
    for (uint32_t c = 1u; c < g_cfg.num_chips; ++c) {
        const uint32_t sc = TT_BM_L1_SUB_BUF_ADDR + c * pkt_bytes;
        bm_merge_row32_ldm(lv, lt, ((const BmRowTop32 *)sc)[r]);
        if (need_lse) {
            const auto &sl = ((const BmRowLse *)(sc + rows * 256u))[r];
            bm_lse_merge(lm, ls, sl.m, sl.s, inv_t);
        }
    }
    for (uint32_t k = 0u; k < 32u; ++k) {
        dst.val[k] = lv[k];
        dst.tok[k] = lt[k];
    }
    out_lm = lm;
    out_ls = ls;
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_lm_head_step(const BmGlobalDesc &gd, const BmCmd &cmd,
                                                                    uint32_t rows, bool prefetched, bool need_top32,
                                                                    volatile BmStatus &st,
                                                                    bool use_draft_hybrid = false,
                                                                    bool bcast_top1 = false) {
    const uint32_t r_top = ++g_round;
    const uint32_t r_s1 = need_top32 ? ++g_round : 0u;
    const uint32_t r_s2 = need_top32 ? ++g_round : 0u;
    constexpr uint32_t kSb8 = TT_Q38_DIM * 17u;
    constexpr uint32_t kSb4 = TT_Q38_DIM * 9u;
    const bool row1 = (rows == 1u);
    const uint32_t ng = row1 ? 1u : ((rows + 7u) >> 3);
    const bool by_ch = (g_cfg.num_helpers >= 64u && (g_cfg.num_helpers % 8u) == 0u);
    const bool has_pres = ((cmd.flags & TT_BM_FLAG_PEN_PRESENCE) != 0u) && (gd.gen_mask_dram_addr != 0u);
    const bool has_rep = ((cmd.flags & TT_BM_FLAG_PEN_REPETITION) != 0u) && (gd.ctx_mask_dram_addr != 0u);
    const bool has_gram =
        ((cmd.flags & TT_BM_FLAG_GRAMMAR_MASK) != 0u) && (gd.grammar_mask_dram_addr != 0u) && (cmd.grammar_row_mask != 0u);
    const bool need_lse = need_top32 && ((cmd.flags & TT_BM_FLAG_NEED_LSE) != 0u);
    const bool draft_hyb = use_draft_hybrid && !has_pres && !has_rep && (g_cfg.num_chips == 4u) &&
                           (gd.lm_head_strips == 3880u) && (gd.lm_head_draft_bfp8_addr != 0u) &&
                           (gd.lm_head_draft_addr != 0u);
    const uint32_t pkt_raw = rows * sizeof(BmRowTop32) + (need_lse ? rows * sizeof(BmRowLse) : 0u);
    const uint32_t pkt_bytes = (pkt_raw + 255u) & ~255u;

    if (g_cfg.is_lead) {
        if (g_cfg.core_idx == 0u) {
            if (!need_top32) {
                const uint32_t n_col = by_ch ? 8u : g_cfg.num_helpers;
                bm_ring_ag_prime(TT_BM_L1_SUB_BUF_ADDR, sizeof(BmWorkerTop1));
                round_collect(n_col, r_top);
                BmWorkerTop1 chip_top = *(const BmWorkerTop1 *)TT_BM_L1_LEAD_EXTRA_ADDR;
                for (uint32_t wi = 1u; wi < n_col; ++wi) {
                    const auto &src = *(const BmWorkerTop1 *)(TT_BM_L1_LEAD_EXTRA_ADDR + wi * sizeof(BmWorkerTop1));
                    for (uint32_t r = 0u; r < rows; ++r) {
                        if (bm_top_better(src.val[r], src.tok[r], chip_top.val[r], chip_top.tok[r])) {
                            chip_top.val[r] = src.val[r];
                            chip_top.tok[r] = src.tok[r];
                        }
                    }
                }
                *(BmWorkerTop1 *)(TT_BM_L1_SUB_BUF_ADDR + g_cfg.chip_idx * sizeof(BmWorkerTop1)) = chip_top;
                FENCE_L1();
                if (g_cfg.num_chips > 1u)
                    bm_ring_ag_root(TT_BM_L1_SUB_BUF_ADDR, sizeof(BmWorkerTop1));
                BmWorkerTop1 glob = *(const BmWorkerTop1 *)TT_BM_L1_SUB_BUF_ADDR;
                for (uint32_t c = 1u; c < g_cfg.num_chips; ++c) {
                    const auto &src = *(const BmWorkerTop1 *)(TT_BM_L1_SUB_BUF_ADDR + c * sizeof(BmWorkerTop1));
                    for (uint32_t r = 0u; r < rows; ++r) {
                        if (bm_top_better(src.val[r], src.tok[r], glob.val[r], glob.tok[r])) {
                            glob.val[r] = src.val[r];
                            glob.tok[r] = src.tok[r];
                        }
                    }
                }
                for (uint32_t r = 0u; r < rows; ++r) {
                    st.top1_tok[r] = glob.tok[r];
                    st.top1_logit[r] = glob.val[r];
                }
            } else {
                bm_ring_ag_prime(TT_BM_L1_SUB_BUF_ADDR, pkt_bytes);
                if (by_ch) {
                    round_collect(rows, r_top);
                } else {
                    const uint32_t n_col = g_cfg.num_helpers;
                    round_collect(n_col, r_top);
                    const uint32_t chip_dst = TT_BM_L1_SUB_BUF_ADDR + g_cfg.chip_idx * pkt_bytes;
                    auto *cd_rows = (BmRowTop32 *)chip_dst;
                    auto *cd_lse = (BmRowLse *)(chip_dst + rows * sizeof(BmRowTop32));
                    for (uint32_t r = 0u; r < rows; ++r) {
                        float lv[32];
                        int32_t lt[32];
                        const auto &r0 = ((const BmRowTop32 *)TT_BM_L1_LEAD_EXTRA_ADDR)[r];
                        for (uint32_t k = 0u; k < 32u; ++k) {
                            lv[k] = r0.val[k];
                            lt[k] = r0.tok[k];
                        }
                        float lm =
                            need_lse ? ((const BmRowLse *)(TT_BM_L1_LEAD_EXTRA_ADDR + rows * 256u))[r].m : -1e30f;
                        float ls = need_lse ? ((const BmRowLse *)(TT_BM_L1_LEAD_EXTRA_ADDR + rows * 256u))[r].s : 0.0f;
                        for (uint32_t wi = 1u; wi < n_col; ++wi) {
                            const uint32_t sa = TT_BM_L1_LEAD_EXTRA_ADDR + wi * pkt_bytes;
                            bm_merge_row32_ldm(lv, lt, ((const BmRowTop32 *)sa)[r]);
                            if (need_lse) {
                                const auto &sl = ((const BmRowLse *)(sa + rows * 256u))[r];
                                bm_lse_merge(lm, ls, sl.m, sl.s, cmd.inv_temperature);
                            }
                        }
                        for (uint32_t k = 0u; k < 32u; ++k) {
                            cd_rows[r].val[k] = lv[k];
                            cd_rows[r].tok[k] = lt[k];
                        }
                        if (need_lse)
                            cd_lse[r] = {lm, ls, {0u, 0u}};
                    }
                }
                FENCE_L1();
                if (g_cfg.num_chips > 1u)
                    bm_ring_ag_root(TT_BM_L1_SUB_BUF_ADDR, pkt_bytes);
                auto *g32 = (BmRowTop32 *)TT_BM_L1_TOP32_ADDR;
                auto *glse = (BmRowsLse *)TT_BM_L1_LSE_ADDR;
                const bool par_leads_m = (g_cfg.chip_idx == 0u && g_cfg.num_leads >= 8u && rows > 8u);
                if (par_leads_m) {
                    // Parallelize 32-row 4-chip merge across ALL 8 Leads on Chip 0 (4 rows/Lead -> 8x faster)!
                    mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR, TT_BM_L1_SUB_BUF_ADDR, g_cfg.num_chips * pkt_bytes);
                    while (PHYS_RD32(NOC0_BASE + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
                    }
                    noc_wait_wr_sent(NOC0_BASE, ID_CAST);
                    if (g_cfg.is_silicon) {
                        while (PHYS_RD32(NOC1_BASE + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
                        }
                        noc_wait_wr_sent(NOC1_BASE, ID_CAST);
                    }
                    for (uint32_t l = 1u; l < 8u; ++l)
                        post_sequenced(g_cfg.lead_coords[l], 0u, 0u, 0u, TT_BM_L1_HANDOFF_ADDR + 60u * 16u, r_s2);
                }
                if (g_cfg.chip_idx == 0u || rows <= 8u || bcast_top1) {
                    const uint32_t r_end = par_leads_m ? ((rows + 7u) >> 3) : rows;
                    for (uint32_t r = 0u; r < r_end; ++r) {
                        float lm = -1e30f, ls = 0.0f;
                        bm_head_merge_chips_row_os(r, rows, pkt_bytes, need_lse, cmd.inv_temperature, g32[r], lm, ls);
                        if (need_lse) {
                            glse->m[r] = lm;
                            glse->s[r] = ls;
                        }
                        st.top1_tok[r] = g32[r].tok[0];
                        st.top1_logit[r] = g32[r].val[0];
                    }
                    if (par_leads_m) {
                        for (uint32_t l = 1u; l < 8u; ++l)
                            wait_exact(TT_BM_L1_HANDOFF_ADDR + (60u + l) * 16u, r_s2);
                        for (uint32_t r = r_end; r < rows; ++r) {
                            st.top1_tok[r] = g32[r].tok[0];
                            st.top1_logit[r] = g32[r].val[0];
                        }
                    }
                }
                if (g_cfg.chip_idx == 0u && gd.top32_dram_addr != 0u) {
                    FENCE_L1();
                    noc_write_async(g_cfg.dram_coord[0], gd.top32_dram_addr, TT_BM_L1_TOP32_ADDR,
                                    rows * sizeof(BmRowTop32), ID_SYNC);
                    if (need_lse) {
                        noc_write_async(g_cfg.dram_coord[0], gd.top32_dram_addr + 8192u, TT_BM_L1_LSE_ADDR,
                                        sizeof(BmRowsLse), ID_SYNC);
                    }
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                }
            }
            if (bcast_top1) {
                auto *tb = (int32_t *)TT_BM_L1_SUB_BUF_ADDR;
                for (uint32_t r = 0u; r < rows; ++r)
                    tb[r] = st.top1_tok[r];
                FENCE_L1();
                mcast_all_src_dst(TT_BM_L1_SUB_BUF_ADDR, TT_BM_L1_SUB_BUF_ADDR, rows * 4u);
            }
            round_release(r_top);
            wait_round(r_top);
        } else {
            if (need_top32 && g_cfg.chip_idx == 0u && g_cfg.num_leads >= 8u && rows > 8u) {
                wait_exact(TT_BM_L1_HANDOFF_ADDR + 60u * 16u, r_s2);
                const uint32_t per_l = (rows + 7u) >> 3;
                const uint32_t r0 = g_cfg.core_idx * per_l;
                const uint32_t r1 = (r0 + per_l < rows) ? (r0 + per_l) : rows;
                auto *tx = (BmRowTop32 *)TT_BM_L1_LEAD_EXTRA_ADDR;
                auto *lm_tx = (float *)(TT_BM_L1_LEAD_EXTRA_ADDR + 0x02000u);
                auto *ls_tx = (float *)(TT_BM_L1_LEAD_EXTRA_ADDR + 0x02100u);
                for (uint32_t r = r0; r < r1; ++r) {
                    bm_head_merge_chips_row_os(r, rows, pkt_bytes, need_lse, cmd.inv_temperature, tx[r - r0],
                                               lm_tx[r - r0], ls_tx[r - r0]);
                }
                FENCE_L1();
                const uint32_t nr = (r1 > r0) ? (r1 - r0) : 0u;
                if (nr > 0u && need_lse) {
                    noc_write_async(g_cfg.root_noc0, TT_BM_L1_LSE_ADDR + r0 * 4u, TT_BM_L1_LEAD_EXTRA_ADDR + 0x02000u,
                                    nr * 4u, 0u);
                    noc_write_async(g_cfg.root_noc0, TT_BM_L1_LSE_ADDR + 128u + r0 * 4u,
                                    TT_BM_L1_LEAD_EXTRA_ADDR + 0x02100u, nr * 4u, 0u);
                }
                post_sequenced(g_cfg.root_noc0, nr ? (TT_BM_L1_TOP32_ADDR + r0 * sizeof(BmRowTop32)) : 0u,
                               nr ? TT_BM_L1_LEAD_EXTRA_ADDR : 0u, nr * sizeof(BmRowTop32),
                               TT_BM_L1_HANDOFF_ADDR + (60u + g_cfg.core_idx) * 16u, r_s2);
            }
            wait_round(r_top);
        }
        return;
    }

    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const uint32_t total = gd.lm_head_strips;
    const uint32_t count = (total > h) ? ((total - 1u - h) / nh + 1u) : 0u;
    const uint32_t vocab_base = g_cfg.chip_idx * total * 16u;
    const uint32_t B = cmd.batch_size ? cmd.batch_size : 1u;
    const uint32_t R_u = cmd.rows_per_u ? cmd.rows_per_u : rows;

    const uint32_t per_ch_u16 = ((total + 7u) / 8u + 31u) & ~31u;
    const uint32_t mask_ch_b = per_ch_u16 * 2u;
    const uint32_t gen_mask_l1 = by_ch ? (TT_BM_L1_SCRATCH_ADDR + 0x05200u) : (TT_BM_L1_SCRATCH_ADDR + 0x20000u);
    const uint32_t ctx_mask_l1 =
        by_ch ? (TT_BM_L1_SCRATCH_ADDR + 0x0D200u) : (gen_mask_l1 + (has_pres ? B * 8u * mask_ch_b : 0u));
    const uint32_t gram_mask_l1 =
        by_ch ? (TT_BM_L1_SCRATCH_ADDR + 0x1E000u) : (ctx_mask_l1 + (has_rep ? B * 8u * mask_ch_b : 0u));
    // Audit H2: Guard L1 upper bound (0x124800 on by_ch, TT_BM_L1_TRACE_ADDR on !by_ch); fall back to on-demand reads!
    const uint32_t gram_bytes = rows * (by_ch ? mask_ch_b : (8u * mask_ch_b));
    const uint32_t gram_lim = by_ch ? 0x124800u : TT_BM_L1_TRACE_ADDR;
    const bool gram_preload = has_gram && (gram_mask_l1 + gram_bytes <= gram_lim);
    bool mask_pending = false;
    BmSpecHit spec_hits[32];
    uint32_t n_spec_hits = 0u;
    uint32_t spec_strip_mask[2]{0u, 0u};
    if (count > 0u && (has_pres || has_rep || gram_preload)) {
        if (has_pres || has_rep)
            bm_collect_spec_hits(cmd, vocab_base, total, h, nh, spec_hits, n_spec_hits, spec_strip_mask);
        bm_head_load_masks(gd, cmd, B, rows, by_ch, h, mask_ch_b, has_pres, has_rep, gram_preload, gen_mask_l1,
                           ctx_mask_l1, gram_mask_l1);
        mask_pending = true;
    }

    auto &wt = *(BmWorkerTop1 *)(TT_BM_L1_SCRATCH_ADDR + 0x01000u);
    int32_t best_k[TT_BM_MAX_ROWS];
    int32_t best_t[TT_BM_MAX_ROWS];
    float min_v[TT_BM_MAX_ROWS];
    const int32_t k_init = bm_head_sort_key(-1e30f);
    for (uint32_t r = 0u; r < rows; ++r) {
        wt.val[r] = -1e30f;
        wt.tok[r] = 0x7FFFFFFF;
        best_k[r] = k_init;
        best_t[r] = 0x7FFFFFFF;
        min_v[r] = -1e30f;
    }
    const uint32_t w32_l1 = TT_BM_L1_SCRATCH_ADDR + 0x02000u;
    auto *w32 = (BmRowTop32 *)w32_l1;
    auto *wlse = (BmRowLse *)(w32_l1 + rows * sizeof(BmRowTop32));
    // Keep 28 of 32 rows' top-32 heap VALUES in 1-cycle LDM (`3584 B`, total stack <= 4608 B!) -> 5x faster sift_down!
    // Rows 28..31 (512 B) + all token IDs (4096 B) live in L1 [0x1C000..0x1D200) (< 0x1E000 gram_mask).
    constexpr uint32_t kLdmRows = 26u;
    float ldm_hv[kLdmRows][32];
    auto *l1_ht = (int32_t (*)[32])(TT_BM_L1_SCRATCH_ADDR + 0x1C000u);
    auto *l1_hv_hi = (float (*)[32])(TT_BM_L1_SCRATCH_ADDR + 0x1D000u);
    auto row_hv = [&](uint32_t r) -> float * { return (r < kLdmRows) ? ldm_hv[r] : l1_hv_hi[r - kLdmRows]; };
    if (need_top32) {
        for (uint32_t r = 0u; r < rows; ++r) {
            float *hv = row_hv(r);
            for (uint32_t i = 0u; i < 32u; ++i) {
                hv[i] = -1e30f;
                l1_ht[r][i] = 0x7FFFFFFF;
            }
            if (need_lse)
                wlse[r] = {-1e30f, 0.0f, {0u, 0u}};
        }
    }

    const auto *gen_m = (const uint16_t *)gen_mask_l1;
    const auto *ctx_m = (const uint16_t *)ctx_mask_l1;
    const auto *gram_m = (const uint16_t *)gram_mask_l1;
    const uint32_t h_p1 = (draft_hyb && by_ch) ? ((h + 40u) % nh) : h;
    const uint32_t c8_hyb = draft_hyb ? ((TT_BM_DRAFT_HOT > h) ? ((TT_BM_DRAFT_HOT - 1u - h) / nh + 1u) : 0u) : 0u;
    const uint32_t c4_hyb =
        draft_hyb ? ((TT_BM_DRAFT_COLD > h_p1) ? ((TT_BM_DRAFT_COLD - 1u - h_p1) / nh + 1u) : 0u) : 0u;
    const uint32_t tot_all = draft_hyb ? (c8_hyb + c4_hyb) : count;
    const uint32_t n_pass = draft_hyb ? 2u : 1u;
    const bool any_pen = has_pres || has_rep || has_gram;
    const bool fast_top32 = need_top32 && !any_pen && !need_lse;

    uint32_t glob_i = 0u;
    for (uint32_t pass = 0u; pass < n_pass; ++pass) {
        const uint32_t h_p = (pass == 0u) ? h : h_p1;
        const uint32_t p_addr =
            draft_hyb ? ((pass == 0u) ? gd.lm_head_draft_bfp8_addr : gd.lm_head_draft_addr) : gd.lm_head_addr;
        const uint32_t p_strips = draft_hyb ? ((pass == 0u) ? TT_BM_DRAFT_HOT : TT_BM_DRAFT_COLD) : total;
        const uint32_t p_wfmt = (draft_hyb && pass == 1u) ? TT_Q38_WFMT_BFP4 : TT_Q38_WFMT_BFP8;
        const uint32_t p_sb = (draft_hyb && pass == 1u) ? kSb4 : kSb8;
        const bool p_pf0 = (pass == 0u) ? prefetched : (c8_hyb > 0u);
        const uint32_t cnt = (p_strips > h_p) ? ((p_strips - 1u - h_p) / nh + 1u) : 0u;
        if (cnt == 0u)
            continue;
        mvmul_setup(p_wfmt, TT_Q38_DIM / 16u, TT_BM_L1_X_ACT_ADDR, true, row1);
        if (!p_pf0) {
            noc_read_async(g_cfg.dram_coord[h_p & 7u], p_addr + (h_p >> 3) * p_sb, TT_BM_L1_W_STAGE_ADDR, p_sb, 0u);
        } else if (cnt > 2u) {
            const uint32_t s2 = h_p + 2u * nh;
            noc_read_async(g_cfg.dram_coord[s2 & 7u], p_addr + (s2 >> 3) * p_sb, TT_BM_L1_W_STAGE_ADDR, p_sb, 0u);
        }
        if (cnt > 1u) {
            const uint32_t s1 = h_p + nh;
            noc_read_async(g_cfg.dram_coord[s1 & 7u], p_addr + (s1 >> 3) * p_sb,
                           TT_BM_L1_W_STAGE_ADDR + TT_BM_W_SLOT_STRIDE, p_sb, 1u);
        }
        // Double-buffered async MVMUL + BRISC scan: Tensix computes group (i, g) into y_buf[y_slot]
        // WHILE BRISC scans previous group from y_buf[y_slot ^ 1] -> 100% overlap of MVMUL and Top-32 heap!
        bool has_prev = false, prev_last = false;
        uint32_t y_slot = 0u, prev_y = 0u, prev_g = 0u, prev_s = 0u, prev_gi = 0u, prev_tok0 = 0u;
        const uint32_t n_steps = cnt * ng;
        uint32_t i = 0u, g = 0u;
        for (uint32_t stp = 0u; stp <= n_steps; ++stp) {
            if (has_prev) {
                wait_tensix(WAIT_PACK);
                FENCE();
            }
            uint32_t cur_y = 0u, s = 0u, w_slot = 0u, stage = 0u, tok0 = 0u;
            bool last_init = false;
            if (stp < n_steps) {
                s = h_p + i * nh;
                w_slot = i & 1u;
                stage = (i == 0u && p_pf0) ? TT_BM_L1_W_PREFETCH_ADDR
                                           : (TT_BM_L1_W_STAGE_ADDR + w_slot * TT_BM_W_SLOT_STRIDE);
                tok0 = !draft_hyb
                           ? (vocab_base + s * 16u)
                           : ((pass == 0u)
                                  ? ((((s < TT_BM_DRAFT_HOT_LOW) ? s : (s + TT_BM_DRAFT_COLD)) * 4u + g_cfg.chip_idx) *
                                     16u)
                                  : (((TT_BM_DRAFT_HOT_LOW + s) * 4u + g_cfg.chip_idx) * 16u));
                last_init = (glob_i == 1u) || (glob_i + 1u == tot_all);
                if (g == 0u) {
                    noc_wait_id(NOC0_BASE, (i == 0u && p_pf0) ? ID_PREFETCH : w_slot);
                }
                cur_y = TT_BM_L1_SCRATCH_ADDR + y_slot * 512u;
                if (row1) {
                    mvmul_strip<false, true>(stage, cur_y, TT_Q38_DIM / 16u, p_wfmt, 0u, 0u, 0u, 0u, 0u, false);
                } else {
                    const uint32_t xg = TT_BM_L1_X_ACT_ADDR + g * TT_BM_X_GROUP_STRIDE;
                    if (g_mvmul_cfg.x_addr != xg) {
                        set_base_pipelined(L1Base::Unpack1, xg);
                        g_mvmul_cfg.x_addr = xg;
                    }
                    mvmul_strip<false, false>(stage, cur_y, TT_Q38_DIM / 16u, p_wfmt, 0u, 0u, 0u, 0u, 0u, false);
                }
            }
            if (has_prev) {
                if (mask_pending) {
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                    FENCE();
                    mask_pending = false;
                }
                const uint32_t r0 = prev_g * 8u;
                const uint32_t ar = (rows - r0 < 8u) ? (rows - r0) : 8u;
                const auto *yg = (const float *)prev_y;
                if (fast_top32) {
                    bm_scan_grp_top32_fast_o2(yg, r0, ar, prev_tok0, prev_gi, prev_last, ldm_hv, l1_hv_hi, l1_ht,
                                              kLdmRows, min_v, best_t);
                } else {
                    const uint32_t bi = (prev_gi < 63u) ? prev_gi : 63u;
                    const bool strip_spec = (spec_strip_mask[bi >> 5] & (1u << (bi & 31u))) != 0u;
                    for (uint32_t lr = 0u; lr < ar; ++lr) {
                        const uint32_t r = r0 + lr;
                        const float *yr = yg + lr * 16u;
                        float y_pen[16];
                        uint32_t am = 0xFFFFu;
                        if (any_pen) {
                            yr = bm_head_apply_pen_row(yr, y_pen, gd, cmd, r, R_u, prev_s, prev_gi, by_ch, per_ch_u16,
                                                       has_pres, has_rep, has_gram, gram_preload, gen_m, ctx_m, gram_m,
                                                       strip_spec, spec_hits, n_spec_hits, am);
                        }
                        if (!yr) {
                            if (need_top32 && prev_gi < 2u && prev_last)
                                bm_heap_build_soa(row_hv(r), l1_ht[r], min_v[r], best_t[r]);
                            continue;
                        }
                        if (!need_top32) {
                            if (__builtin_expect(am == 0xFFFFu, 1)) {
                                if (__builtin_expect(!(bm_row16_max_f32(yr) >= min_v[r]), 1))
                                    continue;
                                int32_t bk = best_k[r], bt = wt.tok[r];
                                for (uint32_t l = 0u; l < 16u; ++l) {
                                    const float v = yr[l];
                                    const int32_t vk = bm_head_sort_key(v);
                                    const int32_t tk = int32_t(prev_tok0 + l);
                                    if (vk > bk || (vk == bk && tk < bt)) {
                                        bk = vk;
                                        bt = tk;
                                        min_v[r] = v;
                                        wt.val[r] = v;
                                    }
                                }
                                best_k[r] = bk;
                                wt.tok[r] = bt;
                            } else {
                                int32_t bk = best_k[r], bt = wt.tok[r];
                                bm_head_scan_top1_gram(yr, am, prev_tok0, bk, bt, wt.val[r]);
                                best_k[r] = bk;
                                wt.tok[r] = bt;
                                min_v[r] = wt.val[r];
                            }
                        } else {
                            bm_scan_row16_heap_soa(yr, prev_tok0, prev_gi, prev_last, row_hv(r), l1_ht[r], min_v[r],
                                                   best_t[r], &wlse[r], need_lse, cmd.inv_temperature);
                        }
                    }
                }
            }
            if (stp < n_steps) {
                if (g + 1u == ng) {
                    const bool do_next = (i + 2u < cnt && !(i == 0u && p_pf0));
                    const bool do_p1_pf = (draft_hyb && pass == 0u && i + 1u == cnt && c4_hyb > 0u);
                    if (do_next || do_p1_pf) {
                        wait_tensix(WAIT_UNPACK0);
                        if (do_next) {
                            const uint32_t ns = h_p + (i + 2u) * nh;
                            noc_read_async(g_cfg.dram_coord[ns & 7u], p_addr + (ns >> 3) * p_sb, stage, p_sb, w_slot);
                        }
                        if (do_p1_pf) {
                            noc_read_async(g_cfg.dram_coord[h_p1 & 7u], gd.lm_head_draft_addr + (h_p1 >> 3) * kSb4,
                                           TT_BM_L1_W_PREFETCH_ADDR, kSb4, ID_PREFETCH);
                        }
                    }
                }
                prev_y = cur_y;
                prev_g = g;
                prev_s = (draft_hyb && pass == 1u) ? (TT_BM_DRAFT_HOT + s) : s;
                prev_gi = glob_i;
                prev_tok0 = tok0;
                prev_last = last_init;
                has_prev = true;
                y_slot ^= 1u;
                if (++g == ng) {
                    g = 0u;
                    ++i;
                    ++glob_i;
                }
            }
        }
    }

    if (!need_top32) {
        const uint32_t wt_l1 = TT_BM_L1_SCRATCH_ADDR + 0x01000u;
        FENCE_L1();
        if (by_ch) {
            const uint32_t ch = h & 7u, sub = h >> 3, sub_cnt = nh >> 3;
            const uint32_t ldr_base = TT_BM_L1_SCRATCH_ADDR + 0x04000u;
            if (sub != 0u) {
                post_sequenced(g_cfg.helper_coords[ch], ldr_base + sub * sizeof(BmWorkerTop1), wt_l1,
                               sizeof(BmWorkerTop1), TT_BM_L1_HANDOFF_ADDR + sub * 16u, r_top);
            } else {
                for (uint32_t s = 1u; s < sub_cnt; ++s) {
                    wait_exact(TT_BM_L1_HANDOFF_ADDR + s * 16u, r_top);
                    const auto &src = *(const BmWorkerTop1 *)(ldr_base + s * sizeof(BmWorkerTop1));
                    for (uint32_t r = 0u; r < rows; ++r) {
                        if (bm_top_better(src.val[r], src.tok[r], wt.val[r], wt.tok[r])) {
                            wt.val[r] = src.val[r];
                            wt.tok[r] = src.tok[r];
                        }
                    }
                }
                FENCE_L1();
                round_contribute(wt_l1, TT_BM_L1_LEAD_EXTRA_ADDR + ch * sizeof(BmWorkerTop1), sizeof(BmWorkerTop1), ch,
                                 r_top);
            }
        } else {
            round_contribute(wt_l1, TT_BM_L1_LEAD_EXTRA_ADDR + h * sizeof(BmWorkerTop1), sizeof(BmWorkerTop1), h,
                             r_top);
        }
        wait_round(r_top);
        return;
    }

    for (uint32_t r = 0u; r < rows; ++r) {
        const float *hv = row_hv(r);
        if (by_ch) {
            for (uint32_t k = 0u; k < 32u; ++k) {
                w32[r].val[k] = hv[k];
                w32[r].tok[k] = l1_ht[r][k];
            }
        } else {
            bm_heap_to_row32_soa(hv, l1_ht[r], w32[r]);
        }
    }
    FENCE_L1();
    if (by_ch) {
        bm_head_par_merge_top32(w32_l1, rows, pkt_bytes, need_lse, cmd.inv_temperature, r_s1, r_s2, r_top);
    } else {
        round_contribute(w32_l1, TT_BM_L1_LEAD_EXTRA_ADDR + h * pkt_bytes, pkt_raw, h, r_top);
    }
    wait_round(r_top);
}

} // namespace q38bm
