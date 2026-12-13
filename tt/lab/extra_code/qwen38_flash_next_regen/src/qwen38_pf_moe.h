// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Ultra-fast 120-Worker Concurrent Multi-Expert Grouped MoE Prefill (`pf_run_moe_routed_4wave`):
// - Hardware Tensix `UNPACR -> Dst16b -> PACR(DstAccessMode=1)` transpose in `xt`, `gu`, AND `dn`!
// - Zero DRAM route scatter/read (each core extracts its own experts' routes from L1-resident `tok_routes`!)
// - Exact variable-height `n_grp8` BFP4 matmul + in-Dst SFPU `SiLU(gate) * up * wt` (Half-0 Dst[128..191])!
// - 2-wave snake-LPT overlapped ERISC1 `DRAM8-AG` + 4-deep `down_proj` prefetch!
#pragma once

#include "qwen38_pf_moe_rtr.h"

namespace q38pf {

// Parallel 120-core `X_act` (BF16 or BFP8!) -> `X_tok` (DRAM OR zero-DRAM peer-L1 `kMoeL1XtokOff`!)
[[gnu::noinline]] static void pf_xact_to_xtok(uint32_t seq_len, uint32_t valid_len, uint32_t x_act_dram,
                                              uint32_t x_tok_dram, bool a_bfp8 = false, bool xtok_in_l1 = false) {
    const uint32_t w = g_cfg.core_idx, nw = g_cfg.num_cores;
    const uint32_t m_blocks = seq_len >> 6;
    const uint32_t n_tasks = m_blocks * 4u;
    if (a_bfp8) {
        // Zero-Tensix, zero-requant 5-group BFP8 `x_tok` (`5 x 576 B = 2,880 B/tok`, 64B-aligned, 320 tasks @ 4K!).
        const uint32_t n_g5 = m_blocks * 5u;
        const uint32_t bfp_l1 = TT_PF_L1_ARENA_ADDR;             // 2 x 36 KB double-buffered (8 x 4352 B = 34,816 B)
        const uint32_t dst_l1 = TT_PF_L1_ARENA_ADDR + 0x12000u;  // 2 x 38 KB double-buffered (64 x 576 B = 36,864 B)
        const uint32_t wr_noc = xtok_in_l1 ? NOC0_BASE : NOC1_BASE;
        auto issue_g5 = [&](uint32_t task, uint32_t dst_b, uint32_t id) {
            const uint32_t gm = task / 5u, g32 = task - gm * 5u;
            uint32_t ch = gm & 7u, ch_idx = gm >> 3;
            if (g_cfg.num_chips == 4u && (((m_blocks >> 2) & 7u) != 0u)) {
                const uint32_t sm = m_blocks >> 2, ch_slots = (sm + 7u) >> 3;
                const uint32_t s = gm / sm, lgm = gm - s * sm;
                ch = lgm & 7u;
                ch_idx = s * ch_slots + (lgm >> 3);
            }
            const uint32_t gm_dram = x_act_dram + ch_idx * (40u * 4352u) + g32 * (8u * 4352u);
            noc_read_chunked(g_cfg.dram_noc0[ch], gm_dram, dst_b, 8u * 4352u, id, w & 3u);
        };
        uint32_t first_t = w;
        while (first_t < n_g5 && ((first_t / 5u) << 6) >= valid_len) first_t += nw;
        if (first_t < n_g5) issue_g5(first_t, bfp_l1, 0u);
        uint32_t t_idx = 0u;
        for (uint32_t task = first_t; task < n_g5; task += nw) {
            const uint32_t gm = task / 5u, g32 = task - gm * 5u, t0 = gm << 6;
            if (t0 >= valid_len) continue;
            const uint32_t n_tok = (valid_len - t0 < 64u) ? (valid_len - t0) : 64u;
            const uint32_t sl = t_idx & 1u, cur_bfp = bfp_l1 + sl * 0x9000u, cur_dst = dst_l1 + sl * 0x9800u;
            const uint32_t wr_id = sl ? ID_OUT_WR : (ID_OUT_WR - 1u);
            uint32_t nxt_t = task + nw;
            while (nxt_t < n_g5 && ((nxt_t / 5u) << 6) >= valid_len) nxt_t += nw;
            if (nxt_t < n_g5) issue_g5(nxt_t, bfp_l1 + (sl ^ 1u) * 0x9000u, sl ^ 1u);
            if (t_idx >= 2u) noc_wait_id(wr_noc, wr_id);
            noc_wait_id(NOC0_BASE, sl);
            if (!g_trisc_running) pf_trisc_hw_init_and_start();
            const uint32_t s0 = trisc_issue(0u, TT_MM_TRISC_MOE_TRX, cur_bfp, cur_dst, n_tok, 1u, 0u);
            const uint32_t s1 = trisc_issue(1u, TT_MM_TRISC_MOE_TRX, cur_bfp, cur_dst, n_tok, 2u, 0u);
            const uint32_t s2 = trisc_issue(2u, TT_MM_TRISC_MOE_TRX, cur_bfp, cur_dst, n_tok, 3u, 0u);
            for (uint32_t b2 = 0u; b2 < 2u; ++b2) {
                const uint8_t *blk = (const uint8_t *)(cur_bfp + b2 * 4352u);
                const uint32_t *bdat = (const uint32_t *)(blk + 256u);
                for (uint32_t fc = 0u; fc < 4u; ++fc) {
                    const uint32_t lf = b2 * 4u + fc;
                    const uint8_t *fexp = blk + fc * 64u;
                    const uint32_t *fdat = bdat + fc * 256u;
                    for (uint32_t r = 0u; r < n_tok; ++r) {
                        uint8_t *sg_b = (uint8_t *)(cur_dst + r * 576u);
                        sg_b[lf] = fexp[r];
                        if (lf == 0u) { ((uint32_t *)(sg_b + 8u))[0] = 0u; ((uint32_t *)(sg_b + 8u))[1] = 0u; }
                        uint32_t *dd = (uint32_t *)(sg_b + 16u + lf * 16u);
                        const uint32_t *ss = fdat + r * 4u;
                        dd[0] = ss[0]; dd[1] = ss[1]; dd[2] = ss[2]; dd[3] = ss[3];
                    }
                }
            }
            trisc_wait(0u, s0);
            trisc_wait(1u, s1);
            trisc_wait(2u, s2);
            FENCE_L1();
            uint32_t infl = 0u;
            for (uint32_t r = 0u; r < n_tok; ++r) {
                const uint32_t t = t0 + r;
                if (xtok_in_l1) {
                    const uint32_t slot = (t * 69906u) >> 23; // Exact t / 120 for t <= 4095!
                    const uint32_t own = t - slot * 120u;
                    if (own >= nw || slot >= 35u) continue;
                    const uint32_t dl1 = TT_PF_L1_ARENA_ADDR + kMoeL1XtokOff + slot * 2880u + g32 * 576u;
                    if (own == w) {
                        auto *dp = (uint32_t *)dl1;
                        const auto *sp = (const uint32_t *)(cur_dst + r * 576u);
                        for (uint32_t u = 0u; u < 144u; ++u) dp[u] = sp[u];
                    } else {
                        noc_write_async_on(NOC0_BASE, g_cfg.core_coords[own], dl1, cur_dst + r * 576u, 576u, wr_id, true,
                                           (w + r) & 3u);
                        if (++infl == 8u && r + 1u < n_tok) { noc_wait_id(NOC0_BASE, wr_id); infl = 0u; }
                    }
                } else {
                    noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[t & 7u], x_tok_dram + (t >> 3) * 2880u + g32 * 576u,
                                       cur_dst + r * 576u, 576u, wr_id, true, (w + r) & 3u);
                    if (++infl == 8u && r + 1u < n_tok) { noc_wait_id(NOC1_BASE, wr_id); infl = 0u; }
                }
            }
            ++t_idx;
        }
        noc_wait_id(wr_noc, ID_OUT_WR);
        noc_wait_id(wr_noc, ID_OUT_WR - 1u);
        pf_sync_chip();
        return;
    }
    const uint32_t src_l1 = TT_PF_L1_ARENA_ADDR;             // 2 x 4096 B double-buffered (8 faces x 16 rows x 32 B)
    const uint32_t dst_l1 = TT_PF_L1_ARENA_ADDR + 0x04000u;  // 2 x 81,920 B double-buffered (0x04000 & 0x18000)!

    bool tr_ready = false;
    uint32_t t_idx = 0u;
    for (uint32_t task = w; task < n_tasks; task += nw) {
        const uint32_t gm = task >> 2, q = task & 3u;
        const uint32_t t0 = (gm << 6) + (q << 4);
        if (t0 >= valid_len)
            continue;
        const uint32_t n_tok = (valid_len - t0 < 16u) ? (valid_len - t0) : 16u;
        uint32_t ch = gm & 7u, ch_idx = gm >> 3;
        if (g_cfg.num_chips == 4u && (((m_blocks >> 2) & 7u) != 0u)) {
            const uint32_t sm = m_blocks >> 2, ch_slots = (sm + 7u) >> 3;
            const uint32_t s = gm / sm, lgm = gm - s * sm;
            ch = lgm & 7u;
            ch_idx = s * ch_slots + (lgm >> 3);
        }
        const uint32_t gm_dram = x_act_dram + ch_idx * (40u * 8192u);
        const uint32_t d_sl = t_idx & 1u;
        const uint32_t cur_dst = dst_l1 + d_sl * 0x14000u;
        const uint32_t wr_id = d_sl ? ID_OUT_WR : (ID_OUT_WR - 1u);
        if (t_idx >= 2u) noc_wait_id(NOC1_BASE, wr_id);
        if (!tr_ready) {
            pf_hw_tr_setup();
            tr_ready = true;
        }
        auto issue_g2 = [&](uint32_t g2, uint32_t s_dst, uint32_t id) {
            for (uint32_t f8 = 0u; f8 < 8u; ++f8) {
                const uint32_t gn = g2 * 2u + (f8 >> 2), fc = f8 & 3u;
                noc_read_async(g_cfg.dram_noc0[ch], gm_dram + gn * 8192u + (fc * 64u + q * 16u) * 32u,
                               s_dst + f8 * 512u, 512u, id, (w + f8) & 3u);
            }
        };
        issue_g2(0u, src_l1, 0u);
        for (uint32_t g2 = 0u; g2 < 20u; ++g2) {
            const uint32_t s_sl = g2 & 1u, cur_src = src_l1 + s_sl * 4096u;
            if (g2 + 1u < 20u) {
                if (g2 >= 1u) wait_tensix(WAIT_UNPACK0);
                issue_g2(g2 + 1u, src_l1 + (s_sl ^ 1u) * 4096u, s_sl ^ 1u);
            }
            noc_wait_id(NOC0_BASE, s_sl);
            pf_hw_tr_block8(cur_src, 512u, cur_dst + g2 * 256u, 5120u, 8u, 8u);
            if (n_tok > 8u) {
                pf_hw_tr_block8(cur_src + 256u, 512u, cur_dst + 8u * 5120u + g2 * 256u, 5120u, 8u, 8u);
            }
        }
        wait_tensix(WAIT_PACK);
        FENCE();
        for (uint32_t r = 0u; r < n_tok; ++r) {
            const uint32_t t = t0 + r;
            noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[t & 7u], x_tok_dram + (t >> 3) * 5120u, cur_dst + r * 5120u,
                               5120u, wr_id, true, (w + r) & 3u);
        }
        ++t_idx;
    }
    noc_wait_id(NOC1_BASE, ID_OUT_WR);
    noc_wait_id(NOC1_BASE, ID_OUT_WR - 1u);
    pf_sync_chip();
}

static inline uint32_t pf_moe_gu_addr_t1(const PfLayerDesc &ld, uint32_t e, uint32_t s, uint32_t &ch_out) {
    constexpr uint32_t kPairBytes = 2u * TT_Q38_DIM * 9u;
    if (ld.moe_gu_half_addr != 0u) {
        ch_out = s; // Track 2 layout: s = 0..7 full pairs on ch = s!
        return ld.moe_gu_dram_addr + e * kPairBytes;
    }
    const uint32_t r = e & 7u, base_slot = (e >> 3) * 10u;
    ch_out = (r * 3u + s) & 7u;
    return ld.moe_gu_dram_addr + (base_slot + ((s < 8u) ? r : s)) * kPairBytes;
}

// Q-L B2: compute 64-bit host PCIe base address of missed expert `enc_e` (bits 0..13 = raw expert id).
[[gnu::noinline, gnu::optimize("Os")]] static uint64_t pf_host_exp_base(const PfLayerDesc &ld, uint32_t enc_e) {
    const auto &gd = *(const PfGlobalDesc *)(TT_PF_L1_LAYERS_ADDR + kPfGlobalOff);
    const uint64_t arena = (uint64_t(gd.host_arena_hi) << 32) | gd.host_arena_lo;
    if (arena == 0u || ld.host_layer_off64 == 0xFFFFFFFFu) {
        return 0ull;
    }
    return arena + (uint64_t(ld.host_layer_off64) << 6) + uint64_t(q38_slot_index(enc_e)) * gd.host_exp_stride;
}

// Direct 12-slice NoC DMA fetch for Track 2 half-K `s = 8, 9` (`moe_gu_half_addr`) straight into final `w_stg` layout!
// ZERO scalar `cp32` copies, ZERO `w_half_tmp` 45 KB L1 buffer! Supports Q-L B2 direct-to-L1 host pulls on miss.
static inline void pf_moe_fetch_gu_pair(const PfLayerDesc &ld, uint32_t e, uint32_t s, uint32_t dst_l1, uint32_t id,
                                        uint32_t vc) {
    constexpr uint32_t kGuSb = TT_Q38_DIM * 9u, kPairBytes = 2u * kGuSb, kHalf = kGuSb / 2u;
    if (__builtin_expect(q38_slot_is_miss(e), 0)) {
        const uint64_t eb = pf_host_exp_base(ld, e);
        if (eb == 0ull) return;
        if (s >= 8u) {
            const uint32_t ch0 = (s - 8u) * 4u;
            for (uint32_t side = 0u; side < 2u; ++side) {
                const uint64_t h0 = eb + 368640u + uint64_t(ch0 + side * 2u) * kHalf;
                const uint64_t h1 = h0 + kHalf;
                const uint32_t d = dst_l1 + side * kGuSb;
                noc_read_pcie_async(h0 + 0u, d + 0u, 1280u, id, (vc + side) & 3u);
                noc_read_pcie_async(h1 + 0u, d + 1280u, 768u, id, (vc + side + 1u) & 3u);
                noc_read_pcie_async(h0 + 1280u, d + 2048u, 10240u, id, (vc + side) & 3u);
                noc_read_pcie_async(h1 + 1280u, d + 12288u, 6144u, id, (vc + side + 1u) & 3u);
                noc_read_pcie_async(h1 + 768u, d + 18432u, 512u, id, (vc + side + 2u) & 3u);
                noc_read_pcie_async(h1 + 7424u, d + 18944u, 4096u, id, (vc + side + 3u) & 3u);
            }
        } else {
            noc_read_pcie_async(eb + uint64_t(s) * kPairBytes, dst_l1, kPairBytes, id, vc);
        }
        return;
    }
    if (ld.moe_gu_half_addr != 0u && s >= 8u) {
        const uint32_t ch0 = (s - 8u) * 4u;
        const uint32_t h_addr = ld.moe_gu_half_addr + e * kHalf;
        for (uint32_t side = 0u; side < 2u; ++side) {
            const uint32_t c0 = g_cfg.dram_noc0[ch0 + side * 2u + 0u];
            const uint32_t c1 = g_cfg.dram_noc0[ch0 + side * 2u + 1u];
            const uint32_t d = dst_l1 + side * kGuSb;
            noc_read_async(c0, h_addr + 0u, d + 0u, 1280u, id, (vc + side) & 3u);
            noc_read_async(c1, h_addr + 0u, d + 1280u, 768u, id, (vc + side + 1u) & 3u);
            noc_read_async(c0, h_addr + 1280u, d + 2048u, 10240u, id, (vc + side) & 3u);
            noc_read_async(c1, h_addr + 1280u, d + 12288u, 6144u, id, (vc + side + 1u) & 3u);
            noc_read_async(c1, h_addr + 768u, d + 18432u, 512u, id, (vc + side + 2u) & 3u);
            noc_read_async(c1, h_addr + 7424u, d + 18944u, 4096u, id, (vc + side + 3u) & 3u);
        }
    } else {
        uint32_t ch = 0u;
        const uint32_t a = pf_moe_gu_addr_t1(ld, e, s, ch);
        noc_read_chunked(g_cfg.dram_noc0[ch], a, dst_l1, kPairBytes, id, vc);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void pf_moe_fetch_dn_blk(const PfLayerDesc &ld, uint32_t e, uint32_t blk,
                                                                       uint32_t blk_per_ch, uint32_t dn_sb,
                                                                       uint32_t dst_l1, uint32_t id, uint32_t vc) {
    const uint32_t ch = blk & 7u, b_ch = blk >> 3;
    if (__builtin_expect(q38_slot_is_miss(e), 0)) {
        const uint64_t eb = pf_host_exp_base(ld, e);
        if (eb != 0ull) {
            noc_read_pcie_async(eb + 460800u + uint64_t(ch * blk_per_ch + b_ch) * dn_sb, dst_l1, dn_sb, id, vc);
        }
    } else {
        noc_read_async(g_cfg.dram_noc0[ch], ld.moe_dn_dram_addr + (e * blk_per_ch + b_ch) * dn_sb, dst_l1, dn_sb, id,
                       vc);
    }
}

// Extract chunk-level routes for BOTH waves using ALL 4 CPUs (BRISC + TRISC0/1/2) scanning 4 quarters in parallel!
// Supports arbitrary hot-expert splitting across workers (`sub0..sub0+nt` per task, up to 256 local tasks!).
[[gnu::noinline, gnu::optimize("O2")]] static void pf_moe_extract_both_waves(uint32_t valid_len, uint32_t out_rts_l1,
                                                                             uint16_t *loc_off_wv0,
                                                                             uint16_t *loc_off_wv1) {
    const auto &meta = *(const PfMoeMeta *)TT_PF_L1_SHARED_ADDR;
    const uint32_t w = g_cfg.core_idx;
    struct LocTaskInfo {
        uint16_t sub0;
        uint16_t sub1;
        uint16_t dst_off;
        int16_t next;
    };
    const uint32_t head_l1 = TT_PF_L1_ARENA_ADDR;             // 1 KB read-only int16_t head[512] (+ head[512] sentinel)
    auto *head = (int16_t *)head_l1;
    auto *lti = (LocTaskInfo *)(TT_PF_L1_ARENA_ADDR + 0x800u);// 2 KB
    uint16_t seen[TT_Q38_NUM_EXPERTS];
    for (uint32_t e = 0u; e < TT_Q38_NUM_EXPERTS; ++e) {
        head[e] = -1;
        seen[e] = 0u;
    }
    // Q-L B1b: route lanes k >= K hold expert id TT_Q38_NUM_EXPERTS; head[512] (ARENA + 0x400, free up to lti at 0x800)
    // is never a task head, so the 10-lane scans below (BRISC and TRISC run_moe_ext_trisc) skip those lanes.
    head[TT_Q38_NUM_EXPERTS] = -1;
    const uint32_t sub_sh = (g_cfg.num_chips == 4u && g_cfg.num_cores == TT_PF_MAX_CORES) ? 7u : 6u;
    const uint32_t tok_rts_addr = TT_PF_L1_ARENA_ADDR + kMoeL1TokRtsOff;
    const auto *tr = (const PfTokRouteLite *)tok_rts_addr;
    auto *dst = (PfRouteEntry *)out_rts_l1;
    uint32_t nm = 0u, tot = 0u, n_scan = 0u;
    for (uint32_t wv = 0u; wv < 2u; ++wv) {
        const uint32_t idx0 = meta.w_task_off[wv][w], idx1 = meta.w_task_off[wv][w + 1u];
        uint16_t *lo = (wv == 0u) ? loc_off_wv0 : loc_off_wv1;
        const uint32_t n_my = idx1 - idx0;
        uint32_t m_done = 0u;
        for (uint32_t m = 0u; m < n_my && nm < 256u; ++m) {
            const uint32_t pk = meta.tasks[idx0 + m];
            const uint32_t e = pk >> 16, sub0 = ((pk >> 8) & 0xFFu) << sub_sh, nt = pk & 0xFFu;
            lo[m] = uint16_t(tot);
            // Mathematical identity: Top-10 experts per token are distinct, so `count(e) == valid_len` iff expert `e`
            // appears in EVERY token `t in [0, valid_len)` -> occurrence `p` is guaranteed to be token `t = p`!
            if ((meta.exp_off[e + 1u] - meta.exp_off[e]) == valid_len) {
                for (uint32_t t = sub0; t < sub0 + nt; ++t) {
                    const uint16_t *ei = tr[t].exp_id;
                    for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
                        if (ei[k] == e) {
                            dst[tot + (t - sub0)] = {(t << 4) | k, q38_bf16_to_f32(tr[t].wt_bf16[k])};
                            break;
                        }
                    }
                }
            } else {
                lti[nm] = {uint16_t(sub0), uint16_t(sub0 + nt), uint16_t(tot), head[e]};
                head[e] = int16_t(nm++);
                ++n_scan;
            }
            tot += nt;
            m_done = m + 1u;
        }
        lo[m_done] = uint16_t(tot);
    }
    if (n_scan == 0u)
        return;
    FENCE_L1();

    auto push_e = [&](uint32_t e, uint32_t tok_k, uint16_t wb) {
        int16_t idx = head[e];
        if (idx < 0)
            return;
        const uint16_t p = seen[e]++;
        while (idx >= 0) {
            const LocTaskInfo &ti = lti[idx];
            if (p >= ti.sub0 && p < ti.sub1) {
                dst[ti.dst_off + (p - ti.sub0)] = {tok_k, q38_bf16_to_f32(wb)};
                return;
            }
            idx = ti.next;
        }
    };

    const bool par4 = (valid_len >= 256u);
    uint32_t t_b_end = valid_len;
    uint32_t qseq[3]{}, qbuf[3]{};
    if (par4) {
        if (!g_trisc_running) pf_trisc_hw_init_and_start();
        const uint32_t q1 = valid_len >> 2, q2 = valid_len >> 1, q3 = (valid_len * 3u) >> 2;
        t_b_end = q1;
        // 96 KB/TRISC (12,288 hits > 1,024*10 = 10,240 absolute worst-case hits -> impossible to overflow!)
        qbuf[0] = TT_PF_L1_ARENA_ADDR + 0x002000u;
        qbuf[1] = TT_PF_L1_ARENA_ADDR + 0x01A000u;
        qbuf[2] = TT_PF_L1_ARENA_ADDR + 0x032000u;
        qseq[0] = trisc_issue(0u, TT_MM_TRISC_MOE_EXT, tok_rts_addr, head_l1, qbuf[0], q1, q2);
        qseq[1] = trisc_issue(1u, TT_MM_TRISC_MOE_EXT, tok_rts_addr, head_l1, qbuf[1], q2, q3);
        qseq[2] = trisc_issue(2u, TT_MM_TRISC_MOE_EXT, tok_rts_addr, head_l1, qbuf[2], q3, valid_len);
    }
    for (uint32_t t = 0u; t < t_b_end; ++t) {
        const auto *ew = (const uint32_t *)tr[t].exp_id;
        const uint32_t p0 = ew[0], p1 = ew[1], p2 = ew[2], p3 = ew[3], p4 = ew[4];
        const uint32_t e0 = p0 & 0xFFFFu, e1 = p0 >> 16, e2 = p1 & 0xFFFFu, e3 = p1 >> 16;
        const uint32_t e4 = p2 & 0xFFFFu, e5 = p2 >> 16, e6 = p3 & 0xFFFFu, e7 = p3 >> 16;
        const uint32_t e8 = p4 & 0xFFFFu, e9 = p4 >> 16;
        const int32_t h0 = head[e0], h1 = head[e1], h2 = head[e2], h3 = head[e3], h4 = head[e4];
        const int32_t h5 = head[e5], h6 = head[e6], h7 = head[e7], h8 = head[e8], h9 = head[e9];
        if ((h0 & h1 & h2 & h3 & h4 & h5 & h6 & h7 & h8 & h9) < 0)
            continue;
        const uint16_t *wb = tr[t].wt_bf16;
        if (h0 >= 0) push_e(e0, (t << 4) | 0u, wb[0]);
        if (h1 >= 0) push_e(e1, (t << 4) | 1u, wb[1]);
        if (h2 >= 0) push_e(e2, (t << 4) | 2u, wb[2]);
        if (h3 >= 0) push_e(e3, (t << 4) | 3u, wb[3]);
        if (h4 >= 0) push_e(e4, (t << 4) | 4u, wb[4]);
        if (h5 >= 0) push_e(e5, (t << 4) | 5u, wb[5]);
        if (h6 >= 0) push_e(e6, (t << 4) | 6u, wb[6]);
        if (h7 >= 0) push_e(e7, (t << 4) | 7u, wb[7]);
        if (h8 >= 0) push_e(e8, (t << 4) | 8u, wb[8]);
        if (h9 >= 0) push_e(e9, (t << 4) | 9u, wb[9]);
    }
    if (par4) {
        for (uint32_t q = 0u; q < 3u; ++q) {
            trisc_wait(q, qseq[q]);
            FENCE();
            const auto *qb = (const uint32_t *)qbuf[q];
            const uint32_t cnt = qb[0];
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint32_t tok_k = qb[2u + i * 2u];
                const uint32_t e_wb = qb[3u + i * 2u];
                push_e(e_wb >> 16, tok_k, uint16_t(e_wb & 0xFFFFu));
            }
        }
    }
}

// Hardware Tensix `BFP8 -> BFP8` transpose with Dst16b[0..511]/[512..1023] ping-pong (100% UNPACR/PACR overlap!)
[[gnu::noinline]] static void pf_moe_tr_x_hw_bfp8(uint32_t nt, uint32_t n_grp8, uint32_t x_rows_l1,
                                                  uint32_t x_tiled_l1) {
    const uint32_t n_t16 = (n_grp8 + 1u) >> 1;
    const uint32_t grp32_b = 32u * n_t16 * 272u;
    pf_hw_tr_setup(true, 32u * n_t16, true);
    for (uint32_t g32 = 0u; g32 < 5u; ++g32) {
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t kg = g32 * 4u + c;
            pf_hw_tr_block8_bfp8(x_rows_l1 + kg * 144u, 2880u, x_tiled_l1 + g32 * grp32_b, nt, n_t16, 8u, c == 0u,
                                 c == 3u, kg & 1u, kg >= 2u);
        }
    }
    wait_tensix(WAIT_PACK);
    TTI_SETC16(1u, 0u);
}

// Hardware transpose `[nt, 2560]` -> 5 contiguous 32-K-tile BFP8 blocks with Dst16b ping-pong!
[[gnu::noinline]] static void pf_moe_tr_x_hw(uint32_t nt, uint32_t n_grp8, uint32_t x_rows_l1, uint32_t x_tiled_l1) {
    const uint32_t n_t16 = (n_grp8 + 1u) >> 1;
    const uint32_t grp32_b = 32u * n_t16 * 272u;
    pf_hw_tr_setup(true, 32u * n_t16);
    for (uint32_t g32 = 0u; g32 < 5u; ++g32) {
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t kg = g32 * 4u + c;
            pf_hw_tr_block8_bfp8(x_rows_l1 + kg * 256u, 5120u, x_tiled_l1 + g32 * grp32_b, nt, n_t16, 8u, c == 0u,
                                 c == 3u, kg & 1u, kg >= 2u);
        }
    }
    wait_tensix(WAIT_PACK);
    TTI_SETC16(1u, 0u);
}

struct PfMoeChunk {
    const PfRouteEntry *rts;
    uint32_t e;        // the expert's weight slot (PfMoeMeta::slot); exp_off and the routes stay by expert id
    uint32_t wv_off64; // 64B-aligned byte offset >> 6 in swiglu_wave_dram on ch = ch
    uint32_t gl_ro;
    uint32_t nt;
    uint32_t ch;       // ti & 7u
};

struct PfMoeDiag {
    uint32_t c_ext;
    uint32_t c_gath;
    uint32_t c_wait_w;
    uint32_t c_comp;
    uint32_t c_tr_wr;
    uint32_t c_ag_wait;
    uint32_t c_dn_gath;
    uint32_t c_dn_comp;
    uint32_t c_dn_wr;
};
inline PfMoeDiag g_moe_diag{};

[[gnu::noinline]] static void pf_moe_wave_gate_up(const PfLayerDesc &ld, uint32_t wv, uint32_t rts_l1,
                                                  const uint16_t *loc_off, uint32_t x_tok_dram,
                                                  uint32_t swiglu_wave_dram, uint32_t wave_chip_stride,
                                                  bool x_tok_bfp8 = false, bool xtok_in_l1 = false,
                                                  bool swi_fp8 = false) {
    const auto &meta = *(const PfMoeMeta *)TT_PF_L1_SHARED_ADDR;
    const uint32_t w = g_cfg.core_idx;
    const uint32_t idx0 = meta.w_task_off[wv][w], idx1 = meta.w_task_off[wv][w + 1u];
    const uint32_t n_my = idx1 - idx0;
    if (n_my == 0u)
        return;

    const uint32_t w_stg[3] = {
        TT_PF_L1_ARENA_ADDR + 0x000000u,
        TT_PF_L1_ARENA_ADDR + 0x00C000u,
        TT_PF_L1_ARENA_ADDR + 0x018000u,
    }; // 3 x 48 KB = 144 KB (TRISC0 `w_free` synchronized!)
    const uint32_t wt_l1 = TT_PF_L1_ARENA_ADDR + 0x024000u;     // 8 KB: 2 halves x 4 KB
    const uint32_t swi_st[2] = {
        TT_PF_L1_ARENA_ADDR + 0x026000u,                        // 40 KB double-buffered tile-contiguous BF16 swiglu!
        TT_PF_L1_ARENA_ADDR + 0x030000u,                        // 40 KB (ends 0x03A000!)
    };
    const uint32_t x_tiled0 = TT_PF_L1_ARENA_ADDR + 0x03A000u;  // 174,080 B (0x03A000..0x064800)
    const uint32_t x_tiled1 = TT_PF_L1_ARENA_ADDR + 0x064800u;  // 174,080 B (0x064800..0x08F000)
    const uint32_t x_rows = (g_cfg.num_chips == 4u && g_cfg.num_cores == TT_PF_MAX_CORES)
                                ? (TT_PF_L1_ARENA_ADDR + 0x08F000u)
                                : (TT_PF_L1_ARENA_ADDR + 0x064800u); // 4ch 120c: <=0x0E9000 < 0x0F5000; ttsim/1ch: <=0x0B4800 < 0x0D4000!

    const uint32_t dst_chip_base = swiglu_wave_dram + g_cfg.chip_idx * wave_chip_stride;
    const uint32_t sub_sh = (g_cfg.num_chips == 4u && g_cfg.num_cores == TT_PF_MAX_CORES) ? 7u : 6u;
    const uint32_t x_row_b = x_tok_bfp8 ? 2880u : 5120u;

    // Store chunks[<=256] at kMoeL1TokRtsOff (0x100000..0x101800, strictly below kMoeL1XtokOff = 0x104000!)
    auto *chunks = (PfMoeChunk *)(TT_PF_L1_ARENA_ADDR + kMoeL1TokRtsOff);
    uint32_t n_ck = 0u;
    for (uint32_t m = 0u; m < n_my && n_ck < 256u; ++m) {
        const uint32_t ti = idx0 + m, pk = meta.tasks[ti], wvp = uint32_t(meta.task_wv_ro[ti]);
        const uint32_t e = pk >> 16, sub0 = ((pk >> 8) & 0xFFu) << sub_sh, nt = pk & 0xFFu;
        const auto *e_rts = (const PfRouteEntry *)(rts_l1 + loc_off[m] * sizeof(PfRouteEntry));
        chunks[n_ck++] = {e_rts, q38_slot_of(meta.slot, e), wvp & 0x1FFFu, meta.exp_off[e] + sub0, nt, wvp >> 13};
    }
    if (n_ck == 0u)
        return;

    auto issue_x_rows = [&](const PfMoeChunk &ck, uint32_t r0, uint32_t r1, uint32_t dst_off_r = 0u) {
        uint32_t infl = 0u;
        for (uint32_t r = r0; r < r1; ++r) {
            const uint32_t tok = ck.rts[r].tok_id >> 4;
            const uint32_t dst_r = x_rows + (r - dst_off_r) * x_row_b;
            if (xtok_in_l1) {
                const uint32_t slot = (tok * 69906u) >> 23;
                const uint32_t own = tok - slot * 120u;
                if (own >= g_cfg.num_cores || slot >= 35u) continue;
                const uint32_t src_l1 = TT_PF_L1_ARENA_ADDR + kMoeL1XtokOff + slot * 2880u;
                if (own == w) {
                    auto *dp = (uint32_t *)dst_r;
                    const auto *sp = (const uint32_t *)src_l1;
                    for (uint32_t u = 0u; u < 720u; ++u) dp[u] = sp[u];
                } else {
                    noc_read_async(g_cfg.core_coords[own], src_l1, dst_r, 2880u, ID_AUX0, (w + r) & 3u);
                    if (++infl == 4u && r + 1u < r1) { noc_wait_id(NOC0_BASE, ID_AUX0); infl = 0u; }
                }
            } else {
                noc_read_async(g_cfg.dram_noc0[tok & 7u], x_tok_dram + (tok >> 3) * x_row_b, dst_r, x_row_b, ID_AUX0,
                               (w + r) & 3u);
                if (++infl == 8u && r + 1u < r1) { noc_wait_id(NOC0_BASE, ID_AUX0); infl = 0u; }
            }
        }
    };

    // Prefetch ALL <= 128 rows for BFP8 x_tok (or <= 64 for BF16) of chunk 0!
    const uint32_t nt0_init = x_tok_bfp8 ? chunks[0].nt : ((chunks[0].nt > 64u) ? 64u : chunks[0].nt);
    uint32_t pf_done = 0u;
    {
        const uint32_t tg0 = wall_clock_lo();
        issue_x_rows(chunks[0], 0u, nt0_init, 0u);
        pf_done = nt0_init;
        g_moe_diag.c_gath += wall_clock_lo() - tg0;
    }

    for (uint32_t ci = 0u; ci < n_ck; ++ci) {
        const PfMoeChunk &ck = chunks[ci];
        const uint32_t e = ck.e, nt = ck.nt;
        const uint32_t nt0 = (nt > 64u) ? 64u : nt, nt1 = (nt > 64u) ? (nt - 64u) : 0u;
        const uint32_t g8_0 = (nt0 + 7u) >> 3, g8_1 = (nt1 > 0u) ? ((nt1 + 7u) >> 3) : 0u;
        const uint32_t t16_0 = (g8_0 + 1u) >> 1;
        const uint32_t o_sl = ci & 1u, cur_swi = swi_st[o_sl];
        const uint32_t wr_id = o_sl ? ID_OUT_WR : (ID_OUT_WR - 1u);

        const uint32_t tg0 = wall_clock_lo();
        pf_moe_fetch_gu_pair(ld, e, 0u, w_stg[0], 0u, w & 3u);
        pf_moe_fetch_gu_pair(ld, e, 1u, w_stg[1], 1u, (w + 1u) & 3u);

        const uint32_t need_pf = x_tok_bfp8 ? nt : nt0;
        if (pf_done < need_pf) {
            noc_wait_id(NOC0_BASE, ID_AUX0);
            issue_x_rows(ck, pf_done, need_pf, 0u);
        }
        noc_wait_id(NOC0_BASE, ID_AUX0);
        if (x_tok_bfp8) {
            pf_moe_tr_x_hw_bfp8(nt0, g8_0, x_rows, x_tiled0);
            if (nt1 > 0u) pf_moe_tr_x_hw_bfp8(nt1, g8_1, x_rows + 64u * 2880u, x_tiled1);
        } else {
            pf_moe_tr_x_hw(nt0, g8_0, x_rows, x_tiled0);
            if (nt1 > 0u) {
                issue_x_rows(ck, 64u, nt, 64u);
                noc_wait_id(NOC0_BASE, ID_AUX0);
                pf_moe_tr_x_hw(nt1, g8_1, x_rows, x_tiled1);
            }
        }

        auto fill_wt = [&](uint32_t dst_wt, uint32_t r_off, uint32_t nr, uint32_t np) {
            auto *wf = (uint32_t *)dst_wt;
            const float wt_scale = swi_fp8 ? 64.0f : 1.0f;
            for (uint32_t r = 0u; r < nr; ++r) {
                const uint32_t wb = q38_f32_to_u32(ck.rts[r_off + r].weight * wt_scale);
                uint32_t *wr = wf + r * 16u;
                wr[0] = wr[1] = wr[2] = wr[3] = wr[4] = wr[5] = wr[6] = wr[7] = wb;
                wr[8] = wr[9] = wr[10] = wr[11] = wr[12] = wr[13] = wr[14] = wr[15] = wb;
            }
            for (uint32_t r = nr; r < np; ++r) {
                uint32_t *wr = wf + r * 16u;
                wr[0] = wr[1] = wr[2] = wr[3] = wr[4] = wr[5] = wr[6] = wr[7] = 0u;
                wr[8] = wr[9] = wr[10] = wr[11] = wr[12] = wr[13] = wr[14] = wr[15] = 0u;
            }
        };
        fill_wt(wt_l1, 0u, nt0, g8_0 << 3);
        if (nt1 > 0u) fill_wt(wt_l1 + 4096u, 64u, nt1, g8_1 << 3);
        FENCE_L1();
        if (ci >= 2u) noc_wait_id(NOC1_BASE, wr_id);
        g_moe_diag.c_gath += wall_clock_lo() - tg0;

        pf_done = 0u;
        pf_bfp4_setup_trisc_cfg(x_tiled0, g8_0, wt_l1, nt, true, swi_fp8);
        volatile TtMmSync &sync = *(volatile TtMmSync *)TT_MM_SYNC_ADDR;
        sync.w_ready.value = 0u;
        sync.w_free[0].value = 0u;
        FENCE_L1();
        const uint32_t s_init = trisc_issue(0u, TT_MM_TRISC_MOE_INIT, 2u, t16_0 * 256u); // SEM_EMPTY=2 Dst ping-pong!
        trisc_wait(0u, s_init);
        const uint32_t gu_nt = nt | (swi_fp8 ? (1u << 16) : 0u);
        const uint32_t s0 = trisc_issue(0u, TT_MM_TRISC_MOE_GU, x_tiled0, w_stg[0], cur_swi, gu_nt, x_tiled1);
        const uint32_t s1 = trisc_issue(1u, TT_MM_TRISC_MOE_GU, x_tiled0, w_stg[0], cur_swi, gu_nt, x_tiled1);
        const uint32_t s2 = trisc_issue(2u, TT_MM_TRISC_MOE_GU, x_tiled0, w_stg[0], cur_swi, gu_nt, x_tiled1);

        const uint32_t nxt_nt0 = (ci + 1u < n_ck)
                                     ? (x_tok_bfp8 ? chunks[ci + 1u].nt : ((chunks[ci + 1u].nt > 64u) ? 64u : chunks[ci + 1u].nt))
                                     : 0u;
        const uint32_t pf_step = 16u;
        const uint32_t t_tr0 = wall_clock_lo();
        for (uint32_t s = 0u; s < 10u; ++s) {
            const uint32_t slot = s % 3u;
            const uint32_t tw0 = wall_clock_lo();
            noc_wait_id(NOC0_BASE, slot);
            g_moe_diag.c_wait_w += wall_clock_lo() - tw0;
            sync.w_ready.value = s + 1u;
            FENCE();
            if (s + 2u < 10u) {
                const uint32_t nsl = (s + 2u) % 3u;
                while (s >= 1u && sync.w_free[0].value < s) FENCE();
                pf_moe_fetch_gu_pair(ld, e, s + 2u, w_stg[nsl], nsl, (w + s) & 3u);
            }
            if (ci + 1u < n_ck && pf_done < nxt_nt0) {
                noc_wait_id(NOC0_BASE, ID_AUX0);
                const uint32_t rem = nxt_nt0 - pf_done;
                const uint32_t take = (rem < pf_step) ? rem : pf_step;
                issue_x_rows(chunks[ci + 1u], pf_done, pf_done + take, 0u);
                pf_done += take;
            }
        }
        trisc_wait(0u, s0);
        trisc_wait(1u, s1);
        trisc_wait(2u, s2);
        sync.w_ready.value = 0u;
        sync.w_free[0].value = 0u;
        g_moe_diag.c_comp += wall_clock_lo() - t_tr0;
        const uint32_t tr0 = wall_clock_lo();
        FENCE();
        const uint32_t tot_b = pf_moe_swi_hb(g8_0, swi_fp8) + pf_moe_swi_hb(g8_1, swi_fp8);
        const uint32_t wv_mul = swi_fp8 ? 1280u : 2560u;
        noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[ck.ch], dst_chip_base + ck.wv_off64 * wv_mul, cur_swi, tot_b,
                             wr_id, (w + ci) & 3u);
        g_moe_diag.c_tr_wr += wall_clock_lo() - tr0;
    }
    if (swi_fp8) { cfg(71u, 0u); cfg(18u, 1u); }
    noc_wait_id(NOC1_BASE, ID_OUT_WR);
    noc_wait_id(NOC1_BASE, ID_OUT_WR - 1u);
}

[[gnu::noinline]] static void pf_moe_wave_down_proj(const PfLayerDesc &ld, uint32_t wv, uint32_t rts_l1,
                                                    const uint16_t *loc_off, uint32_t swiglu_wave_dram,
                                                    uint32_t wave_chip_stride, uint32_t parts_dram,
                                                    bool scatter_by_tok_k = false, bool use_l1_parts = false,
                                                    bool swi_fp8 = false) {
    const auto &meta = *(const PfMoeMeta *)TT_PF_L1_SHARED_ADDR;
    const uint32_t w = g_cfg.core_idx, nw = g_cfg.num_cores;
    const uint32_t idx0 = meta.w_task_off[wv][w], idx1 = meta.w_task_off[wv][w + 1u];
    const uint32_t n_my = idx1 - idx0;
    if (n_my == 0u)
        return;

    const uint32_t nc = g_cfg.num_chips;
    const uint32_t blocks = 160u / nc, blk_per_ch = (blocks + 7u) >> 3;
    const uint32_t dn_k = nc * TT_Q38_MOE_INTER_CHIP, dn_k_tiles = dn_k >> 4;
    const uint32_t dn_sb = (dn_k * 9u + 63u) & ~63u;
    const uint32_t out_row_bytes = blocks * 32u;

    constexpr uint32_t kDnSlot = 6144u;
    const uint32_t w_ring = TT_PF_L1_ARENA_ADDR + 0x000000u;    // 8 x 6144 B = 48 KB
    // Double-buffered direct BF16 `x_slot[2]` when !swi_fp8, OR single-buffered BF16 `x_bf` + double-buffered FP8 `x_fp8[2]`!
    const uint32_t x_bf0 = TT_PF_L1_ARENA_ADDR + 0x00C000u;
    const uint32_t x_bf1 = x_bf0 + ((nc == 1u) ? 0x005000u : 0x014000u);
    const uint32_t x_slot_rd[2] = {
        swi_fp8 ? (TT_PF_L1_ARENA_ADDR + ((nc == 1u) ? 0x012000u : 0x034000u)) : x_bf0,
        swi_fp8 ? (TT_PF_L1_ARENA_ADDR + ((nc == 1u) ? 0x015000u : 0x048000u))
                : (TT_PF_L1_ARENA_ADDR + ((nc == 1u) ? 0x012000u : 0x034000u)),
    };
    const uint32_t rd_h1_off = swi_fp8 ? ((nc == 1u) ? 0x002800u : 0x00A000u)
                                       : ((nc == 1u) ? 0x005000u : 0x014000u);
    const uint32_t out_st = TT_PF_L1_ARENA_ADDR + ((nc == 1u) ? 0x018000u : 0x102000u); // 4ch: 0x142000..0x16A000!
    const uint32_t out_rm = TT_PF_L1_ARENA_ADDR + ((nc == 1u) ? 0x068000u : 0x05C000u); // 4ch: 160 KB -> 0x084000
    const uint32_t parts_l1 = TT_PF_L1_ARENA_ADDR + 0x084000u;                          // 4ch: 400 KB -> 0x0E8000!
    const uint32_t parts_l1_hi = TT_PF_L1_ARENA_ADDR + 0x0E8000u;                       // 4ch: 51.2 KB -> 0x0F4800 < 0x0F5000!

    const uint32_t sub_sh = (nc == 4u && nw == TT_PF_MAX_CORES) ? 7u : 6u;
    auto *chunks = (PfMoeChunk *)(TT_PF_L1_ARENA_ADDR + kMoeL1TokRtsOff);
    uint32_t n_ck = 0u;
    for (uint32_t m = 0u; m < n_my && n_ck < 256u; ++m) {
        const uint32_t ti = idx0 + m, pk = meta.tasks[ti], wvp = uint32_t(meta.task_wv_ro[ti]);
        const uint32_t e = pk >> 16, sub0 = ((pk >> 8) & 0xFFu) << sub_sh, nt = pk & 0xFFu;
        const auto *e_rts = (const PfRouteEntry *)(rts_l1 + loc_off[m] * sizeof(PfRouteEntry));
        chunks[n_ck++] = {e_rts, q38_slot_of(meta.slot, e), wvp & 0x1FFFu, meta.exp_off[e] + sub0, nt, wvp >> 13};
    }
    if (n_ck == 0u)
        return;

    const uint32_t wv_mul = swi_fp8 ? 1280u : 2560u;
    auto issue_sw_chunk = [&](const PfMoeChunk &ck, uint32_t dst_slot, uint32_t id) {
        const uint32_t nt = ck.nt;
        const uint32_t nt0 = (nt > 64u) ? 64u : nt, nt1 = (nt > 64u) ? (nt - 64u) : 0u;
        const uint32_t g8_0 = (nt0 + 7u) >> 3, g8_1 = nt1 ? ((nt1 + 7u) >> 3) : 0u;
        const uint32_t hb0 = pf_moe_swi_hb(g8_0, swi_fp8), hb1 = pf_moe_swi_hb(g8_1, swi_fp8);
        const uint32_t off_b = ck.wv_off64 * wv_mul;
        for (uint32_t c = 0u; c < nc; ++c) {
            const uint32_t base = swiglu_wave_dram + c * wave_chip_stride + off_b;
            noc_read_chunked(g_cfg.dram_noc0[ck.ch], base, dst_slot + c * hb0, hb0, id, (w + c) & 3u);
            if (hb1)
                noc_read_chunked(g_cfg.dram_noc0[ck.ch], base + hb0, dst_slot + rd_h1_off + c * hb1, hb1, id,
                                 (w + c + 1u) & 3u);
        }
    };

    issue_sw_chunk(chunks[0], x_slot_rd[0], ID_AUX0);
    const uint32_t n_h5 = out_row_bytes / 640u; // 2 on 4ch (640B halves), 8 on 1ch!
    auto scatter_range = [&](const PfMoeChunk &sck, uint32_t i_lo, uint32_t i_hi, uint32_t &infl_l1,
                             uint32_t &infl_dr) {
        for (uint32_t i = i_lo; i < i_hi; ++i) {
            if (scatter_by_tok_k) {
                const uint32_t tk = sck.rts[i].tok_id;
                const uint32_t tok = tk >> 4, k = tk & 15u, dch = tok & 7u, gm = tok >> 6, lr = tok & 63u;
                for (uint32_t h = 0u; h < n_h5; ++h) {
                    const uint32_t tk_id = gm * n_h5 + h;
                    const uint32_t src_a = out_rm + i * out_row_bytes + h * 640u;
                    if (use_l1_parts && (tk_id < nw || (tk_id < nw + 8u && nw >= 64u))) {
                        const uint32_t own_c = (tk_id < nw) ? tk_id : ((tk_id - nw) * 8u + (lr >> 3));
                        const uint32_t dl1 = (tk_id < nw) ? (parts_l1 + (lr * TT_Q38_TOP_K + k) * 640u)
                                                          : (parts_l1_hi + ((lr & 7u) * TT_Q38_TOP_K + k) * 640u);
                        if (own_c == w) {
                            auto *dp = (uint32_t *)dl1;
                            const auto *sp = (const uint32_t *)src_a;
                            for (uint32_t u = 0u; u < 160u; ++u) dp[u] = sp[u];
                        } else {
                            noc_write_async_on(NOC0_BASE, g_cfg.core_coords[own_c], dl1, src_a, 640u, ID_UNI, true,
                                               (w + i + h) & 3u);
                            if (++infl_l1 == 8u) { noc_wait_id(NOC0_BASE, ID_UNI); infl_l1 = 0u; }
                        }
                    } else {
                        const uint32_t doff = (((tok >> 3) * n_h5 + h) * TT_Q38_TOP_K + k) * 640u;
                        noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[dch], parts_dram + doff, src_a, 640u, ID_OUT_WR,
                                           true, (w + i + h) & 3u);
                        if (++infl_dr == 8u) { noc_wait_id(NOC1_BASE, ID_OUT_WR); infl_dr = 0u; }
                    }
                }
            } else {
                const uint32_t gr = sck.gl_ro + i;
                noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[gr & 7u], parts_dram + (gr >> 3) * out_row_bytes,
                                   out_rm + i * out_row_bytes, out_row_bytes, ID_OUT_WR, true, (w + i) & 3u);
                if (++infl_dr == 8u && i + 1u < sck.nt) { noc_wait_id(NOC1_BASE, ID_OUT_WR); infl_dr = 0u; }
            }
        }
    };

    for (uint32_t ci = 0u; ci < n_ck; ++ci) {
        const PfMoeChunk &ck = chunks[ci];
        const uint32_t e = ck.e, nt = ck.nt, x_sl = ci & 1u;
        const uint32_t cur_rd = x_slot_rd[x_sl];
        const uint32_t cur_x0 = swi_fp8 ? x_bf0 : cur_rd;
        const uint32_t cur_x1 = swi_fp8 ? x_bf1 : (cur_rd + rd_h1_off);
        const uint32_t nt0 = (nt > 64u) ? 64u : nt, nt1 = (nt > 64u) ? (nt - 64u) : 0u;
        const uint32_t g8_0 = (nt0 + 7u) >> 3, g8_1 = (nt1 > 0u) ? ((nt1 + 7u) >> 3) : 0u;
        const uint32_t pad0 = g8_0 << 3, pad1 = g8_1 << 3;
        const uint32_t ks0 = pad0 * 32u, ks1 = pad1 * 32u;

        const uint32_t td0 = wall_clock_lo();
        for (uint32_t j = 0u; j < 4u && j < blocks; ++j) {
            pf_moe_fetch_dn_blk(ld, e, j, blk_per_ch, dn_sb, w_ring + j * kDnSlot, j, w & 3u);
        }
        noc_wait_id(NOC0_BASE, x_sl ? ID_AUX1 : ID_AUX0);
        if (ci + 1u < n_ck) issue_sw_chunk(chunks[ci + 1u], x_slot_rd[x_sl ^ 1u], x_sl ? ID_AUX0 : ID_AUX1);
        if (swi_fp8) {
            pf_moe_unpack_fp8_to_bf16(cur_rd, cur_x0, dn_k_tiles * pad0);
            if (nt1 > 0u) pf_moe_unpack_fp8_to_bf16(cur_rd + rd_h1_off, cur_x1, dn_k_tiles * pad1);
        }
        const uint32_t td1 = wall_clock_lo();
        g_moe_diag.c_dn_gath += td1 - td0;

        pf_bfp4_setup_trisc_cfg(cur_x0, g8_0, 0u, 0u, false);
        volatile TtMmSync &sync = *(volatile TtMmSync *)TT_MM_SYNC_ADDR;
        sync.w_ready.value = 0u;
        sync.w_free[0].value = 0u;
        FENCE_L1();
        const uint32_t s_init = trisc_issue(0u, TT_MM_TRISC_MOE_INIT, 2u, g8_0 * 128u);
        trisc_wait(0u, s_init);
        const uint32_t pdims = (blocks << 16) | (dn_k_tiles << 8) | nt;
        const uint32_t s0 = trisc_issue(0u, TT_MM_TRISC_MOE_DN, cur_x0, w_ring, out_st, pdims, cur_x1);
        const uint32_t s1 = trisc_issue(1u, TT_MM_TRISC_MOE_DN, cur_x0, w_ring, out_st, pdims, cur_x1);
        const uint32_t s2 = trisc_issue(2u, TT_MM_TRISC_MOE_DN, cur_x0, w_ring, out_st, pdims, cur_x1);

        // Hide previous chunk's `out_rm -> parts_l1` peer-L1 scatter (`dw`) 100% behind THIS chunk's `TRISC0/1/2` `down_proj`!
        uint32_t p_done = 0u, p_nt = (ci > 0u) ? chunks[ci - 1u].nt : 0u;
        uint32_t p_il1 = 0u, p_idr = 0u;
        const uint32_t p_step = (p_nt + blocks - 1u) / blocks;
        for (uint32_t blk = 0u; blk < blocks; ++blk) {
            const uint32_t id = blk & 3u;
            noc_wait_id(NOC0_BASE, id);
            sync.w_ready.value = blk + 1u;
            FENCE();
            if (blk + 4u < blocks) {
                const uint32_t nb = blk + 4u;
                while (blk >= 4u && sync.w_free[0].value < blk - 3u) FENCE();
                pf_moe_fetch_dn_blk(ld, e, nb, blk_per_ch, dn_sb, w_ring + (nb & 7u) * kDnSlot, id, (w + nb) & 3u);
            }
            if (p_done < p_nt) {
                const uint32_t nxt = (p_done + p_step < p_nt) ? (p_done + p_step) : p_nt;
                scatter_range(chunks[ci - 1u], p_done, nxt, p_il1, p_idr);
                p_done = nxt;
            }
        }
        if (p_done < p_nt) scatter_range(chunks[ci - 1u], p_done, p_nt, p_il1, p_idr);
        trisc_wait(0u, s0);
        trisc_wait(1u, s1);
        trisc_wait(2u, s2);
        sync.w_ready.value = 0u;
        sync.w_free[0].value = 0u;
        const uint32_t td2 = wall_clock_lo();
        g_moe_diag.c_dn_comp += td2 - td1;

        if (ci > 0u) {
            noc_wait_id(NOC0_BASE, ID_UNI);
            noc_wait_id(NOC1_BASE, ID_OUT_WR);
        }
        pf_hw_tr_setup(false);
        const uint32_t b_step = (blocks <= 64u) ? blocks : 64u;
        uint32_t tr_step = 0u;
        auto tr_out_half = [&](uint32_t st_base, uint32_t rm_base, uint32_t nr, uint32_t ks) {
            for (uint32_t b0 = 0u; b0 < blocks; b0 += b_step) {
                const uint32_t nb = (blocks - b0 < b_step) ? (blocks - b0) : b_step;
                for (uint32_t r0 = 0u; r0 < nr; r0 += 8u, ++tr_step) {
                    const uint32_t take_r = (nr - r0 < 8u) ? (nr - r0) : 8u;
                    pf_hw_tr_block8(st_base + b0 * ks + r0 * 32u, ks, rm_base + r0 * out_row_bytes + b0 * 32u,
                                    out_row_bytes, nb, take_r, 0u, tr_step & 1u, tr_step >= 2u);
                }
            }
        };
        tr_out_half(out_st, out_rm, nt0, ks0);
        if (nt1 > 0u) tr_out_half(out_st + blocks * ks0, out_rm + 64u * out_row_bytes, nt1, ks1);
        wait_tensix(WAIT_PACK);
        TTI_SETC16(1u, 0u);
        FENCE();
        g_moe_diag.c_dn_wr += wall_clock_lo() - td2;
    }
    // Scatter final chunk's `out_rm`!
    {
        const uint32_t td_last = wall_clock_lo();
        uint32_t il1 = 0u, idr = 0u;
        scatter_range(chunks[n_ck - 1u], 0u, chunks[n_ck - 1u].nt, il1, idr);
        noc_wait_id(NOC0_BASE, ID_UNI);
        noc_wait_id(NOC1_BASE, ID_OUT_WR);
        g_moe_diag.c_dn_wr += wall_clock_lo() - td_last;
    }
}

[[gnu::noinline]] static void pf_run_moe_routed_4wave(const PfLayerDesc &ld, uint32_t seq_len, uint32_t valid_len,
                                                      uint32_t x_tok_dram, uint32_t aux_base, uint32_t &cyc_gu,
                                                      uint32_t &cyc_dn, bool scatter_by_tok_k = false,
                                                      bool x_tok_bfp8 = false, uint32_t x_act_for_l1 = 0u,
                                                      uint32_t *xt_cyc = nullptr, bool use_l1_parts = false,
                                                      bool swi_fp8 = false, uint32_t sh_ag_seq = 0u,
                                                      uint32_t sh_sub_in = 0u, uint32_t sh_rs_src = 0u,
                                                      uint32_t *sh_dn_cyc = nullptr) {
    const auto &meta = *(const PfMoeMeta *)TT_PF_L1_SHARED_ADDR;
    const uint32_t parts_dram = aux_base + kMoePartsOff;

    const uint32_t wave_stride0 = meta.wave_n_rows[0] ? meta.wave_n_rows[0] : 64u;
    const uint32_t wave_base0 = aux_base + kMoeSwigluOff;

    const uint32_t rts_l1 = (g_cfg.num_chips == 4u && g_cfg.num_cores == TT_PF_MAX_CORES)
                                ? (TT_PF_L1_ARENA_ADDR + 0x0F5000u)
                                : (TT_PF_L1_ARENA_ADDR + 0x0D4000u);
    uint16_t loc_off_wv0[257]{}, loc_off_wv1[257]{};
    const uint32_t te0 = wall_clock_lo();
    pf_moe_extract_both_waves(valid_len, rts_l1, loc_off_wv0, loc_off_wv1);
    g_moe_diag.c_ext += wall_clock_lo() - te0;

    // Barrier so ALL 120 cores finish reading `tok_routes` (0x140000..0x170000) before peer-L1 `x_tok` overwrites 0x144000!
    // Also wait async `sh_ag` (already finished behind pure-L1 `ext`!) so ERISC1 is 100% idle before `gu`!
    const bool use_l1_xtok = (x_act_for_l1 != 0u) && x_tok_bfp8 && (g_cfg.num_chips == 4u) &&
                             (g_cfg.num_cores == TT_PF_MAX_CORES) && (valid_len <= 4096u);
    if (use_l1_xtok) {
        pf_sync_chip();
        const uint32_t tx0 = wall_clock_lo();
        pf_xact_to_xtok(seq_len, valid_len, x_act_for_l1, x_tok_dram, true, true);
        if (xt_cyc) *xt_cyc += wall_clock_lo() - tx0;
    }
    if (sh_ag_seq != 0u) pf_eth_dram8_wait(sh_ag_seq);
    if (sh_sub_in != 0u && g_cfg.num_chips > 1u) pf_sync_chip();

    const uint32_t t0 = wall_clock_lo();
    pf_moe_wave_gate_up(ld, 0u, rts_l1, loc_off_wv0, x_tok_dram, wave_base0, wave_stride0, x_tok_bfp8, use_l1_xtok,
                        swi_fp8);
    pf_sync_chip();
    const uint32_t t_ag0 = wall_clock_lo();
    // Overlap tiny 0.4 MB `sh_dn` (`sc.sub_in_addr` -> `sc.rs_src_addr`) inside 15.5 ms `gu_ag` (`kMoeSwigluOff`, disjoint!)
    uint32_t gu_ag_seq = 0u;
    if (meta.wave_n_rows[0] > 0u && g_cfg.num_chips > 1u) {
        gu_ag_seq = pf_eth_dram8_start(wave_base0 + g_cfg.chip_idx * wave_stride0, wave_base0, wave_stride0, false);
    }
    uint32_t c_sh_dn = 0u;
    if (sh_sub_in != 0u) {
        const uint32_t tsd0 = wall_clock_lo();
        const uint32_t sh_ph = (ld.sh_wfmt == TT_MM_FMT_BF16) ? 2u : 1u;
        pf_run_trisc_mm(seq_len >> 6, g_cfg.num_chips * 10u, 40u / g_cfg.num_chips, 10u, ld.sh_wfmt, sh_ph, sh_sub_in,
                        ld.sh_dn_mm_addr, sh_rs_src, 1u | 32u, true, true);
        g_brisc_tensix_dirty = false;
        c_sh_dn = wall_clock_lo() - tsd0;
        if (sh_dn_cyc) *sh_dn_cyc += c_sh_dn;
    }
    if (gu_ag_seq != 0u) {
        pf_eth_dram8_wait(gu_ag_seq);
    }
    if (meta.wave_n_rows[0] > 0u && g_cfg.num_chips > 1u) {
        pf_sync_chip();
    }
    const uint32_t t1 = wall_clock_lo();
    const uint32_t ag_tot = t1 - t_ag0;
    g_moe_diag.c_ag_wait = (ag_tot > c_sh_dn) ? (ag_tot - c_sh_dn) : 0u;
    cyc_gu += (t_ag0 - t0) + (use_l1_xtok ? 0u : (t0 - te0));

    pf_moe_wave_down_proj(ld, 0u, rts_l1, loc_off_wv0, wave_base0, wave_stride0, parts_dram, scatter_by_tok_k,
                          use_l1_parts, swi_fp8);
    pf_sync_chip();
    cyc_dn += wall_clock_lo() - t1;
}

} // namespace q38pf
