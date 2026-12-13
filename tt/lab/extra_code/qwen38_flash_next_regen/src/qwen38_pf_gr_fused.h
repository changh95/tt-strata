// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Fused In-L1 Single-Pass Gated-Residual (`src/qwen38_pf_gr_fused.h`):
// - Maps 120 cores as 3 M-groups x 40 `gn` cols (`10x4` hardware mcast rects!); supports 8-core `ttsim` (`1 x 8 x 5 gn`)!
// - Keeps `H_res` (192 KB), `norm_res` (104 KB), `act` (240 KB), `gr_up` (102 KB) 100% IN L1 -> deletes 5.55 GB DRAM + 192 MM setups!
#pragma once

#include "qwen38_pf_gr_p1.h"

namespace q38pf {

struct PfGrDiag {
    uint32_t c_p1, c_mm, c_p5_sf, c_p5_ag;
    uint32_t sub[10]; // [0]=hc [1]=p1 [2]=inv [3]=p2 [4]=dn [5]=p3 [6]=mc [7]=up [8]=p5 [9]=ag
};
inline PfGrDiag g_gr_diag{};
inline uint32_t g_gr_act_seq = 1u;

[[gnu::noinline]] static void pf_run_local_l1_mm(uint32_t m_blks, uint32_t n_blks, uint32_t k_faces, uint32_t a_l1,
                                                 uint32_t w_l1, uint32_t o_l1, uint32_t out_mode,
                                                 bool need_setup = true) {
    if (m_blks == 0u || n_blks == 0u) return;
    TtMmDesc mm{};
    mm.m_blocks = mm.m_count = mm.mb = m_blks;
    mm.n_blocks = mm.n_count = mm.nb = n_blks;
    mm.k_faces = mm.step_faces = k_faces;
    mm.m_macros = 1u;
    mm.n_macros = 1u;
    mm.w_format = TT_MM_FMT_BFP8;
    mm.phases = 1u;
    mm.w_block_bytes = k_faces * 1088u;
    mm.a_slots = a_l1;
    mm.w_slots = w_l1;
    mm.partials = o_l1;
    mm.stages = o_l1;
    mm.out_mode = out_mode;
    auto *dst_d = (volatile uint32_t *)TT_MM_DESC_ADDR;
    const auto *src_d = (const uint32_t *)&mm;
    for (uint32_t i = 0u; i < sizeof(TtMmDesc) / 4u; ++i) dst_d[i] = src_d[i];
    FENCE_L1();
    if (!g_trisc_running) pf_trisc_hw_init_and_start();
    uint32_t s[3];
    if (need_setup) {
        for (uint32_t t = 0u; t < 3u; ++t) s[t] = trisc_issue(t, TT_MM_TRISC_SETUP);
        for (uint32_t t = 0u; t < 3u; ++t) trisc_wait(t, s[t]);
        pf_mm_restore_tensix_cfg(mm);
    } else {
        wait_tensix(WAIT_UNPACK1);
        set_base_cfg(L1Base::Unpack1, mm.a_slots);
        (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack1) * 4u);
        FENCE();
    }
    // Reserved single-core tag 0xFFF: keeps `g_mm_run_seq` 100% lockstep across all cores for any `sm` and disjoint from `pf_run_trisc_mm`!
    constexpr uint32_t seq = 0xFFFu;
    volatile TtMmSync &sync = *(volatile TtMmSync *)TT_MM_SYNC_ADDR;
    sync.a_ready.value = mm_tag(seq, 1u);
    sync.w_ready.value = mm_tag(seq, 1u);
    sync.stages_free.value = mm_tag(seq, 1u);
    FENCE_L1();
    const uint32_t si = trisc_issue(0u, 3u);
    trisc_wait(0u, si);
    for (uint32_t t = 0u; t < 3u; ++t) s[t] = trisc_issue(t, TT_MM_TRISC_RUN, seq, 0u, 1u, 0u);
    for (uint32_t t = 0u; t < 3u; ++t) trisc_wait(t, s[t]);
    g_brisc_tensix_dirty = false;
    FENCE();
}

static inline void pf_gr_mcast_group(uint32_t src_l1, uint32_t dst_l1, uint32_t bytes, uint32_t flag_src,
                                     uint32_t flag_dst) {
    FENCE_L1();
    noc_mcast_setup(NOC0_BASE, g_cfg.cast_reserve);
    for (uint32_t r = 0u; r < 2u; ++r) {
        if (!g_cfg.gr_rect[r]) continue;
        for (uint32_t off = 0u; off < bytes; off += 16384u) {
            const uint32_t rem = bytes - off;
            noc_mcast_send(NOC0_BASE, g_cfg.gr_rect[r], src_l1 + off, dst_l1 + off, rem < 16384u ? rem : 16384u);
        }
        // Trailing FIFO flag on the exact same NoC0 path guarantees ALL receivers wrote `dst_l1` before proceeding!
        if (flag_src != 0u)
            noc_mcast_send(NOC0_BASE, g_cfg.gr_rect[r], flag_src, flag_dst, 16u);
    }
    if (flag_src != 0u) noc_wait_wr_sent(NOC0_BASE, ID_CAST);
}

[[gnu::noinline]] static void pf_gr_phase3_ctrl_silu(const PfGrDesc &gr, const PfScratchDesc &sc, uint32_t seq_len,
                                                     uint32_t save_inj_addr, uint32_t save_coeff_addr);

[[gnu::noinline]] static void pf_run_gr_fused(const PfGrDesc &gr, const PfScratchDesc &sc, uint32_t seq_len,
                                              uint32_t valid_len, bool has_prev_out, bool prev_is_rs,
                                              bool prev_is_moe_640, uint32_t prev_coeff_addr, uint32_t save_coeff_addr,
                                              bool out_bfp8, bool prev_is_bfp8, uint32_t save_inj_addr = 0u,
                                              uint32_t *sub_cyc = nullptr, uint32_t *async_ag_seq = nullptr,
                                              uint32_t prev_eth_seq = 0u, bool wait_prev_eth = false) {
    const uint32_t t_s0 = wall_clock_lo();
    const uint32_t nc = g_cfg.num_chips, w = g_cfg.core_idx, nw = g_cfg.num_cores;
    const uint32_t t_loc = seq_len / nc, sm = t_loc >> 6, t_base = g_cfg.chip_idx * t_loc;
    const uint32_t nb = gr.down_n_blocks & 0xFFu;
    const bool grid_120 = (g_cfg.grid_rows == 10u && g_cfg.grid_cols == 12u);
    const uint32_t mg = grid_120 ? (g_cfg.col >> 2) : 0u;
    const uint32_t g_id = grid_120 ? (g_cfg.row * 4u + (g_cfg.col & 3u)) : w;
    const uint32_t gn_cnt = grid_120 ? 1u : (40u / nw);
    const uint32_t lgm_lo = grid_120 ? ((sm * mg) / 3u) : 0u;
    const uint32_t lgm_hi = grid_120 ? ((sm * (mg + 1u)) / 3u) : sm;
    const uint32_t n_lgm = lgm_hi - lgm_lo, n_tasks = n_lgm * gn_cnt;

    const uint32_t hc_l1 = TT_PF_L1_ARENA_ADDR;               // 20 KB
    const uint32_t hc4_l1 = TT_PF_L1_ARENA_ADDR + 0x005000u;  // 8 KB: 4 x 2048 B prebuilt (1+hc_norm)
    const uint32_t inv_all = TT_PF_L1_ARENA_ADDR + 0x007000u; // 8 KB: pre-packed BF16 inv_rms[4*sm][64]!
    const uint32_t ss_inbox = TT_PF_L1_ARENA_ADDR + 0x009000u;// 20 KB
    const uint32_t ss_slots = TT_PF_L1_ARENA_ADDR + 0x00E000u;// 1 KB
    const uint32_t cf_l1 = TT_PF_L1_ARENA_ADDR + 0x00F000u;   // 16 KB: 2 x 8 KB double-buffered coeff / inv_rms!
    const uint32_t sh_l1 = TT_PF_L1_ARENA_ADDR + 0x013000u;   // 64 KB (2 x 32 KB prev_out)
    const uint32_t ss_out = TT_PF_L1_ARENA_ADDR + 0x023000u;  // 32 KB (2 x 16 KB double-buffered 4-stream sumsq!)
    const uint32_t hr_cache = TT_PF_L1_ARENA_ADDR + 0x040000u;// 192 KB (dead after P2!)
    // High L1 arena (0x110000..0x129800): strictly above trisc_mm `dn` (<= 0x0A7000) & below 0x140000!
    const uint32_t nrm_cache = TT_PF_L1_ARENA_ADDR + 0x0D0000u;// 104.4 KB: persists across `dn` + `P3` to `P5`!
    const uint32_t act_l1 = TT_PF_L1_ARENA_ADDR + 0x040000u;   // 240 KB (6 x 5 x 8192 B, loaded after P3!)
    const uint32_t w_up_l1 = TT_PF_L1_ARENA_ADDR + 0x080000u;  // 85 KB (prefetched alongside act_l1!)
    const uint32_t gr_up_l1 = TT_PF_L1_ARENA_ADDR + 0x098000u; // 102 KB (6 x 4 x 4352 B)
    const uint32_t xact_out = TT_PF_L1_ARENA_ADDR + 0x0B4000u; // 16 KB (2 x 8192 B double-buffered)

    if (g_cfg.is_root) {
        for (uint32_t s = 0u; s < 4u; ++s)
            noc_read_sync(g_cfg.dram_noc0[s], gr.hc_norm_addr, hc_l1 + s * 5120u, 5120u);
        mcast_all(hc_l1, hc_l1, 4u * 5120u);
    }
    pf_sync_chip();
    const uint32_t t_hc = wall_clock_lo();

    auto build_hc4_all = [&](uint32_t gn) {
        for (uint32_t s = 0u; s < 4u; ++s) {
            const auto *hcb = (const uint16_t *)(hc_l1 + s * 5120u) + gn * 64u;
            auto *hcf = (uint16_t *)(hc4_l1 + s * 2048u);
            for (uint32_t fc = 0u; fc < 4u; ++fc)
                for (uint32_t l = 0u; l < 16u; ++l) {
                    const uint16_t wv = q38_f32_to_bf16(1.0f + q38_bf16_to_f32(hcb[fc * 16u + l]));
                    for (uint32_t r4 = 0u; r4 < 4u; ++r4) hcf[(fc * 4u + r4) * 16u + l] = wv;
                }
        }
        FENCE_L1();
    };
    if (n_tasks > 0u) {
        if (grid_120) build_hc4_all(g_id);
        pf_vec_setup(false);
        pf_vec_set_unpack_bf16_64();
        if (!g_trisc_running) pf_trisc_hw_init_and_start();
        const uint32_t si = trisc_issue(0u, TT_MM_TRISC_MOE_INIT, 2u | (63u << 8), 64u);
        trisc_wait(0u, si);
    }
    auto task_coord = [&](uint32_t step, uint32_t &li, uint32_t &gi, uint32_t &gn) {
        if (grid_120) { li = (step + g_id) % n_lgm; gi = 0u; gn = g_id; }
        else { li = step / gn_cnt; gi = step - li * gn_cnt; gn = g_id + gi * nw; }
    };
    auto finish_4s = [&](uint32_t lgm, uint32_t gn, uint32_t lch, uint32_t hr_b, uint32_t ss_b, uint32_t wr_id) {
        noc_wait_id(NOC0_BASE, ID_UNI);
        for (uint32_t s = 0u; s < 4u; ++s) {
            if (has_prev_out)
                noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[lch], sc.hres_addr + pf_hres_blk_off(s, lgm, gn),
                                     hr_b + s * 8192u, 8192u, wr_id, (w + s) & 3u);
            const auto *sp = (const uint32_t *)(ss_b + s * 4096u);
            const uint32_t ssl = ss_slots + s * 256u;
            auto *cp = (uint32_t *)ssl;
            for (uint32_t r = 0u; r < 64u; r += 4u) {
                cp[r] = sp[r * 16u]; cp[r + 1u] = sp[(r + 1u) * 16u];
                cp[r + 2u] = sp[(r + 2u) * 16u]; cp[r + 3u] = sp[(r + 3u) * 16u];
            }
            FENCE_L1();
            const uint32_t oid = lgm * 4u + s, own_w = oid % nw, slot = oid / nw;
            const uint32_t dl1 = ss_inbox + (slot * 40u + gn) * 256u;
            if (own_w == w) {
                auto *dp = (uint32_t *)dl1;
                for (uint32_t r = 0u; r < 64u; r += 4u) {
                    dp[r] = cp[r]; dp[r + 1u] = cp[r + 1u]; dp[r + 2u] = cp[r + 2u]; dp[r + 3u] = cp[r + 3u];
                }
            } else {
                noc_write_async_on(NOC0_BASE, g_cfg.core_coords[own_w], dl1, ssl, 256u, ID_UNI, true, 0u);
            }
        }
    };
    // Pass 1: Fused 4-stream TRISC Pass 1 (`1` launch/step instead of `5`!) overlapped with BRISC prefetch/cf/finish!
    const uint32_t cf_all = TT_PF_L1_ARENA_ADDR + 0x0C8000u; // 6 KB strictly above max 10-task hr_cache (+0x090000) & below nrm_cache (+0x0D0000)!
    if (has_prev_out && n_lgm > 0u) {
        for (uint32_t li = 0u; li < n_lgm; ++li) {
            const uint32_t lgm = lgm_lo + li;
            noc_read_async(g_cfg.dram_noc0[lgm & 7u], prev_coeff_addr + (lgm >> 3) * 1024u, cf_all + li * 1024u, 1024u,
                           ID_AUX1, li & 3u);
        }
    }
    auto fill_cf4 = [&](uint32_t li, uint32_t lgm, uint32_t dst_cf) {
        const uint32_t tg0 = t_base + (lgm << 6);
        const auto *cf_in = (const float *)(cf_all + li * 1024u);
        for (uint32_t s = 0u; s < 4u; ++s) {
            auto *cf = (uint32_t *)(dst_cf + s * 2048u);
            for (uint32_t r = 0u; r < 64u; ++r) {
                const uint16_t bv = q38_f32_to_bf16((tg0 + r < valid_len) ? cf_in[s * 64u + r] : 0.0f);
                const uint32_t pk = uint32_t(bv) | (uint32_t(bv) << 16);
                uint32_t *row = cf + r * 8u;
                row[0] = pk; row[1] = pk; row[2] = pk; row[3] = pk;
                row[4] = pk; row[5] = pk; row[6] = pk; row[7] = pk;
            }
        }
        FENCE_L1();
    };
    auto issue_hr4 = [&](uint32_t step_i, uint32_t id) {
        uint32_t li, gi, gn; task_coord(step_i, li, gi, gn);
        const uint32_t lgm = lgm_lo + li, lch = lgm & 7u;
        const uint32_t slot_i = grid_120 ? li : (li * gn_cnt + gi);
        const uint32_t hr_b = hr_cache + slot_i * 32768u;
        for (uint32_t s = 0u; s < 4u; ++s)
            noc_read_chunked(g_cfg.dram_noc0[lch], sc.hres_addr + pf_hres_blk_off(s, lgm, gn), hr_b + s * 8192u, 8192u,
                             id, (w + s) & 3u);
    };
    if (n_tasks > 0u) {
        issue_hr4(0u, 0u);
        if (has_prev_out) {
            uint32_t li0, gi0, gn0; task_coord(0u, li0, gi0, gn0);
            noc_wait_id(NOC0_BASE, ID_AUX1);
            fill_cf4(li0, lgm_lo + li0, cf_l1);
        }
    }
    // Wait async `GDN/QSA out_rs` or `MoE comb_rs` AFTER `hc` + `build_hc4` + `cf_all` + `fill_cf4` + `issue_hr4(0)`!
    if (prev_eth_seq != 0u) pf_eth_dram8_wait(prev_eth_seq);
    if (wait_prev_eth) pf_sync_chip();
    if (n_tasks > 0u && has_prev_out) {
        uint32_t li0, gi0, gn0; task_coord(0u, li0, gi0, gn0);
        pf_gr_issue_prev_out(sc, seq_len, lgm_lo + li0, gn0, prev_is_rs, prev_is_moe_640, prev_is_bfp8, sh_l1, ID_AUX0);
    }
    const uint32_t p_nc = prev_is_rs ? nc : 1u;
    const uint32_t p1_fused_flags = 8u | 1u | (has_prev_out ? 2u : 0u) | (prev_is_bfp8 ? 4u : 0u) | (p_nc << 8);
    uint32_t p_lgm = 0u, p_gn = 0u, p_lch = 0u, p_hrb = 0u;
    for (uint32_t step = 0u; step < n_tasks; ++step) {
        uint32_t li, gi, gn; task_coord(step, li, gi, gn);
        const uint32_t lgm = lgm_lo + li, lch = lgm & 7u;
        const uint32_t slot_i = grid_120 ? li : (li * gn_cnt + gi);
        const uint32_t hr_b = hr_cache + slot_i * 32768u, h_sl = step & 1u;
        const uint32_t cur_cf = cf_l1 + h_sl * 8192u, cur_ss = ss_out + h_sl * 16384u;
        const uint32_t cur_sh = sh_l1 + h_sl * 32768u;
        if (has_prev_out) noc_wait_id(NOC0_BASE, h_sl ? ID_AUX1 : ID_AUX0);
        noc_wait_id(NOC0_BASE, h_sl);
        const uint32_t q0 = trisc_issue(0u, TT_MM_TRISC_GR_P1, hr_b, cur_cf, cur_ss, cur_sh, p1_fused_flags);
        const uint32_t q1 = trisc_issue(1u, TT_MM_TRISC_GR_P1, hr_b, cur_cf, cur_ss, cur_sh, p1_fused_flags);
        const uint32_t q2 = trisc_issue(2u, TT_MM_TRISC_GR_P1, hr_b, cur_cf, cur_ss, cur_sh, p1_fused_flags);
        // Overlap ALL DRAM prefetch + next cf_l1 + previous step's H_res writes & ss unicasts with 4-stream TRISC!
        if (step + 1u < n_tasks) {
            issue_hr4(step + 1u, h_sl ^ 1u);
            if (has_prev_out) {
                uint32_t nli, ngi, ngn; task_coord(step + 1u, nli, ngi, ngn);
                pf_gr_issue_prev_out(sc, seq_len, lgm_lo + nli, ngn, prev_is_rs, prev_is_moe_640, prev_is_bfp8,
                                     sh_l1 + (h_sl ^ 1u) * 32768u, h_sl ? ID_AUX0 : ID_AUX1);
                fill_cf4(nli, lgm_lo + nli, cf_l1 + (h_sl ^ 1u) * 8192u);
            }
        }
        if (step > 0u) {
            const uint32_t prev_wid = ((step - 1u) & 1u) ? ID_OUT_WR : (ID_OUT_WR - 1u);
            if (has_prev_out && step >= 3u) noc_wait_id(NOC1_BASE, prev_wid);
            finish_4s(p_lgm, p_gn, p_lch, p_hrb, ss_out + (h_sl ^ 1u) * 16384u, prev_wid);
        }
        trisc_wait(0u, q0); trisc_wait(1u, q1); trisc_wait(2u, q2); FENCE();
        p_lgm = lgm; p_gn = gn; p_lch = lch; p_hrb = hr_b;
    }
    if (n_tasks > 0u) {
        const uint32_t last_wid = ((n_tasks - 1u) & 1u) ? ID_OUT_WR : (ID_OUT_WR - 1u);
        if (has_prev_out && n_tasks >= 3u) noc_wait_id(NOC1_BASE, last_wid);
        finish_4s(p_lgm, p_gn, p_lch, p_hrb, ss_out + ((n_tasks - 1u) & 1u) * 16384u, last_wid);
        noc_wait_id(NOC0_BASE, ID_UNI);
    }
    if (has_prev_out) { noc_wait_id(NOC1_BASE, ID_OUT_WR); noc_wait_id(NOC1_BASE, ID_OUT_WR - 1u); }
    pf_sync_chip();
    const uint32_t t_p1e = wall_clock_lo();

    // InvRMS reduce -> owners convert directly to BF16 (4-way unrolled scalar sum!)
    const uint32_t n_own = sm * 4u;
    for (uint32_t oid = w; oid < n_own; oid += nw) {
        const uint32_t slot = oid / nw;
        auto *oir = (float *)(ss_out + 4096u);
        for (uint32_t r = 0u; r < 64u; r += 4u) { oir[r] = 0.0f; oir[r + 1u] = 0.0f; oir[r + 2u] = 0.0f; oir[r + 3u] = 0.0f; }
        for (uint32_t g = 0u; g < 40u; ++g) {
            const auto *pv = (const float *)(ss_inbox + (slot * 40u + g) * 256u);
            for (uint32_t r = 0u; r < 64u; r += 4u) {
                oir[r] += pv[r]; oir[r + 1u] += pv[r + 1u];
                oir[r + 2u] += pv[r + 2u]; oir[r + 3u] += pv[r + 3u];
            }
        }
        auto *ob = (uint16_t *)(ss_out + 4096u + 256u);
        for (uint32_t r = 0u; r < 64u; ++r)
            ob[r] = q38_f32_to_bf16(q38_rsqrtf(oir[r] * (1.0f / float(TT_Q38_DIM)) + 1e-6f));
        FENCE_L1();
        if (g_cfg.is_root) {
            auto *dp = (uint32_t *)(inv_all + oid * 128u);
            const auto *sp = (const uint32_t *)ob;
            for (uint32_t r = 0u; r < 32u; ++r) dp[r] = sp[r];
        } else {
            noc_write_async_on(NOC0_BASE, g_cfg.root_noc0, inv_all + oid * 128u, ss_out + 4096u + 256u, 128u, ID_UNI, true, 0u);
            noc_wait_id(NOC0_BASE, ID_UNI);
        }
    }
    pf_sync_chip();
    if (g_cfg.is_root) mcast_all(inv_all, inv_all, n_own * 128u);
    pf_sync_chip();
    const uint32_t t_inve = wall_clock_lo();
    // Pass 2: Fused 4-stream TRISC Pass 2 (`1` launch/li instead of `4`!) overlapped with fast BF16 fill_ir4 & DRAM writes!
    if (n_tasks > 0u) {
        pf_vec_set_pack_bfp8_16t();
        pf_vec_set_unpack_bf16_64();
        const uint32_t si = trisc_issue(0u, TT_MM_TRISC_MOE_INIT, 2u | (63u << 8), 64u);
        trisc_wait(0u, si);
        auto fill_ir4 = [&](uint32_t lgm, uint32_t dst_cf) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                const auto *ib = (const uint16_t *)(inv_all + (lgm * 4u + s) * 128u);
                auto *irb = (uint32_t *)(dst_cf + s * 2048u);
                for (uint32_t r = 0u; r < 64u; ++r) {
                    const uint32_t pk = uint32_t(ib[r]) | (uint32_t(ib[r]) << 16);
                    uint32_t *row = irb + r * 8u;
                    row[0] = pk; row[1] = pk; row[2] = pk; row[3] = pk;
                    row[4] = pk; row[5] = pk; row[6] = pk; row[7] = pk;
                }
            }
            FENCE_L1();
        };
        auto p2_li = [&](uint32_t step) -> uint32_t {
            return grid_120 ? ((step + g_id) % n_lgm) : step;
        };
        for (uint32_t gi = 0u; gi < gn_cnt; ++gi) {
            const uint32_t gn = grid_120 ? g_id : (g_id + gi * nw);
            if (!grid_120) build_hc4_all(gn);
            fill_ir4(lgm_lo + p2_li(0u), cf_l1);
            uint32_t prev_lgm = 0u, prev_nrm = 0u;
            for (uint32_t step = 0u; step < n_lgm; ++step) {
                const uint32_t li = p2_li(step), sl = step & 1u;
                const uint32_t slot_i = grid_120 ? li : (li * gn_cnt + gi);
                const uint32_t lgm = lgm_lo + li;
                const uint32_t cur_cf = cf_l1 + sl * 8192u;
                const uint32_t hr_b = hr_cache + slot_i * 32768u;
                const uint32_t nrm_b = nrm_cache + slot_i * 4u * 4352u;
                const uint32_t q0 = trisc_issue(0u, TT_MM_TRISC_GR_P2, hr_b, hc4_l1, cur_cf, nrm_b, 8u);
                const uint32_t q1 = trisc_issue(1u, TT_MM_TRISC_GR_P2, hr_b, hc4_l1, cur_cf, nrm_b, 8u);
                const uint32_t q2 = trisc_issue(2u, TT_MM_TRISC_GR_P2, hr_b, hc4_l1, cur_cf, nrm_b, 8u);
                if (step + 1u < n_lgm) fill_ir4(lgm_lo + p2_li(step + 1u), cf_l1 + (sl ^ 1u) * 8192u);
                if (step > 0u) {
                    const uint32_t pw = ((step - 1u) & 1u) ? ID_OUT_WR : (ID_OUT_WR - 1u);
                    if (step >= 3u) { noc_wait_id(NOC0_BASE, pw); noc_wait_id(NOC1_BASE, pw); }
                    const uint32_t gm_160 = (prev_lgm >> 3) * (160u * kPfBfp8BlkBytes);
                    const uint32_t ch = prev_lgm & 7u;
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const uint32_t noc = (s & 1u) ? NOC1_BASE : NOC0_BASE;
                        const uint32_t dco = (s & 1u) ? g_cfg.dram_noc1[ch] : g_cfg.dram_noc0[ch];
                        noc_write_async_on(noc, dco, sc.norm_res_addr + gm_160 + (s * 40u + gn) * kPfBfp8BlkBytes,
                                           prev_nrm + s * 4352u, kPfBfp8BlkBytes, pw, true, (w + s) & 3u);
                    }
                }
                trisc_wait(0u, q0); trisc_wait(1u, q1); trisc_wait(2u, q2); FENCE();
                prev_lgm = lgm; prev_nrm = nrm_b;
            }
            if (n_lgm > 0u) {
                const uint32_t pw = ((n_lgm - 1u) & 1u) ? ID_OUT_WR : (ID_OUT_WR - 1u);
                if (n_lgm >= 3u) { noc_wait_id(NOC0_BASE, pw); noc_wait_id(NOC1_BASE, pw); }
                const uint32_t gm_160 = (prev_lgm >> 3) * (160u * kPfBfp8BlkBytes);
                const uint32_t ch = prev_lgm & 7u;
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t noc = (s & 1u) ? NOC1_BASE : NOC0_BASE;
                    const uint32_t dco = (s & 1u) ? g_cfg.dram_noc1[ch] : g_cfg.dram_noc0[ch];
                    noc_write_async_on(noc, dco, sc.norm_res_addr + gm_160 + (s * 40u + gn) * kPfBfp8BlkBytes,
                                       prev_nrm + s * 4352u, kPfBfp8BlkBytes, pw, true, (w + s) & 3u);
                }
            }
        }
        noc_wait_id(NOC0_BASE, ID_OUT_WR);
        noc_wait_id(NOC0_BASE, ID_OUT_WR - 1u);
        noc_wait_id(NOC1_BASE, ID_OUT_WR);
        noc_wait_id(NOC1_BASE, ID_OUT_WR - 1u);
        cfg(68u, 0u);
    }
    pf_sync_chip();
    const uint32_t t_s1 = wall_clock_lo();
    // Pass 3: Exact FP32-accumulated `trisc_mm` `dn` + `P3` (`nrm_cache` @ 0x154000 untouched!!), then load `W_up` & mcast `act`!
    pf_run_trisc_mm(sm, 640u, nb, 40u, TT_MM_FMT_BFP8, 1u, sc.norm_res_addr, gr.down_mm_addr, sc.gr_ctrl_addr, 1u | 8u,
                    true, g_brisc_tensix_dirty);
    g_brisc_tensix_dirty = false;
    const uint32_t t_s2 = wall_clock_lo();
    pf_gr_phase3_ctrl_silu(gr, sc, seq_len, save_inj_addr, save_coeff_addr);
    const uint32_t t_p3e = wall_clock_lo();
    // Overlap `W_up[gn]` (87 KB) DRAM read on ALL cores with `act[n_lgm][5]` (<= 240 KB) DRAM read on group leader `g_id == 0`!
    const uint32_t aseq = g_gr_act_seq++;
    const uint32_t act_flag_dst = TT_PF_L1_HANDOFF_ADDR + 0x0F00u;
    const uint32_t act_flag_src = TT_PF_L1_HANDOFF_ADDR + 0x0F10u;
    if (grid_120 && n_lgm > 0u)
        noc_read_chunked(g_cfg.dram_noc0[g_id & 7u], gr.up_mm_addr + (g_id >> 3) * 87040u, w_up_l1, 87040u, ID_AUX1,
                         g_id & 3u);
    if (g_id == 0u && n_lgm > 0u) {
        const uint32_t mid = (n_lgm + 1u) >> 1;
        auto issue_act_range = [&](uint32_t lo, uint32_t hi, uint32_t id) {
            for (uint32_t li = lo; li < hi; ++li) {
                const uint32_t lgm = lgm_lo + li;
                noc_read_chunked(g_cfg.dram_noc0[lgm & 7u],
                                 sc.gr_ctrl_addr + kGrActInOff + (lgm >> 3) * (5u * TT_MM_BF16_BLOCK_BYTES),
                                 act_l1 + li * (5u * 8192u), 5u * 8192u, id, li & 3u);
            }
        };
        issue_act_range(0u, mid, 0u);
        if (mid < n_lgm) issue_act_range(mid, n_lgm, 1u);
        noc_wait_id(NOC0_BASE, 0u);
        if (mid < n_lgm) {
            // Overlap mcast of first half (<= 120 KB) behind DRAM read of second half!
            pf_gr_mcast_group(act_l1, act_l1, mid * 5u * 8192u, 0u, 0u);
            noc_wait_id(NOC0_BASE, 1u);
            *(volatile uint32_t *)act_flag_src = aseq;
            FENCE_L1();
            pf_gr_mcast_group(act_l1 + mid * 5u * 8192u, act_l1 + mid * 5u * 8192u,
                              (n_lgm - mid) * 5u * 8192u, act_flag_src, act_flag_dst);
        } else {
            *(volatile uint32_t *)act_flag_src = aseq;
            FENCE_L1();
            pf_gr_mcast_group(act_l1, act_l1, n_lgm * 5u * 8192u, act_flag_src, act_flag_dst);
        }
    }
    if (grid_120 && n_lgm > 0u) noc_wait_id(NOC0_BASE, ID_AUX1);
    if (g_id > 0u && n_lgm > 0u) {
        while (*(volatile uint32_t *)act_flag_dst != aseq) FENCE();
    }
    const uint32_t t_s3 = wall_clock_lo();
    // Pass 4+5: Local In-L1 `up` (act @ W_up -> gr_up BFP8) + In-L1 `P5` (nrm_cache + gr_up -> x_act DRAM)!
    const uint32_t ch_slots = (sm + 7u) >> 3;
    const uint32_t x_blk_b = out_bfp8 ? kPfBfp8BlkBytes : TT_MM_BF16_BLOCK_BYTES;
    const uint32_t x_ch_sh = ch_slots * 40u * x_blk_b;
    const uint32_t x_dst_base = sc.x_act_addr + g_cfg.chip_idx * x_ch_sh;
    if (n_lgm > 0u) {
        uint32_t wr_idx = 0u;
        for (uint32_t gi = 0u; gi < gn_cnt; ++gi) {
            const uint32_t gn = grid_120 ? g_id : (g_id + gi * nw);
            if (!grid_120) {
                noc_read_chunked(g_cfg.dram_noc0[gn & 7u], gr.up_mm_addr + (gn >> 3) * 87040u, w_up_l1, 87040u, ID_AUX1, 0u);
                noc_wait_id(NOC0_BASE, ID_AUX1);
            }
            const uint32_t tu0 = wall_clock_lo();
            // Split M in chunks of <= 3 M-blocks so Unpack1 `Y * 1024` (<= 59 * 1024) never overflows 16 bits!
            for (uint32_t i0 = 0u; i0 < n_lgm; i0 += 3u) {
                const uint32_t mc = (n_lgm - i0 < 3u) ? (n_lgm - i0) : 3u;
                pf_run_local_l1_mm(mc, 4u, 20u, act_l1 + i0 * (5u * 8192u), w_up_l1, gr_up_l1 + i0 * (4u * 4352u), 16u,
                                   i0 == 0u || mc != 3u);
            }
            if (g_cfg.is_root) g_gr_diag.sub[7] += wall_clock_lo() - tu0;
            pf_vec_setup(!out_bfp8);
            if (out_bfp8) pf_vec_set_pack_bfp8_16t();
            pf_vec_set_unpack_bfp8_16t();
            const uint32_t si = trisc_issue(0u, TT_MM_TRISC_MOE_INIT, 2u | (63u << 8), 64u);
            trisc_wait(0u, si);
            for (uint32_t step = 0u; step < n_lgm; ++step) {
                const uint32_t li = grid_120 ? ((step + g_id) % n_lgm) : step;
                const uint32_t lgm = lgm_lo + li, lch = lgm & 7u, sl = wr_idx & 1u;
                const uint32_t cur_out = xact_out + sl * 8192u;
                if (wr_idx >= 2u) noc_wait_id(sl ? NOC1_BASE : NOC0_BASE, ID_OUT_WR);
                const uint32_t tg0 = t_base + (lgm << 6);
                const bool partial = (tg0 + 64u > valid_len);
                const uint32_t vr = partial ? ((tg0 < valid_len) ? (valid_len - tg0) : 0u) : 64u;
                const uint32_t flags = (out_bfp8 ? 1u : 0u) | (vr << 8) | ((step == 0u ? 1u : 0u) << 16);
                const uint32_t nrm_b = nrm_cache + (grid_120 ? li : (li * gn_cnt + gi)) * 4u * 4352u;
                const uint32_t up_b = gr_up_l1 + li * 4u * 4352u;
                const uint32_t s0 = trisc_issue(0u, TT_MM_TRISC_GR_P5, nrm_b, cur_out, flags, up_b);
                const uint32_t s1 = trisc_issue(1u, TT_MM_TRISC_GR_P5, nrm_b, cur_out, flags, up_b);
                const uint32_t s2 = trisc_issue(2u, TT_MM_TRISC_GR_P5, nrm_b, cur_out, flags, up_b);
                trisc_wait(0u, s0); trisc_wait(1u, s1); trisc_wait(2u, s2); FENCE();
                if (partial && vr < 64u && (vr & 3u) != 0u) {
                    for (uint32_t fc = 0u; fc < 4u; ++fc) {
                        if (out_bfp8) {
                            auto *ep = (uint8_t *)(cur_out + fc * 64u);
                            for (uint32_t r = vr; r < 64u; ++r) ep[r] = 0u;
                        }
                        auto *dp = (uint32_t *)(cur_out + (out_bfp8 ? (256u + fc * 1024u + vr * 16u) : (fc * 2048u + vr * 32u)));
                        for (uint32_t u = 0u; u < (64u - vr) * (out_bfp8 ? 4u : 8u); ++u) dp[u] = 0u;
                    }
                    FENCE_L1();
                }
                noc_write_chunked_on(sl ? NOC1_BASE : NOC0_BASE,
                                     sl ? g_cfg.dram_noc1[lch] : g_cfg.dram_noc0[lch],
                                     x_dst_base + ((lgm >> 3) * 40u + gn) * x_blk_b, cur_out, x_blk_b, ID_OUT_WR, w & 3u);
                ++wr_idx;
            }
            if (out_bfp8) cfg(68u, 0u);
        }
        noc_wait_id(NOC0_BASE, ID_OUT_WR);
        noc_wait_id(NOC1_BASE, ID_OUT_WR);
    }
    pf_sync_chip();
    const uint32_t t_s4 = wall_clock_lo();
    if (nc > 1u) {
        if (async_ag_seq != nullptr) *async_ag_seq = pf_eth_dram8_start(x_dst_base, sc.x_act_addr, x_ch_sh, false);
        else pf_eth_dram8_sync(x_dst_base, sc.x_act_addr, x_ch_sh, false);
    }
    const uint32_t t_s5 = wall_clock_lo();
    if (g_cfg.is_root) {
        g_gr_diag.c_p1 += t_s1 - t_s0;
        g_gr_diag.c_mm += t_s3 - t_s1;
        g_gr_diag.c_p5_sf += t_s4 - t_s3;
        g_gr_diag.c_p5_ag += t_s5 - t_s4;
        g_gr_diag.sub[0] += t_hc - t_s0;
        g_gr_diag.sub[1] += t_p1e - t_hc;
        g_gr_diag.sub[2] += t_inve - t_p1e;
        g_gr_diag.sub[3] += t_s1 - t_inve;
        g_gr_diag.sub[4] += t_s2 - t_s1;
        g_gr_diag.sub[5] += t_p3e - t_s2;
        g_gr_diag.sub[6] += t_s3 - t_p3e;
        g_gr_diag.sub[8] += t_s4 - t_s3;
        g_gr_diag.sub[9] += t_s5 - t_s4;
        if (sub_cyc) {
            sub_cyc[0] = t_s1 - t_s0; sub_cyc[1] = t_s2 - t_s1; sub_cyc[2] = t_s3 - t_s2;
            sub_cyc[3] = t_s4 - t_s3; sub_cyc[4] = t_s5 - t_s4;
        }
    }
}

} // namespace q38pf
