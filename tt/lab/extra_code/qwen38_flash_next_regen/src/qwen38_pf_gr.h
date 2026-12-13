// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Ultra-Fast BFP8 GR Phase 3 (precomputing `coeff = 2*sig(0.25*inj)`!), BFP8 Phase 5 (`4352 B` BFP8 `norm_res` +
// `gr_up` -> BF16 OR BFP8 `x_act` + `DRAM8-AG`), and Orchestrator (`src/qwen38_pf_gr.h`)!
#pragma once

#include "qwen38_pf_gr_fused.h"

namespace q38pf {

// Phase 3: Double-buffered 3-cycle `SFPLUTFP32(3,6)` `SiLU(0.25 * ctrl)` + 32-lane SFPU exact `2*sig(0.25*inj)`!
[[gnu::noinline]] static void pf_gr_phase3_ctrl_silu(const PfGrDesc &gr, const PfScratchDesc &sc, uint32_t seq_len,
                                                     uint32_t save_inj_addr, uint32_t save_coeff_addr = 0u) {
    const uint32_t nc = g_cfg.num_chips, w = g_cfg.core_idx, nw = g_cfg.num_cores;
    const uint32_t sm = (seq_len / nc) >> 6, nb = gr.down_n_blocks & 0xFFu;
    const uint32_t n_ctrl = sm * 20u;
    const uint32_t n_inj = (nb >= 6u && (save_inj_addr != 0u || save_coeff_addr != 0u)) ? sm : 0u;
    const uint32_t buf_l1 = TT_PF_L1_ARENA_ADDR;            // 2 x 2048 B double-buffered in!
    const uint32_t out_l1 = TT_PF_L1_ARENA_ADDR + 0x01000u; // 2 x 2048 B double-buffered out!
    const uint32_t inj_l1 = TT_PF_L1_ARENA_ADDR + 0x02000u; // 4096 B raw FP32 inj[64][16] (or 1024 B packed [64][4])
    const uint32_t cf_l1 = TT_PF_L1_ARENA_ADDR + 0x03000u;  // 1024 B precomputed coeff[4][64]

    pf_vec_setup(true);
    pf_sfpu_record_sigmoid_replay();
    bool bf16_ready = false;
    auto issue_ctrl = [&](uint32_t tk, uint32_t sl) {
        const uint32_t lgm = tk / 20u, f = tk - lgm * 20u, lch = lgm & 7u;
        const uint32_t gn = f >> 2, fc = f & 3u;
        const uint32_t src_off = ((lgm >> 3) * nb + gn) * TT_MM_BF16_BLOCK_BYTES + fc * 2048u;
        noc_read_async(g_cfg.dram_noc0[lch], sc.gr_ctrl_addr + src_off, buf_l1 + sl * 2048u, 2048u,
                       sl ? ID_AUX1 : ID_AUX0, w & 3u);
    };
    if (w < n_ctrl) issue_ctrl(w, 0u);
    uint32_t ci = 0u;
    for (uint32_t task = w; task < n_ctrl; task += nw, ++ci) {
        const uint32_t sl = ci & 1u, da = sl ? 64u : 0u;
        const uint32_t cur_in = buf_l1 + sl * 2048u, cur_out = out_l1 + sl * 2048u;
        const uint32_t wid = sl ? ID_OUT_WR : (ID_OUT_WR - 1u);
        if (task + nw < n_ctrl) issue_ctrl(task + nw, sl ^ 1u);
        noc_wait_id(NOC0_BASE, sl ? ID_AUX1 : ID_AUX0);
        if (ci >= 2u) {
            TTI_STALLWAIT(STALL_MATH | STALL_UNPACK, WAIT_PACK);
            noc_wait_id(NOC1_BASE, wid);
        }
        if (!bf16_ready) { pf_vec_unpack_bf16(cur_in, 64u, da); bf16_ready = true; }
        else pf_vec_unpack_bf16_fast(cur_in, 64u, da);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        TTI_SFPLOADI(6u, 0u, 0x3E80u); // exact BF16 0.25f! Survives pf_sfpu_silu_replayed (L6 preserved)!
        if (da == 0u) {
            for (uint32_t b = 0u; b < 16u; ++b) {
                TTI_SFPLOAD(0u, 3u, 0u, 0u); TTI_SFPMUL(0u, 6u, 9u, 0u, 0u); pf_sfpu_silu_replayed(); TTI_SFPSTORE(0u, 3u, 0u, 0u);
                TTI_SFPLOAD(0u, 3u, 0u, 2u); TTI_SFPMUL(0u, 6u, 9u, 0u, 0u); pf_sfpu_silu_replayed(); TTI_SFPSTORE(0u, 3u, 0u, 2u);
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
        } else {
            for (uint32_t b = 0u; b < 16u; ++b) {
                TTI_SFPLOAD(0u, 3u, 0u, 64u); TTI_SFPMUL(0u, 6u, 9u, 0u, 0u); pf_sfpu_silu_replayed(); TTI_SFPSTORE(0u, 3u, 0u, 64u);
                TTI_SFPLOAD(0u, 3u, 0u, 66u); TTI_SFPMUL(0u, 6u, 9u, 0u, 0u); pf_sfpu_silu_replayed(); TTI_SFPSTORE(0u, 3u, 0u, 66u);
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        pf_vec_pack(da, 16u, cur_out);
        wait_tensix(WAIT_PACK);
        FENCE();
        const uint32_t lgm = task / 20u, f = task - lgm * 20u, lch = lgm & 7u;
        const uint32_t gn = f >> 2, fc = f & 3u;
        const uint32_t dst_off = ((lgm >> 3) * 5u + gn) * TT_MM_BF16_BLOCK_BYTES + fc * 2048u;
        noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[lch], sc.gr_ctrl_addr + kGrActInOff + dst_off, cur_out, 2048u,
                           wid, true, w & 3u);
    }
    if (ci > 0u) {
        noc_wait_id(NOC1_BASE, ID_OUT_WR);
        noc_wait_id(NOC1_BASE, ID_OUT_WR - 1u);
    }
    // Vectorized 32-lane SFPU exact `2*sigmoid(0.25*inj)` on even+odd cols (deletes 256 scalar q38_expf straggler tail!)
    if (n_inj > 0u) {
        const uint32_t inj_start = (w >= n_ctrl) ? (w - n_ctrl) : ((n_ctrl - w + nw - 1u) / nw * nw + w - n_ctrl);
        if (inj_start < n_inj) {
            pf_vec_set_pack_fmt(false); // Exact FP32 pack!
            for (uint32_t lgm = inj_start; lgm < n_inj; lgm += nw) {
                const uint32_t lch = lgm & 7u;
                const uint32_t f20_off = ((lgm >> 3) * nb + 5u) * TT_MM_BF16_BLOCK_BYTES;
                noc_read_sync(g_cfg.dram_noc0[lch], sc.gr_ctrl_addr + f20_off, buf_l1, 2048u);
                if (!bf16_ready) { pf_vec_unpack_bf16(buf_l1, 64u, 0u); bf16_ready = true; }
                else pf_vec_unpack_bf16_fast(buf_l1, 64u, 0u);
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                for (uint32_t b = 0u; b < 16u; ++b) {
                    TTI_SFPLOAD(0u, 3u, 0u, 0u); TTI_SFPMULI(0x3E80u, 0u, 0u); pf_sfpu_sigmoid_replayed();
                    TTI_SFPMULI(0x4000u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 0u);
                    TTI_SFPLOAD(0u, 3u, 0u, 2u); TTI_SFPMULI(0x3E80u, 0u, 0u); pf_sfpu_sigmoid_replayed();
                    TTI_SFPMULI(0x4000u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 2u);
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                pf_vec_pack(0u, 16u, inj_l1);
                wait_tensix(WAIT_PACK);
                FENCE();
                const auto *cf_f = (const float *)inj_l1;
                auto *cf = (float *)cf_l1;
                for (uint32_t r = 0u; r < 64u; ++r) {
                    cf[0u * 64u + r] = cf_f[r * 16u + 0u];
                    cf[1u * 64u + r] = cf_f[r * 16u + 1u];
                    cf[2u * 64u + r] = cf_f[r * 16u + 2u];
                    cf[3u * 64u + r] = cf_f[r * 16u + 3u];
                }
                if (save_inj_addr != 0u) {
                    const auto *f20 = (const uint16_t *)buf_l1;
                    auto *ij = (float *)inj_l1;
                    for (uint32_t r = 0u; r < 64u; ++r)
                        for (uint32_t s = 0u; s < 4u; ++s) ij[r * 4u + s] = q38_bf16_to_f32(f20[r * 16u + s]);
                }
                FENCE_L1();
                if (save_inj_addr != 0u)
                    noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[lch], save_inj_addr + (lgm >> 3) * 1024u, inj_l1,
                                       1024u, ID_OUT_WR, true, w & 3u);
                if (save_coeff_addr != 0u)
                    noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[lch], save_coeff_addr + (lgm >> 3) * 1024u, cf_l1,
                                       1024u, ID_OUT_WR, true, (w + 1u) & 3u);
                noc_wait_id(NOC1_BASE, ID_OUT_WR);
            }
        }
    }
    pf_sync_chip();
}

// Phase 5: Reads `4352 B` BFP8 `norm_res` + `4352 B` BFP8 `gr_up` (47% less DRAM BW!) with double-buffered async reads
// & writes -> writes BF16 (`8192 B`) OR BFP8 (`4352 B` = 2x faster DRAM8-AG!) `x_act_addr`!
[[gnu::noinline, gnu::optimize("Os")]] static void pf_gr_phase5_mix_ag(const PfScratchDesc &sc, uint32_t seq_len, uint32_t valid_len,
                                                  bool out_bfp8 = false) {
    const uint32_t t_sf0 = wall_clock_lo();
    const uint32_t nc = g_cfg.num_chips, w = g_cfg.core_idx, nw = g_cfg.num_cores;
    const uint32_t t_loc = seq_len / nc, sm = t_loc >> 6, ch_slots = (sm + 7u) >> 3;
    const uint32_t x_blk_b = out_bfp8 ? kPfBfp8BlkBytes : TT_MM_BF16_BLOCK_BYTES;
    const uint32_t x_ch_sh = ch_slots * 40u * x_blk_b;
    const uint32_t x_dst_base = sc.x_act_addr + g_cfg.chip_idx * x_ch_sh;
    const uint32_t t_base = g_cfg.chip_idx * t_loc;
    const uint32_t n_tasks = sm * 40u;
    const uint32_t t_lo = (n_tasks * w) / nw, t_hi = (n_tasks * (w + 1u)) / nw;

    constexpr uint32_t kInSlot = 0x00A000u; // 40 KB > 8 x 4352 B = 34,816 B (4 nrm + 4 up double-buffered!)
    const uint32_t in_l1 = TT_PF_L1_ARENA_ADDR;              // 2 x 40 KB = 80 KB
    const uint32_t out_l1 = TT_PF_L1_ARENA_ADDR + 0x016000u; // 2 x 8192 B = 16 KB

    auto issue_in = [&](uint32_t task, uint32_t dst_l1, uint32_t id) {
        const uint32_t lgm = task / 40u, gn = task - lgm * 40u, lch = lgm & 7u;
        const uint32_t gm_160 = (lgm >> 3) * (160u * kPfBfp8BlkBytes);
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t off = gm_160 + (s * 40u + gn) * kPfBfp8BlkBytes;
            noc_read_async(g_cfg.dram_noc0[lch], sc.norm_res_addr + off, dst_l1 + s * 4352u, kPfBfp8BlkBytes, id,
                           (w + s) & 3u);
            noc_read_async(g_cfg.dram_noc0[lch], sc.gr_up_addr + off, dst_l1 + (4u + s) * 4352u, kPfBfp8BlkBytes, id,
                           (w + s + 1u) & 3u);
        }
    };

    if (t_lo < t_hi) {
        issue_in(t_lo, in_l1, 0u);
        pf_vec_setup(!out_bfp8);
        if (out_bfp8) pf_vec_set_pack_bfp8_16t();
        pf_vec_set_unpack_bfp8_16t();
        if (!g_trisc_running) pf_trisc_hw_init_and_start();
        const uint32_t s_i = trisc_issue(0u, TT_MM_TRISC_MOE_INIT, 2u | (63u << 8), 64u);
        trisc_wait(0u, s_i);
    }
    for (uint32_t task = t_lo; task < t_hi; ++task) {
        const uint32_t idx = task - t_lo, sl = idx & 1u;
        const uint32_t cur_in = in_l1 + sl * kInSlot;
        const uint32_t cur_out = out_l1 + sl * 8192u;
        if (task + 1u < t_hi)
            issue_in(task + 1u, in_l1 + (sl ^ 1u) * kInSlot, sl ^ 1u);
        if (idx >= 2u)
            noc_wait_id(NOC1_BASE, sl ? ID_OUT_WR : (ID_OUT_WR - 1u));
        noc_wait_id(NOC0_BASE, sl);

        const uint32_t lgm = task / 40u, gn = task - lgm * 40u, lch = lgm & 7u;
        const uint32_t tg0 = t_base + (lgm << 6);
        const bool partial = (tg0 + 64u > valid_len);
        const uint32_t vr = partial ? ((tg0 < valid_len) ? (valid_len - tg0) : 0u) : 64u;
        const uint32_t flags = (out_bfp8 ? 1u : 0u) | (vr << 8) | ((idx == 0u ? 1u : 0u) << 16);
        const uint32_t s0 = trisc_issue(0u, TT_MM_TRISC_GR_P5, cur_in, cur_out, flags);
        const uint32_t s1 = trisc_issue(1u, TT_MM_TRISC_GR_P5, cur_in, cur_out, flags);
        const uint32_t s2 = trisc_issue(2u, TT_MM_TRISC_GR_P5, cur_in, cur_out, flags);
        trisc_wait(0u, s0);
        trisc_wait(1u, s1);
        trisc_wait(2u, s2);
        FENCE();
        if (partial && vr < 64u && (vr & 3u) != 0u) {
            if (!out_bfp8) {
                for (uint32_t fc = 0u; fc < 4u; ++fc) {
                    auto *op = (uint32_t *)(cur_out + fc * 2048u + vr * 32u);
                    for (uint32_t u = 0u; u < (64u - vr) * 8u; ++u) op[u] = 0u;
                }
            } else {
                for (uint32_t fc = 0u; fc < 4u; ++fc) {
                    auto *ep = (uint8_t *)(cur_out + fc * 64u);
                    for (uint32_t r = vr; r < 64u; ++r) ep[r] = 0u;
                    auto *dp = (uint32_t *)(cur_out + 256u + fc * 1024u + vr * 16u);
                    for (uint32_t u = 0u; u < (64u - vr) * 4u; ++u) dp[u] = 0u;
                }
            }
            FENCE_L1();
        }
        const uint32_t dst_off = ((lgm >> 3) * 40u + gn) * x_blk_b;
        noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[lch], x_dst_base + dst_off, cur_out, x_blk_b,
                             sl ? ID_OUT_WR : (ID_OUT_WR - 1u), w & 3u);
    }
    noc_wait_id(NOC1_BASE, ID_OUT_WR);
    noc_wait_id(NOC1_BASE, ID_OUT_WR - 1u);
    if (out_bfp8) cfg(68u, 0u);
    pf_sync_chip();
    const uint32_t t_ag0 = wall_clock_lo();
    if (nc > 1u)
        pf_eth_dram8_sync(x_dst_base, sc.x_act_addr, x_ch_sh, false);
    if (g_cfg.is_root) {
        g_gr_diag.c_p5_sf += t_ag0 - t_sf0;
        g_gr_diag.c_p5_ag += wall_clock_lo() - t_ag0;
    }
}

// Standalone 32-lane SFPU GR-Write from face-tiled MoE AG (BF16 or BFP8!) -> updates BF16 `H_res` (before PLE & Term GR!).
[[gnu::noinline]] static void pf_gr_write_only_moe(const PfScratchDesc &sc, uint32_t seq_len, uint32_t valid_len,
                                                   uint32_t prev_coeff_addr, bool prev_is_bfp8 = false) {
    const uint32_t nc = g_cfg.num_chips, w = g_cfg.core_idx, nw = g_cfg.num_cores;
    const uint32_t t_loc = seq_len / nc, sm = t_loc >> 6, t_base = g_cfg.chip_idx * t_loc;
    const uint32_t n_tasks = sm * 40u;
    const uint32_t t_lo = (n_tasks * w) / nw, t_hi = (n_tasks * (w + 1u)) / nw;

    const uint32_t inj_l1 = TT_PF_L1_ARENA_ADDR;             // 1024 B precomputed coeff[4][64]
    const uint32_t cf_l1 = TT_PF_L1_ARENA_ADDR + 0x01000u;   // 8 KB BF16 broadcast coeff
    const uint32_t po_l1 = TT_PF_L1_ARENA_ADDR + 0x05000u;   // 8192 B BF16
    const uint32_t hr_l1 = TT_PF_L1_ARENA_ADDR + 0x08000u;   // 2 x 8192 B BF16 double-buffered!

    pf_vec_setup(true);
    uint32_t cur_lgm = 0xFFFFFFFFu, wr_cnt = 0u;
    for (uint32_t task = t_lo; task < t_hi; ++task) {
        const uint32_t lgm = task / 40u, gn = task - lgm * 40u, lch = lgm & 7u;
        const uint32_t tg0 = t_base + (lgm << 6);
        if (lgm != cur_lgm) {
            noc_read_sync(g_cfg.dram_noc0[lch], prev_coeff_addr + (lgm >> 3) * 1024u, inj_l1, 1024u);
            const auto *cf_in = (const float *)inj_l1;
            for (uint32_t s = 0u; s < 4u; ++s) {
                auto *cf = (uint32_t *)(cf_l1 + s * 2048u);
                for (uint32_t r = 0u; r < 64u; ++r) {
                    const uint16_t bv = q38_f32_to_bf16((tg0 + r < valid_len) ? cf_in[s * 64u + r] : 0.0f);
                    const uint32_t pk = uint32_t(bv) | (uint32_t(bv) << 16);
                    uint32_t *row = cf + r * 8u;
                    for (uint32_t l = 0u; l < 8u; ++l) row[l] = pk;
                }
            }
            FENCE_L1();
            cur_lgm = lgm;
        }
        pf_gr_load_prev_out_to_dst(sc, seq_len, lgm, gn, false, true, po_l1, 0u, prev_is_bfp8);
        if (prev_is_bfp8) pf_vec_set_unpack_bf16_64();
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t h_off = pf_hres_blk_off(s, lgm, gn), sl = wr_cnt & 1u;
            const uint32_t cur_hr = hr_l1 + sl * 8192u;
            if (wr_cnt >= 2u) noc_wait_id(NOC1_BASE, sl ? ID_OUT_WR : (ID_OUT_WR - 1u));
            noc_read_chunked(g_cfg.dram_noc0[lch], sc.hres_addr + h_off, cur_hr, 8192u, ID_AUX0, (w + s) & 3u);
            noc_wait_id(NOC0_BASE, ID_AUX0);
            pf_vec_unpack_bf16_fast(cf_l1 + s * 2048u, 64u, 128u);
            for (uint32_t fc = 0u; fc < 4u; ++fc) {
                const uint32_t d_hr = (fc & 1u) * 64u, pbase = 256u + fc * 64u;
                if (fc >= 2u) TTI_STALLWAIT(STALL_MATH | STALL_UNPACK, WAIT_SFPU | WAIT_PACK);
                pf_vec_unpack_bf16_fast(cur_hr + fc * 2048u, 64u, d_hr);
                for (uint32_t b = 0u; b < 16u; ++b)
                    for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                        const uint32_t dr = b * 4u + eo;
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d_hr + dr));
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, pbase + dr));
                        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 128u + dr));
                        TTI_SFPMAD(1u, 2u, 0u, 0u, 0u);
                        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d_hr + dr));
                    }
                pf_vec_pack(d_hr, 16u, cur_hr + fc * 2048u);
            }
            wait_tensix(WAIT_PACK);
            FENCE();
            noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[lch], sc.hres_addr + h_off, cur_hr, 8192u,
                                 sl ? ID_OUT_WR : (ID_OUT_WR - 1u), (w + s) & 3u);
            ++wr_cnt;
        }
    }
    noc_wait_id(NOC1_BASE, ID_OUT_WR);
    noc_wait_id(NOC1_BASE, ID_OUT_WR - 1u);
    pf_sync_chip();
}

// Complete BFP8 sequence-sharded GR step (`BFP8 norm_res -> a_bfp8 down -> SiLU -> o_bfp8 up -> Mix + DRAM8-AG`).
[[gnu::noinline]] static void pf_run_gr_step(const PfGrDesc &gr, const PfScratchDesc &sc, uint32_t seq_len,
                                             uint32_t valid_len, bool has_prev_out, bool prev_is_rs,
                                             bool prev_is_moe_640, uint32_t prev_coeff_addr, uint32_t save_coeff_addr,
                                             bool out_bfp8 = false, bool prev_is_bfp8 = false,
                                             uint32_t *async_ag_seq = nullptr, uint32_t prev_eth_seq = 0u,
                                             bool wait_prev_eth = false) {
    if ((gr.down_n_blocks & 0x100u) != 0u) {
        pf_run_gr_fused(gr, sc, seq_len, valid_len, has_prev_out, prev_is_rs, prev_is_moe_640, prev_coeff_addr,
                        save_coeff_addr, out_bfp8, prev_is_bfp8, 0u, nullptr, async_ag_seq, prev_eth_seq,
                        wait_prev_eth);
        return;
    }
    if (prev_eth_seq != 0u) pf_eth_dram8_wait(prev_eth_seq);
    if (wait_prev_eth) pf_sync_chip();
    const uint32_t sm = (seq_len / g_cfg.num_chips) >> 6;
    const uint32_t t0 = wall_clock_lo();
    pf_gr_phase1_write_norm(gr, sc, seq_len, valid_len, has_prev_out, prev_is_rs, prev_is_moe_640, prev_coeff_addr,
                            prev_is_bfp8);
    const uint32_t t1 = wall_clock_lo();
    pf_run_trisc_mm(sm, 640u, gr.down_n_blocks & 0xFFu, 40u, TT_MM_FMT_BFP8, 1u, sc.norm_res_addr, gr.down_mm_addr,
                    sc.gr_ctrl_addr, 1u | 8u, true, g_brisc_tensix_dirty); // a_bfp8 = true (bit 3)!
    g_brisc_tensix_dirty = false;
    pf_gr_phase3_ctrl_silu(gr, sc, seq_len, 0u, save_coeff_addr);
    pf_run_trisc_mm(sm, 20u, 160u, 20u, TT_MM_FMT_BFP8, 1u, sc.gr_ctrl_addr + kGrActInOff, gr.up_mm_addr, sc.gr_up_addr,
                    1u | 16u, true, g_brisc_tensix_dirty); // o_bfp8 = true (bit 4), k_steps = 1!
    g_brisc_tensix_dirty = false;
    const uint32_t t2 = wall_clock_lo();
    if (g_cfg.is_root) {
        g_gr_diag.c_p1 += t1 - t0;
        g_gr_diag.c_mm += t2 - t1;
    }
    pf_gr_phase5_mix_ag(sc, seq_len, valid_len, out_bfp8);
}

} // namespace q38pf
