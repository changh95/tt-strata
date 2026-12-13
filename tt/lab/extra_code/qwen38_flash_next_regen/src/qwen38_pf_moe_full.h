// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Full MoE Prefill Layer (`src/qwen38_pf_moe_full.h`):
// - Batched router + shared gate (`trisc_mm`) -> parallel Top-10 & 2-wave LPT
// - Shared expert: `sh_gu` (`trisc_mm` [T,2560]x[2560,320]) -> SFPU `SiLU(g)*u*sh_gate` -> `DRAM8-AG` `[T,160]->[T,640]`
//   -> `sh_dn` (`trisc_mm` [T,640]x[640,640/2560])
// - Routed experts: 120-worker single-copy BFP4 2-wave `gate_up + AG + down_proj` scattered directly by `(tok, k)`
// - Deterministic `k = 0..K-1` FP32 combine + shared expert add -> `[T, 640]` -> `DRAM8-AG` into `sc.rs_dst_addr`!
#pragma once

#include "qwen38_pf_gdn.h"
#include "qwen38_pf_moe.h"

namespace q38pf {

inline uint32_t g_moe_sub[11]{}; // [0]=rtr [1]=xt [2]=grp [3]=sh_gu [4]=sh_sf_ag [5]=sh_dn [6]=gu [7]=gu_ag [8]=dn [9]=comb [10]=comb_ag

// Shared expert Part 1a: `sh_gu` (`[T, 2560] x [2560, 320]`) — overlaps async `rtr_ag`!
[[gnu::noinline]] static void pf_moe_run_shared_gu_mm(const PfLayerDesc &ld, const PfScratchDesc &sc, uint32_t seq_len,
                                                      bool a_bfp8 = false) {
    const uint32_t ts0 = wall_clock_lo();
    const uint32_t m_blocks = seq_len >> 6;
    const uint32_t a_mode = pf_xact_a_mode(seq_len) | (a_bfp8 ? 8u : 0u);
    const uint32_t sh_gu_out = sc.aux_work_addr + kMoeShGuOff; // 5 N-blocks x m_blocks/8 x 8192 B (<= 320 KB/ch)
    const uint32_t sh_sf = (ld.sh_wfmt == TT_MM_FMT_BF16) ? 8u : 16u;
    const uint32_t sh_ph = (ld.sh_wfmt == TT_MM_FMT_BF16) ? 2u : 1u;

    pf_run_trisc_mm(m_blocks, TT_Q38_DIM / 16u, 5u, sh_sf, ld.sh_wfmt, sh_ph, sc.x_act_addr, ld.sh_gu_mm_addr, sh_gu_out,
                    1u | a_mode, true, g_brisc_tensix_dirty);
    g_brisc_tensix_dirty = false;
    if (g_cfg.is_root) g_moe_sub[3] += wall_clock_lo() - ts0;
}

// Shared expert Part 1b: `SiLU(gate)*up*sh_gate` + starts async `DRAM8-AG` (hidden behind pure-L1 `ext` + `xt`!)
[[gnu::noinline]] static uint32_t pf_moe_run_shared_sf(const PfScratchDesc &sc, uint32_t seq_len, uint32_t valid_len) {
    const uint32_t ts1 = wall_clock_lo();
    const uint32_t nc = g_cfg.num_chips, w = g_cfg.core_idx, nw = g_cfg.num_cores;
    const uint32_t m_blocks = seq_len >> 6;
    const uint32_t sh_gu_out = sc.aux_work_addr + kMoeShGuOff;

    // 2. 120-core `(gm, fh)` TTI_REPLAY 32-lane SFPU `SiLU(gate) * up * sh_gate` -> `sc.sub_in_addr`!
    const uint32_t m_per_ch = (m_blocks + 7u) >> 3;
    const uint32_t sh_ag_ch = m_per_ch * 10u * 2048u; // 10 faces x 64 rows x 32 B = 20,480 B/M-blk (64B aligned!)
    const uint32_t my_sh_dst = sc.sub_in_addr + g_cfg.chip_idx * sh_ag_ch;

    const auto *tr = (const PfTokRouteLite *)(TT_PF_L1_ARENA_ADDR + kMoeL1TokRtsOff);
    const uint32_t g_l1 = TT_PF_L1_ARENA_ADDR;             // 2 x 4 KB double-buffered!
    const uint32_t u_l1 = TT_PF_L1_ARENA_ADDR + 0x04000u;  // 2 x 4 KB double-buffered!
    const uint32_t sg_l1 = TT_PF_L1_ARENA_ADDR + 0x0C000u; // 64 rows x 64 B = 4 KB (sh_gate broadcast per row!)
    const uint32_t o_l1 = TT_PF_L1_ARENA_ADDR + 0x0E000u;  // 2 x 4 KB double-buffered!

    pf_vec_setup(true);
    pf_sfpu_load_sigmoid_lut();
    const uint32_t n_sh_tasks = m_blocks * 5u; // 320 @ T=4096 (2 faces/task -> eliminates 128/120 2x tail skew!)
    auto issue_sh_in = [&](uint32_t tk, uint32_t sl) {
        const uint32_t gm = tk / 5u, fh = tk - gm * 5u, ch = gm & 7u, f_off = fh * 2u * 2048u;
        const uint32_t gm_base = sh_gu_out + (gm >> 3) * (5u * TT_MM_BF16_BLOCK_BYTES);
        const uint32_t id = sl ? ID_AUX1 : ID_AUX0;
        noc_read_chunked(g_cfg.dram_noc0[ch], gm_base + f_off, g_l1 + sl * 4096u, 4096u, id, w & 3u);
        noc_read_chunked(g_cfg.dram_noc0[ch], gm_base + 10u * 2048u + f_off, u_l1 + sl * 4096u, 4096u, id, (w + 1u) & 3u);
    };
    if (w < n_sh_tasks) issue_sh_in(w, 0u);
    uint32_t it_sh = 0u;
    for (uint32_t tk = w; tk < n_sh_tasks; tk += nw, ++it_sh) {
        const uint32_t sl = it_sh & 1u, gm = tk / 5u, fh = tk - gm * 5u, ch = gm & 7u, t0 = gm << 6, f_off = fh * 2u * 2048u;
        const uint32_t cg = g_l1 + sl * 4096u, cu = u_l1 + sl * 4096u, co = o_l1 + sl * 4096u;
        const uint32_t wid = sl ? ID_OUT_WR : (ID_OUT_WR - 1u);
        if (tk + nw < n_sh_tasks) issue_sh_in(tk + nw, sl ^ 1u);
        if (it_sh >= 2u) noc_wait_id(NOC1_BASE, wid);
        auto *sgf = (float *)sg_l1;
        for (uint32_t r = 0u; r < 64u; ++r) {
            const float sg = (t0 + r < valid_len) ? q38_bf16_to_f32(tr[t0 + r].sh_gate_bf16) : 0.0f;
            float *row = sgf + r * 16u;
            for (uint32_t l = 0u; l < 16u; ++l)
                row[l] = sg;
        }
        FENCE_L1();
        noc_wait_id(NOC0_BASE, sl ? ID_AUX1 : ID_AUX0);

        pf_vec_restore_f32_unpack();
        pf_vec_unpack_f32(sg_l1, 16u, 128u); // Dst[128..191] = sh_gate (persists across both faces!)
        wait_tensix(WAIT_UNPACK0);
        for (uint32_t f = 0u; f < 2u; ++f) {
            const uint32_t dg = (f & 1u) ? 192u : 0u;
            if (f == 0u) pf_vec_unpack_bf16(cg, 64u, dg);
            else pf_vec_unpack_bf16_fast(cg + f * 2048u, 64u, dg);
            pf_vec_unpack_bf16_fast(cu + f * 2048u, 64u, 64u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            if (dg == 0u) {
                for (uint32_t b = 0u; b < 16u; ++b) {
                    TTI_SFPLOAD(3u, 3u, 0u, 0u); pf_sfpu_silu_lut_l3();
                    TTI_SFPLOAD(7u, 3u, 0u, 64u); TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
                    TTI_SFPLOAD(7u, 3u, 0u, 128u); TTI_SFPMUL(3u, 7u, 9u, 3u, 0u); TTI_SFPSTORE(3u, 3u, 0u, 0u);
                    TTI_SFPLOAD(3u, 3u, 0u, 2u); pf_sfpu_silu_lut_l3();
                    TTI_SFPLOAD(7u, 3u, 0u, 66u); TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
                    TTI_SFPLOAD(7u, 3u, 0u, 130u); TTI_SFPMUL(3u, 7u, 9u, 3u, 0u); TTI_SFPSTORE(3u, 3u, 0u, 2u);
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                }
            } else {
                for (uint32_t b = 0u; b < 16u; ++b) {
                    TTI_SFPLOAD(3u, 3u, 0u, 192u); pf_sfpu_silu_lut_l3();
                    TTI_SFPLOAD(7u, 3u, 0u, 64u); TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
                    TTI_SFPLOAD(7u, 3u, 0u, 128u); TTI_SFPMUL(3u, 7u, 9u, 3u, 0u); TTI_SFPSTORE(3u, 3u, 0u, 192u);
                    TTI_SFPLOAD(3u, 3u, 0u, 194u); pf_sfpu_silu_lut_l3();
                    TTI_SFPLOAD(7u, 3u, 0u, 66u); TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
                    TTI_SFPLOAD(7u, 3u, 0u, 130u); TTI_SFPMUL(3u, 7u, 9u, 3u, 0u); TTI_SFPSTORE(3u, 3u, 0u, 194u);
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                }
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            pf_vec_pack(dg, 16u, co + f * 2048u);
        }
        wait_tensix(WAIT_PACK);
        FENCE();
        noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[ch], my_sh_dst + (gm >> 3) * (10u * 2048u) + f_off, co,
                             4096u, wid, w & 3u);
    }
    noc_wait_id(NOC1_BASE, ID_OUT_WR);
    noc_wait_id(NOC1_BASE, ID_OUT_WR - 1u);
    pf_sync_chip();

    // 3. Start async `DRAM8-AG` `[T, 160]` -> `[T, 640]` on 4ch (overlapped behind pure-L1 `ext` + `xt` -> 0 ms!)
    uint32_t sh_ag_seq = 0u;
    if (nc > 1u) {
        sh_ag_seq = pf_eth_dram8_start(my_sh_dst, sc.sub_in_addr, sh_ag_ch, false);
    }
    if (g_cfg.is_root) {
        g_moe_sub[4] += wall_clock_lo() - ts1;
    }
    return sh_ag_seq;
}

// Direct `(gm, h5)` 64-row x 5-N-block BFP8 combine + shared add -> `4352 B` BFP8 `DRAM8-AG` (2x less Ethernet + 2x less GR read!)
// `top_k` (Q-L B1b): only partials k < K are summed (the 10-slot stride stays; slots k >= K are never written).
[[gnu::noinline]] static void pf_moe_combine_and_ag(const PfScratchDesc &sc, uint32_t seq_len, uint32_t valid_len,
                                                    uint32_t top_k, bool use_l1_parts = false, bool swi_fp8 = false,
                                                    uint32_t *async_comb_seq = nullptr) {
    const uint32_t nc = g_cfg.num_chips, w = g_cfg.core_idx, nw = g_cfg.num_cores;
    const uint32_t n_blk64 = (TT_Q38_DIM / nc) >> 6, n_h5 = n_blk64 / 5u; // 2 on 4ch, 8 on 1ch
    const uint32_t m_blocks = seq_len >> 6, sm = m_blocks / nc, ch_slots = (sm + 7u) >> 3;
    const uint32_t parts_dram = sc.aux_work_addr + kMoePartsOff;
    // 4-chip `DRAM8-RS` All-to-All: each chip sends ONLY target chip's `T/4` slice -> 4x less Ethernet (`6.0->1.5 ms`)!
    const uint32_t sh_rs_moe = ch_slots * n_blk64 * 4352u;
    const uint32_t comb_src = sc.aux_work_addr + kMoeSwigluOff; // Dead after down_proj, 100% disjoint from sh_raw (rs_src)!
    const uint32_t n_tasks = m_blocks * n_h5; // 128 @ T=4096 (0..119 in local L1 `parts_l1`, 120..127 from DRAM!)

    const uint32_t rts_l1 = TT_PF_L1_ARENA_ADDR;              // 2 x 8 KB double-buffered (overflow tk >= 120 only!)
    const uint32_t rts_sum = TT_PF_L1_ARENA_ADDR + 0x004000u; // 64 x 640 B = 40 KB
    const uint32_t rts_tr = TT_PF_L1_ARENA_ADDR + 0x00E000u;  // 5 x 8192 B = 40 KB
    const uint32_t sh_raw = TT_PF_L1_ARENA_ADDR + 0x018000u;  // 5 x 8192 B = 40 KB
    const uint32_t out_bf8 = TT_PF_L1_ARENA_ADDR + 0x022000u; // 2 x 22,528 B (ends 0x02D000!)
    const uint32_t ov_recv = TT_PF_L1_ARENA_ADDR + 0x030000u; // 40 KB (0x030000..0x03A000 << 0x084000!)
    const uint32_t parts_l1 = TT_PF_L1_ARENA_ADDR + 0x084000u;// 64 x 10 x 640 B = 400 KB (tk 0..119!)
    const uint32_t parts_l1_hi = TT_PF_L1_ARENA_ADDR + 0x0E8000u;// 8 x 10 x 640 B = 51.2 KB (tk 120..127 -> ZERO DRAM!)

    const uint32_t tc0 = wall_clock_lo();
    const bool ov_in_l1 = use_l1_parts && (n_tasks > nw) && (n_tasks <= nw + 8u) && (nw >= 64u);
    auto setup_sum10_replay = []() {
        pf_vec_setup(true);
        TTI_REPLAY(0u, 8u, 0u, 1u);
        TTI_SFPLOAD(0u, 3u, 0u, 0u);   TTI_SFPLOAD(1u, 3u, 0u, 64u); TTI_SFPADD(10u, 0u, 1u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 0u);
        TTI_SFPLOAD(0u, 3u, 0u, 2u);   TTI_SFPLOAD(1u, 3u, 0u, 66u); TTI_SFPADD(10u, 0u, 1u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 2u);
        TTI_REPLAY(8u, 8u, 0u, 1u);
        TTI_SFPLOAD(0u, 3u, 0u, 128u); TTI_SFPLOAD(1u, 3u, 0u, 64u); TTI_SFPADD(10u, 0u, 1u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 128u);
        TTI_SFPLOAD(0u, 3u, 0u, 130u); TTI_SFPLOAD(1u, 3u, 0u, 66u); TTI_SFPADD(10u, 0u, 1u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 130u);
    };
    auto sum10_rows_l1 = [&](uint32_t src_base, uint32_t dst_base, uint32_t nr) {
        for (uint32_t r = 0u; r < nr; ++r) {
            const uint32_t sl = r & 1u, da = sl ? 128u : 0u, r_st = sl ? 8u : 0u;
            const uint32_t cur_rts = src_base + r * (TT_Q38_TOP_K * 640u);
            if (r == 0u) pf_vec_unpack_bf16(cur_rts, 20u, da);
            else pf_vec_unpack_bf16_fast(cur_rts, 20u, da, (r >= 2u) ? WAIT_PACK : 0u);
            for (uint32_t k = 1u; k < top_k; ++k) {
                pf_vec_unpack_bf16_fast(cur_rts + k * 640u, 20u, 64u);
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                for (uint32_t b = 0u; b < 5u; ++b) {
                    tensix_instruction(TT_OP_REPLAY(r_st, 8u, 0u, 0u));
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            }
            pf_vec_pack(da, 5u, dst_base + r * 640u);
        }
        wait_tensix(WAIT_PACK);
    };
    // Pre-combine overflow tasks `120..127` in parallel across 64 cores (8 rows/core from local `parts_l1_hi` -> ZERO DRAM!)
    if (ov_in_l1) {
        const uint32_t n_ov = n_tasks - nw;
        if (w < n_ov * 8u) {
            const uint32_t ov_blk = w >> 3, sub8 = w & 7u, tk_ov = nw + ov_blk;
            const uint32_t gm_ov = tk_ov / n_h5, t0_ov = (gm_ov << 6) + (sub8 << 3);
            if (t0_ov < valid_len) {
                const uint32_t nr8 = (valid_len - t0_ov < 8u) ? (valid_len - t0_ov) : 8u;
                setup_sum10_replay();
                sum10_rows_l1(parts_l1_hi, rts_l1, nr8);
                FENCE();
                const uint32_t dst_a = ov_recv + sub8 * 5120u;
                if (ov_blk == w) {
                    auto *dp = (uint32_t *)dst_a;
                    const auto *sp = (const uint32_t *)rts_l1;
                    for (uint32_t u = 0u; u < nr8 * 160u; ++u) dp[u] = sp[u];
                } else {
                    noc_write_async_on(NOC0_BASE, g_cfg.core_coords[ov_blk], dst_a, rts_l1, nr8 * 640u, ID_UNI, true, w & 3u);
                    noc_wait_id(NOC0_BASE, ID_UNI);
                }
            }
        }
        pf_sync_chip();
    }
    uint32_t wr_idx = 0u;
    for (uint32_t tk = w; tk < n_tasks; tk += nw) {
        const bool in_l1 = use_l1_parts && (tk < nw);
        const bool pre_summed = ov_in_l1 && (tk >= nw);
        const uint32_t gm = tk / n_h5, h = tk - gm * n_h5, gm_ch = gm & 7u, t0 = gm << 6;
        const uint32_t o_sl = wr_idx & 1u, cur_out = out_bf8 + o_sl * 0x05800u;
        const uint32_t wr_id = o_sl ? ID_OUT_WR : (ID_OUT_WR - 1u);
        if (wr_idx >= 2u) noc_wait_id(NOC1_BASE, wr_id);
        if (t0 >= valid_len) {
            auto *zp = (uint32_t *)cur_out;
            for (uint32_t u = 0u; u < (5u * 4352u) / 4u; ++u) zp[u] = 0u;
            FENCE_L1();
            const uint32_t s_chip = (nc > 1u) ? (gm / sm) : 0u;
            const uint32_t lgm = (nc > 1u) ? (gm - s_chip * sm) : gm;
            const uint32_t lch = lgm & 7u;
            const uint32_t dst_off = ((lgm >> 3) * n_blk64 + h * 5u) * 4352u;
            const uint32_t dst_base =
                (nc == 1u || s_chip == g_cfg.chip_idx) ? (sc.rs_dst_addr + g_cfg.chip_idx * sh_rs_moe)
                                                       : (comb_src + s_chip * sh_rs_moe);
            noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[lch], dst_base + dst_off, cur_out, 5u * 4352u, wr_id,
                                 w & 3u);
            ++wr_idx;
            continue;
        }
        const uint32_t nt = (valid_len - t0 < 64u) ? (valid_len - t0) : 64u;
        // 1. Read ALL 5 blocks of `sh_dn` (40 KB contiguous!) + overlap token 0's routed partials if DRAM fallback!
        const uint32_t sh_off = ((gm >> 3) * n_blk64 + h * 5u) * 8192u;
        noc_read_chunked(g_cfg.dram_noc0[gm_ch], sc.rs_src_addr + sh_off, sh_raw, 5u * 8192u, ID_AUX0, w & 3u);
        if (!in_l1 && !pre_summed) {
            noc_read_chunked(g_cfg.dram_noc0[t0 & 7u], parts_dram + ((t0 >> 3) * n_h5 + h) * (TT_Q38_TOP_K * 640u),
                             rts_l1, TT_Q38_TOP_K * 640u, 0u, (w + 1u) & 3u);
        }

        // 2. Deterministic TTI_REPLAY 32-lane SFPU sum of `k = 0..9` (skipped when already pre_summed in `ov_recv`!)
        const uint32_t sum_src = pre_summed ? ov_recv : rts_sum;
        if (!pre_summed) {
            setup_sum10_replay();
            if (in_l1) {
                sum10_rows_l1(parts_l1, rts_sum, nt);
            } else {
                for (uint32_t r = 0u; r < nt; ++r) {
                    const uint32_t sl = r & 1u, da = sl ? 128u : 0u, r_st = sl ? 8u : 0u;
                    if (r + 1u < nt) {
                        const uint32_t tn = t0 + r + 1u;
                        noc_read_chunked(g_cfg.dram_noc0[tn & 7u],
                                         parts_dram + ((tn >> 3) * n_h5 + h) * (TT_Q38_TOP_K * 640u),
                                         rts_l1 + (sl ^ 1u) * 8192u, TT_Q38_TOP_K * 640u, sl ^ 1u, (w + r + 1u) & 3u);
                    }
                    noc_wait_id(NOC0_BASE, sl);
                    const uint32_t cur_rts = rts_l1 + sl * 8192u;
                    if (r == 0u) pf_vec_unpack_bf16(cur_rts, 20u, da);
                    else pf_vec_unpack_bf16_fast(cur_rts, 20u, da, (r >= 2u) ? WAIT_PACK : 0u);
                    for (uint32_t k = 1u; k < top_k; ++k) {
                        pf_vec_unpack_bf16_fast(cur_rts + k * 640u, 20u, 64u);
                        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                        for (uint32_t b = 0u; b < 5u; ++b) {
                            tensix_instruction(TT_OP_REPLAY(r_st, 8u, 0u, 0u));
                            TTI_INCRWC(0u, 4u, 0u, 0u);
                        }
                        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                    }
                    pf_vec_pack(da, 5u, rts_sum + r * 640u);
                }
                wait_tensix(WAIT_PACK);
            }
        }
        // 3. Hardware transpose `sum_src[nt][20][16]` -> `rts_tr[5 blk][4 fc][64 r][16]` with Dst16b ping-pong!
        pf_hw_tr_setup(false);
        uint32_t tr_s = 0u;
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t r0 = q * 16u;
            if (r0 < nt) {
                const uint32_t nr = (nt - r0 < 16u) ? (nt - r0) : 16u;
                pf_hw_tr_block8(sum_src + r0 * 640u, 640u, rts_tr + q * 512u, 2048u, nr, 8u, 16u, tr_s & 1u, tr_s >= 2u);
                ++tr_s;
                pf_hw_tr_block8(sum_src + r0 * 640u + 256u, 640u, rts_tr + 8u * 2048u + q * 512u, 2048u, nr, 8u, 16u,
                                tr_s & 1u, tr_s >= 2u);
                ++tr_s;
                pf_hw_tr_block8(sum_src + r0 * 640u + 512u, 640u, rts_tr + 16u * 2048u + q * 512u, 2048u, nr, 4u, 16u,
                                tr_s & 1u, tr_s >= 2u);
                ++tr_s;
            }
        }
        wait_tensix(WAIT_PACK);
        TTI_SETC16(1u, 0u);
        if (nt < 64u) {
            const uint32_t q0 = (nt + 15u) >> 4;
            for (uint32_t f = 0u; f < 20u; ++f) {
                auto *zp = (uint32_t *)(rts_tr + f * 2048u + q0 * 512u);
                for (uint32_t u = 0u; u < (4u - q0) * 128u; ++u) zp[u] = 0u;
            }
            FENCE_L1();
        }
        noc_wait_id(NOC0_BASE, ID_AUX0);

        // 4. Fused `scale * rts_tr + sh_raw` (`0.015625f` exact `2^-6` FP8 scale undo at 0 extra cycles!) -> `4352 B` BFP8 pack!
        pf_vec_setup(false);
        pf_vec_set_pack_bfp8_16t();
        pf_vec_set_unpack_bf16_64();
        tensix_instruction(TT_OP_SFPLOADI(6u, 0u, swi_fp8 ? 0x3C80u : 0x3F80u)); // 2^-6 exact undo or 1.0f!
        auto add_face = [](uint32_t fc) {
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            auto run = [](auto fl, auto fs) {
                for (uint32_t b = 0u; b < 16u; ++b) {
                    fl(0u); TTI_SFPLOAD(1u, 3u, 0u, 256u); TTI_SFPMAD(0u, 6u, 1u, 0u, 0u); fs(0u);
                    fl(2u); TTI_SFPLOAD(1u, 3u, 0u, 258u); TTI_SFPMAD(0u, 6u, 1u, 0u, 0u); fs(2u);
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                }
            };
            if (fc == 0u) run([](uint32_t e) { if (!e) TTI_SFPLOAD(0u, 3u, 0u, 0u); else TTI_SFPLOAD(0u, 3u, 0u, 2u); },
                              [](uint32_t e) { if (!e) TTI_SFPSTORE(0u, 3u, 0u, 0u); else TTI_SFPSTORE(0u, 3u, 0u, 2u); });
            else if (fc == 1u) run([](uint32_t e) { if (!e) TTI_SFPLOAD(0u, 3u, 0u, 64u); else TTI_SFPLOAD(0u, 3u, 0u, 66u); },
                                   [](uint32_t e) { if (!e) TTI_SFPSTORE(0u, 3u, 0u, 64u); else TTI_SFPSTORE(0u, 3u, 0u, 66u); });
            else if (fc == 2u) run([](uint32_t e) { if (!e) TTI_SFPLOAD(0u, 3u, 0u, 128u); else TTI_SFPLOAD(0u, 3u, 0u, 130u); },
                                   [](uint32_t e) { if (!e) TTI_SFPSTORE(0u, 3u, 0u, 128u); else TTI_SFPSTORE(0u, 3u, 0u, 130u); });
            else run([](uint32_t e) { if (!e) TTI_SFPLOAD(0u, 3u, 0u, 192u); else TTI_SFPLOAD(0u, 3u, 0u, 194u); },
                     [](uint32_t e) { if (!e) TTI_SFPSTORE(0u, 3u, 0u, 192u); else TTI_SFPSTORE(0u, 3u, 0u, 194u); });
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        };
        for (uint32_t b5 = 0u; b5 < 5u; ++b5) {
            for (uint32_t fc = 0u; fc < 4u; ++fc) {
                pf_vec_unpack_bf16_fast(rts_tr + b5 * 8192u + fc * 2048u, 64u, fc * 64u);
                pf_vec_unpack_bf16_fast(sh_raw + b5 * 8192u + fc * 2048u, 64u, 256u);
                add_face(fc);
            }
            pf_vec_pack_bfp8_4faces(0u, cur_out + b5 * 4352u);
            wait_tensix(WAIT_PACK);
        }
        FENCE();
        const uint32_t s_chip = (nc > 1u) ? (gm / sm) : 0u;
        const uint32_t lgm = (nc > 1u) ? (gm - s_chip * sm) : gm;
        const uint32_t lch = lgm & 7u;
        const uint32_t dst_off = ((lgm >> 3) * n_blk64 + h * 5u) * 4352u;
        const uint32_t dst_base =
            (nc == 1u || s_chip == g_cfg.chip_idx) ? (sc.rs_dst_addr + g_cfg.chip_idx * sh_rs_moe)
                                                   : (comb_src + s_chip * sh_rs_moe);
        noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[lch], dst_base + dst_off, cur_out, 5u * 4352u, wr_id, w & 3u);
        ++wr_idx;
    }
    noc_wait_id(NOC1_BASE, ID_OUT_WR);
    noc_wait_id(NOC1_BASE, ID_OUT_WR - 1u);
    cfg(68u, 0u);
    pf_sync_chip();
    const uint32_t tc1 = wall_clock_lo();
    if (nc > 1u) {
        if (async_comb_seq != nullptr) *async_comb_seq = pf_eth_dram8_start(comb_src, sc.rs_dst_addr, sh_rs_moe, true);
        else pf_eth_dram8_sync(comb_src, sc.rs_dst_addr, sh_rs_moe, true);
    }
    if (g_cfg.is_root) {
        g_moe_sub[9] += tc1 - tc0;
        g_moe_sub[10] += wall_clock_lo() - tc1;
    }
}

[[maybe_unused, gnu::noinline]] static void pf_run_moe_full_layer(const PfLayerDesc &ld, const PfScratchDesc &sc,
                                                                  uint32_t seq_len, uint32_t valid_len,
                                                                  bool a_bfp8 = false, bool swi_fp8 = false,
                                                                  uint32_t prev_eth_seq = 0u,
                                                                  bool wait_prev_eth = false,
                                                                  uint32_t *async_comb_seq = nullptr) {
    const uint32_t m_blocks = seq_len >> 6;
    const uint32_t a_mode = pf_xact_a_mode(seq_len) | (a_bfp8 ? 8u : 0u);
    const uint32_t rtr_sf = (ld.router_wfmt == TT_MM_FMT_BF16) ? 8u : 16u;
    const uint32_t rtr_ph = (ld.router_wfmt == TT_MM_FMT_BF16) ? 2u : 1u;
    const bool shard_rtr = (g_cfg.num_chips == 4u) && (m_blocks >= 32u) && ((m_blocks & 31u) == 0u) && (valid_len == seq_len);
    const uint32_t rtr_mb = shard_rtr ? (m_blocks >> 2) : m_blocks;
    const uint32_t x_blk_b = a_bfp8 ? 4352u : 8192u;
    const uint32_t rtr_a = shard_rtr ? (sc.x_act_addr + g_cfg.chip_idx * ((rtr_mb >> 3) * 40u * x_blk_b)) : sc.x_act_addr;
    const uint32_t rtr_n_blocks = (q38_moe_n_experts(ld.moe_ek) >> 6) + 1u; // E/64 expert blocks + the shared-gate block
    const uint32_t tm0 = wall_clock_lo();
    pf_run_trisc_mm(rtr_mb, TT_Q38_DIM / 16u, rtr_n_blocks, rtr_sf, ld.router_wfmt, rtr_ph, rtr_a, ld.router_mm_addr,
                    sc.aux_work_addr + kMoeRtrOutOff, 1u | (shard_rtr ? (a_bfp8 ? 8u : 0u) : a_mode), true,
                    g_brisc_tensix_dirty);
    g_brisc_tensix_dirty = false;
    const uint32_t tm1 = wall_clock_lo();
    const bool use_l1_xtok = a_bfp8 && (g_cfg.num_chips == 4u) && (g_cfg.num_cores == TT_PF_MAX_CORES) && (valid_len <= 4096u);
    if (!use_l1_xtok) {
        if (prev_eth_seq != 0u) pf_eth_dram8_wait(prev_eth_seq);
        if (wait_prev_eth) pf_sync_chip();
        prev_eth_seq = 0u;
        wait_prev_eth = false;
        pf_xact_to_xtok(seq_len, valid_len, sc.x_act_addr, sc.x_tok_addr, a_bfp8);
    }
    const uint32_t tm2 = wall_clock_lo();
    // Quad async Ethernet overlap:
    //  0) `GR_mlp x_act_ag` hidden behind local-shard `rtr_mm` + `Top-10` + `hist` (`-6.5 ms` @ 4K!)
    //  1) `rtr_ag` (48 KB) hidden behind `sh_gu` (3.5 ms)!
    //  2) `sh_ag` (1.3 MB) hidden behind pure-L1 `ext` + `xt` (11.1 ms)!
    //  3) `sh_dn` (0.4 MB) hidden inside `gu_ag` (15.5 ms)!
    const uint32_t slot_row = q38_slot_row_addr(ld.moe_slot_tab_addr, ld.moe_slot_gen_stride, g_expert_gen);
    const auto &gd = *(const PfGlobalDesc *)(TT_PF_L1_LAYERS_ADDR + kPfGlobalOff);
    const uint32_t layer_idx = uint32_t(&ld - (const PfLayerDesc *)TT_PF_L1_LAYERS_ADDR);
    const uint32_t hist_dram =
        (g_cfg.chip_idx == 0u && gd.pf_hist_dram_addr != 0u && layer_idx < TT_Q38_RLOG_LAYERS)
            ? (gd.pf_hist_dram_addr + layer_idx * 1024u)
            : 0u;
    const uint32_t rtr_ag_seq = pf_moe_route_and_group(seq_len, valid_len, sc.aux_work_addr, slot_row, ld.moe_ek, swi_fp8,
                                                       shard_rtr, prev_eth_seq, wait_prev_eth, hist_dram);
    const uint32_t tm3 = wall_clock_lo();
    pf_moe_run_shared_gu_mm(ld, sc, seq_len, a_bfp8);
    const uint32_t tm4 = wall_clock_lo();
    if (shard_rtr) pf_moe_route_finish(seq_len, valid_len, sc.aux_work_addr, slot_row, rtr_ag_seq, swi_fp8, hist_dram);
    const uint32_t tm5 = wall_clock_lo();
    if (g_cfg.is_root) {
        g_moe_sub[0] += tm1 - tm0;
        if (!use_l1_xtok) g_moe_sub[1] += tm2 - tm1;
        g_moe_sub[2] += (tm3 - tm2) + (tm5 - tm4);
    }
    const uint32_t sh_ag_seq = pf_moe_run_shared_sf(sc, seq_len, valid_len);
    const bool use_l1_parts = (g_cfg.num_chips == 4u) && (g_cfg.num_cores == TT_PF_MAX_CORES);
    uint32_t c_gu = 0u, c_dn = 0u;
    pf_run_moe_routed_4wave(ld, seq_len, valid_len, sc.x_tok_addr, sc.aux_work_addr, c_gu, c_dn, true, a_bfp8,
                            use_l1_xtok ? sc.x_act_addr : 0u, g_cfg.is_root ? &g_moe_sub[1] : nullptr, use_l1_parts,
                            swi_fp8, sh_ag_seq, sc.sub_in_addr, sc.rs_src_addr,
                            g_cfg.is_root ? &g_moe_sub[5] : nullptr);
    if (g_cfg.is_root) {
        g_moe_sub[6] += c_gu;
        g_moe_sub[7] += g_moe_diag.c_ag_wait;
        g_moe_sub[8] += c_dn;
    }
    pf_moe_combine_and_ag(sc, seq_len, valid_len, q38_moe_top_k(ld.moe_ek), use_l1_parts, swi_fp8, async_comb_seq);
}

} // namespace q38pf
