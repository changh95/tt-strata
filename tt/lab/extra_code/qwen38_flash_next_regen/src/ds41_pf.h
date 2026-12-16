// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// tt-strata Q-D D3-5b: the prefill ops of the DeepSeek image (docs/tt/deepseek-lab.md, "D3-5b" and its revision). A chunk's tokens
// go through the decode image's own matvec, 32 tokens a pass: batch_mtp's multi-row mvmul (R <= 32 rows a staged strip) with the
// weights in their decode layout (strip s on DRAM channel s & 7 at base + (s >> 3) * strip bytes).
#pragma once

// One pass's tokens on every core (multicast): groups of 8 rows, [4][K/16][8][16] BF16, in the shared X_ACT + SUB_BUF span.
#define TT_DS41_L1_PF_X_ADDR TT_BM_L1_X_ACT_ADDR
#define TT_DS41_PF_X_BYTES (TT_DS41_L1_W_STAGE_ADDR - TT_BM_L1_X_ACT_ADDR)   // 620 KB: K up to 9,920 in one pass
#define TT_DS41_PF_PASS 32u

static_assert(TT_BM_L1_SUB_BUF_ADDR + 0x73000u == TT_DS41_L1_W_STAGE_ADDR, "the pass buffer is X_ACT + SUB_BUF");

// Y = X W^T over m tokens. W: n_strips strips of 16 rows and k columns (wfmt; sb bytes a strip in DRAM). X: pass p (tokens
// [32 p, 32 p + 32)) at x_dram + p * k * 64 on DRAM channel 0, [4][k/16][8][16] BF16, rows past m zero. Y: strip s's
// [m_pad][16] F32 (m_pad = m rounded up to 32) on channel s & 7 at y_dram + (s >> 3) * m_pad * 64. BFP4 at LoFi, BFP8 and BF16 at
// HiFi2 (as decode). Every core of the chip calls it; returns false (nothing done) if k does not fit a pass or a strip a slot.
struct Ds41PfMm {
    uint32_t w_dram, k, n_strips, wfmt, sb, x_dram, m, y_dram;
};

[[maybe_unused]] static bool ds41_pf_mm(const Ds41PfMm &a) {
    if (a.k * 64u > TT_DS41_PF_X_BYTES || a.sb > TT_DS41_W_SLOT_STRIDE || a.k % 16u != 0u || a.m == 0u) {
        return false;
    }
    const uint32_t k_tiles = a.k / 16u, gstride = k_tiles * 256u;
    const uint32_t m_pad = (a.m + TT_DS41_PF_PASS - 1u) & ~(TT_DS41_PF_PASS - 1u);
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const uint32_t count = (!g_cfg.is_lead && a.n_strips > h) ? ((a.n_strips - 1u - h) / nh + 1u) : 0u;
    const bool hifi2 = a.wfmt != TT_Q38_WFMT_BFP4;
    for (uint32_t p = 0u; p * TT_DS41_PF_PASS < a.m; ++p) {
        const uint32_t left = a.m - p * TT_DS41_PF_PASS;
        const uint32_t rows = left < TT_DS41_PF_PASS ? left : TT_DS41_PF_PASS;
        const uint32_t ng = (rows + 7u) >> 3;
        // 1. the root brings the pass's tokens from DRAM and multicasts them
        ++g_round;
        if (g_cfg.core_idx == 0u) {
            noc_read_async(g_cfg.dram_coord[0], a.x_dram + p * a.k * 64u, TT_DS41_L1_PF_X_ADDR, ng * gstride, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            mcast_all_src_dst(TT_DS41_L1_PF_X_ADDR, TT_DS41_L1_PF_X_ADDR, ng * gstride);
            round_barrier_all(nh, g_round);
        } else if (!g_cfg.is_lead) {
            round_contribute(0u, 0u, 0u, h, g_round);
            wait_round(g_round);
        } else {
            wait_round(g_round);
        }
        // 2. each helper streams its strips through the two staging slots and multiplies each by the pass's rows
        ++g_round;
        if (!g_cfg.is_lead) {
            if (count > 0u) {
                wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
                mvmul_setup(a.wfmt, k_tiles, TT_DS41_L1_PF_X_ADDR, true, false);
                for (uint32_t i = 0u; i < 2u && i < count; ++i) {
                    const uint32_t s = h + i * nh;
                    noc_read_async(g_cfg.dram_coord[s & 7u], a.w_dram + (s >> 3) * a.sb,
                                   TT_DS41_L1_W_STAGE_ADDR + (i & 1u) * TT_DS41_W_SLOT_STRIDE, a.sb, i & 1u);
                }
                uint32_t wr_infl = 0u;
                for (uint32_t i = 0u; i < count; ++i) {
                    const uint32_t s = h + i * nh;
                    const uint32_t slot = i & 1u;
                    noc_wait_id(NOC0_BASE, slot);
                    const uint32_t stage = TT_DS41_L1_W_STAGE_ADDR + slot * TT_DS41_W_SLOT_STRIDE;
                    const uint32_t out_l1 = TT_DS41_L1_GEN_SCRATCH_ADDR + (i & 7u) * (4u * 512u);
                    if (wr_infl == 8u) {
                        noc_wait_id(NOC0_BASE, ID_SYNC);
                        wr_infl = 0u;
                    }
                    uint32_t nc = 0u, na = 0u, nb = 0u;
                    if (i + 2u < count) {
                        const uint32_t ns = h + (i + 2u) * nh;
                        nc = g_cfg.dram_coord[ns & 7u];
                        na = a.w_dram + (ns >> 3) * a.sb;
                        nb = a.sb;
                    }
                    if (hifi2) {
                        mvmul_strip_groups<true>(stage, TT_DS41_L1_PF_X_ADDR, gstride, out_l1, 512u, k_tiles, a.wfmt, rows, nc, na, nb, slot);
                    } else {
                        mvmul_strip_groups<false>(stage, TT_DS41_L1_PF_X_ADDR, gstride, out_l1, 512u, k_tiles, a.wfmt, rows, nc, na, nb, slot);
                    }
                    noc_write_async(g_cfg.dram_coord[s & 7u], a.y_dram + (s >> 3) * m_pad * 64u + p * (TT_DS41_PF_PASS * 64u), out_l1,
                                    ng * 512u, ID_SYNC);
                    ++wr_infl;
                }
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
            round_contribute(0u, 0u, 0u, h, g_round);
            wait_round(g_round);
        } else if (g_cfg.core_idx == 0u) {
            round_barrier_all(nh, g_round);
        } else {
            wait_round(g_round);
        }
    }
    return true;
}
