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

// ---------------------------------------------------------------------------------------------------------------------------------
// mHC over a chunk's n tokens (D3-5b-2), the decode arithmetic per token (ds41_mhc_math.h: owner partials, root sums in owner
// order + Sinkhorn, owner norm, owner post), so a token's results equal decode's bit for bit. Tokens go in blocks of 112: the 80
// owners compute every token's partials and send them to the token's reducer (helper i of the block), the reducers run
// ds41_mhc_root, the owners normalize. DRAM (each chip a full copy, as decode replicates mHC):
//   H:   owner o's block on channel o & 7 at h_dram + (o >> 3) * n * 1 KB; token t at + t * 1 KB: [4][64] F32
//   PRE: [n][4] F32 at pre_dram (channel 0): the pre-mix the token's next sub-block applies (decode's TT_DS41_L1_MHC_PRE_ADDR)
//   PAR: [n] Ds41MhcParams at par_dram (channel 0): this sub-block's parameters
//   XN:  the normed input in ds41_pf_mm's X layout (K = 5,120) at xn_dram (channel 0)
//   Y:   the sub-block's output [n][5120] F32 at y_dram (channel 0), for the post
#define TT_DS41_PF_MHC_BLOCK 112u
#define TT_DS41_L1_PF_MISC_ADDR (TT_DS41_L1_PF_X_ADDR + 0x0000u)    // every core: base[24], scale[3], eps, hc_eps (192 B)
#define TT_DS41_L1_PF_PARTS_ADDR (TT_DS41_L1_PF_X_ADDR + 0x0400u)   // reducer: 80 owners' partials, 128 B each
#define TT_DS41_L1_PF_H_ADDR (TT_DS41_L1_PF_X_ADDR + 0x3000u)       // owner: the block's states, 1 KB a token
#define TT_DS41_L1_PF_XB_ADDR (TT_DS41_L1_PF_X_ADDR + 0x1F000u)     // owner: the block's pre-mixed x, 256 B a token
#define TT_DS41_L1_PF_PAR_ADDR (TT_DS41_L1_PF_X_ADDR + 0x26000u)    // owner: the block's parameters, 128 B a token
#define TT_DS41_L1_PF_PRE_ADDR (TT_DS41_L1_PF_X_ADDR + 0x29800u)    // owner: the block's pre-mixes, 16 B a token
#define TT_DS41_L1_PF_XN_ADDR (TT_DS41_L1_PF_X_ADDR + 0x2A000u)     // owner: 14 groups' XN pieces, 1 KB each
#define TT_DS41_L1_PF_Y_ADDR (TT_DS41_L1_PF_X_ADDR + 0x2E000u)      // owner: the block's y, 256 B a token
#define TT_DS41_L1_PF_MYPART_ADDR (TT_DS41_L1_PF_X_ADDR + 0x35000u) // owner: the block's partials (write sources), 128 B a token
#define TT_DS41_L1_PF_PSRC_ADDR (TT_DS41_L1_PF_X_ADDR + 0x38800u)   // reducer: its token's parameters (write source)
static_assert(TT_DS41_L1_PF_PARTS_ADDR + TT_DS41_MHC_OWNERS * 128u <= TT_DS41_L1_PF_H_ADDR);
static_assert(TT_DS41_L1_PF_H_ADDR + TT_DS41_PF_MHC_BLOCK * 1024u <= TT_DS41_L1_PF_XB_ADDR);
static_assert(TT_DS41_L1_PF_XB_ADDR + TT_DS41_PF_MHC_BLOCK * 256u <= TT_DS41_L1_PF_PAR_ADDR);
static_assert(TT_DS41_L1_PF_PAR_ADDR + TT_DS41_PF_MHC_BLOCK * 128u <= TT_DS41_L1_PF_PRE_ADDR);
static_assert(TT_DS41_L1_PF_PRE_ADDR + TT_DS41_PF_MHC_BLOCK * 16u <= TT_DS41_L1_PF_XN_ADDR);
static_assert(TT_DS41_L1_PF_XN_ADDR + 14u * 1024u <= TT_DS41_L1_PF_Y_ADDR);
static_assert(TT_DS41_L1_PF_Y_ADDR + TT_DS41_PF_MHC_BLOCK * 256u <= TT_DS41_L1_PF_MYPART_ADDR);
static_assert(TT_DS41_L1_PF_MYPART_ADDR + TT_DS41_PF_MHC_BLOCK * 128u <= TT_DS41_L1_PF_PSRC_ADDR);
static_assert(TT_DS41_L1_PF_PSRC_ADDR + 256u <= TT_DS41_L1_PF_X_ADDR + TT_DS41_PF_X_BYTES);
static_assert(TT_DS41_PF_MHC_BLOCK <= 112u && TT_DS41_PF_MHC_BLOCK % 8u == 0u);

struct Ds41PfMhc {
    uint32_t fn_dram, w_dram, misc_dram;    // the sub-block's hc_fn (owner-major), norm weight, base / scale block
    uint32_t n, h_dram, pre_dram, par_dram, xn_dram, y_dram;
    float eps, hc_eps;
    uint32_t iters;
};

// One round: the owners (or the reducers) finish, the root collects and releases; every core calls it.
static inline void ds41_pf_round(bool contributes, uint32_t n_contrib) {
    ++g_round;
    if (contributes) {
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, g_round);
        wait_round(g_round);
    } else if (g_cfg.core_idx == 0u) {
        round_barrier_all(n_contrib, g_round);
    } else {
        wait_round(g_round);
    }
}

// The sub-block's input over the n tokens: PAR, PRE (the new pre-mixes) and XN written. Every core calls it.
[[maybe_unused]] static void ds41_pf_mhc_pre(const Ds41PfMhc &a) {
    const bool owner = ds41_mhc_is_owner();
    const uint32_t o = g_cfg.helper_idx;
    if (owner) {
        ds41_mhc_owner_load(a.fn_dram, a.w_dram);
    }
    ++g_round;                                                           // base / scale / eps to every core
    if (g_cfg.core_idx == 0u) {
        noc_read_async(g_cfg.dram_coord[0], a.misc_dram, TT_DS41_L1_PF_MISC_ADDR, 128u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        float *misc = (float *)TT_DS41_L1_PF_MISC_ADDR;
        misc[TT_DS41_HC_MIX + 3u] = a.eps;
        misc[TT_DS41_HC_MIX + 4u] = a.hc_eps;
        mcast_all_src_dst(TT_DS41_L1_PF_MISC_ADDR, TT_DS41_L1_PF_MISC_ADDR, 192u);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
    if (owner) {
        noc_wait_id(NOC0_BASE, ID_PREFETCH);
    }
    const uint32_t h_base = a.h_dram + (o >> 3) * a.n * 1024u;
    for (uint32_t b0 = 0u; b0 < a.n; b0 += TT_DS41_PF_MHC_BLOCK) {
        const uint32_t nb = (a.n - b0 < TT_DS41_PF_MHC_BLOCK) ? (a.n - b0) : TT_DS41_PF_MHC_BLOCK;
        // A: owners' partials to the reducers
        if (owner) {
            noc_read_async(g_cfg.dram_coord[o & 7u], h_base + b0 * 1024u, TT_DS41_L1_PF_H_ADDR, nb * 1024u, ID_SYNC);
            noc_read_async(g_cfg.dram_coord[0], a.pre_dram + b0 * 16u, TT_DS41_L1_PF_PRE_ADDR, nb * 16u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            for (uint32_t i = 0u; i < nb; ++i) {
                const uint32_t part = TT_DS41_L1_PF_MYPART_ADDR + i * 128u;
                ds41_mhc_owner_partials((const float *)TT_DS41_L1_MHC_FN_ADDR, (const float *)(TT_DS41_L1_PF_H_ADDR + i * 1024u),
                                        (const float *)(TT_DS41_L1_PF_PRE_ADDR + i * 16u), (float *)part,
                                        (float *)(TT_DS41_L1_PF_XB_ADDR + i * 256u));
                noc_write_async(g_cfg.helper_coords[i], TT_DS41_L1_PF_PARTS_ADDR + o * 128u, part, 128u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        ds41_pf_round(owner, TT_DS41_MHC_OWNERS);
        // B: reducer i sums token b0 + i's partials, runs Sinkhorn, writes PAR and PRE
        const bool reducer = !g_cfg.is_lead && o < nb;
        if (reducer) {
            const float *misc = (const float *)TT_DS41_L1_PF_MISC_ADDR;
            auto &p = *(Ds41MhcParams *)TT_DS41_L1_PF_PSRC_ADDR;
            ds41_mhc_root((const float *)TT_DS41_L1_PF_PARTS_ADDR, TT_DS41_MHC_OWNERS, misc + TT_DS41_HC_MIX, misc,
                          misc[TT_DS41_HC_MIX + 3u], misc[TT_DS41_HC_MIX + 4u], a.iters, p);
            noc_write_async(g_cfg.dram_coord[0], a.par_dram + (b0 + o) * 128u, TT_DS41_L1_PF_PSRC_ADDR, 128u, ID_SYNC);
            noc_write_async(g_cfg.dram_coord[0], a.pre_dram + (b0 + o) * 16u, TT_DS41_L1_PF_PSRC_ADDR, 16u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        ds41_pf_round(!g_cfg.is_lead, g_cfg.num_helpers);
        // C: owners normalize and write their 4 K-tiles of each group of 8 tokens into XN
        if (owner) {
            noc_read_async(g_cfg.dram_coord[0], a.par_dram + b0 * 128u, TT_DS41_L1_PF_PAR_ADDR, nb * 128u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            const uint32_t ng = (nb + 7u) >> 3;
            uint32_t *xn = (uint32_t *)TT_DS41_L1_PF_XN_ADDR;
            for (uint32_t i = 0u; i < ng * 256u; ++i) {
                xn[i] = 0u;
            }
            for (uint32_t i = 0u; i < nb; ++i) {
                const auto &p = *(const Ds41MhcParams *)(TT_DS41_L1_PF_PAR_ADDR + i * 128u);
                uint16_t v[TT_DS41_MHC_DIMS];
                ds41_mhc_owner_norm((const float *)(TT_DS41_L1_PF_XB_ADDR + i * 256u), p.r_x, (const float *)TT_DS41_L1_MHC_W_ADDR, v);
                uint16_t *g = (uint16_t *)(TT_DS41_L1_PF_XN_ADDR + (i >> 3) * 1024u);
                for (uint32_t q = 0u; q < 4u; ++q) {                     // [4 kt][8 rows][16]
                    for (uint32_t c = 0u; c < 16u; ++c) {
                        g[(q * 8u + (i & 7u)) * 16u + c] = v[q * 16u + c];
                    }
                }
            }
            for (uint32_t gi = 0u; gi < ng; ++gi) {
                const uint32_t t = b0 + gi * 8u, p = t / TT_DS41_PF_PASS, g = (t % TT_DS41_PF_PASS) >> 3;
                noc_write_async(g_cfg.dram_coord[0], a.xn_dram + p * TT_DS41_DIM * 64u + (g * (TT_DS41_DIM / 16u) + 4u * o) * 256u,
                                TT_DS41_L1_PF_XN_ADDR + gi * 1024u, 1024u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        ds41_pf_round(owner, TT_DS41_MHC_OWNERS);
    }
}

// The sub-block's output y into the n tokens' states (hc_post with PAR). Every core calls it.
[[maybe_unused]] static void ds41_pf_mhc_post(const Ds41PfMhc &a) {
    const bool owner = ds41_mhc_is_owner();
    const uint32_t o = g_cfg.helper_idx;
    if (owner) {
        const uint32_t h_base = a.h_dram + (o >> 3) * a.n * 1024u;
        for (uint32_t b0 = 0u; b0 < a.n; b0 += TT_DS41_PF_MHC_BLOCK) {
            const uint32_t nb = (a.n - b0 < TT_DS41_PF_MHC_BLOCK) ? (a.n - b0) : TT_DS41_PF_MHC_BLOCK;
            noc_read_async(g_cfg.dram_coord[o & 7u], h_base + b0 * 1024u, TT_DS41_L1_PF_H_ADDR, nb * 1024u, ID_SYNC);
            noc_read_async(g_cfg.dram_coord[0], a.par_dram + b0 * 128u, TT_DS41_L1_PF_PAR_ADDR, nb * 128u, ID_SYNC);
            for (uint32_t i = 0u; i < nb; ++i) {
                noc_read_async(g_cfg.dram_coord[0], a.y_dram + (b0 + i) * (TT_DS41_DIM * 4u) + o * (TT_DS41_MHC_DIMS * 4u),
                               TT_DS41_L1_PF_Y_ADDR + i * 256u, 256u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            for (uint32_t i = 0u; i < nb; ++i) {
                ds41_mhc_owner_post((float *)(TT_DS41_L1_PF_H_ADDR + i * 1024u), (const float *)(TT_DS41_L1_PF_Y_ADDR + i * 256u),
                                    *(const Ds41MhcParams *)(TT_DS41_L1_PF_PAR_ADDR + i * 128u));
            }
            noc_write_async(g_cfg.dram_coord[o & 7u], h_base + b0 * 1024u, TT_DS41_L1_PF_H_ADDR, nb * 1024u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
    }
    ds41_pf_round(owner, TT_DS41_MHC_OWNERS);
}
