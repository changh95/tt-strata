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

// The BRISC stack is the core's 8 KB local memory (brisc_entry.S): large locals of the prefill ops live in L1 instead (queue341 /
// 342: FORWARD_PF calling the attention core with 2 x 2 KB on its stack ran past it; the test ops' shallower calls fit).
#define TT_DS41_L1_PF_QV_ADDR (TT_DS41_L1_PF_X_ADDR + 0x45000u)       // attention core: a query / output row, F32 [512]
#define TT_DS41_L1_PF_OV_ADDR (TT_DS41_L1_PF_X_ADDR + 0x45800u)
#define TT_DS41_L1_PF_MLOG_ADDR (TT_DS41_L1_PF_X_ADDR + 0x46000u)     // MoE: a token's 384 router logits
#define TT_DS41_L1_PF_EKEY_ADDR (TT_DS41_L1_PF_X_ADDR + 0x5D000u)     // Engram: a token's key slices [4][64] and value [64]
#define TT_DS41_L1_PF_EVAL_ADDR (TT_DS41_L1_PF_X_ADDR + 0x5D400u)

// Phase markers in the root's L1 (TT_DS41_L1_ATT_HEADS_DBG_ADDR: root at +0, helper h at +16 (h + 1)), read by the host after a
// timeout (the check tools; the engine's FORWARD_PF timeout). The root's copy of that span is free while the prefill runs.
static inline void ds41_pf_mark(uint32_t v) {
    if (g_cfg.core_idx == 0u) {
        PHYS_WR32(TT_DS41_L1_ATT_HEADS_DBG_ADDR, v);
    } else if (!g_cfg.is_lead) {
        volatile uint32_t *w = (volatile uint32_t *)(TT_DS41_L1_GEN_SCRATCH_ADDR + 0xFFF0u);
        w[0] = v;
        FENCE_L1();
        noc_write_async(g_cfg.root_noc0, TT_DS41_L1_ATT_HEADS_DBG_ADDR + 16u * (g_cfg.helper_idx + 1u),
                        TT_DS41_L1_GEN_SCRATCH_ADDR + 0xFFF0u, 16u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
    }
}

static_assert(TT_BM_L1_SUB_BUF_ADDR + 0x73000u == TT_DS41_L1_W_STAGE_ADDR, "the pass buffer is X_ACT + SUB_BUF");

// Y = X W^T over m tokens. W: n_strips strips of 16 rows and k columns (wfmt; sb bytes a strip in DRAM). X: pass p (tokens
// [32 p, 32 p + 32)) on DRAM channel p & 7 at x_dram + (p >> 3) * k * 64, [4][k/16][8][16] BF16, rows past m zero (every
// prefill buffer in this layout is pass-interleaved so: a channel holds ceil(passes / 8) passes). Y: strip s's
// [m_pad][16] F32 (m_pad = m rounded up to 32) on channel s & 7 at y_dram + (s >> 3) * m_pad * 64. BFP4 at LoFi, BFP8 and BF16 at
// HiFi2 (as decode). Every core of the chip calls it; returns false (nothing done) if k does not fit a pass or a strip a slot.
struct Ds41PfMm {
    uint32_t w_dram, k, n_strips, wfmt, sb, x_dram, m, y_dram;
    uint32_t y_s0;                         // strip s's output goes to output strip y_s0 + s (decode's gather slots)
};

[[maybe_unused, gnu::noinline]] static bool ds41_pf_mm(const Ds41PfMm &a) {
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
        ds41_pf_mark(0x10000u | (a.n_strips << 8) | (p << 1));
        // 1. the root brings the pass's tokens from DRAM and multicasts them
        ++g_round;
        if (g_cfg.core_idx == 0u) {
            noc_read_async(g_cfg.dram_coord[p & 7u], a.x_dram + (p >> 3) * a.k * 64u, TT_DS41_L1_PF_X_ADDR, ng * gstride, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            mcast_all_src_dst(TT_DS41_L1_PF_X_ADDR, TT_DS41_L1_PF_X_ADDR, ng * gstride);
            round_barrier_all(nh, g_round);
        } else if (!g_cfg.is_lead) {
            round_contribute(0u, 0u, 0u, h, g_round);
            wait_round(g_round);
        } else {
            wait_round(g_round);
        }
        ds41_pf_mark(0x20000u | (a.n_strips << 8) | (p << 1));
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
                    noc_write_async(g_cfg.dram_coord[(s + a.y_s0) & 7u], a.y_dram + ((s + a.y_s0) >> 3) * m_pad * 64u + p * (TT_DS41_PF_PASS * 64u), out_l1,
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
#define TT_DS41_DIM_STRIPS_CHIP (TT_DS41_DIM_CHIP / 16u)   // 80: y's strips a chip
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
    uint32_t y_shard, y_m_pad;              // y_shard != 0: y is strip-major and gathered (ds41_pf_attn_out): global strip g = chip
                                            // g / 80's strip g % 80, on channel (g % 80) & 7 at y_dram + chip * y_shard + slot * m_pad * 64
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
[[maybe_unused, gnu::noinline]] static void ds41_pf_mhc_pre(const Ds41PfMhc &a) {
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
        // A: owners' partials to the reducers (Phase 1-C: 32-token FPU passes on the 2 BF16 hc_fn strips)
        if (owner) {
            noc_read_async(g_cfg.dram_coord[o & 7u], h_base + b0 * 1024u, TT_DS41_L1_PF_H_ADDR, nb * 1024u, ID_SYNC);
            noc_read_async(g_cfg.dram_coord[0], a.pre_dram + b0 * 16u, TT_DS41_L1_PF_PRE_ADDR, nb * 16u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            constexpr uint32_t kK = TT_DS41_HC * TT_DS41_MHC_DIMS;            // 256
            constexpr uint32_t kKT = kK / 16u;                                // 16
            constexpr uint32_t kHx = TT_DS41_L1_W_STAGE_ADDR;                 // 16 KB: [4 groups][16 kt][8][16] BF16
            constexpr uint32_t kOut0 = TT_DS41_L1_GEN_SCRATCH_ADDR;           // 2 KB: [32][16] F32
            constexpr uint32_t kOut1 = TT_DS41_L1_GEN_SCRATCH_ADDR + 2048u;   // 2 KB: [32][16] F32
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            mvmul_setup(TT_Q38_WFMT_BF16, kKT, kHx, true, false);
            for (uint32_t p0 = 0u; p0 < nb; p0 += 32u) {
                const uint32_t rows = (nb - p0 < 32u) ? (nb - p0) : 32u;
                const uint32_t ng = (rows + 7u) >> 3;
                uint16_t *hx = (uint16_t *)kHx;
                for (uint32_t r = 0u; r < ng * 8u; ++r) {
                    const float *hr = (r < rows) ? (const float *)(TT_DS41_L1_PF_H_ADDR + (p0 + r) * 1024u) : nullptr;
                    for (uint32_t kt = 0u; kt < kKT; ++kt) {
                        uint16_t *dst = hx + (((r >> 3) * kKT + kt) * 8u + (r & 7u)) * 16u;
                        for (uint32_t e = 0u; e < 16u; ++e) {
                            dst[e] = hr ? q38_f32_to_bf16(hr[kt * 16u + e]) : uint16_t(0);
                        }
                    }
                }
                FENCE_L1();
                mvmul_strip_groups<true>(TT_DS41_L1_MHC_FN_ADDR, kHx, kKT * 256u, kOut0, 512u, kKT, TT_Q38_WFMT_BF16, rows);
                mvmul_strip_groups<true>(TT_DS41_L1_MHC_FN_ADDR + 8192u, kHx, kKT * 256u, kOut1, 512u, kKT, TT_Q38_WFMT_BF16, rows);
                const float *o0 = (const float *)kOut0, *o1 = (const float *)kOut1;
                for (uint32_t r = 0u; r < rows; ++r) {
                    const uint32_t i = p0 + r;
                    const uint32_t part = TT_DS41_L1_PF_MYPART_ADDR + i * 128u;
                    float *pf = (float *)part;
                    ds41_mhc_owner_ss_x((const float *)(TT_DS41_L1_PF_H_ADDR + i * 1024u),
                                        (const float *)(TT_DS41_L1_PF_PRE_ADDR + i * 16u), pf,
                                        (float *)(TT_DS41_L1_PF_XB_ADDR + i * 256u));
                    for (uint32_t m = 0u; m < 16u; ++m) pf[1u + m] = o0[r * 16u + m];
                    for (uint32_t m = 0u; m < 8u; ++m) pf[17u + m] = o1[r * 16u + m];
                    FENCE_L1();
                    noc_write_async(g_cfg.helper_coords[i], TT_DS41_L1_PF_PARTS_ADDR + o * 128u, part, 128u, ID_SYNC);
                }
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
                noc_write_async(g_cfg.dram_coord[p & 7u], a.xn_dram + (p >> 3) * TT_DS41_DIM * 64u + (g * (TT_DS41_DIM / 16u) + 4u * o) * 256u,
                                TT_DS41_L1_PF_XN_ADDR + gi * 1024u, 1024u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        ds41_pf_round(owner, TT_DS41_MHC_OWNERS);
    }
}

// The sub-block's output y into the n tokens' states (hc_post with PAR). Every core calls it.
[[maybe_unused, gnu::noinline]] static void ds41_pf_mhc_post(const Ds41PfMhc &a) {
    const bool owner = ds41_mhc_is_owner();
    const uint32_t o = g_cfg.helper_idx;
    if (owner) {
        const uint32_t h_base = a.h_dram + (o >> 3) * a.n * 1024u;
        for (uint32_t b0 = 0u; b0 < a.n; b0 += TT_DS41_PF_MHC_BLOCK) {
            const uint32_t nb = (a.n - b0 < TT_DS41_PF_MHC_BLOCK) ? (a.n - b0) : TT_DS41_PF_MHC_BLOCK;
            noc_read_async(g_cfg.dram_coord[o & 7u], h_base + b0 * 1024u, TT_DS41_L1_PF_H_ADDR, nb * 1024u, ID_SYNC);
            noc_read_async(g_cfg.dram_coord[0], a.par_dram + b0 * 128u, TT_DS41_L1_PF_PAR_ADDR, nb * 128u, ID_SYNC);
            if (a.y_shard == 0u) {
                for (uint32_t i = 0u; i < nb; ++i) {
                    noc_read_async(g_cfg.dram_coord[0], a.y_dram + (b0 + i) * (TT_DS41_DIM * 4u) + o * (TT_DS41_MHC_DIMS * 4u),
                                   TT_DS41_L1_PF_Y_ADDR + i * 256u, 256u, ID_SYNC);
                }
            } else {
                for (uint32_t q = 0u; q < 4u; ++q) {                     // the owner's 4 global strips, [4][nb][16]
                    const uint32_t g = 4u * o + q, cc = g / TT_DS41_DIM_STRIPS_CHIP, s = g % TT_DS41_DIM_STRIPS_CHIP;
                    noc_read_async(g_cfg.dram_coord[s & 7u], a.y_dram + cc * a.y_shard + (s >> 3) * a.y_m_pad * 64u + b0 * 64u,
                                   TT_DS41_L1_PF_Y_ADDR + q * (TT_DS41_PF_MHC_BLOCK * 64u), nb * 64u, ID_SYNC);
                }
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            for (uint32_t i = 0u; i < nb; ++i) {
                float ys[TT_DS41_MHC_DIMS];
                const float *yp = (const float *)(TT_DS41_L1_PF_Y_ADDR + i * 256u);
                if (a.y_shard != 0u) {
                    const float *ysm = (const float *)TT_DS41_L1_PF_Y_ADDR;
                    for (uint32_t d = 0u; d < TT_DS41_MHC_DIMS; ++d) {
                        ys[d] = ysm[((d >> 4) * TT_DS41_PF_MHC_BLOCK + i) * 16u + (d & 15u)];
                    }
                    yp = ys;
                }
                ds41_mhc_owner_post((float *)(TT_DS41_L1_PF_H_ADDR + i * 1024u), yp, *(const Ds41MhcParams *)(TT_DS41_L1_PF_PAR_ADDR + i * 128u));
            }
            noc_write_async(g_cfg.dram_coord[o & 7u], h_base + b0 * 1024u, TT_DS41_L1_PF_H_ADDR, nb * 1024u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
    }
    ds41_pf_round(owner, TT_DS41_MHC_OWNERS);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Root only: the 4-chip all-gather of DRAM shards through ERISC1's 8-channel striped mode, in place: on every channel, chip c's
// ch_bytes (a multiple of 64) at dst_base + c * ch_bytes go to the same place on every chip. Returns when all 4 lanes are done.
[[maybe_unused]] static void ds41_pf_ag8(uint32_t dst_base, uint32_t ch_bytes) {
    if (g_cfg.num_chips <= 1u) {
        return;
    }
    noc_wait_wr_sent(NOC0_BASE, ID_ETH);
    ++g_eth_seq;
    if (g_eth_seq == 0u || g_eth_seq == TT_ETH_STOP) {
        g_eth_seq = 1u;
    }
    auto *trig = (volatile TtQb2EthTrigger *)TT_BM_L1_ETH_TRIG_ADDR;
    trig->q_bytes = 2u * ch_bytes;
    trig->src_coord = 0u;
    trig->src_addr = dst_base + g_cfg.chip_idx * ch_bytes;
    trig->dst_coord = 0u;
    trig->dst_base = dst_base;
    trig->dst_stride = ch_bytes;
    trig->flags = TT_ETH_FLAG_STRIPED8 | 1u;
    FENCE_L1();
    for (uint32_t lane = 0u; lane < TT_QB2_ETH_LANES; ++lane) {
        noc_write_async(g_cfg.eth_coords[lane], TT_ETH_TRIGGER_ADDR + 4u, TT_BM_L1_ETH_TRIG_ADDR + 4u, 28u, ID_ETH);
    }
    noc_wait_id(NOC0_BASE, ID_ETH);
    PHYS_WR32(TT_BM_L1_ETH_TRIG_ADDR, g_eth_seq);
    FENCE_L1();
    for (uint32_t lane = 0u; lane < TT_QB2_ETH_LANES; ++lane) {
        noc_write_async(g_cfg.eth_coords[lane], TT_ETH_TRIGGER_ADDR, TT_BM_L1_ETH_TRIG_ADDR, 4u, ID_ETH);
    }
    noc_wait_id(NOC0_BASE, ID_ETH);
    for (uint32_t lane = 0u; lane < TT_QB2_ETH_LANES; ++lane) {
        while (PHYS_RD32(TT_BM_L1_ETH_DONE_ADDR + lane * 16u) != g_eth_seq) {
            FENCE();
        }
    }
    g_last_eth_base = 0xFFFFFFFFu;                                       // decode's primed L1 gather must re-prime
    g_last_eth_stride = 0u;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Attention over a chunk, part a (D3-5b-3a): the KV step. For the chunk's n tokens at positions p0 .. p0 + n - 1 (p0 even; every
// chunk but the last has n even, so compressor pairs never straddle chunks): step 1's matvecs (wq_a + wkv, the compressor's
// wkv / wgate, ix_proj) as ds41_pf_mm into decode's gather slots, gathered across the chips; then per token decode's root step 2
// (ds41_attn_layer), the same arithmetic: q_norm -> BF16 for wq_b (XQ, ds41_pf_mm layout, K 1280), kv_norm + RoPE -> the window
// latent (LAT row 127 + t; rows 0..126 = the 127 positions before p0, copied from the ring first) and the ring for the chunk's last
// 128 positions; the compressor -> rms_norm -> index key and RoPE'd compressed latent into the layer's caches; the compressor state
// as decode leaves it; the indexer's head weights (IXW [n][32]). The layer's misc block (Ds41AttnDesc + norms) is in ATT_MISC.
struct Ds41PfAttn {
    uint32_t p0, n;
    uint32_t xn_dram;                  // the normed input, ds41_pf_mm layout, K 5120 (channel 0)
    uint32_t ag_dram;                  // step 1's outputs gathered: every channel [chip][6 slots][m_pad][16] F32
    uint32_t xq_dram;                  // XQ (channel 0)
    uint32_t lat_dram;                 // LAT: row r on channel r & 7 at + (r >> 3) * 1 KB, BF16 [512]
    uint32_t ixw_dram;                 // IXW (channel 0)
    uint32_t rope_plain_dram, rope_yarn_dram;   // decode's tables: position p on channel p & 7 at + (p >> 3) * 256, [64] F32
    uint32_t qy_dram;                  // wq_b's output (ds41_pf_attn_core)
    uint32_t woa_x_dram;               // wo_a's inputs (ds41_pf_attn_core)
    uint32_t oa_ag_dram, wob_x_dram, y_ag_dram;   // ds41_pf_attn_out's buffers (0: not run by the test op)
    uint32_t sel_dram;                 // SEL: the index sources' selections (ds41_pf_attn_sel), gathered
    uint32_t rope_rel;                 // Phase 2B: != 0: rope_plain[pos - p0], rope_yarn[pos + 1 - p0] (chunk-relative, 1 MB fixed)
};
static_assert(sizeof(Ds41PfAttn) == 64u);

#define TT_DS41_PF_ATT_STRIPS 46u                                     // decode's step-1 strips a chip: 28 + 16 + 2
#define TT_DS41_L1_PF_STG_ADDR (TT_DS41_L1_PF_X_ADDR + 0x00000u)      // [4 chips][46][16 tokens][16] F32 (184 KB)
#define TT_DS41_L1_PF_IXK_ADDR (TT_DS41_L1_PF_X_ADDR + 0x2E000u)      // ix_wk [128][512] BF16 (128 KB)
#define TT_DS41_L1_PF_XQ_ADDR (TT_DS41_L1_PF_X_ADDR + 0x4E000u)       // 2 x [80][8][16] BF16 (40 KB)
#define TT_DS41_L1_PF_LATB_ADDR (TT_DS41_L1_PF_X_ADDR + 0x58000u)     // 16 window latents, BF16 (16 KB)
#define TT_DS41_L1_PF_WORK_ADDR (TT_DS41_L1_PF_X_ADDR + 0x5C000u)     // qa, kv, st, lat, key, cs, cmp out (24 KB)
static_assert(TT_DS41_L1_PF_STG_ADDR + 4u * TT_DS41_PF_ATT_STRIPS * 1024u <= TT_DS41_L1_PF_IXK_ADDR);
static_assert(TT_DS41_L1_PF_WORK_ADDR + 0x6000u <= TT_DS41_L1_PF_X_ADDR + TT_DS41_PF_X_BYTES);

static inline void ds41_pf_read_cs(uint32_t table, uint32_t pos, float *cs) {
    noc_read_async(g_cfg.dram_coord[pos & 7u], table + (pos >> 3) * 256u, uint32_t(uintptr_t(cs)), 256u, ID_SYNC);
    noc_wait_id(NOC0_BASE, ID_SYNC);
}

[[maybe_unused, gnu::noinline]] static void ds41_pf_attn_kv(const Ds41AttnDesc &a, const Ds41PfAttn &p) {
    const bool helper = !g_cfg.is_lead;
    const uint32_t c = g_cfg.chip_idx, h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const float *misc = ds41_att_misc();
    const float eps = misc[TT_DS41_ATT_MISC_EPS];
    const bool compressed = (a.flags & TT_DS41_ATT_COMPRESSED) != 0u;
    const bool kv_src = (a.flags & TT_DS41_ATT_KV_SOURCE) != 0u;
    const bool ix_src = (a.flags & TT_DS41_ATT_INDEX_SOURCE) != 0u;
    const uint32_t m_pad = (p.n + TT_DS41_PF_PASS - 1u) & ~(TT_DS41_PF_PASS - 1u);
    const uint32_t ch_shard = 6u * m_pad * 64u;
    constexpr uint32_t kWa = 28u, kWaQ = TT_DS41_Q_LORA_CHIP / 16u;
    // 1: step 1's matvecs over the chunk into this chip's shard, then the gather
    const uint32_t y = p.ag_dram + c * ch_shard;
    ds41_pf_mm(Ds41PfMm{a.wa_dram, TT_DS41_DIM, kWa, TT_Q38_WFMT_BFP8, a.wa_sb, p.xn_dram, p.n, y, 0u});
    if (kv_src) {
        ds41_pf_mm(Ds41PfMm{a.cmp_dram, TT_DS41_DIM, a.cmp_n, TT_Q38_WFMT_BF16, a.cmp_sb, p.xn_dram, p.n, y, kWa});
    }
    if (ix_src) {                                                        // every chip, so the chips stay in step (queue333: chip 0
        // alone running it hung before the gather); only chip 0 holds ix_proj, the others' strips 44 / 45 are never read
        ds41_pf_mm(Ds41PfMm{a.ixp_dram, TT_DS41_DIM, TT_DS41_INDEX_HEADS / 16u, TT_Q38_WFMT_BF16, a.ixp_sb, p.xn_dram, p.n, y, 44u});
    }
    ds41_pf_mark(0x30000u);
    ++g_round;
    if (g_cfg.core_idx == 0u) {
        ds41_pf_ag8(p.ag_dram, ch_shard);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
    ds41_pf_mark(0x40000u);
    // 2: the 127 window positions before p0, from the ring into LAT rows 0..126 (before any ring write)
    if (helper) {
        for (uint32_t k = h; k < TT_DS41_WINDOW - 1u; k += nh) {
            if (p.p0 + k < TT_DS41_WINDOW - 1u) {
                continue;                                                // position < 0
            }
            const uint32_t pos = p.p0 + k - (TT_DS41_WINDOW - 1u), slot = pos % TT_DS41_WINDOW;
            noc_read_async(g_cfg.dram_coord[slot & 7u], a.ring_dram + (slot >> 3) * 1024u, TT_DS41_L1_PF_LATB_ADDR, 1024u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            noc_write_async(g_cfg.dram_coord[k & 7u], p.lat_dram + (k >> 3) * 1024u, TT_DS41_L1_PF_LATB_ADDR, 1024u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
    }
    ds41_pf_round(helper, nh);
    ds41_pf_mark(0x50000u);
    // 3: decode's step 2 per token, groups of 16 tokens
    if (helper) {
        const uint32_t n_grp = (p.n + 15u) / 16u;
        if (h < n_grp && kv_src && ix_src) {
            noc_read_async(g_cfg.dram_coord[0], a.ixk_dram, TT_DS41_L1_PF_IXK_ADDR, TT_DS41_INDEX_DIM * TT_DS41_HEAD_DIM * 2u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        float *qa = (float *)TT_DS41_L1_PF_WORK_ADDR;                    // [1280]
        float *kv = qa + TT_DS41_Q_LORA;                                 // [512]
        float *st = kv + TT_DS41_HEAD_DIM;                               // ks [2][512], ss [2][512]
        float *lat = st + 4u * TT_DS41_HEAD_DIM;                         // [512]
        float *key = lat + TT_DS41_HEAD_DIM;                             // [128]
        float *cs = key + TT_DS41_INDEX_DIM;                             // [64]
        float *ixw = cs + TT_DS41_ROPE_DIM;                              // [32]
        uint16_t *cmpb = (uint16_t *)(ixw + TT_DS41_INDEX_HEADS);        // [512] BF16
        const uint32_t ns = kv_src ? a.cmp_n : 0u;
        for (uint32_t gi = h; gi < n_grp; gi += nh) {
            const uint32_t t0 = gi * 16u, gn = (p.n - t0 < 16u) ? (p.n - t0) : 16u;
            ds41_pf_mark(0x60000u | gi);
            uint32_t rd_infl = 0u;                                       // at most 64 reads outstanding on ID_SYNC
            for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                for (uint32_t s = 0u; s < TT_DS41_PF_ATT_STRIPS; ++s) {
                    if (s >= kWa + ns && !(cc == 0u && ix_src && s >= 44u)) {
                        continue;
                    }
                    if (++rd_infl == 64u) {
                        noc_wait_id(NOC0_BASE, ID_SYNC);
                        rd_infl = 1u;
                    }
                    noc_read_async(g_cfg.dram_coord[s & 7u], p.ag_dram + cc * ch_shard + (s >> 3) * m_pad * 64u + t0 * 64u,
                                   TT_DS41_L1_PF_STG_ADDR + (cc * TT_DS41_PF_ATT_STRIPS + s) * 1024u, gn * 64u, ID_SYNC);
                }
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            uint32_t *xz = (uint32_t *)TT_DS41_L1_PF_XQ_ADDR;
            for (uint32_t i = 0u; i < 2u * 80u * 8u * 16u / 2u; ++i) {
                xz[i] = 0u;
            }
            for (uint32_t i = 0u; i < gn; ++i) {
                const uint32_t t = t0 + i, pos = p.p0 + t;
                const float *stg = (const float *)TT_DS41_L1_PF_STG_ADDR;
                for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                    for (uint32_t s = 0u; s < kWa; ++s) {
                        const float *g = stg + ((cc * TT_DS41_PF_ATT_STRIPS + s) * 16u + i) * 16u;
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            if (s < kWaQ) {
                                qa[cc * TT_DS41_Q_LORA_CHIP + s * 16u + l] = g[l];
                            } else {
                                kv[cc * TT_DS41_KV_CHIP + (s - kWaQ) * 16u + l] = g[l];
                            }
                        }
                    }
                    for (uint32_t s = 0u; s < ns; ++s) {                 // cmp_wkv rows 128 cc.., then cmp_wgate's
                        const float *g = stg + ((cc * TT_DS41_PF_ATT_STRIPS + kWa + s) * 16u + i) * 16u;
                        const uint32_t slot = (a.ratio == 2u ? (pos & 1u) : 0u) * TT_DS41_HEAD_DIM;   // ratio 1: always slot 0
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            if (s < 8u) {
                                st[slot + cc * 128u + s * 16u + l] = g[l];
                            } else {
                                st[2u * TT_DS41_HEAD_DIM + slot + cc * 128u + (s - 8u) * 16u + l] = g[l];
                            }
                        }
                    }
                }
                // q_norm -> XQ (group i >> 3, row i & 7)
                const float rq = ds41_rms_scale(qa, TT_DS41_Q_LORA, 1.0f / float(TT_DS41_Q_LORA), eps);
                const float *wqn = misc + TT_DS41_ATT_MISC_QN;
                uint16_t *xg = (uint16_t *)(TT_DS41_L1_PF_XQ_ADDR + (i >> 3) * (80u * 256u));
                for (uint32_t d = 0u; d < TT_DS41_Q_LORA; ++d) {
                    xg[((d >> 4) * 8u + (i & 7u)) * 16u + (d & 15u)] = q38_f32_to_bf16(qa[d] * rq * wqn[d]);
                }
                // kv_norm + RoPE -> LAT and the ring
                const float rk = ds41_rms_scale(kv, TT_DS41_HEAD_DIM, 1.0f / float(TT_DS41_HEAD_DIM), eps);
                const float *wkn = misc + TT_DS41_ATT_MISC_KVN;
                for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                    kv[d] = kv[d] * rk * wkn[d];
                }
                const uint32_t ridx_win = p.rope_rel ? (compressed ? (pos + 1u - p.p0) : (pos - p.p0)) : pos;
                ds41_pf_read_cs(compressed ? p.rope_yarn_dram : p.rope_plain_dram, ridx_win, cs);
                ds41_rope_tail(kv, cs, false);
                uint16_t *kvb = (uint16_t *)(TT_DS41_L1_PF_LATB_ADDR + i * 1024u);
                for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                    kvb[d] = q38_f32_to_bf16(kv[d]);
                }
                const uint32_t r = TT_DS41_WINDOW - 1u + t;
                noc_write_async(g_cfg.dram_coord[r & 7u], p.lat_dram + (r >> 3) * 1024u, uint32_t(uintptr_t(kvb)), 1024u, ID_SYNC);
                if (t + TT_DS41_WINDOW >= p.n) {
                    const uint32_t slot = pos % TT_DS41_WINDOW;
                    noc_write_async(g_cfg.dram_coord[slot & 7u], a.ring_dram + (slot >> 3) * 1024u, uint32_t(uintptr_t(kvb)), 1024u,
                                    ID_SYNC);
                }
                // the indexer's head weights (chip 0's ix_proj strips 44, 45)
                if (ix_src) {
                    constexpr float kW = 0.015625f;                         // 128^-0.5 * 32^-0.5
                    for (uint32_t q = 0u; q < TT_DS41_INDEX_HEADS; ++q) {
                        ixw[q] = stg[((44u + (q >> 4)) * 16u + i) * 16u + (q & 15u)] * kW;
                    }
                    noc_write_async(g_cfg.dram_coord[0], p.ixw_dram + t * 128u, uint32_t(uintptr_t(ixw)), 128u, ID_SYNC);
                }
                // the compressor (decode's ds41_attn_compress_root, same order)
                if (kv_src) {
                    const uint32_t slot = pos & 1u;
                    if (a.ratio == 2u && t + 2u >= p.n) {                  // the state decode leaves: the last two positions' slots
                        noc_write_async(g_cfg.dram_coord[0], a.state_dram + slot * 2048u, uint32_t(uintptr_t(st + slot * TT_DS41_HEAD_DIM)),
                                        2048u, ID_SYNC);
                        noc_write_async(g_cfg.dram_coord[0], a.state_dram + 4096u + slot * 2048u,
                                        uint32_t(uintptr_t(st + 2u * TT_DS41_HEAD_DIM + slot * TT_DS41_HEAD_DIM)), 2048u, ID_SYNC);
                    }
                    bool done = false;
                    if (a.ratio == 2u) {
                        if (slot == 1u) {
                            ds41_cmp_pool2(st, st + 2u * TT_DS41_HEAD_DIM, lat);
                            done = true;
                        }
                    } else {
                        for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                            lat[d] = st[d];                               // ratio 1: slot 0 (pos & 1 is not the slot then)
                        }
                        done = true;
                    }
                    if (done) {
                        noc_wait_id(NOC0_BASE, ID_SYNC);                 // the state writes read st
                        const uint32_t cpos = (a.ratio == 2u) ? (pos - 1u) : pos;
                        const uint32_t ridx_cmp = p.rope_rel ? (cpos + 1u - p.p0) : cpos;
                        ds41_pf_read_cs(p.rope_yarn_dram, ridx_cmp, cs);
                        const float rc = ds41_rms_scale(lat, TT_DS41_HEAD_DIM, 1.0f / float(TT_DS41_HEAD_DIM), eps);
                        const float *cn = misc + TT_DS41_ATT_MISC_CMPN;
                        for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                            lat[d] = lat[d] * rc * cn[d];
                        }
                        const uint32_t row = pos / a.ratio;
                        if (ix_src) {
                            const uint16_t *wk = (const uint16_t *)TT_DS41_L1_PF_IXK_ADDR;
                            for (uint32_t q = 0u; q < TT_DS41_INDEX_DIM; ++q) {
                                float acc = 0.0f;
                                for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                                    acc = acc + lat[d] * q38_bf16_to_f32(wk[q * TT_DS41_HEAD_DIM + d]);
                                }
                                key[q] = acc;
                            }
                            const float rk2 = ds41_rms_scale(key, TT_DS41_INDEX_DIM, 1.0f / float(TT_DS41_INDEX_DIM), eps);
                            const float *kn = misc + TT_DS41_ATT_MISC_IXKN;
                            for (uint32_t q = 0u; q < TT_DS41_INDEX_DIM; ++q) {
                                key[q] = key[q] * rk2 * kn[q];
                            }
                            ds41_rope_tail128(key, cs);
                            // Phase 2B: store index keys directly as BF16 (256 B/row)
                            for (uint32_t q = 0u; q < TT_DS41_INDEX_DIM; ++q) {
                                cmpb[q] = q38_f32_to_bf16(key[q]);
                            }
                            FENCE_L1();
                            noc_write_async(g_cfg.dram_coord[row & 7u], a.ik_dram + (row >> 3) * 256u, uint32_t(uintptr_t(cmpb)), 256u, ID_SYNC);
                            noc_wait_id(NOC0_BASE, ID_SYNC);
                        }
                        ds41_rope_tail(lat, cs, false);
                        for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                            cmpb[d] = q38_f32_to_bf16(lat[d]);
                        }
                        FENCE_L1();
                        noc_write_async(g_cfg.dram_coord[row & 7u], a.ckv_dram + (row >> 3) * 1024u, uint32_t(uintptr_t(cmpb)), 1024u, ID_SYNC);
                    }
                }
                noc_wait_id(NOC0_BASE, ID_SYNC);                         // this token's writes read the work buffers
                ds41_pf_mark(0x70000u | (gi << 8) | i);
            }
            for (uint32_t g8 = 0u; g8 * 8u < gn; ++g8) {                 // XQ: the group's 8-row pieces, [80][8][16] BF16 each
                const uint32_t t8 = t0 + g8 * 8u, pp = t8 / TT_DS41_PF_PASS, gg = (t8 % TT_DS41_PF_PASS) >> 3;
                noc_write_async(g_cfg.dram_coord[pp & 7u], p.xq_dram + (pp >> 3) * TT_DS41_Q_LORA * 64u + gg * (80u * 256u),
                                TT_DS41_L1_PF_XQ_ADDR + g8 * (80u * 256u), 80u * 256u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
    }
    ds41_pf_mark(0x80000u);
    ds41_pf_round(helper, nh);
    ds41_pf_mark(0x90000u);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The indexer over a chunk (D3-5b-3c). For an index source whose last query has more than 512 compressed rows, every query with
// n = (pos + 1) / ratio > 512 gets decode's selection (ds41_attn_layer step 3b, the same arithmetic): ix_wq_b over the chunk
// (ds41_pf_mm, the chip's 64 strips) into the QY buffer (wq_b runs after), gathered; then one task a group of 8 queries (group g on
// chip g % 4, helper (g / 4) % nh): the queries' index q (RoPE on each head's last 64 values, YaRN at the query's position), decode's
// scalar ds41_index_score over rows 0 .. n - 1 (keys in 16-row blocks), a running top-512 per query (score descending, row
// ascending: the same set as decode's per-chip top-512 lists merged), the rows ascending (512 x u32) into this chip's shard of SEL;
// SEL gathered. Query t (group g = t / 8) is on channel t & 7 at sel + (g % 4) * sh + (g / 4) * 2 KB, sh = ds41_pf_sel_shard(n).
// The compressed layers after it read these lists, as decode's later layers read its TOPK.
#define TT_DS41_L1_PF_SQF_ADDR (TT_DS41_L1_PF_X_ADDR + 0x00000u)      // the group's q as gathered, [256 strips][8][16] F32 (128 KB)
#define TT_DS41_L1_PF_SQ_ADDR (TT_DS41_L1_PF_X_ADDR + 0x20000u)       // [8][4096] F32 (128 KB)
#define TT_DS41_L1_PF_SCS_ADDR (TT_DS41_L1_PF_X_ADDR + 0x40000u)      // [8][64] F32 cos / sin (2 KB)
#define TT_DS41_L1_PF_SW_ADDR (TT_DS41_L1_PF_X_ADDR + 0x40800u)       // [8][32] F32 head weights (1 KB)
#define TT_DS41_L1_PF_SKEY_ADDR (TT_DS41_L1_PF_X_ADDR + 0x41000u)     // [16][128] F32 index keys (8 KB)
#define TT_DS41_L1_PF_SBEST_ADDR (TT_DS41_L1_PF_X_ADDR + 0x43000u)    // [8][512] pairs (32 KB)
#define TT_DS41_L1_PF_SBAT_ADDR (TT_DS41_L1_PF_X_ADDR + 0x4B000u)     // [8][256] pairs (16 KB)
#define TT_DS41_L1_PF_SMRG_ADDR (TT_DS41_L1_PF_X_ADDR + 0x4F000u)     // [768] pairs (6 KB)
#define TT_DS41_L1_PF_SROWS_ADDR (TT_DS41_L1_PF_X_ADDR + 0x50800u)    // [512] u32 (2 KB)
#define TT_DS41_L1_PF_SBITS_ADDR (TT_DS41_L1_PF_X_ADDR + 0x51000u)    // the rows bitmap, up to 262,144 rows (32 KB)
// Phase 2B: layer 20's candidate blocks per query (sorted u32[2048] = 8 KB fixed, works for 1M+ context):
//   - filter layers read the 8 queries' lists into SQF (64 KB <= 128 KB SQF, free once Q is packed into SQ);
//   - source layer keeps running top-2048 in L1 (CBEST/CBAT/CMRG/CROWS in the 296 KB free span above SROWS -> 0 B pf_cand_scr_ DRAM!).
#define TT_DS41_L1_PF_CBLKS_ADDR TT_DS41_L1_PF_SQF_ADDR                // filter layers: [8][2048] u32 (64 KB inside SQF)
#define TT_DS41_L1_PF_CBEST_ADDR (TT_DS41_L1_PF_X_ADDR + 0x51000u)     // source layer: [8][2048] pairs (128 KB)
#define TT_DS41_L1_PF_CBAT_ADDR (TT_DS41_L1_PF_X_ADDR + 0x71000u)      // source layer: [8][256] pairs (16 KB)
#define TT_DS41_L1_PF_CMRG_ADDR (TT_DS41_L1_PF_X_ADDR + 0x75000u)      // source layer: [2304] pairs (18 KB)
#define TT_DS41_L1_PF_CROWS_ADDR (TT_DS41_L1_PF_X_ADDR + 0x79800u)     // source layer: [2048] u32 (8 KB)
static_assert(TT_DS41_L1_PF_CBLKS_ADDR + 8u * TT_DS41_CAND_BLOCKS * 4u <= TT_DS41_L1_PF_SQ_ADDR);
static_assert(TT_DS41_L1_PF_SQ_ADDR + 8u * 4096u * 4u <= TT_DS41_L1_PF_SCS_ADDR && TT_DS41_L1_PF_SMRG_ADDR + 768u * 8u <= TT_DS41_L1_PF_SROWS_ADDR);
static_assert(TT_DS41_L1_PF_CROWS_ADDR + TT_DS41_CAND_BLOCKS * 4u <= TT_DS41_L1_PF_X_ADDR + TT_DS41_PF_X_BYTES && sizeof(Ds41ScoreRow) == 8u);
static_assert(TT_DS41_INDEX_HEADS * TT_DS41_INDEX_DIM == 4096u);

static inline uint32_t ds41_pf_sel_shard(uint32_t n) {             // SEL's bytes a chip a channel
    return (((n + 7u) / 8u + 3u) / 4u) * 2048u;
}

// Whether a compressed query at position pos attends to a selection (more than 512 rows), as decode's `scored`.
static inline bool ds41_pf_sel_query(uint32_t pos, uint32_t ratio) {
    return (pos + 1u) / ratio > TT_DS41_INDEX_TOPK;
}

static void ds41_pf_sel_merge(Ds41ScoreRow *best, uint32_t &m, const Ds41ScoreRow *bat, uint32_t cnt) {
    auto *mrg = (Ds41ScoreRow *)TT_DS41_L1_PF_SMRG_ADDR;
    for (uint32_t i = 0u; i < m; ++i) {
        mrg[i] = best[i];
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
        mrg[m + i] = bat[i];
    }
    const uint32_t tot = m + cnt;
    // Phase 1-B/2: both best and bat ascend by row and every row in bat > every row in best, so mrg's array order is row order
    // and radix top-512 selects the exact same set as ds41_topk_pairs while keeping best ascending by row.
    auto load = [&](uint32_t i0, uint32_t n0, float *buf) {
        for (uint32_t j = 0u; j < n0; ++j) {
            const float sc = mrg[i0 + j].score;
            buf[j] = (sc == 0.0f) ? 0.0f : sc;
        }
    };
    const uint32_t k = ds41_root_radix_topk(tot, TT_DS41_INDEX_TOPK, 0xFFFFFFFFu, load, best);
    for (uint32_t i = 0u; i < k; ++i) {
        best[i].row = mrg[best[i].row].row;
    }
    m = k;
}

// Phase 2B: running top-2048 candidate blocks in L1 (bit-identical to full block-score radix top-2048; eliminates 512 MB pf_cand_scr_).
static void ds41_pf_cand_merge(Ds41ScoreRow *cbest, uint32_t &cm, const Ds41ScoreRow *cbat, uint32_t ccnt, uint32_t pin_blk) {
    auto *cmrg = (Ds41ScoreRow *)TT_DS41_L1_PF_CMRG_ADDR;
    for (uint32_t i = 0u; i < cm; ++i) {
        cmrg[i] = cbest[i];
    }
    for (uint32_t i = 0u; i < ccnt; ++i) {
        cmrg[cm + i] = cbat[i];
    }
    const uint32_t tot = cm + ccnt;
    uint32_t pin_idx = 0xFFFFFFFFu;
    if (pin_blk != 0xFFFFFFFFu) {
        for (uint32_t i = 0u; i < tot; ++i) {
            if (cmrg[i].row == pin_blk) {
                pin_idx = i;
                break;
            }
        }
    }
    auto load = [&](uint32_t i0, uint32_t n0, float *buf) {
        for (uint32_t j = 0u; j < n0; ++j) {
            const float sc = cmrg[i0 + j].score;
            buf[j] = (sc == 0.0f) ? 0.0f : sc;
        }
    };
    const uint32_t k = ds41_root_radix_topk(tot, TT_DS41_CAND_BLOCKS, pin_idx, load, cbest);
    for (uint32_t i = 0u; i < k; ++i) {
        cbest[i].row = cmrg[cbest[i].row].row;
    }
    cm = k;
}

[[maybe_unused, gnu::noinline]] static void ds41_pf_attn_sel(const Ds41AttnDesc &a, const Ds41PfAttn &p) {
    const bool compressed = (a.flags & TT_DS41_ATT_COMPRESSED) != 0u, ix_src = (a.flags & TT_DS41_ATT_INDEX_SOURCE) != 0u;
    if (!compressed || !ix_src || !ds41_pf_sel_query(p.p0 + p.n - 1u, a.ratio)) {
        return;                                                          // the same decision on every chip
    }
    const bool helper = !g_cfg.is_lead;
    const uint32_t c = g_cfg.chip_idx, h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const uint32_t m_pad = (p.n + TT_DS41_PF_PASS - 1u) & ~(TT_DS41_PF_PASS - 1u);
    const uint32_t sh_q = 8u * m_pad * 64u, sh_s = ds41_pf_sel_shard(p.n), sh_cm = 4u * sh_s;
    // ix_wq_b: the chip's 64 strips (heads 8 c .. 8 c + 7), gathered: global strip gs = chip gs / 64's strip gs % 64
    ds41_pf_mm(Ds41PfMm{a.ixq_dram, TT_DS41_Q_LORA, 64u, TT_Q38_WFMT_BF16, a.ixq_sb, p.xq_dram, p.n, p.qy_dram + c * sh_q, 0u});
    ds41_pf_mark(0x9A000u);
    ++g_round;
    if (g_cfg.core_idx == 0u) {
        ds41_pf_ag8(p.qy_dram, sh_q);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
    ds41_pf_mark(0x9B000u);
    if (helper) {
        const uint32_t n_grp = (p.n + 7u) / 8u;
        const uint32_t first_pos = (TT_DS41_INDEX_TOPK + 1u) * a.ratio - 1u;   // the first position with n > 512
        const uint32_t t_min = p.p0 >= first_pos ? 0u : first_pos - p.p0;
        float *qf = (float *)TT_DS41_L1_PF_SQF_ADDR;
        uint16_t *qst = (uint16_t *)TT_DS41_L1_PF_SQ_ADDR;               // Phase 1-B/2: [ng][2 strips][16][128] BF16 (64 KB)
        const float *cs = (const float *)TT_DS41_L1_PF_SCS_ADDR, *w = (const float *)TT_DS41_L1_PF_SW_ADDR;
        auto *best = (Ds41ScoreRow *)TT_DS41_L1_PF_SBEST_ADDR, *bat = (Ds41ScoreRow *)TT_DS41_L1_PF_SBAT_ADDR;
        auto *cbest = (Ds41ScoreRow *)TT_DS41_L1_PF_CBEST_ADDR, *cbat = (Ds41ScoreRow *)TT_DS41_L1_PF_CBAT_ADDR;
        constexpr uint32_t kRaw = TT_DS41_L1_W_STAGE_ADDR;               // 4 KB: [16][128] BF16 keys (and 512 B temp qr)
        constexpr uint32_t kKx = TT_DS41_L1_W_STAGE_ADDR + 0x4000u;      // 4 KB: [2][8][8][16] BF16 keys
        constexpr uint32_t kS0 = TT_DS41_L1_GEN_SCRATCH_ADDR;            // 1 KB: [16][16] F32 heads 0..15
        constexpr uint32_t kS1 = TT_DS41_L1_GEN_SCRATCH_ADDR + 1024u;    // 1 KB: [16][16] F32 heads 16..31
        for (uint32_t g = t_min / 8u; g < n_grp; ++g) {
            if (g % TT_DS41_CHIPS != c || (g / TT_DS41_CHIPS) % nh != h) {
                continue;
            }
            ds41_pf_mark(0x9C000u | g);
            const uint32_t t0 = g * 8u, ng = (p.n - t0 < 8u) ? (p.n - t0) : 8u;
            for (uint32_t gs = 0u; gs < 256u; ++gs) {
                if ((gs & 31u) == 31u) {
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                }
                const uint32_t cc = gs >> 6, ls = gs & 63u;
                noc_read_async(g_cfg.dram_coord[ls & 7u], p.qy_dram + cc * sh_q + (ls >> 3) * m_pad * 64u + t0 * 64u,
                               TT_DS41_L1_PF_SQF_ADDR + gs * 512u, ng * 64u, ID_SYNC);
            }
            noc_read_async(g_cfg.dram_coord[0], p.ixw_dram + t0 * 128u, TT_DS41_L1_PF_SW_ADDR, ng * 128u, ID_SYNC);
            for (uint32_t i = 0u; i < ng; ++i) {
                const uint32_t pos = p.p0 + t0 + i;
                const uint32_t ridx = p.rope_rel ? (pos + 1u - p.p0) : pos;
                noc_read_async(g_cfg.dram_coord[ridx & 7u], p.rope_yarn_dram + (ridx >> 3) * 256u, TT_DS41_L1_PF_SCS_ADDR + i * 256u, 256u,
                               ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            const bool cand_src = (a.flags & TT_DS41_ATT_CAND_SOURCE) != 0u, cand_flt = (a.flags & TT_DS41_ATT_CAND_FILTER) != 0u;
            uint32_t nrow[8], m[8], cnt[8], cm[8], ccnt[8], R = 0u;
            float *qr = (float *)kRaw;
            for (uint32_t i = 0u; i < ng; ++i) {
                uint16_t *qi = qst + i * (2u * 16u * TT_DS41_INDEX_DIM);
                for (uint32_t hh = 0u; hh < TT_DS41_INDEX_HEADS; ++hh) {
                    for (uint32_t gs = 0u; gs < 8u; ++gs) {
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            qr[gs * 16u + l] = qf[((hh * 8u + gs) * 8u + i) * 16u + l];
                        }
                    }
                    ds41_rope_tail128(qr, cs + i * 64u);
                    uint16_t *st = qi + (hh >> 4) * (16u * TT_DS41_INDEX_DIM);
                    const uint32_t row = hh & 15u;
                    for (uint32_t d = 0u; d < TT_DS41_INDEX_DIM; ++d) {
                        st[ds41_bf16_strip_idx(row, d)] = q38_f32_to_bf16(qr[d]);
                    }
                }
                nrow[i] = (p.p0 + t0 + i + 1u) / a.ratio;
                m[i] = 0u;
                cnt[i] = 0u;
                cm[i] = 0u;
                ccnt[i] = 0u;
                R = nrow[i] > R ? nrow[i] : R;
            }
            FENCE_L1();
            bool cq[8];
            bool any_cq = false;
            uint32_t *cblks = (uint32_t *)TT_DS41_L1_PF_CBLKS_ADDR;
            for (uint32_t i = 0u; i < ng; ++i) {
                cq[i] = nrow[i] > TT_DS41_CAND_ROWS;
                any_cq = any_cq || cq[i];
                if (cq[i] && cand_flt) {
                    noc_read_async(g_cfg.dram_coord[(t0 + i) & 7u], a.pf_cmask_dram + (g % TT_DS41_CHIPS) * sh_cm + (g / TT_DS41_CHIPS) * 8192u,
                                   TT_DS41_L1_PF_CBLKS_ADDR + i * 8192u, 8192u, ID_SYNC);
                }
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
            mvmul_setup(TT_Q38_WFMT_BF16, TT_DS41_INDEX_DIM / 16u, kKx, true, false);
            const uint32_t *raw32 = (const uint32_t *)kRaw;
            const float *s0 = (const float *)kS0, *s1 = (const float *)kS1;
            uint16_t *kx = (uint16_t *)kKx;
            auto score_batch = [&](uint32_t nr, uint32_t any_need, const uint32_t qneed[8], const uint32_t r_row[16], bool is_cand_src,
                                   uint32_t rb_base) {
                if (any_need != 0u) {
                    for (uint32_t k = 0u; k < nr; ++k) {
                        if (!((any_need >> k) & 1u)) continue;
                        const uint32_t r = r_row[k];
                        noc_read_async(g_cfg.dram_coord[r & 7u], a.ik_dram + (r >> 3) * 256u, kRaw + k * 256u, 256u, ID_SYNC);
                    }
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                    const uint32_t nkg = (nr + 7u) >> 3;
                    for (uint32_t k = 0u; k < nkg * 8u; ++k) {
                        const bool on = (any_need >> k) & 1u;
                        const uint32_t *rk = raw32 + k * 64u;
                        for (uint32_t kt = 0u; kt < 8u; ++kt) {
                            uint32_t *dst = (uint32_t *)(kx + (((k >> 3) * 8u + kt) * 8u + (k & 7u)) * 16u);
                            const uint32_t *src = rk + kt * 8u;
                            for (uint32_t ww = 0u; ww < 8u; ++ww) {
                                dst[ww] = on ? src[ww] : 0u;
                            }
                        }
                    }
                    FENCE_L1();
                }
                for (uint32_t i = 0u; i < ng; ++i) {
                    if (nrow[i] <= TT_DS41_INDEX_TOPK) continue;
                    Ds41ScoreRow *bi = bat + i * 256u;
                    const bool keep_bmx = is_cand_src && cq[i];
                    float bm[2] = {TT_DS41_ATTN_NEG_INF, TT_DS41_ATTN_NEG_INF};
                    if (qneed[i] != 0u) {
                        const uint32_t qi_addr = TT_DS41_L1_PF_SQ_ADDR + i * 8192u;
                        mvmul_strip_groups<true>(qi_addr, kKx, 8u * 256u, kS0, 512u, 8u, TT_Q38_WFMT_BF16, nr);
                        mvmul_strip_groups<true>(qi_addr + 4096u, kKx, 8u * 256u, kS1, 512u, 8u, TT_Q38_WFMT_BF16, nr);
                        const float *wi = w + i * 32u;
                        for (uint32_t k = 0u; k < nr; ++k) {
                            if (!((qneed[i] >> k) & 1u)) continue;
                            const uint32_t r = r_row[k];
                            float sv = 0.0f;
                            const float *d0 = s0 + k * 16u, *d1 = s1 + k * 16u;
                            for (uint32_t hh = 0u; hh < 16u; ++hh) sv = sv + (d0[hh] > 0.0f ? d0[hh] : 0.0f) * wi[hh];
                            for (uint32_t hh = 0u; hh < 16u; ++hh) sv = sv + (d1[hh] > 0.0f ? d1[hh] : 0.0f) * wi[16u + hh];
                            if (keep_bmx) {
                                bm[k >> 3] = sv > bm[k >> 3] ? sv : bm[k >> 3];
                            }
                            bi[cnt[i]++] = Ds41ScoreRow{sv, r};
                            if (cnt[i] == 256u) {
                                ds41_pf_sel_merge(best + i * TT_DS41_INDEX_TOPK, m[i], bi, 256u);
                                cnt[i] = 0u;
                            }
                        }
                    }
                    if (keep_bmx && rb_base < nrow[i]) {
                        const uint32_t b0 = rb_base / TT_DS41_CAND_BLOCK;
                        const uint32_t pin_blk = (nrow[i] + TT_DS41_CAND_BLOCK - 1u) / TT_DS41_CAND_BLOCK - 1u;
                        Ds41ScoreRow *cbi = cbat + i * 256u;
                        cbi[ccnt[i]++] = Ds41ScoreRow{bm[0], b0};
                        if (rb_base + TT_DS41_CAND_BLOCK < nrow[i]) {
                            cbi[ccnt[i]++] = Ds41ScoreRow{bm[1], b0 + 1u};
                        }
                        if (ccnt[i] >= 254u) {
                            ds41_pf_cand_merge(cbest + i * TT_DS41_CAND_BLOCKS, cm[i], cbi, ccnt[i], pin_blk);
                            ccnt[i] = 0u;
                        }
                    }
                }
            };
            if (cand_flt && any_cq) {
                // Phase 2B: O(1) 8-way sorted candidate-block union merge (scores only candidate blocks instead of scanning 0..R)
                uint32_t cp[8] = {0u}, clim[8];
                for (uint32_t i = 0u; i < ng; ++i) {
                    clim[i] = (nrow[i] <= TT_DS41_INDEX_TOPK)
                                  ? 0u
                                  : (cq[i] ? TT_DS41_CAND_BLOCKS : ((nrow[i] + TT_DS41_CAND_BLOCK - 1u) / TT_DS41_CAND_BLOCK));
                }
                auto blk_of = [&](uint32_t i, uint32_t idx) -> uint32_t {
                    return cq[i] ? cblks[i * TT_DS41_CAND_BLOCKS + idx] : idx;
                };
                for (;;) {
                    uint32_t b_pair[2];
                    uint32_t qneed[8] = {0u};
                    uint32_t nb_p = 0u;
                    while (nb_p < 2u) {
                        uint32_t mn = 0xFFFFFFFFu;
                        for (uint32_t i = 0u; i < ng; ++i) {
                            if (cp[i] < clim[i]) {
                                const uint32_t b = blk_of(i, cp[i]);
                                if (b < mn) mn = b;
                            }
                        }
                        if (mn == 0xFFFFFFFFu) break;
                        b_pair[nb_p] = mn;
                        for (uint32_t i = 0u; i < ng; ++i) {
                            if (cp[i] < clim[i] && blk_of(i, cp[i]) == mn) {
                                for (uint32_t e = 0u; e < TT_DS41_CAND_BLOCK; ++e) {
                                    if (mn * TT_DS41_CAND_BLOCK + e < nrow[i]) {
                                        qneed[i] |= 1u << (nb_p * TT_DS41_CAND_BLOCK + e);
                                    }
                                }
                                ++cp[i];
                            }
                        }
                        ++nb_p;
                    }
                    if (nb_p == 0u) break;
                    const uint32_t nr = nb_p * TT_DS41_CAND_BLOCK;
                    uint32_t any_need = 0u, r_row[16];
                    for (uint32_t i = 0u; i < ng; ++i) any_need |= qneed[i];
                    for (uint32_t k = 0u; k < nr; ++k) r_row[k] = b_pair[k >> 3] * TT_DS41_CAND_BLOCK + (k & 7u);
                    score_batch(nr, any_need, qneed, r_row, false, 0u);
                }
            } else {
                for (uint32_t rb = 0u; rb < R; rb += 16u) {
                    const uint32_t nr = (R - rb < 16u) ? (R - rb) : 16u;
                    uint32_t any_need = 0u, qneed[8], r_row[16];
                    for (uint32_t k = 0u; k < nr; ++k) r_row[k] = rb + k;
                    for (uint32_t i = 0u; i < ng; ++i) {
                        qneed[i] = 0u;
                        if (nrow[i] <= TT_DS41_INDEX_TOPK) continue;
                        for (uint32_t k = 0u; k < nr && rb + k < nrow[i]; ++k) qneed[i] |= 1u << k;
                        any_need |= qneed[i];
                    }
                    score_batch(nr, any_need, qneed, r_row, cand_src, rb);
                }
            }
            for (uint32_t i = 0u; i < ng; ++i) {
                if (nrow[i] <= TT_DS41_INDEX_TOPK) {
                    continue;
                }
                if (cnt[i] != 0u) {
                    ds41_pf_sel_merge(best + i * TT_DS41_INDEX_TOPK, m[i], bat + i * 256u, cnt[i]);
                }
                (void)ds41_rows_ascending(best + i * TT_DS41_INDEX_TOPK, m[i], nrow[i], nullptr, (uint32_t *)TT_DS41_L1_PF_SROWS_ADDR);
                FENCE_L1();
                noc_write_async(g_cfg.dram_coord[(t0 + i) & 7u], p.sel_dram + c * sh_s + (g / TT_DS41_CHIPS) * 2048u, TT_DS41_L1_PF_SROWS_ADDR,
                                2048u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
                if (cand_src && cq[i]) {                               // the query's 2,048 sorted candidate block IDs (8 KB fixed)
                    const uint32_t pin_blk = (nrow[i] + TT_DS41_CAND_BLOCK - 1u) / TT_DS41_CAND_BLOCK - 1u;
                    if (ccnt[i] != 0u) {
                        ds41_pf_cand_merge(cbest + i * TT_DS41_CAND_BLOCKS, cm[i], cbat + i * 256u, ccnt[i], pin_blk);
                    }
                    uint32_t *crows = (uint32_t *)TT_DS41_L1_PF_CROWS_ADDR;
                    const Ds41ScoreRow *cb = cbest + i * TT_DS41_CAND_BLOCKS;
                    for (uint32_t k = 0u; k < TT_DS41_CAND_BLOCKS; ++k) {
                        crows[k] = (k < cm[i]) ? cb[k].row : 0xFFFFFFFFu;
                    }
                    FENCE_L1();
                    noc_write_async(g_cfg.dram_coord[(t0 + i) & 7u], a.pf_cmask_dram + c * sh_cm + (g / TT_DS41_CHIPS) * 8192u,
                                    TT_DS41_L1_PF_CROWS_ADDR, 8192u, ID_SYNC);
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                }
            }
        }
    }
    ds41_pf_round(helper, nh);
    ds41_pf_mark(0x9D000u);
    ++g_round;
    if (g_cfg.core_idx == 0u) {
        ds41_pf_ag8(p.sel_dram, sh_s);
        if ((a.flags & TT_DS41_ATT_CAND_SOURCE) != 0u && (p.p0 + p.n) / a.ratio > TT_DS41_CAND_ROWS) {   // the same on every chip
            ds41_pf_ag8(a.pf_cmask_dram, sh_cm);
        }
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Attention over a chunk, parts b + d (D3-5b-3b/d): wq_b over the chunk (ds41_pf_mm, the chip's 16 heads, local), then one task a
// (local head, block of 32 queries) on the helpers, on the FPU: the block's queries (RoPE'd, BF16) as 2 strips of 16; keys in chunks
// of 160 (the block's 128-position window from LAT, then the compressed rows 0 .. R - 1 from the layer's cache, R the last query's
// row count); scores^T = keys (32 at a time) x the query strips; decode's online softmax per query (ds41_attn_part_add's update,
// the window / causal masks), P in BF16; out += P x V^T strips (32-byte pieces of the latents); the sink and the inverse RoPE as
// ds41_attn_merge; BF16 into wo_a's input (group hl / 8, ds41_pf_mm layout, K 4,096). Key rows invalid for every query of the block
// are zeroed, so masked keys add nothing. A query with more than 512 compressed rows sees only its selection (SEL, written by the
// last index source's ds41_pf_attn_sel): per chunk a bit mask from its ascending list.
#define TT_DS41_PF_KC 160u                                            // keys a chunk (10 tiles)
#define TT_DS41_L1_PF_QF_ADDR (TT_DS41_L1_PF_X_ADDR + 0x00000u)       // [32 strips][32 tokens][16] F32 (64 KB)
#define TT_DS41_L1_PF_QS_ADDR (TT_DS41_L1_PF_X_ADDR + 0x10000u)       // 2 query strips, BF16 tensix rows, 16 KB each
#define TT_DS41_L1_PF_KX_ADDR (TT_DS41_L1_PF_X_ADDR + 0x18000u)       // 32 keys, [4][32][8][16] BF16 (32 KB)
#define TT_DS41_L1_PF_SOUT_ADDR (TT_DS41_L1_PF_X_ADDR + 0x20000u)     // scores^T: [5 sub-chunks][2 strips][32 keys][16] F32 (20 KB)
#define TT_DS41_L1_PF_PX_ADDR (TT_DS41_L1_PF_X_ADDR + 0x25000u)       // P, [4][10][8][16] BF16 (10 KB)
#define TT_DS41_L1_PF_OACC_ADDR (TT_DS41_L1_PF_X_ADDR + 0x28000u)     // out [32][512] F32 (64 KB)
#define TT_DS41_L1_PF_PVO_ADDR (TT_DS41_L1_PF_X_ADDR + 0x38000u)      // one PV strip's [32][16] F32 (2 KB)
#define TT_DS41_L1_PF_ML_ADDR (TT_DS41_L1_PF_X_ADDR + 0x38800u)       // m [32], l [32]
#define TT_DS41_L1_PF_CS_ADDR (TT_DS41_L1_PF_X_ADDR + 0x39000u)       // the queries' cos / sin rows, [32][64] F32 (8 KB)
#define TT_DS41_L1_PF_OUTB_ADDR (TT_DS41_L1_PF_X_ADDR + 0x3B000u)     // the block's outputs [32][512] BF16, then [32][8][16] pieces (32 KB)
#define TT_DS41_L1_PF_OSTG_ADDR (TT_DS41_L1_PF_X_ADDR + 0x43000u)     // one 8-row group's wo_a piece, [32][8][16] BF16 (8 KB)
#define TT_DS41_L1_PF_VT_ADDR TT_DS41_L1_W_STAGE_ADDR                  // V^T: 32 strips x 10 tiles x 512 B (160 KB)
#define TT_DS41_L1_PF_LATS_ADDR (TT_DS41_L1_W_STAGE_ADDR + TT_DS41_W_SLOT_STRIDE)   // the chunk's latents, 160 x 1 KB
static_assert(TT_DS41_L1_PF_OSTG_ADDR + 0x2000u <= TT_DS41_L1_PF_X_ADDR + TT_DS41_PF_X_BYTES);
static_assert(TT_DS41_PF_KC * 1024u <= TT_DS41_W_SLOT_STRIDE && 32u * 10u * 512u <= TT_DS41_W_SLOT_STRIDE);
#define TT_DS41_L1_PF_SELB_ADDR TT_DS41_L1_PF_QF_ADDR                 // the block's selections, [32][512] u32 (after the queries)
#define TT_DS41_L1_PF_SMSK_ADDR (TT_DS41_L1_PF_X_ADDR + 0x47000u)     // a chunk's selected keys, [32][5] u32 bits
#define TT_DS41_L1_PF_SSP_ADDR (TT_DS41_L1_PF_X_ADDR + 0x47400u)      // each query's cursor in its selection, [32] u32
static_assert(TT_DS41_PF_KC <= 5u * 32u && 32u * 512u * 4u <= 0x10000u);

struct Ds41PfAttnCore {
    uint32_t qy_dram;                  // wq_b's output (strip-major, [512 strips][m_pad][16] F32)
    uint32_t woa_x_dram;               // wo_a's inputs: group g's at + g * n_pass * 256 KB (ds41_pf_mm layout, K 4,096)
};

[[maybe_unused, gnu::noinline]] static void ds41_pf_attn_core(const Ds41AttnDesc &a, const Ds41PfAttn &p, const Ds41PfAttnCore &q) {
    const bool helper = !g_cfg.is_lead;
    const uint32_t c = g_cfg.chip_idx, h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const float *misc = ds41_att_misc();
    const bool compressed = (a.flags & TT_DS41_ATT_COMPRESSED) != 0u;
    const uint32_t m_pad = (p.n + TT_DS41_PF_PASS - 1u) & ~(TT_DS41_PF_PASS - 1u), n_blk = m_pad / TT_DS41_PF_PASS;
    constexpr float kScale = 0.044194173824159216f;                    // 512 ^ -0.5
    // b: wq_b, the chip's 16 heads (512 strips, K 1280) -> QY
    ds41_pf_mm(Ds41PfMm{a.wqb_dram, TT_DS41_Q_LORA, TT_DS41_HEADS_CHIP * TT_DS41_HEAD_DIM / 16u, TT_Q38_WFMT_BFP8, a.wqb_sb,
                        p.xq_dram, p.n, q.qy_dram, 0u});
    ds41_pf_mark(0xA0000u);
    if (helper) {
        float *qf = (float *)TT_DS41_L1_PF_QF_ADDR;
        uint16_t *qs = (uint16_t *)TT_DS41_L1_PF_QS_ADDR;
        uint16_t *kx = (uint16_t *)TT_DS41_L1_PF_KX_ADDR;
        float *sout = (float *)TT_DS41_L1_PF_SOUT_ADDR;
        uint16_t *px = (uint16_t *)TT_DS41_L1_PF_PX_ADDR;
        float *oacc = (float *)TT_DS41_L1_PF_OACC_ADDR;
        const float *pvo = (const float *)TT_DS41_L1_PF_PVO_ADDR;
        float *mrow = (float *)TT_DS41_L1_PF_ML_ADDR, *lrow = mrow + 32u;
        float *csr = (float *)TT_DS41_L1_PF_CS_ADDR;
        uint16_t *outb = (uint16_t *)TT_DS41_L1_PF_OUTB_ADDR;
        uint16_t *vt = (uint16_t *)TT_DS41_L1_PF_VT_ADDR;
        const uint16_t *lats = (const uint16_t *)TT_DS41_L1_PF_LATS_ADDR;
        for (uint32_t task = h; task < TT_DS41_HEADS_CHIP * n_blk; task += nh) {
            const uint32_t hl = task / n_blk, b = task % n_blk, t0 = b * TT_DS41_PF_PASS;
            const uint32_t nq = (p.n - t0 < TT_DS41_PF_PASS) ? (p.n - t0) : TT_DS41_PF_PASS;
            const uint32_t q0 = p.p0 + t0, q_last = q0 + nq - 1u;
            ds41_pf_mark(0xB0000u | task);
            // the queries: 32 strips of the head, RoPE per position, BF16 into the 2 query strips (rows >= nq zero)
            for (uint32_t s = 0u; s < 32u; ++s) {
                const uint32_t gs = hl * 32u + s;
                noc_read_async(g_cfg.dram_coord[gs & 7u], q.qy_dram + (gs >> 3) * m_pad * 64u + t0 * 64u,
                               TT_DS41_L1_PF_QF_ADDR + s * 2048u, nq * 64u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            for (uint32_t i = 0u; i < nq; ++i) {
                const uint32_t pos = q0 + i;
                const uint32_t tbl = compressed ? p.rope_yarn_dram : p.rope_plain_dram;
                const uint32_t ridx = p.rope_rel ? (compressed ? (pos + 1u - p.p0) : (pos - p.p0)) : pos;
                noc_read_async(g_cfg.dram_coord[ridx & 7u], tbl + (ridx >> 3) * 256u, TT_DS41_L1_PF_CS_ADDR + i * 256u, 256u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            for (uint32_t i = 0u; i < 2u * 16u * TT_DS41_HEAD_DIM; ++i) {
                qs[i] = 0u;
            }
            for (uint32_t i = 0u; i < nq; ++i) {
                float *qv = (float *)TT_DS41_L1_PF_QV_ADDR;
                for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                    qv[d] = qf[((d >> 4) * 32u + i) * 16u + (d & 15u)];
                }
                ds41_rope_tail(qv, csr + i * 64u, false);
                uint16_t *st = qs + (i >> 4) * (16u * TT_DS41_HEAD_DIM);
                for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                    st[ds41_bf16_strip_idx(i & 15u, d)] = q38_f32_to_bf16(qv[d]);
                }
            }
            // the selections of the queries with more than 512 rows (into QF, free now), and their cursors
            const bool sel = compressed && ds41_pf_sel_query(q_last, a.ratio);
            uint32_t *selb = (uint32_t *)TT_DS41_L1_PF_SELB_ADDR, *msk = (uint32_t *)TT_DS41_L1_PF_SMSK_ADDR;
            uint32_t *sp = (uint32_t *)TT_DS41_L1_PF_SSP_ADDR;
            if (sel) {
                const uint32_t sh_s = ds41_pf_sel_shard(p.n);
                for (uint32_t i = 0u; i < nq; ++i) {
                    sp[i] = 0u;
                    if (ds41_pf_sel_query(q0 + i, a.ratio)) {
                        const uint32_t t = t0 + i, g = t / 8u;
                        noc_read_async(g_cfg.dram_coord[t & 7u], p.sel_dram + (g % TT_DS41_CHIPS) * sh_s + (g / TT_DS41_CHIPS) * 2048u,
                                       TT_DS41_L1_PF_SELB_ADDR + i * 2048u, 2048u, ID_SYNC);
                    }
                }
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
            for (uint32_t i = 0u; i < 32u; ++i) {
                mrow[i] = TT_DS41_ATTN_NEG_INF;
                lrow[i] = 0.0f;
            }
            for (uint32_t i = 0u; i < 32u * TT_DS41_HEAD_DIM; ++i) {
                oacc[i] = 0.0f;
            }
            // D5-v2 Phase 2-A: chunks: 0 = the 160-row window (LAT), then compressed rows:
            //   - when !sel (R <= 512): sequential 160-row chunks over 0..R-1;
            //   - when sel (sparse regime, 1K..1M): streaming 32-way sorted union merge over the queries' top-512 lists in 160-row
            //     chunks (O(1) in context length instead of O(L), bit-identical to scanning 0..R-1).
            const uint32_t R = compressed ? (q_last + 1u) / a.ratio : 0u;
            uint32_t *u_rows = (uint32_t *)TT_DS41_L1_PF_OV_ADDR;               // 640 B (<= 2 KB OV buffer, dead until post-loop)
            auto run_chunk = [&](bool win, uint32_t base, uint32_t nk, bool use_union) {
                uint32_t rd = 0u;
                for (uint32_t k = 0u; k < TT_DS41_PF_KC; ++k) {
                    bool valid;
                    uint32_t ch = 0u, addr = 0u;
                    if (win) {
                        const int32_t x = int32_t(q0) - int32_t(TT_DS41_WINDOW - 1u) + int32_t(k);
                        valid = x >= 0 && uint32_t(x) <= q_last;
                        const uint32_t r = t0 + k;
                        ch = r & 7u;
                        addr = p.lat_dram + (r >> 3) * 1024u;
                    } else {
                        valid = k < nk;
                        const uint32_t r = valid ? (use_union ? u_rows[k] : (base + k)) : 0u;
                        ch = r & 7u;
                        addr = a.ckv_dram + (r >> 3) * 1024u;
                    }
                    if (valid) {
                        if (++rd == 64u) {
                            noc_wait_id(NOC0_BASE, ID_SYNC);
                            rd = 1u;
                        }
                        noc_read_async(g_cfg.dram_coord[ch], addr, TT_DS41_L1_PF_LATS_ADDR + k * 1024u, 1024u, ID_SYNC);
                    } else {
                        uint32_t *z = (uint32_t *)(TT_DS41_L1_PF_LATS_ADDR + k * 1024u);
                        for (uint32_t w = 0u; w < 256u; ++w) {
                            z[w] = 0u;
                        }
                    }
                }
                noc_wait_id(NOC0_BASE, ID_SYNC);
                // key tiles of the chunk, at least 4 (padding keys are zeroed latents with P = 0)
                const uint32_t kt = ((nk + 15u) / 16u < 4u) ? 4u : (nk + 15u) / 16u;
                // scores^T, 32 keys at a time
                wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
                mvmul_setup(TT_Q38_WFMT_BF16, TT_DS41_HEAD_DIM / 16u, TT_DS41_L1_PF_KX_ADDR, true, false);
                for (uint32_t sc = 0u; sc * 32u < nk; ++sc) {
                    const uint32_t rows = (nk - sc * 32u < 32u) ? (nk - sc * 32u) : 32u;
                    for (uint32_t r = 0u; r < 32u; ++r) {
                        const uint32_t *src = (const uint32_t *)(lats + (sc * 32u + r) * TT_DS41_HEAD_DIM);
                        for (uint32_t t = 0u; t < 32u; ++t) {
                            uint32_t *dst = (uint32_t *)(kx + (((r >> 3) * 32u + t) * 8u + (r & 7u)) * 16u);
                            for (uint32_t w = 0u; w < 8u; ++w) {
                                dst[w] = src[t * 8u + w];
                            }
                        }
                    }
                    FENCE_L1();
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        mvmul_strip_groups<true>(TT_DS41_L1_PF_QS_ADDR + j * 16384u, TT_DS41_L1_PF_KX_ADDR, 32u * 256u,
                                                 TT_DS41_L1_PF_SOUT_ADDR + (sc * 2u + j) * 2048u, 512u, TT_DS41_HEAD_DIM / 16u,
                                                 TT_Q38_WFMT_BF16, rows, 0u, 0u, 0u, 0u);
                    }
                }
                // the online softmax per query -> P (BF16, [4][kt][8][16])
                for (uint32_t i = 0u; i < kt * 4u * 128u / 2u; ++i) {
                    ((uint32_t *)px)[i] = 0u;
                }
                for (uint32_t i = 0u; i < nq; ++i) {
                    const uint32_t qp = q0 + i;
                    const uint32_t n_ok = compressed ? (qp + 1u) / a.ratio : 0u;
                    const uint32_t *mi = msk + i * 5u;
                    float m = mrow[i];
                    for (uint32_t k = 0u; k < nk; ++k) {
                        const int32_t x = int32_t(q0) - int32_t(TT_DS41_WINDOW - 1u) + int32_t(k);
                        const bool ok = win ? (x >= 0 && x <= int32_t(qp) && int32_t(qp) - x <= int32_t(TT_DS41_WINDOW - 1u))
                                            : (use_union ? (((mi[k >> 5] >> (k & 31u)) & 1u) != 0u) : (base + k < n_ok));
                        if (!ok) continue;
                        const float sv = sout[((k >> 5) * 2u + (i >> 4)) * 512u + (k & 31u) * 16u + (i & 15u)] * kScale;
                        m = sv > m ? sv : m;
                    }
                    const float f = q38_expf(mrow[i] - m);
                    float l = lrow[i] * f;
                    float *o = oacc + i * TT_DS41_HEAD_DIM;
                    for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                        o[d] = o[d] * f;
                    }
                    for (uint32_t k = 0u; k < nk; ++k) {
                        const int32_t x = int32_t(q0) - int32_t(TT_DS41_WINDOW - 1u) + int32_t(k);
                        const bool ok = win ? (x >= 0 && x <= int32_t(qp) && int32_t(qp) - x <= int32_t(TT_DS41_WINDOW - 1u))
                                            : (use_union ? (((mi[k >> 5] >> (k & 31u)) & 1u) != 0u) : (base + k < n_ok));
                        if (!ok) continue;
                        const float sv = sout[((k >> 5) * 2u + (i >> 4)) * 512u + (k & 31u) * 16u + (i & 15u)] * kScale;
                        const uint16_t pb = q38_f32_to_bf16(q38_expf(sv - m));
                        l = l + q38_bf16_to_f32(pb);
                        px[(((i >> 3) * kt + (k >> 4)) * 8u + (i & 7u)) * 16u + (k & 15u)] = pb;
                    }
                    mrow[i] = m;
                    lrow[i] = l;
                }
                // V^T strips (32 dims strips x kt tiles; column = key: its 16 dims) and out += P x V^T
                for (uint32_t d = 0u; d < 32u; ++d) {
                    uint16_t *vs = vt + d * (kt * 256u);
                    for (uint32_t k = 0u; k < kt * 16u; ++k) {
                        const uint32_t *src = (const uint32_t *)(lats + k * TT_DS41_HEAD_DIM + d * 16u);
                        uint32_t *dst = (uint32_t *)(vs + (k >> 4) * 256u + ((k & 15u) >> 1) * 32u + (k & 1u) * 16u);
                        for (uint32_t w = 0u; w < 8u; ++w) {
                            dst[w] = src[w];
                        }
                    }
                }
                FENCE_L1();
                wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
                mvmul_setup(TT_Q38_WFMT_BF16, kt, TT_DS41_L1_PF_PX_ADDR, true, false);
                for (uint32_t d = 0u; d < 32u; ++d) {
                    mvmul_strip_groups<true>(TT_DS41_L1_PF_VT_ADDR + d * (kt * 512u), TT_DS41_L1_PF_PX_ADDR, kt * 256u,
                                             TT_DS41_L1_PF_PVO_ADDR, 512u, kt, TT_Q38_WFMT_BF16, nq, 0u, 0u, 0u, 0u);
                    wait_tensix(WAIT_PACK);
                    for (uint32_t i = 0u; i < nq; ++i) {
                        float *o = oacc + i * TT_DS41_HEAD_DIM + d * 16u;
                        for (uint32_t e = 0u; e < 16u; ++e) {
                            o[e] = o[e] + pvo[i * 16u + e];
                        }
                    }
                }
            };
            // 1) sliding window chunk
            run_chunk(true, 0u, TT_DS41_PF_KC, false);
            // 2) compressed chunks
            if (compressed && R > 0u) {
                if (!sel) {
                    for (uint32_t base = 0u; base < R; base += TT_DS41_PF_KC) {
                        const uint32_t nk = (R - base < TT_DS41_PF_KC) ? (R - base) : TT_DS41_PF_KC;
                        run_chunk(false, base, nk, false);
                    }
                } else {
                    uint32_t qlim[32];
                    for (uint32_t i = 0u; i < nq; ++i) {
                        const uint32_t n_ok = (q0 + i + 1u) / a.ratio;
                        qlim[i] = (n_ok > TT_DS41_INDEX_TOPK) ? TT_DS41_INDEX_TOPK : n_ok;
                    }
                    auto qrow = [&](uint32_t i, uint32_t idx) -> uint32_t {
                        return ((q0 + i + 1u) / a.ratio > TT_DS41_INDEX_TOPK) ? selb[i * TT_DS41_INDEX_TOPK + idx] : idx;
                    };
                    for (;;) {
                        for (uint32_t i = 0u; i < nq * 5u; ++i) msk[i] = 0u;
                        uint32_t nk = 0u;
                        while (nk < TT_DS41_PF_KC) {
                            uint32_t mn = 0xFFFFFFFFu;
                            for (uint32_t i = 0u; i < nq; ++i) {
                                if (sp[i] < qlim[i]) {
                                    const uint32_t r = qrow(i, sp[i]);
                                    if (r < mn) mn = r;
                                }
                            }
                            if (mn == 0xFFFFFFFFu) break;
                            u_rows[nk] = mn;
                            for (uint32_t i = 0u; i < nq; ++i) {
                                if (sp[i] < qlim[i] && qrow(i, sp[i]) == mn) {
                                    msk[i * 5u + (nk >> 5)] |= 1u << (nk & 31u);
                                    ++sp[i];
                                }
                            }
                            ++nk;
                        }
                        if (nk == 0u) break;
                        run_chunk(false, 0u, nk, true);
                    }
                }
            }
            // the sink, the inverse RoPE, BF16; wo_a's input: group hl / 8, head hl % 8 = tiles 32 (hl % 8) ..
            const float sink = misc[TT_DS41_ATT_MISC_SINK + c * TT_DS41_HEADS_CHIP + hl];
            for (uint32_t i = 0u; i < nq; ++i) {
                const float mx = sink > mrow[i] ? sink : mrow[i];
                const float w = lrow[i] > 0.0f ? q38_expf(mrow[i] - mx) : 0.0f;
                const float rden = q38_recipf(lrow[i] * w + q38_expf(sink - mx));
                float *ov = (float *)TT_DS41_L1_PF_OV_ADDR;
                for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                    ov[d] = oacc[i * TT_DS41_HEAD_DIM + d] * w * rden;
                }
                ds41_rope_tail(ov, csr + i * 64u, true);
                for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
                    outb[i * TT_DS41_HEAD_DIM + d] = q38_f32_to_bf16(ov[d]);
                }
            }
            const uint32_t g = hl / 8u, j = hl % 8u;
            uint16_t *ostg = (uint16_t *)TT_DS41_L1_PF_OSTG_ADDR;
            for (uint32_t g8 = 0u; g8 * 8u < nq; ++g8) {
                for (uint32_t t = 0u; t < 32u; ++t) {
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        const uint32_t i = g8 * 8u + r;
                        for (uint32_t e = 0u; e < 16u; ++e) {
                            ostg[(t * 8u + r) * 16u + e] = (i < nq) ? outb[i * TT_DS41_HEAD_DIM + t * 16u + e] : uint16_t(0);
                        }
                    }
                }
                noc_write_async(g_cfg.dram_coord[b & 7u], q.woa_x_dram + g * ((n_blk + 7u) / 8u) * 262144u + (b >> 3) * 262144u + (g8 * 256u + 32u * j) * 256u,
                                TT_DS41_L1_PF_OSTG_ADDR, 8192u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
        }
    }
    ds41_pf_mark(0xC0000u);
    ds41_pf_round(helper, nh);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Attention over a chunk, part e (D3-5b-3e): wo_a (the chip's 2 groups: strips 0..63 on group 0's input, 64..127 on group 1's),
// gathered; every token's 8,192 values (chip-major, decode's order) to BF16 in ds41_pf_mm's layout (K 8,192); wo_b (the chip's 80
// strips), gathered: y is then on every chip, strip-major ([chip][80 strips], strip g = dims 16 g ..; ds41_pf_mhc_post's
// strip-major mode reads it).
struct Ds41PfAttnOut {
    uint32_t woa_x_dram;               // ds41_pf_attn_core's output
    uint32_t oa_ag_dram;               // wo_a's outputs gathered: every channel [chip][16 slots][m_pad][16] F32
    uint32_t wob_x_dram;               // wo_b's input, ds41_pf_mm layout, K 8,192 (channel 0)
    uint32_t y_ag_dram;                // wo_b's outputs gathered: every channel [chip][10 slots][m_pad][16] F32
};
#define TT_DS41_L1_PF_OAST_ADDR (TT_DS41_L1_PF_X_ADDR + 0x00000u)     // one 8-token group's [4][128][8][16] F32 (256 KB)
#define TT_DS41_L1_PF_OBX_ADDR (TT_DS41_L1_PF_X_ADDR + 0x40000u)      // its [512][8][16] BF16 (128 KB)
static_assert(TT_DS41_L1_PF_OBX_ADDR + 0x20000u <= TT_DS41_L1_PF_X_ADDR + TT_DS41_PF_X_BYTES);

[[maybe_unused, gnu::noinline]] static void ds41_pf_attn_out(const Ds41AttnDesc &a, const Ds41PfAttn &p, const Ds41PfAttnOut &o) {
    const bool helper = !g_cfg.is_lead;
    const uint32_t c = g_cfg.chip_idx, h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const uint32_t m_pad = (p.n + TT_DS41_PF_PASS - 1u) & ~(TT_DS41_PF_PASS - 1u), n_pass = m_pad / TT_DS41_PF_PASS;
    const uint32_t sh_oa = 16u * m_pad * 64u, sh_ob = 10u * m_pad * 64u;
    constexpr uint32_t kOa = TT_DS41_O_GROUPS_CHIP * TT_DS41_O_LORA / 16u;   // 128
    constexpr uint32_t kGk = TT_DS41_HEADS_CHIP / TT_DS41_O_GROUPS_CHIP * TT_DS41_HEAD_DIM;   // 4,096
    // wo_a
    for (uint32_t g = 0u; g < TT_DS41_O_GROUPS_CHIP; ++g) {
        ds41_pf_mm(Ds41PfMm{a.woa_dram + (g * (kOa / 2u) / 8u) * a.woa_sb, kGk, kOa / 2u, TT_Q38_WFMT_BFP8, a.woa_sb,
                            o.woa_x_dram + g * ((n_pass + 7u) / 8u) * (kGk * 64u), p.n, o.oa_ag_dram + c * sh_oa, g * (kOa / 2u)});
    }
    ++g_round;
    if (g_cfg.core_idx == 0u) {
        ds41_pf_ag8(o.oa_ag_dram, sh_oa);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
    // wo_b's input: groups of 8 tokens on the helpers
    constexpr uint32_t kObK = TT_DS41_O_GROUPS * TT_DS41_O_LORA;           // 8,192
    if (helper) {
        float *st = (float *)TT_DS41_L1_PF_OAST_ADDR;                      // [chip][128 strips][8 tokens][16]
        uint16_t *xb = (uint16_t *)TT_DS41_L1_PF_OBX_ADDR;                 // [512 kt][8][16]
        for (uint32_t g8 = h; g8 * 8u < p.n; g8 += nh) {
            const uint32_t t0 = g8 * 8u, gn = (p.n - t0 < 8u) ? (p.n - t0) : 8u;
            uint32_t rd = 0u;
            for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                for (uint32_t s = 0u; s < kOa; ++s) {
                    if (++rd == 64u) {
                        noc_wait_id(NOC0_BASE, ID_SYNC);
                        rd = 1u;
                    }
                    noc_read_async(g_cfg.dram_coord[s & 7u], o.oa_ag_dram + cc * sh_oa + (s >> 3) * m_pad * 64u + t0 * 64u,
                                   TT_DS41_L1_PF_OAST_ADDR + (cc * kOa + s) * 512u, gn * 64u, ID_SYNC);
                }
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            for (uint32_t kt = 0u; kt < kObK / 16u; ++kt) {                // kt = chip * 128 + strip
                for (uint32_t r = 0u; r < 8u; ++r) {
                    for (uint32_t e = 0u; e < 16u; ++e) {
                        xb[(kt * 8u + r) * 16u + e] = (r < gn) ? q38_f32_to_bf16(st[(kt * 8u + r) * 16u + e]) : uint16_t(0);
                    }
                }
            }
            const uint32_t pp = t0 / TT_DS41_PF_PASS, gg = (t0 % TT_DS41_PF_PASS) >> 3;
            noc_write_async(g_cfg.dram_coord[pp & 7u], o.wob_x_dram + (pp >> 3) * kObK * 64u + gg * (kObK / 16u) * 256u, TT_DS41_L1_PF_OBX_ADDR,
                            (kObK / 16u) * 256u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
    }
    ds41_pf_round(helper, nh);
    // wo_b, gathered
    ds41_pf_mm(Ds41PfMm{a.wob_dram, kObK, TT_DS41_DIM_CHIP / 16u, TT_Q38_WFMT_BFP8, a.wob_sb, o.wob_x_dram, p.n,
                        o.y_ag_dram + c * sh_ob, 0u});
    ++g_round;
    if (g_cfg.core_idx == 0u) {
        ds41_pf_ag8(o.y_ag_dram, sh_ob);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Cold experts (D3-5b-5): IQ codes pulled from the pinned host arena and decoded on the helpers into BF16 strips the matvec reads.
// The codebooks live in each helper's private L1 (above the mHC area; the host uploads them once a command).
#define TT_DS41_L1_PF_IQTAB_ADDR 0x134000u    // helpers: iq2xxs_grid 2,048 B, iq2xs_grid 4,096, iq1s_grid 16,384, sign8 1,024, ksigns 128
#define TT_DS41_PF_IQTAB_BYTES 23680u
#define TT_DS41_L1_PF_IQCODE_ADDR 0x13A000u   // helpers: one strip's codes (16 rows, at most 16 x 20 x 74 B = 23,680 B, + 64 B alignment)
#define TT_DS41_L1_PF_IQROW_ADDR 0x140000u    // helpers: one block's 256 decoded values (F32)
static_assert(TT_DS41_L1_PF_IQTAB_ADDR >= TT_DS41_L1_MHC_END && TT_DS41_L1_PF_IQTAB_ADDR + TT_DS41_PF_IQTAB_BYTES <= TT_DS41_L1_PF_IQCODE_ADDR);
static_assert(TT_DS41_L1_PF_IQCODE_ADDR + 23680u + 64u <= TT_DS41_L1_PF_IQROW_ADDR && TT_DS41_L1_PF_IQROW_ADDR + 1024u <= TT_BM_L1_TRACE_ADDR);

static inline uint32_t ds41_iq_block_bytes(uint32_t type) {          // ggml types: IQ2_XXS 16, IQ2_XS 17, IQ1_M 29
    return type == 16u ? 66u : (type == 17u ? 74u : 56u);
}

// D5-0: the helper bin the strips' PCIe pulls go to (B2 or D2; the decode goes to the next bin)
inline uint32_t g_ds41_cold_pbin = DS41_PH_B2_PULL;

// One strip (16 rows of k values; row r's codes at src + r * row bytes in the arena) -> BF16 strip at stage (tensix rows, K = k).
[[maybe_unused, gnu::noinline]] static void ds41_pf_iq_strip(uint64_t src, uint32_t type, uint32_t k, uint32_t stage) {
    const uint32_t bb = ds41_iq_block_bytes(type), nb = k / 256u, rb = nb * bb;
    uint64_t tp = ds41_hprof_t();
    // PCIe reads from a source that is not 64-byte aligned gave wrong data (queue344: strips of 9,504 / 10,656 B, every other one at
    // 32 mod 64): read from the 64-byte boundary below and decode from the offset
    const uint64_t a0 = src & ~63ull;
    const uint32_t off = uint32_t(src - a0);
    noc_read_pcie_async(a0, TT_DS41_L1_PF_IQCODE_ADDR, (off + 16u * rb + 63u) & ~63u, ID_SYNC);
    noc_wait_id(NOC0_BASE, ID_SYNC);
    tp = ds41_hprof_add(g_ds41_cold_pbin, tp);
    const uint32_t codes = TT_DS41_L1_PF_IQCODE_ADDR + off;
    const Ds41IqTables t{(const uint32_t *)TT_DS41_L1_PF_IQTAB_ADDR, (const uint32_t *)(TT_DS41_L1_PF_IQTAB_ADDR + 2048u),
                         (const uint32_t *)(TT_DS41_L1_PF_IQTAB_ADDR + 6144u), (const uint8_t *)(TT_DS41_L1_PF_IQTAB_ADDR + 23552u),
                         (const uint32_t *)(TT_DS41_L1_PF_IQTAB_ADDR + 22528u)};
    // D5-v2 Phase 2: direct-to-BF16-strip 3-entry-LUT decoders (no F32 intermediate, zero per-element FP ops/branches; bit-exact)
    uint16_t *st = (uint16_t *)stage;
    for (uint32_t r = 0u; r < 16u; ++r) {
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t *blk = (const uint8_t *)(codes + r * rb + b * bb);
            uint16_t *tb = st + b * 4096u + r;
            if (type == 16u) {
                ds41_iq2_xxs_to_bf16_s16(blk, tb, t);
            } else if (type == 17u) {
                ds41_iq2_xs_to_bf16_s16(blk, tb, t);
            } else {
                ds41_iq1_m_to_bf16_s16(blk, tb, t);
            }
        }
    }
    FENCE_L1();
    ds41_hprof_add(g_ds41_cold_pbin + 1u, tp);
}

// Helpers: the codebooks from DRAM (channel 0) into L1.
[[maybe_unused]] static inline void ds41_pf_iq_load_tables(uint32_t tab_dram) {
    if (!g_cfg.is_lead) {
        noc_read_async(g_cfg.dram_coord[0], tab_dram, TT_DS41_L1_PF_IQTAB_ADDR, TT_DS41_PF_IQTAB_BYTES, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// MoE over a chunk (D3-5b-4), decode's arithmetic per token (ds41_moe_layer M1-M5): the router (BF16, every chip) and the shared
// expert's w1 / w3 (the chip's 72 strips) as ds41_pf_mm; then per token on the helpers (groups of 8): ds41_route, each resident
// pick's 72 w1 / w3 strips (BFP4, R = 1), SwiGLU x weight (a MISS gives zeros), the shared expert's SwiGLU -> [7][576] BF16, gathered
// across the chips; per token, each of the chip's 80 down strips summed over the resident picks (ascending id) then the shared
// expert, in FP32, as decode; y gathered (strip-major, as ds41_pf_attn_out's). MISS picks contribute nothing here (part 5: cold).
struct Ds41PfMoe {
    uint32_t n;
    uint32_t xn_dram;                  // the normed input (ds41_pf_mm layout, K 5120, channel 0)
    uint32_t r_dram;                   // router (strips 0..23) + shared w1 / w3 (24..95) outputs, strip-major [12 slots][m_pad][16]
    uint32_t h_ag_dram;                // token t's [7][576] BF16 (8 KB) on channel t & 7 at + chip * sh_h + (t >> 3) * 8 KB, gathered
    uint32_t y_ag_dram;                // y, strip-major, gathered: [chip][10 slots][m_pad][16] F32
    uint32_t pick_dram;                // [n] Ds41MoePicks (channel 0)
    uint32_t layer;                    // the cold experts' offset table row
    uint32_t arena_lo, arena_hi;       // this chip's pinned cold arena (IOVA; 0: no cold experts, MISS picks give zeros)
    uint32_t cold_tab_dram;            // [40][384] offset / 64 (0xFFFFFFFF: resident), channel 0
    uint32_t iq_tab_dram;              // the IQ codebooks (23,680 B), channel 0
    uint32_t xr_dram;                  // the normed input row-major: token t on channel t & 7 at + (t >> 3) * 10 KB, BF16 [5120]
    uint32_t yc_dram;                  // each cold pick's down output: (t, q) on channel t & 7 at + ((t >> 3) * 6 + q) * 5 KB, [80][16] F32
    uint32_t cold_stream;              // Phase 2B: != 0: ping-pong 2-slot layer-streaming handshake via PF_COLD_RDY / PF_COLD_DONE
    uint32_t cold_tag_base;            // (cmd.seq & 0xFFFFFF) << 8 for PF_COLD_RDY / PF_COLD_DONE
    uint32_t hist_dram;                // Phase S3-C: != 0: [40][384] u32 all-expert prompt routing histogram (ch 0)
};
static_assert(sizeof(Ds41PfMoe) == 64u);

#define TT_DS41_L1_PF_MXB_ADDR (TT_DS41_L1_PF_X_ADDR + 0x00000u)      // an 8-token group's normed input, [320][8][16] BF16 (80 KB)
#define TT_DS41_L1_PF_MROW_ADDR (TT_DS41_L1_PF_X_ADDR + 0x14000u)     // one token's row, BF16 [5120] (10 KB); stage D: [7][2304] (32 KB)
#define TT_DS41_L1_PF_MRS_ADDR (TT_DS41_L1_PF_X_ADDR + 0x1C000u)      // [96 strips][8][16] F32 (48 KB)
#define TT_DS41_L1_PF_MG_ADDR (TT_DS41_L1_PF_X_ADDR + 0x28000u)       // a pick's [72][16] F32 (4.5 KB)
#define TT_DS41_L1_PF_MH_ADDR (TT_DS41_L1_PF_X_ADDR + 0x2A000u)       // a token's [7][576] BF16 (8 KB)
#define TT_DS41_L1_PF_MTAB_ADDR (TT_DS41_L1_PF_X_ADDR + 0x2C000u)     // the slot table, [384] u16
#define TT_DS41_L1_PF_MPK_ADDR (TT_DS41_L1_PF_X_ADDR + 0x2C400u)      // a token's picks (128 B)
#define TT_DS41_L1_PF_MY_ADDR (TT_DS41_L1_PF_X_ADDR + 0x2D000u)       // [80 strips][8][16] F32 (40 KB)
#define TT_DS41_L1_PF_MOUT_ADDR (TT_DS41_L1_PF_X_ADDR + 0x37000u)     // matvec outputs, 2 x 64 B
static_assert(TT_DS41_L1_PF_MOUT_ADDR + 128u <= TT_DS41_L1_PF_X_ADDR + TT_DS41_PF_X_BYTES);

// n strips (R = 1, x a BF16 row in L1) double-buffered through the staging slots: strip t at addr(t) on channel ch(t); out[t][16].
template<typename Addr>
static void ds41_pf_mv_row(uint32_t n, Addr addr, uint32_t sb, uint32_t wfmt, uint32_t k, uint32_t x, float *out) {
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
    mvmul_setup(wfmt, k / 16u, x, true, true);
    uint32_t ch0, a0;
    for (uint32_t i = 0u; i < 2u && i < n; ++i) {
        addr(i, ch0, a0);
        noc_read_async(g_cfg.dram_coord[ch0], a0, TT_DS41_L1_W_STAGE_ADDR + i * TT_DS41_W_SLOT_STRIDE, sb, i);
    }
    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t slot = i & 1u;
        noc_wait_id(NOC0_BASE, slot);
        uint32_t nc = 0u, na = 0u, nb = 0u;
        if (i + 2u < n) {
            uint32_t ch, a;
            addr(i + 2u, ch, a);
            nc = g_cfg.dram_coord[ch];
            na = a;
            nb = sb;
        }
        const uint32_t stage = TT_DS41_L1_W_STAGE_ADDR + slot * TT_DS41_W_SLOT_STRIDE;
        if (wfmt == TT_Q38_WFMT_BFP4) {
            mvmul_strip_groups<false>(stage, x, k * 2u, TT_DS41_L1_PF_MOUT_ADDR, 64u, k / 16u, wfmt, 1u, nc, na, nb, slot);
        } else {
            mvmul_strip_groups<true>(stage, x, k * 2u, TT_DS41_L1_PF_MOUT_ADDR, 64u, k / 16u, wfmt, 1u, nc, na, nb, slot);
        }
        const float *o = (const float *)TT_DS41_L1_PF_MOUT_ADDR;
        for (uint32_t l = 0u; l < 16u; ++l) {
            out[i * 16u + l] = o[l];
        }
    }
}

// The cold stages' L1 (helpers, in the pass span; stage B's buffers are dead by then).
#define TT_DS41_L1_PF_CXL_ADDR (TT_DS41_L1_PF_X_ADDR + 0x00000u)      // B2: 32 rows, [4][320][8][16] BF16 (320 KB); D2: [4][144][8][16] (144 KB)
#define TT_DS41_L1_PF_CGACC_ADDR (TT_DS41_L1_PF_X_ADDR + 0x50000u)    // B2: [32][72][16] F32 (144 KB)
#define TT_DS41_L1_PF_CYACC_ADDR (TT_DS41_L1_PF_X_ADDR + 0x24000u)    // D2: [32][80][16] F32 (160 KB)
#define TT_DS41_L1_PF_CTMP_ADDR (TT_DS41_L1_PF_X_ADDR + 0x75000u)     // a token row (10 KB) / a pick's h pieces
#define TT_DS41_L1_PF_CHB_ADDR (TT_DS41_L1_PF_X_ADDR + 0x77800u)      // a pick's h, BF16 [576]
#define TT_DS41_L1_PF_CENT_ADDR (TT_DS41_L1_PF_X_ADDR + 0x78000u)     // the cold (token << 3 | pick) entries, grouped by expert (48 KB)
#define TT_DS41_L1_PF_CCNT_ADDR (TT_DS41_L1_PF_X_ADDR + 0x84000u)     // [384] u32: count, then [384] u32: first entry
#define TT_DS41_L1_PF_CTAB_ADDR (TT_DS41_L1_PF_X_ADDR + 0x85000u)     // the layer's offset table row, [384] u32
#define TT_DS41_L1_PF_CPKB_ADDR (TT_DS41_L1_PF_X_ADDR + 0x86000u)     // 32 tokens' picks (4 KB) / a pick's 128 B
#define TT_DS41_L1_PF_YCB_ADDR (TT_DS41_L1_PF_X_ADDR + 0x48000u)      // stage D: a token's cold down outputs, [6][80][16] F32 (30 KB)
static_assert(TT_DS41_L1_PF_CGACC_ADDR + 32u * 72u * 64u <= TT_DS41_L1_PF_CTMP_ADDR);
static_assert(TT_DS41_L1_PF_CYACC_ADDR + 32u * 80u * 64u <= TT_DS41_L1_PF_CTMP_ADDR && TT_DS41_L1_PF_CXL_ADDR + 144u * 1024u <= TT_DS41_L1_PF_CYACC_ADDR);
static_assert(TT_DS41_L1_PF_CPKB_ADDR + 4096u <= TT_DS41_L1_PF_X_ADDR + TT_DS41_PF_X_BYTES);
static_assert(TT_DS41_L1_PF_YCB_ADDR >= TT_DS41_L1_PF_MOUT_ADDR + 128u && TT_DS41_L1_PF_YCB_ADDR + 6u * 5120u <= TT_DS41_L1_PF_CXL_ADDR + 0x50000u);

// Helpers: the chunk's cold (token, pick)s grouped by expert into CENT / CCNT, and the layer's offset table row. Returns the
// number of entries.
static uint32_t ds41_pf_cold_list(const Ds41PfMoe &p) {
    uint32_t *cnt = (uint32_t *)TT_DS41_L1_PF_CCNT_ADDR, *first = cnt + TT_DS41_EXPERTS;
    uint32_t *ent = (uint32_t *)TT_DS41_L1_PF_CENT_ADDR;
    const bool do_hist = (g_cfg.chip_idx == 0u && g_cfg.helper_idx == 0u && p.hist_dram != 0u);
    uint32_t *all_cnt = (uint32_t *)TT_DS41_L1_PF_CTAB_ADDR;
    for (uint32_t e = 0u; e < TT_DS41_EXPERTS; ++e) {
        cnt[e] = 0u;
        if (do_hist) all_cnt[e] = 0u;
    }
    const auto *pkb = (const Ds41MoePicks *)TT_DS41_L1_PF_CPKB_ADDR;
    for (uint32_t pass = 0u; pass < 2u; ++pass) {                        // 0: counts, 1: placement (first[] as cursors)
        if (pass == 1u) {
            if (do_hist) {
                FENCE_L1();
                noc_write_async(g_cfg.dram_coord[0], p.hist_dram + p.layer * TT_DS41_EXPERTS * 4u, TT_DS41_L1_PF_CTAB_ADDR,
                                TT_DS41_EXPERTS * 4u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
            uint32_t acc = 0u;
            for (uint32_t e = 0u; e < TT_DS41_EXPERTS; ++e) {
                first[e] = acc;
                acc += cnt[e];
            }
        }
        for (uint32_t t0 = 0u; t0 < p.n; t0 += 32u) {
            const uint32_t gn = (p.n - t0 < 32u) ? (p.n - t0) : 32u;
            noc_read_async(g_cfg.dram_coord[0], p.pick_dram + t0 * 128u, TT_DS41_L1_PF_CPKB_ADDR, gn * 128u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            for (uint32_t i = 0u; i < gn; ++i) {
                for (uint32_t q = 0u; q < TT_DS41_TOP_K; ++q) {
                    const uint32_t e = pkb[i].ids[q];
                    if (pass == 0u && do_hist) ++all_cnt[e];
                    if (pkb[i].slots[q] & (TT_DS41_SLOT_MISS | TT_DS41_SLOT_WARM)) {
                        if (pass == 0u) {
                            ++cnt[e];
                        } else {
                            ent[first[e]++] = ((t0 + i) << 3) | q;
                        }
                    }
                }
            }
        }
    }
    uint32_t total = 0u;
    for (uint32_t e = 0u; e < TT_DS41_EXPERTS; ++e) {                   // first[] back to the group starts
        first[e] -= cnt[e];
        total += cnt[e];
    }
    noc_read_async(g_cfg.dram_coord[0], p.cold_tab_dram + p.layer * TT_DS41_EXPERTS * 4u, TT_DS41_L1_PF_CTAB_ADDR, TT_DS41_EXPERTS * 4u, ID_SYNC);
    noc_wait_id(NOC0_BASE, ID_SYNC);
    return total;
}

// B2: every cold expert with picks: its 72 w1 / w3 strips decoded from the arena and applied to its (token, pick)s, 32 at a time;
// SwiGLU x the pick's weight into the pick's slot of this chip's h shard. Each (expert, batch of 32 picks) goes to the helper whose
// turn it is (experts ascending, then batches). Every core calls it (one round at the end).
[[gnu::noinline]] static void ds41_pf_cold_gu(const Ds41MoeDesc &m, const Ds41PfMoe &p, uint32_t sh_h) {
    const bool helper = !g_cfg.is_lead;
    const uint32_t c = g_cfg.chip_idx, h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    if (helper) {
        ds41_pf_iq_load_tables(p.iq_tab_dram);
        const uint64_t tl = ds41_hprof_t();
        ds41_pf_cold_list(p);
        ds41_hprof_add(DS41_PH_LIST, tl);
        g_ds41_cold_pbin = DS41_PH_B2_PULL;
        const uint32_t *cnt = (const uint32_t *)TT_DS41_L1_PF_CCNT_ADDR, *first = cnt + TT_DS41_EXPERTS;
        const uint32_t *ent = (const uint32_t *)TT_DS41_L1_PF_CENT_ADDR, *tab = (const uint32_t *)TT_DS41_L1_PF_CTAB_ADDR;
        const uint64_t arena = (uint64_t(p.arena_hi) << 32) | p.arena_lo;
        const uint32_t gu_t = m.pad[0] & 0xFFu;
        const bool bfp4 = (gu_t == TT_DS41_COLD_BFP4);
        const uint32_t r13 = bfp4 ? 0u : ((TT_DS41_DIM / 256u) * ds41_iq_block_bytes(gu_t));
        constexpr uint32_t K = TT_DS41_DIM, KT = K / 16u, kSbGu = (K * 9u + 63u) & ~63u;
        const uint32_t wfmt = bfp4 ? TT_Q38_WFMT_BFP4 : TT_Q38_WFMT_BF16;
        uint16_t *xl = (uint16_t *)TT_DS41_L1_PF_CXL_ADDR;
        const uint16_t *tmp = (const uint16_t *)TT_DS41_L1_PF_CTMP_ADDR;
        float *gacc = (float *)TT_DS41_L1_PF_CGACC_ADDR;
        uint16_t *hb = (uint16_t *)TT_DS41_L1_PF_CHB_ADDR;
        const auto *pk1 = (const Ds41MoePicks *)TT_DS41_L1_PF_CPKB_ADDR;
        uint32_t turn = 0u;
        for (uint32_t e = 0u; e < TT_DS41_EXPERTS; ++e) {
            if (cnt[e] == 0u) continue;
            const uint64_t base = arena + uint64_t(tab[e]) * 64u;
            // D5-v2 Phase 2: split each (cold expert, 32-pick batch) into 3 strip-group sub-tasks (sg = 0..2: 12 gate + 12 up
            // strips = 192 dims = 384 B, 64-byte aligned) so all 112 helpers stay balanced (cuts ~45% skew).
            for (uint32_t j0 = 0u; j0 < cnt[e]; j0 += 32u) {
                for (uint32_t sg = 0u; sg < 3u; ++sg) {
                    if ((turn++ % nh) != h) continue;
                    ds41_pf_mark(0xD8000u | e);
                    ds41_hprof_count(DS41_PH_B2_TASKS);
                    uint64_t tp = ds41_hprof_t();
                    const uint32_t np = (cnt[e] - j0 < 32u) ? (cnt[e] - j0) : 32u;
                    for (uint32_t i = 0u; i < ((np + 7u) / 8u) * KT * 64u; ++i) {
                        ((uint32_t *)xl)[i] = 0u;
                    }
                    for (uint32_t j = 0u; j < np; ++j) {                 // the token rows into [4][320][8][16]
                        const uint32_t t = ent[first[e] + j0 + j] >> 3;
                        noc_read_async(g_cfg.dram_coord[t & 7u], p.xr_dram + (t >> 3) * (K * 2u), TT_DS41_L1_PF_CTMP_ADDR, K * 2u, ID_SYNC);
                        noc_wait_id(NOC0_BASE, ID_SYNC);
                        for (uint32_t kt = 0u; kt < KT; ++kt) {
                            const uint32_t *src = (const uint32_t *)(tmp + kt * 16u);
                            uint32_t *dst = (uint32_t *)(xl + (((j >> 3) * KT + kt) * 8u + (j & 7u)) * 16u);
                            for (uint32_t w = 0u; w < 8u; ++w) dst[w] = src[w];
                        }
                    }
                    FENCE_L1();
                    ds41_hprof_add(DS41_PH_B2_XLOAD, tp);
                    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
                    mvmul_setup(wfmt, KT, TT_DS41_L1_PF_CXL_ADDR, true, false);
                    const uint32_t s0 = sg * 12u;
                    for (uint32_t ls = 0u; ls < 12u; ++ls) {
                        for (uint32_t u = 0u; u < 2u; ++u) {             // u=0: gate strip s0+ls; u=1: up strip s0+ls
                            if (bfp4) {
                                const uint64_t tp_p = ds41_hprof_t();
                                noc_read_pcie_async(base + uint64_t(u * 36u + s0 + ls) * kSbGu, TT_DS41_L1_W_STAGE_ADDR, kSbGu, ID_SYNC);
                                noc_wait_id(NOC0_BASE, ID_SYNC);
                                ds41_hprof_add(DS41_PH_B2_PULL, tp_p);
                                const uint64_t tf = ds41_hprof_t();
                                mvmul_strip_groups<false>(TT_DS41_L1_W_STAGE_ADDR, TT_DS41_L1_PF_CXL_ADDR, KT * 256u, TT_DS41_L1_GEN_SCRATCH_ADDR,
                                                          512u, KT, TT_Q38_WFMT_BFP4, np, 0u, 0u, 0u, 0u);
                                const float *o = (const float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
                                for (uint32_t j = 0u; j < np; ++j) {
                                    for (uint32_t l = 0u; l < 16u; ++l) gacc[(j * 24u + u * 12u + ls) * 16u + l] = o[j * 16u + l];
                                }
                                ds41_hprof_add(DS41_PH_B2_FPU, tf);
                            } else {
                                const uint64_t src = base + (u ? uint64_t(TT_DS41_INTER_CHIP) * r13 : 0ull) + uint64_t(s0 + ls) * 16u * r13;
                                ds41_pf_iq_strip(src, gu_t, K, TT_DS41_L1_W_STAGE_ADDR);
                                const uint64_t tf = ds41_hprof_t();
                                mvmul_strip_groups<true>(TT_DS41_L1_W_STAGE_ADDR, TT_DS41_L1_PF_CXL_ADDR, KT * 256u, TT_DS41_L1_GEN_SCRATCH_ADDR,
                                                         512u, KT, TT_Q38_WFMT_BF16, np, 0u, 0u, 0u, 0u);
                                const float *o = (const float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
                                for (uint32_t j = 0u; j < np; ++j) {
                                    for (uint32_t l = 0u; l < 16u; ++l) gacc[(j * 24u + u * 12u + ls) * 16u + l] = o[j * 16u + l];
                                }
                                ds41_hprof_add(DS41_PH_B2_FPU, tf);
                            }
                        }
                    }
                    tp = ds41_hprof_t();
                    for (uint32_t j = 0u; j < np; ++j) {                 // SwiGLU x weight -> this sg's 192-dim (384 B) slice of h
                        const uint32_t en = ent[first[e] + j0 + j], t = en >> 3, q = en & 7u;
                        noc_read_async(g_cfg.dram_coord[0], p.pick_dram + t * 128u, TT_DS41_L1_PF_CPKB_ADDR, 128u, ID_SYNC);
                        noc_wait_id(NOC0_BASE, ID_SYNC);
                        const float wt = pk1->wts[q];
                        for (uint32_t i = 0u; i < 192u; ++i) {
                            const float g = gacc[(j * 24u + (i >> 4)) * 16u + (i & 15u)];
                            const float u = gacc[(j * 24u + 12u + (i >> 4)) * 16u + (i & 15u)];
                            hb[i] = q38_f32_to_bf16(ds41_swiglu(g, u, m.lim) * wt);
                        }
                        FENCE_L1();
                        noc_write_async(g_cfg.dram_coord[t & 7u],
                                        p.h_ag_dram + c * sh_h + (t >> 3) * 8192u + q * (TT_DS41_INTER_CHIP * 2u) + sg * 384u,
                                        TT_DS41_L1_PF_CHB_ADDR, 384u, ID_SYNC);
                        noc_wait_id(NOC0_BASE, ID_SYNC);
                    }
                    ds41_hprof_add(DS41_PH_B2_TAIL, tp);
                }
            }
        }
    }
    ds41_pf_round(helper, nh);
}

// D2: every cold expert with picks: its 80 w2 strips decoded and applied to its (token, pick)s' gathered h (2,304 values) -> yc.
// Uses B2's lists (CENT / CCNT / CTAB stay in L1 across the gather). Every core calls it (one round at the end).
[[gnu::noinline]] static void ds41_pf_cold_dn(const Ds41MoeDesc &m, const Ds41PfMoe &p, uint32_t sh_h) {
    const bool helper = !g_cfg.is_lead;
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    if (helper) {
        const uint32_t *cnt = (const uint32_t *)TT_DS41_L1_PF_CCNT_ADDR, *first = cnt + TT_DS41_EXPERTS;
        const uint32_t *ent = (const uint32_t *)TT_DS41_L1_PF_CENT_ADDR, *tab = (const uint32_t *)TT_DS41_L1_PF_CTAB_ADDR;
        const uint64_t arena = (uint64_t(p.arena_hi) << 32) | p.arena_lo;
        const uint32_t gu_t = m.pad[0] & 0xFFu, dn_t = (m.pad[0] >> 8) & 0xFFu;
        const bool gu_bfp4 = (gu_t == TT_DS41_COLD_BFP4), dn_bfp4 = (dn_t == TT_DS41_COLD_BFP4);
        const uint32_t r13 = gu_bfp4 ? 0u : ((TT_DS41_DIM / 256u) * ds41_iq_block_bytes(gu_t));
        const uint32_t r2 = dn_bfp4 ? 0u : ((TT_DS41_MOE_INTER / 256u) * ds41_iq_block_bytes(dn_t));
        constexpr uint32_t K = TT_DS41_MOE_INTER, KT = K / 16u, IC = TT_DS41_INTER_CHIP;
        constexpr uint32_t kSbGu = (TT_DS41_DIM * 9u + 63u) & ~63u, kSbDn = (K * 9u + 63u) & ~63u;
        const uint64_t gu_bytes = gu_bfp4 ? (72ull * kSbGu) : (2ull * uint64_t(IC) * r13);
        const uint32_t wfmt = dn_bfp4 ? TT_Q38_WFMT_BFP4 : TT_Q38_WFMT_BF16;
        uint16_t *xl = (uint16_t *)TT_DS41_L1_PF_CXL_ADDR;
        const uint16_t *tmp = (const uint16_t *)TT_DS41_L1_PF_CTMP_ADDR;
        float *yacc = (float *)TT_DS41_L1_PF_CYACC_ADDR;
        uint32_t turn = 0u;
        g_ds41_cold_pbin = DS41_PH_D2_PULL;
        for (uint32_t e = 0u; e < TT_DS41_EXPERTS; ++e) {
            if (cnt[e] == 0u) continue;
            const uint64_t base = arena + uint64_t(tab[e]) * 64u + gu_bytes;
            // D5-v2 Phase 2: 4 sub-tasks per (expert, 32-pick batch) of 20 down strips (320 floats = 1,280 B, 64-byte aligned)
            for (uint32_t j0 = 0u; j0 < cnt[e]; j0 += 32u) {
                for (uint32_t sg = 0u; sg < 4u; ++sg) {
                    if ((turn++ % nh) != h) continue;
                    ds41_pf_mark(0xE8000u | e);
                    ds41_hprof_count(DS41_PH_D2_TASKS);
                    uint64_t tp = ds41_hprof_t();
                    const uint32_t np = (cnt[e] - j0 < 32u) ? (cnt[e] - j0) : 32u;
                    for (uint32_t i = 0u; i < ((np + 7u) / 8u) * KT * 64u; ++i) {
                        ((uint32_t *)xl)[i] = 0u;
                    }
                    for (uint32_t j = 0u; j < np; ++j) {                 // the pick's h from the 4 chips' shards into [4][144][8][16]
                        const uint32_t en = ent[first[e] + j0 + j], t = en >> 3, q = en & 7u;
                        for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
                            noc_read_async(g_cfg.dram_coord[t & 7u], p.h_ag_dram + cc * sh_h + (t >> 3) * 8192u + q * (IC * 2u),
                                           TT_DS41_L1_PF_CTMP_ADDR + cc * (IC * 2u), IC * 2u, ID_SYNC);
                        }
                        noc_wait_id(NOC0_BASE, ID_SYNC);
                        for (uint32_t kt = 0u; kt < KT; ++kt) {
                            const uint32_t *src = (const uint32_t *)(tmp + kt * 16u);
                            uint32_t *dst = (uint32_t *)(xl + (((j >> 3) * KT + kt) * 8u + (j & 7u)) * 16u);
                            for (uint32_t w = 0u; w < 8u; ++w) dst[w] = src[w];
                        }
                    }
                    FENCE_L1();
                    ds41_hprof_add(DS41_PH_D2_XLOAD, tp);
                    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
                    mvmul_setup(wfmt, KT, TT_DS41_L1_PF_CXL_ADDR, true, false);
                    const uint32_t s0 = sg * 20u;
                    for (uint32_t ls = 0u; ls < 20u; ++ls) {
                        if (dn_bfp4) {
                            const uint64_t tp_p = ds41_hprof_t();
                            noc_read_pcie_async(base + uint64_t(s0 + ls) * kSbDn, TT_DS41_L1_W_STAGE_ADDR, kSbDn, ID_SYNC);
                            noc_wait_id(NOC0_BASE, ID_SYNC);
                            ds41_hprof_add(DS41_PH_D2_PULL, tp_p);
                            const uint64_t tf = ds41_hprof_t();
                            mvmul_strip_groups<false>(TT_DS41_L1_W_STAGE_ADDR, TT_DS41_L1_PF_CXL_ADDR, KT * 256u, TT_DS41_L1_GEN_SCRATCH_ADDR,
                                                      512u, KT, TT_Q38_WFMT_BFP4, np, 0u, 0u, 0u, 0u);
                            const float *o = (const float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
                            for (uint32_t j = 0u; j < np; ++j) {
                                for (uint32_t l = 0u; l < 16u; ++l) yacc[(j * 20u + ls) * 16u + l] = o[j * 16u + l];
                            }
                            ds41_hprof_add(DS41_PH_D2_FPU, tf);
                        } else {
                            ds41_pf_iq_strip(base + uint64_t(s0 + ls) * 16u * r2, dn_t, K, TT_DS41_L1_W_STAGE_ADDR);
                            const uint64_t tf = ds41_hprof_t();
                            mvmul_strip_groups<true>(TT_DS41_L1_W_STAGE_ADDR, TT_DS41_L1_PF_CXL_ADDR, KT * 256u, TT_DS41_L1_GEN_SCRATCH_ADDR,
                                                     512u, KT, TT_Q38_WFMT_BF16, np, 0u, 0u, 0u, 0u);
                            const float *o = (const float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
                            for (uint32_t j = 0u; j < np; ++j) {
                                for (uint32_t l = 0u; l < 16u; ++l) yacc[(j * 20u + ls) * 16u + l] = o[j * 16u + l];
                            }
                            ds41_hprof_add(DS41_PH_D2_FPU, tf);
                        }
                    }
                    tp = ds41_hprof_t();
                    FENCE_L1();
                    for (uint32_t j = 0u; j < np; ++j) {
                        const uint32_t en = ent[first[e] + j0 + j], t = en >> 3, q = en & 7u;
                        noc_write_async(g_cfg.dram_coord[t & 7u], p.yc_dram + ((t >> 3) * 6u + q) * 5120u + sg * 1280u,
                                        TT_DS41_L1_PF_CYACC_ADDR + j * 1280u, 1280u, ID_SYNC);
                        if ((j & 15u) == 15u) noc_wait_id(NOC0_BASE, ID_SYNC);
                    }
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                    ds41_hprof_add(DS41_PH_D2_TAIL, tp);
                }
            }
        }
    }
    ds41_pf_round(helper, nh);
}

[[maybe_unused, gnu::noinline]] static void ds41_pf_moe(const Ds41MoeDesc &m, const float *bias, const Ds41PfMoe &p) {
    const bool helper = !g_cfg.is_lead;
    const uint32_t c = g_cfg.chip_idx, h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const uint32_t m_pad = (p.n + TT_DS41_PF_PASS - 1u) & ~(TT_DS41_PF_PASS - 1u);
    const uint32_t sh_h = ((p.n + 7u) / 8u) * 8192u, sh_y = 10u * m_pad * 64u;
    constexpr uint32_t kRtr = TT_DS41_EXPERTS / 16u, kShGu = TT_DS41_MOE_GU_STRIPS, kDn = TT_DS41_MOE_DN_STRIPS;   // 24, 72, 80
    const bool cold = (p.arena_lo | p.arena_hi) != 0u;
    // A: the router and the shared expert's w1 / w3 over the chunk
    ds41_pf_mm(Ds41PfMm{m.rtr_dram, TT_DS41_DIM, kRtr, TT_Q38_WFMT_BF16, m.rtr_sb, p.xn_dram, p.n, p.r_dram, 0u});
    ds41_pf_mm(Ds41PfMm{m.shgu_dram, TT_DS41_DIM, kShGu, TT_Q38_WFMT_BFP8, m.shgu_sb, p.xn_dram, p.n, p.r_dram, kRtr});
    ds41_prof(DS41_PP_MOE_A);
    ds41_pf_mark(0xD0000u);
    // B: per token: routing, the resident picks' w1 / w3, SwiGLU -> this chip's h shard
    if (helper) {
        noc_read_async(g_cfg.dram_coord[0], m.slot_dram, TT_DS41_L1_PF_MTAB_ADDR, TT_DS41_EXPERTS * 2u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        const uint16_t *tab = (const uint16_t *)TT_DS41_L1_PF_MTAB_ADDR;
        const uint16_t *xb = (const uint16_t *)TT_DS41_L1_PF_MXB_ADDR;
        uint16_t *row = (uint16_t *)TT_DS41_L1_PF_MROW_ADDR;
        const float *rs = (const float *)TT_DS41_L1_PF_MRS_ADDR;
        float *g = (float *)TT_DS41_L1_PF_MG_ADDR;
        uint16_t *hb = (uint16_t *)TT_DS41_L1_PF_MH_ADDR;
        auto &pk = *(Ds41MoePicks *)TT_DS41_L1_PF_MPK_ADDR;
        for (uint32_t g8 = h; g8 * 8u < p.n; g8 += nh) {
            const uint32_t t0 = g8 * 8u, gn = (p.n - t0 < 8u) ? (p.n - t0) : 8u;
            const uint32_t pp = t0 / TT_DS41_PF_PASS, gg = (t0 % TT_DS41_PF_PASS) >> 3;
            noc_read_async(g_cfg.dram_coord[pp & 7u], p.xn_dram + (pp >> 3) * TT_DS41_DIM * 64u + gg * (TT_DS41_DIM / 16u) * 256u,
                           TT_DS41_L1_PF_MXB_ADDR, (TT_DS41_DIM / 16u) * 256u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            for (uint32_t s = 0u; s < kRtr + kShGu; ++s) {
                if ((s & 31u) == 31u) {
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                }
                noc_read_async(g_cfg.dram_coord[s & 7u], p.r_dram + (s >> 3) * m_pad * 64u + t0 * 64u, TT_DS41_L1_PF_MRS_ADDR + s * 512u,
                               gn * 64u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            for (uint32_t i = 0u; i < gn; ++i) {
                const uint32_t t = t0 + i;
                for (uint32_t kt = 0u; kt < TT_DS41_DIM / 16u; ++kt) {
                    for (uint32_t e = 0u; e < 16u; ++e) {
                        row[kt * 16u + e] = xb[(kt * 8u + i) * 16u + e];
                    }
                }
                if (cold) {
                    noc_write_async(g_cfg.dram_coord[t & 7u], p.xr_dram + (t >> 3) * (TT_DS41_DIM * 2u), TT_DS41_L1_PF_MROW_ADDR, TT_DS41_DIM * 2u, ID_SYNC);
                }
                float *logits = (float *)TT_DS41_L1_PF_MLOG_ADDR;
                for (uint32_t s = 0u; s < kRtr; ++s) {
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        logits[s * 16u + l] = rs[(s * 8u + i) * 16u + l];
                    }
                }
                ds41_route(logits, bias, pk.ids, pk.wts);
                pk.n_miss = 0u;
                for (uint32_t j = 0u; j < TT_DS41_TOP_K; ++j) {
                    pk.slots[j] = tab[pk.ids[j]];
                    pk.n_miss += (pk.slots[j] & (TT_DS41_SLOT_MISS | TT_DS41_SLOT_WARM)) ? 1u : 0u;
                }
                for (uint32_t j = 0u; j < 13u; ++j) {
                    pk.pad[j] = 0u;
                }
                noc_write_async(g_cfg.dram_coord[0], p.pick_dram + t * 128u, TT_DS41_L1_PF_MPK_ADDR, 128u, ID_SYNC);
                for (uint32_t q = 0u; q < TT_DS41_MOE_GROUPS; ++q) {
                    const bool shared = q == TT_DS41_TOP_K;
                    const bool miss = !shared && (pk.slots[q] & (TT_DS41_SLOT_MISS | TT_DS41_SLOT_WARM));
                    if (!shared && !miss) {
                        const uint32_t slot = pk.slots[q];
                        ds41_pf_mv_row(kShGu, [&](uint32_t ti, uint32_t &ch, uint32_t &a) {
                                           ch = ti & 7u;
                                           a = m.gu_dram + (slot * 9u + (ti >> 3)) * m.gu_sb;
                                       }, m.gu_sb, TT_Q38_WFMT_BFP4, TT_DS41_DIM, TT_DS41_L1_PF_MROW_ADDR, g);
                    } else if (shared) {
                        for (uint32_t s = 0u; s < kShGu; ++s) {
                            for (uint32_t l = 0u; l < 16u; ++l) {
                                g[s * 16u + l] = rs[((kRtr + s) * 8u + i) * 16u + l];
                            }
                        }
                    }
                    for (uint32_t e = 0u; e < TT_DS41_INTER_CHIP; ++e) {
                        float v = 0.0f;
                        if (!miss) {
                            v = ds41_swiglu(g[e], g[TT_DS41_INTER_CHIP + e], shared ? m.lim_sh : m.lim);
                            if (!shared) {
                                v = v * pk.wts[q];
                            }
                        }
                        hb[q * TT_DS41_INTER_CHIP + e] = q38_f32_to_bf16(v);
                    }
                }
                noc_write_async(g_cfg.dram_coord[t & 7u], p.h_ag_dram + c * sh_h + (t >> 3) * 8192u, TT_DS41_L1_PF_MH_ADDR, 8192u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
        }
    }
    ds41_pf_round(helper, nh);
    ds41_prof(DS41_PP_MOE_B);
    // B2 (cold experts): w1 / w3 of each cold expert the chunk picks, decoded from the arena once and applied to its (token, pick)s
    if (cold) {
        if (p.cold_stream != 0u) {
            ++g_round;
            if (g_cfg.core_idx == 0u) {
                volatile uint32_t *rdy = (volatile uint32_t *)TT_DS41_L1_PF_COLD_RDY_ADDR;
                for (;;) {
                    const uint32_t v = *rdy;
                    if ((v & 0xFFFFFF00u) == p.cold_tag_base && (v & 0xFFu) >= p.layer) {
                        break;
                    }
                }
                round_release(g_round);
            } else {
                wait_round(g_round);
            }
        }
        ds41_pf_cold_gu(m, p, sh_h);
        ds41_pf_mark(0xD4000u | (p.layer << 4));
    }
    ds41_prof(DS41_PP_MOE_B2);
    // C: the h shards gathered
    ++g_round;
    if (g_cfg.core_idx == 0u) {
        ds41_pf_ag8(p.h_ag_dram, sh_h);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
    ds41_prof(DS41_PP_MOE_C);
    ds41_pf_mark(0xE0000u);
    // D2 (cold experts): w2 of each cold expert on its (token, pick)s' gathered h -> yc
    if (cold) {
        ds41_pf_cold_dn(m, p, sh_h);
        if (p.cold_stream != 0u && g_cfg.core_idx == 0u) {
            FENCE_L1();
            *(volatile uint32_t *)TT_DS41_L1_PF_COLD_DONE_ADDR = p.cold_tag_base | p.layer;
        }
    }
    ds41_prof(DS41_PP_MOE_D2);
    // D: per token, down: strip s = sum over the resident picks (ascending id), then the shared expert, then the cold picks
    if (helper) {
        uint16_t *x = (uint16_t *)TT_DS41_L1_PF_MROW_ADDR;                 // [7][2304] BF16
        float *yb = (float *)TT_DS41_L1_PF_MY_ADDR;                        // [80][8][16]
        auto &pk = *(Ds41MoePicks *)TT_DS41_L1_PF_MPK_ADDR;
        for (uint32_t g8 = h; g8 * 8u < p.n; g8 += nh) {
            const uint32_t t0 = g8 * 8u, gn = (p.n - t0 < 8u) ? (p.n - t0) : 8u;
            for (uint32_t i = 0u; i < gn; ++i) {
                const uint32_t t = t0 + i;
                noc_read_async(g_cfg.dram_coord[0], p.pick_dram + t * 128u, TT_DS41_L1_PF_MPK_ADDR, 128u, ID_SYNC);
                for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {           // chip cc's [7][576] -> x[q][cc * 576 ..]
                    noc_read_async(g_cfg.dram_coord[t & 7u], p.h_ag_dram + cc * sh_h + (t >> 3) * 8192u, TT_DS41_L1_PF_MH_ADDR, 8192u, ID_SYNC);
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                    const uint16_t *src = (const uint16_t *)TT_DS41_L1_PF_MH_ADDR;
                    for (uint32_t q = 0u; q < TT_DS41_MOE_GROUPS; ++q) {
                        for (uint32_t e = 0u; e < TT_DS41_INTER_CHIP; ++e) {
                            x[q * TT_DS41_MOE_INTER + cc * TT_DS41_INTER_CHIP + e] = src[q * TT_DS41_INTER_CHIP + e];
                        }
                    }
                }
                uint32_t cur_fmt = 0xFFFFFFFFu, cur_x = 0xFFFFFFFFu;
                const float *o = (const float *)TT_DS41_L1_PF_MOUT_ADDR;
                const float *ycb = (const float *)TT_DS41_L1_PF_YCB_ADDR;      // [6][80][16]: the cold picks' down outputs
                if (cold && pk.n_miss != 0u) {
                    for (uint32_t q = 0u; q < TT_DS41_TOP_K; ++q) {
                        if (pk.slots[q] & (TT_DS41_SLOT_MISS | TT_DS41_SLOT_WARM)) {
                            noc_read_async(g_cfg.dram_coord[t & 7u], p.yc_dram + ((t >> 3) * 6u + q) * 5120u, TT_DS41_L1_PF_YCB_ADDR + q * 5120u, 5120u,
                                           ID_SYNC);
                        }
                    }
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                }
                for (uint32_t s = 0u; s < kDn; ++s) {
                    float acc[16];
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        acc[l] = 0.0f;
                    }
                    for (uint32_t q = 0u; q < TT_DS41_MOE_GROUPS; ++q) {
                        const bool shared = q == TT_DS41_TOP_K;
                        if (!shared && (pk.slots[q] & (TT_DS41_SLOT_MISS | TT_DS41_SLOT_WARM))) {
                            continue;
                        }
                        const uint32_t xa = TT_DS41_L1_PF_MROW_ADDR + q * TT_DS41_MOE_INTER * 2u;
                        if (shared) {
                            ds41_mv_one(s & 7u, m.shdn_dram + (s >> 3) * m.shdn_sb, m.shdn_sb, TT_Q38_WFMT_BFP8, TT_DS41_MOE_INTER, xa,
                                        TT_DS41_L1_PF_MOUT_ADDR, cur_fmt, cur_x);
                        } else {
                            ds41_mv_one(s & 7u, m.dn_dram + (pk.slots[q] * 10u + (s >> 3)) * m.dn_sb, m.dn_sb, TT_Q38_WFMT_BFP4,
                                        TT_DS41_MOE_INTER, xa, TT_DS41_L1_PF_MOUT_ADDR, cur_fmt, cur_x);
                        }
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            acc[l] = acc[l] + o[l];
                        }
                    }
                    if (cold && pk.n_miss != 0u) {
                        for (uint32_t q = 0u; q < TT_DS41_TOP_K; ++q) {
                            if (pk.slots[q] & (TT_DS41_SLOT_MISS | TT_DS41_SLOT_WARM)) {
                                for (uint32_t l = 0u; l < 16u; ++l) {
                                    acc[l] = acc[l] + ycb[(q * kDn + s) * 16u + l];
                                }
                            }
                        }
                    }
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        yb[(s * 8u + i) * 16u + l] = acc[l];
                    }
                }
            }
            for (uint32_t s = 0u; s < kDn; ++s) {
                if ((s & 31u) == 31u) {
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                }
                noc_write_async(g_cfg.dram_coord[s & 7u], p.y_ag_dram + c * sh_y + (s >> 3) * m_pad * 64u + t0 * 64u,
                                TT_DS41_L1_PF_MY_ADDR + s * 512u, gn * 64u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
    }
    ds41_pf_round(helper, nh);
    ds41_prof(DS41_PP_MOE_D);
    // E: y gathered
    ++g_round;
    if (g_cfg.core_idx == 0u) {
        ds41_pf_ag8(p.y_ag_dram, sh_y);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
    ds41_prof(DS41_PP_MOE_E);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The Engram over a chunk (D3-5b-6), decode's arithmetic per token (ds41_engram): wkv (the chip's 400 strips, K 6,144) as
// ds41_pf_mm on the chunk's Engram rows, gathered (key [4][5120] then value [5120], global row r = chip r / 6,400's row r % 6,400);
// then in blocks of 112 tokens the owners' partials (ds41_engram_owner_partials) to each token's reducer, its gates
// (ds41_engram_gates), the owners' add into the state H (owner-major, as ds41_pf_mhc_pre's).
struct Ds41PfEngram {
    uint32_t n;
    uint32_t x_dram;                   // the layer's Engram rows, ds41_pf_mm layout, K 6,144 (channel 0)
    uint32_t ag_dram;                  // wkv's outputs gathered: every channel [chip][50 slots][m_pad][16] F32
    uint32_t gate_dram;                // [n][4] F32 (channel 0)
    uint32_t h_dram;                   // the mHC state (ds41_pf_mhc_pre's H)
};
#define TT_DS41_L1_PF_KVS_ADDR (TT_DS41_L1_PF_X_ADDR + 0x39000u)      // owner: [20 strips][112 tokens][16] F32 (140 KB)
#define TT_DS41_L1_PF_GATE_ADDR (TT_DS41_L1_PF_X_ADDR + 0x5C000u)     // owner: the block's gates, 16 B a token
static_assert(TT_DS41_L1_PF_KVS_ADDR >= TT_DS41_L1_PF_PSRC_ADDR + 256u);
static_assert(TT_DS41_L1_PF_GATE_ADDR + TT_DS41_PF_MHC_BLOCK * 16u <= TT_DS41_L1_PF_X_ADDR + TT_DS41_PF_X_BYTES);

[[maybe_unused, gnu::noinline]] static void ds41_pf_engram(const Ds41TailDesc &t, const Ds41PfEngram &e) {
    const bool owner = ds41_mhc_is_owner();
    const uint32_t c = g_cfg.chip_idx, o = g_cfg.helper_idx;
    const uint32_t m_pad = (e.n + TT_DS41_PF_PASS - 1u) & ~(TT_DS41_PF_PASS - 1u), sh = 50u * m_pad * 64u;
    constexpr uint32_t kEs = TT_DS41_ENG_STRIPS;                         // 400
    if (owner) {
        for (uint32_t j = 0u; j < TT_DS41_HC; ++j) {
            noc_read_async(g_cfg.dram_coord[0], t.qk_dram + (j * TT_DS41_DIM + o * TT_DS41_MHC_DIMS) * 4u, TT_DS41_L1_ENG_QK_ADDR + j * 256u,
                           256u, ID_PREFETCH);
        }
    }
    ds41_pf_mm(Ds41PfMm{t.wkv_dram, TT_DS41_ENGRAM_IN, kEs, TT_Q38_WFMT_BFP8, t.wkv_sb, e.x_dram, e.n, e.ag_dram + c * sh, 0u});
    ++g_round;
    if (g_cfg.core_idx == 0u) {
        ds41_pf_ag8(e.ag_dram, sh);
        round_release(g_round);
    } else {
        wait_round(g_round);
    }
    if (owner) {
        noc_wait_id(NOC0_BASE, ID_PREFETCH);
    }
    const uint32_t h_base = e.h_dram + (o >> 3) * e.n * 1024u;
    const float *kvs = (const float *)TT_DS41_L1_PF_KVS_ADDR;
    for (uint32_t b0 = 0u; b0 < e.n; b0 += TT_DS41_PF_MHC_BLOCK) {
        const uint32_t nb = (e.n - b0 < TT_DS41_PF_MHC_BLOCK) ? (e.n - b0) : TT_DS41_PF_MHC_BLOCK;
        // A: the owners' partials to the reducers
        if (owner) {
            noc_read_async(g_cfg.dram_coord[o & 7u], h_base + b0 * 1024u, TT_DS41_L1_PF_H_ADDR, nb * 1024u, ID_SYNC);
            for (uint32_t v = 0u; v < 5u; ++v) {                         // key copies 0..3, then value
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t g = (v < 4u ? v * (TT_DS41_DIM / 16u) : 4u * (TT_DS41_DIM / 16u)) + 4u * o + q;
                    const uint32_t cc = g / kEs, s = g % kEs;
                    noc_read_async(g_cfg.dram_coord[s & 7u], e.ag_dram + cc * sh + (s >> 3) * m_pad * 64u + b0 * 64u,
                                   TT_DS41_L1_PF_KVS_ADDR + (v * 4u + q) * (TT_DS41_PF_MHC_BLOCK * 64u), nb * 64u, ID_SYNC);
                }
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            for (uint32_t i = 0u; i < nb; ++i) {
                float *key = (float *)TT_DS41_L1_PF_EKEY_ADDR;
                for (uint32_t j = 0u; j < TT_DS41_HC; ++j) {
                    for (uint32_t d = 0u; d < TT_DS41_MHC_DIMS; ++d) {
                        key[j * TT_DS41_MHC_DIMS + d] = kvs[((j * 4u + (d >> 4)) * TT_DS41_PF_MHC_BLOCK + i) * 16u + (d & 15u)];
                    }
                }
                const uint32_t part = TT_DS41_L1_PF_MYPART_ADDR + i * 128u;
                ds41_engram_owner_partials((const float *)(TT_DS41_L1_PF_H_ADDR + i * 1024u), key, (const float *)TT_DS41_L1_ENG_QK_ADDR,
                                           (float *)part);
                noc_write_async(g_cfg.helper_coords[i], TT_DS41_L1_PF_PARTS_ADDR + o * 128u, part, 128u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        ds41_pf_round(owner, TT_DS41_MHC_OWNERS);
        // B: reducer i: token b0 + i's gates
        const bool reducer = !g_cfg.is_lead && o < nb;
        if (reducer) {
            float *gt = (float *)TT_DS41_L1_PF_PSRC_ADDR;
            ds41_engram_gates((const float *)TT_DS41_L1_PF_PARTS_ADDR, TT_DS41_MHC_OWNERS, t.eps, gt);
            noc_write_async(g_cfg.dram_coord[0], e.gate_dram + (b0 + o) * 16u, TT_DS41_L1_PF_PSRC_ADDR, 16u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        ds41_pf_round(!g_cfg.is_lead, g_cfg.num_helpers);
        // C: the owners add gate x value into the state
        if (owner) {
            noc_read_async(g_cfg.dram_coord[0], e.gate_dram + b0 * 16u, TT_DS41_L1_PF_GATE_ADDR, nb * 16u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            for (uint32_t i = 0u; i < nb; ++i) {
                float *val = (float *)TT_DS41_L1_PF_EVAL_ADDR;
                for (uint32_t d = 0u; d < TT_DS41_MHC_DIMS; ++d) {
                    val[d] = kvs[((16u + (d >> 4)) * TT_DS41_PF_MHC_BLOCK + i) * 16u + (d & 15u)];
                }
                ds41_engram_owner_add((float *)(TT_DS41_L1_PF_H_ADDR + i * 1024u), val, (const float *)(TT_DS41_L1_PF_GATE_ADDR + i * 16u));
            }
            noc_write_async(g_cfg.dram_coord[o & 7u], h_base + b0 * 1024u, TT_DS41_L1_PF_H_ADDR, nb * 1024u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        ds41_pf_round(owner, TT_DS41_MHC_OWNERS);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// TT_DS41_OP_FORWARD_PF (D3-5b-6): a chunk of the prompt through the 40 layers, layer by layer: the states from the embeddings
// (copy 0 as the first pre-mix, as decode), then per layer the Engram (layers 1 and 14), mHC pre, attention (KV step, core, out),
// mHC post, mHC pre, MoE, mHC post; the caches the decode image reads are written on the way. arg0 = decode's global descriptor
// (Ds41GlobalDesc + Ds41LayerDesc[]), arg1 = the Ds41PfFwd (channel 0). No head: the decode image runs the prompt's last position.
struct Ds41PfFwd {
    uint32_t p0, n;
    uint32_t embed_dram;                       // [n][5120] F32 (channel 0)
    uint32_t engram_x_dram[2];                 // each Engram layer's rows, ds41_pf_mm layout, K 6,144 (channel 0)
    uint32_t eng_ag_dram, gate_dram;
    uint32_t h_dram, pre_dram, par_dram, xn_dram;
    uint32_t att_ag_dram, xq_dram, lat_dram, ixw_dram, qy_dram, woa_x_dram, oa_ag_dram, wob_x_dram, att_y_dram;
    uint32_t r_dram, h_ag_dram, moe_y_dram, pick_dram;
    uint32_t dump_dram;                        // != 0: token dump_t's state after each layer, [layer][4][5120] F32 (channel 0)
    uint32_t dump_t;
    uint32_t arena_lo, arena_hi, cold_tab_dram, iq_tab_dram, xr_dram, yc_dram;   // the cold experts (D3-5b-5; arena 0: none)
    uint32_t sel_dram;                         // the index sources' selections (ds41_pf_attn_sel), 4 x ds41_pf_sel_shard(n) a channel
    uint32_t rope_plain_dram, rope_yarn_dram;  // Phase 2B: chunk-relative RoPE (plain[pos - p0], yarn[pos + 1 - p0]; 0: use global table)
    uint32_t arena_slot_lo, arena_slot_hi;     // Phase 2B: != 0: 2-slot ping-pong stride per chip (layer l reads slot l & 1)
    uint32_t cold_tag_base;                    // Phase 2B: (cmd.seq & 0xFFFFFF) << 8 for PF_COLD_RDY / PF_COLD_DONE
    uint32_t tap_dram, tap_t0, tap_n;          // Wave 2-2: != 0: hc_mean entering layers 37..39 for tokens [tap_t0, tap_t0+tap_n)
    uint32_t hist_dram;                        // Phase S3-C: != 0: [40][384] u32 all-expert prompt histogram (ch 0)
    uint32_t pad[22];
};
static_assert(sizeof(Ds41PfFwd) == 256u);

// Owners: the states of the n tokens from the embeddings (all 4 streams), the pre-mixes copy 0. Every core calls it.
[[gnu::noinline]] static void ds41_pf_init_state(const Ds41PfFwd &f) {
    const bool owner = ds41_mhc_is_owner();
    const uint32_t o = g_cfg.helper_idx;
    if (owner) {
        const uint32_t h_base = f.h_dram + (o >> 3) * f.n * 1024u;
        float *hb = (float *)TT_DS41_L1_PF_H_ADDR;
        float *eb = (float *)TT_DS41_L1_PF_Y_ADDR;
        for (uint32_t b0 = 0u; b0 < f.n; b0 += TT_DS41_PF_MHC_BLOCK) {
            const uint32_t nb = (f.n - b0 < TT_DS41_PF_MHC_BLOCK) ? (f.n - b0) : TT_DS41_PF_MHC_BLOCK;
            for (uint32_t i = 0u; i < nb; ++i) {
                noc_read_async(g_cfg.dram_coord[(b0 + i) & 7u], f.embed_dram + ((b0 + i) >> 3) * (TT_DS41_DIM * 4u) + o * (TT_DS41_MHC_DIMS * 4u),
                               TT_DS41_L1_PF_Y_ADDR + i * 256u, 256u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
            for (uint32_t i = 0u; i < nb; ++i) {
                for (uint32_t j = 0u; j < TT_DS41_HC; ++j) {
                    for (uint32_t d = 0u; d < TT_DS41_MHC_DIMS; ++d) {
                        hb[(i * TT_DS41_HC + j) * TT_DS41_MHC_DIMS + d] = eb[i * TT_DS41_MHC_DIMS + d];
                    }
                }
            }
            noc_write_async(g_cfg.dram_coord[o & 7u], h_base + b0 * 1024u, TT_DS41_L1_PF_H_ADDR, nb * 1024u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            if (o == 0u) {
                float *pr = (float *)TT_DS41_L1_PF_PRE_ADDR;
                for (uint32_t i = 0u; i < nb; ++i) {
                    pr[i * 4u] = 1.0f;
                    pr[i * 4u + 1u] = pr[i * 4u + 2u] = pr[i * 4u + 3u] = 0.0f;
                }
                noc_write_async(g_cfg.dram_coord[0], f.pre_dram + b0 * 16u, TT_DS41_L1_PF_PRE_ADDR, nb * 16u, ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
        }
    }
    ds41_pf_round(owner, TT_DS41_MHC_OWNERS);
}

// Owners: token t's state (all 4 streams) to dst ([4][5120] F32, channel 0). Every core calls it.
[[gnu::noinline]] static void ds41_pf_dump_state(const Ds41PfFwd &f, uint32_t t, uint32_t dst) {
    const bool owner = ds41_mhc_is_owner();
    const uint32_t o = g_cfg.helper_idx;
    if (owner) {
        noc_read_async(g_cfg.dram_coord[o & 7u], f.h_dram + (o >> 3) * f.n * 1024u + t * 1024u, TT_DS41_L1_PF_H_ADDR, 1024u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        for (uint32_t j = 0u; j < TT_DS41_HC; ++j) {
            noc_write_async(g_cfg.dram_coord[0], dst + (j * TT_DS41_DIM + o * TT_DS41_MHC_DIMS) * 4u, TT_DS41_L1_PF_H_ADDR + j * 256u,
                            256u, ID_SYNC);
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
    }
    ds41_pf_round(owner, TT_DS41_MHC_OWNERS);
}

// Wave 2-2: owners write hc_mean(h) entering layers 37..39 for tokens [f.tap_t0, f.tap_t0 + f.tap_n) to f.tap_dram ([tap_n][3][5120] F32, ch 0).
[[gnu::noinline]] static void ds41_pf_capture_taps(const Ds41PfFwd &f, uint32_t tap_idx) {
    const bool owner = ds41_mhc_is_owner();
    const uint32_t o = g_cfg.helper_idx;
    if (owner) {
        const uint32_t h_base = f.h_dram + (o >> 3) * f.n * 1024u;
        const float *hb = (const float *)TT_DS41_L1_PF_H_ADDR;
        float *yb = (float *)TT_DS41_L1_PF_Y_ADDR;
        for (uint32_t b0 = 0u; b0 < f.tap_n; b0 += TT_DS41_PF_MHC_BLOCK) {
            const uint32_t nb = (f.tap_n - b0 < TT_DS41_PF_MHC_BLOCK) ? (f.tap_n - b0) : TT_DS41_PF_MHC_BLOCK;
            noc_read_async(g_cfg.dram_coord[o & 7u], h_base + (f.tap_t0 + b0) * 1024u, TT_DS41_L1_PF_H_ADDR, nb * 1024u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            for (uint32_t i = 0u; i < nb; ++i) {
                const float *ht = hb + i * (TT_DS41_HC * TT_DS41_MHC_DIMS);
                float *dst = yb + i * TT_DS41_MHC_DIMS;
                for (uint32_t d = 0u; d < TT_DS41_MHC_DIMS; ++d) {
                    dst[d] = 0.25f * (ht[d] + ht[TT_DS41_MHC_DIMS + d] + ht[2u * TT_DS41_MHC_DIMS + d] + ht[3u * TT_DS41_MHC_DIMS + d]);
                }
            }
            FENCE_L1();
            for (uint32_t i = 0u; i < nb; ++i) {
                noc_write_async(g_cfg.dram_coord[0],
                                f.tap_dram + (((b0 + i) * 3u + tap_idx) * TT_DS41_DIM + o * TT_DS41_MHC_DIMS) * 4u,
                                TT_DS41_L1_PF_Y_ADDR + i * 256u, 256u, ID_SYNC);
            }
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
    }
    ds41_pf_round(owner, TT_DS41_MHC_OWNERS);
}

[[gnu::noinline]] static void ds41_forward_pf(const BmCmd &cmd, volatile BmStatus &st) {
    const bool root = g_cfg.core_idx == 0u;
    ds41_root_load_mcast(cmd.arg0, TT_BM_L1_LAYERS_ADDR, TT_DS41_FWD_DESC_BYTES);
    ds41_root_load_mcast(cmd.arg1, TT_DS41_L1_ATT_MISC_ADDR, 256u);
    const Ds41PfFwd f = *(const Ds41PfFwd *)TT_DS41_L1_ATT_MISC_ADDR;
    const Ds41GlobalDesc &g = ds41_gdesc();
    const uint32_t t0 = wall_clock_lo();
    const uint32_t m_pad = (f.n + TT_DS41_PF_PASS - 1u) & ~(TT_DS41_PF_PASS - 1u);
    ds41_pf_mark(0xF0000u);
    ds41_pf_init_state(f);
    ds41_prof(DS41_PP_START);
    const uint32_t rp = f.rope_plain_dram ? f.rope_plain_dram : g.rope_plain_dram;
    const uint32_t ry = f.rope_yarn_dram ? f.rope_yarn_dram : g.rope_yarn_dram;
    const uint32_t rr = f.rope_plain_dram ? 1u : 0u;
    const Ds41PfAttn pa{f.p0, f.n, f.xn_dram, f.att_ag_dram, f.xq_dram, f.lat_dram, f.ixw_dram, rp, ry,
                        f.qy_dram, f.woa_x_dram, f.oa_ag_dram, f.wob_x_dram, f.att_y_dram, f.sel_dram, rr};
    const uint64_t base_arena = (uint64_t(f.arena_hi) << 32) | f.arena_lo;
    const uint64_t slot_stride = (uint64_t(f.arena_slot_hi) << 32) | f.arena_slot_lo;
    for (uint32_t l = 0u; l < g.n_layers; ++l) {
        const Ds41LayerDesc ld = ds41_ldesc(l);
        ds41_prof_row(l);
        ds41_pf_mark(0xF1000u | (l << 4));
        for (uint32_t k = 0u; k < 2u; ++k) {
            if (l == g.engram_layer[k]) {
                ds41_root_load_mcast(g.engram_misc_dram[k], TT_DS41_L1_ATT_MISC_ADDR, 64u);
                const Ds41TailDesc ed = *(const Ds41TailDesc *)TT_DS41_L1_ATT_MISC_ADDR;
                ds41_pf_mark(0xF1001u | (l << 4));
                ds41_pf_engram(ed, Ds41PfEngram{f.n, f.engram_x_dram[k], f.eng_ag_dram, f.gate_dram, f.h_dram});
                ds41_prof(DS41_PP_ENGRAM);
            }
        }
        if (f.tap_dram != 0u && f.tap_n != 0u && l >= 37u && l <= 39u) {
            ds41_pf_capture_taps(f, l - 37u);
        }
        // attention
        Ds41PfMhc mh{ld.fn_attn_dram, ld.attn_norm_dram, ld.mhc_attn_dram, f.n, f.h_dram, f.pre_dram, f.par_dram, f.xn_dram,
                     f.att_y_dram, g.eps, g.hc_eps, g.hc_iters, 10u * m_pad * 64u, m_pad};
        ds41_pf_mark(0xF1002u | (l << 4));
        ds41_pf_mhc_pre(mh);
        ds41_prof(DS41_PP_MHC_PRE_A);
        ds41_pf_mark(0xF1003u | (l << 4));
        ++g_round;
        if (root) {                                                      // the layer's attention misc, eps and slot KV patched
            noc_read_async(g_cfg.dram_coord[0], ld.attn_misc_dram, TT_DS41_L1_ATT_MISC_ADDR, 16384u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            auto *mw = (uint32_t *)TT_DS41_L1_ATT_MISC_ADDR;
            ds41_patch_slot_kv(*(Ds41AttnDesc *)TT_DS41_L1_ATT_MISC_ADDR, g,
                               (cmd.flags >> TT_DS41_CMD_SLOT_SHIFT) & TT_DS41_CMD_SLOT_MASK);
            mw[TT_DS41_ATT_MISC_EPS] = q38_f32_to_u32(g.eps);
            mcast_all_src_dst(TT_DS41_L1_ATT_MISC_ADDR, TT_DS41_L1_ATT_MISC_ADDR, 16384u);
            round_release(g_round);
        } else {
            wait_round(g_round);
        }
        {
            const Ds41AttnDesc ad = *(const Ds41AttnDesc *)TT_DS41_L1_ATT_MISC_ADDR;
            ds41_prof(DS41_PP_ATT_MISC);
            ds41_pf_attn_kv(ad, pa);
            ds41_prof(DS41_PP_ATT_KV);
            ds41_pf_attn_sel(ad, pa);
            ds41_prof(DS41_PP_ATT_SEL);
            ds41_pf_attn_core(ad, pa, Ds41PfAttnCore{f.qy_dram, f.woa_x_dram});
            ds41_prof(DS41_PP_ATT_CORE);
            ds41_pf_attn_out(ad, pa, Ds41PfAttnOut{f.woa_x_dram, f.oa_ag_dram, f.wob_x_dram, f.att_y_dram});
            ds41_prof(DS41_PP_ATT_OUT);
        }
        ds41_pf_mark(0xF1004u | (l << 4));
        ds41_pf_mhc_post(mh);
        ds41_prof(DS41_PP_MHC_POST_A);
        // MoE
        mh.fn_dram = ld.fn_ffn_dram;
        mh.w_dram = ld.ffn_norm_dram;
        mh.misc_dram = ld.mhc_ffn_dram;
        mh.y_dram = f.moe_y_dram;
        ds41_pf_mark(0xF1005u | (l << 4));
        ds41_pf_mhc_pre(mh);
        ds41_prof(DS41_PP_MHC_PRE_F);
        ds41_pf_mark(0xF1006u | (l << 4));
        ds41_root_load_mcast(ld.moe_misc_dram, TT_DS41_L1_ATT_MISC_ADDR, 4096u);
        ds41_prof(DS41_PP_MOE_MISC);
        {
            const Ds41MoeDesc md = *(const Ds41MoeDesc *)TT_DS41_L1_ATT_MISC_ADDR;
            const uint64_t layer_arena = base_arena + ((slot_stride != 0ull && (l & 1u) != 0u) ? slot_stride : 0ull);
            ds41_pf_moe(md, (const float *)TT_DS41_L1_ATT_MISC_ADDR + TT_DS41_MOE_MISC_BIAS,
                        Ds41PfMoe{f.n, f.xn_dram, f.r_dram, f.h_ag_dram, f.moe_y_dram, f.pick_dram, l, uint32_t(layer_arena),
                                  uint32_t(layer_arena >> 32), f.cold_tab_dram, f.iq_tab_dram, f.xr_dram, f.yc_dram,
                                  slot_stride != 0ull ? 1u : 0u, f.cold_tag_base, f.hist_dram});
        }
        ds41_pf_mark(0xF1007u | (l << 4));
        ds41_pf_mhc_post(mh);
        ds41_prof(DS41_PP_MHC_POST_F);
        if (f.dump_dram != 0u) {
            ds41_pf_dump_state(f, f.dump_t, f.dump_dram + l * TT_DS41_HC * TT_DS41_DIM * 4u);
            ds41_prof(DS41_PP_DUMP);
        }
    }
    ds41_prof_row(TT_DS41_PROF_OUTSIDE);
    if (root) {
        st.total_cycles = wall_clock_lo() - t0;
    }
}

#if defined(TT_DS41_TEST)
// D3-5b-5a test: Y = X W^T with W's n_strips strips decoded from the arena (strip s at iova + s * 16 * row bytes), as ds41_pf_mm.
struct Ds41PfColdTest {
    uint32_t iova_lo, iova_hi, type, k, n_strips, x_dram, m, y_dram, tab_dram;
    uint32_t pad[7];
};

[[gnu::noinline]] static void ds41_pf_cold_test(const Ds41PfColdTest &a) {
    const uint64_t iova = (uint64_t(a.iova_hi) << 32) | a.iova_lo;
    const uint32_t k_tiles = a.k / 16u, gstride = k_tiles * 256u, rb = (a.k / 256u) * ds41_iq_block_bytes(a.type);
    const uint32_t m_pad = (a.m + 31u) & ~31u;
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    ds41_pf_iq_load_tables(a.tab_dram);
    for (uint32_t p = 0u; p * 32u < a.m; ++p) {
        const uint32_t rows = (a.m - p * 32u < 32u) ? (a.m - p * 32u) : 32u, ng = (rows + 7u) >> 3;
        ++g_round;
        if (g_cfg.core_idx == 0u) {
            noc_read_async(g_cfg.dram_coord[p & 7u], a.x_dram + (p >> 3) * a.k * 64u, TT_DS41_L1_PF_X_ADDR, ng * gstride, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            mcast_all_src_dst(TT_DS41_L1_PF_X_ADDR, TT_DS41_L1_PF_X_ADDR, ng * gstride);
            round_barrier_all(nh, g_round);
        } else if (!g_cfg.is_lead) {
            round_contribute(0u, 0u, 0u, h, g_round);
            wait_round(g_round);
        } else {
            wait_round(g_round);
        }
        if (!g_cfg.is_lead) {
            for (uint32_t s = h; s < a.n_strips; s += nh) {
                ds41_pf_iq_strip(iova + uint64_t(s) * 16u * rb, a.type, a.k, TT_DS41_L1_W_STAGE_ADDR);
                wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
                mvmul_setup(TT_Q38_WFMT_BF16, k_tiles, TT_DS41_L1_PF_X_ADDR, true, false);
                mvmul_strip_groups<true>(TT_DS41_L1_W_STAGE_ADDR, TT_DS41_L1_PF_X_ADDR, gstride, TT_DS41_L1_GEN_SCRATCH_ADDR, 512u, k_tiles,
                                         TT_Q38_WFMT_BF16, rows, 0u, 0u, 0u, 0u);
                noc_write_async(g_cfg.dram_coord[s & 7u], a.y_dram + (s >> 3) * m_pad * 64u + p * 2048u, TT_DS41_L1_GEN_SCRATCH_ADDR, ng * 512u,
                                ID_SYNC);
                noc_wait_id(NOC0_BASE, ID_SYNC);
            }
        }
        ds41_pf_round(!g_cfg.is_lead, nh);
    }
}
#endif
