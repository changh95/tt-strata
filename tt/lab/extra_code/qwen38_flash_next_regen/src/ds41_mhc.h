// tt-strata Q-D D3-3b: DeepSeek's mHC on the device (docs/tt/deepseek-lab.md "D3-0"): TT_DS41_MHC_OWNERS helpers each hold 64 dims of
// the 4 x 5120 FP32 state; the root sums their partials, runs Sinkhorn and multicasts the 128-byte parameter block. The arithmetic
// is ds41_mhc_math.h (shared with the host proxy). Included by brisc_ds41_bm.cpp inside namespace ds41bm.
#pragma once

#include "ds41_mhc_math.h"

static inline bool ds41_mhc_is_owner() {
    return !g_cfg.is_lead && g_cfg.helper_idx < TT_DS41_MHC_OWNERS;
}

// Owner: start the reads of its hc_fn block (owner-major [owner][24][4][64] F32: block o on DRAM channel o & 7 at
// fn_dram + (o >> 3) * 24 KB) and its 64 values of the norm weight (F32 [5120] on channel 0) on ID_PREFETCH.
static inline void ds41_mhc_owner_load(uint32_t fn_dram, uint32_t w_dram) {
    const uint32_t o = g_cfg.helper_idx;
    noc_read_async(g_cfg.dram_coord[o & 7u], fn_dram + (o >> 3) * (TT_DS41_MHC_FN_FLOATS * 4u), TT_DS41_L1_MHC_FN_ADDR,
                   TT_DS41_MHC_FN_FLOATS * 4u, ID_PREFETCH);
    noc_read_async(g_cfg.dram_coord[0], w_dram + o * (TT_DS41_MHC_DIMS * 4u), TT_DS41_L1_MHC_W_ADDR, TT_DS41_MHC_DIMS * 4u,
                   ID_PREFETCH);
}

// One sub-block's mHC input (all cores call it). Owners: partials of the state with the hc_fn block already in L1 (its loads
// on ID_PREFETCH are waited here), the pre-mixed x with the previous pre-mix (TT_DS41_L1_MHC_PRE_ADDR). Root: the parameter
// block from base / scale (root L1: TT_DS41_L1_MHC_MISC_ADDR [base 24][scale 3][eps][hc_eps]) multicast to every core.
// Owners: rms_norm(x) * w as BF16 into the root's X_ACT (64 values at 128 * owner). Then the root multicasts X_ACT (5,120 BF16)
// to every core and releases: on return every core holds the normed input in X_ACT and the parameter block.
static void ds41_mhc_pre(uint32_t iters) {
    const bool owner = ds41_mhc_is_owner();
    const uint32_t o = g_cfg.helper_idx;
    ++g_round;
    const uint32_t seq1 = g_round;
    if (owner) {
        noc_wait_id(NOC0_BASE, ID_PREFETCH);
        ds41_mhc_owner_partials((const float *)TT_DS41_L1_MHC_FN_ADDR, (const float *)TT_DS41_L1_MHC_H_ADDR,
                                (const float *)TT_DS41_L1_MHC_PRE_ADDR, (float *)TT_DS41_L1_MHC_PART_ADDR,
                                (float *)TT_DS41_L1_MHC_X_ADDR);
        round_contribute(TT_DS41_L1_MHC_PART_ADDR, TT_DS41_L1_MHC_PARTS_ADDR + o * 128u, 128u, o, seq1);
        wait_round(seq1);
    } else if (g_cfg.core_idx == 0u) {
        round_collect(TT_DS41_MHC_OWNERS, seq1);
        const float *misc = (const float *)TT_DS41_L1_MHC_MISC_ADDR;
        ds41_mhc_root((const float *)TT_DS41_L1_MHC_PARTS_ADDR, TT_DS41_MHC_OWNERS, misc + TT_DS41_HC_MIX, misc,
                      misc[TT_DS41_HC_MIX + 3u], misc[TT_DS41_HC_MIX + 4u], iters, *(Ds41MhcParams *)TT_DS41_L1_MHC_PSRC_ADDR);
        mcast_all_src_dst(TT_DS41_L1_MHC_PSRC_ADDR, TT_DS41_L1_MHC_PARAMS_ADDR, 128u);
        round_release(seq1);
    } else {
        wait_round(seq1);
    }
    ++g_round;
    const uint32_t seq2 = g_round;
    if (owner) {
        const auto &p = *(const Ds41MhcParams *)TT_DS41_L1_MHC_PARAMS_ADDR;
        ds41_mhc_owner_norm((const float *)TT_DS41_L1_MHC_X_ADDR, p.r_x, (const float *)TT_DS41_L1_MHC_W_ADDR,
                            (uint16_t *)TT_DS41_L1_MHC_XN_ADDR);
        round_contribute(TT_DS41_L1_MHC_XN_ADDR, TT_BM_L1_X_ACT_ADDR + o * 128u, 128u, o, seq2);
        wait_round(seq2);
    } else if (g_cfg.core_idx == 0u) {
        round_collect(TT_DS41_MHC_OWNERS, seq2);
        mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, TT_DS41_DIM * 2u);
        round_release(seq2);
    } else {
        wait_round(seq2);
    }
}

// The sub-block's output y (F32, the owner's 64 values at y_l1) into the state: hc_post with this sub-block's parameter block,
// then the block's pre-mix becomes the one the owner applies next. Owners only; no round.
static inline void ds41_mhc_post_owner(uint32_t y_l1) {
    const auto &p = *(const Ds41MhcParams *)TT_DS41_L1_MHC_PARAMS_ADDR;
    ds41_mhc_owner_post((float *)TT_DS41_L1_MHC_H_ADDR, (const float *)y_l1, p);
    float *pre = (float *)TT_DS41_L1_MHC_PRE_ADDR;
    for (uint32_t j = 0u; j < TT_DS41_HC; ++j) {
        pre[j] = p.pre[j];
    }
}
