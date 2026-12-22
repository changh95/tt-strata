// tt-strata Q-D D3-3f/g: the Engram add (layers 1 and 14, before the block) and the final collapse + LM head + greedy token
// (docs/tt/deepseek-lab.md "D3-0"). Both work on the mHC owners' state (ds41_mhc.h); the arithmetic is ds41_mhc_math.h.
// Included by brisc_ds41_bm.cpp inside namespace ds41bm, after ds41_mhc.h and ds41_attn.h.
#pragma once

#include "ds41_desc.h"


#define TT_DS41_ENG_STRIPS (TT_DS41_ENGRAM_OUT_CHIP / 16u)          // 400
#define TT_DS41_HEAD_STRIPS (TT_DS41_VOCAB_CHIP / 16u)              // 2,020

// The Engram add, all cores, X_ACT = the gathered rows (BF16 [6144]). Owners end with h_j += gate_j * value.
static void ds41_engram(const Ds41TailDesc &t) {
    const bool helper = !g_cfg.is_lead;
    const bool owner = ds41_mhc_is_owner();
    const uint32_t o = g_cfg.helper_idx, c = g_cfg.chip_idx;
    if (owner) {
        for (uint32_t j = 0u; j < TT_DS41_HC; ++j) {
            noc_read_async(g_cfg.dram_coord[0], t.qk_dram + (j * TT_DS41_DIM + o * TT_DS41_MHC_DIMS) * 4u,
                           TT_DS41_L1_ENG_QK_ADDR + j * 256u, 256u, ID_PREFETCH);
        }
    }
    constexpr uint32_t kStride = TT_DS41_ENG_STRIPS * 64u;             // 25,600 B a chip
    ++g_round;
    uint32_t seq = g_round;
    if (helper) {
        ds41_mv_helpers(t.wkv_dram, TT_DS41_ENGRAM_IN, TT_DS41_ENG_STRIPS, TT_Q38_WFMT_BFP8, t.wkv_sb, TT_BM_L1_X_ACT_ADDR,
                        TT_BM_L1_X_ACT_ADDR, TT_DS41_ENG_STRIPS, TT_BM_L1_SUB_BUF_ADDR + c * kStride);
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        wait_round(seq);
    } else if (g_cfg.core_idx == 0u) {
        round_gather_eth(g_cfg.num_helpers, TT_BM_L1_SUB_BUF_ADDR, kStride, seq);
    } else {
        wait_round(seq);
    }
    const float *kv = (const float *)TT_BM_L1_SUB_BUF_ADDR;            // [25600]: key [4][5120], then value [5120]
    ++g_round;
    seq = g_round;
    if (owner) {
        noc_wait_id(NOC0_BASE, ID_PREFETCH);
        float *key = (float *)TT_DS41_L1_ATT_KV_ADDR;                   // [4][64] (free scratch here)
        for (uint32_t j = 0u; j < TT_DS41_HC; ++j) {
            for (uint32_t d = 0u; d < TT_DS41_MHC_DIMS; ++d) {
                key[j * TT_DS41_MHC_DIMS + d] = kv[j * TT_DS41_DIM + o * TT_DS41_MHC_DIMS + d];
            }
        }
        ds41_engram_owner_partials((const float *)TT_DS41_L1_MHC_H_ADDR, key, (const float *)TT_DS41_L1_ENG_QK_ADDR,
                                   (float *)TT_DS41_L1_MHC_PART_ADDR);
        round_contribute(TT_DS41_L1_MHC_PART_ADDR, TT_DS41_L1_MHC_PARTS_ADDR + o * 128u, 128u, o, seq);
        wait_round(seq);
    } else if (g_cfg.core_idx == 0u) {
        round_collect(TT_DS41_MHC_OWNERS, seq);
        float *g = (float *)TT_DS41_L1_MHC_PSRC_ADDR;
        ds41_engram_gates((const float *)TT_DS41_L1_MHC_PARTS_ADDR, TT_DS41_MHC_OWNERS, t.eps, g);
        mcast_all_src_dst(TT_DS41_L1_MHC_PSRC_ADDR, TT_DS41_L1_MHC_PARAMS_ADDR, 128u);
        round_release(seq);
    } else {
        wait_round(seq);
    }
    if (owner) {
        ds41_engram_owner_add((float *)TT_DS41_L1_MHC_H_ADDR, kv + TT_DS41_HC * TT_DS41_DIM + o * TT_DS41_MHC_DIMS,
                              (const float *)TT_DS41_L1_MHC_PARAMS_ADDR);
    }
}

// The final collapse with the owners' last pre-mix, output_norm, the head and the greedy token. Root returns (token, logit).
static uint32_t ds41_head(const Ds41TailDesc &t, float &best, bool bf16_logits = false) {
    const bool helper = !g_cfg.is_lead;
    const bool owner = ds41_mhc_is_owner();
    const uint32_t o = g_cfg.helper_idx, c = g_cfg.chip_idx;
    const bool root = g_cfg.core_idx == 0u;
    if (owner) {
        noc_read_async(g_cfg.dram_coord[0], t.onorm_dram + o * (TT_DS41_MHC_DIMS * 4u), TT_DS41_L1_MHC_W_ADDR, TT_DS41_MHC_DIMS * 4u,
                       ID_PREFETCH);
    }
    ++g_round;
    uint32_t seq = g_round;
    if (owner) {
        noc_wait_id(NOC0_BASE, ID_PREFETCH);
        ds41_collapse_owner((const float *)TT_DS41_L1_MHC_H_ADDR, (const float *)TT_DS41_L1_MHC_PRE_ADDR, (float *)TT_DS41_L1_MHC_X_ADDR,
                            (float *)TT_DS41_L1_MHC_PART_ADDR);
        round_contribute(TT_DS41_L1_MHC_PART_ADDR, TT_DS41_L1_MHC_PARTS_ADDR + o * 128u, 128u, o, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(TT_DS41_MHC_OWNERS, seq);
        auto &p = *(Ds41MhcParams *)TT_DS41_L1_MHC_PSRC_ADDR;
        p.r_x = ds41_collapse_scale((const float *)TT_DS41_L1_MHC_PARTS_ADDR, TT_DS41_MHC_OWNERS, t.eps);
        mcast_all_src_dst(TT_DS41_L1_MHC_PSRC_ADDR, TT_DS41_L1_MHC_PARAMS_ADDR, 128u);
        round_release(seq);
    } else {
        wait_round(seq);
    }
    ++g_round;
    seq = g_round;
    if (owner) {
        const auto &p = *(const Ds41MhcParams *)TT_DS41_L1_MHC_PARAMS_ADDR;
        ds41_mhc_owner_norm((const float *)TT_DS41_L1_MHC_X_ADDR, p.r_x, (const float *)TT_DS41_L1_MHC_W_ADDR,
                            (uint16_t *)TT_DS41_L1_MHC_XN_ADDR);
        round_contribute(TT_DS41_L1_MHC_XN_ADDR, TT_BM_L1_X_ACT_ADDR + o * 128u, 128u, o, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(TT_DS41_MHC_OWNERS, seq);
        mcast_all_src_dst(TT_BM_L1_X_ACT_ADDR, TT_BM_L1_X_ACT_ADDR, TT_DS41_DIM * 2u);
        round_release(seq);
    } else {
        wait_round(seq);
    }
    ++g_round;
    seq = g_round;
    uint32_t token = 0u;
    best = 0.0f;
    if (helper) {
        ds41_mv_helpers(t.head_dram, TT_DS41_DIM, TT_DS41_HEAD_STRIPS, TT_Q38_WFMT_BFP8, t.head_sb, TT_BM_L1_X_ACT_ADDR,
                        TT_BM_L1_X_ACT_ADDR, TT_DS41_HEAD_STRIPS, TT_DS41_L1_HEAD_LOGITS_ADDR);
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(g_cfg.num_helpers, seq);
        float v = 0.0f;
        const uint32_t i = ds41_argmax((const float *)TT_DS41_L1_HEAD_LOGITS_ADDR, TT_DS41_VOCAB_CHIP, v);
        uint32_t *mine = (uint32_t *)(TT_DS41_L1_HEAD_AG_ADDR + c * 64u);
        mine[0] = q38_f32_to_u32(v);
        mine[1] = c * TT_DS41_VOCAB_CHIP + i;
        bm_ring_ag_prime(TT_DS41_L1_HEAD_AG_ADDR, 64u);
        bm_ag_and_mcast_root(TT_DS41_L1_HEAD_AG_ADDR, 64u);
        for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {                 // chips in vocab order: the first largest wins
            const uint32_t *pr = (const uint32_t *)(TT_DS41_L1_HEAD_AG_ADDR + cc * 64u);
            const float pv = q38_u32_to_f32(pr[0]);
            if (cc == 0u || pv > best) {
                best = pv;
                token = pr[1];
            }
        }
        if (bf16_logits) {                                                // Phase 3: in-place F32 -> BF16 (2x faster non-greedy readback)
            const float *lf = (const float *)TT_DS41_L1_HEAD_LOGITS_ADDR;
            uint16_t *lb = (uint16_t *)TT_DS41_L1_HEAD_LOGITS_ADDR;
            for (uint32_t j = 0u; j < TT_DS41_VOCAB_CHIP; ++j) {
                lb[j] = q38_f32_to_bf16(lf[j]);
            }
            FENCE_L1();
        }
        round_release(seq);
    } else {
        wait_round(seq);
    }
    return token;
}
