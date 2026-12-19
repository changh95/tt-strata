// tt-strata Q-D D3-3e: DeepSeek's MoE on the device (docs/tt/deepseek-lab.md "D3-0", "D3-3e"). One call is one layer's FFN for one
// token (R = 1), X_ACT = the normed input (BF16 [5120]):
//   M1  the router (BF16, all 384 rows on every chip, so every chip routes alike) and the shared expert's w1 / w3 (BFP8, this
//       chip's 576 rows each), local;
//   M2  root: s = sqrt(softplus(logit)), the top 6 of s + bias, the weights; each pick's slot from the layer's slot table (a MISS
//       is left to the CPU lane, D3-4; here it contributes nothing); the picks multicast;
//   M3  the resident picks' w1 / w3 (BFP4, the chip's quarter of each expert: 72 strips), local;
//   M4  root: clamped SwiGLU of each pick (times its weight) and of the shared expert -> BF16, gathered across chips;
//   M5  every helper lays the 7 vectors out whole in X_ACT; helper s < 80 runs down strip s of each resident pick (BFP4) in
//       ascending expert id, then the shared expert's (BFP8), summing in FP32 in that order; gathered: y.
// Expert storage, a chip and layer: slot q's w1 / w3 strip t (0..71) on channel t & 7 at gu_dram + (q * 9 + (t >> 3)) * gu_sb;
// its w2 strip s (0..79) on channel s & 7 at dn_dram + (q * 10 + (s >> 3)) * dn_sb. Included inside namespace ds41bm.
#pragma once

#include "ds41_desc.h"

#include "ds41_moe_math.h"


// One strip matvec (R = 1) from DRAM into out_l1 (16 FP32), the setup switched as needed. Helpers.
static inline void ds41_mv_one(uint32_t ch, uint32_t addr, uint32_t sb, uint32_t wfmt, uint32_t k, uint32_t x, uint32_t out_l1,
                               uint32_t &cur_fmt, uint32_t &cur_x) {
    if (wfmt != cur_fmt || x != cur_x) {
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU | WAIT_PACK);
        mvmul_setup(wfmt, k / 16u, x, true, true);
        cur_fmt = wfmt;
        cur_x = x;
    }
    noc_read_async(g_cfg.dram_coord[ch], addr, TT_DS41_L1_W_STAGE_ADDR, sb, 0u);
    noc_wait_id(NOC0_BASE, 0u);
    if (wfmt == TT_Q38_WFMT_BFP4) {                                       // BFP4 LoFi; BFP8 and BF16 HiFi2
        mvmul_strip_groups<false>(TT_DS41_L1_W_STAGE_ADDR, x, k * 2u, out_l1, 64u, k / 16u, wfmt, 1u);
    } else {
        mvmul_strip_groups<true>(TT_DS41_L1_W_STAGE_ADDR, x, k * 2u, out_l1, 64u, k / 16u, wfmt, 1u);
    }
}

// The CPU lane (D3-4): with lane_rec != 0, a token whose picks include experts the device does not hold has chip 0's root write a
// record to lane_rec (DRAM channel 0): [tag, layer, n_miss, ids[6], weights[6] (floats)] in 64 B after x (the MoE input, BF16
// [5120]) at lane_rec + 64; the host computes the missed experts from the pack's codes and writes each chip's 1,280-value slice of
// their sum into its root's TT_DS41_L1_LANE_P3_ADDR, then `tag` into TT_DS41_L1_LANE_SEQ_ADDR. Every root adds that slice to its
// down sums after the shared expert (the device sums resident picks, shared, then the lane).
static void ds41_moe_layer(const Ds41MoeDesc &m, const float *bias, uint32_t lane_rec = 0u, uint32_t lane_tag = 0u,
                           uint32_t layer = 0u) {
    const bool helper = !g_cfg.is_lead;
    const bool root = g_cfg.core_idx == 0u;
    const uint32_t c = g_cfg.chip_idx;
    constexpr uint32_t kRtr = TT_DS41_EXPERTS / 16u;                  // 24
    constexpr uint32_t kShGu = TT_DS41_MOE_GU_STRIPS;                 // 72
    constexpr uint32_t kGuOut = 0x2000u;                              // routed gate / up outputs in the root's SUB_BUF

    // M1: router + shared w1 / w3 -> root SUB_BUF strips [0, 24) and [24, 96).
    ++g_round;
    uint32_t seq = g_round;
    if (helper) {
        const Ds41MvSeg seg[2] = {{m.rtr_dram, m.rtr_sb, TT_Q38_WFMT_BF16, TT_DS41_DIM, TT_BM_L1_X_ACT_ADDR, kRtr, 0u},
                                  {m.shgu_dram, m.shgu_sb, TT_Q38_WFMT_BFP8, TT_DS41_DIM, TT_BM_L1_X_ACT_ADDR, kShGu, kRtr}};
        ds41_mv_segs(seg, 2u, TT_BM_L1_SUB_BUF_ADDR);
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(g_cfg.num_helpers, seq);
        ds41_prof(DS41_PD_M1);
        // M2: the routing and the picks' slots
        auto &pk = *(Ds41MoePicks *)(TT_DS41_L1_MOE_PICKS_ADDR + 128u);   // the root's source copy
        ds41_route((const float *)TT_BM_L1_SUB_BUF_ADDR, bias, pk.ids, pk.wts);
        noc_read_async(g_cfg.dram_coord[0], m.slot_dram, TT_DS41_L1_ROOT_VEC_ADDR, TT_DS41_EXPERTS * 2u, ID_SYNC);
        noc_wait_id(NOC0_BASE, ID_SYNC);
        const uint16_t *tab = (const uint16_t *)TT_DS41_L1_ROOT_VEC_ADDR;
        pk.n_miss = 0u;
        for (uint32_t j = 0u; j < TT_DS41_TOP_K; ++j) {
            pk.slots[j] = tab[pk.ids[j]];
            pk.n_miss += (pk.slots[j] & TT_DS41_SLOT_MISS) ? 1u : 0u;
        }
        uint32_t *dst = (uint32_t *)TT_DS41_L1_MOE_PICKS_ADDR;
        const uint32_t *src = (const uint32_t *)&pk;
        for (uint32_t i = 0u; i < 32u; ++i) {
            dst[i] = src[i];
        }
        mcast_all_src_dst(TT_DS41_L1_MOE_PICKS_ADDR, TT_DS41_L1_MOE_PICKS_ADDR, 128u);
        if (lane_rec != 0u && pk.n_miss != 0u && c == 0u) {
            noc_write_async(g_cfg.dram_coord[0], lane_rec + 64u, TT_BM_L1_X_ACT_ADDR, TT_DS41_DIM * 2u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
            uint32_t *hdr = (uint32_t *)(TT_DS41_L1_ROOT_VEC_ADDR + 1024u);
            hdr[0] = lane_tag;
            hdr[1] = layer;
            hdr[2] = pk.n_miss;
            for (uint32_t j = 0u; j < TT_DS41_TOP_K; ++j) {
                hdr[3u + j] = pk.ids[j];
                hdr[9u + j] = q38_f32_to_u32(pk.wts[j]);
            }
            for (uint32_t j = 15u; j < 16u; ++j) {
                hdr[j] = 0u;
            }
            noc_write_async(g_cfg.dram_coord[0], lane_rec, TT_DS41_L1_ROOT_VEC_ADDR + 1024u, 64u, ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        ds41_prof(DS41_PD_M2);
        round_release(seq);
    } else {
        wait_round(seq);
    }
    const auto &pk = *(const Ds41MoePicks *)TT_DS41_L1_MOE_PICKS_ADDR;

    // M3: the resident picks' w1 / w3 -> root SUB_BUF + kGuOut, [pick][72][16].
    ++g_round;
    seq = g_round;
    if (helper) {
        uint32_t cur_fmt = 0xFFFFFFFFu, cur_x = 0xFFFFFFFFu, wr = 0u, i = 0u;
        for (uint32_t j = g_cfg.helper_idx; j < TT_DS41_TOP_K * kShGu; j += g_cfg.num_helpers, ++i) {
            const uint32_t p = j / kShGu, t = j % kShGu;
            if (pk.slots[p] & TT_DS41_SLOT_MISS) {
                continue;
            }
            const uint32_t out_l1 = TT_DS41_L1_GEN_SCRATCH_ADDR + (i & 7u) * 64u;
            if (wr == 8u) {
                noc_wait_id(NOC0_BASE, ID_SYNC);
                wr = 0u;
            }
            ds41_mv_one(t & 7u, m.gu_dram + (pk.slots[p] * 9u + (t >> 3)) * m.gu_sb, m.gu_sb, TT_Q38_WFMT_BFP4, TT_DS41_DIM,
                        TT_BM_L1_X_ACT_ADDR, out_l1, cur_fmt, cur_x);
            noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + kGuOut + j * 64u, out_l1, 64u, ID_SYNC);
            ++wr;
        }
        noc_wait_id(NOC0_BASE, ID_SYNC);
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        wait_round(seq);
    } else if (root) {
        round_collect(g_cfg.num_helpers, seq);
        round_release(seq);
    } else {
        wait_round(seq);
    }
    ds41_prof(DS41_PD_M3);

    // M4: root: SwiGLU of the 6 picks (x weight; a MISS gives zeros) and the shared expert -> BF16 [7][576] (8 KB a chip), gathered.
    ++g_round;
    seq = g_round;
    if (root) {
        const float *gu = (const float *)(TT_BM_L1_SUB_BUF_ADDR + kGuOut);
        const float *sh = (const float *)TT_BM_L1_SUB_BUF_ADDR + kRtr * 16u;
        uint16_t *h = (uint16_t *)(TT_DS41_L1_MOE_H_AG_ADDR + c * 8192u);
        for (uint32_t p = 0u; p < TT_DS41_MOE_GROUPS; ++p) {
            const bool shared = p == TT_DS41_TOP_K;
            const bool miss = !shared && (pk.slots[p] & TT_DS41_SLOT_MISS);
            const float *g = shared ? sh : gu + p * kShGu * 16u;
            for (uint32_t i = 0u; i < TT_DS41_INTER_CHIP; ++i) {
                float v = 0.0f;
                if (!miss) {
                    v = ds41_swiglu(g[i], g[TT_DS41_INTER_CHIP + i], shared ? m.lim_sh : m.lim);
                    if (!shared) {
                        v = v * pk.wts[p];
                    }
                }
                h[p * TT_DS41_INTER_CHIP + i] = q38_f32_to_bf16(v);
            }
        }
        ds41_prof(DS41_PD_M4_SWIGLU);
        bm_ring_ag_prime(TT_DS41_L1_MOE_H_AG_ADDR, 8192u);
        bm_ag_and_mcast_root(TT_DS41_L1_MOE_H_AG_ADDR, 8192u);
        ds41_prof(DS41_PD_M4_AG);
        round_release(seq);
    } else {
        wait_round(seq);
    }

    // M5: helpers lay the 7 inputs out whole ([7][2304] BF16 in X_ACT); helper s < 80: down strip s of each resident pick (ascending
    //     id), then the shared expert's, summed in FP32 in that order -> root SUB_BUF [chip][80][16]; gathered: y.
    ++g_round;
    seq = g_round;
    constexpr uint32_t kDn = TT_DS41_MOE_DN_STRIPS;
    if (helper) {
        uint16_t *x = (uint16_t *)TT_BM_L1_X_ACT_ADDR;
        for (uint32_t cc = 0u; cc < TT_DS41_CHIPS; ++cc) {
            const uint16_t *src = (const uint16_t *)(TT_DS41_L1_MOE_H_AG_ADDR + cc * 8192u);
            for (uint32_t p = 0u; p < TT_DS41_MOE_GROUPS; ++p) {
                for (uint32_t i = 0u; i < TT_DS41_INTER_CHIP; ++i) {
                    x[p * TT_DS41_MOE_INTER + cc * TT_DS41_INTER_CHIP + i] = src[p * TT_DS41_INTER_CHIP + i];
                }
            }
        }
        const uint32_t s = g_cfg.helper_idx;
        if (s < kDn) {
            uint32_t cur_fmt = 0xFFFFFFFFu, cur_x = 0xFFFFFFFFu;
            float acc[16];
            for (uint32_t l = 0u; l < 16u; ++l) {
                acc[l] = 0.0f;
            }
            const float *o = (const float *)TT_DS41_L1_GEN_SCRATCH_ADDR;
            for (uint32_t p = 0u; p < TT_DS41_MOE_GROUPS; ++p) {
                const bool shared = p == TT_DS41_TOP_K;
                if (!shared && (pk.slots[p] & TT_DS41_SLOT_MISS)) {
                    continue;
                }
                const uint32_t xa = TT_BM_L1_X_ACT_ADDR + p * TT_DS41_MOE_INTER * 2u;
                if (shared) {
                    ds41_mv_one(s & 7u, m.shdn_dram + (s >> 3) * m.shdn_sb, m.shdn_sb, TT_Q38_WFMT_BFP8, TT_DS41_MOE_INTER, xa,
                                TT_DS41_L1_GEN_SCRATCH_ADDR, cur_fmt, cur_x);
                } else {
                    ds41_mv_one(s & 7u, m.dn_dram + (pk.slots[p] * 10u + (s >> 3)) * m.dn_sb, m.dn_sb, TT_Q38_WFMT_BFP4,
                                TT_DS41_MOE_INTER, xa, TT_DS41_L1_GEN_SCRATCH_ADDR, cur_fmt, cur_x);
                }
                for (uint32_t l = 0u; l < 16u; ++l) {
                    acc[l] = acc[l] + o[l];
                }
            }
            float *out = (float *)(TT_DS41_L1_GEN_SCRATCH_ADDR + 64u);
            for (uint32_t l = 0u; l < 16u; ++l) {
                out[l] = acc[l];
            }
            noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + c * kDn * 64u + s * 64u, TT_DS41_L1_GEN_SCRATCH_ADDR + 64u, 64u,
                            ID_SYNC);
            noc_wait_id(NOC0_BASE, ID_SYNC);
        }
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, seq);
        wait_round(seq);
    } else if (root) {
        bm_ring_ag_prime(TT_BM_L1_SUB_BUF_ADDR, kDn * 64u);
        round_collect(g_cfg.num_helpers, seq);
        ds41_prof(DS41_PD_M5);
        if (lane_rec != 0u && pk.n_miss != 0u) {
            while (*(volatile uint32_t *)TT_DS41_L1_LANE_SEQ_ADDR != lane_tag) {
                FENCE();
            }
            FENCE();
            ds41_prof(DS41_PD_M5_LANE);
            float *y = (float *)(TT_BM_L1_SUB_BUF_ADDR + c * kDn * 64u);
            const float *p3 = (const float *)TT_DS41_L1_LANE_P3_ADDR;
            for (uint32_t i = 0u; i < TT_DS41_DIM_CHIP; ++i) {
                y[i] = y[i] + p3[i];
            }
        }
        bm_ag_and_mcast_root(TT_BM_L1_SUB_BUF_ADDR, kDn * 64u);
        ds41_prof(DS41_PD_M5_AG);
        round_release(seq);
    } else {
        wait_round(seq);
    }
}
