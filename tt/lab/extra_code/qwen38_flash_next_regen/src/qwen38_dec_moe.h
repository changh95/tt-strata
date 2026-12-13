// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Dedicated B=1 MoE kernel for `brisc_qwen38_decode.cpp`:
// - Fused (E/16 + 1)-strip router (BF16/BFP8/BFP4) + shared_gate, overlapped with shared gate_up (33 strips at E = 512)
// - Runtime expert count E (64..512, multiple of 64) and top-k K (1..10) per layer from `moe_ek` (Q-L B1b); the comments
//   below give the counts at E = 512, K = 10
// - Zero-imbalance TP4 routed gate_up (100 pairs/chip, inline SwiGLU, nearest-endpoint DRAM)
// - Zero-copy arrival-order 11x640 SwiGLU layout via Root 11-chunk multicast
// - 40-block x 2-half K=640 down_proj (80 helpers = 10/ch, 50/50 balanced 6r vs 4r+1s)
#pragma once

#include "qwen38_dec_qsa_step.h"

namespace q38dec {

struct DecMoeRoutes {
    uint32_t top_experts[TT_Q38_TOP_K]; // 40 B
    float top_weights[TT_Q38_TOP_K];    // 40 B
    float sh_gate;                      // 4 B
    uint32_t pad[3];                    // 12 B -> 96 B (16B aligned)
};
static_assert(sizeof(DecMoeRoutes) == 96u);

// Expert slot tables (qwen38_expert_slots.h): the command's table generation, and the NoC ID of the Root's row read.
inline uint32_t g_expert_gen = 0u;
constexpr uint32_t ID_SLOT_ROW = 15u;

// Q-L B2: compute 64-bit host PCIe base address of missed expert `enc_e` (bits 0..13 = raw expert id).
[[gnu::noinline, gnu::optimize("Os")]] static uint64_t dec_host_exp_base(const DecLayerDesc &ld, uint32_t enc_e) {
    const auto &gd = *(const DecGlobalDesc *)(TT_DEC_L1_LAYERS_ADDR + kDecGlobalOff);
    const uint64_t arena = (uint64_t(gd.host_arena_hi) << 32) | gd.host_arena_lo;
    if (arena == 0u || ld.host_layer_off64 == 0xFFFFFFFFu) {
        return 0ull;
    }
    return arena + (uint64_t(ld.host_layer_off64) << 6) + uint64_t(q38_slot_index(enc_e)) * gd.host_exp_stride;
}

[[gnu::noinline, gnu::optimize("Os")]] static void dec_moe_read_gu_half(const DecLayerDesc &ld, uint32_t enc_e,
                                                                        uint32_t ch, uint32_t dst_l1, uint32_t id) {
    constexpr uint32_t kGuHalfSb = (TT_Q38_DIM * 9u) / 2u;
    if (__builtin_expect(q38_slot_is_miss(enc_e), 0)) {
        const uint64_t eb = dec_host_exp_base(ld, enc_e);
        if (eb != 0ull) noc_read_pcie_async(eb + 368640u + uint64_t(ch) * kGuHalfSb, dst_l1, kGuHalfSb, id);
    } else {
        noc_read_async(g_cfg.dram_coord[ch], ld.moe_gu_half_addr + enc_e * kGuHalfSb, dst_l1, kGuHalfSb, id);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void dec_moe_read_gu_pair(const DecLayerDesc &ld, uint32_t enc_e,
                                                                        uint32_t ch, uint32_t dram_addr, uint32_t off,
                                                                        uint32_t len, uint32_t dst_l1, uint32_t id) {
    constexpr uint32_t kPairBytes = 2u * TT_Q38_DIM * 9u;
    if (__builtin_expect(q38_slot_is_miss(enc_e), 0)) {
        const uint64_t eb = dec_host_exp_base(ld, enc_e);
        if (eb != 0ull) noc_read_pcie_async(eb + uint64_t(ch) * kPairBytes + off, dst_l1, len, id);
    } else {
        noc_read_async(g_cfg.dram_coord[ch], dram_addr + off, dst_l1, len, id);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void dec_moe_read_dn(const DecLayerDesc &ld, uint32_t enc_e, uint32_t ch,
                                                                   uint32_t b_ch, uint32_t blk_per_ch, uint32_t dn_sb,
                                                                   uint32_t dst_l1, uint32_t id) {
    if (__builtin_expect(q38_slot_is_miss(enc_e), 0)) {
        const uint64_t eb = dec_host_exp_base(ld, enc_e);
        if (eb != 0ull) {
            noc_read_pcie_async(eb + 460800u + uint64_t(ch * blk_per_ch + b_ch) * dn_sb, dst_l1, dn_sb, id);
        }
    } else {
        noc_read_async(g_cfg.dram_coord[ch], ld.moe_dn_dram_addr + (enc_e * blk_per_ch + b_ch) * dn_sb, dst_l1, dn_sb,
                       id);
    }
}

// Root: pack optional Chip 0 routing log into TT_DEC_L1_SLOT_ROW_ADDR + 1024 BEFORE mapping top_experts in place.
// Returns true iff Chip 0 packed a route log to be flushed asynchronously during r_swi.
static inline bool moe_root_map_slots(uint32_t slot_row, uint32_t routes_addr, uint32_t layer_idx, uint32_t top_k) {
    if (slot_row != 0u) {
        noc_wait_id(NOC0_BASE, ID_SLOT_ROW);
        FENCE();
    }
    auto *ri = (DecMoeRoutes *)routes_addr;
    const auto *srow = (const uint16_t *)TT_DEC_L1_SLOT_ROW_ADDR;
    const auto &gd = *(const DecGlobalDesc *)(TT_DEC_L1_LAYERS_ADDR + kDecGlobalOff);
    const bool log_it = (g_cfg.chip_idx == 0u && gd.route_log_dram_addr != 0u && layer_idx < TT_Q38_RLOG_LAYERS);
    if (log_it) {
        auto *rl = (uint16_t *)(TT_DEC_L1_SLOT_ROW_ADDR + TT_Q38_SLOT_ROW_BYTES);
        uint32_t n_miss = 0u;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t eid = ri->top_experts[k];
            const uint32_t is_m = (slot_row != 0u && (srow[eid] & TT_Q38_SLOT_MISS)) ? 1u : 0u;
            n_miss += is_m;
            rl[2u + k] = q38_rlog_pack(eid, is_m, 1u);
        }
        rl[0] = uint16_t(top_k);
        rl[1] = uint16_t(n_miss);
        FENCE_L1();
    }
    if (slot_row != 0u) {
        q38_map_slots(ri->top_experts, top_k, srow);
    }
    return log_it;
}

// Delete unused round_exchange_moe_swiglu (replaced by 4-mcast round_gather_equal + local helper NoC self-DMA!).

static inline void moe_prefetch_first(const DecLayerDesc &ld) {
    if (g_cfg.is_lead) {
        return;
    }
    const uint32_t h = g_cfg.helper_idx;
    const uint32_t rtr_s = (q38_moe_n_experts(ld.moe_ek) >> 4) + 1u; // 33 strips at E = 512
    const uint32_t rtr_tasks = (ld.router_wfmt == TT_Q38_WFMT_BF16) ? (rtr_s * 2u) : rtr_s;
    // Prefetch ONLY router strips during GR2 so router has ZERO DRAM contention with sh_gu!
    // (sh_gu reads 460 KB during router compute and finishes 100% hidden before r_rtr!)
    if (h < rtr_tasks) {
        noc_read_async(g_cfg.dram_coord[h & 7u], ld.router_dram_addr + (h >> 3) * ld.router_half_bytes,
                       TT_DEC_L1_W_PREFETCH_ADDR, ld.router_half_bytes, ID_PREFETCH);
    }
}

// Scalar fallback: the top 10 of n_exp logits (selection stays 10 wide; the first top_k are the top-k), softmax over top_k.
[[gnu::noinline]] static void moe_root_select_top10(uint32_t logits_f32_addr, uint32_t out_routes_addr,
                                                    uint32_t out_top[TT_Q38_TOP_K], uint32_t n_exp, uint32_t top_k) {
    float lbuf[TT_Q38_NUM_EXPERTS];
    const auto *src = (const float *)logits_f32_addr;
    for (uint32_t i = 0u; i < n_exp; i += 4u) {
        lbuf[i + 0u] = src[i + 0u];
        lbuf[i + 1u] = src[i + 1u];
        lbuf[i + 2u] = src[i + 2u];
        lbuf[i + 3u] = src[i + 3u];
    }
    const float sg_logit = src[n_exp];

    float top_v[TT_Q38_TOP_K];
    uint32_t top_i[TT_Q38_TOP_K];
    for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
        top_v[k] = -1e30f;
        top_i[k] = 0u;
    }
    for (uint32_t e = 0u; e < n_exp; ++e) {
        const float v = lbuf[e];
        if (v > top_v[TT_Q38_TOP_K - 1u]) {
            uint32_t pos = TT_Q38_TOP_K - 1u;
            while (pos > 0u && v > top_v[pos - 1u]) {
                top_v[pos] = top_v[pos - 1u];
                top_i[pos] = top_i[pos - 1u];
                --pos;
            }
            top_v[pos] = v;
            top_i[pos] = e;
        }
    }
    const float max_l = top_v[0];
    float sum = 0.0f;
    auto *ri = (DecMoeRoutes *)out_routes_addr;
    for (uint32_t k = 0u; k < top_k; ++k) {
        const float w = q38_expf(top_v[k] - max_l);
        ri->top_experts[k] = top_i[k];
        ri->top_weights[k] = w;
        sum += w;
    }
    const float inv = q38_recipf(sum);
    for (uint32_t k = 0u; k < top_k; ++k) {
        ri->top_weights[k] = ri->top_weights[k] * inv;
        if (out_top) {
            out_top[k] = top_i[k];
        }
    }
    for (uint32_t k = top_k; k < TT_Q38_TOP_K; ++k) {
        ri->top_experts[k] = 0u;
        ri->top_weights[k] = 0.0f;
    }
    ri->sh_gate = q38_sigmoid(sg_logit);
}

struct DecRouterCand {
    float val;
    uint32_t idx;
};

// Phase 1 on Root: merge n_grp x 10 candidates (80 at E = 512) into top-10 expert IDs ONLY and return raw top_v/top_i +
// sg_logit! The selection stays 10 wide; the first top_k entries are the top-k routes (the rest of top_experts is zeroed).
// Root immediately multicasts `top_experts[10]` & releases helpers to start routed gate_up,
// then computes the 10 expf() + recipf() + sh_gate sigmoid WHILE helpers run gate_up (0 us on critical path!)!
[[gnu::noinline]] static void moe_root_pick_top80_ids(uint32_t cands_addr, uint32_t out_routes_addr,
                                                      float top_v[TT_Q38_TOP_K], uint32_t top_i[TT_Q38_TOP_K],
                                                      float &sg_logit_out, uint32_t out_top[TT_Q38_TOP_K],
                                                      uint32_t n_grp, uint32_t top_k) {
    const auto *src = (const DecRouterCand *)cands_addr;
    sg_logit_out = *(const float *)(cands_addr + n_grp * 10u * sizeof(DecRouterCand));
    // Group 0 is already sorted descending -> seed local LDM arrays directly (no aliasing with output pointers)!
    float lv[TT_Q38_TOP_K];
    uint32_t li[TT_Q38_TOP_K];
    for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
        lv[k] = src[k].val;
        li[k] = src[k].idx;
    }
    float v9 = lv[TT_Q38_TOP_K - 1u];
    uint32_t i9 = li[TT_Q38_TOP_K - 1u];
    for (uint32_t g = 1u; g < n_grp; ++g) {
        const DecRouterCand *gp = src + g * 10u;
        for (uint32_t j = 0u; j < 10u; ++j) {
            const float v = gp[j].val;
            if (v < v9) {
                break; // Group candidates are sorted descending -> early exit skips ~80% of items!
            }
            const uint32_t e = gp[j].idx;
            if (v > v9 || (v == v9 && e < i9)) {
                uint32_t pos = TT_Q38_TOP_K - 1u;
                while (pos > 0u && (v > lv[pos - 1u] || (v == lv[pos - 1u] && e < li[pos - 1u]))) {
                    lv[pos] = lv[pos - 1u];
                    li[pos] = li[pos - 1u];
                    --pos;
                }
                lv[pos] = v;
                li[pos] = e;
                v9 = lv[TT_Q38_TOP_K - 1u];
                i9 = li[TT_Q38_TOP_K - 1u];
            }
        }
    }
    auto *ri = (DecMoeRoutes *)out_routes_addr;
    for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
        top_v[k] = lv[k];
        top_i[k] = li[k];
        ri->top_experts[k] = (k < top_k) ? li[k] : 0u;
        if (out_top && k < top_k) {
            out_top[k] = li[k];
        }
    }
}

[[gnu::noinline]] static void moe_root_finish_weights(const float top_v[TT_Q38_TOP_K], float sg_logit,
                                                      uint32_t out_routes_addr, uint32_t top_k) {
    const float max_l = top_v[0];
    float sum = 0.0f;
    auto *ri = (DecMoeRoutes *)out_routes_addr;
    for (uint32_t k = 0u; k < top_k; ++k) {
        const float w = q38_expf(top_v[k] - max_l);
        ri->top_weights[k] = w;
        sum += w;
    }
    const float inv = q38_recipf(sum);
    for (uint32_t k = 0u; k < top_k; ++k) {
        ri->top_weights[k] = ri->top_weights[k] * inv;
    }
    for (uint32_t k = top_k; k < TT_Q38_TOP_K; ++k) {
        ri->top_weights[k] = 0.0f;
    }
    ri->sh_gate = q38_sigmoid(sg_logit);
}

[[gnu::noinline]] static void run_moe_step(const DecLayerDesc &ld, bool prefetched_rtr,
                                           uint32_t out_top[TT_Q38_TOP_K], const DecGrDesc *next_gr = nullptr) {
    const uint32_t r_rtr = ++g_round;
    const uint32_t r_wts = ++g_round;
    const uint32_t r_swi = ++g_round;
    const uint32_t r_dn = ++g_round;
    const uint32_t blocks = 160u / g_cfg.num_chips;
    const uint32_t dn_k = g_cfg.num_chips * TT_Q38_MOE_INTER_CHIP; // 640 (4ch) or 160 (1ch)
    const uint32_t dn_k_tiles = dn_k / 16u;
    const uint32_t dn_bfp4_sb = (dn_k * 9u + 63u) & ~63u; // 5760 B (4ch) or 1472 B (1ch)
    constexpr uint32_t kRoutesOff = 0x3C00u;              // inside SUB_BUF above 14080 B SwiGLU!
    const bool par_top10 = (g_cfg.num_helpers >= 64u && (g_cfg.num_helpers % 8u) == 0u);
    // Runtime E and K (Q-L B1b): E/16 router strips of 16 experts + 1 shared-gate strip, n_grp groups of 4 strips (64
    // experts, >= 10 candidates each); (K + 1) x 10 SwiGLU pieces a chip (K routes + the shared expert).
    const uint32_t n_exp = q38_moe_n_experts(ld.moe_ek); // 512
    const uint32_t top_k = q38_moe_top_k(ld.moe_ek);     // 10
    const uint32_t n_exp_s = n_exp >> 4;                 // 32
    const uint32_t rtr_s = n_exp_s + 1u;                 // 33
    const uint32_t n_grp = n_exp >> 6;                   // 8

    if (g_cfg.is_lead) {
        if (g_cfg.core_idx == 0u) {
            // This layer's expert slot row, read behind the router (the top-10 maps through it).
            const uint32_t slot_row = q38_slot_row_addr(ld.moe_slot_tab_addr, ld.moe_slot_gen_stride, g_expert_gen);
            if (slot_row != 0u) {
                noc_read_async(g_cfg.dram_coord[0], slot_row, TT_DEC_L1_SLOT_ROW_ADDR, TT_Q38_SLOT_ROW_BYTES,
                               ID_SLOT_ROW);
            }
            const uint32_t layer_idx = uint32_t(&ld - (const DecLayerDesc *)TT_DEC_L1_LAYERS_ADDR);
            bool wrote_rlog = false;
            if (par_top10) {
                round_collect(n_grp + 1u, r_rtr);
                float tv[TT_Q38_TOP_K];
                uint32_t ti[TT_Q38_TOP_K];
                float sg_logit = 0.0f;
                moe_root_pick_top80_ids(TT_DEC_L1_ROUND_STAGE_ADDR, TT_DEC_L1_SUB_BUF_ADDR + kRoutesOff, tv, ti,
                                        sg_logit, out_top, n_grp, top_k);
                const bool log_it =
                    moe_root_map_slots(slot_row, TT_DEC_L1_SUB_BUF_ADDR + kRoutesOff, layer_idx, top_k);
                // Release top_experts[10] IMMEDIATELY so all 100 helpers start routed gate_up right away!
                mcast_all_src_dst(TT_DEC_L1_SUB_BUF_ADDR + kRoutesOff, TT_DEC_L1_SUB_BUF_ADDR + kRoutesOff, 48u);
                round_release(r_rtr);
                // Compute softmax expf() + sh_gate sigmoid WHILE helpers run routed gate_up (0 us critical path)!
                moe_root_finish_weights(tv, sg_logit, TT_DEC_L1_SUB_BUF_ADDR + kRoutesOff, top_k);
                mcast_all_src_dst(TT_DEC_L1_SUB_BUF_ADDR + kRoutesOff, TT_DEC_L1_SUB_BUF_ADDR + kRoutesOff,
                                  sizeof(DecMoeRoutes));
                round_release(r_wts);
                if (log_it) {
                    const auto &gd = *(const DecGlobalDesc *)(TT_DEC_L1_LAYERS_ADDR + kDecGlobalOff);
                    noc_write_async(g_cfg.dram_coord[0],
                                    gd.route_log_dram_addr + layer_idx * TT_Q38_RLOG_STRIDE_SMALL,
                                    TT_DEC_L1_SLOT_ROW_ADDR + TT_Q38_SLOT_ROW_BYTES, 64u, ID_SLOT_ROW);
                    wrote_rlog = true;
                }
            } else {
                round_collect(rtr_s, r_rtr);
                moe_root_select_top10(TT_DEC_L1_ROUND_STAGE_ADDR, TT_DEC_L1_SUB_BUF_ADDR + kRoutesOff, out_top, n_exp,
                                      top_k);
                const bool log_it =
                    moe_root_map_slots(slot_row, TT_DEC_L1_SUB_BUF_ADDR + kRoutesOff, layer_idx, top_k);
                mcast_all_src_dst(TT_DEC_L1_SUB_BUF_ADDR + kRoutesOff, TT_DEC_L1_SUB_BUF_ADDR + kRoutesOff,
                                  sizeof(DecMoeRoutes));
                round_release(r_wts);
                if (log_it) {
                    const auto &gd = *(const DecGlobalDesc *)(TT_DEC_L1_LAYERS_ADDR + kDecGlobalOff);
                    noc_write_async(g_cfg.dram_coord[0],
                                    gd.route_log_dram_addr + layer_idx * TT_Q38_RLOG_STRIDE_SMALL,
                                    TT_DEC_L1_SLOT_ROW_ADDR + TT_Q38_SLOT_ROW_BYTES, 64u, ID_SLOT_ROW);
                    wrote_rlog = true;
                }
            }

            // Global Round 7: (K + 1) x 10 SwiGLU pieces (110 = 3520 B/chip at K = 10 -> 4 single multicasts vs 44!)
            // Each MoE down helper gathers only its 5-6 experts locally via 0.2 us NoC self-DMA!
            round_gather_equal((top_k + 1u) * 10u, TT_DEC_L1_SUB_BUF_ADDR, (top_k + 1u) * 320u, r_swi);

            // Global Round 8: 40 down blocks x 32 B = 1280 B/chip -> 5120 B at X_ACT!
            round_gather_equal(blocks, TT_DEC_L1_X_ACT_ADDR, blocks * 32u, r_dn);
            wait_round(r_dn);
            if (wrote_rlog) {
                noc_wait_id(NOC0_BASE, ID_SLOT_ROW);
            }
        } else {
            wait_round(r_dn);
        }
        return;
    }

    const uint32_t h = g_cfg.helper_idx;
    const uint32_t nh = g_cfg.num_helpers;
    const bool by_ch = (nh >= 64u && (nh % 8u) == 0u);
    const uint32_t sub_cnt = nh >> 3;
    const bool full_rtr = (ld.router_wfmt != TT_Q38_WFMT_BF16);
    const uint32_t grp_stride = full_rtr ? 4u : 8u;
    const uint32_t sh_base = (nh >= 112u) ? 92u : 66u;

    // 1. Fused rtr_s-strip router (33 full K=2560 strips for BFP4/BFP8 -> ZERO half-handoff; 66 halves for BF16)
    //    OVERLAPPED with 20 shared gate_up strips on idle helpers 92..111!
    const uint32_t rtr_parts = TT_DEC_L1_SCRATCH_ADDR + 0x4000u;
    const uint32_t grp_buf = rtr_parts + 0x2000u;
    if (full_rtr) {
        for (uint32_t s = h; s < rtr_s; s += nh) {
            uint32_t stage = TT_DEC_L1_W_STAGE_ADDR;
            if (s == h && prefetched_rtr) {
                noc_wait_id(NOC0_BASE, ID_PREFETCH);
                stage = TT_DEC_L1_W_PREFETCH_ADDR;
            } else {
                noc_read_async(g_cfg.dram_coord[s & 7u], ld.router_dram_addr + (s >> 3) * ld.router_half_bytes, stage,
                               ld.router_half_bytes, 0u);
                noc_wait_id(NOC0_BASE, 0u);
            }
            mvmul_setup_row1(ld.router_wfmt, TT_Q38_DIM / 16u, TT_DEC_L1_X_ACT_ADDR, true);
            const uint32_t out64 = TT_DEC_L1_SCRATCH_ADDR + (s / nh) * 64u;
            mvmul_strip_row1<false>(stage, out64, TT_Q38_DIM / 16u, ld.router_wfmt);
            if (!par_top10) {
                round_contribute(out64, TT_DEC_L1_ROUND_STAGE_ADDR + s * 64u, (s < n_exp_s) ? 64u : 16u, s, r_rtr);
            } else if (s == n_exp_s) {
                round_contribute(out64, TT_DEC_L1_ROUND_STAGE_ADDR + n_grp * 10u * sizeof(DecRouterCand), 16u, n_grp,
                                 r_rtr);
            } else {
                const uint32_t g = s >> 2;
                const uint32_t ls = s & 3u;
                const uint32_t grp_h = g * 4u;
                if (ls != 0u) {
                    post_sequenced(g_cfg.helper_coords[grp_h], grp_buf + ls * 64u, out64, 64u,
                                   TT_DEC_L1_HANDOFF_ADDR + (96u + ls) * 16u, r_rtr);
                }
            }
        }
    } else {
        for (uint32_t t = h; t < rtr_s * 2u; t += nh) {
            const uint32_t s = t >> 1;
            const uint32_t half = t & 1u;
            uint32_t stage = TT_DEC_L1_W_STAGE_ADDR;
            if (t == h && prefetched_rtr) {
                noc_wait_id(NOC0_BASE, ID_PREFETCH);
                stage = TT_DEC_L1_W_PREFETCH_ADDR;
            } else {
                noc_read_async(g_cfg.dram_coord[t & 7u], ld.router_dram_addr + (t >> 3) * ld.router_half_bytes, stage,
                               ld.router_half_bytes, 0u);
                noc_wait_id(NOC0_BASE, 0u);
            }
            mvmul_setup_row1(ld.router_wfmt, 80u, TT_DEC_L1_X_ACT_ADDR + half * 2560u, true);
            const uint32_t out_tmp = TT_DEC_L1_SCRATCH_ADDR + (t / nh) * 64u;
            mvmul_strip_row1<true>(stage, out_tmp, 80u, ld.router_wfmt);
            const uint32_t owner_h = (s * 2u) % nh;
            const uint32_t dst_p = rtr_parts + (s * 2u + half) * 64u;
            if (owner_h == h) {
                auto *dp = (float *)dst_p;
                const auto *sp = (const float *)out_tmp;
                for (uint32_t i = 0u; i < 16u; ++i) {
                    dp[i] = sp[i];
                }
            } else {
                post_sequenced(g_cfg.helper_coords[owner_h], dst_p, out_tmp, 64u, TT_DEC_L1_HANDOFF_ADDR + s * 16u,
                               r_rtr);
            }
        }
        for (uint32_t s = 0u; s < rtr_s; ++s) {
            if (((s * 2u) % nh) != h) {
                continue;
            }
            if (((s * 2u + 1u) % nh) != h) {
                wait_exact(TT_DEC_L1_HANDOFF_ADDR + s * 16u, r_rtr);
            }
            const auto *p0 = (const float *)(rtr_parts + (s * 2u) * 64u);
            const auto *p1 = (const float *)(rtr_parts + (s * 2u + 1u) * 64u);
            const uint32_t out64 = TT_DEC_L1_SCRATCH_ADDR + 0x1000u + (s / nh) * 64u;
            auto *op = (float *)out64;
            for (uint32_t i = 0u; i < 16u; ++i) {
                op[i] = p0[i] + p1[i];
            }
            if (!par_top10) {
                round_contribute(out64, TT_DEC_L1_ROUND_STAGE_ADDR + s * 64u, (s < n_exp_s) ? 64u : 16u, s, r_rtr);
            } else if (s == n_exp_s) {
                round_contribute(out64, TT_DEC_L1_ROUND_STAGE_ADDR + n_grp * 10u * sizeof(DecRouterCand), 16u, n_grp,
                                 r_rtr);
            } else {
                const uint32_t g = s >> 2;
                const uint32_t ls = s & 3u;
                const uint32_t grp_h = g * 8u;
                if (ls == 0u) {
                    auto *gp = (float *)grp_buf;
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        gp[i] = op[i];
                    }
                } else {
                    post_sequenced(g_cfg.helper_coords[grp_h], grp_buf + ls * 64u, out64, 64u,
                                   TT_DEC_L1_HANDOFF_ADDR + (96u + ls) * 16u, r_rtr);
                }
            }
        }
    }
    // n_grp (8) Group Leaders process ls=0 IMMEDIATELY (while ls=1..3 are still in flight -> zero grp_buf double-bounce!)
    // and process ls=1..3 in arrival order!
    if (par_top10 && h < n_grp * grp_stride && (h % grp_stride) == 0u) {
        const uint32_t g = h / grp_stride;
        float tv[TT_Q38_TOP_K];
        uint32_t ti[TT_Q38_TOP_K];
        for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
            tv[k] = -1e30f;
            ti[k] = 0u;
        }
        float tv9 = -1e30f;
        const uint32_t e0 = g * 64u;
        auto push16 = [&](const float *sp, uint32_t base_e) {
            float b16[16];
            for (uint32_t i = 0u; i < 16u; i += 4u) {
                b16[i + 0u] = sp[i + 0u];
                b16[i + 1u] = sp[i + 1u];
                b16[i + 2u] = sp[i + 2u];
                b16[i + 3u] = sp[i + 3u];
            }
            for (uint32_t i = 0u; i < 16u; ++i) {
                const float v = b16[i];
                if (v > tv9) {
                    uint32_t pos = TT_Q38_TOP_K - 1u;
                    while (pos > 0u && v > tv[pos - 1u]) {
                        tv[pos] = tv[pos - 1u];
                        ti[pos] = ti[pos - 1u];
                        --pos;
                    }
                    tv[pos] = v;
                    ti[pos] = base_e + i;
                    tv9 = tv[TT_Q38_TOP_K - 1u];
                }
            }
        };
        push16((const float *)(full_rtr ? TT_DEC_L1_SCRATCH_ADDR : grp_buf), e0);
        for (uint32_t ls = 1u; ls < 4u; ++ls) {
            wait_exact(TT_DEC_L1_HANDOFF_ADDR + (96u + ls) * 16u, r_rtr);
            push16((const float *)(grp_buf + ls * 64u), e0 + ls * 16u);
        }
        const uint32_t out80 = TT_DEC_L1_SCRATCH_ADDR + 0x1800u;
        auto *cp = (DecRouterCand *)out80;
        for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
            cp[k] = {tv[k], ti[k]};
        }
        round_contribute(out80, TT_DEC_L1_ROUND_STAGE_ADDR + g * 10u * sizeof(DecRouterCand),
                         10u * sizeof(DecRouterCand), g, r_rtr);
    }

    // Shared expert gate_up (10 gate+up pairs = 20 strips), assigned to helpers (sh_base+ss)%nh (92..111 on silicon)!
    // Fired at start of MoE (not during GR2!) so router 0..32 has zero DRAM contention; finishes hidden under router!
    const uint32_t sh_buf = TT_DEC_L1_EXTRA_ADDR; // 20 x 64 B = 1280 B
    for (uint32_t ss = 0u; ss < 20u; ++ss) {
        if (((sh_base + ss) % nh) != h) {
            continue;
        }
        const uint32_t stage = TT_DEC_L1_W_STAGE_ADDR;
        noc_read_async(g_cfg.dram_coord[ss & 7u], ld.sh_gu_dram_addr + (ss >> 3) * ld.sh_gu_strip_bytes, stage,
                       ld.sh_gu_strip_bytes, 0u);
        noc_wait_id(NOC0_BASE, 0u);
        mvmul_setup_row1(ld.sh_gu_wfmt, TT_Q38_DIM / 16u, TT_DEC_L1_X_ACT_ADDR, true);
        const uint32_t out_s = sh_buf + ss * 64u;
        mvmul_strip_row1<false>(stage, out_s, TT_Q38_DIM / 16u, ld.sh_gu_wfmt);
        if (ss >= 10u) {
            const uint32_t g_owner = (sh_base + (ss - 10u)) % nh;
            if (g_owner != h) {
                post_sequenced(g_cfg.helper_coords[g_owner], sh_buf + ss * 64u, out_s, 64u,
                               TT_DEC_L1_HANDOFF_ADDR + (64u + ss) * 16u, r_rtr);
            }
        }
    }
    wait_round(r_rtr);

    // 2. Routed gate_up: either Track 1 bijective full pairs OR Track 2 single-copy 0%-skew half-K (s=8,9)!
    const auto *ri = (const DecMoeRoutes *)(TT_DEC_L1_SUB_BUF_ADDR + kRoutesOff);
    constexpr uint32_t kGuSb = TT_Q38_DIM * 9u; // 23,040 B
    constexpr uint32_t kGuHalfSb = kGuSb / 2u;  // 11,520 B (80 K-tiles)
    constexpr uint32_t kPairBytes = 2u * kGuSb; // 46,080 B
    const bool use_half_gu = (ld.moe_gu_half_addr != 0u);
    uint32_t my_p[32], my_ch[32], my_dram[32], my_e[32], my_cnt = 0u;
    uint32_t my_hk[TT_Q38_TOP_K], my_hcnt = 0u;
    const bool fast_half_gu = (use_half_gu && by_ch && sub_cnt >= 14u);
    if (fast_half_gu) {
        const uint32_t ch = h & 7u;
        const uint32_t sub = h >> 3;
        if (sub < top_k) {
            my_p[0] = sub * 10u + ch;
            my_ch[0] = ch;
            my_e[0] = ri->top_experts[sub];
            my_dram[0] = ld.moe_gu_dram_addr + my_e[0] * kPairBytes;
            my_cnt = 1u;
        } else {
            const uint32_t hs = sub - top_k;
            const uint32_t hstep = sub_cnt - top_k;
            for (uint32_t k = hs; k < top_k; k += hstep) {
                my_hk[my_hcnt++] = k;
            }
        }
    } else if (use_half_gu) {
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t e = ri->top_experts[k];
            for (uint32_t s = 0u; s < 8u; ++s) {
                if (((k * 10u + s) % nh) == h) {
                    my_p[my_cnt] = k * 10u + s;
                    my_ch[my_cnt] = s;
                    my_e[my_cnt] = e;
                    my_dram[my_cnt] = ld.moe_gu_dram_addr + e * kPairBytes;
                    ++my_cnt;
                }
            }
        }
    } else if (by_ch) {
        const uint32_t ch = h & 7u;
        const uint32_t sub = h >> 3;
        uint32_t seen = 0u;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t e = ri->top_experts[k];
            const uint32_t r = e & 7u;
            const uint32_t s0 = (ch - r * 3u) & 7u;
            const uint32_t base_slot = (e >> 3) * 10u;
            if ((seen++ % sub_cnt) == sub) {
                my_p[my_cnt] = k * 10u + s0;
                my_ch[my_cnt] = ch;
                my_e[my_cnt] = e;
                my_dram[my_cnt] = ld.moe_gu_dram_addr + (base_slot + r) * kPairBytes;
                ++my_cnt;
            }
            if (s0 == 0u) {
                if ((seen++ % sub_cnt) == sub) {
                    my_p[my_cnt] = k * 10u + 8u;
                    my_ch[my_cnt] = ch;
                    my_e[my_cnt] = e;
                    my_dram[my_cnt] = ld.moe_gu_dram_addr + (base_slot + 8u) * kPairBytes;
                    ++my_cnt;
                }
            } else if (s0 == 1u) {
                if ((seen++ % sub_cnt) == sub) {
                    my_p[my_cnt] = k * 10u + 9u;
                    my_ch[my_cnt] = ch;
                    my_e[my_cnt] = e;
                    my_dram[my_cnt] = ld.moe_gu_dram_addr + (base_slot + 9u) * kPairBytes;
                    ++my_cnt;
                }
            }
        }
    } else {
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t e = ri->top_experts[k];
            const uint32_t r = e & 7u;
            const uint32_t base_slot = (e >> 3) * 10u;
            for (uint32_t s = 0u; s < 10u; ++s) {
                if (((k * 10u + s) % nh) == h) {
                    my_p[my_cnt] = k * 10u + s;
                    my_ch[my_cnt] = (r * 3u + s) & 7u;
                    my_e[my_cnt] = e;
                    my_dram[my_cnt] = ld.moe_gu_dram_addr + (base_slot + ((s < 8u) ? r : s)) * kPairBytes;
                    ++my_cnt;
                }
            }
        }
    }
    // Kick off routed gate_up reads FIRST (before sh_gu wait_round(r_wts) so DRAM/PCIe is 100% overlapped)!
    if (my_hcnt > 0u) {
        const uint32_t ch = h & 7u;
        for (uint32_t i = 0u; i < my_hcnt; ++i) {
            dec_moe_read_gu_half(ld, ri->top_experts[my_hk[i]], ch, TT_DEC_L1_W_STAGE_ADDR + i * kGuHalfSb, 6u + i);
        }
    } else if (my_cnt == 1u) {
        dec_moe_read_gu_pair(ld, my_e[0], my_ch[0], my_dram[0], 0u, kGuSb, TT_DEC_L1_W_STAGE_ADDR, 0u);
        dec_moe_read_gu_pair(ld, my_e[0], my_ch[0], my_dram[0], kGuSb, kGuSb,
                             TT_DEC_L1_W_STAGE_ADDR + TT_DEC_W_SLOT_STRIDE, 1u);
    } else if (my_cnt > 1u) {
        for (uint32_t i = 0u; i < 2u; ++i) {
            dec_moe_read_gu_pair(ld, my_e[i], my_ch[i], my_dram[i], 0u, kPairBytes,
                                 TT_DEC_L1_W_STAGE_ADDR + (i & 1u) * TT_DEC_W_SLOT_STRIDE, i & 1u);
        }
    }
    // Shared expert SFPU SwiGLU runs on helpers sh_base..sh_base+9 WHILE routed gate_up DRAM reads are in flight!
    if ((nh >= 112u && h >= sh_base && h < sh_base + 10u) || nh < 112u) {
        bool has_sh = false;
        for (uint32_t s = 0u; s < 10u; ++s) {
            if (((sh_base + s) % nh) == h) {
                has_sh = true;
                break;
            }
        }
        if (has_sh) {
            wait_round(r_wts);
            const float sg = ri->sh_gate;
            for (uint32_t s = 0u; s < 10u; ++s) {
                if (((sh_base + s) % nh) != h) {
                    continue;
                }
                if (((sh_base + 10u + s) % nh) != h) {
                    wait_exact(TT_DEC_L1_HANDOFF_ADDR + (64u + 10u + s) * 16u, r_rtr);
                }
                const auto *up = (const float *)(sh_buf + (10u + s) * 64u);
                const uint32_t u_sc = sh_buf + 0x1800u;
                auto *us = (float *)u_sc;
                for (uint32_t l = 0u; l < 16u; ++l) {
                    us[l] = up[l] * sg;
                }
                const uint32_t out32 = sh_buf + 0x1000u + s * 32u;
                sfpu_silu_mul_16_bf16(sh_buf + s * 64u, u_sc, 1.0f, out32);
                round_contribute(out32, TT_DEC_L1_ROUND_STAGE_ADDR + (top_k * 10u + s) * 32u, 32u, top_k * 10u + s,
                                 r_swi);
            }
        }
    }
    if (my_hcnt > 0u) {
        const uint32_t ch = h & 7u, sub = h >> 3, s_h = 8u + (ch >> 2), role = ch & 3u;
        const uint32_t owner_h = (sub << 3) | ((ch & 4u) | 3u);
        const uint32_t x_addr = TT_DEC_L1_X_ACT_ADDR + (role & 1u) * 2560u;
        const uint32_t recv_base = TT_DEC_L1_SCRATCH_ADDR + 0x08000u;
        mvmul_setup_row1(TT_Q38_WFMT_BFP4, 80u, x_addr, true);
        for (uint32_t i = 0u; i < my_hcnt; ++i) {
            const uint32_t k = my_hk[i];
            const uint32_t out_i = TT_DEC_L1_SCRATCH_ADDR + i * 64u;
            noc_wait_id(NOC0_BASE, 6u + i);
            mvmul_strip_row1<false>(TT_DEC_L1_W_STAGE_ADDR + i * kGuHalfSb, out_i, 80u, TT_Q38_WFMT_BFP4);
            if (role != 3u) {
                post_sequenced(g_cfg.helper_coords[owner_h], recv_base + (k * 4u + role) * 64u, out_i, 64u,
                               TT_DEC_L1_HANDOFF_ADDR + (k * 4u + role) * 16u, r_swi);
            }
        }
        if (role == 3u) {
            for (uint32_t i = 0u; i < my_hcnt; ++i) {
                const uint32_t k = my_hk[i];
                for (uint32_t r_src = 0u; r_src < 3u; ++r_src) {
                    wait_exact(TT_DEC_L1_HANDOFF_ADDR + (k * 4u + r_src) * 16u, r_swi);
                }
                const auto *p0 = (const float *)(recv_base + (k * 4u + 0u) * 64u);
                const auto *p1 = (const float *)(recv_base + (k * 4u + 1u) * 64u);
                const auto *p2 = (const float *)(recv_base + (k * 4u + 2u) * 64u);
                const auto *p3 = (const float *)(TT_DEC_L1_SCRATCH_ADDR + i * 64u);
                auto *gs = (float *)(TT_DEC_L1_SCRATCH_ADDR + 0x02000u);
                auto *us = (float *)(TT_DEC_L1_SCRATCH_ADDR + 0x02040u);
                for (uint32_t l = 0u; l < 16u; ++l) {
                    gs[l] = p0[l] + p1[l];
                    us[l] = p2[l] + p3[l];
                }
                FENCE_L1();
                const uint32_t sw_out = TT_DEC_L1_SCRATCH_ADDR + 0x03000u + i * 32u;
                sfpu_silu_mul_16_bf16(TT_DEC_L1_SCRATCH_ADDR + 0x02000u, TT_DEC_L1_SCRATCH_ADDR + 0x02040u, 1.0f,
                                      sw_out);
                round_contribute(sw_out, TT_DEC_L1_ROUND_STAGE_ADDR + (k * 10u + s_h) * 32u, 32u, k * 10u + s_h, r_swi);
            }
        }
    }
    if (my_cnt > 0u) {
        if (my_cnt == 1u) {
            mvmul_setup_row1(TT_Q38_WFMT_BFP4, TT_Q38_DIM / 16u, TT_DEC_L1_X_ACT_ADDR, true);
            const uint32_t g_out = TT_DEC_L1_SCRATCH_ADDR;
            const uint32_t u_out = TT_DEC_L1_SCRATCH_ADDR + 64u;
            noc_wait_id(NOC0_BASE, 0u);
            mvmul_strip_row1<false>(TT_DEC_L1_W_STAGE_ADDR, g_out, TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP4);
            noc_wait_id(NOC0_BASE, 1u);
            mvmul_strip_row1<false>(TT_DEC_L1_W_STAGE_ADDR + TT_DEC_W_SLOT_STRIDE, u_out, TT_Q38_DIM / 16u,
                                    TT_Q38_WFMT_BFP4);
            const uint32_t sw_out = TT_DEC_L1_SCRATCH_ADDR + 0x1000u;
            sfpu_silu_mul_16_bf16(g_out, u_out, 1.0f, sw_out);
            round_contribute(sw_out, TT_DEC_L1_ROUND_STAGE_ADDR + my_p[0] * 32u, 32u, my_p[0], r_swi);
        } else {
            mvmul_setup_row1(TT_Q38_WFMT_BFP4, TT_Q38_DIM / 16u, TT_DEC_L1_X_ACT_ADDR, true);
            for (uint32_t i = 0u; i < my_cnt; ++i) {
                const uint32_t slot = i & 1u;
                noc_wait_id(NOC0_BASE, slot);
                const uint32_t stg = TT_DEC_L1_W_STAGE_ADDR + slot * TT_DEC_W_SLOT_STRIDE;
                const uint32_t g_out = TT_DEC_L1_SCRATCH_ADDR;
                const uint32_t u_out = TT_DEC_L1_SCRATCH_ADDR + 64u;
                mvmul_strip_row1<false>(stg, g_out, TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP4);
                mvmul_strip_row1<false>(stg + kGuSb, u_out, TT_Q38_DIM / 16u, TT_Q38_WFMT_BFP4);
                if (i + 2u < my_cnt) {
                    dec_moe_read_gu_pair(ld, my_e[i + 2u], my_ch[i + 2u], my_dram[i + 2u], 0u, kPairBytes, stg, slot);
                }
                const uint32_t sw_out = TT_DEC_L1_SCRATCH_ADDR + 0x1000u + i * 32u;
                sfpu_silu_mul_16_bf16(g_out, u_out, 1.0f, sw_out);
                if (i + 1u < my_cnt) {
                    mvmul_setup_row1(TT_Q38_WFMT_BFP4, TT_Q38_DIM / 16u, TT_DEC_L1_X_ACT_ADDR, true);
                }
                round_contribute(sw_out, TT_DEC_L1_ROUND_STAGE_ADDR + my_p[i] * 32u, 32u, my_p[i], r_swi);
            }
        }
    }
    if (use_half_gu && !fast_half_gu) {
        // ttsim / harvested non-112h fallback for s=8,9 half-K strips
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t e = ri->top_experts[k];
            for (uint32_t s = 8u; s < 10u; ++s) {
                if (((k * 10u + s) % nh) != h) continue;
                const uint32_t base_ch = (s - 8u) * 4u;
                for (uint32_t r_i = 0u; r_i < 4u; ++r_i) {
                    dec_moe_read_gu_half(ld, e, base_ch + r_i, TT_DEC_L1_W_STAGE_ADDR + r_i * kGuHalfSb, 6u + r_i);
                }
                for (uint32_t r_i = 0u; r_i < 4u; ++r_i) {
                    noc_wait_id(NOC0_BASE, 6u + r_i);
                    mvmul_setup_row1(TT_Q38_WFMT_BFP4, 80u, TT_DEC_L1_X_ACT_ADDR + (r_i & 1u) * 2560u, true);
                    mvmul_strip_row1<false>(TT_DEC_L1_W_STAGE_ADDR + r_i * kGuHalfSb,
                                            TT_DEC_L1_SCRATCH_ADDR + r_i * 64u, 80u, TT_Q38_WFMT_BFP4);
                }
                const auto *p0 = (const float *)(TT_DEC_L1_SCRATCH_ADDR + 0u);
                const auto *p1 = (const float *)(TT_DEC_L1_SCRATCH_ADDR + 64u);
                const auto *p2 = (const float *)(TT_DEC_L1_SCRATCH_ADDR + 128u);
                const auto *p3 = (const float *)(TT_DEC_L1_SCRATCH_ADDR + 192u);
                auto *gs = (float *)(TT_DEC_L1_SCRATCH_ADDR + 256u);
                auto *us = (float *)(TT_DEC_L1_SCRATCH_ADDR + 320u);
                for (uint32_t l = 0u; l < 16u; ++l) {
                    gs[l] = p0[l] + p1[l];
                    us[l] = p2[l] + p3[l];
                }
                FENCE_L1();
                const uint32_t sw_out = TT_DEC_L1_SCRATCH_ADDR + 0x2000u + (k * 2u + s - 8u) * 32u;
                sfpu_silu_mul_16_bf16(TT_DEC_L1_SCRATCH_ADDR + 256u, TT_DEC_L1_SCRATCH_ADDR + 320u, 1.0f, sw_out);
                round_contribute(sw_out, TT_DEC_L1_ROUND_STAGE_ADDR + (k * 10u + s) * 32u, 32u, k * 10u + s, r_swi);
            }
        }
    }

    // Down split (Q-L B1b): half 0 sums routes [0, k_split), half 1 sums routes [k_split, K) and then the shared expert
    // (its item j == nr1_r). k_split = (K + 2) / 2 keeps 6 | 4 + shared at K = 10 (the same FP32 sums), 1 | 0 + shared at
    // K = 1; half 0 never holds more than 6 items, half 1 never more than 5.
    const uint32_t k_split = (top_k > 1u) ? ((top_k + 2u) >> 1) : 1u;
    const uint32_t nr1_r = top_k - k_split;

    // Overlap first 2 (3 on half==0!) MoE down strips with Global Round 7 (r_swi, 3.7 us FREE DRAM)!
    const uint32_t blk_per_ch = (blocks + 7u) / 8u;
    const bool prefetched_dn = (by_ch && blocks == 40u && h < 80u);
    if (prefetched_dn) {
        const uint32_t half = (h >= 40u) ? 1u : 0u;
        const uint32_t q = (h - half * 40u) >> 3;
        const uint32_t ch = h & 7u;
        const uint32_t k0 = (half == 0u) ? 0u : k_split;
        const uint32_t nr = (half == 0u) ? k_split : (nr1_r + 1u);
        for (uint32_t j = 0u; j < 2u && j < nr; ++j) {
            const uint32_t dst_j = TT_DEC_L1_W_STAGE_ADDR + j * TT_DEC_W_SLOT_STRIDE;
            if (half == 1u && j == nr1_r) {
                noc_read_async(g_cfg.dram_coord[ch], ld.sh_dn_dram_addr + q * ld.sh_dn_strip_bytes, dst_j,
                               ld.sh_dn_strip_bytes, j);
            } else {
                dec_moe_read_dn(ld, ri->top_experts[k0 + j], ch, q, blk_per_ch, dn_bfp4_sb, dst_j, j);
            }
        }
        if (half == 0u && nr >= 3u) {
            dec_moe_read_dn(ld, ri->top_experts[2u], ch, q, blk_per_ch, dn_bfp4_sb, TT_DEC_L1_W_PREFETCH_ADDR,
                            ID_PREFETCH);
        }
    }
    wait_round(r_swi);

    // 3. MoE down_proj: 40 blocks/chip (160 on 1-chip) x 2 expert-halves; half 1 pipelines sh_dn directly into loop!
    //    SUB_BUF holds [chip c][expert k][320 B] (K + 1 experts a chip, the shared one last); gather ONLY our 5-6 experts
    //    into EXTRA_ADDR via NoC self-DMA (~0.2 us)!
    const uint32_t chip_x_stride = (top_k + 1u) * 320u; // 3520 B at K = 10
    const uint32_t dn_parts = TT_DEC_L1_SCRATCH_ADDR + 0x4000u;
    const uint32_t exp_stride = dn_k * 2u; // 1280 B (4ch) or 320 B (1ch)
    const uint32_t local_x_base = TT_DEC_L1_EXTRA_ADDR;
    const bool need_gather_x = (g_cfg.num_chips > 1u);
    for (uint32_t b0 = 0u; b0 < blocks; b0 += 80u) {
        const uint32_t b1 = (b0 + 80u < blocks) ? (b0 + 80u) : blocks;
        const uint32_t seq_tag = r_dn + (b0 ? 0x100000u : 0u);
        for (uint32_t blk = b0; blk < b1; ++blk) {
            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t ch = blk & 7u;
                const uint32_t task_h = by_ch ? ((half * 5u + (blk >> 3)) * 8u + ch) : ((blk * 2u + half) % nh);
                if (task_h != h) {
                    continue;
                }
                const uint32_t k0 = (half == 0u) ? 0u : k_split;
                // half 1: nr1_r routed (j < nr1_r) + 1 pipelined shared (j == nr1_r); 4 + 1 at K = 10!
                const uint32_t nr = (half == 0u) ? k_split : (nr1_r + 1u);
                const uint32_t sh_j = (half == 1u) ? nr1_r : 0xFFFFFFFFu;
                // Overlapped NOC1 self-DMA: gather j=0 FIRST (0.06 us), then fire j=1..nr-1 on NOC1 hidden under j=0!
                const uint32_t dma_noc = g_cfg.is_silicon ? NOC1_BASE : NOC0_BASE;
                const uint32_t dma_me = g_cfg.is_silicon ? g_my_noc1 : g_my_noc0;
                if (need_gather_x) {
                    const uint32_t x0 = (sh_j == 0u) ? top_k : k0;
                    for (uint32_t c = 0u; c < g_cfg.num_chips; ++c) {
                        noc_write_async_on(dma_noc, dma_me, local_x_base + c * 320u,
                                           TT_DEC_L1_SUB_BUF_ADDR + c * chip_x_stride + x0 * 320u, 320u, ID_SYNC);
                    }
                    noc_wait_id(dma_noc, ID_SYNC);
                    for (uint32_t j = 1u; j < nr; ++j) {
                        const uint32_t x_idx = (j == sh_j) ? top_k : (k0 + j);
                        for (uint32_t c = 0u; c < g_cfg.num_chips; ++c) {
                            noc_write_async_on(dma_noc, dma_me, local_x_base + j * exp_stride + c * 320u,
                                               TT_DEC_L1_SUB_BUF_ADDR + c * chip_x_stride + x_idx * 320u, 320u,
                                               ID_SYNC);
                        }
                    }
                    FENCE();
                }
                auto job_dram = [&](uint32_t idx, uint32_t &bytes_out) {
                    if (idx == sh_j) {
                        bytes_out = ld.sh_dn_strip_bytes;
                        return ld.sh_dn_dram_addr + (blk >> 3) * ld.sh_dn_strip_bytes;
                    }
                    bytes_out = dn_bfp4_sb;
                    return ld.moe_dn_dram_addr + (ri->top_experts[k0 + idx] * blk_per_ch + (blk >> 3)) * dn_bfp4_sb;
                };
                if (!prefetched_dn) {
                    for (uint32_t j = 0u; j < 2u && j < nr; ++j) {
                        const uint32_t dst_j = TT_DEC_L1_W_STAGE_ADDR + (j & 1u) * TT_DEC_W_SLOT_STRIDE;
                        if (j == sh_j) {
                            noc_read_async(g_cfg.dram_coord[ch], ld.sh_dn_dram_addr + (blk >> 3) * ld.sh_dn_strip_bytes,
                                           dst_j, ld.sh_dn_strip_bytes, j & 1u);
                        } else {
                            dec_moe_read_dn(ld, ri->top_experts[k0 + j], ch, blk >> 3, blk_per_ch, dn_bfp4_sb, dst_j,
                                            j & 1u);
                        }
                    }
                }
                const bool has_pf2 = (prefetched_dn && half == 0u && nr >= 3u);
                for (uint32_t j = 0u; j < nr; ++j) {
                    if (need_gather_x && j == 1u) {
                        noc_wait_id(dma_noc, ID_SYNC);
                        FENCE();
                    }
                    const bool is_sh = (j == sh_j);
                    const uint32_t j_wfmt = is_sh ? ld.sh_dn_wfmt : TT_Q38_WFMT_BFP4;
                    const uint32_t x_idx = is_sh ? top_k : (k0 + j);
                    const uint32_t x_addr =
                        need_gather_x ? (local_x_base + j * exp_stride) : (TT_DEC_L1_SUB_BUF_ADDR + x_idx * exp_stride);
                    mvmul_setup_row1(j_wfmt, dn_k_tiles, x_addr, true);
                    const uint32_t slot = has_pf2 ? ((j == 1u || j == 4u) ? 1u : 0u) : (j & 1u);
                    uint32_t stg = TT_DEC_L1_W_STAGE_ADDR + slot * TT_DEC_W_SLOT_STRIDE;
                    if (has_pf2 && j == 2u) {
                        noc_wait_id(NOC0_BASE, ID_PREFETCH);
                        stg = TT_DEC_L1_W_PREFETCH_ADDR;
                    } else {
                        noc_wait_id(NOC0_BASE, slot);
                    }
                    uint32_t next_idx = 0xFFFFFFFFu;
                    if (has_pf2) {
                        // j = 0, 1, 3 refill their slot with items 3, 4, 5 (when the half has them).
                        if (j == 0u && 3u < nr) {
                            next_idx = 3u;
                        } else if (j == 1u && 4u < nr) {
                            next_idx = 4u;
                        } else if (j == 3u && 5u < nr) {
                            next_idx = 5u;
                        }
                    } else if (j + 2u < nr) {
                        next_idx = j + 2u;
                    }
                    uint32_t na = 0u, nb = 0u;
                    bool next_miss = false;
                    uint32_t next_e = 0u;
                    if (next_idx != 0xFFFFFFFFu) {
                        const bool next_is_sh = (next_idx == sh_j);
                        next_e = next_is_sh ? 0u : ri->top_experts[k0 + next_idx];
                        if (!next_is_sh && __builtin_expect(q38_slot_is_miss(next_e), 0)) {
                            next_miss = true;
                        } else {
                            na = job_dram(next_idx, nb);
                        }
                    }
                    const float wt = is_sh ? 1.0f : ri->top_weights[k0 + j];
                    mvmul_strip_row1_acc_dst16(stg, dn_k_tiles, j_wfmt, wt, j == 0u, g_cfg.dram_coord[ch], na, nb,
                                               slot);
                    if (__builtin_expect(next_miss, 0)) {
                        // CRITICAL: mvmul_strip_row1_acc_dst16 skips WAIT_UNPACK0 when nb == 0; drain Unpack0 before
                        // overwriting stg via PCIe DMA!
                        wait_tensix(WAIT_UNPACK0);
                        dec_moe_read_dn(ld, next_e, ch, blk >> 3, blk_per_ch, dn_bfp4_sb, stg, slot);
                    }
                }
                // Pack accumulated weighted sum ONCE straight from Dst[16] to destination (0 intermediate L1 reads!)
                const uint32_t owner_h = by_ch ? ((blk >> 3) * 8u + ch) : ((blk * 2u) % nh);
                const uint32_t dst_p = dn_parts + (blk * 2u + half) * 64u;
                if (owner_h == h) {
                    mvmul_pack_dst16_row1(dst_p);
                } else {
                    const uint32_t src_p = TT_DEC_L1_SCRATCH_ADDR + 0x2000u + ((blk - b0) / nh) * 64u;
                    mvmul_pack_dst16_row1(src_p);
                    post_sequenced(g_cfg.helper_coords[owner_h], dst_p, src_p, 64u,
                                   TT_DEC_L1_HANDOFF_ADDR + (blk - b0) * 16u, seq_tag);
                }
            }
        }
        for (uint32_t blk = b0; blk < b1; ++blk) {
            const uint32_t ch = blk & 7u;
            const uint32_t owner_h = by_ch ? ((blk >> 3) * 8u + ch) : ((blk * 2u) % nh);
            if (owner_h != h) {
                continue;
            }
            const uint32_t peer_h = by_ch ? ((5u + (blk >> 3)) * 8u + ch) : ((blk * 2u + 1u) % nh);
            if (peer_h != h) {
                wait_exact(TT_DEC_L1_HANDOFF_ADDR + (blk - b0) * 16u, seq_tag);
            }
            const auto *p0 = (const float *)(dn_parts + (blk * 2u) * 64u);
            const auto *p1 = (const float *)(dn_parts + (blk * 2u + 1u) * 64u);
            const uint32_t out32 = TT_DEC_L1_SCRATCH_ADDR + 0x1000u + (blk / nh) * 64u;
            auto *op = (uint16_t *)out32;
            for (uint32_t l = 0u; l < 16u; ++l) {
                op[l] = q38_f32_to_bf16(p0[l] + p1[l]);
            }
            round_contribute(out32, TT_DEC_L1_ROUND_STAGE_ADDR + blk * 32u, 32u, blk, r_dn);
        }
    }
    if (next_gr) {
        gr_prefetch_down(*next_gr);
    }
    wait_round(r_dn);
}

} // namespace q38dec
