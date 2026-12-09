// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Batched MoE Router, parallel 1-row-per-helper Top-10 selection, and O(10*R) LUT Unique-Expert Union builder
// for Track 2 `brisc_qwen38_batch_mtp.cpp`.
#pragma once

#include "qwen38_bm_qsa.h"

namespace q38bm {

constexpr uint32_t kMoeMaxRoutes = TT_BM_MAX_ROWS * TT_Q38_TOP_K; // 320

struct BmRowRoute {
    uint16_t top_exp[TT_Q38_TOP_K]; // 20 B
    uint16_t pad0[2];               // 4 B
    float top_wt[TT_Q38_TOP_K];     // 40 B
    float sh_gate;                  // 4 B
    uint32_t pad1[3];               // 12 B -> 80 B (16B aligned!)
};
static_assert(sizeof(BmRowRoute) == 80u);

// Compact CSR Unique-Expert Union table (3,072 B total, fits at SUB_BUF + 0x72000 strictly above 451 KB SwiGLU!).
struct BmMoeUnion {
    uint32_t n_unique;                    // <= 320
    uint32_t n_routes;                    // = 10 * R <= 320
    uint32_t pad[2];                      // 16 B
    float sh_gate[TT_BM_MAX_ROWS];        // 128 B
    uint16_t exp_id[kMoeMaxRoutes];       // 640 B
    uint16_t row_off[kMoeMaxRoutes + 1u]; // 642 B
    uint16_t pad2;                        // 2 B
    uint8_t route_row[kMoeMaxRoutes];     // 320 B
    uint8_t exp_gmask[kMoeMaxRoutes];     // 320 B (4-bit mask of which 8-row groups g use this expert!)
    float route_wt[kMoeMaxRoutes];        // 1280 B
};
static_assert(sizeof(BmMoeUnion) <= 0x1000u);

constexpr uint32_t kMoeRowRouteOff = 0x70000u; // inside SUB_BUF [0x70000..0x70A00) (untouched by PLE_EMB!)
constexpr uint32_t kMoeSlotRowOff = 0x70C00u;  // inside SUB_BUF [0x70C00..0x71000): Root's expert slot row (1 KB)
constexpr uint32_t kMoeUnionOff = 0x71000u;    // inside SUB_BUF [0x71000..0x72000), strictly above 451 KB SwiGLU!
constexpr uint32_t kMoeRouteLogOff = 0x72000u; // inside SUB_BUF [0x72000..0x72280): Chip 0 compact route log (640 B)
static_assert(kMoeRowRouteOff + TT_BM_MAX_ROWS * 80u <= kMoeSlotRowOff && kMoeSlotRowOff + TT_Q38_SLOT_ROW_BYTES <= kMoeUnionOff &&
              kMoeUnionOff + sizeof(BmMoeUnion) <= kMoeRouteLogOff &&
              kMoeRouteLogOff + TT_Q38_RLOG_STRIDE_LARGE <= TT_BM_L1_LEAD_HRES_ADDR - TT_BM_L1_SUB_BUF_ADDR);

// Expert slot tables (qwen38_expert_slots.h): the command's table generation, and the NoC ID of the Root's row read.
inline uint32_t g_expert_gen = 0u;
constexpr uint32_t ID_SLOT_ROW = 15u;

static inline void moe_prefetch_first(const BmLayerDesc &ld) {
    if (g_cfg.is_lead)
        return;
    const uint32_t h = g_cfg.helper_idx;
    const uint32_t rtr_tasks = (ld.router_wfmt == TT_Q38_WFMT_BF16) ? 66u : 33u;
    if (h < rtr_tasks) {
        noc_read_async(g_cfg.dram_coord[h & 7u], ld.router_dram_addr + (h >> 3) * ld.router_half_bytes,
                       TT_BM_L1_W_PREFETCH_ADDR, ld.router_half_bytes, ID_PREFETCH);
    }
}

// Route-balanced split of unique experts between half 0 and half 1!
// When `sh_on_idle` is true (480c silicon: sh_dn runs on idle helpers 80..111!), split routed routes 50/50 cleanly!
static inline uint32_t moe_split_mid_u(const BmMoeUnion &uni, uint32_t ng, bool sh_on_idle) {
    const uint32_t nu = uni.n_unique;
    if (nu <= 1u)
        return nu;
    const uint32_t target = sh_on_idle ? (uni.n_routes >> 1) : ((uni.n_routes + 2u * ng) >> 1);
    uint32_t mid = 1u;
    while (mid < nu && uni.row_off[mid] < target)
        ++mid;
    return mid;
}

// NaN-safe & -0.0f-normalized IEEE-754 order-preserving int32 sort key (NaN maps to INT32_MIN so it never wins!).
static inline int32_t moe_logit_sort_key(uint32_t u) {
    if ((u & 0x7FFFFFFFu) > 0x7F800000u)
        return int32_t(0x80000000u);
    if (u == 0x80000000u)
        u = 0u;
    return int32_t(u ^ (uint32_t(int32_t(u) >> 31) >> 1));
}

// Select top-10 from 512 FP32 logits + shared_gate logit at logits[512] using NaN-safe integer sort keys!
[[gnu::noinline, gnu::optimize("Os")]] static void moe_select_row_top10(const float *logits513, BmRowRoute &out) {
    const auto *lu = (const uint32_t *)logits513;
    int32_t tk[TT_Q38_TOP_K];
    float tv[TT_Q38_TOP_K];
    uint32_t ti[TT_Q38_TOP_K];
    const int32_t k_neg = int32_t(0x80000000u);
    for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
        tk[k] = k_neg;
        tv[k] = -1e30f;
        ti[k] = 0u;
    }
    int32_t k9 = k_neg;
    for (uint32_t e = 0u; e < TT_Q38_NUM_EXPERTS; ++e) {
        const int32_t kv = moe_logit_sort_key(lu[e]);
        if (kv > k9) {
            const float v = logits513[e];
            uint32_t pos = TT_Q38_TOP_K - 1u;
            while (pos > 0u && kv > tk[pos - 1u]) {
                tk[pos] = tk[pos - 1u];
                tv[pos] = tv[pos - 1u];
                ti[pos] = ti[pos - 1u];
                --pos;
            }
            tk[pos] = kv;
            tv[pos] = v;
            ti[pos] = e;
            k9 = tk[TT_Q38_TOP_K - 1u];
        }
    }
    for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
        out.top_exp[k] = uint16_t(ti[k]);
        out.top_wt[k] = tv[k]; // Raw top-10 logits: Root defers 10x expf softmax into r_swi idle window!
    }
    out.sh_gate = q38_sigmoid(logits513[TT_Q38_NUM_EXPERTS]);
}

// Incremental CSR `BmMoeUnion` builder on Root: collects each row r as it arrives, assigns `u = 0..nu-1`
// in STRICTLY ASCENDING expert ID order, and outputs `rk_dst[r*10+k]` so `route_wt` softmax & mcast run
// 100% overlapped with `moe_helper_gate_up` (`r_swi`, 45-171 us) AFTER releasing `r_rtr`!
// With an expert slot row (`slot_row` != nullptr, read under ID_SLOT_ROW), `exp_id[u]` holds the expert's weight slot; the
// order, `row_off`, `route_row` and `exp_gmask` stay by expert id.
[[gnu::noinline]] static void moe_root_collect_and_build_union(const BmRowRoute *routes, uint32_t rows, uint32_t r_rtr,
                                                               BmMoeUnion &uni, uint16_t rk_dst[kMoeMaxRoutes],
                                                               const uint16_t *slot_row,
                                                               uint16_t *rlog_out = nullptr) {
    uint32_t emask[TT_Q38_NUM_EXPERTS / 32u]{};
    uint16_t e_info[TT_Q38_NUM_EXPERTS]; // (gmask << 8) | cnt during collect, then exp_to_u[e] in-place!
    uint16_t rk_e[kMoeMaxRoutes];
    for (uint32_t r = 0u; r < rows; ++r) {
        wait_exact(TT_BM_L1_ROUND_SEQ_ADDR + r * 16u, r_rtr);
        uni.sh_gate[r] = routes[r].sh_gate;
        const uint16_t gbit = uint16_t(1u << ((r >> 3) + 8u));
        const uint16_t *te = routes[r].top_exp;
        const uint32_t base_k = r * TT_Q38_TOP_K;
        for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
            const uint32_t e = te[k];
            const uint32_t w = e >> 5, b = 1u << (e & 31u);
            if (!(emask[w] & b)) {
                emask[w] |= b;
                e_info[e] = uint16_t(gbit | 1u);
            } else {
                e_info[e] = uint16_t((e_info[e] + 1u) | gbit);
            }
            rk_e[base_k + k] = uint16_t(e);
        }
    }
    bm_trace(5u, r_rtr);
    if (slot_row != nullptr) {
        noc_wait_id(NOC0_BASE, ID_SLOT_ROW);
        FENCE();
    }
    uint16_t cur[kMoeMaxRoutes];
    uint32_t nu = 0u;
    uint16_t off = 0u;
#if TT_BM_ENABLE_HOST_PULL
    uint32_t rlog_miss = 0u;
#else
    (void)rlog_out;
#endif
    for (uint32_t w = 0u; w < TT_Q38_NUM_EXPERTS / 32u; ++w) {
        uint32_t m = emask[w];
        while (m != 0u) {
            const uint32_t bit = uint32_t(__builtin_ctz(m));
            m &= m - 1u;
            const uint32_t e = (w << 5) | bit;
            const uint16_t info = e_info[e];
            e_info[e] = uint16_t(nu);
            const uint32_t enc = slot_row ? q38_slot_of(slot_row, e) : e;
            uni.exp_id[nu] = uint16_t(enc);
#if TT_BM_ENABLE_HOST_PULL
            if (rlog_out != nullptr) {
                const uint32_t is_m = q38_slot_is_miss(enc) ? 1u : 0u;
                rlog_miss += is_m;
                rlog_out[2u + nu] = q38_rlog_pack(e, is_m, info & 0xFFu);
            }
#endif
            uni.exp_gmask[nu] = uint8_t(info >> 8);
            uni.row_off[nu] = off;
            cur[nu] = off;
            off = uint16_t(off + (info & 0xFFu));
            ++nu;
        }
    }
#if TT_BM_ENABLE_HOST_PULL
    if (rlog_out != nullptr) {
        rlog_out[0] = uint16_t(nu);
        rlog_out[1] = uint16_t(rlog_miss);
    }
#endif
    uni.row_off[nu] = off;
    const uint32_t nr = rows * TT_Q38_TOP_K;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t base_k = r * TT_Q38_TOP_K;
        for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
            const uint32_t idx = base_k + k;
            const uint32_t dst = cur[e_info[rk_e[idx]]]++;
            uni.route_row[dst] = uint8_t(r);
            rk_dst[idx] = uint16_t(dst);
        }
    }
    uni.n_unique = nu;
    uni.n_routes = nr;
}

// Deferred bit-exact top-10 softmax + route_wt scatter on Root (100% hidden behind r_swi gate_up!).
[[gnu::noinline, gnu::optimize("Os")]] static void moe_root_finish_route_wt(const BmRowRoute *routes, uint32_t rows,
                                                                            const uint16_t rk_dst[kMoeMaxRoutes],
                                                                            BmMoeUnion &uni) {
    for (uint32_t r = 0u; r < rows; ++r) {
        const float *tv = routes[r].top_wt;
        const float max_l = tv[0];
        float sum = 0.0f;
        float ws[TT_Q38_TOP_K];
        for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
            ws[k] = q38_expf(tv[k] - max_l);
            sum += ws[k];
        }
        const float inv = q38_recipf(sum);
        const uint32_t base_k = r * TT_Q38_TOP_K;
        for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
            uni.route_wt[rk_dst[base_k + k]] = ws[k] * inv;
        }
    }
}

struct BmGrpTop10 {
    float val[TT_Q38_TOP_K];
    uint16_t exp[TT_Q38_TOP_K];
    uint16_t pad[2];
};
static_assert(sizeof(BmGrpTop10) == 64u);

// Find top-10 in a contiguous slice of `n_exp` logits starting at expert ID `e0` (NaN-safe, -0.0f-normalized!).
[[gnu::noinline]] static void moe_select_slice_top10(const float *logits, uint32_t e0, uint32_t n_exp,
                                                     BmGrpTop10 &out) {
    const auto *lu = (const uint32_t *)logits;
    int32_t tk[TT_Q38_TOP_K];
    uint16_t te[TT_Q38_TOP_K];
    const int32_t k_neg = int32_t(0x80000000u);
    for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
        tk[k] = k_neg;
        te[k] = 0u;
    }
    int32_t k9 = k_neg;
    for (uint32_t i = 0u; i < n_exp; ++i) {
        const int32_t kv = moe_logit_sort_key(lu[i]);
        if (kv > k9) {
            uint32_t pos = TT_Q38_TOP_K - 1u;
            while (pos > 0u && kv > tk[pos - 1u]) {
                tk[pos] = tk[pos - 1u];
                te[pos] = te[pos - 1u];
                --pos;
            }
            tk[pos] = kv;
            te[pos] = uint16_t(e0 + i);
            k9 = tk[TT_Q38_TOP_K - 1u];
        }
    }
    for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
        const uint32_t uk = uint32_t(tk[k]);
        out.val[k] = (tk[k] == k_neg) ? -1e30f : q38_u32_to_f32(uk ^ (uint32_t(int32_t(uk) >> 31) >> 1));
        out.exp[k] = te[k];
    }
}

// Merge `n_grp` (2..8) ascending-ID sorted `BmGrpTop10` slices with early-break -> final softmaxed `BmRowRoute`!
[[gnu::noinline, gnu::optimize("Os")]] static void moe_merge_grp_top10(const BmGrpTop10 *grps, uint32_t n_grp, float sh_logit,
                                                  BmRowRoute &out) {
    int32_t tk[TT_Q38_TOP_K];
    uint16_t ti[TT_Q38_TOP_K];
    for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
        tk[k] = moe_logit_sort_key(q38_f32_to_u32(grps[0].val[k]));
        ti[k] = grps[0].exp[k];
    }
    int32_t k9 = tk[TT_Q38_TOP_K - 1u];
    for (uint32_t g = 1u; g < n_grp; ++g) {
        const float *gv = grps[g].val;
        const uint16_t *ge = grps[g].exp;
        for (uint32_t j = 0u; j < TT_Q38_TOP_K; ++j) {
            const int32_t kv = moe_logit_sort_key(q38_f32_to_u32(gv[j]));
            if (kv <= k9)
                break; // grps[g] is sorted descending and has strictly larger expert IDs than grps[0..g-1]!
            const uint16_t eid = ge[j];
            uint32_t pos = TT_Q38_TOP_K - 1u;
            while (pos > 0u && kv > tk[pos - 1u]) {
                tk[pos] = tk[pos - 1u];
                ti[pos] = ti[pos - 1u];
                --pos;
            }
            tk[pos] = kv;
            ti[pos] = eid;
            k9 = tk[TT_Q38_TOP_K - 1u];
        }
    }
    float tv[TT_Q38_TOP_K];
    for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
        const uint32_t uk = uint32_t(tk[k]);
        tv[k] = q38_u32_to_f32(uk ^ (uint32_t(int32_t(uk) >> 31) >> 1));
    }
    for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
        out.top_exp[k] = ti[k];
        out.top_wt[k] = tv[k]; // Raw top-10 logits: Root defers 10x expf softmax into r_swi idle window!
    }
    out.sh_gate = q38_sigmoid(sh_logit);
}

[[gnu::noinline, gnu::optimize("Os")]] static void
moe_scatter_strip_to_row_owners(uint32_t s, uint32_t strip_f32, uint32_t rows, bool row1, uint32_t g_per_r,
                                uint32_t st_per_g, uint32_t grp_h0, uint32_t row_recv, uint32_t r_rtr) {
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    post_seq_prime(r_rtr);
    uint32_t infl0 = 0u, infl1 = 0u;
    if (g_per_r > 1u) {
        const uint32_t grp = (s < 32u) ? (s / st_per_g) : 0u;
        const uint32_t ls = (s < 32u) ? (s - grp * st_per_g) : st_per_g;
        const uint32_t dst_r = row_recv + ls * 64u;
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint32_t oh = grp_h0 + r * g_per_r + grp;
            const uint32_t src_r = strip_f32 + (row1 ? 0u : ((r >> 3) * 512u + (r & 7u) * 64u));
            if (oh == h) {
                auto *dp = (uint32_t *)dst_r;
                const auto *sp = (const uint32_t *)src_r;
                for (uint32_t w = 0u; w < 16u; ++w)
                    dp[w] = sp[w];
            } else {
                const bool use_n1 = g_cfg.is_silicon && (((s ^ r) & 1u) != 0u);
                const uint32_t noc = use_n1 ? NOC1_BASE : NOC0_BASE;
                uint32_t &infl = use_n1 ? infl1 : infl0;
                if (infl == 8u) {
                    noc_wait_wr_sent(noc, 0u);
                    infl = 0u;
                }
                post_sequenced_primed_on(noc, g_cfg.helper_coords[oh], dst_r, src_r, 64u,
                                         TT_BM_L1_HANDOFF_ADDR + ls * 16u);
                ++infl;
            }
        }
        return;
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t oh = r % nh, lslot = r / nh;
        const uint32_t src_r = strip_f32 + (row1 ? 0u : ((r >> 3) * 512u + (r & 7u) * 64u));
        const uint32_t dst_r = row_recv + (lslot * 33u + s) * 64u;
        if (oh == h) {
            auto *dp = (uint32_t *)dst_r;
            const auto *sp = (const uint32_t *)src_r;
            for (uint32_t w = 0u; w < 16u; ++w)
                dp[w] = sp[w];
        } else {
            const bool use_n1 = g_cfg.is_silicon && (((s ^ r) & 1u) != 0u);
            const uint32_t noc = use_n1 ? NOC1_BASE : NOC0_BASE;
            uint32_t &infl = use_n1 ? infl1 : infl0;
            if (infl == 8u) {
                noc_wait_id(noc, 0u);
                noc_wait_id(noc, ID_SEQ);
                infl = 0u;
            }
            post_sequenced_primed_on(noc, g_cfg.helper_coords[oh], dst_r, src_r, 64u,
                                     TT_BM_L1_HANDOFF_ADDR + (lslot * 33u + s) * 16u);
            ++infl;
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void
moe_helper_router_bf16(const BmLayerDesc &ld, uint32_t rows, bool row1, uint32_t ng, uint32_t out_gstride,
                       bool prefetched_rtr, uint32_t rtr_parts, uint32_t row_recv, uint32_t g_per_r, uint32_t st_per_g,
                       uint32_t grp_h0, uint32_t r_rtr) {
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const uint32_t part_b = ng * out_gstride;
    for (uint32_t t = h; t < 66u; t += nh) {
        const uint32_t s = t >> 1, half = t & 1u;
        uint32_t stage = TT_BM_L1_W_STAGE_ADDR;
        if (t == h && prefetched_rtr) {
            noc_wait_id(NOC0_BASE, ID_PREFETCH);
            stage = TT_BM_L1_W_PREFETCH_ADDR;
        } else {
            noc_read_async(g_cfg.dram_coord[t & 7u], ld.router_dram_addr + (t >> 3) * ld.router_half_bytes, stage,
                           ld.router_half_bytes, 0u);
            noc_wait_id(NOC0_BASE, 0u);
        }
        const uint32_t x_off = half * (row1 ? 2560u : 20480u);
        mvmul_setup(ld.router_wfmt, 80u, TT_BM_L1_X_ACT_ADDR + x_off, true, row1);
        const uint32_t owner_h = (s * 2u) % nh;
        const uint32_t lslot = ((s * 2u) / nh) * 2u + half;
        const uint32_t dst_p = rtr_parts + lslot * part_b;
        const uint32_t out_s = (owner_h == h) ? dst_p : TT_BM_L1_SCRATCH_ADDR;
        if (owner_h != h)
            noc_wait_wr_sent(NOC0_BASE, 0u);
        mvmul_strip_groups<true>(stage, TT_BM_L1_X_ACT_ADDR + x_off, TT_BM_X_GROUP_STRIDE, out_s, out_gstride, 80u,
                                 ld.router_wfmt, rows);
        if (owner_h != h) {
            post_sequenced(g_cfg.helper_coords[owner_h], dst_p, out_s, part_b, TT_BM_L1_HANDOFF_ADDR + (168u + s) * 16u,
                           r_rtr);
        }
    }
    for (uint32_t s = 0u; s < 33u; ++s) {
        if (((s * 2u) % nh) != h)
            continue;
        if (((s * 2u + 1u) % nh) != h)
            wait_exact(TT_BM_L1_HANDOFF_ADDR + (168u + s) * 16u, r_rtr);
        const uint32_t sum_s = TT_BM_L1_SCRATCH_ADDR + 0x1000u;
        noc_wait_wr_sent(NOC0_BASE, 0u);
        if (g_cfg.is_silicon)
            noc_wait_wr_sent(NOC1_BASE, 0u);
        const uint32_t lslot0 = ((s * 2u) / nh) * 2u;
        const auto *p0 = (const float *)(rtr_parts + lslot0 * part_b);
        const auto *p1 = (const float *)(rtr_parts + (lslot0 + 1u) * part_b);
        auto *dp = (float *)sum_s;
        for (uint32_t i = 0u; i < part_b / 4u; ++i)
            dp[i] = p0[i] + p1[i];
        moe_scatter_strip_to_row_owners(s, sum_s, rows, row1, g_per_r, st_per_g, grp_h0, row_recv, r_rtr);
    }
}

// Compute router + shared_gate for ALL R rows (1 weight read!) and dispatch parallel-group Top-10 -> Root
// `BmRowRoute[R]`!
[[gnu::noinline, gnu::optimize("Os")]] static void moe_helper_router(const BmLayerDesc &ld, uint32_t rows,
                                                                     bool prefetched_rtr, uint32_t r_rtr) {
    const uint32_t h = g_cfg.helper_idx, nh = g_cfg.num_helpers;
    const bool row1 = (rows == 1u);
    const uint32_t ng = row1 ? 1u : ((rows + 7u) >> 3);
    const bool full_rtr = (ld.router_wfmt != TT_Q38_WFMT_BF16);
    const uint32_t out_gstride = row1 ? 64u : 512u;
    const uint32_t rtr_parts = TT_BM_L1_SCRATCH_ADDR + 0x04000u; // BF16 half-K combine
    const uint32_t row_recv = TT_BM_L1_SCRATCH_ADDR + 0x10000u;  // [r_lslot][33 strips][64 B] or [st_per_g+1][64 B]
    const uint32_t grp_recv = TT_BM_L1_SCRATCH_ADDR + 0x14000u;  // [8][64 B] parallel group top-10 merge

    // On 112-helper silicon: place group owners at h=33..33+rows*g_per_r-1 -> ZERO overlap with router MVMUL h=0..32!
    const uint32_t g_per_r = (nh >= 112u) ? ((rows <= 11u) ? 8u : ((rows <= 22u) ? 4u : 2u)) : 1u;
    const uint32_t st_per_g = 32u / g_per_r;
    const uint32_t grp_h0 =
        (full_rtr && g_per_r > 1u && nh >= 112u) ? ((33u + rows * g_per_r <= nh) ? 33u : (nh - rows * g_per_r)) : 0u;

    if (full_rtr) {
        for (uint32_t s = h; s < 33u; s += nh) {
            uint32_t stage = TT_BM_L1_W_STAGE_ADDR;
            if (s == h && prefetched_rtr) {
                noc_wait_id(NOC0_BASE, ID_PREFETCH);
                stage = TT_BM_L1_W_PREFETCH_ADDR;
            } else {
                noc_read_async(g_cfg.dram_coord[s & 7u], ld.router_dram_addr + (s >> 3) * ld.router_half_bytes, stage,
                               ld.router_half_bytes, 0u);
                noc_wait_id(NOC0_BASE, 0u);
            }
            mvmul_setup(ld.router_wfmt, TT_Q38_DIM / 16u, TT_BM_L1_X_ACT_ADDR, true, row1);
            const uint32_t out_s = TT_BM_L1_SCRATCH_ADDR;
            noc_wait_wr_sent(NOC0_BASE, 0u);
            if (g_cfg.is_silicon)
                noc_wait_wr_sent(NOC1_BASE, 0u);
            mvmul_strip_groups<false>(stage, TT_BM_L1_X_ACT_ADDR, TT_BM_X_GROUP_STRIDE, out_s, out_gstride,
                                      TT_Q38_DIM / 16u, ld.router_wfmt, rows);
            moe_scatter_strip_to_row_owners(s, out_s, rows, row1, g_per_r, st_per_g, grp_h0, row_recv, r_rtr);
        }
    } else {
        moe_helper_router_bf16(ld, rows, row1, ng, out_gstride, prefetched_rtr, rtr_parts, row_recv, g_per_r, st_per_g,
                               grp_h0, r_rtr);
    }

    // Parallel group Top-10 -> row merge -> Root `BmRowRoute[R]`!
    if (g_per_r > 1u) {
        if (h >= grp_h0 && h < grp_h0 + rows * g_per_r) {
            const uint32_t gh = h - grp_h0;
            const uint32_t r = gh / g_per_r, grp = gh - r * g_per_r;
            const uint32_t s0 = grp * st_per_g;
            for (uint32_t ls = 0u; ls < st_per_g; ++ls) {
                const uint32_t s = s0 + ls;
                const uint32_t src_h = full_rtr ? s : (s * 2u);
                if (src_h != h)
                    wait_exact(TT_BM_L1_HANDOFF_ADDR + ls * 16u, r_rtr);
            }
            BmGrpTop10 local_t10{};
            moe_select_slice_top10((const float *)row_recv, s0 * 16u, st_per_g * 16u, local_t10);
            if (grp > 0u) {
                const uint32_t tx = TT_BM_L1_SCRATCH_ADDR + 0x02000u;
                *(BmGrpTop10 *)tx = local_t10;
                FENCE();
                const uint32_t row_owner = grp_h0 + r * g_per_r;
                const uint32_t noc = (g_cfg.is_silicon && (grp & 1u)) ? NOC1_BASE : NOC0_BASE;
                post_sequenced_on(noc, g_cfg.helper_coords[row_owner], grp_recv + grp * sizeof(BmGrpTop10), tx,
                                  sizeof(BmGrpTop10), TT_BM_L1_HANDOFF_ADDR + (36u + grp) * 16u, r_rtr);
            } else {
                const uint32_t sh_src_h = full_rtr ? 32u : 64u;
                if (sh_src_h != h)
                    wait_exact(TT_BM_L1_HANDOFF_ADDR + st_per_g * 16u, r_rtr);
                *(BmGrpTop10 *)grp_recv = local_t10;
                for (uint32_t g = 1u; g < g_per_r; ++g)
                    wait_exact(TT_BM_L1_HANDOFF_ADDR + (36u + g) * 16u, r_rtr);
                const float sh_logit = *(const float *)(row_recv + st_per_g * 64u);
                BmRowRoute rr{};
                moe_merge_grp_top10((const BmGrpTop10 *)grp_recv, g_per_r, sh_logit, rr);
                const uint32_t rr_l1 = TT_BM_L1_SCRATCH_ADDR + 0x02000u;
                *(BmRowRoute *)rr_l1 = rr;
                round_contribute(rr_l1, TT_BM_L1_SUB_BUF_ADDR + kMoeRowRouteOff + r * sizeof(BmRowRoute),
                                 sizeof(BmRowRoute), r, r_rtr);
            }
        }
        return;
    }

    for (uint32_t r = h; r < rows; r += nh) {
        const uint32_t lslot = r / nh;
        for (uint32_t s = 0u; s < 33u; ++s) {
            const uint32_t src_h = full_rtr ? (s % nh) : ((s * 2u) % nh);
            if (src_h != h)
                wait_exact(TT_BM_L1_HANDOFF_ADDR + (lslot * 33u + s) * 16u, r_rtr);
        }
        const auto *rp = (const float *)(row_recv + lslot * 33u * 64u);
        BmRowRoute rr{};
        moe_select_row_top10(rp, rr);
        const uint32_t rr_l1 = TT_BM_L1_SCRATCH_ADDR + 0x02000u + lslot * sizeof(BmRowRoute);
        *(BmRowRoute *)rr_l1 = rr;
        round_contribute(rr_l1, TT_BM_L1_SUB_BUF_ADDR + kMoeRowRouteOff + r * sizeof(BmRowRoute), sizeof(BmRowRoute), r,
                         r_rtr);
    }
}

} // namespace q38bm
