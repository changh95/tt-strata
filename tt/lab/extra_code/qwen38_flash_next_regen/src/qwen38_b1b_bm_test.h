// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host tests of batch_mtp's runtime expert count E and top-k K (Strata milestone Q-L B1b; qwen38_bm_moe_rtr.h,
// qwen38_bm_moe.h). These are host models of the firmware's index math (the firmware headers do not build on the host):
// - the router partition of moe_helper_router: group count, strips per group, group owners, the scatter's slots and
//   handoff flags, and where the shared-gate logit lands, for every E in 64..512 (step 64) and the row counts in use;
// - the top-10 selection over E logits (the row form and the slice + merge form) and that its first K entries are the
//   top-K, never an id >= E even with poisoned logits past E;
// - the union with K routes a row (n_routes, row_off, rk_dst) and the route totals (K + 1) * rows.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "qwen38_expert_slots.h"

namespace q38b1b_bm_test {

inline void need(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("b1b batch_mtp: " + what);
}

// moe_helper_router's partition (qwen38_bm_moe_rtr.h), copied.
struct RtrPart {
    uint32_t n_exp_s, rtr_s, g_per_r, st_per_g, grp_h0;
};

inline RtrPart rtr_partition(uint32_t nh, uint32_t rows, uint32_t n_exp, bool full_rtr) {
    RtrPart p{};
    p.n_exp_s = n_exp >> 4;
    p.rtr_s = p.n_exp_s + 1u;
    p.g_per_r = (nh >= 112u) ? ((rows <= 11u) ? 8u : ((rows <= 22u) ? 4u : 2u)) : 1u;
    if (p.g_per_r == 8u && (p.n_exp_s & 7u) != 0u) p.g_per_r = 4u;
    p.st_per_g = p.n_exp_s / p.g_per_r;
    p.grp_h0 = (full_rtr && p.g_per_r > 1u && nh >= 112u)
                   ? ((p.rtr_s + rows * p.g_per_r <= nh) ? p.rtr_s : (nh - rows * p.g_per_r))
                   : 0u;
    return p;
}

inline int32_t sort_key(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return int32_t(0x80000000u);
    if (u == 0x80000000u) u = 0u;
    return int32_t(u ^ (uint32_t(int32_t(u) >> 31) >> 1));
}

// moe_select_row_top10 / moe_select_slice_top10's insertion (ids only): keys descending, the lower id first on a tie.
inline void top10_slice(const float *lg, uint32_t e0, uint32_t n, int32_t tk[10], uint32_t ti[10]) {
    for (uint32_t k = 0u; k < 10u; ++k) {
        tk[k] = int32_t(0x80000000u);
        ti[k] = 0u;
    }
    int32_t k9 = tk[9];
    for (uint32_t i = 0u; i < n; ++i) {
        const int32_t kv = sort_key(lg[i]);
        if (kv > k9) {
            uint32_t pos = 9u;
            while (pos > 0u && kv > tk[pos - 1u]) {
                tk[pos] = tk[pos - 1u];
                ti[pos] = ti[pos - 1u];
                --pos;
            }
            tk[pos] = kv;
            ti[pos] = e0 + i;
            k9 = tk[9];
        }
    }
}

// moe_merge_grp_top10 (ids only).
inline void merge_groups(const std::vector<int32_t> &gk, const std::vector<uint32_t> &gi, uint32_t n_grp, uint32_t ti[10]) {
    int32_t tk[10];
    for (uint32_t k = 0u; k < 10u; ++k) {
        tk[k] = gk[k];
        ti[k] = gi[k];
    }
    int32_t k9 = tk[9];
    for (uint32_t g = 1u; g < n_grp; ++g) {
        for (uint32_t j = 0u; j < 10u; ++j) {
            const int32_t kv = gk[g * 10u + j];
            if (kv <= k9) break;
            uint32_t pos = 9u;
            while (pos > 0u && kv > tk[pos - 1u]) {
                tk[pos] = tk[pos - 1u];
                ti[pos] = ti[pos - 1u];
                --pos;
            }
            tk[pos] = kv;
            ti[pos] = gi[g * 10u + j];
            k9 = tk[9];
        }
    }
}

inline uint32_t lcg(uint32_t &s) {
    s = s * 1664525u + 1013904223u;
    return s >> 8;
}

inline void test_router_partition() {
    const uint32_t rows_set[] = {1u, 5u, 11u, 12u, 22u, 23u, 32u};
    const uint32_t nh_set[] = {112u, 64u, 8u};
    for (uint32_t n_exp = TT_Q38_MIN_EXPERTS; n_exp <= TT_Q38_MAX_EXPERTS; n_exp += 64u) {
        need(q38_moe_ek_valid(n_exp, 10u), "E valid");
        for (uint32_t nh : nh_set) {
            for (uint32_t rows : rows_set) {
                for (int fr = 0; fr < 2; ++fr) {
                    const bool full_rtr = (fr != 0);
                    const RtrPart p = rtr_partition(nh, rows, n_exp, full_rtr);
                    const std::string at = " (E=" + std::to_string(n_exp) + " nh=" + std::to_string(nh) +
                                           " rows=" + std::to_string(rows) + " full=" + std::to_string(fr) + ")";
                    need(p.rtr_s <= 33u, "at most 33 router strips" + at);
                    need(p.g_per_r * p.st_per_g == p.n_exp_s, "groups tile the expert strips exactly" + at);
                    need(p.st_per_g * 16u >= 10u, "a group slice holds >= 10 experts" + at);
                    // Router tasks = the GR step's pf_strips (bm_rtr_tasks); they stay below the shared gate_up
                    // prefetch helpers 92..111.
                    const uint32_t tasks = full_rtr ? p.rtr_s : 2u * p.rtr_s;
                    need(tasks <= 66u && tasks < 92u, "router tasks below helper 92" + at);
                    if (p.g_per_r > 1u) {
                        need(p.grp_h0 + rows * p.g_per_r <= nh, "group owners fit" + at);
                        if (full_rtr && p.rtr_s + rows * p.g_per_r <= nh) {
                            need(p.grp_h0 == p.rtr_s, "group owners start right after the router strips" + at);
                        }
                        // moe_scatter_strip_to_row_owners (g_per_r > 1): every (group, ls) slot receives exactly one
                        // strip, the shared gate goes to group 0 slot st_per_g, flags stay below the merge flags 36+.
                        std::vector<uint32_t> hits(p.g_per_r * (p.st_per_g + 1u), 0u);
                        for (uint32_t s = 0u; s < p.rtr_s; ++s) {
                            const uint32_t grp = (s < p.n_exp_s) ? (s / p.st_per_g) : 0u;
                            const uint32_t ls = (s < p.n_exp_s) ? (s - grp * p.st_per_g) : p.st_per_g;
                            need(grp < p.g_per_r && ls <= p.st_per_g, "slot in range" + at);
                            need(ls < 36u, "flag below the group-merge flags" + at);
                            ++hits[grp * (p.st_per_g + 1u) + ls];
                            if (s == p.n_exp_s) need(grp == 0u && ls == p.st_per_g, "shared gate slot" + at);
                            // the group owner reads strip s0 + ls at float (s0 + ls) * 16 -> expert e0 + ls * 16 + c
                            if (s < p.n_exp_s) need(grp * p.st_per_g + ls == s, "strip order inside a group" + at);
                        }
                        for (uint32_t g = 0u; g < p.g_per_r; ++g) {
                            for (uint32_t ls = 0u; ls < p.st_per_g; ++ls) {
                                need(hits[g * (p.st_per_g + 1u) + ls] == 1u, "each group slot once" + at);
                            }
                            need(hits[g * (p.st_per_g + 1u) + p.st_per_g] == (g == 0u ? 1u : 0u), "shared gate once" + at);
                        }
                        // the group owner's shared-gate source: helper n_exp_s (full) or 2 * n_exp_s (BF16 halves)
                        const uint32_t sh_src = full_rtr ? p.n_exp_s : 2u * p.n_exp_s;
                        need(sh_src < nh, "the shared-gate strip's helper is the strip owner itself (no modulo)" + at);
                    } else {
                        // g_per_r == 1: [lslot][33 strips][64 B]; strip s at float s * 16, the shared gate at float E.
                        for (uint32_t s = 0u; s < p.rtr_s; ++s) need(s < 33u, "row slot stride 33 holds every strip" + at);
                        need(p.n_exp_s * 16u == n_exp, "shared gate logit at rp[E]" + at);
                    }
                    // BF16 halves: combine flags 168 + s stay below the shared gate_up flags 204+.
                    need(168u + p.rtr_s <= 204u, "BF16 combine flags" + at);
                }
            }
        }
    }
    // E = 512 keeps the old constants.
    const RtrPart p512 = rtr_partition(112u, 5u, 512u, true);
    need(p512.rtr_s == 33u && p512.g_per_r == 8u && p512.st_per_g == 4u && p512.grp_h0 == 33u, "E = 512 unchanged");
    const RtrPart p512b = rtr_partition(112u, 23u, 512u, true);
    need(p512b.g_per_r == 2u && p512b.st_per_g == 16u, "E = 512, 23 rows unchanged");
}

inline void test_topk_selection() {
    uint32_t seed = 0x5EEDu;
    const uint32_t k_set[] = {1u, 2u, 4u, 8u, 9u, 10u};
    for (uint32_t n_exp = TT_Q38_MIN_EXPERTS; n_exp <= TT_Q38_MAX_EXPERTS; n_exp += 64u) {
        for (uint32_t trial = 0u; trial < 8u; ++trial) {
            std::vector<float> lg(TT_Q38_MAX_EXPERTS + 1u, 1e6f); // poison past E
            for (uint32_t e = 0u; e < n_exp; ++e) {
                // coarse values -> many exact ties
                lg[e] = float(int32_t(lcg(seed) % 41u) - 20) * 0.25f;
            }
            if (trial == 1u) lg[3] = -0.0f;
            const float sh = 0.75f;
            lg[n_exp] = sh; // the shared-gate logit sits right after the E expert logits
            int32_t tk[10];
            uint32_t ti[10];
            top10_slice(lg.data(), 0u, n_exp, tk, ti);
            need(lg[n_exp] == sh, "shared gate read at index E");
            // reference: stable order by key descending, id ascending
            std::vector<uint32_t> ids(n_exp);
            for (uint32_t e = 0u; e < n_exp; ++e) ids[e] = e;
            for (uint32_t i = 1u; i < n_exp; ++i) {
                uint32_t j = i;
                while (j > 0u && sort_key(lg[ids[j]]) > sort_key(lg[ids[j - 1u]])) {
                    std::swap(ids[j], ids[j - 1u]);
                    --j;
                }
            }
            for (uint32_t k = 0u; k < 10u; ++k) {
                need(ti[k] < n_exp, "no expert id >= E");
                need(ti[k] == ids[k], "row top-10 matches the stable order");
            }
            // every K: the first K of the top-10 are the top-K; softmax over K sums to 1
            for (uint32_t kk : k_set) {
                need(q38_moe_ek_valid(n_exp, kk), "E, K valid");
                double mx = lg[ti[0]], sum = 0.0;
                std::vector<double> w(kk);
                for (uint32_t k = 0u; k < kk; ++k) {
                    need(ti[k] == ids[k], "first K are the top-K");
                    w[k] = std::exp(double(lg[ti[k]]) - mx);
                    sum += w[k];
                }
                double tot = 0.0;
                for (uint32_t k = 0u; k < kk; ++k) tot += w[k] / sum;
                need(std::fabs(tot - 1.0) < 1e-12, "softmax over K terms sums to 1");
            }
            // the slice + merge form (112 helpers) gives the same top-10 for every group count in use
            for (uint32_t rows : {1u, 12u, 23u}) {
                const RtrPart p = rtr_partition(112u, rows, n_exp, true);
                std::vector<int32_t> gk(p.g_per_r * 10u);
                std::vector<uint32_t> gi(p.g_per_r * 10u);
                for (uint32_t g = 0u; g < p.g_per_r; ++g) {
                    const uint32_t e0 = g * p.st_per_g * 16u;
                    top10_slice(lg.data() + e0, e0, p.st_per_g * 16u, &gk[g * 10u], &gi[g * 10u]);
                }
                uint32_t mi[10];
                merge_groups(gk, gi, p.g_per_r, mi);
                for (uint32_t k = 0u; k < 10u; ++k) need(mi[k] == ti[k], "slice + merge equals the row top-10");
            }
        }
    }
}

inline void test_union_and_route_totals() {
    uint32_t seed = 0xB1Bu;
    const uint32_t k_set[] = {1u, 2u, 8u, 10u};
    for (uint32_t n_exp : {64u, 256u, 512u}) {
        for (uint32_t kk : k_set) {
            for (uint32_t rows : {1u, 5u, 11u, 32u}) {
                // rows of K distinct ids < E (the top-10 lists' first K entries)
                std::vector<uint16_t> te(rows * kk);
                for (uint32_t r = 0u; r < rows; ++r) {
                    for (uint32_t k = 0u; k < kk; ++k) {
                        uint16_t e;
                        bool dup;
                        do {
                            e = uint16_t(lcg(seed) % n_exp);
                            dup = false;
                            for (uint32_t j = 0u; j < k; ++j) dup |= (te[r * kk + j] == e);
                        } while (dup);
                        te[r * kk + k] = e;
                    }
                }
                // moe_root_collect_and_build_union with top_k = kk
                std::vector<uint32_t> emask(TT_Q38_MAX_EXPERTS / 32u, 0u);
                std::vector<uint16_t> e_info(TT_Q38_MAX_EXPERTS, 0u), cur, row_off, exp_id;
                for (uint32_t r = 0u; r < rows; ++r) {
                    const uint16_t gbit = uint16_t(1u << ((r >> 3) + 8u));
                    for (uint32_t k = 0u; k < kk; ++k) {
                        const uint32_t e = te[r * kk + k], w = e >> 5, b = 1u << (e & 31u);
                        if (!(emask[w] & b)) {
                            emask[w] |= b;
                            e_info[e] = uint16_t(gbit | 1u);
                        } else {
                            e_info[e] = uint16_t((e_info[e] + 1u) | gbit);
                        }
                    }
                }
                uint16_t off = 0u;
                for (uint32_t w = 0u; w < TT_Q38_MAX_EXPERTS / 32u; ++w) {
                    uint32_t m = emask[w];
                    while (m != 0u) {
                        const uint32_t e = (w << 5) | uint32_t(__builtin_ctz(m));
                        m &= m - 1u;
                        const uint16_t info = e_info[e];
                        e_info[e] = uint16_t(exp_id.size());
                        need(e < n_exp, "union ids < E");
                        need(exp_id.empty() || exp_id.back() < e, "union ascending by id");
                        exp_id.push_back(uint16_t(e));
                        row_off.push_back(off);
                        cur.push_back(off);
                        off = uint16_t(off + (info & 0xFFu));
                    }
                }
                row_off.push_back(off);
                const uint32_t nr = rows * kk;
                need(off == nr, "row_off[nu] == rows * K");
                std::vector<uint32_t> seen(nr, 0u);
                for (uint32_t i = 0u; i < nr; ++i) {
                    const uint16_t dst = cur[e_info[te[i]]]++;
                    need(dst < nr, "rk_dst in range");
                    ++seen[dst];
                }
                for (uint32_t i = 0u; i < nr; ++i) need(seen[i] == 1u, "rk_dst is a permutation");
                // route totals: K routed + 1 shared route a row; shared rows at n_routes + r
                const uint32_t n_routes_tot = (kk + 1u) * rows;
                need(nr + rows == n_routes_tot, "n_routes_tot == (K + 1) * rows");
                need(nr <= TT_Q38_MAX_TOP_K * 32u && nr * 4u <= 1280u, "route_wt mcast fits");
                need(4u + uint32_t(exp_id.size()) * 2u <= TT_Q38_RLOG_STRIDE_LARGE, "route log fits");
            }
        }
    }
    // K = 10 keeps the old totals.
    need((q38_moe_top_k(0u) + 1u) * 7u == 11u * 7u, "zero moe_ek -> K = 10 -> 11 * rows");
    need(q38_moe_n_experts(q38_pack_moe_ek(512u, 10u)) == 512u && q38_moe_top_k(q38_pack_moe_ek(512u, 10u)) == 10u,
         "pack round trip");
}

static void test_b1b_bm_partition() {
    test_router_partition();
    test_topk_selection();
    test_union_and_route_totals();
}

} // namespace q38b1b_bm_test

using q38b1b_bm_test::test_b1b_bm_partition;
