// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host tests of the prefill side of runtime E / K (Strata milestone Q-L B1b; qwen38_pf_moe_rtr.h, qwen38_pf_moe.h,
// qwen38_pf_moe_full.h, trisc_gdn.h):
// - the TRISC top-10 argument word n_rows | (E/16 << 16) | (K << 24) round-trips for every E, K and row count;
// - the router output geometry: (E >> 6) + 1 N-blocks hold E/16 expert faces and the shared-gate face;
// - a host model of route -> histogram -> 10-lane extract: lanes k >= K carry expert id 512 and weight 0, `head[512] = -1`
//   skips them, and the extract emits exactly valid_len * K hits (each expert exactly its histogram count);
// - the one-expf sigmoid of run_moe_top10_trisc equals the old two-branch form bit for bit (contraction off, as the TRISC
//   images build).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "qwen38_expert_slots.h"

namespace q38b1b_pf_test {

inline void need(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("b1b prefill: " + what);
}

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4u);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4u);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline int32_t sort_key(uint16_t b) { // pf_bf16_sort_key
    const int32_t s = int32_t(int16_t(b));
    return s ^ ((s >> 31) & 0x7FFF);
}

// 1. The TRISC argument word.
inline void test_trisc_arg_pack() {
    for (uint32_t e = TT_Q38_MIN_EXPERTS; e <= TT_Q38_MAX_EXPERTS; e += 64u) {
        for (uint32_t k = 1u; k <= TT_Q38_MAX_TOP_K; ++k) {
            const uint32_t moe_ek = q38_pack_moe_ek(e, k);
            const uint32_t n_exp_s = q38_moe_n_experts(moe_ek) >> 4, top_k = q38_moe_top_k(moe_ek);
            for (uint32_t rows = 0u; rows <= 64u; ++rows) {
                const uint32_t w = rows | (n_exp_s << 16) | (top_k << 24); // pf_moe_route_and_group
                need((w & 0xFFu) == rows && ((w >> 16) & 0xFFu) == e / 16u && (w >> 24) == k, "TRISC arg word");
            }
        }
    }
    need(q38_moe_n_experts(0u) == 512u && q38_moe_top_k(0u) == 10u, "zero moe_ek means (512, 10)");
}

// 2. The router output geometry: face f lives in N-block f >> 2 at face f & 3.
inline void test_router_geometry() {
    for (uint32_t e = TT_Q38_MIN_EXPERTS; e <= TT_Q38_MAX_EXPERTS; e += 64u) {
        const uint32_t n_exp_s = e >> 4;
        const uint32_t nb_rtr = n_exp_s / 4u + 1u;      // pf_moe_route_and_group
        const uint32_t nb_call = (e >> 6) + 1u;         // pf_run_moe_full_layer, run_bench_moe
        need(nb_rtr == nb_call, "router N-blocks agree");
        need((n_exp_s >> 2) == nb_rtr - 1u && (n_exp_s & 3u) == 0u, "shared-gate face is face 0 of the last block");
        need(nb_rtr * 64u >= e + 1u && (nb_rtr - 1u) * 64u < e + 1u, "router N-blocks are the fewest that fit");
    }
    need((512u >> 6) + 1u == 9u && (256u >> 6) + 1u == 5u && (64u >> 6) + 1u == 2u, "9 / 5 / 2 router blocks");
}

// 3. Host model of the prefill routing for one chunk (`valid_len` tokens).
struct RouteLite {
    uint16_t exp_id[10];
    uint16_t wt_bf16[10];
    uint16_t sh_gate_bf16;
};

// top10_brisc_rows / run_moe_top10_trisc on one token: `faces` holds 33 faces x 16 logits; only faces < E/16 are scanned.
inline RouteLite model_route(const std::vector<uint16_t> &faces, uint32_t e_cnt, uint32_t top_k) {
    const uint32_t n_exp_s = e_cnt >> 4;
    int32_t tk[10];
    uint16_t tb[10];
    uint32_t ti[10];
    for (uint32_t k = 0u; k < 10u; ++k) {
        tk[k] = -32769;
        tb[k] = 0u;
        ti[k] = 0xFFFFFFFFu;
    }
    int32_t k9 = -32769;
    uint32_t i9 = 0xFFFFFFFFu;
    for (uint32_t f = 0u; f < n_exp_s; ++f) {
        for (uint32_t c = 0u; c < 16u; ++c) {
            const uint16_t b = faces[f * 16u + c];
            const int32_t kv = sort_key(b);
            const uint32_t e = f * 16u + c;
            if (kv >= k9 && (kv > k9 || e < i9)) {
                uint32_t p = 9u;
                while (p > 0u && (kv > tk[p - 1u] || (kv == tk[p - 1u] && e < ti[p - 1u]))) {
                    tk[p] = tk[p - 1u];
                    tb[p] = tb[p - 1u];
                    ti[p] = ti[p - 1u];
                    --p;
                }
                tk[p] = kv;
                tb[p] = b;
                ti[p] = e;
                k9 = tk[9];
                i9 = ti[9];
            }
        }
    }
    RouteLite r{};
    std::memset(&r, 0xA5, sizeof(r)); // stale L1: lanes k >= K must be filled by the BRISC pass below
    const float max_l = bf16_to_f32(tb[0]);
    float ews[10], sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        ews[k] = std::exp(bf16_to_f32(tb[k]) - max_l);
        sum += ews[k];
    }
    for (uint32_t k = 0u; k < top_k; ++k) {
        r.exp_id[k] = uint16_t(ti[k]);
        r.wt_bf16[k] = f32_to_bf16(ews[k] / sum);
    }
    const float sg = bf16_to_f32(faces[n_exp_s * 16u]); // shared gate: face E/16, column 0
    r.sh_gate_bf16 = f32_to_bf16(1.0f / (1.0f + std::exp(-sg)));
    return r;
}

inline void model_chunk(uint32_t e_cnt, uint32_t top_k, uint32_t valid_len, uint32_t seed) {
    uint32_t st = seed;
    auto rnd = [&]() {
        st = st * 1664525u + 1013904223u;
        return st >> 8;
    };
    const uint32_t n_exp_s = e_cnt >> 4;
    std::vector<RouteLite> tr(valid_len);
    for (uint32_t t = 0u; t < valid_len; ++t) {
        std::vector<uint16_t> faces(33u * 16u);
        for (uint32_t i = 0u; i < faces.size(); ++i) {
            const float v = (float(rnd() % 20001u) - 10000.0f) / 1000.0f;
            faces[i] = f32_to_bf16(v);
        }
        for (uint32_t i = (n_exp_s + 1u) * 16u; i < faces.size(); ++i) faces[i] = f32_to_bf16(1.0e30f); // poison
        faces[n_exp_s * 16u] = f32_to_bf16(0.25f);
        for (uint32_t c = 1u; c < 16u; ++c) faces[n_exp_s * 16u + c] = f32_to_bf16(1.0e30f); // poison beside sh_gate
        faces[7u] = f32_to_bf16(50.0f); // expert 7 in every token: the extract's full-expert fast path
        tr[t] = model_route(faces, e_cnt, top_k);
        // pf_moe_route_and_group: BRISC fills lanes k >= K after the TRISC rows land.
        for (uint32_t k = top_k; k < 10u; ++k) {
            tr[t].exp_id[k] = uint16_t(TT_Q38_MAX_EXPERTS);
            tr[t].wt_bf16[k] = 0u;
        }
        need(std::fabs(bf16_to_f32(tr[t].sh_gate_bf16) - 1.0f / (1.0f + std::exp(-0.25f))) < 4e-3f, "sh_gate face");
        float wsum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            need(tr[t].exp_id[k] < e_cnt, "selected expert < E");
            for (uint32_t j = 0u; j < k; ++j) need(tr[t].exp_id[j] != tr[t].exp_id[k], "distinct experts");
            wsum += bf16_to_f32(tr[t].wt_bf16[k]);
        }
        need(std::fabs(wsum - 1.0f) < 0.02f, "softmax over K sums to 1");
    }
    // Histogram over k < K only (an exp_id of 512 would index past loc_hist[512]).
    std::vector<uint32_t> hist(TT_Q38_MAX_EXPERTS, 0u);
    for (uint32_t t = 0u; t < valid_len; ++t)
        for (uint32_t k = 0u; k < top_k; ++k) ++hist[tr[t].exp_id[k]];
    uint32_t tot = 0u;
    for (uint32_t e = 0u; e < TT_Q38_MAX_EXPERTS; ++e) {
        need(e < e_cnt || hist[e] == 0u, "no route to an expert >= E");
        tot += hist[e];
    }
    need(tot == valid_len * top_k, "histogram total = valid_len * K");
    // pf_moe_extract_both_waves: every routed expert is a task; a full expert takes the fast path.
    std::vector<int16_t> head(TT_Q38_MAX_EXPERTS + 1u, int16_t(-1)); // [512] = the sentinel's head
    std::vector<uint32_t> hits(TT_Q38_MAX_EXPERTS, 0u);
    int16_t nm = 0;
    for (uint32_t e = 0u; e < TT_Q38_MAX_EXPERTS; ++e) {
        if (hist[e] == 0u) continue;
        if (hist[e] == valid_len) {
            for (uint32_t t = 0u; t < valid_len; ++t) {
                uint32_t found = 0u;
                for (uint32_t k = 0u; k < 10u; ++k) found += (tr[t].exp_id[k] == e) ? 1u : 0u; // 10 lanes, as the firmware
                need(found == 1u, "fast path finds the expert once per token");
                ++hits[e];
            }
        } else {
            head[e] = nm++;
        }
    }
    need(head[TT_Q38_MAX_EXPERTS] < 0, "head[512] stays -1");
    for (uint32_t t = 0u; t < valid_len; ++t) {
        int32_t all = -1;
        int32_t h[10];
        for (uint32_t k = 0u; k < 10u; ++k) {
            h[k] = head[tr[t].exp_id[k]];
            all &= h[k];
        }
        if (all < 0) continue;
        for (uint32_t k = 0u; k < 10u; ++k) {
            if (h[k] >= 0) {
                need(k < top_k, "a sentinel lane emitted");
                ++hits[tr[t].exp_id[k]];
            }
        }
    }
    uint32_t n_hits = 0u;
    for (uint32_t e = 0u; e < TT_Q38_MAX_EXPERTS; ++e) {
        need(hits[e] == hist[e], "extract hits = histogram count");
        n_hits += hits[e];
    }
    need(n_hits == valid_len * top_k, "extract emits valid_len * K hits");
}

// 4. The TRISC sigmoid before and after the one-expf form (copies of trisc_gdn.h's trisc_expf / rsqrtf / recipf).
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
[[gnu::noinline]] inline float t_expf(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    constexpr float kLog2E = 1.4426950408889634f, kLn2Hi = 0.693145751953125f, kLn2Lo = 1.428606765330187e-6f;
    constexpr float kMagic = 12582912.0f;
    const float z_rnd = x * kLog2E + kMagic;
    uint32_t zu;
    std::memcpy(&zu, &z_rnd, 4u);
    const int32_t n = int32_t(zu) - int32_t(0x4B400000u);
    const float fn = z_rnd - kMagic;
    const float r = (x - fn * kLn2Hi) - fn * kLn2Lo;
    float p = 1.0f / 120.0f;
    p = p * r + 1.0f / 24.0f;
    p = p * r + 1.0f / 6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    const uint32_t sb = uint32_t(n + 127) << 23;
    float sc;
    std::memcpy(&sc, &sb, 4u);
    return p * sc;
}
[[gnu::noinline]] inline float t_recipf(float x) {
    uint32_t i;
    std::memcpy(&i, &x, 4u);
    i = 0x5F3759DFu - (i >> 1);
    float y;
    std::memcpy(&y, &i, 4u);
    const float hx = 0.5f * x;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y * y;
}
[[gnu::noinline]] inline float t_sigmoid_old(float x) {
    if (x >= 0.0f) return t_recipf(1.0f + t_expf(-x));
    const float e = t_expf(x);
    return e * t_recipf(1.0f + e);
}
[[gnu::noinline]] inline float t_sigmoid_new(float x) {
    const bool pos = (x >= 0.0f);
    const float e = t_expf(pos ? -x : x);
    const float r = t_recipf(1.0f + e);
    return pos ? r : (e * r);
}
#pragma GCC pop_options

inline void test_sigmoid_forms() {
    for (uint32_t b = 0u; b < 65536u; ++b) {
        const float x = bf16_to_f32(uint16_t(b));
        if (!std::isfinite(x)) continue;
        const float a = t_sigmoid_old(x), c = t_sigmoid_new(x);
        uint32_t ua, uc;
        std::memcpy(&ua, &a, 4u);
        std::memcpy(&uc, &c, 4u);
        need(ua == uc, "one-expf sigmoid differs at bf16 " + std::to_string(b));
    }
}

} // namespace q38b1b_pf_test

static void test_b1b_pf_math() {
    using namespace q38b1b_pf_test;
    test_trisc_arg_pack();
    test_router_geometry();
    const uint32_t es[] = {64u, 192u, 256u, 512u};
    const uint32_t ks[] = {1u, 2u, 4u, 8u, 9u, 10u};
    uint32_t seed = 1u;
    for (uint32_t e : es)
        for (uint32_t k : ks) model_chunk(e, k, 96u, seed++);
    test_sigmoid_forms();
    std::printf("b1b prefill: TRISC arg word, router geometry, route/hist/extract model (E 64-512, K 1-10), sigmoid: pass\n");
}
