// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Full-R<=32 top-32 (fast -O2 LDM scan + O(32) two-pointer LDM merge + 2-stage parallel row tree),
// full-vocab LSE, and exact ShardedStripMask + speculative-prefix penalty helpers for Track 2 LM Head.
#pragma once

#include "qwen38_bm_ple.h"

namespace q38bm {

struct BmWorkerTop1 {
    float val[TT_BM_MAX_ROWS];   // 128 B
    int32_t tok[TT_BM_MAX_ROWS]; // 128 B
};
static_assert(sizeof(BmWorkerTop1) == 256u);

struct BmRowTop32 {
    float val[32];   // 128 B
    int32_t tok[32]; // 128 B
};
static_assert(sizeof(BmRowTop32) == 256u);

struct BmRowLse {
    float m;
    float s;
    uint32_t pad[2];
};
static_assert(sizeof(BmRowLse) == 16u);

struct BmRowsLse {
    float m[TT_BM_MAX_ROWS]; // 128 B
    float s[TT_BM_MAX_ROWS]; // 128 B
};
static_assert(sizeof(BmRowsLse) == 256u);

struct BmRowPkt {
    float val[32];
    int32_t tok[32];
    float lse_m;
    float lse_s;
    uint32_t pad[2];
};
static_assert(sizeof(BmRowPkt) == 272u);

struct BmSpecHit {
    uint16_t local_i;
    uint16_t bit;
    uint8_t u;
    uint8_t row_mask;
};

static inline int32_t bm_head_sort_key(float x) {
    uint32_t u = q38_f32_to_u32(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u)
        return int32_t(0x80000000u);
    if (u == 0x80000000u)
        u = 0u;
    return int32_t(u ^ (uint32_t(int32_t(u) >> 31) >> 1));
}

static inline bool bm_top_better(float va, int32_t ta, float vb, int32_t tb) {
    return (va > vb) || (va == vb && ta < tb);
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_lse_merge(float &ma, float &sa, float mb, float sb, float inv_t) {
    if (sb == 0.0f)
        return;
    if (sa == 0.0f) {
        ma = mb;
        sa = sb;
        return;
    }
    if (mb > ma) {
        const float d = (ma - mb) * inv_t;
        sa = sb + ((d > -25.0f) ? (sa * q38_expf(d)) : 0.0f);
        ma = mb;
    } else {
        const float d = (mb - ma) * inv_t;
        if (d > -25.0f)
            sa += sb * q38_expf(d);
    }
}

// Fast O(32) two-pointer merge of sorted L1 `src` into sorted LDM `(dv, dt)` (~0.08 us!).
[[gnu::noinline, gnu::optimize("Os")]] static void bm_merge_row32_ldm(float dv[32], int32_t dt[32],
                                                                      const BmRowTop32 &src) {
    const float s0 = src.val[0];
    if (s0 < dv[31] || (s0 == dv[31] && src.tok[0] >= dt[31]))
        return;
    float ov[32];
    int32_t ot[32];
    uint32_t ia = 0u, ib = 0u;
    float sb = s0;
    int32_t tb = src.tok[0];
    for (uint32_t k = 0u; k < 32u; ++k) {
        const float sa = dv[ia];
        const int32_t ta = dt[ia];
        if (bm_top_better(sa, ta, sb, tb)) {
            ov[k] = sa;
            ot[k] = ta;
            ++ia;
        } else {
            ov[k] = sb;
            ot[k] = tb;
            if (++ib < 32u) {
                sb = src.val[ib];
                tb = src.tok[ib];
            } else {
                sb = -1e30f;
                tb = 0x7FFFFFFF;
            }
        }
    }
    for (uint32_t k = 0u; k < 32u; ++k) {
        dv[k] = ov[k];
        dt[k] = ot[k];
    }
}

static inline float bm_sort_key_to_f32(int32_t k) {
    if (k == int32_t(0x80000000u))
        return -1e30f;
    const uint32_t uk = uint32_t(k);
    return q38_u32_to_f32(uk ^ (uint32_t(k >> 31) >> 1));
}

struct BmHeapNode {
    int32_t key;
    int32_t tok;
};
static_assert(sizeof(BmHeapNode) == 8u);

static inline bool bm_heap_worse(int32_t ka, int32_t ta, int32_t kb, int32_t tb) {
    return (ka < kb) || (ka == kb && ta > tb);
}

[[gnu::noinline]] static void bm_heap_sift_down_soa(float hv[32], int32_t ht[32], uint32_t p, float vv, int32_t tk) {
    while (p < 16u) {
        uint32_t c = (p << 1) + 1u;
        float cv = hv[c];
        if (c + 1u < 32u) {
            const float rv = hv[c + 1u];
            if (rv < cv || (rv == cv && ht[c + 1u] > ht[c])) {
                ++c;
                cv = rv;
            }
        }
        if (vv < cv)
            break;
        if (vv == cv && tk >= ht[c])
            break;
        hv[p] = cv;
        ht[p] = ht[c];
        p = c;
    }
    hv[p] = vv;
    ht[p] = tk;
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_heap_build_soa(float hv[32], int32_t ht[32], float &out_v,
                                                                     int32_t &out_t) {
    for (int32_t p = 15; p >= 0; --p) {
        bm_heap_sift_down_soa(hv, ht, uint32_t(p), hv[p], ht[p]);
    }
    out_v = hv[0];
    out_t = ht[0];
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_heap_to_row32_soa(const float hv[32], const int32_t ht[32],
                                                                        BmRowTop32 &dst) {
    float v[32];
    int32_t t[32];
    for (uint32_t i = 0u; i < 32u; ++i) {
        v[i] = hv[i];
        t[i] = ht[i];
    }
    // Extract existing 32-element min-heap in descending order (`dst[31]` worst -> `dst[0]` best): O(32 log 32)!
    for (int32_t end = 31; end >= 0; --end) {
        dst.val[end] = v[0];
        dst.tok[end] = t[0];
        if (end == 0)
            break;
        const float vv = v[end];
        const int32_t vt = t[end];
        uint32_t p = 0u;
        const uint32_t lim = uint32_t(end);
        while ((p << 1) + 1u < lim) {
            uint32_t c = (p << 1) + 1u;
            float cv = v[c];
            if (c + 1u < lim) {
                const float rv = v[c + 1u];
                if (rv < cv || (rv == cv && t[c + 1u] > t[c])) {
                    ++c;
                    cv = rv;
                }
            }
            if (vv < cv || (vv == cv && vt >= t[c]))
                break;
            v[p] = cv;
            t[p] = t[c];
            p = c;
        }
        v[p] = vv;
        t[p] = vt;
    }
}

static inline float bm_fmaxf(float a, float b) {
    float out;
    asm("fmax.s %0, %1, %2" : "=f"(out) : "f"(a), "f"(b));
    return out;
}

[[gnu::noinline, gnu::optimize("O2")]] static float bm_row16_max_f32(const float *yr) {
    const float m0 = bm_fmaxf(bm_fmaxf(yr[0], yr[1]), bm_fmaxf(yr[2], yr[3]));
    const float m1 = bm_fmaxf(bm_fmaxf(yr[4], yr[5]), bm_fmaxf(yr[6], yr[7]));
    const float m2 = bm_fmaxf(bm_fmaxf(yr[8], yr[9]), bm_fmaxf(yr[10], yr[11]));
    const float m3 = bm_fmaxf(bm_fmaxf(yr[12], yr[13]), bm_fmaxf(yr[14], yr[15]));
    return bm_fmaxf(bm_fmaxf(m0, m1), bm_fmaxf(m2, m3));
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_scan_row16_lse_os(const float *yr, BmRowLse *lse, float inv_t) {
    const float sm = bm_row16_max_f32(yr);
    if (lse->s == 0.0f || (sm - lse->m) * inv_t > -25.0f) {
        float ss = 0.0f;
        for (uint32_t l = 0u; l < 16u; ++l) {
            const float d = (yr[l] - sm) * inv_t;
            if (d > -25.0f)
                ss += q38_expf(d);
        }
        bm_lse_merge(lse->m, lse->s, sm, ss, inv_t);
    }
}

static inline void bm_scan_row16_update_heap(const float *yr, uint32_t tok0, float hv[32], int32_t ht[32], float &min_v,
                                             int32_t &min_t) {
    float vc = min_v;
    int32_t tc = min_t;
    const uint32_t kMaskSent = q38_f32_to_u32(-1e30f);
    for (uint32_t l = 0u; l < 16u; l += 4u) {
        const float v0 = yr[l + 0u], v1 = yr[l + 1u], v2 = yr[l + 2u], v3 = yr[l + 3u];
        const float mx = bm_fmaxf(bm_fmaxf(v0, v1), bm_fmaxf(v2, v3));
        if (__builtin_expect(mx >= vc, 0)) {
            const float vv[4] = {v0, v1, v2, v3};
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float v = vv[j];
                if (v >= vc) {
                    const uint32_t u = q38_f32_to_u32(v);
                    if (u == kMaskSent)
                        continue;
                    const int32_t tk = int32_t(tok0 + l + j);
                    if (v > vc || tk < tc) {
                        bm_heap_sift_down_soa(hv, ht, 0u, (u == 0x80000000u) ? 0.0f : v, tk);
                        vc = hv[0];
                        tc = ht[0];
                    }
                }
            }
        }
    }
    min_v = vc;
    min_t = tc;
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_scan_row16_heap_soa(const float *yr, uint32_t tok0,
                                                                          uint32_t strip_i, bool last_init,
                                                                          float hv[32], int32_t ht[32], float &min_v,
                                                                          int32_t &min_t, BmRowLse *lse, bool need_lse,
                                                                          float inv_t) {
    if (__builtin_expect(need_lse, 0))
        bm_scan_row16_lse_os(yr, lse, inv_t);
    if (__builtin_expect(strip_i < 2u, 0)) {
        const uint32_t off = strip_i * 16u;
        const uint32_t kMaskSent = q38_f32_to_u32(-1e30f);
        for (uint32_t l = 0u; l < 16u; ++l) {
            const float v = yr[l];
            const uint32_t u = q38_f32_to_u32(v);
            if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
                hv[off + l] = -1e30f;
                ht[off + l] = 0x7FFFFFFF;
            } else {
                hv[off + l] = (u == 0x80000000u) ? 0.0f : v;
                ht[off + l] = (u == kMaskSent) ? 0x7FFFFFFF : int32_t(tok0 + l);
            }
        }
        if (last_init)
            bm_heap_build_soa(hv, ht, min_v, min_t);
        return;
    }
    bm_scan_row16_update_heap(yr, tok0, hv, ht, min_v, min_t);
}

// Fast -O2 group scanner (<= 8 rows in ONE call, zero duplicate L1 loads, 3x fmax.s quad fast-reject!).
[[gnu::noinline]] static void bm_scan_grp_top32_fast_o2(const float *yg, uint32_t r0, uint32_t ar, uint32_t tok0,
                                                        uint32_t strip_i, bool last_init, float ldm_hv[][32],
                                                        float l1_hv_hi[][32], int32_t l1_ht[][32], uint32_t kLdmRows,
                                                        float min_v[], int32_t best_t[]) {
    for (uint32_t lr = 0u; lr < ar; ++lr) {
        const uint32_t r = r0 + lr;
        const float *yr = yg + lr * 16u;
        float *hv = (r < kLdmRows) ? ldm_hv[r] : l1_hv_hi[r - kLdmRows];
        int32_t *ht = l1_ht[r];
        if (__builtin_expect(strip_i < 2u, 0)) {
            bm_scan_row16_heap_soa(yr, tok0, strip_i, last_init, hv, ht, min_v[r], best_t[r], nullptr, false, 1.0f);
        } else {
            bm_scan_row16_update_heap(yr, tok0, hv, ht, min_v[r], best_t[r]);
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_collect_spec_hits(const BmCmd &cmd, uint32_t vocab_base,
                                                                        uint32_t total_strips, uint32_t h, uint32_t nh,
                                                                        BmSpecHit hits[32], uint32_t &n_hits,
                                                                        uint32_t spec_mask[2]) {
    n_hits = 0u;
    spec_mask[0] = 0u;
    spec_mask[1] = 0u;
    const uint32_t vocab_end = vocab_base + total_strips * 16u;
    const uint32_t B = cmd.batch_size ? cmd.batch_size : 1u;
    const uint32_t R_u = cmd.rows_per_u ? cmd.rows_per_u : cmd.rows;
    auto add_tok = [&](int32_t tk, uint32_t u, uint8_t rmask) {
        if (tk < 0 || uint32_t(tk) < vocab_base || uint32_t(tk) >= vocab_end)
            return;
        const uint32_t loc = uint32_t(tk) - vocab_base;
        const uint32_t s = loc >> 4;
        if ((s % nh) != h || n_hits >= 32u)
            return;
        const uint32_t li = s / nh;
        hits[n_hits++] = {uint16_t(li), uint16_t(1u << (loc & 15u)), uint8_t(u), rmask};
        const uint32_t bi = (li < 63u) ? li : 63u;
        spec_mask[bi >> 5] |= (1u << (bi & 31u));
    };
    if (R_u > 1u) {
        for (uint32_t u = 0u; u < B; ++u) {
            for (uint32_t j = 0u; j + 1u < R_u; ++j) {
                const uint8_t rmask = uint8_t(((1u << R_u) - 1u) & ~((1u << (j + 1u)) - 1u));
                add_tok(cmd.token_ids[u * R_u + 1u + j], u, rmask);
            }
        }
    } else {
        for (uint32_t u = 0u; u < B; ++u) {
            const uint32_t cnt = (cmd.spec_pen_cnt[u] < TT_BM_MAX_MTP_K) ? cmd.spec_pen_cnt[u] : TT_BM_MAX_MTP_K;
            for (uint32_t j = 0u; j < cnt; ++j)
                add_tok(cmd.spec_pen_toks[u][j], u, 1u);
        }
    }
}

} // namespace q38bm
