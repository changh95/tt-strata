// tt-strata Q-D D3-3c: the scalar arithmetic of DeepSeek-V4.1-Flash's attention (model.py Attention.forward; tt/ref/ds_ref.py
// attention, rope_tail, sparse_attn, rms_norm), written once for the firmware (ds41_attn.h) and the host proxy (ds41_bm_check.cpp),
// compiled with -ffp-contract=off on both sides so the device and the proxy compute the same bits. Matvecs are not here: they run on
// the Tensix FPU (qwen38_proxy.h models them).
#pragma once

#include <stdint.h>

#include "ds41_fw.h"
#include "qwen38_math.h"

#define TT_DS41_ATTN_PARTS 7u                                    // helpers a head: 16 heads x 7 = 112 helpers a chip
#define TT_DS41_ATTN_PART_FLOATS (2u + TT_DS41_HEAD_DIM)         // m, l, o[512]
#define TT_DS41_ATTN_PART_STRIDE 528u                            // floats a partial occupies: 2,112 B, a 64-byte multiple (NOC)
#define TT_DS41_ATTN_NEG_INF (-3.0e38f)

static_assert(TT_DS41_HEADS_CHIP * TT_DS41_ATTN_PARTS == 112u);

// The misc block every core holds at TT_DS41_L1_ATT_MISC_ADDR (floats after the 64-byte desc).
#define TT_DS41_ATT_MISC_QN 16u                                          // q_norm weight [1280]
#define TT_DS41_ATT_MISC_KVN (TT_DS41_ATT_MISC_QN + TT_DS41_Q_LORA)      // kv_norm weight [512]
#define TT_DS41_ATT_MISC_SINK (TT_DS41_ATT_MISC_KVN + TT_DS41_HEAD_DIM)  // sinks of all 64 heads
#define TT_DS41_ATT_MISC_CS (TT_DS41_ATT_MISC_SINK + TT_DS41_HEADS)      // cos / sin pairs of the position [64]
#define TT_DS41_ATT_MISC_EPS (TT_DS41_ATT_MISC_CS + TT_DS41_ROPE_DIM)    // eps
#define TT_DS41_ATT_MISC_FLOATS (TT_DS41_ATT_MISC_EPS + 4u)
static_assert(TT_DS41_ATT_MISC_FLOATS * 4u <= 8192u);

// rms_norm (ds_ref.rms_norm): squares summed in index order, r = rsqrt(ss * (1 / n) + eps), out = x * r * w.
static inline float ds41_rms_scale(const float *x, uint32_t n, float inv_n, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        ss = ss + x[i] * x[i];
    }
    return q38_rsqrtf(ss * inv_n + eps);
}

// RoPE on the last TT_DS41_ROPE_DIM values of a 512-wide vector, adjacent pairs (x[2i], x[2i+1]) times (cos_i + j sin_i)
// (ds_ref.rope_tail; inverse = the conjugate). cs = [cos_0, sin_0, cos_1, sin_1, ...] for the position.
static inline void ds41_rope_tail(float *x, const float *cs, bool inverse) {
    float *t = x + (TT_DS41_HEAD_DIM - TT_DS41_ROPE_DIM);
    for (uint32_t i = 0u; i < TT_DS41_ROPE_DIM / 2u; ++i) {
        const float a = t[2u * i], b = t[2u * i + 1u];
        const float c = cs[2u * i], s = inverse ? -cs[2u * i + 1u] : cs[2u * i + 1u];
        t[2u * i] = a * c - b * s;
        t[2u * i + 1u] = a * s + b * c;
    }
}

// One helper's flash-style partial over its rows (BF16 latents, K = V): s_j = (q . kv_j) * scale (d ascending), m = max s_j,
// l = sum exp(s_j - m), o = sum exp(s_j - m) kv_j (j ascending). No rows: m = NEG_INF, l = 0, o = 0. part = [m, l, o[512]].
static inline void ds41_attn_partial(const float *q, const uint16_t *kv, uint32_t n_rows, float scale, float *part) {
    float *o = part + 2;
    for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
        o[d] = 0.0f;
    }
    float m = TT_DS41_ATTN_NEG_INF;
    float s_row[32];
    for (uint32_t j = 0u; j < n_rows; ++j) {
        const uint16_t *r = kv + j * TT_DS41_HEAD_DIM;
        float acc = 0.0f;
        for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
            acc = acc + q[d] * q38_bf16_to_f32(r[d]);
        }
        s_row[j] = acc * scale;
        m = s_row[j] > m ? s_row[j] : m;
    }
    float l = 0.0f;
    for (uint32_t j = 0u; j < n_rows; ++j) {
        const float e = q38_expf(s_row[j] - m);
        l = l + e;
        const uint16_t *r = kv + j * TT_DS41_HEAD_DIM;
        for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
            o[d] = o[d] + e * q38_bf16_to_f32(r[d]);
        }
    }
    part[0] = m;
    part[1] = l;
}

// A head's output from its parts (TT_DS41_ATTN_PART_STRIDE floats apart) and its sink (sparse_attn's denominator with exp(sink - M)), M = max(m_p, sink), parts in order;
// then the inverse RoPE (model.py:782). out[512] FP32.
static inline void ds41_attn_merge(const float *parts, uint32_t n_parts, float sink, const float *cs, float *out) {
    float mx = sink;
    for (uint32_t p = 0u; p < n_parts; ++p) {
        const float m = parts[p * TT_DS41_ATTN_PART_STRIDE];
        mx = m > mx ? m : mx;
    }
    float den = 0.0f;
    float w[TT_DS41_ATTN_PARTS];
    for (uint32_t p = 0u; p < n_parts; ++p) {
        const float *pp = parts + p * TT_DS41_ATTN_PART_STRIDE;
        w[p] = pp[1] > 0.0f ? q38_expf(pp[0] - mx) : 0.0f;
        den = den + pp[1] * w[p];
    }
    den = den + q38_expf(sink - mx);
    const float rden = q38_recipf(den);
    for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
        float acc = 0.0f;
        for (uint32_t p = 0u; p < n_parts; ++p) {
            acc = acc + parts[p * TT_DS41_ATTN_PART_STRIDE + 2u + d] * w[p];
        }
        out[d] = acc * rden;
    }
    ds41_rope_tail(out, cs, true);
}

// The decode window's rows in ds_ref.window_indices order (oldest first) for position pos: ring slots (pos % W + 1 + i) % W for
// i = 0..W-1, keeping the ones <= pos. Fills slots[] and returns their count (min(pos + 1, W)).
static inline uint32_t ds41_window_slots(uint32_t pos, uint32_t *slots) {
    const uint32_t w = TT_DS41_WINDOW;
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < w; ++i) {
        const uint32_t s = (pos % w + 1u + i) % w;
        if (s <= pos) {
            slots[n++] = s;
        }
    }
    return n;
}

// Part p of TT_DS41_ATTN_PARTS gets rows [first, first + count) of n (19, 19, 18, 18, 18, 18, 18 for 128).
static inline void ds41_attn_part_rows(uint32_t n, uint32_t p, uint32_t &first, uint32_t &count) {
    const uint32_t base = n / TT_DS41_ATTN_PARTS, extra = n % TT_DS41_ATTN_PARTS;
    first = p * base + (p < extra ? p : extra);
    count = base + (p < extra ? 1u : 0u);
}
