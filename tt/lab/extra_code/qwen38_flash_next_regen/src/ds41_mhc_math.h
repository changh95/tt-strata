// tt-strata Q-D D3-3b: the arithmetic of DeepSeek-V4.1-Flash's mHC (4 residual streams mixed by Sinkhorn-normalised matrices around
// every attention and FFN sub-block; model.py Block.hc_mixes / hc_pre / hc_post, tt/ref/ds_ref.py hc_* functions), written once for
// the firmware (ds41_mhc.h) and the host proxy (ds41_bm_check.cpp). Scalar FP32 in a fixed order with qwen38_math.h's functions,
// compiled with -ffp-contract=off on both sides, so the device and the proxy compute the same bits.
//
// Layout (docs/tt/deepseek-lab.md "D3-0"): the state h [4][5120] FP32 is held by TT_DS41_MHC_OWNERS owner cores, owner o holding
// dims [64 o, 64 o + 64) of all 4 streams, so the pre-mix and the post-mix are local to an owner. hc_fn [24][4 * 5120] is stored
// owner-major: owner o's block is [24][4][64] (fn[i][j * 5120 + 64 o + d]).
#pragma once

#include <stdint.h>

#include "ds41_fw.h"
#include "qwen38_math.h"

#define TT_DS41_MHC_OWNERS 80u
#define TT_DS41_MHC_DIMS (TT_DS41_DIM / TT_DS41_MHC_OWNERS)                      // 64 dims an owner
#define TT_DS41_MHC_FN_FLOATS (TT_DS41_HC_MIX * TT_DS41_HC * TT_DS41_MHC_DIMS)  // 6,144 floats = 24 KB (scalar layout)
#define TT_DS41_MHC_FN_BYTES (2u * (TT_DS41_HC * TT_DS41_MHC_DIMS / 16u) * 512u) // Phase 1-C: 2 BF16 tensix strips (K=256) = 16 KB
#define TT_DS41_MHC_PART_FLOATS 32u                                            // ss_h, mixes[24], ss_x, pad

static_assert(TT_DS41_MHC_OWNERS * TT_DS41_MHC_DIMS == TT_DS41_DIM);

// The 128-byte block the root computes and every core receives.
struct Ds41MhcParams {
    float pre[TT_DS41_HC];                  // this sub-block's pre-mix (the NEXT sub-block's input weights)
    float post[TT_DS41_HC];
    float comb[TT_DS41_HC * TT_DS41_HC];    // comb[j * 4 + k]: source stream j, destination k
    float r_x;                              // rsqrt(mean(x^2) + eps) of this sub-block's pre-mixed input x
    float pad[7];
};
static_assert(sizeof(Ds41MhcParams) == 128u);

// Owner: the non-matvec partials (Phase 1-C: part[1..24] come from FPU hc_fn @ h): part[0] = sum h^2, x[d] = sum_j pre_in[j] h[j][d],
// part[25] = sum x^2, part[26..31] = 0.
static inline void ds41_mhc_owner_ss_x(const float *h, const float *pre_in, float *part, float *x) {
    float ss = 0.0f;
    for (uint32_t j = 0u; j < TT_DS41_HC; ++j) {
        for (uint32_t d = 0u; d < TT_DS41_MHC_DIMS; ++d) {
            const float v = h[j * TT_DS41_MHC_DIMS + d];
            ss = ss + v * v;
        }
    }
    part[0] = ss;
    float sx = 0.0f;
    for (uint32_t d = 0u; d < TT_DS41_MHC_DIMS; ++d) {
        float a = pre_in[0] * h[d];
        for (uint32_t j = 1u; j < TT_DS41_HC; ++j) {
            a = a + pre_in[j] * h[j * TT_DS41_MHC_DIMS + d];
        }
        x[d] = a;
        sx = sx + a * a;
    }
    part[1u + TT_DS41_HC_MIX] = sx;
    for (uint32_t i = 2u + TT_DS41_HC_MIX; i < TT_DS41_MHC_PART_FLOATS; ++i) {
        part[i] = 0.0f;
    }
}

// Owner: the 26 partials of its dims. part[0] = sum h^2, part[1 + i] = sum fn[i] . h (j outer, d inner), part[25] = sum x^2;
// x[d] = sum_j pre_in[j] h[j][d] (hc_pre with the previous sub-block's pre-mix).
static inline void ds41_mhc_owner_partials(const float *fn, const float *h, const float *pre_in, float *part, float *x) {
    ds41_mhc_owner_ss_x(h, pre_in, part, x);
    for (uint32_t i = 0u; i < TT_DS41_HC_MIX; ++i) {
        const float *f = fn + i * TT_DS41_HC * TT_DS41_MHC_DIMS;
        float acc = 0.0f;
        for (uint32_t k = 0u; k < TT_DS41_HC * TT_DS41_MHC_DIMS; ++k) {
            acc = acc + f[k] * h[k];
        }
        part[1u + i] = acc;
    }
}

// kernel.py hc_split_sinkhorn on one token's 24 mixes (ds_ref.hc_split_sinkhorn): divisions as multiplications by q38_recipf.
static inline void ds41_hc_split_sinkhorn(const float *mix, const float *scale, const float *base, float hc_eps, uint32_t iters,
                                          Ds41MhcParams &p) {
    constexpr uint32_t hc = TT_DS41_HC;
    const float s0 = scale[0], s1 = scale[1], s2 = scale[2];
    for (uint32_t j = 0u; j < hc; ++j) {
        p.pre[j] = q38_sigmoid(mix[j] * s0 + base[j]) + hc_eps;
        p.post[j] = 2.0f * q38_sigmoid(mix[hc + j] * s1 + base[hc + j]);
    }
    float c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33;
    auto init_row = [&](uint32_t j, float &a0, float &a1, float &a2, float &a3) {
        const uint32_t off = 2u * hc + j * hc;
        float r0 = mix[off + 0u] * s2 + base[off + 0u];
        float r1 = mix[off + 1u] * s2 + base[off + 1u];
        float r2 = mix[off + 2u] * s2 + base[off + 2u];
        float r3 = mix[off + 3u] * s2 + base[off + 3u];
        float m = r0 > r1 ? r0 : r1;
        m = r2 > m ? r2 : m;
        m = r3 > m ? r3 : m;
        r0 = q38_expf(r0 - m);
        r1 = q38_expf(r1 - m);
        r2 = q38_expf(r2 - m);
        r3 = q38_expf(r3 - m);
        const float rs = q38_recipf(((r0 + r1) + r2) + r3);
        a0 = r0 * rs + hc_eps;
        a1 = r1 * rs + hc_eps;
        a2 = r2 * rs + hc_eps;
        a3 = r3 * rs + hc_eps;
    };
    init_row(0u, c00, c01, c02, c03);
    init_row(1u, c10, c11, c12, c13);
    init_row(2u, c20, c21, c22, c23);
    init_row(3u, c30, c31, c32, c33);
    auto norm4 = [&](float &a0, float &a1, float &a2, float &a3) {
        const float r = q38_recipf((((a0 + a1) + a2) + a3) + hc_eps);
        a0 = a0 * r;
        a1 = a1 * r;
        a2 = a2 * r;
        a3 = a3 * r;
    };
    norm4(c00, c10, c20, c30);
    norm4(c01, c11, c21, c31);
    norm4(c02, c12, c22, c32);
    norm4(c03, c13, c23, c33);
    for (uint32_t it = 1u; it < iters; ++it) {
        norm4(c00, c01, c02, c03);
        norm4(c10, c11, c12, c13);
        norm4(c20, c21, c22, c23);
        norm4(c30, c31, c32, c33);
        norm4(c00, c10, c20, c30);
        norm4(c01, c11, c21, c31);
        norm4(c02, c12, c22, c32);
        norm4(c03, c13, c23, c33);
    }
    p.comb[0] = c00; p.comb[1] = c01; p.comb[2] = c02; p.comb[3] = c03;
    p.comb[4] = c10; p.comb[5] = c11; p.comb[6] = c12; p.comb[7] = c13;
    p.comb[8] = c20; p.comb[9] = c21; p.comb[10] = c22; p.comb[11] = c23;
    p.comb[12] = c30; p.comb[13] = c31; p.comb[14] = c32; p.comb[15] = c33;
}

// Root: the owners' partials summed in owner order, then the mixes, Sinkhorn and the input norm's scale.
static inline void ds41_mhc_root(const float *parts, uint32_t n_owners, const float *scale, const float *base, float eps, float hc_eps,
                                 uint32_t iters, Ds41MhcParams &p) {
    constexpr uint32_t kUsed = 2u + TT_DS41_HC_MIX;                         // 26 active floats (26..31 are pad 0)
    float sum[kUsed];
    for (uint32_t i = 0u; i < kUsed; ++i) {
        sum[i] = parts[i];
    }
    for (uint32_t o = 1u; o < n_owners; ++o) {
        const float *po = parts + o * TT_DS41_MHC_PART_FLOATS;
        for (uint32_t i = 0u; i < kUsed; ++i) {
            sum[i] = sum[i] + po[i];
        }
    }
    constexpr float inv_flat = 1.0f / float(TT_DS41_HC * TT_DS41_DIM);
    constexpr float inv_dim = 1.0f / float(TT_DS41_DIM);
    const float r = q38_rsqrtf(sum[0] * inv_flat + eps);
    float mix[TT_DS41_HC_MIX];
    for (uint32_t i = 0u; i < TT_DS41_HC_MIX; ++i) {
        mix[i] = sum[1u + i] * r;
    }
    ds41_hc_split_sinkhorn(mix, scale, base, hc_eps, iters, p);
    p.r_x = q38_rsqrtf(sum[1u + TT_DS41_HC_MIX] * inv_dim + eps);
    for (uint32_t i = 0u; i < 7u; ++i) {
        p.pad[i] = 0.0f;
    }
}

// Owner: its 64 dims of rms_norm(x) * w as BF16.
static inline void ds41_mhc_owner_norm(const float *x, float r_x, const float *w, uint16_t *out) {
    for (uint32_t d = 0u; d < TT_DS41_MHC_DIMS; ++d) {
        out[d] = q38_f32_to_bf16(x[d] * r_x * w[d]);
    }
}

// Owner: hc_post in place: h[k][d] = post[k] y[d] + sum_j comb[j][k] h_old[j][d] (j ascending).
static inline void ds41_mhc_owner_post(float *h, const float *y, const Ds41MhcParams &p) {
    const float p0 = p.post[0], p1 = p.post[1], p2 = p.post[2], p3 = p.post[3];
    const float c00 = p.comb[0], c01 = p.comb[1], c02 = p.comb[2], c03 = p.comb[3];
    const float c10 = p.comb[4], c11 = p.comb[5], c12 = p.comb[6], c13 = p.comb[7];
    const float c20 = p.comb[8], c21 = p.comb[9], c22 = p.comb[10], c23 = p.comb[11];
    const float c30 = p.comb[12], c31 = p.comb[13], c32 = p.comb[14], c33 = p.comb[15];
    float *h0 = h, *h1 = h + TT_DS41_MHC_DIMS, *h2 = h + 2u * TT_DS41_MHC_DIMS, *h3 = h + 3u * TT_DS41_MHC_DIMS;
    for (uint32_t d = 0u; d < TT_DS41_MHC_DIMS; ++d) {
        const float o0 = h0[d], o1 = h1[d], o2 = h2[d], o3 = h3[d], yd = y[d];
        h0[d] = p0 * yd + (((c00 * o0 + c10 * o1) + c20 * o2) + c30 * o3);
        h1[d] = p1 * yd + (((c01 * o0 + c11 * o1) + c21 * o2) + c31 * o3);
        h2[d] = p2 * yd + (((c02 * o0 + c12 * o1) + c22 * o2) + c32 * o3);
        h3[d] = p3 * yd + (((c03 * o0 + c13 * o1) + c23 * o2) + c33 * o3);
    }
}

// Engram (model.py Engram.forward after wkv; ds_ref.engram_gate) on the owners: for copy j, sum h_j^2, sum key_j^2 and
// sum (h_j * qk_j) * key_j over the owner's 64 dims (d ascending) -> part[3 j .. 3 j + 2]; part[12..] = 0.
static inline void ds41_engram_owner_partials(const float *h, const float *key, const float *qk, float *part) {
    for (uint32_t j = 0u; j < TT_DS41_HC; ++j) {
        const float *hj = h + j * TT_DS41_MHC_DIMS, *kj = key + j * TT_DS41_MHC_DIMS, *qj = qk + j * TT_DS41_MHC_DIMS;
        float sh = 0.0f, sk = 0.0f, dt = 0.0f;
        for (uint32_t d = 0u; d < TT_DS41_MHC_DIMS; ++d) {
            sh = sh + hj[d] * hj[d];
            sk = sk + kj[d] * kj[d];
            dt = dt + (hj[d] * qj[d]) * kj[d];
        }
        part[3u * j] = sh;
        part[3u * j + 1u] = sk;
        part[3u * j + 2u] = dt;
    }
    for (uint32_t i = 3u * TT_DS41_HC; i < TT_DS41_MHC_PART_FLOATS; ++i) {
        part[i] = 0.0f;
    }
}

// Root: the 4 gates from the owners' partials (owner order): rstd = rsqrt(mean h^2 + eps) rsqrt(mean key^2 + eps),
// dot = sum * rstd * 5120^-0.5, gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)).
static inline void ds41_engram_gates(const float *parts, uint32_t n_owners, float eps, float *gate) {
    float sum[3u * TT_DS41_HC];
    for (uint32_t i = 0u; i < 3u * TT_DS41_HC; ++i) {
        sum[i] = parts[i];
    }
    for (uint32_t o = 1u; o < n_owners; ++o) {
        for (uint32_t i = 0u; i < 3u * TT_DS41_HC; ++i) {
            sum[i] = sum[i] + parts[o * TT_DS41_MHC_PART_FLOATS + i];
        }
    }
    constexpr float inv_dim = 1.0f / float(TT_DS41_DIM);
    constexpr float inv_sqrt_dim = 0.013975424859373685f;              // 5120 ^ -0.5
    for (uint32_t j = 0u; j < TT_DS41_HC; ++j) {
        const float rstd = q38_rsqrtf(sum[3u * j] * inv_dim + eps) * q38_rsqrtf(sum[3u * j + 1u] * inv_dim + eps);
        const float dot = sum[3u * j + 2u] * rstd * inv_sqrt_dim;
        const float a = q38_fabsf(dot);
        const float r = q38_sqrtf(a > 1e-6f ? a : 1e-6f);
        gate[j] = q38_sigmoid(dot < 0.0f ? -r : r);
    }
}

// Owner: h_j += gate_j * value (its 64 dims).
static inline void ds41_engram_owner_add(float *h, const float *value, const float *gate) {
    for (uint32_t j = 0u; j < TT_DS41_HC; ++j) {
        for (uint32_t d = 0u; d < TT_DS41_MHC_DIMS; ++d) {
            h[j * TT_DS41_MHC_DIMS + d] = h[j * TT_DS41_MHC_DIMS + d] + gate[j] * value[d];
        }
    }
}

// Owner, the final collapse (model.py:1271, ds_ref: hc_pre with the last FFN's pre-mix): x = sum_j pre_j h_j and its sum of squares
// in part[0] (part[1..] = 0).
static inline void ds41_collapse_owner(const float *h, const float *pre, float *x, float *part) {
    float sx = 0.0f;
    for (uint32_t d = 0u; d < TT_DS41_MHC_DIMS; ++d) {
        float a = pre[0] * h[d];
        for (uint32_t j = 1u; j < TT_DS41_HC; ++j) {
            a = a + pre[j] * h[j * TT_DS41_MHC_DIMS + d];
        }
        x[d] = a;
        sx = sx + a * a;
    }
    part[0] = sx;
    for (uint32_t i = 1u; i < TT_DS41_MHC_PART_FLOATS; ++i) {
        part[i] = 0.0f;
    }
}

static inline float ds41_collapse_scale(const float *parts, uint32_t n_owners, float eps) {
    float s = parts[0];
    for (uint32_t o = 1u; o < n_owners; ++o) {
        s = s + parts[o * TT_DS41_MHC_PART_FLOATS];
    }
    return q38_rsqrtf(s * (1.0f / float(TT_DS41_DIM)) + eps);
}

// The greedy token: the first index of the largest logit (torch.argmax), v[0 .. n).
static inline uint32_t ds41_argmax(const float *v, uint32_t n, float &best) {
    uint32_t bi = 0u;
    best = v[0];
    for (uint32_t i = 1u; i < n; ++i) {
        if (v[i] > best) {
            best = v[i];
            bi = i;
        }
    }
    return bi;
}
