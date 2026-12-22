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
    for (uint32_t j = 0u; j < hc; ++j) {
        p.pre[j] = q38_sigmoid(mix[j] * scale[0] + base[j]) + hc_eps;
        p.post[j] = 2.0f * q38_sigmoid(mix[hc + j] * scale[1] + base[hc + j]);
    }
    float c[hc * hc];
    for (uint32_t j = 0u; j < hc; ++j) {                                       // row softmax over the destination k, + eps
        float row[hc];
        float m = -3.0e38f;
        for (uint32_t k = 0u; k < hc; ++k) {
            row[k] = mix[2u * hc + j * hc + k] * scale[2] + base[2u * hc + j * hc + k];
            m = row[k] > m ? row[k] : m;
        }
        float s = 0.0f;
        for (uint32_t k = 0u; k < hc; ++k) {
            row[k] = q38_expf(row[k] - m);
            s = s + row[k];
        }
        const float rs = q38_recipf(s);
        for (uint32_t k = 0u; k < hc; ++k) {
            c[j * hc + k] = row[k] * rs + hc_eps;
        }
    }
    auto col_norm = [&]() {
        for (uint32_t k = 0u; k < hc; ++k) {
            float s = 0.0f;
            for (uint32_t j = 0u; j < hc; ++j) {
                s = s + c[j * hc + k];
            }
            const float r = q38_recipf(s + hc_eps);
            for (uint32_t j = 0u; j < hc; ++j) {
                c[j * hc + k] = c[j * hc + k] * r;
            }
        }
    };
    col_norm();
    for (uint32_t it = 1u; it < iters; ++it) {
        for (uint32_t j = 0u; j < hc; ++j) {
            float s = 0.0f;
            for (uint32_t k = 0u; k < hc; ++k) {
                s = s + c[j * hc + k];
            }
            const float r = q38_recipf(s + hc_eps);
            for (uint32_t k = 0u; k < hc; ++k) {
                c[j * hc + k] = c[j * hc + k] * r;
            }
        }
        col_norm();
    }
    for (uint32_t i = 0u; i < hc * hc; ++i) {
        p.comb[i] = c[i];
    }
}

// Root: the owners' partials summed in owner order, then the mixes, Sinkhorn and the input norm's scale.
static inline void ds41_mhc_root(const float *parts, uint32_t n_owners, const float *scale, const float *base, float eps, float hc_eps,
                                 uint32_t iters, Ds41MhcParams &p) {
    float sum[TT_DS41_MHC_PART_FLOATS];
    for (uint32_t i = 0u; i < TT_DS41_MHC_PART_FLOATS; ++i) {
        sum[i] = parts[i];
    }
    for (uint32_t o = 1u; o < n_owners; ++o) {
        for (uint32_t i = 0u; i < TT_DS41_MHC_PART_FLOATS; ++i) {
            sum[i] = sum[i] + parts[o * TT_DS41_MHC_PART_FLOATS + i];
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
    for (uint32_t d = 0u; d < TT_DS41_MHC_DIMS; ++d) {
        float old[TT_DS41_HC];
        for (uint32_t j = 0u; j < TT_DS41_HC; ++j) {
            old[j] = h[j * TT_DS41_MHC_DIMS + d];
        }
        for (uint32_t k = 0u; k < TT_DS41_HC; ++k) {
            float acc = p.comb[k] * old[0];
            for (uint32_t j = 1u; j < TT_DS41_HC; ++j) {
                acc = acc + p.comb[j * TT_DS41_HC + k] * old[j];
            }
            h[k * TT_DS41_MHC_DIMS + d] = p.post[k] * y[d] + acc;
        }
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
