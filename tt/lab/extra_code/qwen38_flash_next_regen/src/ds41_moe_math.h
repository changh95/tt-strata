// tt-strata Q-D D3-3e: the scalar arithmetic of DeepSeek-V4.1-Flash's MoE (model.py Gate / Expert / MoE; tt/ref/ds_ref.py route,
// swiglu, moe), written once for the firmware (ds41_moe.h) and the host proxy (ds41_bm_check.cpp), compiled with -ffp-contract=off on
// both sides. The matvecs run on the Tensix FPU (qwen38_proxy.h models them).
#pragma once

#include <stdint.h>

#include "ds41_fw.h"
#include "qwen38_math.h"

#define TT_DS41_ROUTE_SCALE 1.5f
#define TT_DS41_SLOT_MISS 0x8000u          // slot table entry of an expert that is not on the device (the CPU lane computes it)
#define TT_DS41_SLOT_WARM 0x4000u          // Phase S2: Warm SFPU-IQ slot on device (bits 0..13 = warm slot index)
#define TT_DS41_SLOT_MASK 0x3FFFu          // slot index within Hot BFP4 or Warm SFPU-IQ table
#define TT_DS41_MOE_GU_STRIPS (2u * TT_DS41_INTER_CHIP / 16u)    // 72: an expert's w1 then w3 rows of this chip (BFP4, K 5120)
#define TT_DS41_MOE_DN_STRIPS (TT_DS41_DIM_CHIP / 16u)           // 80: its w2 rows of this chip (BFP4, K 2304)
#define TT_DS41_MOE_GROUPS (TT_DS41_TOP_K + 1u)                  // 6 routed + the shared expert
#define TT_DS41_MOE_MISC_BIAS 16u                                // floats after Ds41MoeDesc (64 B) in the misc block: the router bias [384]
#define TT_DS41_MOE_MISC_WARM 400u                               // u32 words after Ds41MoeDesc + bias[384] in the 4 KB misc block: Ds41WarmDesc

// The routing of one token (ds_ref.route): s_e = sqrt(softplus(logit_e)) in FP32; the k experts with the largest s_e + bias_e (ties to
// the lower id); weights = s of those / (sum + 1e-20) * 1.5. ids[] and wts[] come out in ascending expert id (the order the MoE sums
// them in: ds_ref adds the experts of torch.unique(idx)).
// D5-2: single-pass top-k keeping pick[0..k-1] in exact (score+bias descending, id ascending) order, so the weight sum and ties match
// the 6-pass scan bit for bit; ds41_route_from_scores takes precomputed s[] from M1's helpers.
static inline void ds41_route_from_scores(const float *s, const float *bias, uint32_t *ids, float *wts) {
    uint32_t pick[TT_DS41_TOP_K];
    float pv[TT_DS41_TOP_K];
    for (uint32_t j = 0u; j < TT_DS41_TOP_K; ++j) {
        pick[j] = 0xFFFFFFFFu;
        pv[j] = -3.0e38f;
    }
    for (uint32_t e = 0u; e < TT_DS41_TOP_K; ++e) {
        const float v = s[e] + bias[e];
        uint32_t pos = TT_DS41_TOP_K - 1u;
        while (pos > 0u && (pick[pos - 1u] == 0xFFFFFFFFu || v > pv[pos - 1u])) {
            pick[pos] = pick[pos - 1u];
            pv[pos] = pv[pos - 1u];
            --pos;
        }
        pick[pos] = e;
        pv[pos] = v;
    }
    float cut = pv[TT_DS41_TOP_K - 1u];
    for (uint32_t e = TT_DS41_TOP_K; e < TT_DS41_EXPERTS; ++e) {
        const float v = s[e] + bias[e];
        if (__builtin_expect(!(v > cut), 1)) {
            continue;
        }
        uint32_t pos = TT_DS41_TOP_K - 1u;
        while (pos > 0u && v > pv[pos - 1u]) {
            pick[pos] = pick[pos - 1u];
            pv[pos] = pv[pos - 1u];
            --pos;
        }
        pick[pos] = e;
        pv[pos] = v;
        cut = pv[TT_DS41_TOP_K - 1u];
    }
    float sum = 0.0f;
    for (uint32_t j = 0u; j < TT_DS41_TOP_K; ++j) {
        sum = sum + s[pick[j]];
    }
    const float r = q38_recipf(sum + 1e-20f);
    for (uint32_t j = 0u; j < TT_DS41_TOP_K; ++j) {                      // ascending id (insertion sort of 6)
        uint32_t m = j;
        for (uint32_t i = j + 1u; i < TT_DS41_TOP_K; ++i) {
            m = pick[i] < pick[m] ? i : m;
        }
        const uint32_t t = pick[j];
        pick[j] = pick[m];
        pick[m] = t;
        ids[j] = pick[j];
        wts[j] = s[pick[j]] * r * TT_DS41_ROUTE_SCALE;
    }
}

static inline void ds41_route(const float *logits, const float *bias, uint32_t *ids, float *wts) {
    float s[TT_DS41_EXPERTS];
    for (uint32_t e = 0u; e < TT_DS41_EXPERTS; ++e) {
        s[e] = q38_sqrtf(q38_softplus(logits[e]));
    }
    ds41_route_from_scores(s, bias, ids, wts);
}

// Expert.forward's middle (ds_ref.swiglu): up clamped to [-lim, lim], gate from above, silu(gate) * up (lim <= 0: no clamp).
static inline float ds41_swiglu(float gate, float up, float lim) {
    if (lim > 0.0f) {
        up = up > lim ? lim : (up < -lim ? -lim : up);
        gate = gate > lim ? lim : gate;
    }
    return q38_silu(gate) * up;
}
