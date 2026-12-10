// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Bit-exact shared scalar FP32/BF16 math and 4-token KV block pack/unpack
// shared by RV32F firmware (`brisc_qwen38.cpp`) and x86-64 host proxy (`qwen38_dev.cpp`).
#pragma once

#include <stdint.h>

static inline float q38_u32_to_f32(uint32_t u) {
    union {
        uint32_t i;
        float f;
    } v;
    v.i = u;
    return v.f;
}

static inline uint32_t q38_f32_to_u32(float f) {
    union {
        uint32_t i;
        float f;
    } v;
    v.f = f;
    return v.i;
}

static inline float q38_bf16_to_f32(uint16_t b) {
    return q38_u32_to_f32(uint32_t(b) << 16);
}

static inline uint16_t q38_f32_to_bf16(float f) {
    uint32_t u = q38_f32_to_u32(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

static inline float q38_fabsf(float x) {
    return q38_u32_to_f32(q38_f32_to_u32(x) & 0x7FFFFFFFu);
}

// tt-strata Q-L B3: the batch_mtp images (rules.py: -DQ38_MATH_OUTLINE=1) keep one out-of-line copy of q38_rsqrtf, q38_expf
// and q38_sigmoid for code room; there every call site is per row / head / route, not per element. The firmware is built with
// -ffp-contract=off, so a call computes the same bits as an inlined copy. Decode, prefill and the host are unchanged.
#if defined(__riscv) && defined(Q38_MATH_OUTLINE)
#define Q38_MATH_OUTLINE_FN [[gnu::noinline]]
#else
#define Q38_MATH_OUTLINE_FN
#endif

Q38_MATH_OUTLINE_FN static inline float q38_rsqrtf(float x) {
    float y = q38_u32_to_f32(0x5F3759DFu - (q38_f32_to_u32(x) >> 1u));
    const float hx = -0.5f * x;
    for (int i = 0; i < 3; ++i) {
        const float yy = y * y;
        const float term = hx * yy;
        y = y * (1.5f + term);
    }
    return y;
}

static inline float q38_sqrtf(float x) {
    return (x > 0.0f) ? (x * q38_rsqrtf(x)) : 0.0f;
}

static inline float q38_recipf(float x) {
    const uint32_t ux = q38_f32_to_u32(x);
    const uint32_t sign = ux & 0x80000000u;
    const uint32_t mag = ux & 0x7FFFFFFFu;
    const float ax = q38_u32_to_f32(mag);
    float y = q38_u32_to_f32(0x7EF311C3u - mag);
    for (int i = 0; i < 3; ++i) {
        const float prod = ax * y;
        y = y * (2.0f - prod);
    }
    return q38_u32_to_f32(q38_f32_to_u32(y) | sign);
}

Q38_MATH_OUTLINE_FN static inline float q38_expf(float x) {
    if (x < -87.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        x = 88.0f;
    }
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2Hi = 0.693145751953125f;
    constexpr float kLn2Lo = 1.428606765330187e-6f;
    const float z = x * kLog2E;
    constexpr float kMagic = 12582912.0f; // 1.5 * 2^23: rounds |z| <= 127 to nearest int without FCVT rm=1
    const float z_rnd = z + kMagic;
    const int32_t n = int32_t(q38_f32_to_u32(z_rnd)) - int32_t(0x4B400000u);
    const float fn = z_rnd - kMagic;
    const float r = (x - fn * kLn2Hi) - fn * kLn2Lo;
    float p = 1.0f / 120.0f;
    p = p * r + 1.0f / 24.0f;
    p = p * r + 1.0f / 6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    const uint32_t scale_bits = uint32_t(n + 127) << 23;
    return p * q38_u32_to_f32(scale_bits);
}

// Accurate FP32 expm1(x) = exp(x) - 1 without catastrophic cancellation near x = 0.
// Used for GDN FP32 recurrence: alpha_m1 = expm1(log_decay), S = fma(alpha_m1, S, S).
static inline float q38_expm1f(float x) {
    if (x > -0.25f && x < 0.25f) {
        float p = 1.0f / 720.0f;
        p = p * x + 1.0f / 120.0f;
        p = p * x + 1.0f / 24.0f;
        p = p * x + 1.0f / 6.0f;
        p = p * x + 0.5f;
        p = p * x + 1.0f;
        return p * x;
    }
    return q38_expf(x) - 1.0f;
}

static inline float q38_logf(float x) {
    if (x <= 0.0f) {
        return -87.0f;
    }
    const uint32_t u = q38_f32_to_u32(x);
    int32_t e = int32_t((u >> 23) & 0xFFu) - 127;
    const uint32_t m_bits = (u & 0x007FFFFFu) | 0x3F800000u;
    float m = q38_u32_to_f32(m_bits);
    if (m > 1.41421356237f) {
        m = m * 0.5f;
        e += 1;
    }
    const float y = (m - 1.0f) * q38_recipf(m + 1.0f);
    const float y2 = y * y;
    float p = 1.0f / 7.0f;
    p = p * y2 + 1.0f / 5.0f;
    p = p * y2 + 1.0f / 3.0f;
    p = p * y2 + 1.0f;
    return float(e) * 0.6931471805599453f + 2.0f * y * p;
}

static inline float q38_softplus(float x) {
    if (x > 16.0f) {
        return x;
    }
    if (x < -16.0f) {
        return q38_expf(x);
    }
    return q38_logf(1.0f + q38_expf(x));
}

#if defined(__riscv) && defined(Q38_MATH_OUTLINE)
// One q38_expf + one q38_recipf instead of one of each per branch: the same operations on each path (x >= 0: recipf(1 + expf(-x));
// x < 0: e * recipf(1 + e) with e = expf(x)), so the same bits under -ffp-contract=off.
Q38_MATH_OUTLINE_FN static inline float q38_sigmoid(float x) {
    const bool pos = (x >= 0.0f);
    const float e = q38_expf(pos ? -x : x);
    const float r = q38_recipf(1.0f + e);
    return pos ? r : e * r;
}
#else
static inline float q38_sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = q38_expf(-x);
        return q38_recipf(1.0f + e);
    }
    const float e = q38_expf(x);
    return e * q38_recipf(1.0f + e);
}
#endif

static inline float q38_silu(float x) {
    return x * q38_sigmoid(x);
}

static inline void q38_strip_range(uint32_t total_strips, uint32_t w, uint32_t nw, uint32_t &s0, uint32_t &s1) {
    s0 = (w * total_strips) / nw;
    s1 = ((w + 1u) * total_strips) / nw;
}

// Pack 4 tokens x 256 dims (1024 floats = 64 sections of 16) into 1088 B BFP8 half-block:
// [64 exponent bytes][1024 sign-magnitude bytes].
static inline void q38_pack_kv4_bfp8_half(const float *tok4_x_256, uint8_t *out_1088) {
    uint8_t *exps = out_1088;
    uint8_t *data = out_1088 + 64u;
    for (uint32_t sec = 0u; sec < 64u; ++sec) {
        const float *src = tok4_x_256 + sec * 16u;
        uint32_t max_exp = 0u;
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t bits = q38_f32_to_u32(src[i]);
            const uint32_t e = (bits >> 23) & 0xFFu;
            if (e > max_exp && e < 255u) {
                max_exp = e;
            }
        }
        exps[sec] = uint8_t(max_exp);
        uint8_t *dst = data + sec * 16u;
        if (max_exp == 0u) {
            for (uint32_t i = 0u; i < 16u; ++i) {
                dst[i] = 0u;
            }
            continue;
        }
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t bits = q38_f32_to_u32(src[i]);
            const uint32_t e = (bits >> 23) & 0xFFu;
            if (e == 0u) {
                dst[i] = 0u;
                continue;
            }
            const uint32_t sign = (bits >> 31) & 1u;
            const uint32_t shift = max_exp - e;
            if (shift >= 8u) {
                dst[i] = 0u;
                continue;
            }
            const uint32_t mant = 0x800000u | (bits & 0x7FFFFFu);
            const uint32_t rshift = 17u + shift;
            uint32_t mag = (mant + (1u << (rshift - 1u))) >> rshift;
            if (mag > 127u) {
                mag = 127u;
            }
            dst[i] = (mag == 0u) ? 0u : uint8_t((sign << 7) | mag);
        }
    }
}

static inline void q38_unpack_kv4_bfp8_half(const uint8_t *in_1088, float *tok4_x_256) {
    const uint8_t *exps = in_1088;
    const uint8_t *data = in_1088 + 64u;
    for (uint32_t sec = 0u; sec < 64u; ++sec) {
        const uint8_t exp = exps[sec];
        float *dst = tok4_x_256 + sec * 16u;
        if (exp == 0u) {
            for (uint32_t i = 0u; i < 16u; ++i) {
                dst[i] = 0.0f;
            }
            continue;
        }
        const float scale = (exp > 6u) ? q38_u32_to_f32(uint32_t(exp - 6u) << 23) : 0.0f;
        const uint8_t *src = data + sec * 16u;
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint8_t b = src[i];
            const uint32_t mag = b & 0x7Fu;
            if (mag == 0u) {
                dst[i] = 0.0f;
            } else {
                const float v = scale * float(mag);
                dst[i] = (b & 0x80u) ? -v : v;
            }
        }
    }
}

// Pack 4 tokens x 256 dims (64 sections of 16) into 576 B BFP4 half-block:
// [64 exponent bytes][512 nibble bytes].
static inline void q38_pack_kv4_bfp4_half(const float *tok4_x_256, uint8_t *out_576) {
    uint8_t *exps = out_576;
    uint8_t *data = out_576 + 64u;
    for (uint32_t sec = 0u; sec < 64u; ++sec) {
        const float *src = tok4_x_256 + sec * 16u;
        uint32_t max_exp = 0u;
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t bits = q38_f32_to_u32(src[i]);
            const uint32_t e = (bits >> 23) & 0xFFu;
            if (e > max_exp && e < 255u) {
                max_exp = e;
            }
        }
        exps[sec] = uint8_t(max_exp);
        uint8_t *dst = data + sec * 8u;
        if (max_exp == 0u) {
            for (uint32_t i = 0u; i < 8u; ++i) {
                dst[i] = 0u;
            }
            continue;
        }
        for (uint32_t i = 0u; i < 16u; i += 2u) {
            uint8_t packed = 0u;
            for (uint32_t j = 0u; j < 2u; ++j) {
                const uint32_t bits = q38_f32_to_u32(src[i + j]);
                const uint32_t e = (bits >> 23) & 0xFFu;
                uint8_t nib = 0u;
                if (e != 0u) {
                    const uint32_t shift = max_exp - e;
                    if (shift < 4u) {
                        const uint32_t sign = (bits >> 31) & 1u;
                        const uint32_t mant = 0x800000u | (bits & 0x7FFFFFu);
                        const uint32_t rshift = 21u + shift;
                        uint32_t mag = (mant + (1u << (rshift - 1u))) >> rshift;
                        if (mag > 7u) {
                            mag = 7u;
                        }
                        if (mag != 0u) {
                            nib = uint8_t((sign << 3) | mag);
                        }
                    }
                }
                packed |= uint8_t(nib << (j * 4u));
            }
            dst[i >> 1] = packed;
        }
    }
}

static inline void q38_unpack_kv4_bfp4_half(const uint8_t *in_576, float *tok4_x_256) {
    const uint8_t *exps = in_576;
    const uint8_t *data = in_576 + 64u;
    for (uint32_t sec = 0u; sec < 64u; ++sec) {
        const uint8_t exp = exps[sec];
        float *dst = tok4_x_256 + sec * 16u;
        if (exp == 0u) {
            for (uint32_t i = 0u; i < 16u; ++i) {
                dst[i] = 0.0f;
            }
            continue;
        }
        const float scale = (exp > 2u) ? q38_u32_to_f32(uint32_t(exp - 2u) << 23) : 0.0f;
        const uint8_t *src = data + sec * 8u;
        for (uint32_t i = 0u; i < 16u; i += 2u) {
            const uint8_t b = src[i >> 1];
            const uint8_t lo = b & 0xFu;
            const uint8_t hi = b >> 4;
            const uint32_t m0 = lo & 7u;
            const uint32_t m1 = hi & 7u;
            dst[i] = (m0 == 0u) ? 0.0f : ((lo & 8u) ? -(scale * float(m0)) : (scale * float(m0)));
            dst[i + 1u] = (m1 == 0u) ? 0.0f : ((hi & 8u) ? -(scale * float(m1)) : (scale * float(m1)));
        }
    }
}
