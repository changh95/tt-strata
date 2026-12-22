// SPDX-License-Identifier: Apache-2.0
// tt-strata Q-D D2-a: decoders for the IQ codes of DeepSeek-V4.1-Flash's routed experts (llama.cpp / Strata ggml block formats), written
// to run on a Tensix RISC-V core (freestanding: no libc, no FP division) and on the host (tt/tools/ds41_iqdec_check.py builds this
// header for x86 and checks it against ggml's dequantize_row_* on real pack blocks).
//
// The fp32 decoders repeat ggml's arithmetic operation for operation (third_party/strata-ggml/ggml/src/ggml-quants.c
// dequantize_row_iq2_xxs :2488, dequantize_row_iq2_xs :2516, dequantize_row_iq1_m :2675), so with -ffp-contract=off their output is
// bit-identical to ggml's. The codebooks stay in L1 tables the host uploads (ggml-common.h: iq2xxs_grid 2 KB, iq2xs_grid 4 KB,
// iq1s_grid 16 KB, ksigns_iq2xs 128 B); Ds41IqTables points at them.
//
// ds41_iq2_xxs_to_i8 is the cheap form for an FPU path: each value as a sign-magnitude byte (the 7-bit magnitude is the grid value,
// 8 / 25 / 43, exact in a BFP8 mantissa) and one float scale per 32 values (ggml's db); value = scale * (+-magnitude), the same float as
// the fp32 decoder's. It needs the sign table spread to bytes (sign8_iq2xs: 128 entries of 8 bytes, 0x80 in byte j where bit j of
// ksigns_iq2xs[i] is set), so an 8-value chunk is two 32-bit ORs of table words.
#pragma once

#include <stdint.h>

struct Ds41IqTables {
    const uint32_t *iq2xxs_grid; // 256 x uint64, as 2 x uint32 (little endian)
    const uint32_t *iq2xs_grid;  // 512 x uint64
    const uint32_t *iq1s_grid;   // 2048 x uint64 (int8 values -1 / 0 / 1)
    const uint8_t *ksigns;       // 128
    const uint32_t *sign8;       // 128 x uint64: ksigns spread to 0x80 per byte
};

static inline float ds41_u32_as_f32(uint32_t u) { return __builtin_bit_cast(float, u); }

// IEEE half -> float, exact for every input (normal, subnormal, zero, inf, NaN): GGML_FP16_TO_FP32.
static inline float ds41_fp16_to_f32(uint32_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    if (exp == 0x1Fu) {
        return ds41_u32_as_f32(sign | 0x7F800000u | (man << 13));
    }
    if (exp != 0u) {
        return ds41_u32_as_f32(sign | ((exp + 112u) << 23) | (man << 13));
    }
    if (man == 0u) {
        return ds41_u32_as_f32(sign);
    }
    exp = 113u;
    while ((man & 0x400u) == 0u) {
        man <<= 1;
        --exp;
    }
    return ds41_u32_as_f32(sign | (exp << 23) | ((man & 0x3FFu) << 13));
}

static inline uint32_t ds41_ld16(const uint8_t *p) { return *(const uint16_t *)p; } // blocks are 2-byte aligned

// Write 8 values: g (8 grid bytes as two words), s (sign bits, bit j for value j), scale db.
static inline void ds41_put8_signed(float *y, float db, uint32_t g0, uint32_t g1, uint32_t s) {
    for (uint32_t j = 0; j < 4u; ++j) {
        const float v = db * float((g0 >> (8u * j)) & 255u);
        y[j] = ((s >> j) & 1u) ? -v : v;
    }
    for (uint32_t j = 0; j < 4u; ++j) {
        const float v = db * float((g1 >> (8u * j)) & 255u);
        y[4u + j] = ((s >> (4u + j)) & 1u) ? -v : v;
    }
}

// IQ2_XXS: 66 bytes for 256 values (fp16 d, 32 x uint16: per 32 values 4 grid bytes, then 4 x 7 sign bits and a 4-bit scale).
static inline void ds41_iq2_xxs_to_f32(const uint8_t *blk, float *y, const Ds41IqTables &t) {
    const float d = ds41_fp16_to_f32(ds41_ld16(blk));
    const uint8_t *qs = blk + 2;
    for (uint32_t ib = 0; ib < 8u; ++ib, qs += 8) {
        const uint32_t a0 = ds41_ld16(qs) | (ds41_ld16(qs + 2) << 16);
        const uint32_t a1 = ds41_ld16(qs + 4) | (ds41_ld16(qs + 6) << 16);
        const float db = d * (0.5f + float(a1 >> 28)) * 0.25f;
        for (uint32_t l = 0; l < 4u; ++l, y += 8) {
            const uint32_t *g = t.iq2xxs_grid + 2u * ((a0 >> (8u * l)) & 255u);
            ds41_put8_signed(y, db, g[0], g[1], t.ksigns[(a1 >> (7u * l)) & 127u]);
        }
    }
}

// IQ2_XS: 74 bytes for 256 values (fp16 d, 32 x uint16: 9-bit grid index + 7-bit sign index, 8 scale bytes: two 4-bit scales each).
static inline void ds41_iq2_xs_to_f32(const uint8_t *blk, float *y, const Ds41IqTables &t) {
    const float d = ds41_fp16_to_f32(ds41_ld16(blk));
    const uint8_t *qs = blk + 2;
    const uint8_t *sc = blk + 66;
    for (uint32_t ib = 0; ib < 8u; ++ib, qs += 8) {
        const float db0 = d * (0.5f + float(sc[ib] & 0xFu)) * 0.25f;
        const float db1 = d * (0.5f + float(sc[ib] >> 4)) * 0.25f;
        for (uint32_t l = 0; l < 4u; ++l, y += 8) {
            const uint32_t q = ds41_ld16(qs + 2u * l);
            const uint32_t *g = t.iq2xs_grid + 2u * (q & 511u);
            ds41_put8_signed(y, l < 2u ? db0 : db1, g[0], g[1], t.ksigns[q >> 9]);
        }
    }
}

// IQ1_M: 56 bytes for 256 values (32 index bytes, 16 bytes of 3 high index bits + a delta sign per 8 values, 8 bytes of 3-bit scales
// whose top nibbles hold the fp16 d).
static inline void ds41_iq1_m_to_f32(const uint8_t *blk, float *y, const Ds41IqTables &t) {
    const uint8_t *qs = blk;
    const uint8_t *qh = blk + 32;
    const uint8_t *scb = blk + 48;
    const uint32_t sc0 = ds41_ld16(scb), sc1 = ds41_ld16(scb + 2), sc2 = ds41_ld16(scb + 4), sc3 = ds41_ld16(scb + 6);
    const uint32_t sc[4] = {sc0, sc1, sc2, sc3};
    const float d = ds41_fp16_to_f32((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
    for (uint32_t ib = 0; ib < 8u; ++ib, qs += 4, qh += 2) {
        const uint32_t s = sc[ib / 2u] >> (6u * (ib % 2u));
        const float dl[2] = {d * float(int32_t(2u * (s & 7u) + 1u)), d * float(int32_t(2u * ((s >> 3) & 7u) + 1u))};
        for (uint32_t l = 0; l < 4u; ++l, y += 8) {
            const uint32_t h = qh[l / 2u];
            const uint32_t idx = qs[l] | (((l & 1u) ? (h << 4) : (h << 8)) & 0x700u);
            const float delta = (h & ((l & 1u) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
            const float dll = dl[l / 2u];
            const uint32_t g0 = t.iq1s_grid[2u * idx], g1 = t.iq1s_grid[2u * idx + 1u];
            for (uint32_t j = 0; j < 4u; ++j) {
                y[j] = dll * (float(int32_t(int8_t(uint8_t(g0 >> (8u * j))))) + delta);
            }
            for (uint32_t j = 0; j < 4u; ++j) {
                y[4u + j] = dll * (float(int32_t(int8_t(uint8_t(g1 >> (8u * j))))) + delta);
            }
        }
    }
}

// IQ2_XXS -> sign-magnitude bytes (256) + one float scale per 32 values (8). See the header comment.
static inline void ds41_iq2_xxs_to_i8(const uint8_t *blk, uint32_t *mag, float *scale, const Ds41IqTables &t) {
    const float d = ds41_fp16_to_f32(ds41_ld16(blk));
    const uint8_t *qs = blk + 2;
    for (uint32_t ib = 0; ib < 8u; ++ib, qs += 8) {
        const uint32_t a0 = ds41_ld16(qs) | (ds41_ld16(qs + 2) << 16);
        const uint32_t a1 = ds41_ld16(qs + 4) | (ds41_ld16(qs + 6) << 16);
        scale[ib] = d * (0.5f + float(a1 >> 28)) * 0.25f;
        for (uint32_t l = 0; l < 4u; ++l, mag += 2) {
            const uint32_t *g = t.iq2xxs_grid + 2u * ((a0 >> (8u * l)) & 255u);
            const uint32_t *s = t.sign8 + 2u * ((a1 >> (7u * l)) & 127u);
            mag[0] = g[0] | s[0];
            mag[1] = g[1] | s[1];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// D5-v2 Phase 2: direct IQ -> BF16 Tensix strip decoders (bit-identical to q38_f32_to_bf16(ds41_iq*_to_f32(...))).
// All three codebooks contain only 3 unique byte values:
//   IQ2_XXS / IQ2_XS: {8, 25, 43} -> (byte >> 4) is strictly {0, 1, 2}; sign bit j flips bit 15 (^ 0x8000u);
//   IQ1_M:            {0, 1, 255(-1)} -> (byte & 3) is strictly {0, 1, 3}.
// In a BF16 Tensix strip of 16 rows, element (row r, col = tile*16 + i) sits at tile*256 + i*16 + r, so each 8-value group
// writes at constant stride +16 directly into the strip with zero F32 intermediate and zero per-element FP ops or branches.
static inline uint16_t ds41_iq_f32_to_bf16(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

static inline void ds41_put8_bf16_s16(uint16_t *p, const uint16_t m[3], uint32_t g0, uint32_t g1, uint32_t s) {
    p[0u] = m[(g0 >> 4) & 3u] ^ uint16_t((s << 15) & 0x8000u);
    p[16u] = m[(g0 >> 12) & 3u] ^ uint16_t((s << 14) & 0x8000u);
    p[32u] = m[(g0 >> 20) & 3u] ^ uint16_t((s << 13) & 0x8000u);
    p[48u] = m[g0 >> 28] ^ uint16_t((s << 12) & 0x8000u);
    p[64u] = m[(g1 >> 4) & 3u] ^ uint16_t((s << 11) & 0x8000u);
    p[80u] = m[(g1 >> 12) & 3u] ^ uint16_t((s << 10) & 0x8000u);
    p[96u] = m[(g1 >> 20) & 3u] ^ uint16_t((s << 9) & 0x8000u);
    p[112u] = m[g1 >> 28] ^ uint16_t((s << 8) & 0x8000u);
}

// Decode one 256-value block into row r of BF16 strip starting at tile_base = st + b * 4096 + r (16 tiles = 4,096 halfwords).
static inline void ds41_iq2_xxs_to_bf16_s16(const uint8_t *blk, uint16_t *tile_base, const Ds41IqTables &t) {
    const float d = ds41_fp16_to_f32(ds41_ld16(blk));
    const uint8_t *qs = blk + 2;
    for (uint32_t ib = 0u; ib < 8u; ++ib, qs += 8, tile_base += 512u) {
        const uint32_t a0 = ds41_ld16(qs) | (ds41_ld16(qs + 2) << 16);
        const uint32_t a1 = ds41_ld16(qs + 4) | (ds41_ld16(qs + 6) << 16);
        const float db = d * (0.5f + float(a1 >> 28)) * 0.25f;
        const uint16_t m[3] = {ds41_iq_f32_to_bf16(db * 8.0f), ds41_iq_f32_to_bf16(db * 25.0f), ds41_iq_f32_to_bf16(db * 43.0f)};
        for (uint32_t l = 0u; l < 4u; ++l) {
            const uint32_t *g = t.iq2xxs_grid + 2u * ((a0 >> (8u * l)) & 255u);
            ds41_put8_bf16_s16(tile_base + l * 128u, m, g[0], g[1], t.ksigns[(a1 >> (7u * l)) & 127u]);
        }
    }
}

static inline void ds41_iq2_xs_to_bf16_s16(const uint8_t *blk, uint16_t *tile_base, const Ds41IqTables &t) {
    const float d = ds41_fp16_to_f32(ds41_ld16(blk));
    const uint8_t *qs = blk + 2;
    const uint8_t *sc = blk + 66;
    for (uint32_t ib = 0u; ib < 8u; ++ib, qs += 8, tile_base += 512u) {
        const float db0 = d * (0.5f + float(sc[ib] & 0xFu)) * 0.25f;
        const float db1 = d * (0.5f + float(sc[ib] >> 4)) * 0.25f;
        const uint16_t m0[3] = {ds41_iq_f32_to_bf16(db0 * 8.0f), ds41_iq_f32_to_bf16(db0 * 25.0f), ds41_iq_f32_to_bf16(db0 * 43.0f)};
        const uint16_t m1[3] = {ds41_iq_f32_to_bf16(db1 * 8.0f), ds41_iq_f32_to_bf16(db1 * 25.0f), ds41_iq_f32_to_bf16(db1 * 43.0f)};
        for (uint32_t l = 0u; l < 4u; ++l) {
            const uint32_t q = ds41_ld16(qs + 2u * l);
            const uint32_t *g = t.iq2xs_grid + 2u * (q & 511u);
            ds41_put8_bf16_s16(tile_base + l * 128u, l < 2u ? m0 : m1, g[0], g[1], t.ksigns[q >> 9]);
        }
    }
}

static inline void ds41_iq1_m_to_bf16_s16(const uint8_t *blk, uint16_t *tile_base, const Ds41IqTables &t) {
    const uint8_t *qs = blk;
    const uint8_t *qh = blk + 32;
    const uint8_t *scb = blk + 48;
    const uint32_t sc0 = ds41_ld16(scb), sc1 = ds41_ld16(scb + 2), sc2 = ds41_ld16(scb + 4), sc3 = ds41_ld16(scb + 6);
    const uint32_t sc[4] = {sc0, sc1, sc2, sc3};
    const float d = ds41_fp16_to_f32((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
    for (uint32_t ib = 0u; ib < 8u; ++ib, qs += 4, qh += 2, tile_base += 512u) {
        const uint32_t s = sc[ib / 2u] >> (6u * (ib % 2u));
        const float dl0 = d * float(int32_t(2u * (s & 7u) + 1u));
        const float dl1 = d * float(int32_t(2u * ((s >> 3) & 7u) + 1u));
        // Precompute both delta signs (+0.125 and -0.125) per half: index by (byte & 3) -> {0, +1, unused, -1}
        const uint16_t lut0[2][4] = {
            {ds41_iq_f32_to_bf16(dl0 * 0.125f), ds41_iq_f32_to_bf16(dl0 * 1.125f), 0u, ds41_iq_f32_to_bf16(dl0 * -0.875f)},
            {ds41_iq_f32_to_bf16(dl0 * -0.125f), ds41_iq_f32_to_bf16(dl0 * 0.875f), 0u, ds41_iq_f32_to_bf16(dl0 * -1.125f)},
        };
        const uint16_t lut1[2][4] = {
            {ds41_iq_f32_to_bf16(dl1 * 0.125f), ds41_iq_f32_to_bf16(dl1 * 1.125f), 0u, ds41_iq_f32_to_bf16(dl1 * -0.875f)},
            {ds41_iq_f32_to_bf16(dl1 * -0.125f), ds41_iq_f32_to_bf16(dl1 * 0.875f), 0u, ds41_iq_f32_to_bf16(dl1 * -1.125f)},
        };
        for (uint32_t l = 0u; l < 4u; ++l) {
            const uint32_t h = qh[l >> 1];
            const uint32_t idx = qs[l] | (((l & 1u) ? (h << 4) : (h << 8)) & 0x700u);
            const uint32_t neg = (h & ((l & 1u) ? 0x80u : 0x08u)) ? 1u : 0u;
            const uint16_t *lut = (l < 2u) ? lut0[neg] : lut1[neg];
            const uint32_t g0 = t.iq1s_grid[2u * idx], g1 = t.iq1s_grid[2u * idx + 1u];
            uint16_t *p = tile_base + l * 128u;
            p[0u] = lut[g0 & 3u];
            p[16u] = lut[(g0 >> 8) & 3u];
            p[32u] = lut[(g0 >> 16) & 3u];
            p[48u] = lut[(g0 >> 24) & 3u];
            p[64u] = lut[g1 & 3u];
            p[80u] = lut[(g1 >> 8) & 3u];
            p[96u] = lut[(g1 >> 16) & 3u];
            p[112u] = lut[(g1 >> 24) & 3u];
        }
    }
}
