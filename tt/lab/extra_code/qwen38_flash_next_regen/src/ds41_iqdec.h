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
