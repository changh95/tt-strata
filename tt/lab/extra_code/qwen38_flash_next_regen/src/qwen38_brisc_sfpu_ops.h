// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Coordinator Tensix SFPU FP32->BF16 4-chip all-reduce & fused GR down_proj SiLU kernels (Wave 5C):
// - `sfpu_sum4_f32_to_bf16`: sums 1..4 chips of FP32 vectors directly in Dst & packs BF16 (~0.9 us for 2560 floats!),
//   eliminating 40 KB AG_BUF mcast + 120w gather + 2 barriers from allreduce_vec_tiled & cutting 40KB->5KB in GR Write!
// - `sfpu_sum4_silu_320_to_bf16`: sums 1..4 chips of 320 FP32 floats, computes silu(sum * 0.25f) in SFPU, and packs
//   640 B BF16 directly on worker 0 (~0.5 us), eliminating 6 KB mcast + 20w gather + 2 barriers from run_gr_read!
#pragma once

#include "qwen38_brisc_mvmul.h"

namespace q38fw {

static inline void sfpu_f32_to_bf16_setup() {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (bf16 << 25) | (1u << 29));
    cfg(18u, 1u);
    cfg(70u, 0x00000551u); // BF16 pack output
    cfg(71u, 0u);
    cfg(12u, 32u << 16); // pack source Y stride = 32 B (BF16 intermediate)

    cfg(64u, (64u << 16) | 0x10u | fp32);
    cfg(65u, 1u); // y_dim = 1, z_dim = 0
    cfg(72u, fp32 | (1u << 11)); // unpack_to_dst = 1
    cfg(73u, 0x11u);
    cfg(86u, (64u << 16) | 64u);
    TTI_SETC16(5u, 0u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADC(1u, 0u, 1u, 0u);
    TTI_SETADC(1u, 0u, 2u, 0u);
    TTI_SETADC(4u, 0u, 1u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
}

// Sum `num_chips` (1..4) FP32 vectors of length `count` (multiple of 64) at `ag_buf + c * ag_stride`
// and pack the BF16 result directly to `dst_bf16`. Uses only Dst[0..255] (16 blocks/chunk x 4 chips).
static inline void sfpu_sum4_f32_to_bf16(uint32_t ag_buf, uint32_t ag_stride, uint32_t num_chips, uint32_t dst_bf16,
                                         uint32_t count) {
    sfpu_f32_to_bf16_setup();
    const uint32_t total_blocks = count >> 6; // count / 64
    for (uint32_t b0 = 0u; b0 < total_blocks; b0 += 16u) {
        const uint32_t nb = (total_blocks - b0 < 16u) ? (total_blocks - b0) : 16u;
        const uint32_t byte_off = b0 * 256u;
        tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, nb * 64u - 1u));
        for (uint32_t c = 0u; c < num_chips; ++c) {
            if (c > 0u) {
                wait_tensix(WAIT_UNPACK0);
            }
            set_base_cfg(L1Base::Unpack0, ag_buf + c * ag_stride + byte_off);
            (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack0) * 4u);
            FENCE();
            tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
            tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, (c * 64u) * 4u));
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        if (num_chips > 1u) {
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint32_t r = b * 4u;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
                for (uint32_t c = 1u; c < num_chips; ++c) {
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, c * 64u + r + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, c * 64u + r + 2u));
                    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                    TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
                }
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, r + 2u));
            }
        }
        set_base_cfg(L1Base::Pack, dst_bf16 + b0 * 128u);
        (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Pack) * 4u);
        TTI_SETADC(4u, 0u, 1u, 0u);
        TTI_STALLWAIT(STALL_PACK, WAIT_UNPACK0 | WAIT_SFPU);
        for (uint32_t b = 1u; b < nb; ++b) {
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        }
        TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
        wait_tensix(WAIT_PACK);
    }
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

// Compute silu(L0) in-place into L0 (clobbers L0..L7; requires LReg13 = log2(e), LReg14 = ln(2)).
static inline void sfpu_silu_lreg0() {
    TTI_SFPMOV(0u, 0u, 7u, 0u);            // L7 = x
    TTI_SFPSETSGN(1u, 0u, 0u, 1u);         // L0 = -|x| (always <= 0)
    TTI_SFPMOV(0u, 0u, 1u, 0u);            // L1 = -|x|
    TTI_SFPADDI(16800u, 1u, 0u);           // L1 = -|x| + 20.0
    TTI_SFPMOV(0u, 9u, 2u, 2u);            // L2 = 0.0 (result if x <= -20)
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPIADD(4095u, 1u, 1u, 9u);        // pred: L1 >= 0 (|x| <= 20)
    TTI_SFPMUL(0u, 13u, 9u, 1u, 0u);       // z = (-|x|) * log2(e)
    TTI_SFPLOADI(3u, 0u, 19264u);          // magic = 12582912.0 (0x4B400000)
    TTI_SFPADDI(19264u, 1u, 0u);           // rounded = z + magic
    TTI_SFPADD(10u, 1u, 3u, 3u, 2u);       // n = rounded - magic
    TTI_SFPMUL(3u, 14u, 9u, 3u, 0u);       // n * ln(2)
    TTI_SFPADD(10u, 0u, 3u, 0u, 2u);       // r = (-|x|) - n*ln(2)
    TTI_SFPMUL(0u, 0u, 9u, 3u, 0u);        // r2
    TTI_SFPADD(10u, 0u, 10u, 4u, 0u);      // p = 1 + r
    TTI_SFPLOADI(5u, 0u, 16128u);          // 0.5
    TTI_SFPMAD(3u, 5u, 4u, 4u, 0u);        // p += r2 / 2
    TTI_SFPMUL(0u, 3u, 9u, 5u, 0u);        // r3
    TTI_SFPMUL(3u, 3u, 9u, 3u, 0u);        // r4
    TTI_SFPLOADI(6u, 8u, 15914u);          // 1/6 (0x3E2AAAAB)
    TTI_SFPLOADI(6u, 10u, 43691u);
    TTI_SFPMAD(5u, 6u, 4u, 4u, 0u);        // p += r3 / 6
    TTI_SFPMUL(0u, 3u, 9u, 0u, 0u);        // r5
    TTI_SFPLOADI(5u, 8u, 15658u);          // 1/24 (0x3D2AAAAB)
    TTI_SFPLOADI(5u, 10u, 43691u);
    TTI_SFPMAD(3u, 5u, 4u, 3u, 0u);        // p += r4 / 24
    TTI_SFPLOADI(4u, 8u, 15368u);          // 1/120 (0x3C088889)
    TTI_SFPLOADI(4u, 10u, 34953u);
    TTI_SFPMAD(0u, 4u, 3u, 0u, 0u);        // p += r5 / 120
    TTI_SFPIADD(127u, 1u, 1u, 5u);         // exp = rounded_int + 127
    TTI_SFPSETEXP(0u, 9u, 1u, 0u);         // scale = 2^n
    TTI_SFPMUL(1u, 0u, 9u, 0u, 0u);        // exp(-|x|)
    TTI_SFPMOV(0u, 0u, 2u, 0u);            // L2 = exp(-|x|)
    TTI_SFPENCC(0u, 0u, 0u, 10u);          // restore all lanes
    TTI_SFPADD(10u, 2u, 10u, 0u, 0u);      // d = 1 + e
    TTI_SFPARECIP(0u, 0u, 1u, 0u);         // r0 = approx(1/d)
    TTI_SFPLOADI(3u, 0u, 16384u);          // 2.0
    TTI_SFPMAD(0u, 1u, 3u, 0u, 1u);        // 2 - d*r0
    TTI_SFPMUL(1u, 0u, 9u, 0u, 0u);        // r = 1/(1+e)
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, 7u, 0u, 0u);          // if x < 0:
    TTI_SFPMUL(2u, 0u, 9u, 0u, 0u);        //   r = e / (1 + e)
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SFPMUL(7u, 0u, 9u, 0u, 0u);        // L0 = x * sigmoid(x)
}

// Sum `num_chips` FP32 arrays of 320 floats at `ag_buf + c * ag_stride`, compute silu(sum * 0.25f),
// and pack 640 B BF16 directly into `dst_bf16`!
static inline void sfpu_sum4_silu_320_to_bf16(uint32_t ag_buf, uint32_t ag_stride, uint32_t num_chips,
                                              uint32_t dst_bf16) {
    sfpu_f32_to_bf16_setup();
    constexpr uint32_t kBlocks = 5u; // 5 * 64 = 320 floats = 20 Dst rows per chip
    tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, kBlocks * 64u - 1u));
    for (uint32_t c = 0u; c < num_chips; ++c) {
        if (c > 0u) {
            wait_tensix(WAIT_UNPACK0);
        }
        set_base_cfg(L1Base::Unpack0, ag_buf + c * ag_stride);
        (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack0) * 4u);
        FENCE();
        tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
        tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, (c * 20u) * 4u));
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    }
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    for (uint32_t b = 0u; b < kBlocks; ++b) {
        for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
            const uint32_t r = b * 4u + eo;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r));
            for (uint32_t c = 1u; c < num_chips; ++c) {
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, c * 20u + r));
                TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            }
            TTI_SFPMULI(0x3E80u, 0u, 0u); // * 0.25f (BF16 0x3E80 == exact 0.25f!)
            sfpu_silu_lreg0();
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r));
        }
    }
    set_base_cfg(L1Base::Pack, dst_bf16);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Pack) * 4u);
    TTI_SETADC(4u, 0u, 1u, 0u);
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    for (uint32_t b = 1u; b < kBlocks; ++b) {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    }
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
    wait_tensix(WAIT_PACK);
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

// Sum `num_parts` (1..4) FP32 arrays of `count` floats (multiple of 64) at `src_base + p * part_stride`
// and pack FP32 result directly to `dst_f32` (chunked in 16-block / 1024-float slices using Dst[0..255]).
static inline void sfpu_sum4_f32_to_f32(uint32_t src_base, uint32_t part_stride, uint32_t num_parts, uint32_t dst_f32,
                                        uint32_t count) {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    cfg(18u, 1u);
    cfg(70u, 0x00000001u); // FP32 pack output
    cfg(71u, 0u);
    cfg(12u, 64u << 16); // pack source Y stride = 64 B (FP32)
    cfg(64u, (64u << 16) | 0x10u | fp32);
    cfg(65u, 1u);
    cfg(72u, fp32 | (1u << 11));
    cfg(73u, 0x11u);
    cfg(86u, (64u << 16) | 64u);
    TTI_SETC16(5u, 0u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADC(1u, 0u, 1u, 0u);
    TTI_SETADC(1u, 0u, 2u, 0u);
    TTI_SETADC(4u, 0u, 1u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);

    const uint32_t total_blocks = count >> 6;
    for (uint32_t b0 = 0u; b0 < total_blocks; b0 += 16u) {
        const uint32_t nb = (total_blocks - b0 < 16u) ? (total_blocks - b0) : 16u;
        const uint32_t byte_off = b0 * 256u;
        tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, nb * 64u - 1u));
        for (uint32_t p = 0u; p < num_parts; ++p) {
            if (p > 0u) {
                wait_tensix(WAIT_UNPACK0);
            }
            set_base_cfg(L1Base::Unpack0, src_base + p * part_stride + byte_off);
            (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack0) * 4u);
            FENCE();
            tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
            tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, (p * 64u) * 4u));
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        if (num_parts > 1u) {
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint32_t r = b * 4u;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
                for (uint32_t p = 1u; p < num_parts; ++p) {
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, p * 64u + r + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, p * 64u + r + 2u));
                    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                    TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
                }
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, r + 2u));
            }
        }
        set_base_cfg(L1Base::Pack, dst_f32 + byte_off);
        (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Pack) * 4u);
        TTI_SETADC(4u, 0u, 1u, 0u);
        TTI_STALLWAIT(STALL_PACK, WAIT_UNPACK0 | WAIT_SFPU);
        for (uint32_t b = 1u; b < nb; ++b) {
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        }
        TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
        wait_tensix(WAIT_PACK);
    }
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

// Coordinator-only fused 4-chip FP32 sum + BF16 GR Write into H_RES_F32 (10 KB) + sum_sq(H_RES_F32)!
// Eliminates 96 x 5KB mcasts + 288 barriers across all 96 GR Write -> GR Read transitions!
static inline float sfpu_sum4_gr_write_h_res(uint32_t ag_buf, uint32_t ag_stride, uint32_t num_chips,
                                             uint32_t h_res_f32, float cf) {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    cfg(18u, 1u);
    cfg(70u, 0x00000001u); // FP32 pack output
    cfg(71u, 0u);
    cfg(12u, 64u << 16); // pack source Y stride = 64 B (FP32)
    cfg(64u, (64u << 16) | 0x10u | fp32);
    cfg(65u, 1u);
    cfg(72u, fp32 | (1u << 11));
    cfg(73u, 0x11u);
    cfg(86u, (64u << 16) | 64u);
    TTI_SETC16(5u, 0u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADC(1u, 0u, 1u, 0u);
    TTI_SETADC(1u, 0u, 2u, 0u);
    TTI_SETADC(4u, 0u, 1u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);

    const uint32_t cf_bits = q38_f32_to_u32(cf);
    tensix_instruction(TT_OP_SFPLOADI(5u, 8u, cf_bits >> 16));
    tensix_instruction(TT_OP_SFPLOADI(5u, 10u, cf_bits & 0xFFFFu));
    TTI_SFPLOADI(6u, 0u, 0u); // sum_sq accumulator even
    TTI_SFPLOADI(7u, 0u, 0u); // sum_sq accumulator odd

    constexpr uint32_t kTotalBlocks = TT_Q38_DIM >> 6; // 40 blocks = 2560 floats
    for (uint32_t b0 = 0u; b0 < kTotalBlocks; b0 += 16u) {
        const uint32_t nb = (kTotalBlocks - b0 < 16u) ? (kTotalBlocks - b0) : 16u;
        const uint32_t byte_off = b0 * 256u;
        tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, nb * 64u - 1u));
        for (uint32_t c = 0u; c < num_chips; ++c) {
            if (c > 0u) {
                wait_tensix(WAIT_UNPACK0);
            }
            set_base_cfg(L1Base::Unpack0, ag_buf + c * ag_stride + byte_off);
            (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack0) * 4u);
            FENCE();
            tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
            tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, (c * 64u) * 4u));
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        if (num_chips > 1u) {
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint32_t r = b * 4u;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
                for (uint32_t c = 1u; c < num_chips; ++c) {
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, c * 64u + r + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, c * 64u + r + 2u));
                    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                    TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
                }
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 2u, 2u, 1u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, r + 2u));
            }
        }
        // Unpack old H_RES_F32 chunk into Dst[64..127] after both UNPACK0 & SFPU finish Dst[64..255]!
        wait_tensix(WAIT_UNPACK0 | WAIT_SFPU);
        set_base_cfg(L1Base::Unpack0, h_res_f32 + byte_off);
        (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack0) * 4u);
        FENCE();
        tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
        tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, 64u * 4u));
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);

        for (uint32_t b = 0u; b < nb; ++b) {
            const uint32_t r = b * 4u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 64u + r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 64u + r + 2u));
            if (num_chips == 1u) {
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 2u, 2u, 1u);
            }
            TTI_SFPMAD(5u, 0u, 1u, 0u, 0u);
            TTI_SFPMAD(5u, 2u, 3u, 2u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 2u, 2u, 1u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, r + 2u));
            TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
            TTI_SFPMAD(2u, 2u, 7u, 7u, 0u);
        }
        set_base_cfg(L1Base::Pack, h_res_f32 + byte_off);
        (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Pack) * 4u);
        TTI_SETADC(4u, 0u, 1u, 0u);
        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
        for (uint32_t b = 1u; b < nb; ++b) {
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        }
        TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
        wait_tensix(WAIT_PACK);
    }

    // Reduce 32-lane L6 + L7 -> single FP32 sum_sq (exact BH SFPNOP hazard-clean sequence).
    TTI_SFPADD(10u, 7u, 6u, 0u, 0u);
    TTI_SFPMOV(0u, 0u, 1u, 2u);
    TTI_SFPMOV(0u, 0u, 2u, 2u);
    TTI_SFPMOV(0u, 0u, 3u, 2u);
    TTI_SFPTRANSP(0u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 2u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 3u, 0u, 0u, 0u);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
    TTI_SFPSTORE(0u, 3u, 0u, 0u);
    set_base_cfg(L1Base::Pack, TT_Q38_L1_REDUCE_ADDR + 0x3C00u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Pack) * 4u);
    TTI_SETADC(4u, 0u, 1u, 0u);
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
    wait_tensix(WAIT_PACK);
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
    return *(const float *)(TT_Q38_L1_REDUCE_ADDR + 0x3C00u);
}

// Coordinator-only SFPU RMSNorm: out_bf16[i] = bf16(h_res_f32[i] * inv_rms * w_plus1_f32[i]) for 2560 elements!
static inline void sfpu_rms_norm_2560_f32_to_bf16(uint32_t h_res_f32, uint32_t w_plus1_f32, uint32_t out_bf16,
                                                  float inv_rms) {
    sfpu_f32_to_bf16_setup();
    const uint32_t ir_bits = q38_f32_to_u32(inv_rms);
    tensix_instruction(TT_OP_SFPLOADI(5u, 8u, ir_bits >> 16));
    tensix_instruction(TT_OP_SFPLOADI(5u, 10u, ir_bits & 0xFFFFu));

    constexpr uint32_t kTotalBlocks = TT_Q38_DIM >> 6; // 40 blocks = 32 + 8
    for (uint32_t b0 = 0u; b0 < kTotalBlocks; b0 += 32u) {
        const uint32_t nb = (kTotalBlocks - b0 < 32u) ? (kTotalBlocks - b0) : 32u;
        const uint32_t byte_off = b0 * 256u;
        tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, nb * 64u - 1u));
        set_base_cfg(L1Base::Unpack0, h_res_f32 + byte_off);
        (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack0) * 4u);
        FENCE();
        tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
        tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, 0u));
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
        wait_tensix(WAIT_UNPACK0);

        set_base_cfg(L1Base::Unpack0, w_plus1_f32 + byte_off);
        (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack0) * 4u);
        FENCE();
        tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
        tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, 128u * 4u));
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);

        for (uint32_t b = 0u; b < nb; ++b) {
            const uint32_t r = b * 4u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 128u + r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 128u + r + 2u));
            TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
            TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
            TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            TTI_SFPMUL(2u, 3u, 9u, 2u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, r + 2u));
        }
        set_base_cfg(L1Base::Pack, out_bf16 + b0 * 128u);
        (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Pack) * 4u);
        TTI_SETADC(4u, 0u, 1u, 0u);
        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
        for (uint32_t b = 1u; b < nb; ++b) {
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        }
        TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
        wait_tensix(WAIT_PACK);
    }
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

} // namespace q38fw
