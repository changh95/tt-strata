// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Fast Tensix 32-wide FP32 SFPU kernels for Track 1 B=1 decode (`brisc_qwen38_decode.cpp`):
// - sigmoid / silu in LReg0 (Blackhole SFPNOP clean)
// - fused GR Write + sum_sq + RMSNorm -> BF16 (1 pass on Leads 0..3)
// - fused GR mix (64-wide 4-stream 0.25*sigmoid(g)*norm_res -> 16 BF16)
// - GDN TTI_REPLAY FP32 expm1 state recurrence
#pragma once

#include "qwen38_dec_mvmul.h"

namespace q38dec {

constexpr float kRmsEps = 1e-6f;
constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr float kInvSqrt256 = 0.0625f;
constexpr float kInvSqrt2560 = 0.01976423537605237f;

static inline void sfpu_setup_f32(bool bf16_out) {
    invalidate_mvmul_cfg();
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    const uint32_t out_df = bf16_out ? bf16 : fp32;
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (out_df << 25) | (1u << 29));
    cfg(18u, 1u);
    cfg(70u, bf16_out ? 0x00000551u : 0x00000001u);
    cfg(71u, 0u);
    cfg(12u, (bf16_out ? 32u : 64u) << 16);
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
}

static inline void sfpu_unpack_f32(uint32_t l1_addr, uint32_t blocks, uint32_t dst_row) {
    set_base_cfg(L1Base::Unpack0, l1_addr);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack0) * 4u);
    FENCE_L1();
    tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, blocks * 64u - 1u));
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
    tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, dst_row * 4u));
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
}

// Unpack `elements` (64..1024, multiple of 64) BF16 values from L1 into FP32 Dst[dst_row .. dst_row + elements/16)
// via SrcA -> MOVA2D (hardware BF16->FP32 conversion, leaves UNPACK0 ready for next call; caller restores FP32).
static inline void sfpu_unpack_bf16_to_dst(uint32_t l1_addr, uint32_t elements, uint32_t dst_row) {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t rows = elements >> 4;
    wait_tensix(WAIT_UNPACK0 | WAIT_FPU);
    cfg(64u, (16u << 16) | 0x10u | bf16);
    cfg(65u, rows);
    cfg(72u, bf16);
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    TTI_SETC16(5u, 4u);
    set_base_cfg(L1Base::Unpack0, l1_addr);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack0) * 4u);
    FENCE_L1();
    tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, elements - 1u));
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
    TTI_SETADC(1u, 1u, 1u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
    for (uint32_t i = 0u; i < rows; i += 8u) {
        tensix_instruction(TT_OP_MOVA2D(0u, i, 0u, 2u, dst_row + i));
    }
    TTI_CLEARDVALID(1u, 0u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
}

static inline void sfpu_restore_unpack_f32() {
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    wait_tensix(WAIT_UNPACK0);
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
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
}

static inline void sfpu_pack_blocks(uint32_t dst_row, uint32_t blocks, uint32_t out_l1) {
    set_base_cfg(L1Base::Pack, out_l1);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Pack) * 4u);
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row));
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    for (uint32_t b = 1u; b < blocks; ++b) {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    }
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
    wait_tensix(WAIT_PACK);
}

template<uint32_t Reg> static inline void sfpu_load_f32_imm(float val) {
    const uint32_t bits = q38_f32_to_u32(val);
    tensix_instruction(TT_OP_SFPLOADI(Reg, 8u, bits >> 16));
    tensix_instruction(TT_OP_SFPLOADI(Reg, 10u, bits & 0xFFFFu));
}

// Monotonic IEEE-754 float -> signed int32 bijection (3 single-cycle RV32I insns vs ~35-cycle soft-float __gtsf2!).
// Involution on non-zero values: `u32_from_sort_key(sort_key(u)) == u` (normalizes -0.0f -> +0.0f).
static inline int32_t q38_f32_sort_key(float x) {
    uint32_t u = q38_f32_to_u32(x);
    if (u == 0x80000000u) {
        u = 0u;
    }
    return int32_t(u ^ (uint32_t(int32_t(u) >> 31) >> 1));
}

static inline float q38_sort_key_to_f32(int32_t k) {
    const uint32_t u = uint32_t(k);
    return q38_u32_to_f32(u ^ (uint32_t(int32_t(u) >> 31) >> 1));
}

// Compute exp(L0) in-place into L0 for all 32 lanes (expects L0 <= 0.0f, clamps < -88.0f to 0.0f;
// clobbers L0..L6; uses LReg13=log2e, LReg14=ln2). Exact same degree-5 Taylor kernel as sfpu_sigmoid_lreg0!
static inline void sfpu_exp_neg_lreg0() {
    TTI_SFPMOV(0u, 0u, 1u, 0u);
    TTI_SFPADDI(0x42AEu, 1u, 0u); // x + 87.0f (safe above subnormal -88.0f)
    TTI_SFPMOV(0u, 9u, 2u, 2u);   // L2 = 0.0
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPIADD(4095u, 1u, 1u, 9u); // enable lanes where x + 88.0 >= 0
    TTI_SFPMUL(0u, 13u, 9u, 1u, 0u);
    TTI_SFPLOADI(3u, 0u, 19264u);
    TTI_SFPADDI(19264u, 1u, 0u);
    TTI_SFPADD(10u, 1u, 3u, 3u, 2u);
    TTI_SFPMUL(3u, 14u, 9u, 3u, 0u);
    TTI_SFPADD(10u, 0u, 3u, 0u, 2u);
    TTI_SFPMUL(0u, 0u, 9u, 3u, 0u);
    TTI_SFPADD(10u, 0u, 10u, 4u, 0u);
    TTI_SFPLOADI(5u, 0u, 16128u);
    TTI_SFPMAD(3u, 5u, 4u, 4u, 0u);
    TTI_SFPMUL(0u, 3u, 9u, 5u, 0u);
    TTI_SFPMUL(3u, 3u, 9u, 3u, 0u);
    TTI_SFPLOADI(6u, 8u, 15914u);
    TTI_SFPLOADI(6u, 10u, 43691u);
    TTI_SFPMAD(5u, 6u, 4u, 4u, 0u);
    TTI_SFPMUL(0u, 3u, 9u, 0u, 0u);
    TTI_SFPLOADI(5u, 8u, 15658u);
    TTI_SFPLOADI(5u, 10u, 43691u);
    TTI_SFPMAD(3u, 5u, 4u, 3u, 0u);
    TTI_SFPLOADI(4u, 8u, 15368u);
    TTI_SFPLOADI(4u, 10u, 34953u);
    TTI_SFPMAD(0u, 4u, 3u, 0u, 0u);
    TTI_SFPIADD(127u, 1u, 1u, 5u);
    TTI_SFPSETEXP(0u, 9u, 1u, 0u);
    TTI_SFPMUL(1u, 0u, 9u, 0u, 0u);
    TTI_SFPMOV(0u, 0u, 2u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SFPMOV(0u, 2u, 0u, 0u);
}

// Compute sigmoid(L0) in-place into L0 (L7 preserves original x; clobbers L0..L7; needs LReg13=log2e, LReg14=ln2).
static inline void sfpu_sigmoid_lreg0() {
    TTI_SFPMOV(0u, 0u, 7u, 0u);
    TTI_SFPSETSGN(1u, 0u, 0u, 1u); // -|x|
    TTI_SFPMOV(0u, 0u, 1u, 0u);
    TTI_SFPADDI(16800u, 1u, 0u); // -|x| + 20.0
    TTI_SFPMOV(0u, 9u, 2u, 2u);  // L2 = 0.0
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPIADD(4095u, 1u, 1u, 9u);
    TTI_SFPMUL(0u, 13u, 9u, 1u, 0u);
    TTI_SFPLOADI(3u, 0u, 19264u);
    TTI_SFPADDI(19264u, 1u, 0u);
    TTI_SFPADD(10u, 1u, 3u, 3u, 2u);
    TTI_SFPMUL(3u, 14u, 9u, 3u, 0u);
    TTI_SFPADD(10u, 0u, 3u, 0u, 2u);
    TTI_SFPMUL(0u, 0u, 9u, 3u, 0u);
    TTI_SFPADD(10u, 0u, 10u, 4u, 0u);
    TTI_SFPLOADI(5u, 0u, 16128u);
    TTI_SFPMAD(3u, 5u, 4u, 4u, 0u);
    TTI_SFPMUL(0u, 3u, 9u, 5u, 0u);
    TTI_SFPMUL(3u, 3u, 9u, 3u, 0u);
    TTI_SFPLOADI(6u, 8u, 15914u);
    TTI_SFPLOADI(6u, 10u, 43691u);
    TTI_SFPMAD(5u, 6u, 4u, 4u, 0u);
    TTI_SFPMUL(0u, 3u, 9u, 0u, 0u);
    TTI_SFPLOADI(5u, 8u, 15658u);
    TTI_SFPLOADI(5u, 10u, 43691u);
    TTI_SFPMAD(3u, 5u, 4u, 3u, 0u);
    TTI_SFPLOADI(4u, 8u, 15368u);
    TTI_SFPLOADI(4u, 10u, 34953u);
    TTI_SFPMAD(0u, 4u, 3u, 0u, 0u);
    TTI_SFPIADD(127u, 1u, 1u, 5u);
    TTI_SFPSETEXP(0u, 9u, 1u, 0u);
    TTI_SFPMUL(1u, 0u, 9u, 0u, 0u);
    TTI_SFPMOV(0u, 0u, 2u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SFPADD(10u, 2u, 10u, 0u, 0u);
    TTI_SFPARECIP(0u, 0u, 1u, 0u);
    TTI_SFPLOADI(3u, 0u, 16384u);
    TTI_SFPMAD(0u, 1u, 3u, 0u, 1u);
    TTI_SFPMUL(1u, 0u, 9u, 0u, 0u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, 7u, 0u, 0u);
    TTI_SFPMUL(2u, 0u, 9u, 0u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
}

// Reduce L6 + L7 across 32 lanes into a single FP32 scalar stored at `out_l1` (BH SFPNOP clean!).
static inline float sfpu_reduce_l67_scalar(uint32_t out_l1) {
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
    sfpu_pack_blocks(0u, 1u, out_l1);
    FENCE();
    return *(const float *)out_l1;
}

// 8-Lead half-split Phase 1: GR Write (if do_write) + sum_sq on 1280 FP32 elements (20 blocks = Dst[0..79])!
// Leaves updated H_res half LIVE in Dst[0..79] for sfpu_gr_norm_half_finish (ZERO re-unpack!).
[[gnu::noinline]] static float sfpu_gr_write_half_sumsq(uint32_t h_res_f32, uint32_t sub_bf16, float cf, bool do_write,
                                                        uint32_t tmp_scalar_l1) {
    sfpu_setup_f32(false);
    sfpu_load_f32_imm<5u>(cf);
    TTI_SFPLOADI(6u, 0u, 0u);
    TTI_SFPLOADI(7u, 0u, 0u);
    sfpu_unpack_f32(h_res_f32, 20u, 0u); // 20 blocks = 1280 FP32 = Dst[0..79] in ONE unpack!
    if (do_write) {
        for (uint32_t b0 = 0u; b0 < 20u; b0 += 16u) {
            const uint32_t nb = (20u - b0 < 16u) ? (20u - b0) : 16u;
            sfpu_unpack_bf16_to_dst(sub_bf16 + b0 * 128u, nb * 64u, 80u);
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint32_t r = (b0 + b) * 4u;
                const uint32_t sr = 80u + b * 4u;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, sr + 0u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, sr + 2u));
                TTI_SFPMAD(5u, 1u, 0u, 0u, 0u);
                TTI_SFPMAD(5u, 3u, 2u, 2u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 2u, 2u, 1u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, r + 2u));
                TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
                TTI_SFPMAD(2u, 2u, 7u, 7u, 0u);
            }
        }
        sfpu_pack_blocks(0u, 20u, h_res_f32); // 5 KB in ONE pack!
    } else {
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        for (uint32_t b = 0u; b < 20u; ++b) {
            const uint32_t r = b * 4u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
            TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
            TTI_SFPMAD(2u, 2u, 7u, 7u, 0u);
        }
    }
    // Reduce L6+L7 into Dst[160] so Dst[0..79] stays intact!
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
    TTI_SFPSTORE(0u, 3u, 0u, 160u);
    sfpu_pack_blocks(160u, 1u, tmp_scalar_l1);
    FENCE();
    return *(const float *)tmp_scalar_l1;
}

// 8-Lead half-split Phase 2: scale live Dst[0..79] by inv_rms * (1 + nw_bf16[1280]) -> pack 2560 B BF16!
// If `pre_unpacked_first16`: Dst[80..143] ALREADY holds nw_bf16[0..1023] (overlapped with 4B handoff)!
[[gnu::noinline]] static void sfpu_gr_norm_half_finish(uint32_t nw_bf16, uint32_t out_bf16, float inv_rms,
                                                       bool pre_unpacked_first16 = false) {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    wait_tensix(WAIT_UNPACK0 | WAIT_FPU);
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (bf16 << 25) | (1u << 29));
    cfg(70u, 0x00000551u);
    cfg(12u, 32u << 16);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 70u * 4u);
    sfpu_load_f32_imm<5u>(inv_rms);
    for (uint32_t b0 = 0u; b0 < 20u; b0 += 16u) {
        const uint32_t nb = (20u - b0 < 16u) ? (20u - b0) : 16u;
        if (!(pre_unpacked_first16 && b0 == 0u)) {
            sfpu_unpack_bf16_to_dst(nw_bf16 + b0 * 128u, nb * 64u, 80u);
        }
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint32_t r = (b0 + b) * 4u;
            const uint32_t wr = 80u + b * 4u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, wr + 0u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, wr + 2u));
            TTI_SFPADD(10u, 1u, 10u, 1u, 0u); // 1 + w
            TTI_SFPADD(10u, 3u, 10u, 3u, 0u);
            TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
            TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
            TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            TTI_SFPMUL(2u, 3u, 9u, 2u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, r + 2u));
        }
        wait_tensix(WAIT_SFPU);
    }
    sfpu_pack_blocks(0u, 20u, out_bf16); // 2560 B in ONE pack!
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

// Unified 1-pass GR Write (if do_write) + sum_sq + RMSNorm -> BF16 (single-lead ttsim fallback, BF16 hc_norm)!
[[gnu::noinline]] static void sfpu_gr_write_and_norm_2560(uint32_t h_res_f32, uint32_t sub_bf16, uint32_t nw_bf16,
                                                          uint32_t out_bf16, float cf, bool do_write,
                                                          uint32_t tmp_scalar_l1, uint32_t nw_dram_id) {
    sfpu_setup_f32(false);
    sfpu_load_f32_imm<5u>(cf);
    TTI_SFPLOADI(6u, 0u, 0u);
    TTI_SFPLOADI(7u, 0u, 0u);
    sfpu_unpack_f32(h_res_f32, 32u, 0u);
    wait_tensix(WAIT_UNPACK0);
    sfpu_unpack_f32(h_res_f32 + 32u * 256u, 8u, 128u);

    constexpr uint32_t kBlocks = TT_Q38_DIM >> 6; // 40 blocks
    if (do_write) {
        for (uint32_t b0 = 0u; b0 < kBlocks; b0 += 16u) {
            const uint32_t nb = (kBlocks - b0 < 16u) ? (kBlocks - b0) : 16u;
            sfpu_unpack_bf16_to_dst(sub_bf16 + b0 * 128u, nb * 64u, 160u);
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint32_t r = (b0 + b) * 4u;
                const uint32_t sr = 160u + b * 4u;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, sr + 0u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, sr + 2u));
                TTI_SFPMAD(5u, 1u, 0u, 0u, 0u);
                TTI_SFPMAD(5u, 3u, 2u, 2u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 2u, 2u, 1u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, r + 2u));
                TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
                TTI_SFPMAD(2u, 2u, 7u, 7u, 0u);
            }
        }
        sfpu_pack_blocks(0u, 32u, h_res_f32);
        sfpu_pack_blocks(128u, 8u, h_res_f32 + 32u * 256u);
    } else {
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        for (uint32_t b = 0u; b < kBlocks; ++b) {
            const uint32_t r = b * 4u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
            TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
            TTI_SFPMAD(2u, 2u, 7u, 7u, 0u);
        }
    }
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
    TTI_SFPSTORE(0u, 3u, 0u, 224u);
    sfpu_pack_blocks(224u, 1u, tmp_scalar_l1);
    FENCE();
    const float sum_sq = *(const float *)tmp_scalar_l1;
    const float inv_rms = q38_rsqrtf(sum_sq * (1.0f / float(TT_Q38_DIM)) + kRmsEps);

    noc_wait_id(NOC0_BASE, nw_dram_id);
    FENCE();
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (bf16 << 25) | (1u << 29));
    cfg(70u, 0x00000551u);
    cfg(12u, 32u << 16);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 70u * 4u);
    sfpu_load_f32_imm<5u>(inv_rms);
    for (uint32_t b0 = 0u; b0 < kBlocks; b0 += 16u) {
        const uint32_t nb = (kBlocks - b0 < 16u) ? (kBlocks - b0) : 16u;
        sfpu_unpack_bf16_to_dst(nw_bf16 + b0 * 128u, nb * 64u, 160u);
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint32_t r = (b0 + b) * 4u;
            const uint32_t wr = 160u + b * 4u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, wr + 0u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, wr + 2u));
            TTI_SFPADD(10u, 1u, 10u, 1u, 0u); // 1 + w
            TTI_SFPADD(10u, 3u, 10u, 3u, 0u);
            TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
            TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
            TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            TTI_SFPMUL(2u, 3u, 9u, 2u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, r + 2u));
        }
        wait_tensix(WAIT_SFPU);
    }
    sfpu_pack_blocks(0u, 32u, out_bf16);
    sfpu_pack_blocks(128u, 8u, out_bf16 + 32u * 128u);
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

// Fused GR Write (if do_write) + sum_sq on FP32 H_res[2560]:
// If do_write: H_res[i] = bf16_round(H_res[i] + cf * sub_bf16[i]), storing updated FP32 H_res back.
// Returns sum_sq(H_res). `sub_bf16` is converted via UNPACK0 BF16->FP32!
[[gnu::noinline]] static float sfpu_gr_write_and_sumsq(uint32_t h_res_f32, uint32_t sub_bf16, float cf, bool do_write,
                                                       uint32_t tmp_scalar_l1) {
    sfpu_setup_f32(false);
    sfpu_load_f32_imm<5u>(cf);
    TTI_SFPLOADI(6u, 0u, 0u);
    TTI_SFPLOADI(7u, 0u, 0u);

    constexpr uint32_t kBlocks =
        TT_Q38_DIM >> 6; // 40 blocks = 2560 floats (16 + 16 + 8; 16 blocks = 1024 elems <= SrcA)
    for (uint32_t b0 = 0u; b0 < kBlocks; b0 += 16u) {
        const uint32_t nb = (kBlocks - b0 < 16u) ? (kBlocks - b0) : 16u;
        const uint32_t f_off = b0 * 256u;
        sfpu_unpack_f32(h_res_f32 + f_off, nb, 0u);
        if (do_write) {
            sfpu_unpack_bf16_to_dst(sub_bf16 + b0 * 128u, nb * 64u, 128u);
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint32_t r = b * 4u;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 128u + r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 128u + r + 2u));
                TTI_SFPMAD(5u, 1u, 0u, 0u, 0u);
                TTI_SFPMAD(5u, 3u, 2u, 2u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 2u, 2u, 1u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, r + 2u));
                TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
                TTI_SFPMAD(2u, 2u, 7u, 7u, 0u);
            }
            sfpu_pack_blocks(0u, nb, h_res_f32 + f_off);
            sfpu_restore_unpack_f32();
        } else {
            TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint32_t r = b * 4u;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
                TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
                TTI_SFPMAD(2u, 2u, 7u, 7u, 0u);
            }
            wait_tensix(WAIT_SFPU);
        }
    }
    const float sum_sq = sfpu_reduce_l67_scalar(tmp_scalar_l1);
    TTI_SETADC(1u, 0u, 2u, 0u);
    return sum_sq;
}

// SFPU 128-dim GDN head norm + sigmoid gate: out_bf16[d] = bf16(o_f32[d] * inv_rms * norm_w[d] * sigmoid(z[d])).
// Runs 128 elements in 4 SFPU 32-lane passes (~0.6 us vs 10.4 us scalar!).
[[gnu::noinline]] static void sfpu_gdn_norm_gate_128(uint32_t o_f32, uint32_t norm_w_bf16, uint32_t z_bf16,
                                                     float inv_rms, uint32_t out_bf16) {
    sfpu_setup_f32(true);
    sfpu_unpack_f32(o_f32, 2u, 0u);                 // Dst[0..7]   = o[128]
    sfpu_unpack_bf16_to_dst(norm_w_bf16, 128u, 8u); // Dst[8..15]  = norm_w[128]
    sfpu_unpack_bf16_to_dst(z_bf16, 128u, 16u);     // Dst[16..23] = z[128]

    for (uint32_t b = 0u; b < 2u; ++b) {
        for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
            const uint32_t r = b * 4u + eo;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 16u + r));
            sfpu_sigmoid_lreg0();
            sfpu_load_f32_imm<1u>(inv_rms);
            TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 8u + r));
            TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, r));
            TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r));
        }
    }
    sfpu_pack_blocks(0u, 2u, out_bf16);
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

// SFPU 256-dim QSA head gate removed (inlined into SFPU online-softmax merge in qwen38_dec_qsa_step.h).
// Fast SFPU 16-element SiLU(x * scale) -> 16 BF16 (replaces 16 scalar q38_silu calls in GR down & MoE SwiGLU!).
// If `up_f32 != 0`, multiplies by `up_f32[0..15]` (SwiGLU!). `in_f32` and `up_f32` are 64 B FP32 (1 Dst row).
static inline void sfpu_silu_mul_16_bf16(uint32_t in_f32, uint32_t up_f32, float scale, uint32_t out_bf16) {
    sfpu_setup_f32(true);
    sfpu_unpack_f32(in_f32, 1u, 0u);
    if (up_f32 != 0u) {
        wait_tensix(WAIT_UNPACK0);
        sfpu_unpack_f32(up_f32, 1u, 4u);
    }
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, eo));
        if (scale != 1.0f) {
            sfpu_load_f32_imm<1u>(scale);
            TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
        }
        sfpu_sigmoid_lreg0();
        TTI_SFPMUL(7u, 0u, 9u, 0u, 0u); // silu = x * sigmoid(x)
        if (up_f32 != 0u) {
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 4u + eo));
            TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
        }
        TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, eo));
    }
    set_base_cfg(L1Base::Pack, out_bf16);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Pack) * 4u);
    TTI_SETADC(4u, 0u, 1u, 0u);
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u); // pack 1 row (16 BF16 = 32 B)
    wait_tensix(WAIT_PACK);
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

// Fast SFPU RMSNorm (1+w) + 32-pair RoPE for QSA Q (dim=256) or idx_q (dim=128) (~2.2 us vs 15.5 us scalar!).
[[gnu::noinline]] static void sfpu_qsa_norm_rope(uint32_t in_bf16, uint32_t nw_bf16, uint32_t dim, const float *rope_cs,
                                                 uint32_t out_f32) {
    const uint32_t blocks = dim >> 6; // 4 (dim=256) or 2 (dim=128)
    sfpu_setup_f32(false);
    sfpu_unpack_bf16_to_dst(in_bf16, dim, 0u);
    sfpu_unpack_bf16_to_dst(nw_bf16, dim, 32u);
    TTI_SFPLOADI(6u, 0u, 0u);
    TTI_SFPLOADI(7u, 0u, 0u);
    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint32_t r = b * 4u;
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
        TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
        TTI_SFPMAD(2u, 2u, 7u, 7u, 0u);
    }
    // Reduce sum_sq using Dst[64] as scratch so Dst[0..15] (in) & Dst[32..47] (nw) stay intact!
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
    TTI_SFPSTORE(0u, 3u, 0u, 64u);
    sfpu_pack_blocks(64u, 1u, out_f32);
    FENCE();
    const float sq = *(const float *)out_f32;
    const float inv_dim = (dim == 256u) ? (1.0f / 256.0f) : (1.0f / 128.0f);
    const float ir = q38_rsqrtf(sq * inv_dim + kRmsEps);

    sfpu_load_f32_imm<5u>(ir);
    for (uint32_t b = 0u; b < blocks; ++b) {
        for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
            const uint32_t r = b * 4u + eo;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 32u + r));
            TTI_SFPADD(10u, 1u, 10u, 1u, 0u); // 1 + nw
            TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
            TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r));
        }
    }
    sfpu_pack_blocks(0u, blocks, out_f32);
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();

    // Only 32 pairs (64 floats) take RoPE rotation (in LDM -> ~0.5 us!).
    auto *vp = (float *)out_f32;
    float r_lo[32], r_hi[32], rc[32], rs[32];
    for (uint32_t i = 0u; i < 32u; ++i) {
        r_lo[i] = vp[i];
        r_hi[i] = vp[32u + i];
        rc[i] = rope_cs[i];
        rs[i] = rope_cs[32u + i];
    }
    for (uint32_t i = 0u; i < 32u; ++i) {
        vp[i] = r_lo[i] * rc[i] - r_hi[i] * rs[i];
        vp[32u + i] = r_hi[i] * rc[i] + r_lo[i] * rs[i];
    }
}

} // namespace q38dec
