// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Core 32-wide FP32 Tensix SFPU primitives for Track 2 `brisc_qwen38_batch_mtp.cpp`:
// - exp / sigmoid / silu (Blackhole SFPNOP clean)
// - 1-row scalar reduce AND zero-transpose 4-row horizontal 8-lane reduce
// - multi-row SiLU / SwiGLU (R = 1..8) -> BF16
// - GDN 128-dim gated norm & QSA 256/128-dim norm+RoPE
#pragma once

#include "qwen38_bm_mvmul_run.h"

namespace q38bm {

constexpr float kRmsEps = 1e-6f;
constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr float kInvSqrt256 = 0.0625f;
constexpr float kInvSqrt2560 = 0.01976423537605237f;

[[gnu::noinline, gnu::optimize("Os")]] inline void sfpu_setup_f32(bool bf16_out) {
    invalidate_mvmul_cfg();
    wait_tensix(WAIT_UNPACK0 | WAIT_FPU);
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

[[gnu::noinline]] static void sfpu_unpack_f32_pipelined(uint32_t l1_addr, uint32_t blocks, uint32_t dst_row,
                                                        bool stall_prev = true) {
    if (stall_prev)
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
    set_base_pipelined(L1Base::Unpack0, l1_addr);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, blocks * 64u - 1u));
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
    tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, dst_row * 4u));
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
}

[[gnu::noinline, gnu::optimize("Os")]] inline void sfpu_unpack_bf16_to_dst(uint32_t l1_addr, uint32_t elements,
                                                                           uint32_t dst_row) {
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

[[gnu::noinline, gnu::optimize("Os")]] inline void sfpu_restore_unpack_f32() {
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

static inline void sfpu_pack_blocks_async(uint32_t dst_row, uint32_t blocks, uint32_t out_l1) {
    set_base_cfg(L1Base::Pack, out_l1);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Pack) * 4u);
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row));
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    for (uint32_t b = 1u; b < blocks; ++b) {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    }
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
}

static inline void sfpu_pack_blocks(uint32_t dst_row, uint32_t blocks, uint32_t out_l1) {
    sfpu_pack_blocks_async(dst_row, blocks, out_l1);
    wait_tensix(WAIT_PACK);
}

template<uint32_t Reg> static inline void sfpu_load_f32_imm(float val) {
    const uint32_t bits = q38_f32_to_u32(val);
    tensix_instruction(TT_OP_SFPLOADI(Reg, 8u, bits >> 16));
    tensix_instruction(TT_OP_SFPLOADI(Reg, 10u, bits & 0xFFFFu));
}

static inline int32_t q38_f32_sort_key(float x) {
    uint32_t u = q38_f32_to_u32(x);
    if (u == 0x80000000u) {
        u = 0u;
    }
    return int32_t(u ^ (uint32_t(int32_t(u) >> 31) >> 1));
}

// Compute exp(L0) in-place into L0 (expects L0 <= 0.0f; clobbers L0..L6; L13=log2e, L14=ln2).
[[gnu::noinline]] static void sfpu_exp_neg_lreg0() {
    TTI_SFPMOV(0u, 0u, 1u, 0u);
    TTI_SFPADDI(0x42AEu, 1u, 0u);
    TTI_SFPMOV(0u, 9u, 2u, 2u);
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
    TTI_SFPMOV(0u, 2u, 0u, 0u);
}

// Compute sigmoid(L0) in-place into L0 (L7 preserves original x; clobbers L0..L7).
[[gnu::noinline]] static void sfpu_sigmoid_lreg0() {
    TTI_SFPMOV(0u, 0u, 7u, 0u);
    TTI_SFPSETSGN(1u, 0u, 0u, 1u);
    TTI_SFPMOV(0u, 0u, 1u, 0u);
    TTI_SFPADDI(16800u, 1u, 0u);
    TTI_SFPMOV(0u, 9u, 2u, 2u);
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

static inline void sfpu_silu_lreg0() {
    sfpu_sigmoid_lreg0();
    TTI_SFPMUL(7u, 0u, 9u, 0u, 0u);
}

// Horizontal 8-lane reduction of L0 independently for all 4 SFPU sub-rows (NO SFPTRANSP!).
// Leaves per-row sums in lanes 0, 8, 16, 24 of L0 (packable to out[0, 16, 32, 48]!).
static inline void sfpu_hreduce8_lreg0() {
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
}

// Full 32-lane reduction of L6+L7 -> single FP32 scalar at `out_l1` (stores into `dst_sc`).
[[gnu::noinline, gnu::optimize("Os")]] static float sfpu_reduce_l67_scalar(uint32_t out_l1, uint32_t dst_sc = 0u) {
    TTI_SFPADD(10u, 7u, 6u, 0u, 0u);
    TTI_SFPMOV(0u, 0u, 1u, 2u);
    TTI_SFPMOV(0u, 0u, 2u, 2u);
    TTI_SFPMOV(0u, 0u, 3u, 2u);
    TTI_SFPTRANSP(0u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 2u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 3u, 0u, 0u, 0u);
    sfpu_hreduce8_lreg0();
    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dst_sc));
    sfpu_pack_blocks(dst_sc, 1u, out_l1);
    FENCE();
    return *(const float *)out_l1;
}

// Multi-row SFPU SiLU(in * scale) * [optional up] -> BF16 for `ar` rows (1..8) in [8][16] layout!
[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_silu_mul_r8_bf16(uint32_t in_f32, uint32_t up_f32, float scale,
                                                                         uint32_t out_bf16, uint32_t ar, bool row1) {
    sfpu_setup_f32(true);
    const uint32_t nblk = row1 ? 1u : (ar > 4u ? 2u : 1u);
    sfpu_unpack_f32(in_f32, nblk, 0u);
    if (up_f32 != 0u) {
        wait_tensix(WAIT_UNPACK0);
        sfpu_unpack_f32(up_f32, nblk, 8u);
    }
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    for (uint32_t b = 0u; b < nblk; ++b) {
        for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
            const uint32_t r = b * 4u + eo;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r));
            if (scale != 1.0f) {
                sfpu_load_f32_imm<1u>(scale);
                TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            }
            sfpu_silu_lreg0();
            if (up_f32 != 0u) {
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 8u + r));
                TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            }
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r));
        }
    }
    if (row1) {
        set_base_cfg(L1Base::Pack, out_bf16);
        (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Pack) * 4u);
        TTI_SETADC(4u, 0u, 1u, 0u);
        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
        TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
        wait_tensix(WAIT_PACK);
    } else {
        // Zero unused rows 4..7 if ar <= 4 so downstream SrcB is always NaN/garbage-free!
        if (ar <= 4u) {
            TTI_SFPLOADI(0u, 0u, 0u);
            TTI_SFPSTORE(0u, 3u, 0u, 4u);
            TTI_SFPSTORE(0u, 3u, 0u, 6u);
        }
        sfpu_pack_blocks(0u, 2u, out_bf16);
        if (ar < 8u) {
            auto *op = (uint32_t *)out_bf16;
            for (uint32_t r = ar; r < 8u; ++r) {
                for (uint32_t w = 0u; w < 8u; ++w) {
                    op[r * 8u + w] = 0u;
                }
            }
        }
    }
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE_L1();
}

// 32-lane SFPU 2-part or 3-part FP32 sum + BF16 pack across `nb` (<= 8) contiguous 64-float blocks!
// Used across all 96 GDN/QSA out_proj + MoE down_proj layers (`-0.21 ms` on 8x4, `-0.06 ms` on 1x5, saves ELF!).
[[gnu::noinline]] static void bm_sfpu_sum_parts_bf16(uint32_t p0_a, uint32_t p1_a, uint32_t p2_a, uint32_t out_l1,
                                                     uint32_t nb, uint32_t rows, uint32_t ng) {
    sfpu_setup_f32(true);
    sfpu_unpack_f32_pipelined(p0_a, nb, 0u, false);
    sfpu_unpack_f32_pipelined(p1_a, nb, 32u, true);
    if (p2_a != 0u)
        sfpu_unpack_f32_pipelined(p2_a, nb, 64u, true);
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    for (uint32_t b = 0u; b < nb; ++b) {
        for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
            const uint32_t r = b * 4u + eo;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 32u + r));
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            if (p2_a != 0u) {
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 64u + r));
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
            }
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r));
        }
    }
    sfpu_pack_blocks(0u, nb, out_l1);
    TTI_SETADC(1u, 0u, 2u, 0u);
    const uint32_t rem = rows & 7u;
    if (rem != 0u) {
        auto *z = (uint32_t *)(out_l1 + (ng - 1u) * 256u + rem * 32u);
        for (uint32_t w = 0u; w < (8u - rem) * 8u; ++w)
            z[w] = 0u;
    }
    FENCE_L1();
}

} // namespace q38bm
