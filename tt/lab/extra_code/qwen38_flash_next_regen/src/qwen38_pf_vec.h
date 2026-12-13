// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Reusable 32-wide FP32 Tensix SFPU vector primitives for Track 3 prefill (`GR`, `GDN`, `QSA`, `PLE`, `MTP`):
// - `pf_vec_setup` / `pf_vec_unpack_f32` / `pf_vec_unpack_bf16` / `pf_vec_pack`
// - `pf_vec_sumsq_f32`, `pf_vec_axpy_f32`, `pf_vec_rmsnorm_bf16`, `pf_vec_sigmoid_mul_acc`, `pf_vec_silu_scale_bf16`
#pragma once

#include "qwen38_pf_sfpu.h"

namespace q38pf {

static inline void pf_vec_load_imm(uint32_t reg, float val) {
    const uint32_t bits = q38_f32_to_u32(val);
    tensix_instruction(TT_OP_SFPLOADI(reg, 8u, bits >> 16));
    tensix_instruction(TT_OP_SFPLOADI(reg, 10u, bits & 0xFFFFu));
}

// Configure Tensix ONCE for 32-wide FP32 SFPU ops (Unpack0 defaults to FP32->Dst; Pack outputs BF16 or FP32).
[[gnu::noinline]] static void pf_vec_setup(bool bf16_out) {
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    g_brisc_tensix_dirty = true;
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29)); // Always Dst32b FP32 so MOVA2D + SFPU agree!
    cfg(18u, 1u);
    cfg(68u, 0u);
    cfg(70u, bf16_out ? 0x00000551u : 0x00000001u); // Round-to-nearest BF16 pack (`0x551` + 32B stride) or FP32!
    cfg(71u, 0u);
    cfg(12u, (bf16_out ? 32u : 64u) << 16);
    cfg(13u, 0u);
    cfg(2u, 0u);
    cfg(20u, 0u);
    cfg(24u, 0x0000FFFFu);
    cfg(28u, 0x00000100u);
    cfg(50u, 0x00000100u);
    cfg(56u, 0x00100000u);
    cfg(59u, 0x00000100u);
    cfg(64u, (64u << 16) | 0x10u | fp32);
    cfg(65u, 1u);
    cfg(72u, fp32 | (1u << 11));
    cfg(73u, 0x11u);
    cfg(84u, 0x00400040u);
    cfg(86u, (64u << 16) | 64u);
    cfg(92u, 0u);
    TTI_SETC16(5u, 0u);
    TTI_SETC16(37u, 0u);
    TTI_SETC16(38u, 0x0004u);
    TTI_SETC16(39u, 0x0820u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    FENCE();
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(4u, 15u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    pf_sfpu_init_consts();
}

static inline void pf_vec_set_pack_fmt(bool bf16_out) {
    wait_tensix(WAIT_PACK);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    const uint32_t want = (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29);
    if (PHYS_RD32(TENSIX_CFG_BASE + 1u * 4u) != want) cfg(1u, want);
    cfg(68u, 0u);
    cfg(70u, bf16_out ? 0x00000551u : 0x00000001u);
    cfg(12u, (bf16_out ? 32u : 64u) << 16);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 12u * 4u);
}

static inline void pf_vec_restore_f32_unpack() {
    const uint32_t bf16 = uint32_t(DataFormat::BF16), fp32 = uint32_t(DataFormat::FP32);
    const uint32_t want = (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29);
    wait_tensix(WAIT_UNPACK0);
    if (PHYS_RD32(TENSIX_CFG_BASE + 1u * 4u) != want) {
        wait_tensix(WAIT_PACK | WAIT_FPU);
        cfg(1u, want);
    }
    cfg(64u, (64u << 16) | 0x10u | fp32);
    cfg(65u, 1u);
    cfg(72u, fp32 | (1u << 11));
    cfg(73u, 0x11u);
    cfg(86u, (64u << 16) | 64u);
    TTI_SETC16(5u, 0u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
}

// Fast 8-reg resume to FP32 SFPU mode after `pf_tf32_mm_run` (preserves `LReg13/14` & `REPLAY` buffer!).
static inline void pf_vec_resume_from_fpu() {
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    pf_vec_restore_f32_unpack();
    TTI_SETADCXX(4u, 15u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}

// Fast direct resume after `pf_tf32_mm_run` for `BF16 -> FP32` unpack+pack (zero redundant FP32 unpack config!).
static inline void pf_vec_resume_bf16_to_f32(uint32_t n_rows) {
    const uint32_t bf16 = uint32_t(DataFormat::BF16), fp32 = uint32_t(DataFormat::FP32);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    cfg(70u, 0x00000001u);
    cfg(12u, 64u << 16);
    cfg(64u, (16u << 16) | 0x10u | bf16);
    cfg(65u, n_rows);
    cfg(72u, bf16);
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    TTI_SETC16(5u, 4u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    FENCE();
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(7u, 0u, 0u, 0u, 0u, 15u);
    tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, n_rows * 16u - 1u));
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}

// Unpack `blocks` x 4 rows (`blocks * 64` FP32, `blocks <= 16`) from L1 -> `Dst32b[dst_row..]`.
static inline void pf_vec_unpack_f32(uint32_t l1_addr, uint32_t blocks, uint32_t dst_row, uint32_t extra_wait = 0u) {
    tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON | (extra_wait ? STALL_UNPACK : 0u),
                                       WAIT_UNPACK0 | extra_wait));
    pf_set_base_pipelined(L1Base::Unpack0, l1_addr);
    TTI_NOP; TTI_NOP; TTI_NOP;
    tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, blocks * 64u - 1u));
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
    tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, dst_row * 4u));
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
}

// Unpack `n_rows <= 64` BF16 rows (`n_rows * 16` BF16) from L1 -> `Dst32b[dst_row..]` (leaves Unpack0 in BF16 mode!).
[[gnu::noinline]] static void pf_vec_unpack_bf16(uint32_t l1_addr, uint32_t n_rows, uint32_t dst_row,
                                                 uint32_t math_extra_wait = 0u) {
    const uint32_t bf16 = uint32_t(DataFormat::BF16), fp32 = uint32_t(DataFormat::FP32);
    const uint32_t want = (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29);
    wait_tensix(WAIT_UNPACK0 | WAIT_FPU);
    if (PHYS_RD32(TENSIX_CFG_BASE + 1u * 4u) != want) {
        wait_tensix(WAIT_PACK);
        cfg(1u, want);
    }
    cfg(64u, (16u << 16) | 0x10u | bf16);
    cfg(65u, n_rows);
    cfg(72u, bf16);
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    TTI_SETC16(5u, 4u);
    set_base_cfg(L1Base::Unpack0, l1_addr);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack0) * 4u);
    FENCE_L1();
    tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, n_rows * 16u - 1u));
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
    TTI_SETADC(1u, 1u, 1u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    tensix_instruction(TT_OP_STALLWAIT(STALL_MATH, WAIT_SFPU | math_extra_wait));
    for (uint32_t i = 0u; i < n_rows; i += 8u) {
        tensix_instruction(TT_OP_MOVA2D(0u, i, 0u, 2u, dst_row + i));
    }
    TTI_CLEARDVALID(1u, 0u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
}

// Fast BF16 unpack when Unpack0 is ALREADY in BF16 mode (zero MMIO cfg stalls!).
static inline void pf_vec_unpack_bf16_fast(uint32_t l1_addr, uint32_t n_rows, uint32_t dst_row,
                                           uint32_t math_extra_wait = 0u) {
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
    pf_set_base_pipelined(L1Base::Unpack0, l1_addr);
    TTI_NOP; TTI_NOP; TTI_NOP;
    TTI_SETADC(1u, 0u, 2u, 0u);
    TTI_SETADC(1u, 1u, 1u, 0u);
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    tensix_instruction(TT_OP_STALLWAIT(STALL_MATH, WAIT_SFPU | math_extra_wait));
    for (uint32_t i = 0u; i < n_rows; i += 8u) {
        tensix_instruction(TT_OP_MOVA2D(0u, i, 0u, 2u, dst_row + i));
    }
    TTI_CLEARDVALID(1u, 0u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
}

static inline void pf_vec_pack(uint32_t dst_row, uint32_t blocks, uint32_t out_l1) {
    tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_FPU | WAIT_SFPU | WAIT_PACK));
    pf_set_base_pipelined(L1Base::Pack, out_l1);
    TTI_NOP; TTI_NOP; TTI_NOP;
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row));
    TTI_STALLWAIT(STALL_PACK, WAIT_FPU | WAIT_SFPU);
    for (uint32_t b = 1u; b < blocks; ++b)
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
    TTI_NOP; TTI_NOP; TTI_NOP;
}

// Configure Packer for contiguous 4-face (16-tile = 4352 B) `trisc_mm` BFP8 block output (`[256 B exp][4096 B dat]`).
// Call `pf_vec_pack_bfp8_face(dst_row, out_4352, fc==0, fc==3)` for `fc = 0, 1, 2, 3` (ZERO L1 copy!).
static inline void pf_vec_set_pack_bfp8_16t() {
    wait_tensix(WAIT_SFPU | WAIT_PACK);
    const uint32_t bf16 = uint32_t(DataFormat::BF16), fp32 = uint32_t(DataFormat::FP32);
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    cfg(70u, 0x00000061u); // Dst32b FP32 -> Pack BFP8
    cfg(68u, 16u << 16);   // 16 tiles = 256 B exponent section
    cfg(12u, 64u << 16);   // 64 B/row for FP32 Dst source (matches trisc_mm!)
    (void)PHYS_RD32(TENSIX_CFG_BASE + 68u * 4u);
}

// Pack ALL 4 faces (`Dst32b[dst_row..dst_row+255]`) into one contiguous `4352 B` `trisc_mm` BFP8 block (`[256 B exp][4096 B dat]`)!
static inline void pf_vec_pack_bfp8_4faces(uint32_t dst_row, uint32_t out_4352_l1) {
    tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_SFPU | WAIT_PACK));
    pf_set_base_pipelined(L1Base::Pack, out_4352_l1);
    TTI_NOP; TTI_NOP; TTI_NOP;
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row));
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    for (uint32_t b = 0u; b < 63u; ++b)
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
    TTI_NOP; TTI_NOP; TTI_NOP;
}

// Configure Unpack0 ONCE for 64-row BF16 face unpack (`1024` datums -> SrcA -> MOVA2D -> Dst32b).
static inline void pf_vec_set_unpack_bf16_64() {
    const uint32_t bf16 = uint32_t(DataFormat::BF16), fp32 = uint32_t(DataFormat::FP32);
    const uint32_t want = (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29);
    wait_tensix(WAIT_UNPACK0 | WAIT_FPU);
    if (PHYS_RD32(TENSIX_CFG_BASE + 1u * 4u) != want) {
        wait_tensix(WAIT_PACK);
        cfg(1u, want);
    }
    cfg(64u, (16u << 16) | 0x10u | bf16);
    cfg(65u, 64u);
    cfg(72u, bf16);
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    TTI_SETC16(5u, 4u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    FENCE();
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    PHYS_WR32(TENSIX_INST_BASE, TT_OP_SETADCXX(1u, 1023u, 0u));
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}

// Configure Unpack0 ONCE for reading a single 4-tile (`1088 B` = `64 B exp + 1024 B dat`) BFP8 face -> `Dst32b`.
static inline void pf_vec_set_unpack_bfp8_4t() {
    const uint32_t bfp8 = uint32_t(DataFormat::BFP8);
    wait_tensix(WAIT_UNPACK0 | WAIT_FPU | WAIT_PACK);
    const uint32_t c1 = PHYS_RD32(TENSIX_CFG_BASE + 1u * 4u);
    cfg(1u, (c1 & ~(0xFu << 17)) | (bfp8 << 17));
    cfg(64u, (16u << 16) | 0x10u | bfp8);
    cfg(65u, (4u << 16) | 16u);
    cfg(72u, bfp8);
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    TTI_SETC16(5u, 4u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    FENCE();
    TTI_DMANOP;
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    PHYS_WR32(TENSIX_INST_BASE, TT_OP_SETADCXX(1u, 1023u, 0u));
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}

// Configure Unpack0 ONCE for reading faces `fc = 0..3` from `4352 B` `trisc_mm` BFP8 blocks -> `Dst32b[dst_row..+63]`.
static inline void pf_vec_set_unpack_bfp8_16t() {
    const uint32_t bfp8 = uint32_t(DataFormat::BFP8);
    wait_tensix(WAIT_UNPACK0 | WAIT_FPU | WAIT_PACK);
    const uint32_t c1 = PHYS_RD32(TENSIX_CFG_BASE + 1u * 4u);
    cfg(1u, (c1 & ~(0xFu << 17)) | (bfp8 << 17));
    cfg(64u, (16u << 16) | 0x10u | bfp8);
    cfg(65u, (16u << 16) | 16u); // 16 tiles = 256 B exponent header
    cfg(72u, bfp8);
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    TTI_SETC16(5u, 4u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    FENCE();
    TTI_DMANOP;
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    PHYS_WR32(TENSIX_INST_BASE, TT_OP_SETADCXX(1u, 1023u, 0u));
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}

static inline void pf_vec_unpack_bfp8_face(uint32_t blk_4352_l1, uint32_t fc, uint32_t dst_row) {
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
    pf_set_base_pipelined(L1Base::Unpack0, blk_4352_l1);
    TTI_NOP; TTI_NOP; TTI_NOP;
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, fc * 4u));
    TTI_SETADC(1u, 1u, 1u, 0u);
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
    for (uint32_t i = 0u; i < 64u; i += 8u)
        tensix_instruction(TT_OP_MOVA2D(0u, i, 0u, 2u, dst_row + i));
    TTI_CLEARDVALID(1u, 0u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
}

// Horizontal 8-lane reduction of L0 independently for all 4 SFPU sub-rows (Blackhole SFPNOP clean!).
static inline void pf_vec_hreduce8_lreg0() {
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

// ReLU(lreg) in-place on 32 lanes (clobbers CC only!).
static inline void pf_vec_relu_lreg(uint32_t r) {
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    tensix_instruction(TT_OP_SFPSETCC(0u, r, 0u, 0u));
    tensix_instruction(TT_OP_SFPMOV(0u, 9u, r, 0u));
    TTI_SFPENCC(0u, 0u, 0u, 10u);
}

// L0 = max(L0, L1) on 32 lanes (clobbers L2 & CC; safe for finite scores incl. -1e30f!).
static inline void pf_vec_max_l0_l1() {
    TTI_SFPADD(10u, 0u, 1u, 2u, 2u); // L2 = L0 - L1
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, 2u, 0u, 0u);
    TTI_SFPMOV(0u, 1u, 0u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
}

// Horizontal 8-lane max of L0 independently for all 4 SFPU sub-rows (clobbers L1, L2).
static inline void pf_vec_hmax8_lreg0() {
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    pf_vec_max_l0_l1();
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    pf_vec_max_l0_l1();
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    pf_vec_max_l0_l1();
}

// Full 32-lane reduction of L6+L7 -> single FP32 scalar at `tmp256_l1` (Pack must be in FP32 mode!).
static inline float pf_vec_reduce_l67_scalar(uint32_t tmp256_l1) {
    TTI_SFPADD(10u, 7u, 6u, 0u, 0u);
    TTI_SFPMOV(0u, 0u, 1u, 2u);
    TTI_SFPMOV(0u, 0u, 2u, 2u);
    TTI_SFPMOV(0u, 0u, 3u, 2u);
    TTI_SFPTRANSP(0u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 2u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 3u, 0u, 0u, 0u);
    pf_vec_hreduce8_lreg0();
    TTI_SFPSTORE(0u, 3u, 0u, 0u);
    pf_vec_pack(0u, 1u, tmp256_l1);
    wait_tensix(WAIT_PACK);
    FENCE();
    return *(const float *)tmp256_l1;
}

// 32-lane SFPU sum-of-squares of `n_blocks * 64` FP32 elements (`pf_vec_setup(false)` must be active).
[[maybe_unused, gnu::noinline]] static float pf_vec_sumsq_f32(uint32_t src_f32, uint32_t n_blocks, uint32_t tmp256_l1) {
    TTI_SFPLOADI(6u, 0u, 0u);
    TTI_SFPLOADI(7u, 0u, 0u);
    for (uint32_t b0 = 0u; b0 < n_blocks; b0 += 16u) {
        const uint32_t nb = (n_blocks - b0 < 16u) ? (n_blocks - b0) : 16u;
        pf_vec_unpack_f32(src_f32 + b0 * 256u, nb, 0u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint32_t r = b * 4u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r));
            TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, r + 2u));
            TTI_SFPMAD(1u, 1u, 7u, 7u, 0u);
        }
    }
    return pf_vec_reduce_l67_scalar(tmp256_l1);
}

} // namespace q38pf
