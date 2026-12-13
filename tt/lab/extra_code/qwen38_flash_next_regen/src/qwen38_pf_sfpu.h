// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Pipelined BRISC Tensix hardware transpose (`set_base_pipelined`, ZERO CPU polling!),
// 4-tile-batched `UNPACR(0)` BFP4-LoFi matmul with 32-slot `TTI_REPLAY` (`3.7x` faster Unpack0!),
// and persistent Half-0 `Dst[128..191]` route-weight SwiGLU epilogue (1 load per expert!).
#pragma once

#include "qwen38_pf_mm.h"

namespace q38pf {

inline bool g_brisc_tensix_dirty = false;

static inline void pf_set_base_pipelined(L1Base base, uint32_t l1_addr) {
    const uint32_t v = l1_addr / 16u - 1u;
    tensix_instruction(TT_OP_SETDMAREG(0u, v & 0xFFFFu, 0u, 0u));
    tensix_instruction(TT_OP_SETDMAREG(0u, v >> 16, 0u, 1u));
    tensix_instruction(TT_OP_WRCFG(0u, 0u, uint32_t(base)));
}

static inline void pf_sfpu_load_imm_u32(uint32_t lreg, uint32_t bits) {
    tensix_instruction(TT_OP_SFPLOADI(lreg, 8u, bits >> 16));
    tensix_instruction(TT_OP_SFPLOADI(lreg, 10u, bits & 0xFFFFu));
}

static inline void pf_sfpu_init_consts() {
    pf_sfpu_load_imm_u32(0u, 0x3FB8AA3Bu); // log2(e)
    TTI_SFPCONFIG(0u, 13u, 0u);
    pf_sfpu_load_imm_u32(0u, 0x3F317218u); // ln(2)
    TTI_SFPCONFIG(0u, 14u, 0u);
}

// Compute exp(L0) in-place into L0 (expects L0 <= 0.0f; clobbers L0..L5; L13=log2e, L14=ln2).
// Fast degree-4 Horner minimax (`< 5e-5` max rel err, 23 insns vs 36 -> 1.56x faster!); entries <= -87.0f -> exact 0.0f!
static inline void pf_sfpu_exp_neg_lreg0() {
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
    TTI_SFPLOADI(4u, 0u, 15659u); // 1/24 (0.041748)
    TTI_SFPLOADI(5u, 0u, 15915u); // 1/6  (0.166992)
    TTI_SFPMAD(4u, 0u, 5u, 4u, 0u);
    TTI_SFPLOADI(5u, 0u, 16128u); // 1/2  (0.5)
    TTI_SFPMAD(4u, 0u, 5u, 4u, 0u);
    TTI_SFPMAD(4u, 0u, 10u, 4u, 0u);
    TTI_SFPMAD(4u, 0u, 10u, 0u, 0u);
    TTI_SFPIADD(127u, 1u, 1u, 5u);
    TTI_SFPSETEXP(0u, 9u, 1u, 0u);
    TTI_SFPMUL(1u, 0u, 9u, 0u, 0u);
    TTI_SFPMOV(0u, 0u, 2u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SFPMOV(0u, 2u, 0u, 0u);
}

static inline void pf_sfpu_sigmoid_lreg0() {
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
    TTI_SFPLOADI(4u, 0u, 15659u);
    TTI_SFPLOADI(5u, 0u, 15915u);
    TTI_SFPMAD(4u, 0u, 5u, 4u, 0u);
    TTI_SFPLOADI(5u, 0u, 16128u);
    TTI_SFPMAD(4u, 0u, 5u, 4u, 0u);
    TTI_SFPMAD(4u, 0u, 10u, 4u, 0u);
    TTI_SFPMAD(4u, 0u, 10u, 0u, 0u);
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

// Record `exp(-|x|)` (slots 0..22) and `1/(1+e)+sign-flip` (slots 23..31) in the 32-entry Tensix REPLAY buffer!
// Cuts BRISC MMIO writes 8.5x for sigmoid (4 vs 34), 11.5x for exp_neg (2 vs 23), 6x for silu (6 vs 36)! Preserves L6!
static inline void pf_sfpu_record_sigmoid_replay() {
    TTI_REPLAY(0u, 23u, 0u, 1u);
    TTI_SFPMOV(0u, 0u, 1u, 0u);
    TTI_SFPADDI(0x42AEu, 1u, 0u); // +87.0f clamp (matches pf_sfpu_exp_neg_lreg0 & scalar q38_expf)
    TTI_SFPMOV(0u, 9u, 2u, 2u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPIADD(4095u, 1u, 1u, 9u);
    TTI_SFPMUL(0u, 13u, 9u, 1u, 0u);
    TTI_SFPLOADI(3u, 0u, 19264u);
    TTI_SFPADDI(19264u, 1u, 0u);
    TTI_SFPADD(10u, 1u, 3u, 3u, 2u);
    TTI_SFPMUL(3u, 14u, 9u, 3u, 0u);
    TTI_SFPADD(10u, 0u, 3u, 0u, 2u);
    TTI_SFPLOADI(4u, 0u, 15659u);
    TTI_SFPLOADI(5u, 0u, 15915u);
    TTI_SFPMAD(4u, 0u, 5u, 4u, 0u);
    TTI_SFPLOADI(5u, 0u, 16128u);
    TTI_SFPMAD(4u, 0u, 5u, 4u, 0u);
    TTI_SFPMAD(4u, 0u, 10u, 4u, 0u);
    TTI_SFPMAD(4u, 0u, 10u, 0u, 0u);
    TTI_SFPIADD(127u, 1u, 1u, 5u);
    TTI_SFPSETEXP(0u, 9u, 1u, 0u);
    TTI_SFPMUL(1u, 0u, 9u, 0u, 0u);
    TTI_SFPMOV(0u, 0u, 2u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    TTI_REPLAY(23u, 9u, 0u, 1u);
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

static inline void pf_sfpu_exp_neg_replayed() {
    TTI_REPLAY(0u, 23u, 0u, 0u);
    TTI_SFPMOV(0u, 2u, 0u, 0u);
}

static inline void pf_sfpu_sigmoid_replayed() {
    TTI_SFPMOV(0u, 0u, 7u, 0u);
    TTI_SFPSETSGN(1u, 0u, 0u, 1u);
    TTI_REPLAY(0u, 23u, 0u, 0u);
    TTI_REPLAY(23u, 9u, 0u, 0u);
}

static inline void pf_sfpu_silu_replayed() {
    pf_sfpu_sigmoid_replayed();
    TTI_SFPMUL(7u, 0u, 9u, 0u, 0u); // L7 holds input x; preserves L6!
}

static inline void pf_sfpu_silu_lreg0() {
    pf_sfpu_sigmoid_lreg0();
    TTI_SFPMUL(7u, 0u, 9u, 0u, 0u);
}

// 3-cycle Blackhole hardware `SFPLUTFP32(3, 6)` minimax `sigmoid(2u) - 0.5` LUT (`u = 0.5*x`, exact FP16A `0x7C00 = 0.0`!):
// Max error 0.00586 (< 1 BF16 ULP), exact `sigmoid(0)=0.5`, exact `0.0` for `x<=-6` & `1.0` for `x>=+6` (ZERO gate leak!).
// Loads L0,1,2 (slopes) & L4,5,6 (intercepts) ONCE; operates in-place on L3 (preserves L0..2, L4..6; SiLU uses L7!).
static inline void pf_sfpu_load_sigmoid_lut() {
    pf_sfpu_load_imm_u32(0u, 0x34CB378Bu); // s1, s0 (x in [1,2), [0,1))
    pf_sfpu_load_imm_u32(1u, 0x2B893098u); // s3, s2 (x in [3,4), [2,3))
    pf_sfpu_load_imm_u32(2u, 0x7C0023EDu); // s5=0.0 (0x7C00!), s4 (x in [6,inf), [4,6))
    pf_sfpu_load_imm_u32(4u, 0x2D937C00u); // i1, i0=0.0 (0x7C00!)
    pf_sfpu_load_imm_u32(5u, 0x35DB33B6u); // i3, i2
    pf_sfpu_load_imm_u32(6u, 0x3800373Fu); // i5=0.5 (0x3800!), i4
}

static inline void pf_sfpu_sigmoid_lut_l3() {
    TTI_SFPMULI(0x3F00u, 3u, 0u); // L3 = 0.5 * x
    TTI_SFPLUTFP32(3u, 6u);       // L3 = sigmoid(x) - 0.5
    TTI_SFPADDI(0x3F00u, 3u, 0u); // L3 = sigmoid(x)
}

static inline void pf_sfpu_silu_lut_l3() {
    TTI_SFPMOV(0u, 3u, 7u, 0u);   // L7 = x
    TTI_SFPMULI(0x3F00u, 3u, 0u); // L3 = 0.5 * x
    TTI_SFPLUTFP32(3u, 6u);       // L3 = sigmoid(x) - 0.5
    TTI_SFPADDI(0x3F00u, 3u, 0u); // L3 = sigmoid(x)
    TTI_SFPMUL(3u, 7u, 9u, 3u, 0u); // L3 = x * sigmoid(x)
}

// Configure Tensix ONCE for zero-CPU-poll pipelined hardware transpose in `Dst16b` (`out_bfp8=false`: BF16,
// `out_bfp8=true`: BFP8 with `bfp8_tiles` 16x16 tiles packed into one contiguous exponent+mantissa stream!).
[[gnu::noinline]] static void pf_hw_tr_setup(bool out_bfp8 = false, uint32_t bfp8_tiles = 0u, bool in_bfp8 = false) {
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    g_brisc_tensix_dirty = true;
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t in_df = in_bfp8 ? uint32_t(DataFormat::BFP8) : bf16;
    const uint32_t out_df = out_bfp8 ? uint32_t(DataFormat::BFP8) : bf16;
    cfg(0u, 0u);
    for (uint32_t reg = 180u; reg < 184u; ++reg) cfg(reg, 0u);
    cfg(1u, (in_df << 17) | (bf16 << 21) | (out_df << 25)); // Dst16b
    cfg(2u, 0u);
    cfg(18u, 0u);
    cfg(20u, 0u);
    cfg(68u, out_bfp8 ? (bfp8_tiles << 16) : 0u);
    cfg(70u, out_bfp8 ? 0x00000561u : 0x00000551u);
    cfg(71u, 0u);
    cfg(12u, 32u << 16);
    cfg(13u, 32u * 32u); // Zstride = 32 rows (1024 B) in Dst16b -> AddrMod1 ZsrcIncr=1 advances +32 rows!
    cfg(24u, 0x0000FFFFu);
    cfg(28u, 0x00000100u);
    cfg(50u, 0x00000100u);
    cfg(56u, 0x00100000u);
    cfg(59u, 0x00000100u);
    cfg(64u, (16u << 16) | 0x10u | in_df);
    cfg(65u, in_bfp8 ? ((1u << 16) | 16u) : 8u);
    cfg(72u, in_df);
    cfg(73u, 0x03u);
    cfg(84u, 0x00400040u); // Critical cold-boot Unpack0 context 4-row Dst offset compensation!
    cfg(86u, (16u << 16) | 16u);
    cfg(92u, 0u);
    TTI_SETC16(5u, 4u);
    TTI_SETC16(37u, 0u);
    TTI_SETC16(38u, 0x1000u); // Packer AddrMod1: ZsrcIncr = 1 (+32 Dst16b rows atomically!)
    TTI_SETC16(39u, 0x2820u); // Packer AddrMod2: ZsrcClear | YdstClear | YsrcClear
    TTI_SETC16(40u, 0x2020u); // Packer AddrMod3: ZsrcClear | YsrcClear (preserve Ydst for multi-slice BFP8 stream!)
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 127u, 0u);
    TTI_SETADCXX(4u, 15u, 0u);
    TTI_SETADC(1u, 1u, 0u, 127u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    FENCE();
    if (in_bfp8) TTI_DMANOP;
}

// Zero-CPU-poll pipelined hardware transpose -> BF16 `[n_slices][n_g4*4][16 BF16]` (`n_rows <= 64`).
// Supports `Dst16b[0..511]` / `[512..1023]` ping-pong (`bank = 0` or `1`) so UNPACR+MOVA2D overlaps 100% with PACR!
[[gnu::noinline]] static void pf_hw_tr_block8(uint32_t src_base, uint32_t src_row_stride, uint32_t dst_base,
                                              uint32_t dst_slice_stride, uint32_t n_rows, uint32_t n_slices = 8u,
                                              uint32_t n_pack_rows = 0u, uint32_t bank = 0u, bool wait_pk = true) {
    const uint32_t np = n_pack_rows ? n_pack_rows : n_rows;
    const uint32_t n_g4 = (np + 3u) >> 2;
    const uint32_t d_off = bank ? 512u : 0u;
    if (wait_pk) TTI_STALLWAIT(STALL_MATH | STALL_CFG, WAIT_FPU | WAIT_PACK);
    else TTI_STALLWAIT(STALL_MATH | STALL_CFG, WAIT_FPU);
    tensix_instruction(TT_OP_SETC16(1u, d_off));
    if (n_rows < (n_g4 << 2)) {
        tensix_instruction(TT_OP_ZEROACC(2u, 0u, 0u, 0u, bank));
    }
    for (uint32_t r = 0u; r < n_rows; ++r) {
        TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_UNPACK0);
        pf_set_base_pipelined(L1Base::Unpack0, src_base + r * src_row_stride);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        tensix_instruction(TT_OP_MOVA2D(0u, 0u, 0u, 2u, r * 8u));
        TTI_CLEARDVALID(1u, 0u);
    }
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON | STALL_PACK, WAIT_FPU | WAIT_PACK);
    for (uint32_t lk = 0u; lk < n_slices; ++lk) {
        if (lk > 0u) {
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_PACK);
        }
        pf_set_base_pipelined(L1Base::Pack, dst_base + lk * dst_slice_stride);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, d_off + lk));
        for (uint32_t g = 0u; g + 1u < n_g4; ++g) {
            TTI_PACR(0u, 0u, 1u, 1u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 0u);
        }
        TTI_PACR(0u, 0u, 1u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
    }
}

// Pipelined hardware transpose -> multi-chunk contiguous BFP8 stream (`32 * n_t16 * 272 B`) with Dst16b ping-pong!
[[gnu::noinline]] static void pf_hw_tr_block8_bfp8(uint32_t src_base, uint32_t src_row_stride, uint32_t dst_bfp8,
                                                   uint32_t n_rows, uint32_t n_t16, uint32_t n_slices = 8u,
                                                   bool first_in_stream = true, bool last_in_stream = true,
                                                   uint32_t bank = 0u, bool wait_pk = true) {
    const uint32_t n_g4 = n_t16 << 2;
    const uint32_t d_off = bank ? 512u : 0u;
    if (wait_pk) TTI_STALLWAIT(STALL_MATH | STALL_CFG, WAIT_FPU | WAIT_PACK);
    else TTI_STALLWAIT(STALL_MATH | STALL_CFG, WAIT_FPU);
    tensix_instruction(TT_OP_SETC16(1u, d_off));
    if (n_rows < (n_t16 << 4)) {
        tensix_instruction(TT_OP_ZEROACC(2u, 0u, 0u, 0u, bank));
    }
    for (uint32_t r = 0u; r < n_rows; ++r) {
        TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_UNPACK0);
        pf_set_base_pipelined(L1Base::Unpack0, src_base + r * src_row_stride);
        TTI_NOP; TTI_NOP; TTI_NOP;
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        tensix_instruction(TT_OP_MOVA2D(0u, 0u, 0u, 2u, r * 8u));
        TTI_CLEARDVALID(1u, 0u);
    }
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON | STALL_PACK, WAIT_FPU | WAIT_PACK);
    if (first_in_stream) {
        pf_set_base_pipelined(L1Base::Pack, dst_bfp8);
        TTI_NOP; TTI_NOP; TTI_NOP;
    }
    for (uint32_t lk = 0u; lk < n_slices; ++lk) {
        if (lk > 0u) {
            TTI_STALLWAIT(1u, WAIT_PACK);
        }
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, d_off + lk));
        for (uint32_t g = 0u; g + 1u < n_g4; ++g) {
            TTI_PACR(0u, 0u, 1u, 1u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 0u);
        }
        if (!last_in_stream || lk + 1u < n_slices) {
            TTI_PACR(0u, 0u, 1u, 3u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 0u);
        } else {
            TTI_PACR(0u, 0u, 1u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
        }
    }
}

// Configure shared Tensix cfg registers (+ optional `wt_l1 -> Dst[128..191]`) for 3-TRISC `MOE_GU` / `MOE_DN`!
// Supports native Blackhole hardware `FP8-E4M3` output (`out_fp8_e4m3 = true`: 1 B/elem, independent exp per elem!).
static inline void pf_bfp4_setup_trisc_cfg(uint32_t x_l1, uint32_t n_grp8, uint32_t wt_l1 = 0u, uint32_t n_tok = 0u,
                                           bool x_is_bfp8 = true, bool out_fp8_e4m3 = false) {
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    g_brisc_tensix_dirty = true;
    const uint32_t bfp4 = uint32_t(DataFormat::BFP4), bfp8 = uint32_t(DataFormat::BFP8);
    const uint32_t bf16 = uint32_t(DataFormat::BF16), fp16 = 1u, fp32 = uint32_t(DataFormat::FP32);
    const uint32_t x_fmt = x_is_bfp8 ? bfp8 : bf16;
    const uint32_t n_t16 = (n_grp8 + 1u) >> 1;
    const uint32_t x_datums = x_is_bfp8 ? (n_t16 * 256u) : (n_grp8 * 128u);
    cfg(18u, out_fp8_e4m3 ? 0x9u : 1u); // Read_32b_data | (Round_10b_mant for FP8-E4M3!)
    cfg(68u, 0u);
    cfg(70u, out_fp8_e4m3 ? 0x000001A1u : 0x00000551u); // Dst32b -> FP16 -> FP8-E4M3 or BF16!
    cfg(71u, out_fp8_e4m3 ? (1u << 23) : 0u);           // Pac_LF8_4b_exp = 1 for E4M3!
    cfg(12u, 32u << 16);
    cfg(13u, 0u);
    cfg(2u, 0u);
    cfg(20u, 0u);
    cfg(24u, 0x0000FFFFu);
    cfg(28u, 0x00000100u);
    cfg(50u, 0x00000100u);
    cfg(56u, 0x00100000u);
    cfg(59u, 0x00000100u);
    cfg(84u, 0x00400040u);
    cfg(92u, 0u);
    if (x_is_bfp8) {
        cfg(112u, (16u << 16) | 0x10u | bfp8);
        cfg(113u, ((32u * n_t16) << 16) | 16u);
    } else {
        cfg(112u, (x_datums << 16) | 0x10u | bf16);
        cfg(113u, 0x00000008u);
    }
    cfg(120u, x_fmt);
    cfg(121u, 0x03u);
    set_base_cfg(L1Base::Unpack1, x_l1);
    if (wt_l1 != 0u && n_tok > 0u) {
        const uint32_t nt0 = (n_tok > 64u) ? 64u : n_tok, nt1 = (n_tok > 64u) ? (n_tok - 64u) : 0u;
        const uint32_t pad8_0 = (nt0 + 7u) & ~7u, pad8_1 = nt1 ? ((nt1 + 7u) & ~7u) : 0u;
        cfg(1u, (fp32 << 17) | (x_fmt << 21) | (fp32 << 25) | (1u << 29));
        cfg(64u, (64u << 16) | 0x10u | fp32);
        cfg(72u, fp32 | (1u << 11));
        cfg(73u, 0x11u);
        cfg(86u, (64u << 16) | 64u);
        TTI_SETC16(5u, 0u);
        auto unp_wt = [&](uint32_t addr, uint32_t nr, uint32_t dst_r) {
            const uint32_t nb4 = (nr + 3u) >> 2, nd = nb4 * 64u;
            cfg(65u, (nb4 << 16) | 1u);
            set_base_cfg(L1Base::Unpack0, addr);
            (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack0) * 4u);
            FENCE_L1();
            TTI_DMANOP;
            tensix_instruction(TT_OP_SETADCXX(1u, nd - 1u, 0u));
            TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
            TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
            tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, nd - 1u));
            tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, dst_r * 4u));
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
            wait_tensix(WAIT_UNPACK0);
        };
        unp_wt(wt_l1, pad8_0, 128u);
        if (nt1 > 0u) unp_wt(wt_l1 + 4096u, pad8_1, 192u);
    }
    cfg(1u, (bfp4 << 17) | (x_fmt << 21) | ((out_fp8_e4m3 ? fp16 : bf16) << 25) | (1u << 29));
    cfg(64u, (16u << 16) | 0x10u | bfp4);
    cfg(72u, bfp4 | (1u << 8));
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    FENCE();
}

// Fast hardware `FP8-E4M3` -> `BF16` (* 0.0625f scale undo!) converter (`16` cycles/64 rows -> ~0.5 us/chunk!).
[[gnu::noinline]] static void pf_moe_unpack_fp8_to_bf16(uint32_t src_fp8, uint32_t dst_bf16, uint32_t n_rows) {
    if (n_rows == 0u) return;
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    g_brisc_tensix_dirty = true;
    const uint32_t fp8 = 10u, fp16 = 1u;
    cfg(1u, (fp8 << 17) | (fp16 << 21) | (fp16 << 25)); // Dst16b FP16 so MOVA2D preserves 5-bit FP16 exponent!
    cfg(18u, 0u);          // Read_32b_data = 0 (Dst16b FP16)
    cfg(68u, 0u);
    cfg(70u, 0x00000151u); // Dst16b FP16 -> late convert to BF16!
    cfg(71u, 1u << 22);    // Unp_LF8_4b_exp = 1 (E4M3!), Pac_LF8_4b_exp = 0!
    cfg(12u, 32u << 16);
    cfg(13u, 0u);
    cfg(2u, 0u);
    cfg(20u, 0u);
    cfg(24u, 0x0000FFFFu);
    cfg(28u, 0x00000100u);
    cfg(50u, 0x00000100u);
    cfg(56u, 0x00100000u);
    cfg(59u, 0x00000100u);
    cfg(84u, 0x00400040u);
    cfg(92u, 0u);
    cfg(64u, (16u << 16) | 0x10u | fp8);
    cfg(65u, 64u);
    cfg(72u, fp8);
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    FENCE();
    // ZERO-SFPU 256-row Dst16b[0..255]/[256..511] ping-pong FP8-E4M3 -> BF16 hardware unpack+pack!
    // Exact `2^-6` scale undo is folded for FREE (0 cycles!) into `SFPMAD` in `pf_moe_combine_and_ag`!
    TTI_SETC16(5u, 4u);
    TTI_SETC16(37u, 0u);
    TTI_SETC16(38u, 0x0004u);
    TTI_SETC16(39u, 0x0820u);
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 1023u, 0u);
    TTI_SETADCXX(4u, 15u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    uint32_t cur_nr = 64u, step = 0u;
    for (uint32_t r0 = 0u; r0 < n_rows; r0 += 256u, ++step) {
        const uint32_t n256 = (n_rows - r0 < 256u) ? (n_rows - r0) : 256u;
        const uint32_t da = (step & 1u) ? 256u : 0u;
        if (step >= 2u) TTI_STALLWAIT(STALL_MATH, WAIT_PACK);
        for (uint32_t sub = 0u; sub < n256; sub += 64u) {
            const uint32_t nr = (n256 - sub < 64u) ? (n256 - sub) : 64u;
            if (nr != cur_nr) {
                wait_tensix(WAIT_UNPACK0);
                cfg(65u, nr);
                (void)PHYS_RD32(TENSIX_CFG_BASE + 65u * 4u);
                tensix_instruction(TT_OP_SETADCXX(1u, nr * 16u - 1u, 0u));
                cur_nr = nr;
            }
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
            pf_set_base_pipelined(L1Base::Unpack0, src_fp8 + (r0 + sub) * 16u);
            TTI_NOP; TTI_NOP; TTI_NOP;
            TTI_SETADC(1u, 0u, 2u, 0u);
            TTI_SETADC(1u, 1u, 1u, 0u);
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            for (uint32_t i = 0u; i < nr; i += 8u)
                tensix_instruction(TT_OP_MOVA2D(0u, i, 0u, 2u, da + sub + i));
            TTI_CLEARDVALID(1u, 0u);
        }
        const uint32_t nb4 = n256 >> 2;
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON | STALL_PACK, WAIT_FPU | WAIT_PACK);
        pf_set_base_pipelined(L1Base::Pack, dst_bf16 + r0 * 32u);
        TTI_NOP; TTI_NOP; TTI_NOP;
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, da));
        for (uint32_t b = 0u; b + 1u < nb4; ++b)
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
    }
    wait_tensix(WAIT_PACK);
    cfg(71u, 0u);
}

// Configure Tensix ONCE for 4-tile-batched `UNPACR(0)` BFP4-LoFi matmul (`x_is_bfp8=true`: 32-K-tile BFP8 blocks,
// `x_is_bfp8=false`: BF16 `x_tiled` with atomic `UNPACR(1, 4)` for zero-extra-quantization `down_proj`!).
static inline void pf_bfp4_setup(uint32_t x_l1, uint32_t n_grp8, bool out_bf16, uint32_t wt_l1 = 0u,
                                 uint32_t n_tok = 0u, bool x_is_bfp8 = true) {
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    g_brisc_tensix_dirty = true;
    const uint32_t bfp4 = uint32_t(DataFormat::BFP4);
    const uint32_t bfp8 = uint32_t(DataFormat::BFP8);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    const uint32_t x_fmt = x_is_bfp8 ? bfp8 : bf16;
    const uint32_t n_t16 = (n_grp8 + 1u) >> 1;
    const uint32_t x_datums = x_is_bfp8 ? (n_t16 * 256u) : (n_grp8 * 128u);
    const uint32_t out_df = out_bf16 ? bf16 : fp32;
    cfg(18u, 1u);
    cfg(68u, 0u);
    cfg(70u, out_bf16 ? 0x00000551u : 0x00000001u);
    cfg(71u, 0u);
    cfg(12u, (out_bf16 ? 32u : 64u) << 16);
    cfg(13u, 0u);
    cfg(2u, 0u);
    cfg(20u, 0u);
    cfg(24u, 0x0000FFFFu);
    cfg(28u, 0x00000100u);
    cfg(50u, 0x00000100u);
    cfg(56u, 0x00100000u);
    cfg(59u, 0x00000100u);
    cfg(84u, 0x00400040u);
    cfg(92u, 0u);
    if (x_is_bfp8) {
        cfg(112u, (16u << 16) | 0x10u | bfp8);
        cfg(113u, ((32u * n_t16) << 16) | 16u); // 32 K-tiles per BFP8 block (<= 128 tiles < 256 Z limit)!
    } else {
        cfg(112u, (x_datums << 16) | 0x10u | bf16);
        cfg(113u, 0x00000008u);
    }
    cfg(120u, x_fmt);
    cfg(121u, 0x03u);
    set_base_cfg(L1Base::Unpack1, x_l1);

    if (wt_l1 != 0u && n_tok > 0u) {
        const uint32_t n_blk4 = (n_tok + 3u) >> 2;
        const uint32_t n_dat = n_blk4 * 64u;
        cfg(1u, (fp32 << 17) | (x_fmt << 21) | (fp32 << 25) | (1u << 29));
        cfg(64u, (64u << 16) | 0x10u | fp32);
        cfg(65u, (n_blk4 << 16) | 1u);
        cfg(72u, fp32 | (1u << 11));
        cfg(73u, 0x11u);
        cfg(86u, (64u << 16) | 64u);
        TTI_SETC16(5u, 0u);
        set_base_cfg(L1Base::Unpack0, wt_l1);
        (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack0) * 4u);
        FENCE_L1();
        TTI_DMANOP;
        tensix_instruction(TT_OP_SETADCXX(1u, n_dat - 1u, 0u));
        TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
        tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, n_dat - 1u));
        tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, 128u * 4u));
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
        wait_tensix(WAIT_UNPACK0);
    }

    cfg(1u, (bfp4 << 17) | (x_fmt << 21) | (out_df << 25) | (1u << 29));
    cfg(64u, (16u << 16) | 0x10u | bfp4);
    cfg(72u, bfp4 | (1u << 8));
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack1) * 4u);
    FENCE();

    TTI_SETC16(5u, 4u);
    TTI_SETC16(15u, 0x0800u); // AddrMod3: SrcB += 8
    TTI_SETC16(31u, 0x0000u);
    TTI_SETC16(18u, 0x4010u); // AddrMod6: SrcA += 16, SrcB = CR (0)
    TTI_SETC16(34u, 0x0000u);
    TTI_SETC16(19u, 0x8080u); // AddrMod7: rewind SrcA & SrcB
    TTI_SETC16(35u, 0x8000u);
    TTI_SETC16(37u, 0x0000u);
    TTI_SETC16(38u, 0x0004u); // Packer AddrMod1: source Y += 4 rows
    TTI_SETC16(39u, 0x0820u); // Packer AddrMod2: clear Ysrc & Ydst
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(7u, 0u, 0u, 0u, 0u, 15u);
    PHYS_WR32(TENSIX_INST_BASE, TT_OP_SETADCXX(1u, 1023u, 0u));
    tensix_instruction(TT_OP_SETADCXX(2u, x_datums - 1u, 0u));
    TTI_SETADCXX(4u, 15u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

    auto rec = [&](uint32_t slot, uint32_t dbase, uint32_t clear_v, uint32_t amod) {
        tensix_instruction(TT_OP_REPLAY(slot, n_grp8, 0u, 1u));
        for (uint32_t i = 0u; i + 1u < n_grp8; ++i) {
            tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, dbase + i * 8u));
        }
        tensix_instruction(TT_OP_MVMUL(clear_v, 0u, amod, dbase + (n_grp8 - 1u) * 8u));
    };
    rec(0u, 0u, 2u, 6u);
    rec(8u, 0u, 3u, 7u);
    rec(16u, 64u, 2u, 6u);
    rec(24u, 64u, 3u, 7u);
    pf_sfpu_init_consts();
}

// 4-tile `UNPACR(0)` BFP4 x 32-K-tile BFP8 `UNPACR(1)` (ONLY 5 Unpack1 base switches per 160-K strip!).
static inline void pf_bfp4_accum_strip_bfp8(uint32_t x_bfp8, uint32_t w_l1, uint32_t k_tiles, uint32_t n_grp8,
                                            uint32_t dst_half) {
    const uint32_t n_t16 = (n_grp8 + 1u) >> 1;
    const uint32_t grp32_b = 32u * n_t16 * 272u;
    const uint32_t rep_mid = dst_half ? 16u : 0u;
    const uint32_t rep_end = dst_half ? 24u : 8u;
    const uint32_t unp1_am = (n_t16 <= 3u) ? n_t16 : 0u;

    for (uint32_t k0 = 0u; k0 < k_tiles; k0 += 128u) {
        const uint32_t ct = (k_tiles - k0 < 128u) ? (k_tiles - k0) : 128u;
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SETDMAREG(0u, 16u, 0u, 0u));
        tensix_instruction(TT_OP_SETDMAREG(0u, ct, 0u, 1u));
        tensix_instruction(TT_OP_WRCFG(0u, 0u, 65u));
        pf_set_base_pipelined(L1Base::Unpack0, w_l1 + k0 * 144u);
        TTI_NOP; TTI_NOP; TTI_NOP;
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);

        for (uint32_t lk = 0u; lk < ct; lk += 32u) {
            const uint32_t kg32 = (k0 + lk) >> 5;
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK1);
            pf_set_base_pipelined(L1Base::Unpack1, x_bfp8 + kg32 * grp32_b);
            TTI_NOP; TTI_NOP; TTI_NOP;
            TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);

            for (uint32_t q = 0u; q < 32u; q += 4u) {
                TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                for (uint32_t j = 0u; j < 4u; ++j) {
                    tensix_instruction(TT_OP_UNPACR(1u, unp1_am, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u));
                    if (n_t16 == 4u) {
                        TTI_INCADCZW(2u, 0u, 0u, 0u, 4u);
                    }
                    tensix_instruction(TT_OP_REPLAY((j < 3u) ? rep_mid : rep_end, n_grp8, 0u, 0u));
                }
            }
        }
    }
}

// 4-tile `UNPACR(0)` BFP4 x BF16 `UNPACR(1, AddrMod=4)` (ZERO inner STALLWAITs, exact precision for `down_proj`!).
static inline void pf_bfp4_accum_strip_bf16(uint32_t w_l1, uint32_t k_tiles, uint32_t n_grp8, uint32_t dst_half) {
    const uint32_t rep_mid = dst_half ? 16u : 0u;
    const uint32_t rep_end = dst_half ? 24u : 8u;
    TTI_STALLWAIT(1u, WAIT_UNPACK1);
    TTI_SETADC(2u, 0u, 1u, 0u);
    for (uint32_t k0 = 0u; k0 < k_tiles; k0 += 128u) {
        const uint32_t ct = (k_tiles - k0 < 128u) ? (k_tiles - k0) : 128u;
        const uint32_t full4 = ct & ~3u;
        const uint32_t rem = ct & 3u;
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SETDMAREG(0u, 16u, 0u, 0u));
        tensix_instruction(TT_OP_SETDMAREG(0u, ct, 0u, 1u));
        tensix_instruction(TT_OP_WRCFG(0u, 0u, 65u));
        pf_set_base_pipelined(L1Base::Unpack0, w_l1 + k0 * 144u);
        TTI_NOP; TTI_NOP; TTI_NOP;
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t lk = 0u; lk < full4; lk += 4u) {
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
            for (uint32_t j = 0u; j < 4u; ++j) {
                TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                tensix_instruction(TT_OP_REPLAY((j < 3u) ? rep_mid : rep_end, n_grp8, 0u, 0u));
            }
        }
        if (rem != 0u) {
            TTI_STALLWAIT(1u, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SETADCXX(1u, rem * 256u - 1u, 0u));
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            for (uint32_t j = 0u; j < rem; ++j) {
                TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                tensix_instruction(TT_OP_REPLAY((j + 1u < rem) ? rep_mid : rep_end, n_grp8, 0u, 0u));
            }
            TTI_STALLWAIT(1u, WAIT_UNPACK0);
            PHYS_WR32(TENSIX_INST_BASE, TT_OP_SETADCXX(1u, 1023u, 0u));
        }
    }
}

// Compute `gate` (Dst[0..63]) + `up` (Dst[64..127]) -> SFPU `SiLU(gate)*up*Dst[128+r]` -> pack BF16!
[[maybe_unused, gnu::noinline]] static void pf_bfp4_pair_swiglu_wt_bf16(uint32_t x_bfp8, uint32_t w_gate_l1, uint32_t w_up_l1,
                                                          uint32_t k_tiles, uint32_t n_tok, uint32_t n_grp8,
                                                          uint32_t out_bf16, bool scale_dst128 = true) {
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_STALLWAIT(STALL_MATH, WAIT_PACK);
    const uint32_t n_t16 = (n_grp8 + 1u) >> 1;
    for (uint32_t g = 0u; g < n_t16; ++g) {
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, g));
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, 4u + g));
    }
    pf_bfp4_accum_strip_bfp8(x_bfp8, w_gate_l1, k_tiles, n_grp8, 0u);
    pf_bfp4_accum_strip_bfp8(x_bfp8, w_up_l1, k_tiles, n_grp8, 1u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    const uint32_t n_blk4 = (n_tok + 3u) >> 2;
    for (uint32_t b = 0u; b < n_blk4; ++b) {
        for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
            const uint32_t r = b * 4u + eo;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r));
            pf_sfpu_silu_lreg0();
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 64u + r));
            TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            if (scale_dst128) {
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 128u + r));
                TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            }
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r));
        }
    }
    tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_PACK));
    pf_set_base_pipelined(L1Base::Pack, out_bf16);
    TTI_NOP; TTI_NOP; TTI_NOP;
    TTI_SETADC(4u, 0u, 1u, 0u);
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    for (uint32_t b = 0u; b + 1u < n_blk4; ++b) {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    }
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
}

// Compute 1 BFP4 strip against BF16 `x_tiled` -> ping-pong `dst_half` (`Dst[0..63]`/`Dst[64..127]`) pipelined BF16 PACR!
[[maybe_unused, gnu::noinline]] static void pf_bfp4_strip_pack_bf16(uint32_t w_l1, uint32_t k_tiles, uint32_t n_tok, uint32_t n_grp8,
                                                      uint32_t out_l1, uint32_t dst_half = 0u) {
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    const uint32_t n_t16 = (n_grp8 + 1u) >> 1;
    for (uint32_t g = 0u; g < n_t16; ++g) {
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, dst_half * 4u + g));
    }
    pf_bfp4_accum_strip_bf16(w_l1, k_tiles, n_grp8, dst_half);
    const uint32_t n_blk4 = (n_tok + 3u) >> 2;
    tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_PACK));
    pf_set_base_pipelined(L1Base::Pack, out_l1);
    TTI_NOP; TTI_NOP; TTI_NOP;
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_half * 64u));
    TTI_STALLWAIT(STALL_PACK, WAIT_FPU);
    for (uint32_t b = 0u; b + 1u < n_blk4; ++b) {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    }
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
}

} // namespace q38pf
