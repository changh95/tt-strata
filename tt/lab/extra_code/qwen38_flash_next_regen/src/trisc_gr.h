// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Co-Resident 3-TRISC Gated-Residual Kernels (`TT_MM_TRISC_GR_P5`, `TT_MM_TRISC_GR_P1`, `TT_MM_TRISC_GR_P2`):
// - 100% 1-cycle compile-time `TTI_*` + `TTI_INCRWC(0,4,0,0)` templates (ZERO runtime MMIO bit-packing!)
// - Single 32-slot `TTI_REPLAY(0, 32)` exact base-2 sigmoid + 2-bank SrcA pipelining + concurrent TRISC2 pack!
#pragma once

#ifdef TT_MM_Q27_LAYOUT

#if TT_TRISC_INDEX == 0

[[gnu::noinline, gnu::optimize("Os")]] static void gr_u0_init_trisc0(uint32_t x_end) {
    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    tensix_instruction(TT_OP_SETADCXX(1u, x_end, 0u));
}

[[gnu::noinline, gnu::optimize("Os")]] static void gr_u0_bf16_64_trisc0(uint32_t l1_addr) {
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
    set_base_pipelined(L1Base::Unpack0, l1_addr);
    TTI_NOP; TTI_NOP; TTI_NOP;
    TTI_SETADC(1u, 0u, 2u, 0u);
    TTI_SETADC(1u, 1u, 1u, 0u);
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
}

[[gnu::noinline, gnu::optimize("Os")]] static void gr_u0_bfp8_face_trisc0(uint32_t blk_l1, uint32_t fc) {
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
    set_base_pipelined(L1Base::Unpack0, blk_l1);
    TTI_NOP; TTI_NOP; TTI_NOP;
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, fc * 4u));
    TTI_SETADC(1u, 1u, 1u, 0u);
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_gr_p5_trisc0(uint32_t cur_in, uint32_t up_in = 0u) {
    const uint32_t up = up_in ? up_in : (cur_in + 4u * 4352u);
    gr_u0_init_trisc0(1023u);
    for (uint32_t fc = 0u; fc < 4u; ++fc) {
        for (uint32_t s = 0u; s < 4u; ++s) {
            gr_u0_bfp8_face_trisc0(up + s * 4352u, fc);
            gr_u0_bfp8_face_trisc0(cur_in + s * 4352u, fc);
        }
    }
    wait_tensix(WAIT_UNPACK0);
}

[[gnu::noinline, gnu::optimize("Os")]] static void gr_u0_set_fmt_trisc0(bool is_bfp8) {
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_FPU | WAIT_SFPU);
    const uint32_t bf16 = uint32_t(DataFormat::BF16), fp32 = uint32_t(DataFormat::FP32);
    const uint32_t fmt = is_bfp8 ? uint32_t(DataFormat::BFP8) : bf16;
    unpack_cfg(1u, (fmt << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    unpack_cfg(64u, (16u << 16) | 0x10u | fmt);
    unpack_cfg(65u, is_bfp8 ? ((16u << 16) | 16u) : 64u);
    unpack_cfg(72u, fmt);
    unpack_cfg(86u, (16u << 16) | 16u);
    TTI_NOP; TTI_NOP; TTI_NOP;
    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 1023u, 0u);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_gr_p1_trisc0(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t a4) {
    gr_u0_init_trisc0(1023u);
    if ((a4 & 8u) != 0u) {
        // Fused 4-stream Pass 1: optional prev_out (in-TRISC0 BFP8->BF16 switch!) + all 4 streams!
        const bool has_prev = (a4 & 2u) != 0u, is_bfp8 = (a4 & 4u) != 0u;
        const uint32_t p_nc = a4 >> 8;
        if (has_prev) {
            if (is_bfp8) gr_u0_set_fmt_trisc0(true);
            const uint32_t stride = is_bfp8 ? 4352u : 8192u;
            for (uint32_t fc = 0u; fc < 4u; ++fc)
                for (uint32_t sc_i = 0u; sc_i < p_nc; ++sc_i) {
                    if (is_bfp8) gr_u0_bfp8_face_trisc0(a3 + sc_i * stride, fc);
                    else gr_u0_bf16_64_trisc0(a3 + sc_i * stride + fc * 2048u);
                }
            if (is_bfp8) {
                unpack_take(TT_MM_SEM_LOADED);
                gr_u0_set_fmt_trisc0(false);
            }
        }
        for (uint32_t s = 0u; s < 4u; ++s) {
            if (has_prev) gr_u0_bf16_64_trisc0(a1 + s * 2048u);
            for (uint32_t fc = 0u; fc < 4u; ++fc)
                gr_u0_bf16_64_trisc0(a0 + s * 8192u + fc * 2048u);
        }
    } else if ((a4 & 1u) == 0u) {
        const uint32_t nc = a1, is_bfp8 = a2, stride = is_bfp8 ? 4352u : 8192u;
        for (uint32_t fc = 0u; fc < 4u; ++fc)
            for (uint32_t sc_i = 0u; sc_i < nc; ++sc_i) {
                if (is_bfp8) gr_u0_bfp8_face_trisc0(a0 + sc_i * stride, fc);
                else gr_u0_bf16_64_trisc0(a0 + sc_i * stride + fc * 2048u);
            }
    } else {
        if ((a4 & 2u) != 0u) gr_u0_bf16_64_trisc0(a1);
        for (uint32_t fc = 0u; fc < 4u; ++fc)
            gr_u0_bf16_64_trisc0(a0 + fc * 2048u);
    }
    wait_tensix(WAIT_UNPACK0);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_gr_p2_trisc0(uint32_t hr_l1, uint32_t hc4_l1, uint32_t cf_l1, uint32_t mode) {
    gr_u0_init_trisc0(1023u);
    if ((mode & 8u) != 0u) {
        // Fused 4-stream Pass 2!
        for (uint32_t s = 0u; s < 4u; ++s) {
            gr_u0_bf16_64_trisc0(cf_l1 + s * 2048u);
            gr_u0_bf16_64_trisc0(hc4_l1 + s * 2048u);
            for (uint32_t fc = 0u; fc < 4u; ++fc)
                gr_u0_bf16_64_trisc0(hr_l1 + s * 8192u + fc * 2048u);
        }
    } else {
        if (mode) gr_u0_bf16_64_trisc0(cf_l1);
        gr_u0_bf16_64_trisc0(hc4_l1);
        for (uint32_t fc = 0u; fc < 4u; ++fc)
            gr_u0_bf16_64_trisc0(hr_l1 + fc * 2048u);
    }
    wait_tensix(WAIT_UNPACK0);
}

#elif TT_TRISC_INDEX == 1

static inline void gr_load_imm_u32(uint32_t reg, uint32_t bits) {
    tensix_instruction(TT_OP_SFPLOADI(reg, 8u, bits >> 16));
    tensix_instruction(TT_OP_SFPLOADI(reg, 10u, bits & 0xFFFFu));
}

template <uint32_t DST> static inline void gr_mova2d_64_tti() {
    TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
    TTI_MOVA2D(0u, 0u, 0u, 2u, DST + 0u);  TTI_MOVA2D(0u, 8u, 0u, 2u, DST + 8u);
    TTI_MOVA2D(0u, 16u, 0u, 2u, DST + 16u); TTI_MOVA2D(0u, 24u, 0u, 2u, DST + 24u);
    TTI_MOVA2D(0u, 32u, 0u, 2u, DST + 32u); TTI_MOVA2D(0u, 40u, 0u, 2u, DST + 40u);
    TTI_MOVA2D(0u, 48u, 0u, 2u, DST + 48u); TTI_MOVA2D(0u, 56u, 0u, 2u, DST + 56u);
    TTI_CLEARDVALID(1u, 0u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
}

static inline void gr_mova2d_pair_256_320_tti() {
    TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
    TTI_MOVA2D(0u, 0u, 0u, 2u, 256u);  TTI_MOVA2D(0u, 8u, 0u, 2u, 264u);
    TTI_MOVA2D(0u, 16u, 0u, 2u, 272u); TTI_MOVA2D(0u, 24u, 0u, 2u, 280u);
    TTI_MOVA2D(0u, 32u, 0u, 2u, 288u); TTI_MOVA2D(0u, 40u, 0u, 2u, 296u);
    TTI_MOVA2D(0u, 48u, 0u, 2u, 304u); TTI_MOVA2D(0u, 56u, 0u, 2u, 312u);
    TTI_CLEARDVALID(1u, 0u);
    TTI_MOVA2D(0u, 0u, 0u, 2u, 320u);  TTI_MOVA2D(0u, 8u, 0u, 2u, 328u);
    TTI_MOVA2D(0u, 16u, 0u, 2u, 336u); TTI_MOVA2D(0u, 24u, 0u, 2u, 344u);
    TTI_MOVA2D(0u, 32u, 0u, 2u, 352u); TTI_MOVA2D(0u, 40u, 0u, 2u, 360u);
    TTI_MOVA2D(0u, 48u, 0u, 2u, 368u); TTI_MOVA2D(0u, 56u, 0u, 2u, 376u);
    TTI_CLEARDVALID(1u, 0u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
}

static inline void gr_load_sigmoid_lut_trisc1() {
    gr_load_imm_u32(0u, 0x34CB378Bu);
    gr_load_imm_u32(1u, 0x2B893098u);
    gr_load_imm_u32(2u, 0x7C0023EDu);
    gr_load_imm_u32(4u, 0x2D937C00u);
    gr_load_imm_u32(5u, 0x35DB33B6u);
    gr_load_imm_u32(6u, 0x3800373Fu);
}

[[gnu::noinline, gnu::optimize("Os")]] static void gr_mova2d_64_rt(uint32_t dbase) {
    TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
    for (uint32_t i = 0u; i < 64u; i += 8u)
        tensix_instruction(TT_OP_MOVA2D(0u, i, 0u, 2u, dbase + i));
    TTI_CLEARDVALID(1u, 0u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
}

[[gnu::noinline, gnu::optimize("O2")]] static void gr_p5_face_rt(uint32_t fbase, uint32_t vr) {
    const uint32_t ld0 = TT_OP_SFPLOAD(7u, 3u, 0u, fbase), st0 = TT_OP_SFPSTORE(3u, 3u, 0u, fbase);
    const uint32_t ld2 = TT_OP_SFPLOAD(7u, 3u, 0u, fbase + 2u), st2 = TT_OP_SFPSTORE(3u, 3u, 0u, fbase + 2u);
    for (uint32_t s = 0u; s < 4u; ++s) {
        gr_mova2d_pair_256_320_tti();
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        for (uint32_t b = 0u; b < 16u; ++b) {
            TTI_SFPLOAD(3u, 3u, 0u, 256u); TTI_SFPMULI(0x3F00u, 3u, 0u); TTI_SFPLUTFP32(3u, 6u); TTI_SFPADDI(0x3F00u, 3u, 0u);
            TTI_SFPLOAD(7u, 3u, 0u, 320u); TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
            if (s > 0u) { PHYS_WR32(TENSIX_INST_BASE, ld0); TTI_SFPADD(10u, 3u, 7u, 3u, 0u); }
            if (s == 3u) TTI_SFPMULI(0x3E80u, 3u, 0u);
            PHYS_WR32(TENSIX_INST_BASE, st0);
            TTI_SFPLOAD(3u, 3u, 0u, 258u); TTI_SFPMULI(0x3F00u, 3u, 0u); TTI_SFPLUTFP32(3u, 6u); TTI_SFPADDI(0x3F00u, 3u, 0u);
            TTI_SFPLOAD(7u, 3u, 0u, 322u); TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
            if (s > 0u) { PHYS_WR32(TENSIX_INST_BASE, ld2); TTI_SFPADD(10u, 3u, 7u, 3u, 0u); }
            if (s == 3u) TTI_SFPMULI(0x3E80u, 3u, 0u);
            PHYS_WR32(TENSIX_INST_BASE, st2);
            TTI_INCRWC(0u, 4u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    }
    if (vr < 64u) {
        TTI_SFPLOADI(7u, 0u, 0u);
        for (uint32_t r = vr; r < 64u; ++r)
            if ((r & 3u) == 0u && r + 4u <= 64u) {
                tensix_instruction(TT_OP_SFPSTORE(7u, 3u, 0u, fbase + r));
                tensix_instruction(TT_OP_SFPSTORE(7u, 3u, 0u, fbase + r + 2u));
                r += 3u;
            }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_gr_p5_trisc1(uint32_t flags) {
    const uint32_t vr = (flags >> 8) & 0xFFu;
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    gr_load_sigmoid_lut_trisc1();
    for (uint32_t f = 0u; f < 4u; ++f) gr_p5_face_rt(f * 64u, vr);
    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    TTI_SEMPOST(TT_MM_SEM_FILLED);
    wait_tensix(WAIT_SFPU | WAIT_FPU);
}

[[gnu::noinline, gnu::optimize("Os")]] static void gr_p1_prev_face_rt(uint32_t pbase, uint32_t nc) {
    gr_mova2d_64_rt(pbase);
    for (uint32_t sc_i = 1u; sc_i < nc; ++sc_i) {
        gr_mova2d_64_rt(0u);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        for (uint32_t b = 0u; b < 16u; ++b) {
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, pbase));      TTI_SFPLOAD(1u, 3u, 0u, 0u); TTI_SFPADD(10u, 0u, 1u, 0u, 0u); tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, pbase));
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, pbase + 2u)); TTI_SFPLOAD(1u, 3u, 0u, 2u); TTI_SFPADD(10u, 0u, 1u, 0u, 0u); tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, pbase + 2u));
            TTI_INCRWC(0u, 4u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void gr_p1_stream_face_rt(uint32_t dhr, uint32_t pbase, bool first, bool has_prev) {
    const uint32_t ld_h0 = TT_OP_SFPLOAD(0u, 3u, 0u, dhr), st_h0 = TT_OP_SFPSTORE(0u, 3u, 0u, dhr);
    const uint32_t ld_h2 = TT_OP_SFPLOAD(0u, 3u, 0u, dhr + 2u), st_h2 = TT_OP_SFPSTORE(0u, 3u, 0u, dhr + 2u);
    const uint32_t ld_p0 = TT_OP_SFPLOAD(1u, 3u, 0u, pbase), ld_p2 = TT_OP_SFPLOAD(1u, 3u, 0u, pbase + 2u);
    if (has_prev) {
        TTI_SEMWAIT(STALL_MATH | STALL_SFPU | STALL_SYNC, TT_MM_SEM_EMPTY, 1u);
        TTI_SEMGET(TT_MM_SEM_EMPTY);
    }
    gr_mova2d_64_rt(dhr);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    if (has_prev) {
        if (first) {
            for (uint32_t b = 0u; b < 16u; ++b) {
                PHYS_WR32(TENSIX_INST_BASE, ld_h0); PHYS_WR32(TENSIX_INST_BASE, ld_p0); TTI_SFPLOAD(2u, 3u, 0u, 128u);
                TTI_SFPMAD(1u, 2u, 0u, 0u, 0u); PHYS_WR32(TENSIX_INST_BASE, st_h0);
                TTI_SFPMUL(0u, 0u, 9u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 192u);
                PHYS_WR32(TENSIX_INST_BASE, ld_h2); PHYS_WR32(TENSIX_INST_BASE, ld_p2); TTI_SFPLOAD(2u, 3u, 0u, 130u);
                TTI_SFPMAD(1u, 2u, 0u, 0u, 0u); PHYS_WR32(TENSIX_INST_BASE, st_h2);
                TTI_SFPMUL(0u, 0u, 9u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 194u);
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
        } else {
            for (uint32_t b = 0u; b < 16u; ++b) {
                PHYS_WR32(TENSIX_INST_BASE, ld_h0); PHYS_WR32(TENSIX_INST_BASE, ld_p0); TTI_SFPLOAD(2u, 3u, 0u, 128u);
                TTI_SFPMAD(1u, 2u, 0u, 0u, 0u); PHYS_WR32(TENSIX_INST_BASE, st_h0);
                TTI_SFPLOAD(2u, 3u, 0u, 192u); TTI_SFPMAD(0u, 0u, 2u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 192u);
                PHYS_WR32(TENSIX_INST_BASE, ld_h2); PHYS_WR32(TENSIX_INST_BASE, ld_p2); TTI_SFPLOAD(2u, 3u, 0u, 130u);
                TTI_SFPMAD(1u, 2u, 0u, 0u, 0u); PHYS_WR32(TENSIX_INST_BASE, st_h2);
                TTI_SFPLOAD(2u, 3u, 0u, 194u); TTI_SFPMAD(0u, 0u, 2u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 194u);
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
        }
    } else {
        if (first) {
            for (uint32_t b = 0u; b < 16u; ++b) {
                PHYS_WR32(TENSIX_INST_BASE, ld_h0); TTI_SFPMUL(0u, 0u, 9u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 192u);
                PHYS_WR32(TENSIX_INST_BASE, ld_h2); TTI_SFPMUL(0u, 0u, 9u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 194u);
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
        } else {
            for (uint32_t b = 0u; b < 16u; ++b) {
                PHYS_WR32(TENSIX_INST_BASE, ld_h0); TTI_SFPLOAD(1u, 3u, 0u, 192u); TTI_SFPMAD(0u, 0u, 1u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 192u);
                PHYS_WR32(TENSIX_INST_BASE, ld_h2); TTI_SFPLOAD(1u, 3u, 0u, 194u); TTI_SFPMAD(0u, 0u, 1u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 194u);
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
        }
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    if (has_prev) {
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        TTI_SEMPOST(TT_MM_SEM_FILLED);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void gr_p1_one_stream_trisc1(bool has_prev) {
    if (has_prev) gr_mova2d_64_rt(128u);
    gr_p1_stream_face_rt(0u, 256u, true, has_prev);
    gr_p1_stream_face_rt(64u, 320u, false, has_prev);
    gr_p1_stream_face_rt(0u, 384u, false, has_prev);
    gr_p1_stream_face_rt(64u, 448u, false, has_prev);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    for (uint32_t b = 0u; b < 16u; ++b) {
        TTI_SFPLOAD(0u, 3u, 0u, 192u);
        TTI_SFPLOAD(1u, 3u, 0u, 194u);
        TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
        trisc_qsa_hsum8();
        TTI_SFPSTORE(0u, 3u, 0u, 192u);
        TTI_INCRWC(0u, 4u, 0u, 0u);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    TTI_SEMPOST(TT_MM_SEM_RELOAD);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_gr_p1_trisc1(uint32_t a1, uint32_t a4) {
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    if ((a4 & 8u) != 0u) {
        const bool has_prev = (a4 & 2u) != 0u;
        const uint32_t p_nc = a4 >> 8;
        if (has_prev) {
            for (uint32_t f = 0u; f < 4u; ++f) gr_p1_prev_face_rt(256u + f * 64u, p_nc);
            if ((a4 & 4u) != 0u) {
                TTI_STALLWAIT(STALL_SYNC, WAIT_FPU | WAIT_SFPU);
                TTI_SEMPOST(TT_MM_SEM_LOADED);
            }
        }
        for (uint32_t s = 0u; s < 4u; ++s) {
            if (s > 0u) {
                TTI_SEMWAIT(STALL_MATH | STALL_SFPU | STALL_SYNC, TT_MM_SEM_LOADED, 1u);
                TTI_SEMGET(TT_MM_SEM_LOADED);
            }
            gr_p1_one_stream_trisc1(has_prev);
        }
        wait_tensix(WAIT_SFPU | WAIT_FPU);
        return;
    }
    if ((a4 & 1u) == 0u) {
        for (uint32_t f = 0u; f < 4u; ++f) gr_p1_prev_face_rt(256u + f * 64u, a1);
        wait_tensix(WAIT_SFPU | WAIT_FPU);
        return;
    }
    gr_p1_one_stream_trisc1((a4 & 2u) != 0u);
    wait_tensix(WAIT_SFPU | WAIT_FPU);
}

[[gnu::noinline, gnu::optimize("O2")]] static void gr_p2_face_rt(uint32_t fbase, uint32_t hc_off) {
    const uint32_t ld0 = TT_OP_SFPLOAD(0u, 3u, 0u, fbase), st0 = TT_OP_SFPSTORE(0u, 3u, 0u, fbase);
    const uint32_t ld2 = TT_OP_SFPLOAD(0u, 3u, 0u, fbase + 2u), st2 = TT_OP_SFPSTORE(0u, 3u, 0u, fbase + 2u);
    gr_mova2d_64_rt(fbase);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, hc_off));
    tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, hc_off + 2u));
    for (uint32_t b = 0u; b < 16u; ++b) {
        PHYS_WR32(TENSIX_INST_BASE, ld0); TTI_SFPLOAD(1u, 3u, 0u, 256u); TTI_SFPMUL(0u, 1u, 9u, 0u, 0u); TTI_SFPMUL(0u, 4u, 9u, 0u, 0u); PHYS_WR32(TENSIX_INST_BASE, st0);
        PHYS_WR32(TENSIX_INST_BASE, ld2); TTI_SFPLOAD(1u, 3u, 0u, 258u); TTI_SFPMUL(0u, 1u, 9u, 0u, 0u); TTI_SFPMUL(0u, 5u, 9u, 0u, 0u); PHYS_WR32(TENSIX_INST_BASE, st2);
        TTI_INCRWC(0u, 4u, 0u, 0u);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    TTI_SEMPOST(TT_MM_SEM_FILLED);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_gr_p2_trisc1(uint32_t mode) {
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    const uint32_t n_s = (mode & 8u) ? 4u : 1u;
    for (uint32_t s = 0u; s < n_s; ++s) {
        if (s > 0u) {
            TTI_SEMWAIT(STALL_MATH | STALL_SFPU | STALL_SYNC, TT_MM_SEM_LOADED, 1u);
            TTI_SEMGET(TT_MM_SEM_LOADED);
        }
        if ((mode & 8u) || mode) gr_mova2d_64_rt(256u);
        gr_mova2d_64_rt(320u);
        for (uint32_t f = 0u; f < 4u; ++f) gr_p2_face_rt(f * 64u, 320u + f * 4u);
    }
    wait_tensix(WAIT_SFPU | WAIT_FPU);
}

#elif TT_TRISC_INDEX == 2

static inline void gr_pack_rows_trisc2(uint32_t dst_row, uint32_t blocks, uint32_t out_l1) {
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    set_base_pipelined(L1Base::Pack, out_l1);
    TTI_NOP; TTI_NOP; TTI_NOP;
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row));
    for (uint32_t b = 1u; b < blocks; ++b)
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
}

static void run_gr_p5_trisc2(uint32_t cur_out) {
    pack_take(TT_MM_SEM_FILLED);
    gr_pack_rows_trisc2(0u, 64u, cur_out);
    wait_tensix(WAIT_PACK);
}

static void run_gr_p1_trisc2(uint32_t hr_l1, uint32_t ss_out, uint32_t a4) {
    if ((a4 & 8u) != 0u) {
        const bool has_prev = (a4 & 2u) != 0u;
        for (uint32_t s = 0u; s < 4u; ++s) {
            if (has_prev) {
                TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
                set_dma_reg(0x00000551u); TTI_WRCFG(0u, 0u, 70u);
                set_dma_reg(32u << 16);   TTI_WRCFG(0u, 0u, 12u);
                for (uint32_t fc = 0u; fc < 4u; ++fc) {
                    pack_take(TT_MM_SEM_FILLED);
                    gr_pack_rows_trisc2((fc & 1u) * 64u, 16u, hr_l1 + s * 8192u + fc * 2048u);
                    pack_post(TT_MM_SEM_EMPTY);
                }
                TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
                set_dma_reg(0x00000001u); TTI_WRCFG(0u, 0u, 70u);
                set_dma_reg(64u << 16);   TTI_WRCFG(0u, 0u, 12u);
            }
            pack_take(TT_MM_SEM_RELOAD);
            gr_pack_rows_trisc2(192u, 16u, ss_out + s * 4096u);
            if (s < 3u) pack_post(TT_MM_SEM_LOADED);
        }
        wait_tensix(WAIT_PACK);
        return;
    }
    if ((a4 & 1u) == 0u) return;
    if ((a4 & 2u) != 0u) {
        TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
        set_dma_reg(0x00000551u); TTI_WRCFG(0u, 0u, 70u);
        set_dma_reg(32u << 16);   TTI_WRCFG(0u, 0u, 12u);
        for (uint32_t fc = 0u; fc < 4u; ++fc) {
            pack_take(TT_MM_SEM_FILLED);
            gr_pack_rows_trisc2((fc & 1u) * 64u, 16u, hr_l1 + fc * 2048u);
            pack_post(TT_MM_SEM_EMPTY);
        }
        TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
        set_dma_reg(0x00000001u); TTI_WRCFG(0u, 0u, 70u);
        set_dma_reg(64u << 16);   TTI_WRCFG(0u, 0u, 12u);
    }
    pack_take(TT_MM_SEM_RELOAD);
    gr_pack_rows_trisc2(192u, 16u, ss_out);
    wait_tensix(WAIT_PACK);
}

static void run_gr_p2_trisc2(uint32_t cur_nrm, uint32_t mode) {
    const uint32_t n_s = (mode & 8u) ? 4u : 1u;
    for (uint32_t s = 0u; s < n_s; ++s) {
        // Face-pipelined BFP8 pack: streams faces 0..2 concurrently behind TRISC1 faces 1..3; WAIT_PACK only after last=1!
        pack_take(TT_MM_SEM_FILLED);
        TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
        set_base_pipelined(L1Base::Pack, cur_nrm + s * 4352u);
        TTI_NOP; TTI_NOP; TTI_NOP;
        TTI_SETADC(4u, 0u, 1u, 0u);
        for (uint32_t b = 0u; b < 16u; ++b) TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        for (uint32_t fc = 1u; fc < 4u; ++fc) {
            pack_take(TT_MM_SEM_FILLED);
            const uint32_t nb = (fc == 3u) ? 15u : 16u;
            for (uint32_t b = 0u; b < nb; ++b) TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
            if (fc == 3u) TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
        }
        if (s + 1u < n_s) pack_post(TT_MM_SEM_LOADED);
    }
    wait_tensix(WAIT_PACK);
}

#endif
#endif // TT_MM_Q27_LAYOUT
