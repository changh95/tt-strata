// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Co-Resident 3-TRISC 128-Tok Weight-Reuse Grouped MoE Engines (`TT_MM_TRISC_MOE_GU` & `TT_MM_TRISC_MOE_DN`):
// - Reuses EVERY BFP4 weight strip across BOTH 64-tok halves (`nt <= 128`) -> cuts DRAM weight reads ~1.85x!
// - TRISC0 (Unpack0/1) + TRISC1 (MVMUL + Deg-4 SiLU*wt SFPU) + TRISC2 (Pack) run 100% pipelined while BRISC
//   streams weights, prefetches `x_rows`/`sw_rows`, and scatters outputs concurrently!
#pragma once

#ifdef TT_MM_Q27_LAYOUT

#if TT_TRISC_INDEX == 0

[[gnu::noinline, gnu::optimize("Os")]] static void moe_init_trisc0(uint32_t sem_cfg, uint32_t x_datums) {
    const uint32_t sem_empty_init = sem_cfg & 0xFFu;
    const uint32_t unp0_x = (sem_cfg >> 8) ? (sem_cfg >> 8) : 1023u;
    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    tensix_instruction(TT_OP_SETADCXX(1u, unp0_x, 0u));
    tensix_instruction(TT_OP_SETADCXX(2u, x_datums - 1u, 0u));
    tensix_instruction(TT_OP_SEMINIT(15u, sem_empty_init, TT_MM_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, TT_MM_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, TT_MM_SEM_RELOAD));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, TT_MM_SEM_LOADED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, TT_MM_SEM_HALF_FREE));
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
}

static inline void moe_set_unp1_bfp8_t16(uint32_t n_t16) {
    tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK1));
    set_dma_reg(((32u * n_t16) << 16) | 16u);
    tensix_instruction(TT_OP_WRCFG(0u, 0u, 113u));
    TTI_NOP; TTI_NOP; TTI_NOP;
    tensix_instruction(TT_OP_SETADCXX(2u, n_t16 * 256u - 1u, 0u));
}

static inline void moe_unpack_strip_bfp8(uint32_t x_bfp8, uint32_t w_l1, uint32_t n_t16) {
    const uint32_t grp32_b = 32u * n_t16 * 272u;
    const uint32_t unp1_am = (n_t16 <= 3u) ? n_t16 : 0u;
    for (uint32_t k0 = 0u; k0 < 160u; k0 += 128u) {
        const uint32_t ct = (160u - k0 < 128u) ? (160u - k0) : 128u;
        tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0));
        tensix_instruction(TT_OP_SETDMAREG(0u, 16u, 0u, 0u));
        tensix_instruction(TT_OP_SETDMAREG(0u, ct, 0u, 1u));
        tensix_instruction(TT_OP_WRCFG(0u, 0u, 65u));
        set_base_pipelined(L1Base::Unpack0, w_l1 + k0 * 144u);
        TTI_NOP; TTI_NOP; TTI_NOP;
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t lk = 0u; lk < ct; lk += 32u) {
            const uint32_t kg32 = (k0 + lk) >> 5;
            tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK1));
            set_base_pipelined(L1Base::Unpack1, x_bfp8 + kg32 * grp32_b);
            TTI_NOP; TTI_NOP; TTI_NOP;
            TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
            for (uint32_t q = 0u; q < 32u; q += 4u) {
                TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                for (uint32_t j = 0u; j < 4u; ++j) {
                    tensix_instruction(TT_OP_UNPACR(1u, unp1_am, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u));
                    if (n_t16 == 4u) TTI_INCADCZW(2u, 0u, 0u, 0u, 4u);
                }
            }
        }
    }
}

static void run_moe_gu_trisc0(uint32_t x0_bfp8, uint32_t w_base, uint32_t packed_tok, uint32_t x1_bfp8) {
    volatile TtMmSync &sync = *(volatile TtMmSync *)TT_MM_SYNC_ADDR;
    const uint32_t n_tok = packed_tok & 0xFFFFu;
    const uint32_t nt0 = (n_tok > 64u) ? 64u : n_tok;
    const uint32_t nt1 = (n_tok > 64u) ? (n_tok - 64u) : 0u;
    const uint32_t t16_0 = (((nt0 + 7u) >> 3) + 1u) >> 1;
    const uint32_t t16_1 = (nt1 > 0u) ? ((((nt1 + 7u) >> 3) + 1u) >> 1) : 0u;
    constexpr uint32_t kGuSb = 2560u * 9u;
    for (uint32_t s = 0u; s < 10u; ++s) {
        while (sync.w_ready.value <= s) FENCE();
        const uint32_t w_l1 = w_base + (s % 3u) * 0xC000u;
        if (nt1 > 0u && t16_1 != t16_0) moe_set_unp1_bfp8_t16(t16_0);
        moe_unpack_strip_bfp8(x0_bfp8, w_l1, t16_0);
        moe_unpack_strip_bfp8(x0_bfp8, w_l1 + kGuSb, t16_0);
        if (nt1 > 0u) {
            if (t16_1 != t16_0) moe_set_unp1_bfp8_t16(t16_1);
            moe_unpack_strip_bfp8(x1_bfp8, w_l1, t16_1);
            moe_unpack_strip_bfp8(x1_bfp8, w_l1 + kGuSb, t16_1);
        }
        wait_tensix(WAIT_UNPACK0);
        sync.w_free[0].value = s + 1u;
        FENCE();
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
}

static inline void moe_unpack_dn_one(uint32_t x_tiled, uint32_t w_l1, uint32_t k_tiles, uint32_t x_datums,
                                     bool set_x_cfg) {
    const uint32_t full4 = k_tiles & ~3u, rem = k_tiles & 3u;
    tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
    if (set_x_cfg) {
        set_dma_reg((x_datums << 16) | 0x10u | uint32_t(DataFormat::BF16));
        tensix_instruction(TT_OP_WRCFG(0u, 0u, 112u));
        tensix_instruction(TT_OP_SETADCXX(2u, x_datums - 1u, 0u));
    }
    set_base_pipelined(L1Base::Unpack1, x_tiled);
    set_base_pipelined(L1Base::Unpack0, w_l1);
    TTI_NOP; TTI_NOP; TTI_NOP;
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADC(2u, 0u, 1u, 0u);
    for (uint32_t lk = 0u; lk < full4; lk += 4u) {
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
        for (uint32_t j = 0u; j < 4u; ++j)
            TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    }
    if (rem != 0u) {
        tensix_instruction(TT_OP_STALLWAIT(1u, WAIT_UNPACK0));
        tensix_instruction(TT_OP_SETADCXX(1u, rem * 256u - 1u, 0u));
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        for (uint32_t j = 0u; j < rem; ++j)
            TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        tensix_instruction(TT_OP_STALLWAIT(1u, WAIT_UNPACK0));
        tensix_instruction(TT_OP_SETADCXX(1u, 1023u, 0u));
    }
}

static void run_moe_dn_trisc0(uint32_t x0_tiled, uint32_t w_ring, uint32_t packed_dims, uint32_t x1_tiled) {
    volatile TtMmSync &sync = *(volatile TtMmSync *)TT_MM_SYNC_ADDR;
    const uint32_t blocks = packed_dims >> 16;
    const uint32_t k_tiles = (packed_dims >> 8) & 0xFFu;
    const uint32_t n_tok = packed_dims & 0xFFu;
    const uint32_t nt0 = (n_tok > 64u) ? 64u : n_tok, nt1 = (n_tok > 64u) ? (n_tok - 64u) : 0u;
    const uint32_t xd0 = ((nt0 + 7u) >> 3) * 128u, xd1 = (nt1 > 0u) ? (((nt1 + 7u) >> 3) * 128u) : 0u;
    const bool diff_xd = (nt1 > 0u) && (xd1 != xd0);
    tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
    tensix_instruction(TT_OP_SETDMAREG(0u, 16u, 0u, 0u));
    tensix_instruction(TT_OP_SETDMAREG(0u, k_tiles, 0u, 1u));
    tensix_instruction(TT_OP_WRCFG(0u, 0u, 65u));
    for (uint32_t blk = 0u; blk < blocks; ++blk) {
        while (sync.w_ready.value <= blk) FENCE();
        const uint32_t w_l1 = w_ring + (blk & 7u) * 6144u;
        moe_unpack_dn_one(x0_tiled, w_l1, k_tiles, xd0, diff_xd);
        if (nt1 > 0u) moe_unpack_dn_one(x1_tiled, w_l1, k_tiles, xd1, diff_xd);
        wait_tensix(WAIT_UNPACK0);
        sync.w_free[0].value = blk + 1u;
        FENCE();
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
}

// Generic 3-TRISC BF16/TF32 Matmul (`Q@K^T`, `P@V`, `Idx_Q@Idx_K^T`, GDN WY!):
// arg0 = (n_halves<<24) | (phases<<22) | (n_out<<16) | (k_tiles<<8) | m_rows
// arg1 = (a_half_stride_kb<<20) | (o_half_stride_kb<<10) | b_stride_256
static void run_qsa_mm_trisc0(uint32_t a_addr, uint32_t b_addr, uint32_t arg0, uint32_t arg1) {
    const uint32_t n_halves = arg0 >> 24, n_out = (arg0 >> 16) & 0x3Fu, k_tiles = (arg0 >> 8) & 0xFFu;
    const uint32_t m_rows = arg0 & 0xFFu;
    const uint32_t a_hstride = (arg1 >> 20) << 10, b_stride = (arg1 & 0x3FFu) << 8;
    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 255u, 0u);
    tensix_instruction(TT_OP_SETADCXX(2u, m_rows * 16u - 1u, 0u));
    tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
    tensix_instruction(TT_OP_SETDMAREG(0u, 16u, 0u, 0u));
    tensix_instruction(TT_OP_SETDMAREG(0u, k_tiles, 0u, 1u));
    tensix_instruction(TT_OP_WRCFG(0u, 0u, 65u));
    for (uint32_t hf = 0u; hf < n_halves; ++hf) {
        const uint32_t a_hf = a_addr + hf * a_hstride;
        for (uint32_t n = 0u; n < n_out; ++n) {
            tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
            set_base_pipelined(L1Base::Unpack0, b_addr + n * b_stride);
            set_base_pipelined(L1Base::Unpack1, a_hf);
            TTI_NOP; TTI_NOP; TTI_NOP;
            TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
            TTI_SETADC(2u, 0u, 1u, 0u);
            for (uint32_t k = 0u; k < k_tiles; ++k) {
                TTI_UNPACR(0u, 1u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            }
        }
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
}

#elif TT_TRISC_INDEX == 1

[[gnu::noinline, gnu::optimize("Os")]] static void moe_math_setup_replay(uint32_t n_grp8) {
    TTI_SETC16(15u, 0x0800u);
    TTI_SETC16(31u, 0x0000u);
    TTI_SETC16(18u, 0x4010u);
    TTI_SETC16(34u, 0x0000u);
    TTI_SETC16(19u, 0x8080u);
    TTI_SETC16(35u, 0x8000u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    auto rec = [&](uint32_t slot, uint32_t dbase, uint32_t clear_v, uint32_t amod) {
        tensix_instruction(TT_OP_REPLAY(slot, n_grp8, 0u, 1u));
        for (uint32_t i = 0u; i + 1u < n_grp8; ++i)
            tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, dbase + i * 8u));
        tensix_instruction(TT_OP_MVMUL(clear_v, 0u, amod, dbase + (n_grp8 - 1u) * 8u));
    };
    rec(0u, 0u, 2u, 6u);
    rec(8u, 0u, 3u, 7u);
    rec(16u, 64u, 2u, 6u);
    rec(24u, 64u, 3u, 7u);
}

static void run_moe_gu_trisc1(uint32_t packed_tok) {
    const uint32_t n_tok = packed_tok & 0xFFFFu;
    const uint32_t nt0 = (n_tok > 64u) ? 64u : n_tok, nt1 = (n_tok > 64u) ? (n_tok - 64u) : 0u;
    const uint32_t g8_0 = (nt0 + 7u) >> 3, g8_1 = (nt1 > 0u) ? ((nt1 + 7u) >> 3) : 0u;
    const uint32_t n_h = (nt1 > 0u) ? 2u : 1u;
    moe_math_setup_replay(g8_0);
    const bool round_e4m3 = (packed_tok >> 16) != 0u;
    if (round_e4m3) {
        // LReg11 = 0x00080000 (+0.5 E4M3 ULP): unbiased round-to-nearest while L0..2, L4..6 permanently hold sigmoid LUT!
        tensix_instruction(TT_OP_SFPLOADI(0u, 8u, 0x0008u));
        tensix_instruction(TT_OP_SFPLOADI(0u, 10u, 0x0000u));
        TTI_SFPCONFIG(0u, 11u, 0u);
    }
    // Load 3-cycle hardware `SFPLUTFP32(3, 6)` minimax `sigmoid(2u)-0.5` LUT ONCE per expert into L0,1,2 & L4,5,6!
    auto load_lut_u32 = [](uint32_t r, uint32_t v) {
        tensix_instruction(TT_OP_SFPLOADI(r, 8u, v >> 16));
        tensix_instruction(TT_OP_SFPLOADI(r, 10u, v & 0xFFFFu));
    };
    load_lut_u32(0u, 0x34CB378Bu); load_lut_u32(1u, 0x2B893098u); load_lut_u32(2u, 0x7C0023EDu);
    load_lut_u32(4u, 0x2D937C00u); load_lut_u32(5u, 0x35DB33B6u); load_lut_u32(6u, 0x3800373Fu);

    auto run_40q = [&](uint32_t rep_m, uint32_t rep_e, uint32_t dbase, uint32_t g8) {
        if (g8 == g8_0) {
            for (uint32_t q = 0u; q < 40u; ++q) {
                tensix_instruction(TT_OP_REPLAY(rep_m, g8, 0u, 0u));
                tensix_instruction(TT_OP_REPLAY(rep_m, g8, 0u, 0u));
                tensix_instruction(TT_OP_REPLAY(rep_m, g8, 0u, 0u));
                tensix_instruction(TT_OP_REPLAY(rep_e, g8, 0u, 0u));
            }
        } else {
            const uint32_t d_last = dbase + (g8 - 1u) * 8u;
            for (uint32_t q = 0u; q < 40u; ++q) {
                for (uint32_t j = 0u; j < 3u; ++j) {
                    if (g8 > 1u) tensix_instruction(TT_OP_REPLAY(rep_m, g8 - 1u, 0u, 0u));
                    tensix_instruction(TT_OP_MVMUL(2u, 0u, 6u, d_last));
                }
                if (g8 > 1u) tensix_instruction(TT_OP_REPLAY(rep_m, g8 - 1u, 0u, 0u));
                tensix_instruction(TT_OP_MVMUL(3u, 0u, 7u, d_last));
            }
        }
    };

    uint32_t step = 0u;
    for (uint32_t s = 0u; s < 10u; ++s) {
        for (uint32_t h = 0u; h < n_h; ++h, ++step) {
            const uint32_t g8 = (h == 0u) ? g8_0 : g8_1;
            const uint32_t t16 = (g8 + 1u) >> 1, b4 = g8 << 1;
            const uint32_t half_d = step & 1u, d_off = half_d ? 256u : 0u;
            tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, TT_MM_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(TT_MM_SEM_EMPTY));
            if (step > 0u) TTI_STALLWAIT(STALL_MATH | STALL_CFG, WAIT_SFPU);
            tensix_instruction(TT_OP_SETC16(1u, d_off));
            for (uint32_t g = 0u; g < t16; ++g) {
                tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, g));
                tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, 4u + g));
            }
            run_40q(0u, 8u, 0u, g8);
            run_40q(16u, 24u, 64u, g8);
            TTI_STALLWAIT(STALL_MATH | STALL_SFPU | STALL_CFG, WAIT_FPU);
            TTI_SETC16(1u, 0u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            const uint32_t wt_r = (h == 0u) ? 128u : 192u;
            for (uint32_t b = 0u; b < b4; ++b) {
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, d_off));
                TTI_SFPMOV(0u, 3u, 7u, 0u); TTI_SFPMULI(0x3F00u, 3u, 0u); TTI_SFPLUTFP32(3u, 6u);
                TTI_SFPADDI(0x3F00u, 3u, 0u); TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, d_off + 64u)); TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, wt_r)); TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
                if (round_e4m3) { TTI_SFPNOP; TTI_SFPIADD(0u, 11u, 3u, 4u); }
                tensix_instruction(TT_OP_SFPSTORE(3u, 3u, 0u, d_off));
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, d_off + 2u));
                TTI_SFPMOV(0u, 3u, 7u, 0u); TTI_SFPMULI(0x3F00u, 3u, 0u); TTI_SFPLUTFP32(3u, 6u);
                TTI_SFPADDI(0x3F00u, 3u, 0u); TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, d_off + 66u)); TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, wt_r + 2u)); TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
                if (round_e4m3) { TTI_SFPNOP; TTI_SFPIADD(0u, 11u, 3u, 4u); }
                tensix_instruction(TT_OP_SFPSTORE(3u, 3u, 0u, d_off + 2u));
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            tensix_instruction(TT_OP_STALLWAIT(STALL_SYNC, WAIT_SFPU));
            tensix_instruction(TT_OP_SEMPOST(TT_MM_SEM_FILLED));
        }
    }
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

static void run_moe_dn_trisc1(uint32_t packed_dims) {
    const uint32_t blocks = packed_dims >> 16, k_tiles = (packed_dims >> 8) & 0xFFu, n_tok = packed_dims & 0xFFu;
    const uint32_t nt0 = (n_tok > 64u) ? 64u : n_tok, nt1 = (n_tok > 64u) ? (n_tok - 64u) : 0u;
    const uint32_t g8_0 = (nt0 + 7u) >> 3, g8_1 = (nt1 > 0u) ? ((nt1 + 7u) >> 3) : 0u;
    const uint32_t n_h = (nt1 > 0u) ? 2u : 1u, full4 = k_tiles >> 2, rem = k_tiles & 3u;
    moe_math_setup_replay(g8_0);
    uint32_t step = 0u;
    for (uint32_t blk = 0u; blk < blocks; ++blk) {
        for (uint32_t h = 0u; h < n_h; ++h) {
            const uint32_t g8 = (h == 0u) ? g8_0 : g8_1, t16 = (g8 + 1u) >> 1;
            const uint32_t half = step & 1u, dbase = half ? 64u : 0u;
            const uint32_t rep_mid = half ? 16u : 0u, rep_end = half ? 24u : 8u;
            tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, TT_MM_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(TT_MM_SEM_EMPTY));
            for (uint32_t g = 0u; g < t16; ++g)
                tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, half * 4u + g));
            if (g8 == g8_0) {
                for (uint32_t q = 0u; q < full4; ++q) {
                    tensix_instruction(TT_OP_REPLAY(rep_mid, g8, 0u, 0u));
                    tensix_instruction(TT_OP_REPLAY(rep_mid, g8, 0u, 0u));
                    tensix_instruction(TT_OP_REPLAY(rep_mid, g8, 0u, 0u));
                    tensix_instruction(TT_OP_REPLAY(rep_end, g8, 0u, 0u));
                }
                for (uint32_t j = 0u; j < rem; ++j)
                    tensix_instruction(TT_OP_REPLAY((j + 1u < rem) ? rep_mid : rep_end, g8, 0u, 0u));
            } else {
                const uint32_t d_last = dbase + (g8 - 1u) * 8u;
                for (uint32_t q = 0u; q < full4; ++q) {
                    for (uint32_t j = 0u; j < 3u; ++j) {
                        if (g8 > 1u) tensix_instruction(TT_OP_REPLAY(rep_mid, g8 - 1u, 0u, 0u));
                        tensix_instruction(TT_OP_MVMUL(2u, 0u, 6u, d_last));
                    }
                    if (g8 > 1u) tensix_instruction(TT_OP_REPLAY(rep_mid, g8 - 1u, 0u, 0u));
                    tensix_instruction(TT_OP_MVMUL(3u, 0u, 7u, d_last));
                }
                for (uint32_t j = 0u; j < rem; ++j) {
                    if (g8 > 1u) tensix_instruction(TT_OP_REPLAY(rep_mid, g8 - 1u, 0u, 0u));
                    const bool is_e = (j + 1u == rem);
                    tensix_instruction(TT_OP_MVMUL(is_e ? 3u : 2u, 0u, is_e ? 7u : 6u, d_last));
                }
            }
            math_post(TT_MM_SEM_FILLED);
            ++step;
        }
    }
    wait_tensix(WAIT_FPU);
}

static void run_qsa_mm_trisc1(uint32_t arg0) {
    const uint32_t n_halves = arg0 >> 24, phases = (arg0 >> 22) & 3u, n_out = (arg0 >> 16) & 0x3Fu;
    const uint32_t k_tiles = (arg0 >> 8) & 0xFFu, m_rows = arg0 & 0xFFu;
    const uint32_t g8 = m_rows >> 3, t16 = (m_rows + 15u) >> 4, total = n_halves * n_out;
    TTI_SETC16(15u, 0x0800u);
    TTI_SETC16(31u, 0x0000u);
    TTI_SETC16(16u, 0x8080u);
    TTI_SETC16(32u, 0x2000u);
    TTI_SETC16(19u, 0x8080u);
    TTI_SETC16(35u, 0x8000u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    auto rec = [&](uint32_t slot, uint32_t dbase, uint32_t clear_v, uint32_t amod) {
        tensix_instruction(TT_OP_REPLAY(slot, g8, 0u, 1u));
        for (uint32_t i = 0u; i + 1u < g8; ++i)
            tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, dbase + i * 8u));
        tensix_instruction(TT_OP_MVMUL(clear_v, 0u, amod, dbase + (g8 - 1u) * 8u));
    };
    if (phases > 1u) {
        rec(0u, 0u, 0u, 4u);
        rec(16u, 64u, 0u, 4u);
    }
    rec(8u, 0u, 3u, 7u);
    rec(24u, 64u, 3u, 7u);
    for (uint32_t step = 0u; step < total; ++step) {
        const uint32_t half = step & 1u, rep_mid = half ? 16u : 0u, rep_end = half ? 24u : 8u;
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, TT_MM_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(TT_MM_SEM_EMPTY));
        for (uint32_t g = 0u; g < t16; ++g)
            tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, half * 4u + g));
        for (uint32_t k = 0u; k < k_tiles; ++k) {
            if (phases >= 2u) tensix_instruction(TT_OP_REPLAY(rep_mid, g8, 0u, 0u));
            if (phases >= 3u) tensix_instruction(TT_OP_REPLAY(rep_mid, g8, 0u, 0u));
            tensix_instruction(TT_OP_REPLAY(rep_end, g8, 0u, 0u));
        }
        math_post(TT_MM_SEM_FILLED);
    }
    wait_tensix(WAIT_FPU);
}

#elif TT_TRISC_INDEX == 2

static void run_moe_pack_trisc2(uint32_t out0_base, uint32_t blocks, uint32_t packed_tok, bool is_dn) {
    const uint32_t n_tok = packed_tok & 0xFFFFu;
    const bool out_fp8 = (!is_dn) && ((packed_tok >> 16) != 0u);
    const uint32_t nt0 = (n_tok > 64u) ? 64u : n_tok, nt1 = (n_tok > 64u) ? (n_tok - 64u) : 0u;
    const uint32_t g8_0 = (nt0 + 7u) >> 3, g8_1 = nt1 ? ((nt1 + 7u) >> 3) : 0u;
    const uint32_t b4_0 = is_dn ? ((nt0 + 3u) >> 2) : (g8_0 << 1);
    const uint32_t b4_1 = is_dn ? (nt1 ? ((nt1 + 3u) >> 2) : 0u) : (g8_1 << 1);
    const uint32_t row_b = out_fp8 ? 128u : 256u; // 8 rows x 16 B (FP8) or 8 rows x 32 B (BF16)
    const uint32_t st_0 = g8_0 * row_b, st_1 = g8_1 * row_b;
    const uint32_t out1_base = out0_base + blocks * st_0;
    const uint32_t n_h = (nt1 > 0u) ? 2u : 1u;
    TTI_SETC16(37u, 0u);
    TTI_SETC16(38u, 0x0004u);
    TTI_SETC16(39u, 0x0820u);
    TTI_SETADCXX(4u, 15u, 0u);
    uint32_t step = 0u;
    for (uint32_t blk = 0u; blk < blocks; ++blk) {
        for (uint32_t h = 0u; h < n_h; ++h) {
            const uint32_t dst_row = is_dn ? ((step & 1u) ? 64u : 0u) : ((step & 1u) ? 256u : 0u);
            const uint32_t addr = (h == 0u) ? (out0_base + blk * st_0) : (out1_base + blk * st_1);
            const uint32_t nb4 = (h == 0u) ? b4_0 : b4_1;
            pack_take(TT_MM_SEM_FILLED);
            TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
            set_base_pipelined(L1Base::Pack, addr);
            TTI_NOP; TTI_NOP; TTI_NOP;
            tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row));
            for (uint32_t b = 0u; b + 1u < nb4; ++b)
                TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
            pack_post(TT_MM_SEM_EMPTY);
            ++step;
        }
    }
    wait_tensix(WAIT_PACK);
}

static void run_qsa_mm_trisc2(uint32_t out_addr, uint32_t arg0, uint32_t arg1) {
    const uint32_t n_halves = arg0 >> 24, n_out = (arg0 >> 16) & 0x3Fu, m_rows = arg0 & 0xFFu;
    const uint32_t o_hstride = ((arg1 >> 10) & 0x3FFu) << 10, o_stride = m_rows * 64u, nb4 = m_rows >> 2;
    TTI_SETC16(37u, 0u);
    TTI_SETC16(38u, 0x0004u);
    TTI_SETC16(39u, 0x0820u);
    TTI_SETADCXX(4u, 15u, 0u);
    uint32_t step = 0u;
    for (uint32_t hf = 0u; hf < n_halves; ++hf) {
        const uint32_t o_hf = out_addr + hf * o_hstride;
        for (uint32_t n = 0u; n < n_out; ++n) {
            const uint32_t half = step & 1u;
            pack_take(TT_MM_SEM_FILLED);
            TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
            set_base_pipelined(L1Base::Pack, o_hf + n * o_stride);
            TTI_NOP; TTI_NOP; TTI_NOP;
            tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, half * 64u));
            for (uint32_t b = 0u; b + 1u < nb4; ++b)
                TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
            pack_post(TT_MM_SEM_EMPTY);
            ++step;
        }
    }
    wait_tensix(WAIT_PACK);
}

#endif
#include "trisc_qsa.h"
#endif // TT_MM_Q27_LAYOUT
