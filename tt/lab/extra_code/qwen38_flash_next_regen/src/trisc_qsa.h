// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Co-Resident 3-TRISC QSA Flash Softmax (`TT_MM_TRISC_QSA_SM`) & Online Acc Update (`TT_MM_TRISC_QSA_ACC`):
// - Zero scalar `q38_expf()`, zero scalar `mx_l1`/`al_l1` broadcast, 1-cycle TRISC1 SFPU + TTI_REPLAY!
// - Strictly hardware-semaphore synchronized (`SEM_EMPTY`, `SEM_FILLED`, `SEM_RELOAD`, `SEM_LOADED`)!
#pragma once

#ifdef TT_MM_Q27_LAYOUT

#if TT_TRISC_INDEX == 0

static inline void qsa_unpack_f32_trisc0(uint32_t l1_addr, uint32_t blocks, uint32_t dst_row) {
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
    set_base_pipelined(L1Base::Unpack0, l1_addr);
    TTI_NOP; TTI_NOP; TTI_NOP;
    tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, blocks * 64u - 1u));
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
    tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, dst_row * 4u));
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
}

static inline void qsa_unpack_f32_init_trisc0() {
    TTI_SETC16(5u, 0u);
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
}

[[gnu::noinline, gnu::optimize("Os")]] static void qsa_u0_cfg_f32_trisc0() {
    const uint32_t f32 = uint32_t(DataFormat::FP32);
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
    unpack_cfg(64u, (64u << 16) | 0x10u | f32);
    unpack_cfg(65u, (12u << 16) | 1u);
    unpack_cfg(72u, f32 | (1u << 11));
    unpack_cfg(73u, 0x11u);
    unpack_cfg(86u, (64u << 16) | 64u);
    TTI_NOP; TTI_NOP; TTI_NOP;
    qsa_unpack_f32_init_trisc0();
}

[[gnu::noinline, gnu::optimize("Os")]] static void qsa_u0_cfg_bf16_trisc0(uint32_t k_tiles) {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
    unpack_cfg(64u, (16u << 16) | 0x10u | bf16);
    unpack_cfg(65u, (k_tiles << 16) | 16u);
    unpack_cfg(72u, bf16);
    unpack_cfg(73u, 0x03u);
    unpack_cfg(86u, (16u << 16) | 16u);
    TTI_NOP; TTI_NOP; TTI_NOP;
    TTI_SETC16(5u, 4u);
    TTI_SETADCXX(1u, 255u, 0u);
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 11u); // Preserve Ch1.X = 255 set by SETADCXX!
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
}

// FUSED 3-TRISC `acc = acc * alpha + P @ V` (`TT_MM_TRISC_QSA_ACC`): ZERO `do_f32` L1 round-trip!
// arg0 = (is_qb4 << 24) | (n_hf << 16) | (n_kc << 8) | phases
[[gnu::noinline, gnu::optimize("Os")]] static void run_qsa_acc_trisc0(uint32_t p_bf16, uint32_t vt_l1, uint32_t acc_l1, uint32_t al_l1, uint32_t arg0) {
    const uint32_t is_qb4 = (arg0 >> 24) & 1u, n_hf = (arg0 >> 16) & 0xFFu, n_kc = (arg0 >> 8) & 0xFFu;
    const uint32_t total = n_hf * 16u, q_blks = is_qb4 ? 6u : 12u, dt_st = q_blks * 256u;
    TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
    tensix_instruction(TT_OP_SETADCXX(2u, (is_qb4 ? 24u : 48u) * 16u - 1u, 0u));
    qsa_u0_cfg_f32_trisc0();
    qsa_unpack_f32_trisc0(al_l1, q_blks, 128u);                           // hf=0 alpha -> Dst[128..]
    if (n_hf > 1u) qsa_unpack_f32_trisc0(al_l1 + 3072u, 12u, 192u);       // hf=1 alpha -> Dst[192..239]
    for (uint32_t step = 0u; step < total; ++step) {
        const uint32_t hf = step >> 4, dt = step & 15u, d_base = (step & 1u) ? 64u : 0u;
        unpack_take(TT_MM_SEM_EMPTY);
        if (step > 0u) {
            qsa_u0_cfg_f32_trisc0();       // Hide Unpack0 cfg switch behind TRISC1's prior FPU MVMUL (matches trisc_mm.cpp:162)!
            unpack_take(TT_MM_SEM_RELOAD); // Wait TRISC1 FPU idle before Unpack0-to-Dst!
        }
        qsa_unpack_f32_trisc0(acc_l1 + hf * 49152u + dt * dt_st, q_blks, d_base);
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        TTI_SEMPOST(TT_MM_SEM_LOADED);
        qsa_u0_cfg_bf16_trisc0(n_kc);
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK1);
        set_base_pipelined(L1Base::Unpack0, vt_l1 + dt * 4096u);
        set_base_pipelined(L1Base::Unpack1, p_bf16 + hf * 12288u);
        TTI_NOP; TTI_NOP; TTI_NOP;
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADC(2u, 0u, 1u, 0u);
        for (uint32_t k = 0u; k < n_kc; ++k) {
            TTI_UNPACR(0u, 1u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
}

// 3-TRISC zero-scalar 1-half (qb4/qb8) or 2-half (qb16) Flash Softmax Unpack0 stream!
[[gnu::noinline, gnu::optimize("Os")]] static void run_qsa_sm_trisc0(uint32_t s_f32, uint32_t msk_l1, uint32_t m_l1, uint32_t arg0) {
    const uint32_t n_kc = arg0 & 0xFFu, all_unmasked = (arg0 >> 8) & 1u;
    const uint32_t is_qb8 = (arg0 >> 9) & 1u, is_qb4 = (arg0 >> 10) & 1u;
    const uint32_t n_hf = (is_qb8 || is_qb4) ? 1u : 2u, q_blks = is_qb4 ? 6u : 12u;
    const uint32_t tot_blk = n_kc * q_blks, msk_b_per_kc = is_qb4 ? 1u : (is_qb8 ? 2u : 4u);
    qsa_u0_cfg_f32_trisc0();
    for (uint32_t hf = 0u; hf < n_hf; ++hf) {
        if (hf == 1u) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_SYNC, TT_MM_SEM_HALF_FREE, 1u));
            tensix_instruction(TT_OP_SEMGET(TT_MM_SEM_HALF_FREE));
        }
        const uint32_t s_hf = s_f32 + hf * 24576u;
        for (uint32_t b0 = 0u; b0 < tot_blk; b0 += 16u) {
            const uint32_t nb = (tot_blk - b0 < 16u) ? (tot_blk - b0) : 16u;
            qsa_unpack_f32_trisc0(s_hf + b0 * 256u, nb, b0 * 4u);
        }
        if (!all_unmasked) {
            const uint32_t m_tot = n_kc * msk_b_per_kc;
            for (uint32_t b0 = 0u; b0 < m_tot; b0 += 16u) {
                const uint32_t nb = (m_tot - b0 < 16u) ? (m_tot - b0) : 16u;
                qsa_unpack_f32_trisc0(msk_l1 + b0 * 256u, nb, 384u + b0 * 4u);
            }
        }
        tensix_instruction(TT_OP_STALLWAIT(STALL_SYNC, WAIT_UNPACK0));
        tensix_instruction(TT_OP_SEMPOST(TT_MM_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_SYNC, TT_MM_SEM_HALF_FREE, 1u));
        tensix_instruction(TT_OP_SEMGET(TT_MM_SEM_HALF_FREE));
        qsa_unpack_f32_trisc0(m_l1 + hf * 3072u, q_blks, 432u);
        tensix_instruction(TT_OP_STALLWAIT(STALL_SYNC, WAIT_UNPACK0));
        tensix_instruction(TT_OP_SEMPOST(TT_MM_SEM_FILLED));
    }
    wait_tensix(WAIT_UNPACK0);
}

#elif TT_TRISC_INDEX == 1

static inline void trisc_qsa_max_l0_l1() {
    // Blackhole 1-cycle VEC_MINMAX (`L_src_c = max(L0, L1), L_dest = min(L0, L1)`) + 1-cycle SFPU latency NOP!
    TTI_SFPSWAP(0u, 0u, 1u, 1u);
    TTI_SFPNOP;
}

[[gnu::noinline]] static void trisc_qsa_hmax8() {
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    trisc_qsa_max_l0_l1();
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    trisc_qsa_max_l0_l1();
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    trisc_qsa_max_l0_l1();
}

[[gnu::noinline]] static void trisc_qsa_hsum8() {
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

static inline void trisc_rec_op(uint32_t op) { PHYS_WR32(TENSIX_INST_BASE, op); }

// FUSED `acc = acc * alpha + P @ V` on TRISC1: scales preloaded `acc` in-Dst, then accumulates `P @ V` with NO ZEROACC!
static void run_qsa_acc_trisc1(uint32_t arg0) {
    const uint32_t is_qb4 = (arg0 >> 24) & 1u, n_hf = (arg0 >> 16) & 0xFFu;
    const uint32_t n_kc = (arg0 >> 8) & 0xFFu, phases = arg0 & 0xFFu;
    const uint32_t total = n_hf * 16u, g8 = is_qb4 ? 3u : 6u, q_blks = is_qb4 ? 6u : 12u;
    TTI_SETC16(15u, 0x0800u); TTI_SETC16(31u, 0x0000u);
    TTI_SETC16(16u, 0x8080u); TTI_SETC16(32u, 0x2000u);
    TTI_SETC16(19u, 0x8080u); TTI_SETC16(35u, 0x8000u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    auto rec = [&](uint32_t slot, uint32_t dbase, uint32_t clear_v, uint32_t amod) {
        trisc_rec_op(TT_OP_REPLAY(slot, g8, 0u, 1u));
        for (uint32_t i = 0u; i + 1u < g8; ++i) trisc_rec_op(TT_OP_MVMUL(0u, 0u, 3u, dbase + i * 8u));
        trisc_rec_op(TT_OP_MVMUL(clear_v, 0u, amod, dbase + (g8 - 1u) * 8u));
    };
    if (phases > 1u) { rec(0u, 0u, 0u, 4u); rec(16u, 64u, 0u, 4u); }
    rec(8u, 0u, 3u, 7u);
    rec(24u, 64u, 3u, 7u);
    for (uint32_t step = 0u; step < total; ++step) {
        const uint32_t hf = step >> 4, half = step & 1u;
        const uint32_t d_base = half ? 64u : 0u, al_base = hf ? 192u : 128u;
        const uint32_t rep_mid = half ? 16u : 0u, rep_end = half ? 24u : 8u;
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_MATH | STALL_SYNC, TT_MM_SEM_LOADED, 1u));
        tensix_instruction(TT_OP_SEMGET(TT_MM_SEM_LOADED));
        if (step > 0u) TTI_STALLWAIT(STALL_MATH | STALL_SFPU, WAIT_FPU);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        for (uint32_t b = 0u; b < q_blks; ++b) {
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d_base));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, al_base));
            TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d_base));
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d_base + 2u));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, al_base + 2u));
            TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d_base + 2u));
            TTI_INCRWC(0u, 4u, 0u, 0u);
        }
        TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t k = 0u; k < n_kc; ++k) {
            if (phases >= 2u) tensix_instruction(TT_OP_REPLAY(rep_mid, g8, 0u, 0u));
            tensix_instruction(TT_OP_REPLAY(rep_end, g8, 0u, 0u));
        }
        math_post(TT_MM_SEM_FILLED);
        if (step + 1u < total) TTI_SEMPOST(TT_MM_SEM_RELOAD); // FPU idle -> release next step's Unpack0-to-Dst!
    }
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

static void run_qsa_sm_trisc1(uint32_t arg0) {
    const uint32_t n_kc = arg0 & 0xFFu, all_unmasked = (arg0 >> 8) & 1u;
    const uint32_t is_qb8 = (arg0 >> 9) & 1u, is_qb4 = (arg0 >> 10) & 1u;
    const uint32_t n_hf = (is_qb8 || is_qb4) ? 1u : 2u, q_blks = is_qb4 ? 6u : 12u, kc_st = q_blks * 4u;
    // Exact 17-insn cubic `exp(L0) -> L2` via `L11=log2(e)` (rel err < 4e-4 << BF16, zero Q quantization loss!).
    tensix_instruction(TT_OP_SFPLOADI(0u, 8u, 0x3FB8u));
    tensix_instruction(TT_OP_SFPLOADI(0u, 10u, 0xAA3Bu));
    TTI_SFPCONFIG(0u, 11u, 0u); // L11 = log2(e) = 1.44269504f
    tensix_instruction(TT_OP_SFPLOADI(0u, 8u, 0x4B40u));
    tensix_instruction(TT_OP_SFPLOADI(0u, 10u, 0x0000u));
    TTI_SFPCONFIG(0u, 12u, 0u); // L12 = 12582912.0f (round-to-nearest magic)
    tensix_instruction(TT_OP_SFPLOADI(0u, 8u, 0x3E75u));
    tensix_instruction(TT_OP_SFPLOADI(0u, 10u, 0xFE00u));
    TTI_SFPCONFIG(0u, 13u, 0u); // L13 = c2 = 0.240226f
    tensix_instruction(TT_OP_SFPLOADI(0u, 8u, 0x3F31u));
    tensix_instruction(TT_OP_SFPLOADI(0u, 10u, 0x7218u));
    TTI_SFPCONFIG(0u, 14u, 0u); // L14 = ln(2) = 0.693147f

    trisc_rec_op(TT_OP_REPLAY(0u, 17u, 0u, 1u));
    trisc_rec_op(TT_OP_SFPMOV(0u, 0u, 1u, 0u));
    trisc_rec_op(TT_OP_SFPADDI(0x42AEu, 1u, 0u));     // +87.0f base-e clamp!
    trisc_rec_op(TT_OP_SFPMOV(0u, 9u, 2u, 2u));
    trisc_rec_op(TT_OP_SFPENCC(3u, 0u, 0u, 10u));
    trisc_rec_op(TT_OP_SFPIADD(4095u, 1u, 1u, 9u));
    trisc_rec_op(TT_OP_SFPMUL(0u, 11u, 9u, 0u, 0u));  // L0 = y = x * log2(e)
    trisc_rec_op(TT_OP_SFPADD(10u, 0u, 12u, 1u, 0u)); // L1 = y + magic (int n in low bits)
    trisc_rec_op(TT_OP_SFPADD(10u, 1u, 12u, 3u, 2u)); // L3 = fn
    trisc_rec_op(TT_OP_SFPADD(10u, 0u, 3u, 0u, 2u));  // L0 = f = y - fn in [-0.5, 0.5]
    trisc_rec_op(TT_OP_SFPLOADI(4u, 0u, 0x3D64u));    // L4 = c3 = 0.055664f
    trisc_rec_op(TT_OP_SFPMAD(4u, 0u, 13u, 4u, 0u));  // L4 = c3*f + c2
    trisc_rec_op(TT_OP_SFPMAD(4u, 0u, 14u, 4u, 0u));  // L4 = (c3*f + c2)*f + ln(2)
    trisc_rec_op(TT_OP_SFPMAD(4u, 0u, 10u, 0u, 0u));  // L0 = ((c3*f + c2)*f + ln2)*f + 1.0
    trisc_rec_op(TT_OP_SFPIADD(127u, 1u, 1u, 5u));
    trisc_rec_op(TT_OP_SFPSETEXP(0u, 9u, 1u, 0u));
    trisc_rec_op(TT_OP_SFPMUL(1u, 0u, 9u, 2u, 0u));   // L2 = exp(x)!
    trisc_rec_op(TT_OP_SFPENCC(0u, 0u, 0u, 10u));

    if (!all_unmasked) {
        if (is_qb4) {
            trisc_rec_op(TT_OP_REPLAY(20u, 12u, 0u, 1u));
            for (uint32_t qh = 0u; qh < 4u; ++qh) {
                trisc_rec_op(TT_OP_SFPLOAD(0u, 3u, 0u, qh * 4u));
                trisc_rec_op(TT_OP_SFPADD(10u, 0u, 1u, 0u, 0u));
                trisc_rec_op(TT_OP_SFPSTORE(0u, 3u, 0u, qh * 4u));
            }
        } else {
            trisc_rec_op(TT_OP_REPLAY(23u, 9u, 0u, 1u));
            for (uint32_t ql = 0u; ql < 3u; ++ql) {
                trisc_rec_op(TT_OP_SFPLOAD(0u, 3u, 0u, ql * 16u));
                trisc_rec_op(TT_OP_SFPADD(10u, 0u, 1u, 0u, 0u));
                trisc_rec_op(TT_OP_SFPSTORE(0u, 3u, 0u, ql * 16u));
            }
        }
    }

    for (uint32_t hf = 0u; hf < n_hf; ++hf) {
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, TT_MM_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(TT_MM_SEM_FILLED));
        if (!all_unmasked) {
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            for (uint32_t kc = 0u; kc < n_kc; ++kc) {
                if (is_qb4) {
                    const uint32_t m_rel = 384u - kc * 20u;
                    for (uint32_t eo = 0u; eo < 2u; ++eo) {
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, m_rel));
                        TTI_REPLAY(20u, 12u, 0u, 0u);
                        TTI_SFPLOAD(0u, 3u, 0u, 16u); TTI_SFPADD(10u, 0u, 1u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 16u);
                        TTI_SFPLOAD(0u, 3u, 0u, 20u); TTI_SFPADD(10u, 0u, 1u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 20u);
                        if (eo == 0u) TTI_INCRWC(0u, 2u, 0u, 0u);
                    }
                    TTI_INCRWC(0u, 6u, 0u, 0u); TTI_INCRWC(0u, 8u, 0u, 0u); TTI_INCRWC(0u, 8u, 0u, 0u);
                } else if (is_qb8) {
                    const uint32_t m_a = 384u - kc * 40u, m_b = 376u - kc * 40u;
                    for (uint32_t b = 0u; b < 2u; ++b) {
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, m_a)); TTI_REPLAY(23u, 9u, 0u, 0u); TTI_INCRWC(0u, 2u, 0u, 0u);
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, m_a)); TTI_REPLAY(23u, 9u, 0u, 0u); TTI_INCRWC(0u, 2u, 0u, 0u);
                    }
                    for (uint32_t b = 0u; b < 2u; ++b) {
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, m_b)); TTI_REPLAY(23u, 9u, 0u, 0u); TTI_INCRWC(0u, 2u, 0u, 0u);
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, m_b)); TTI_REPLAY(23u, 9u, 0u, 0u); TTI_INCRWC(0u, 2u, 0u, 0u);
                    }
                    TTI_INCRWC(0u, 8u, 0u, 0u); TTI_INCRWC(0u, 8u, 0u, 0u);
                    TTI_INCRWC(0u, 8u, 0u, 0u); TTI_INCRWC(0u, 8u, 0u, 0u);
                } else {
                    const uint32_t m_rel = 384u - kc * 32u;
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, m_rel)); TTI_REPLAY(23u, 9u, 0u, 0u); TTI_INCRWC(0u, 2u, 0u, 0u);
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, m_rel)); TTI_REPLAY(23u, 9u, 0u, 0u); TTI_INCRWC(0u, 2u, 0u, 0u);
                    }
                    TTI_INCRWC(0u, 8u, 0u, 0u); TTI_INCRWC(0u, 8u, 0u, 0u);
                    TTI_INCRWC(0u, 8u, 0u, 0u); TTI_INCRWC(0u, 8u, 0u, 0u);
                }
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        tensix_instruction(TT_OP_STALLWAIT(STALL_SYNC, WAIT_SFPU));
        tensix_instruction(TT_OP_SEMPOST(TT_MM_SEM_HALF_FREE));

        // 2. Row-wise max across `n_kc` via 1-cycle TTI_INCRWC + 1-cycle SFPSWAP -> Dst[384..]!
        for (uint32_t q = 0u; q < q_blks; ++q) {
            TTI_SFPLOAD(0u, 3u, 0u, 0u);
            TTI_SFPLOAD(1u, 3u, 0u, 2u);
            trisc_qsa_max_l0_l1();
            for (uint32_t kc = 1u; kc < n_kc; ++kc) {
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, kc * kc_st));
                trisc_qsa_max_l0_l1();
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, kc * kc_st + 2u));
                trisc_qsa_max_l0_l1();
            }
            trisc_qsa_hmax8();
            TTI_SFPSTORE(0u, 3u, 0u, 384u);
            TTI_INCRWC(0u, 4u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);

        // 3. Vector online `m_new` (Dst[432..]) & `alpha = exp2(m_cur - m_new)` (Dst[384..]) via TTI_INCRWC!
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, TT_MM_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(TT_MM_SEM_FILLED));
        TTI_SFPLOADI(6u, 0u, 0x6E80u);
        for (uint32_t q = 0u; q < q_blks; ++q) {
            TTI_SFPLOAD(0u, 3u, 0u, 384u); // rm
            TTI_SFPLOAD(1u, 3u, 0u, 432u); // mc
            TTI_SFPMOV(0u, 1u, 7u, 0u);    // L7 = mc
            trisc_qsa_max_l0_l1();         // L0 = mn
            TTI_SFPSTORE(0u, 3u, 0u, 432u);
            TTI_SFPSTORE(0u, 3u, 0u, 434u);
            TTI_SFPADD(10u, 7u, 0u, 0u, 2u);
            TTI_REPLAY(0u, 17u, 0u, 0u);
            TTI_SFPLOAD(1u, 3u, 0u, 432u);
            TTI_SFPADD(10u, 1u, 6u, 1u, 0u);
            TTI_SFPMOV(0u, 2u, 0u, 0u);
            TTI_SFPENCC(3u, 0u, 0u, 10u);
            TTI_SFPSETCC(0u, 1u, 0u, 0u);
            TTI_SFPMOV(0u, 9u, 0u, 0u);
            TTI_SFPENCC(0u, 0u, 0u, 10u);
            TTI_SFPSTORE(0u, 3u, 0u, 384u);
            TTI_SFPSTORE(0u, 3u, 0u, 386u);
            TTI_INCRWC(0u, 4u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        tensix_instruction(TT_OP_STALLWAIT(STALL_SYNC, WAIT_SFPU));
        tensix_instruction(TT_OP_SEMPOST(TT_MM_SEM_RELOAD));
        // Overlap `TRISC2` packing read-only `m_l1` (Dst[432..]) with `TRISC1` exp2!
        // `TRISC2` packs `al_l1` (Dst[384..]) first & posts `SEM_LOADED` so `TRISC1` writes `red` into Dst[384..]!
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, TT_MM_SEM_LOADED, 1u));
        tensix_instruction(TT_OP_SEMGET(TT_MM_SEM_LOADED));

        // 4. Register-resident `L6 = mb`, `L7 = sum(P)` via 1-cycle `op_ld += kc_st` + 14-insn base-2 exp2!
        for (uint32_t q = 0u; q < q_blks; ++q) {
            TTI_SFPLOAD(6u, 3u, 0u, 432u);
            TTI_SFPLOADI(1u, 0u, 0x6E80u);
            TTI_SFPADD(10u, 6u, 1u, 1u, 0u);
            TTI_SFPENCC(3u, 0u, 0u, 10u);
            TTI_SFPSETCC(0u, 1u, 0u, 0u);
            TTI_SFPMOV(0u, 9u, 6u, 0u);
            TTI_SFPENCC(0u, 0u, 0u, 10u);
            for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                TTI_SFPMOV(0u, 9u, 7u, 0u);
                uint32_t op_ld = TT_OP_SFPLOAD(0u, 3u, 0u, eo);
                uint32_t op_st = TT_OP_SFPSTORE(2u, 3u, 0u, eo);
                for (uint32_t kc = 0u; kc < n_kc; ++kc) {
                    PHYS_WR32(TENSIX_INST_BASE, op_ld);
                    TTI_SFPADD(10u, 0u, 6u, 0u, 2u);
                    TTI_REPLAY(0u, 17u, 0u, 0u);
                    PHYS_WR32(TENSIX_INST_BASE, op_st);
                    TTI_SFPADD(10u, 7u, 2u, 7u, 0u);
                    op_ld += kc_st;
                    op_st += kc_st;
                }
                tensix_instruction(TT_OP_SFPSTORE(7u, 3u, 0u, 384u + eo));
            }
            TTI_SFPLOAD(0u, 3u, 0u, 384u);
            TTI_SFPLOAD(1u, 3u, 0u, 386u);
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            trisc_qsa_hsum8();
            TTI_SFPSTORE(0u, 3u, 0u, 384u);
            TTI_INCRWC(0u, 4u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        tensix_instruction(TT_OP_STALLWAIT(STALL_SYNC, WAIT_SFPU));
        tensix_instruction(TT_OP_SEMPOST(TT_MM_SEM_RELOAD));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, TT_MM_SEM_LOADED, 1u));
        tensix_instruction(TT_OP_SEMGET(TT_MM_SEM_LOADED));
        if (hf + 1u < n_hf) tensix_instruction(TT_OP_SEMPOST(TT_MM_SEM_HALF_FREE));
    }
    wait_tensix(WAIT_SFPU);
}

// Fused 3-TRISC QSA Sparse Indexer (`TT_MM_TRISC_QSA_IDX`): stacks ALL `n_my <= 3` qb4s (`m_rows = 16/32/48`)
// into ONE `idx_k` unpack (3x fewer Unpack0 & semaphores!) + in-Dst `ReLU + SFPTRANSP + 4-head sum`!
[[gnu::noinline, gnu::optimize("O2")]] static void run_qsa_idx_trisc1(uint32_t arg0, uint32_t do_rec) {
    const uint32_t cnt = (arg0 >> 16) & 0x3Fu, m_rows = arg0 & 0xFFu;
    const uint32_t n_my = m_rows >> 4, g8 = m_rows >> 3;
    if (do_rec) {
        TTI_SETC16(15u, 0x0800u); TTI_SETC16(31u, 0x0000u);
        TTI_SETC16(16u, 0x8080u); TTI_SETC16(32u, 0x2000u);
        TTI_SETC16(19u, 0x8080u); TTI_SETC16(35u, 0x8000u);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        trisc_rec_op(TT_OP_REPLAY(0u, g8, 0u, 1u));
        for (uint32_t i = 0u; i + 1u < g8; ++i) trisc_rec_op(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
        trisc_rec_op(TT_OP_MVMUL(3u, 0u, 7u, (g8 - 1u) * 8u));
        trisc_rec_op(TT_OP_REPLAY(6u, g8, 0u, 1u));
        for (uint32_t i = 0u; i + 1u < g8; ++i) trisc_rec_op(TT_OP_MVMUL(0u, 0u, 3u, 64u + i * 8u));
        trisc_rec_op(TT_OP_MVMUL(3u, 0u, 7u, 64u + (g8 - 1u) * 8u));
        auto rec_relu = [](uint32_t r) {
            trisc_rec_op(TT_OP_SFPENCC(3u, 0u, 0u, 10u));
            trisc_rec_op(TT_OP_SFPSETCC(0u, r, 0u, 0u));
            trisc_rec_op(TT_OP_SFPMOV(0u, 9u, r, 0u));
            trisc_rec_op(TT_OP_SFPENCC(0u, 0u, 0u, 10u));
        };
        trisc_rec_op(TT_OP_REPLAY(12u, 20u, 0u, 1u));
        trisc_rec_op(TT_OP_SFPLOAD(0u, 3u, 0u, 0u));  rec_relu(0u);
        trisc_rec_op(TT_OP_SFPLOAD(1u, 3u, 0u, 4u));  rec_relu(1u);
        trisc_rec_op(TT_OP_SFPLOAD(2u, 3u, 0u, 8u));  rec_relu(2u);
        trisc_rec_op(TT_OP_SFPLOAD(3u, 3u, 0u, 12u)); rec_relu(3u);
    }
    const uint32_t op_mm0 = TT_OP_REPLAY(0u, g8, 0u, 0u);
    const uint32_t op_mm1 = TT_OP_REPLAY(6u, g8, 0u, 0u);
    for (uint32_t step = 0u; step < cnt; ++step) {
        const uint32_t half = step & 1u, op_mm = half ? op_mm1 : op_mm0, db = half ? 64u : 0u;
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, TT_MM_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(TT_MM_SEM_EMPTY));
        if (step > 0u) TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t g = 0u; g < n_my; ++g)
            tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, half * 4u + g));
        PHYS_WR32(TENSIX_INST_BASE, op_mm); PHYS_WR32(TENSIX_INST_BASE, op_mm);
        PHYS_WR32(TENSIX_INST_BASE, op_mm); PHYS_WR32(TENSIX_INST_BASE, op_mm);
        PHYS_WR32(TENSIX_INST_BASE, op_mm); PHYS_WR32(TENSIX_INST_BASE, op_mm);
        PHYS_WR32(TENSIX_INST_BASE, op_mm); PHYS_WR32(TENSIX_INST_BASE, op_mm);
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        for (uint32_t g = 0u; g < n_my; ++g) {
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            const uint32_t n8 = (db + g * 16u) >> 3;
            for (uint32_t j = 0u; j < n8; ++j) TTI_INCRWC(0u, 8u, 0u, 0u);
            TTI_REPLAY(12u, 20u, 0u, 0u);
            TTI_SFPTRANSP(0u, 0u, 0u, 0u);
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
            TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db + g * 4u));
            for (uint32_t j = 0u; j < n8; ++j) TTI_INCRWC(0u, 8u, 0u, 0u);
            TTI_INCRWC(0u, 2u, 0u, 0u);
            TTI_REPLAY(12u, 20u, 0u, 0u);
            TTI_SFPTRANSP(0u, 0u, 0u, 0u);
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
            TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db + g * 4u + 2u));
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        TTI_SEMPOST(TT_MM_SEM_FILLED);
    }
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

#elif TT_TRISC_INDEX == 2

static inline void qsa_pack_trisc2(uint32_t dst_row, uint32_t blocks, uint32_t out_l1) {
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    set_base_pipelined(L1Base::Pack, out_l1);
    TTI_NOP; TTI_NOP; TTI_NOP;
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row));
    for (uint32_t b = 0u; b + 1u < blocks; ++b)
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
}

static inline void qsa_pack_init_trisc2() {
    TTI_SETC16(37u, 0u);
    TTI_SETC16(38u, 0x0004u);
    TTI_SETC16(39u, 0x0820u);
    TTI_SETADCXX(4u, 15u, 0u);
}

static void run_qsa_acc_trisc2(uint32_t acc_l1, uint32_t arg0) {
    const uint32_t is_qb4 = (arg0 >> 24) & 1u, n_hf = (arg0 >> 16) & 0xFFu;
    const uint32_t total = n_hf * 16u, q_blks = is_qb4 ? 6u : 12u, dt_st = q_blks * 256u;
    qsa_pack_init_trisc2();
    for (uint32_t step = 0u; step < total; ++step) {
        const uint32_t hf = step >> 4, dt = step & 15u, da = (step & 1u) ? 64u : 0u;
        pack_take(TT_MM_SEM_FILLED);
        qsa_pack_trisc2(da, q_blks, acc_l1 + hf * 49152u + dt * dt_st);
        pack_post(TT_MM_SEM_EMPTY);
    }
    wait_tensix(WAIT_PACK);
}

static void run_qsa_sm_trisc2(uint32_t p_bf16, uint32_t m_l1, uint32_t arg0) {
    const uint32_t n_kc = arg0 & 0xFFu, is_qb8 = (arg0 >> 9) & 1u, is_qb4 = (arg0 >> 10) & 1u;
    const uint32_t n_hf = (is_qb8 || is_qb4) ? 1u : 2u, q_blks = is_qb4 ? 6u : 12u, tot_blk = n_kc * q_blks;
    const uint32_t al_l1 = m_l1 + 6144u, red_l1 = m_l1 + 12288u;
    qsa_pack_init_trisc2();
    for (uint32_t hf = 0u; hf < n_hf; ++hf) {
        pack_take(TT_MM_SEM_RELOAD);
        // Pack `al_l1` (Dst[384..]) FIRST & immediately release TRISC1; pack read-only `m_l1` (Dst[432..]) overlapped!
        qsa_pack_trisc2(384u, q_blks, al_l1 + hf * 3072u);
        pack_post(TT_MM_SEM_LOADED);
        qsa_pack_trisc2(432u, q_blks, m_l1 + hf * 3072u);

        pack_take(TT_MM_SEM_RELOAD);
        // Switch Pack to BF16 for `p_hf`, pack all `tot_blk` in ONE shot, restore FP32, pack `red_l1[hf]` from Dst[384..]!
        tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK));
        set_dma_reg(0x00000551u);
        tensix_instruction(TT_OP_WRCFG(0u, 0u, 70u));
        set_dma_reg(32u << 16);
        tensix_instruction(TT_OP_WRCFG(0u, 0u, 12u));
        qsa_pack_trisc2(0u, tot_blk, p_bf16 + hf * 12288u);
        tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK));
        set_dma_reg(0x00000001u);
        tensix_instruction(TT_OP_WRCFG(0u, 0u, 70u));
        set_dma_reg(64u << 16);
        tensix_instruction(TT_OP_WRCFG(0u, 0u, 12u));
        qsa_pack_trisc2(384u, q_blks, red_l1 + hf * 3072u);
        pack_post(TT_MM_SEM_LOADED);
    }
    wait_tensix(WAIT_PACK);
}

static void run_qsa_idx_trisc2(uint32_t sc_base, uint32_t arg0, uint32_t) {
    const uint32_t cnt = (arg0 >> 16) & 0x3Fu, n_my = (arg0 & 0xFFu) >> 4;
    qsa_pack_init_trisc2();
    for (uint32_t si = 0u; si < cnt; ++si) {
        const uint32_t db = (si & 1u) ? 64u : 0u;
        pack_take(TT_MM_SEM_FILLED);
        qsa_pack_trisc2(db, n_my, sc_base + si * n_my * 256u);
        pack_post(TT_MM_SEM_EMPTY);
    }
    wait_tensix(WAIT_PACK);
}

#endif
#endif // TT_MM_Q27_LAYOUT
