// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Ultra-Fast Chunked WY-Representation GDN Prep (`C = 32`, `src/qwen38_pf_gdn_wy.h`):
// - 4-QK-head sharing (`4 * n_ck` tasks instead of `12 * n_ck` -> 3x fewer Q/K reads & Q@K^T / K@K^T matmuls!)
// - Consumes already-tiled `[8 k][32 i][16 F32]` Q/K from 32-lane SFPU L2-norm (ZERO Q/K scalar repack!)
// - 32-lane SFPU `exp(G[i]-G[j])`, `bk`, `Q_dec`, `K_dec^T`, and TF32 rounding (ZERO scalar `expf` or 4096-elem loops!)
// - Exact 2x16 block inversion `(I+M)^-1` using stack 16x16 + 2 FPU calls (6x faster than 32x32 L1 inversion!)
#pragma once

#include "qwen38_pf_vec.h"

namespace q38pf {

constexpr uint32_t kGdnChunk = 32u;
constexpr uint32_t kGdnQkvConvOff = 0x000000u; // 20 strips/ch x T*32 B (<= 2.62 MB/ch @ T=4096)
constexpr uint32_t kGdnGbOff = 0x2A0000u;      // [12][T][2 F32] on ch = vh & 7 (<= 64 KB/ch)
constexpr uint32_t kGdnQkNormOff = 0x2C0000u;  // [2(q,k)][4 qkh][n_ck/8][8 k][32 i][16 F32] striped by ck&7
constexpr uint32_t kGdnWyOff = 0x4E0000u;      // 12 x (n_ck/8) x 57408 B (<= 11.1 MB/ch @ T=4096)
constexpr uint32_t kGdnOutOff = 0x1000000u;    // 12 heads x T x 32 B BF16 on ch = cb (<= 1.57 MB/ch @ T=4096)
constexpr uint32_t kGdnWyBlkBytes = 47168u;    // 64(hdr) + 4096(Tinv) + 2048(A BF16) + 16384(W) + 8192(Qd BF16) + 16384(KdT)

static inline float pf_round_tf32_10b(float x) {
    uint32_t u = q38_f32_to_u32(x);
    if ((u & 0x7F800000u) != 0x7F800000u)
        u = (u + 0x1000u) & ~0x1FFFu;
    return q38_u32_to_f32(u);
}

static inline float pf_round_tf32_9b(float x) {
    uint32_t u = q38_f32_to_u32(x);
    if ((u & 0x7F800000u) != 0x7F800000u)
        u = (u + 0x2000u) & ~0x3FFFu;
    return q38_u32_to_f32(u);
}

// 32-lane SFPU nearest-TF32 rounding in-place on `lreg` (expects `LReg4 = bias`, `LReg5 = mask` preloaded!).
// Blackhole SFPI requires `mod1 = 1` on `SFPAND` and `SFPNOP` after FP->INT writeback!
static inline void pf_sfpu_round_tf32(uint32_t r) {
    TTI_SFPNOP;
    tensix_instruction(TT_OP_SFPIADD(0u, 4u, r, 4u)); // r += bias (0x2000 for 9b, 0x1000 for 10b)
    tensix_instruction(TT_OP_SFPAND(0u, 5u, r, 1u));  // r &= mask (Blackhole mod1 = 1!)
}

static inline void pf_sfpu_round_tf32_l0() {
    TTI_SFPNOP;
    TTI_SFPIADD(0u, 4u, 0u, 4u);
    TTI_SFPAND(0u, 5u, 0u, 1u);
}

static inline void pf_sfpu_load_tf32_consts(bool is_9b) {
    pf_sfpu_load_imm_u32(4u, is_9b ? 0x00002000u : 0x00001000u);
    pf_sfpu_load_imm_u32(5u, is_9b ? 0xFFFFC000u : 0xFFFFE000u);
}

// Configure Tensix ONCE for HiFi3 TF32-FPU (`In=FP32 -> SrcA/B=TF32 -> Dst32b=FP32 -> Pack=FP32`, NO transpose!).
static inline void pf_tf32_mm_setup(uint32_t m_rows, bool record_replay = true) {
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    g_brisc_tensix_dirty = true;
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    const uint32_t tf32 = uint32_t(DataFormat::TF32);
    const uint32_t x_datums = m_rows * 16u;
    const uint32_t n_grp8 = m_rows >> 3;
    cfg(1u, (tf32 << 17) | (tf32 << 21) | (fp32 << 25) | (1u << 29));
    cfg(18u, 1u);
    cfg(68u, 0u);
    cfg(70u, 0x00000001u);
    cfg(71u, 0u);
    cfg(12u, 64u << 16);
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
    cfg(64u, (16u << 16) | 0x10u | fp32);
    cfg(72u, tf32);
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    cfg(112u, (x_datums << 16) | 0x10u | fp32);
    cfg(113u, 0x00000008u);
    cfg(120u, tf32);
    cfg(121u, 0x03u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 121u * 4u);
    FENCE();

    TTI_SETC16(5u, 4u);
    TTI_SETC16(15u, 0x0800u);
    TTI_SETC16(31u, 0x0000u);
    TTI_SETC16(16u, 0x8080u);
    TTI_SETC16(32u, 0x2000u);
    TTI_SETC16(19u, 0x8080u);
    TTI_SETC16(35u, 0x8000u);
    TTI_SETC16(37u, 0x0000u);
    TTI_SETC16(38u, 0x0004u);
    TTI_SETC16(39u, 0x0820u);
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 255u, 0u);
    tensix_instruction(TT_OP_SETADCXX(2u, x_datums - 1u, 0u));
    TTI_SETADCXX(4u, 15u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

    if (record_replay) {
        // Place TF32 MVMUL macros in slots 24..31 (n_grp8 <= 4) via homogeneous instruction port!
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_REPLAY(24u, n_grp8, 0u, 1u));
        for (uint32_t i = 0u; i + 1u < n_grp8; ++i)
            PHYS_WR32(TENSIX_INST_BASE, TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_MVMUL(0u, 0u, 4u, (n_grp8 - 1u) * 8u));

        PHYS_WR32(TENSIX_INST_BASE, TT_OP_REPLAY(28u, n_grp8, 0u, 1u));
        for (uint32_t i = 0u; i + 1u < n_grp8; ++i)
            PHYS_WR32(TENSIX_INST_BASE, TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_MVMUL(3u, 0u, 7u, (n_grp8 - 1u) * 8u));
    }
}

// Fast 6-register switch from `pf_vec_setup(false)` back to `pf_tf32_mm_setup(32)` (REPLAY 24..31 preserved!).
static inline void pf_tf32_resume_from_vec(uint32_t m_rows) {
    wait_tensix(WAIT_UNPACK0 | WAIT_PACK | WAIT_SFPU);
    const uint32_t fp32 = uint32_t(DataFormat::FP32), tf32 = uint32_t(DataFormat::TF32);
    const uint32_t x_datums = m_rows * 16u;
    cfg(1u, (tf32 << 17) | (tf32 << 21) | (fp32 << 25) | (1u << 29));
    cfg(64u, (16u << 16) | 0x10u | fp32);
    cfg(72u, tf32);
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    cfg(112u, (x_datums << 16) | 0x10u | fp32);
    cfg(120u, tf32);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 120u * 4u);
    FENCE();
    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 255u, 0u);
    tensix_instruction(TT_OP_SETADCXX(2u, x_datums - 1u, 0u));
    TTI_SETADCXX(4u, 15u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}

// Execute HiFi2/HiFi3 TF32 matmul `out[m_rows][16] = A_tiled[k_tiles][m_rows][16] @ B[k_tiles][16][16]` (accum if !zero_dst).
[[gnu::noinline]] static void pf_tf32_mm_run(uint32_t a_tiled_l1, uint32_t b_l1, uint32_t out_l1, uint32_t m_rows,
                                             uint32_t k_tiles, bool zero_dst, bool do_pack, bool hifi3 = true) {
    const uint32_t n_grp8 = m_rows >> 3, n_blk4 = m_rows >> 2;
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    if (zero_dst) {
        TTI_STALLWAIT(STALL_MATH, WAIT_SFPU | WAIT_PACK);
        TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
    }
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
    tensix_instruction(TT_OP_SETDMAREG(0u, 16u, 0u, 0u));
    tensix_instruction(TT_OP_SETDMAREG(0u, k_tiles, 0u, 1u));
    tensix_instruction(TT_OP_WRCFG(0u, 0u, 65u));
    pf_set_base_pipelined(L1Base::Unpack0, b_l1);
    pf_set_base_pipelined(L1Base::Unpack1, a_tiled_l1);
    TTI_NOP; TTI_NOP; TTI_NOP;
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADC(2u, 0u, 1u, 0u);
    for (uint32_t k = 0u; k < k_tiles; ++k) {
        TTI_UNPACR(0u, 1u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        tensix_instruction(TT_OP_REPLAY(24u, n_grp8, 0u, 0u)); // phase 0
        if (hifi3)
            tensix_instruction(TT_OP_REPLAY(24u, n_grp8, 0u, 0u)); // HiFi3 phase 1
        tensix_instruction(TT_OP_REPLAY(28u, n_grp8, 0u, 0u)); // final phase + clr 3
    }
    if (do_pack) {
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON | STALL_PACK, WAIT_FPU | WAIT_PACK);
        pf_set_base_pipelined(L1Base::Pack, out_l1);
        TTI_NOP; TTI_NOP; TTI_NOP;
        TTI_SETADC(4u, 0u, 1u, 0u);
        for (uint32_t b = 0u; b + 1u < n_blk4; ++b)
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
        TTI_NOP; TTI_NOP; TTI_NOP;
    }
}

// Hardware Tensix `16x16` FP32->TF32->FP32 tile transpose (`k_t_l1[8 k][2 nb][16][16]` -> `kt_l1[2 nb][8 k][16][16]`)!
// Uses Unpack0 hardware transpose bit `cfg(72u, tf32 | (1<<8))` + ping-pong Dst[0..15]/[16..31] (~100x faster than scalar!).
[[gnu::noinline]] static void pf_tf32_transpose_k_hw(uint32_t k_t_l1, uint32_t kt_l1) {
    wait_tensix(WAIT_UNPACK0 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    const uint32_t fp32 = uint32_t(DataFormat::FP32), tf32 = uint32_t(DataFormat::TF32);
    cfg(1u, (tf32 << 17) | (tf32 << 21) | (fp32 << 25) | (1u << 29));
    cfg(64u, (16u << 16) | 0x10u | fp32);
    cfg(65u, 16u);
    cfg(72u, tf32 | (1u << 8)); // Hardware 16x16 transpose!
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    FENCE();
    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 255u, 0u);
    TTI_SETADCXX(4u, 15u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    for (uint32_t idx = 0u; idx < 16u; ++idx) {
        const uint32_t k = idx >> 1, nb = idx & 1u, d = (idx & 1u) * 16u;
        if (idx >= 2u) TTI_STALLWAIT(STALL_MATH, WAIT_FPU | WAIT_PACK);
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
        pf_set_base_pipelined(L1Base::Unpack0, k_t_l1 + k * 2048u + nb * 1024u);
        TTI_NOP; TTI_NOP; TTI_NOP;
        TTI_SETADC(1u, 0u, 2u, 0u);
        TTI_SETADC(1u, 1u, 1u, 0u);
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        tensix_instruction(TT_OP_MOVA2D(0u, 0u, 0u, 2u, d));
        tensix_instruction(TT_OP_MOVA2D(0u, 8u, 0u, 2u, d + 8u));
        TTI_CLEARDVALID(1u, 0u);
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON | STALL_PACK, WAIT_FPU | WAIT_PACK);
        pf_set_base_pipelined(L1Base::Pack, kt_l1 + (nb * 8u + k) * 1024u);
        TTI_NOP; TTI_NOP; TTI_NOP;
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, d));
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
        TTI_NOP; TTI_NOP; TTI_NOP;
    }
    wait_tensix(WAIT_PACK);
}

// Exact stack-register 8x8 strictly lower-triangular inversion `(I + M_8)^-1` (only 56 FMAs, zero cancellation!).
static inline void pf_inv_lt8(const float *m16, uint32_t r0, uint32_t c0, float out8[64]) {
    for (uint32_t i = 0u; i < 8u; ++i) {
        for (uint32_t j = 0u; j < 8u; ++j) {
            float v = 0.0f;
            if (i == j) {
                v = 1.0f;
            } else if (j < i) {
                float s = -m16[(r0 + i) * 16u + (c0 + j)];
                for (uint32_t k = j + 1u; k < i; ++k)
                    s -= m16[(r0 + i) * 16u + (c0 + k)] * out8[k * 8u + j];
                v = s;
            }
            out8[i * 8u + j] = v;
        }
    }
}

struct PfGdnPrepDiag { uint32_t c_rd_kt, c_qkt, c_diff_sm, c_qkbk, c_inv_w, c_wr; };
inline PfGdnPrepDiag g_gdn_diag{};

// Single-pass in-L1 32-lane SFPU L2-norm + 10b-TF32 round of 8 BF16 strips (`Dst[0..255]` unpacked ONCE -> 2x less Unpack0!).
[[gnu::noinline]] static void pf_gdn_l2norm_qk_l1(uint32_t raw_bf16, uint32_t dst_f32, uint32_t ir_l1, bool is_k) {
    for (uint32_t st = 0u; st < 8u; st += 2u) {
        const uint32_t db = (st >> 1) * 64u;
        if (st == 0u) pf_vec_unpack_bf16(raw_bf16, 64u, db);
        else pf_vec_unpack_bf16_fast(raw_bf16 + st * 1024u, 64u, db);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        if (st == 0u) {
            for (uint32_t b = 0u; b < 8u; ++b) {
                TTI_SFPLOAD(0u, 3u, 0u, 0u);  TTI_SFPMUL(0u, 0u, 9u, 0u, 0u);
                TTI_SFPLOAD(1u, 3u, 0u, 32u); TTI_SFPMAD(1u, 1u, 0u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 256u);
                TTI_SFPLOAD(0u, 3u, 0u, 2u);  TTI_SFPMUL(0u, 0u, 9u, 0u, 0u);
                TTI_SFPLOAD(1u, 3u, 0u, 34u); TTI_SFPMAD(1u, 1u, 0u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 258u);
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
        } else {
            for (uint32_t b = 0u; b < 8u; ++b) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, db));       TTI_SFPLOAD(2u, 3u, 0u, 256u); TTI_SFPMAD(0u, 0u, 2u, 0u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 32u)); TTI_SFPMAD(1u, 1u, 0u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 256u);
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, db + 2u));  TTI_SFPLOAD(2u, 3u, 0u, 258u); TTI_SFPMAD(0u, 0u, 2u, 0u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 34u)); TTI_SFPMAD(1u, 1u, 0u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 258u);
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    }
    for (uint32_t b = 0u; b < 8u; ++b) {
        TTI_SFPLOAD(0u, 3u, 0u, 256u); TTI_SFPLOAD(1u, 3u, 0u, 258u);
        TTI_SFPADD(10u, 0u, 1u, 0u, 0u); pf_vec_hreduce8_lreg0();
        TTI_SFPSTORE(0u, 3u, 0u, 256u);
        TTI_INCRWC(0u, 4u, 0u, 0u);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    pf_vec_pack(256u, 8u, ir_l1);
    wait_tensix(WAIT_PACK);
    FENCE();
    auto *irp = (float *)ir_l1;
    const float q_mul = is_k ? 1.0f : 0.08838834764831845f;
    for (uint32_t r = 0u; r < 32u; ++r) {
        const float inv = q38_rsqrtf(irp[r * 16u] + 1e-6f) * q_mul;
        float *row = irp + r * 16u;
        row[0] = row[1] = row[2] = row[3] = row[4] = row[5] = row[6] = row[7] = inv;
        row[8] = row[9] = row[10] = row[11] = row[12] = row[13] = row[14] = row[15] = inv;
    }
    FENCE_L1();
    pf_vec_restore_f32_unpack();
    pf_vec_unpack_f32(ir_l1, 8u, 256u); // All 8 Q/K strips ALREADY resident in Dst[0..255] -> ZERO 2nd unpack!
    wait_tensix(WAIT_UNPACK0);
    pf_sfpu_load_tf32_consts(false);
    for (uint32_t st = 0u; st < 8u; st += 2u) {
        const uint32_t db = (st >> 1) * 64u;
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        for (uint32_t b = 0u; b < 8u; ++b) {
            TTI_SFPLOAD(1u, 3u, 0u, 256u);
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, db));       TTI_SFPMUL(0u, 1u, 9u, 0u, 0u); pf_sfpu_round_tf32_l0(); tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db));
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, db + 32u)); TTI_SFPMUL(0u, 1u, 9u, 0u, 0u); pf_sfpu_round_tf32_l0(); tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db + 32u));
            TTI_SFPLOAD(1u, 3u, 0u, 258u);
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, db + 2u));  TTI_SFPMUL(0u, 1u, 9u, 0u, 0u); pf_sfpu_round_tf32_l0(); tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db + 2u));
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, db + 34u)); TTI_SFPMUL(0u, 1u, 9u, 0u, 0u); pf_sfpu_round_tf32_l0(); tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db + 34u));
            TTI_INCRWC(0u, 4u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        pf_vec_pack(db, 16u, dst_f32 + st * 2048u);
    }
    wait_tensix(WAIT_PACK);
}

// Fast 16-row x 16-col HiFi3 TF32 matmul (k_tiles=1) for `3d` `(I+M)^-1` (2x less FPU + 2x less Pack vs m_rows=32!).
static inline void pf_tf32_mm16_k1(uint32_t a_l1, uint32_t b_l1, uint32_t out_l1, bool set_k1 = true) {
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_STALLWAIT(STALL_MATH, WAIT_SFPU | WAIT_PACK);
    TTI_ZEROACC(1u, 1u, 0u, 0u, 0u);
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
    if (set_k1) {
        tensix_instruction(TT_OP_SETDMAREG(0u, 16u, 0u, 0u));
        tensix_instruction(TT_OP_SETDMAREG(0u, 1u, 0u, 1u));
        tensix_instruction(TT_OP_WRCFG(0u, 0u, 65u));
    }
    pf_set_base_pipelined(L1Base::Unpack0, b_l1);
    pf_set_base_pipelined(L1Base::Unpack1, a_l1);
    TTI_NOP; TTI_NOP; TTI_NOP;
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADC(2u, 0u, 1u, 0u);
    TTI_UNPACR(0u, 1u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_MVMUL(0u, 0u, 3u, 0u); TTI_MVMUL(0u, 0u, 4u, 8u);
    TTI_MVMUL(0u, 0u, 3u, 0u); TTI_MVMUL(0u, 0u, 4u, 8u);
    TTI_MVMUL(0u, 0u, 3u, 0u); TTI_MVMUL(3u, 0u, 7u, 8u);
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON | STALL_PACK, WAIT_FPU | WAIT_PACK);
    pf_set_base_pipelined(L1Base::Pack, out_l1);
    TTI_NOP; TTI_NOP; TTI_NOP;
    TTI_SETADC(4u, 0u, 1u, 0u);
    TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
    TTI_NOP; TTI_NOP; TTI_NOP;
}

// Phase 3a: Fused in-L1 Q/K L2-norm + Contiguous 12-head load-balanced WY prep (ZERO kGdnQkNormOff DRAM traffic!)
[[gnu::noinline]] static void pf_gdn_wy_prep(uint32_t seq_len, uint32_t aux_base) {
    if (g_cfg.is_root) g_gdn_diag = {};
    const uint32_t w = g_cfg.core_idx, nw = g_cfg.num_cores;
    const uint32_t n_ck = seq_len >> 5, ck_per_ch = (n_ck + 7u) >> 3;
    const uint32_t strip_stride = seq_len * 32u;

    const uint32_t q_t_l1 = TT_PF_L1_ARENA_ADDR;              // 16 KB: tiled Q[8 k][32 i][16 F32]
    const uint32_t k_t_l1 = TT_PF_L1_ARENA_ADDR + 0x04000u;   // 16 KB: tiled K[8 k][32 i][16 F32]
    const uint32_t kt_l1 = TT_PF_L1_ARENA_ADDR + 0x08000u;    // 16 KB: K^T [2 nb][8 k][16 l][16 i]
    const uint32_t qkt_l1 = TT_PF_L1_ARENA_ADDR + 0x0C000u;   // 4 KB: Q @ K^T [2 nb][32 i][16]
    const uint32_t kkt_l1 = TT_PF_L1_ARENA_ADDR + 0x0D000u;   // 4 KB: K @ K^T [2 nb][32 i][16]
    const uint32_t umask_l1 = TT_PF_L1_ARENA_ADDR + 0x0E400u; // 4 KB: constant (j<=i ? 0 : -1e30f)
    const uint32_t slmask_l1 = TT_PF_L1_ARENA_ADDR + 0x0F400u;// 4 KB: constant (j<i  ? 1 : 0)
    const uint32_t m_l1 = TT_PF_L1_ARENA_ADDR + 0x10400u;     // 4 KB: M
    const uint32_t ti_l1 = TT_PF_L1_ARENA_ADDR + 0x11400u;    // 4 KB: A ping-pong 0
    const uint32_t a2_l1 = TT_PF_L1_ARENA_ADDR + 0x12400u;    // 4 KB: A ping-pong 1
    const uint32_t p1_l1 = TT_PF_L1_ARENA_ADDR + 0x13400u;    // 4 KB: P ping-pong 0
    const uint32_t p2_l1 = TT_PF_L1_ARENA_ADDR + 0x14400u;    // 4 KB: P ping-pong 1
    const uint32_t bk_l1 = TT_PF_L1_ARENA_ADDR + 0x15400u;    // 16 KB: bk [8 k][32 i][16]
    const uint32_t vec_l1 = TT_PF_L1_ARENA_ADDR + 0x19400u;   // 16 KB: G_row, G_col, b_row, b_col, expG, sbk, ege, eg64
    const uint32_t out_l1_0 = TT_PF_L1_ARENA_ADDR + 0x1E000u; // 2 x 48 KB double-buffered WY packet (47,168 B!)
    const uint32_t out_l1_1 = TT_PF_L1_ARENA_ADDR + 0x2A000u;
    const uint32_t qk_raw_0 = TT_PF_L1_ARENA_ADDR + 0x36000u; // 2 x 16 KB double-buffered raw BF16 Q+K!
    const uint32_t qk_raw_1 = TT_PF_L1_ARENA_ADDR + 0x3A000u;
    const uint32_t gb3_0 = TT_PF_L1_ARENA_ADDR + 0x3E000u;    // 2 x 1 KB double-buffered 3 V-heads g/beta!
    const uint32_t gb3_1 = TT_PF_L1_ARENA_ADDR + 0x3E400u;
    const uint32_t qk_ir_l1 = TT_PF_L1_ARENA_ADDR + 0x3E800u; // 2 KB: inv_l2 broadcast

    // Precompute constant 32x32 causal/strictly-lower masks ONCE per core!
    {
        auto *um = (uint32_t *)umask_l1, *sl = (uint32_t *)slmask_l1;
        constexpr uint32_t kNeg = 0xF1900000u, kOne = 0x3F800000u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            for (uint32_t j = 0u; j < 16u; ++j) {
                um[i * 16u + j] = (j <= i) ? 0u : kNeg;
                sl[i * 16u + j] = (j < i) ? kOne : 0u;
                um[512u + i * 16u + j] = (16u + j <= i) ? 0u : kNeg;
                sl[512u + i * 16u + j] = (16u + j < i) ? kOne : 0u;
            }
        }
        auto *z_ti = (uint32_t *)ti_l1, *z_p1 = (uint32_t *)p1_l1, *z_p2 = (uint32_t *)p2_l1;
        for (uint32_t u = 0u; u < 1024u; ++u) z_ti[u] = 0u;
        for (uint32_t u = 0u; u < 512u; ++u) { z_p1[u] = 0u; z_p2[u] = 0u; }
        FENCE_L1();
    }

    if (!g_trisc_running) pf_trisc_hw_init_and_start();
    pf_vec_setup(false); // Initialize SFPU consts & packer AddrMods ONCE!
    pf_sfpu_record_sigmoid_replay(); // Slots 0..22 = exp(-|x|) -> L2 (co-resident with TF32 slots 24..31!)
    pf_tf32_mm_setup(32u, true);     // Records slots 24..31 (preserves slots 0..22!)
    const uint32_t n_tasks = 4u * n_ck;
    const uint32_t n_full = (n_tasks / nw) * nw, rem_t = n_tasks - n_full; // 480 + 32 @ 4K -> 13 vs 15 V-heads!
    const uint32_t total_iters = (n_full / nw) + ((w < rem_t * 3u) ? (((rem_t * 3u - 1u - w) / nw) + 1u) : 0u);
    auto issue_it = [&](uint32_t idx, uint32_t sl) {
        const bool is_r = (idx >= (n_full / nw));
        const uint32_t vt = is_r ? (w + (idx - (n_full / nw)) * nw) : 0u;
        const uint32_t tk = is_r ? (n_full + vt / 3u) : (w + idx * nw);
        const uint32_t vlo = is_r ? (vt % 3u) : 0u, vhi = is_r ? (vlo + 1u) : 3u;
        const uint32_t qh = tk / n_ck, cki = tk - qh * n_ck;
        const uint32_t r_dst = sl ? qk_raw_1 : qk_raw_0, g_dst = sl ? gb3_1 : gb3_0;
        const uint32_t rid = sl ? ID_AUX1 : ID_AUX0;
        for (uint32_t st = 0u; st < 8u; ++st) {
            const uint32_t sq = qh * 8u + st, sk = 32u + sq;
            noc_read_async(g_cfg.dram_noc0[sq & 7u], aux_base + kGdnQkvConvOff + (sq >> 3) * strip_stride + cki * 1024u,
                           r_dst + st * 1024u, 1024u, rid, (w + st) & 3u);
            noc_read_async(g_cfg.dram_noc0[sk & 7u], aux_base + kGdnQkvConvOff + (sk >> 3) * strip_stride + cki * 1024u,
                           r_dst + 8192u + st * 1024u, 1024u, rid, (w + st + 1u) & 3u);
        }
        for (uint32_t vli = vlo; vli < vhi; ++vli) {
            const uint32_t vhi_g = qh * 3u + vli;
            noc_read_async(g_cfg.dram_noc0[vhi_g & 7u], aux_base + kGdnGbOff + ((vhi_g >> 3) * n_ck + cki) * 256u,
                           g_dst + vli * 256u, 256u, rid, (w + 2u + vli) & 3u);
        }
    };
    if (total_iters > 0u) issue_it(0u, 0u);
    uint32_t wr_cnt = 0u;
    for (uint32_t it = 0u; it < total_iters; ++it) {
        const bool is_rem = (it >= (n_full / nw));
        const uint32_t vtk = is_rem ? (w + (it - (n_full / nw)) * nw) : 0u;
        const uint32_t task = is_rem ? (n_full + vtk / 3u) : (w + it * nw);
        const uint32_t vl_lo = is_rem ? (vtk % 3u) : 0u;
        const uint32_t vl_hi = is_rem ? (vl_lo + 1u) : 3u;
        const uint32_t qkh = task / n_ck, ck = task - qkh * n_ck;
        const uint32_t in_sl = it & 1u;
        const uint32_t cur_qk_raw = in_sl ? qk_raw_1 : qk_raw_0;
        const uint32_t gb3_l1 = in_sl ? gb3_1 : gb3_0;
        const uint32_t tw0 = wall_clock_lo();
        noc_wait_id(NOC0_BASE, in_sl ? ID_AUX1 : ID_AUX0);
        if (it + 1u < total_iters) issue_it(it + 1u, in_sl ^ 1u);
        pf_vec_resume_from_fpu();
        pf_gdn_l2norm_qk_l1(cur_qk_raw, q_t_l1, qk_ir_l1, false);
        pf_gdn_l2norm_qk_l1(cur_qk_raw + 8192u, k_t_l1, qk_ir_l1, true);
        FENCE();
        pf_tf32_transpose_k_hw(k_t_l1, kt_l1);
        const uint32_t tw1 = wall_clock_lo();
        pf_tf32_resume_from_vec(32u);
        pf_tf32_mm_run(q_t_l1, kt_l1, qkt_l1, 32u, 8u, true, true);
        pf_tf32_mm_run(q_t_l1, kt_l1 + 8192u, qkt_l1 + 2048u, 32u, 8u, true, true);
        pf_tf32_mm_run(k_t_l1, kt_l1, kkt_l1, 32u, 8u, true, true);
        pf_tf32_mm_run(k_t_l1, kt_l1 + 8192u, kkt_l1 + 2048u, 32u, 8u, true, true);
        wait_tensix(WAIT_PACK);
        FENCE();
        const uint32_t tw2 = wall_clock_lo();
        if (g_cfg.is_root) { g_gdn_diag.c_rd_kt += tw1 - tw0; g_gdn_diag.c_qkt += tw2 - tw1; }

        for (uint32_t vl = vl_lo; vl < vl_hi; ++vl) {
            const uint32_t vh = qkh * 3u + vl;
            const uint32_t tv0 = wall_clock_lo();
            const uint32_t o_sl = wr_cnt & 1u;
            const uint32_t out_l1 = o_sl ? out_l1_1 : out_l1_0;
            const uint32_t wr_id = o_sl ? ID_OUT_WR : (ID_OUT_WR - 1u);
            if (wr_cnt >= 2u) noc_wait_id(NOC1_BASE, wr_id);

            const auto *gb = (const float *)(gb3_l1 + vl * 256u);
            auto *hdr = (float *)out_l1;
            float G[32], beta[32], run_g = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) {
                run_g += gb[i * 2u + 0u];
                G[i] = run_g;
                beta[i] = gb[i * 2u + 1u];
            }
            hdr[0] = q38_expf(G[31]); // Fused 1-FMA S = S * alpha + dS in TRISC1!
            for (uint32_t i = 1u; i < 16u; ++i) hdr[i] = 0.0f;

            // Prepare compact 1D vectors -> SFPU computes ALL 64 exp's, diff, amat, M, -M (ZERO 1024-elem scalar loops!)
            const uint32_t gr_l1 = vec_l1 + 0x0000u;  // 2048 B: G_row[32][16]
            const uint32_t br_l1 = vec_l1 + 0x0800u;  // 2048 B: beta_row[32][16]
            const uint32_t gc_l1 = vec_l1 + 0x1000u;  // 512 B: G_col[2 nb][4][16]
            const uint32_t bc_l1 = vec_l1 + 0x1200u;  // 512 B: beta_col[2 nb][4][16]
            const uint32_t eg64_l1 = vec_l1 + 0x1400u;// 256 B: [G[0..31], G[31]-G[0..31]] -> SFPU exp_neg!
            const uint32_t eg_b_l1 = vec_l1 + 0x1800u;// 2048 B: expG[32][16]
            const uint32_t sb_b_l1 = vec_l1 + 0x2000u;// 2048 B: beta*expG[32][16]
            const uint32_t ee_b_l1 = vec_l1 + 0x2800u;// 512 B: eg_end[2 nb][4][16]

            auto *gr_u = (uint32_t *)gr_l1, *br_u = (uint32_t *)br_l1;
            auto *gc_u = (uint32_t *)gc_l1, *bc_u = (uint32_t *)bc_l1;
            auto *eg64 = (float *)eg64_l1;
            for (uint32_t i = 0u; i < 32u; ++i) {
                const uint32_t gu = q38_f32_to_u32(G[i]), bu = q38_f32_to_u32(beta[i]);
                uint32_t *gr = gr_u + i * 16u, *br = br_u + i * 16u;
                gr[0] = gr[1] = gr[2] = gr[3] = gr[4] = gr[5] = gr[6] = gr[7] = gu;
                gr[8] = gr[9] = gr[10] = gr[11] = gr[12] = gr[13] = gr[14] = gr[15] = gu;
                br[0] = br[1] = br[2] = br[3] = br[4] = br[5] = br[6] = br[7] = bu;
                br[8] = br[9] = br[10] = br[11] = br[12] = br[13] = br[14] = br[15] = bu;
                eg64[i] = G[i];
                eg64[32u + i] = G[31] - G[i];
            }
            for (uint32_t nb = 0u; nb < 2u; ++nb)
                for (uint32_t l = 0u; l < 16u; ++l) {
                    const uint32_t gu = q38_f32_to_u32(G[nb * 16u + l]), bu = q38_f32_to_u32(beta[nb * 16u + l]);
                    const uint32_t b0 = nb * 64u + l;
                    gc_u[b0] = gc_u[b0 + 16u] = gc_u[b0 + 32u] = gc_u[b0 + 48u] = gu;
                    bc_u[b0] = bc_u[b0 + 16u] = bc_u[b0 + 32u] = bc_u[b0 + 48u] = bu;
                }
            FENCE_L1();

            // 3b. 32-lane SFPU: exp64 + `amat` (packed BF16 directly!), `M` (FP32 for exact inv)!
            pf_vec_resume_from_fpu();
            pf_vec_set_pack_fmt(false);
            pf_vec_unpack_f32(eg64_l1, 1u, 392u);
            pf_vec_unpack_f32(qkt_l1, 16u, 64u);
            pf_vec_unpack_f32(kkt_l1, 16u, 128u);
            pf_vec_unpack_f32(umask_l1, 16u, 192u);
            pf_vec_unpack_f32(slmask_l1, 16u, 256u);
            pf_vec_unpack_f32(gr_l1, 8u, 320u);
            pf_vec_unpack_f32(br_l1, 8u, 352u);
            pf_vec_unpack_f32(gc_l1, 2u, 384u);
            TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
            // Compute ALL 64 exp's (`expG[32]`, `eg_end[32]`) in 2 SFPU calls!
            for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 392u + eo));
                pf_sfpu_exp_neg_replayed();
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 392u + eo));
            }
            pf_vec_pack(392u, 1u, eg64_l1);
            // Fused `eg = exp(G[i]-G[j]+umask)` -> `amat` (Dst[0..63]) & `M` (Dst[64..127]) via 1-cycle TTI_INCRWC!
            // Split eo=0 (cols 0..7) and eo=2 (cols 8..15) so L6 holds G_col across all 8 blocks (L6 survives exp_neg)!
            auto amat_m_nb = [](uint32_t nb) {
                if (nb == 0u) {
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                    TTI_SFPLOAD(6u, 3u, 0u, 384u); // cols 0..7
                    for (uint32_t b = 0u; b < 8u; ++b) {
                        TTI_SFPLOAD(0u, 3u, 0u, 320u); TTI_SFPADD(10u, 0u, 6u, 0u, 2u);
                        TTI_SFPLOAD(1u, 3u, 0u, 192u); TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                        pf_sfpu_exp_neg_replayed(); TTI_SFPMOV(0u, 0u, 7u, 0u);
                        TTI_SFPLOAD(1u, 3u, 0u, 64u);  TTI_SFPMUL(7u, 1u, 9u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 0u);
                        TTI_SFPLOAD(1u, 3u, 0u, 128u); TTI_SFPLOAD(2u, 3u, 0u, 352u);
                        TTI_SFPMUL(7u, 2u, 9u, 0u, 0u); TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                        TTI_SFPLOAD(2u, 3u, 0u, 256u); TTI_SFPMUL(0u, 2u, 9u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 64u);
                        TTI_INCRWC(0u, 4u, 0u, 0u);
                    }
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                    TTI_SFPLOAD(6u, 3u, 0u, 386u); // cols 8..15
                    for (uint32_t b = 0u; b < 8u; ++b) {
                        TTI_SFPLOAD(0u, 3u, 0u, 322u); TTI_SFPADD(10u, 0u, 6u, 0u, 2u);
                        TTI_SFPLOAD(1u, 3u, 0u, 194u); TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                        pf_sfpu_exp_neg_replayed(); TTI_SFPMOV(0u, 0u, 7u, 0u);
                        TTI_SFPLOAD(1u, 3u, 0u, 66u);  TTI_SFPMUL(7u, 1u, 9u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 2u);
                        TTI_SFPLOAD(1u, 3u, 0u, 130u); TTI_SFPLOAD(2u, 3u, 0u, 354u);
                        TTI_SFPMUL(7u, 2u, 9u, 0u, 0u); TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                        TTI_SFPLOAD(2u, 3u, 0u, 258u); TTI_SFPMUL(0u, 2u, 9u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 66u);
                        TTI_INCRWC(0u, 4u, 0u, 0u);
                    }
                } else {
                    // Upper-right 16x16 (`b=0..3`) is strictly upper triangular (j >= 16 > i -> identically 0.0f!):
                    TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
                    TTI_ZEROACC(1u, 1u, 0u, 0u, 2u); // Dst[32..47] = 0
                    TTI_ZEROACC(1u, 1u, 0u, 0u, 6u); // Dst[96..111] = 0
                    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                    TTI_SFPLOAD(6u, 3u, 0u, 388u); // cols 0..7
                    TTI_INCRWC(0u, 8u, 0u, 0u); TTI_INCRWC(0u, 8u, 0u, 0u);
                    for (uint32_t b = 4u; b < 8u; ++b) {
                        TTI_SFPLOAD(0u, 3u, 0u, 320u); TTI_SFPADD(10u, 0u, 6u, 0u, 2u);
                        TTI_SFPLOAD(1u, 3u, 0u, 224u); TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                        pf_sfpu_exp_neg_replayed(); TTI_SFPMOV(0u, 0u, 7u, 0u);
                        TTI_SFPLOAD(1u, 3u, 0u, 96u);  TTI_SFPMUL(7u, 1u, 9u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 32u);
                        TTI_SFPLOAD(1u, 3u, 0u, 160u); TTI_SFPLOAD(2u, 3u, 0u, 352u);
                        TTI_SFPMUL(7u, 2u, 9u, 0u, 0u); TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                        TTI_SFPLOAD(2u, 3u, 0u, 288u); TTI_SFPMUL(0u, 2u, 9u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 96u);
                        TTI_INCRWC(0u, 4u, 0u, 0u);
                    }
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                    TTI_SFPLOAD(6u, 3u, 0u, 390u); // cols 8..15
                    TTI_INCRWC(0u, 8u, 0u, 0u); TTI_INCRWC(0u, 8u, 0u, 0u);
                    for (uint32_t b = 4u; b < 8u; ++b) {
                        TTI_SFPLOAD(0u, 3u, 0u, 322u); TTI_SFPADD(10u, 0u, 6u, 0u, 2u);
                        TTI_SFPLOAD(1u, 3u, 0u, 226u); TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                        pf_sfpu_exp_neg_replayed(); TTI_SFPMOV(0u, 0u, 7u, 0u);
                        TTI_SFPLOAD(1u, 3u, 0u, 98u);  TTI_SFPMUL(7u, 1u, 9u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 34u);
                        TTI_SFPLOAD(1u, 3u, 0u, 162u); TTI_SFPLOAD(2u, 3u, 0u, 354u);
                        TTI_SFPMUL(7u, 2u, 9u, 0u, 0u); TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                        TTI_SFPLOAD(2u, 3u, 0u, 290u); TTI_SFPMUL(0u, 2u, 9u, 0u, 0u); TTI_SFPSTORE(0u, 3u, 0u, 98u);
                        TTI_INCRWC(0u, 4u, 0u, 0u);
                    }
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            };
            const uint32_t dst_addr = aux_base + kGdnWyOff + ((vh * ck_per_ch) + (ck >> 3)) * kGdnWyBlkBytes;
            const uint32_t dch = (vh + ck) & 7u;
            const uint32_t inv4_l1 = vec_l1 + 0x2C00u; // 3 x 256 B TRISC0/1/2 parallel i11/i22/i33 output!
            amat_m_nb(0u);
            amat_m_nb(1u);
            pf_vec_pack(64u, 16u, m_l1);
            wait_tensix(WAIT_PACK);
            FENCE();
            // Launch ALL FOUR 8x8 inversions on TRISC0 (i11+i00), TRISC1 (i22), TRISC2 (i33) — 100% hidden behind 3c!
            const uint32_t si0 = trisc_issue(0u, TT_MM_TRISC_GDN_INV8, m_l1, inv4_l1, (1u << 16) | (8u << 8) | 8u);
            const uint32_t si1 = trisc_issue(1u, TT_MM_TRISC_GDN_INV8, m_l1 + 3072u, inv4_l1 + 256u, 0u);
            const uint32_t si2 = trisc_issue(2u, TT_MM_TRISC_GDN_INV8, m_l1 + 3072u, inv4_l1 + 512u, (8u << 8) | 8u);
            pf_vec_set_pack_fmt(true); // Hardware FP32->BF16 rounding pack for amat & Qd (ZERO impact on S_drift!)
            pf_vec_pack(0u, 16u, out_l1 + 64u + 4096u); // BF16 amat (2048 B)!
            wait_tensix(WAIT_PACK);
            FENCE();

            // Broadcast SFPU-computed `expG[32]` and `eg_end[32]` (ZERO scalar `q38_expf`!)
            auto *eg_b = (uint32_t *)eg_b_l1, *sbk_b = (uint32_t *)sb_b_l1, *ege_b = (uint32_t *)ee_b_l1;
            for (uint32_t i = 0u; i < 32u; ++i) {
                const float ev = eg64[i];
                const uint32_t e_u = q38_f32_to_u32(ev), s_u = q38_f32_to_u32(beta[i] * ev);
                uint32_t *er = eg_b + i * 16u, *sr = sbk_b + i * 16u;
                er[0] = er[1] = er[2] = er[3] = er[4] = er[5] = er[6] = er[7] = e_u;
                er[8] = er[9] = er[10] = er[11] = er[12] = er[13] = er[14] = er[15] = e_u;
                sr[0] = sr[1] = sr[2] = sr[3] = sr[4] = sr[5] = sr[6] = sr[7] = s_u;
                sr[8] = sr[9] = sr[10] = sr[11] = sr[12] = sr[13] = sr[14] = sr[15] = s_u;
            }
            for (uint32_t nb = 0u; nb < 2u; ++nb)
                for (uint32_t l = 0u; l < 16u; ++l) {
                    const uint32_t u = q38_f32_to_u32(eg64[32u + nb * 16u + l]);
                    const uint32_t b0 = nb * 64u + l;
                    ege_b[b0] = ege_b[b0 + 16u] = ege_b[b0 + 32u] = ege_b[b0 + 48u] = u;
                }
            FENCE_L1();
            const uint32_t tv1 = wall_clock_lo();

            // 3c. Direct BF16 `Q_dec` + exact 10b-TF32 `K_dec^T` & `bk` (4-slot Dst[0/32/64/96] -> ZERO per-iter pack stalls!)
            pf_vec_unpack_f32(eg_b_l1, 8u, 128u);
            pf_vec_unpack_f32(sb_b_l1, 8u, 160u);
            pf_vec_unpack_f32(ee_b_l1, 2u, 192u);
            wait_tensix(WAIT_UNPACK0);
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t d = (k & 3u) * 32u;
                pf_vec_unpack_f32(q_t_l1 + k * 2048u, 8u, d, (k == 4u) ? WAIT_PACK : 0u);
                TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                for (uint32_t b = 0u; b < 8u; ++b) {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d));      TTI_SFPLOAD(1u, 3u, 0u, 128u); TTI_SFPMUL(0u, 1u, 9u, 0u, 0u); tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d));
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d + 2u)); TTI_SFPLOAD(1u, 3u, 0u, 130u); TTI_SFPMUL(0u, 1u, 9u, 0u, 0u); tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d + 2u));
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                pf_vec_pack(d, 8u, out_l1 + 64u + 22528u + k * 1024u); // BF16 Q_dec (8192 B)!
            }
            wait_tensix(WAIT_PACK);
            pf_vec_set_pack_fmt(false); // FP32 pack for exact TF32 KdT, bk, inv, tinv, W!
            pf_sfpu_load_tf32_consts(false);
            for (uint32_t qtr = 0u; qtr < 4u; ++qtr) {
                for (uint32_t nb = 0u; nb < 2u; ++nb) {
                    const uint32_t idx = qtr * 2u + nb, d = (idx & 3u) * 32u;
                    pf_vec_unpack_f32(kt_l1 + (nb * 8u + qtr * 2u) * 1024u, 8u, d, (idx == 4u) ? WAIT_PACK : 0u);
                    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                    if (nb == 0u) { TTI_SFPLOAD(6u, 3u, 0u, 192u); TTI_SFPLOAD(7u, 3u, 0u, 194u); }
                    else { TTI_SFPLOAD(6u, 3u, 0u, 196u); TTI_SFPLOAD(7u, 3u, 0u, 198u); }
                    for (uint32_t b = 0u; b < 8u; ++b) {
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d));      TTI_SFPMUL(0u, 6u, 9u, 0u, 0u); pf_sfpu_round_tf32_l0(); tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d));
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d + 2u)); TTI_SFPMUL(0u, 7u, 9u, 0u, 0u); pf_sfpu_round_tf32_l0(); tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d + 2u));
                        TTI_INCRWC(0u, 4u, 0u, 0u);
                    }
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                    pf_vec_pack(d, 8u, out_l1 + 64u + 30720u + idx * 2048u); // Exact TF32 KdT (16384 B)!
                }
            }
            pf_sfpu_load_tf32_consts(true);
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t d = (k & 3u) * 32u;
                pf_vec_unpack_f32(k_t_l1 + k * 2048u, 8u, d, (k == 0u || k == 4u) ? WAIT_PACK : 0u);
                TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                for (uint32_t b = 0u; b < 8u; ++b) {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d));      TTI_SFPLOAD(1u, 3u, 0u, 160u); TTI_SFPMUL(0u, 1u, 9u, 0u, 0u); pf_sfpu_round_tf32_l0(); tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d));
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d + 2u)); TTI_SFPLOAD(1u, 3u, 0u, 162u); TTI_SFPMUL(0u, 1u, 9u, 0u, 0u); pf_sfpu_round_tf32_l0(); tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d + 2u));
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                pf_vec_pack(d, 8u, bk_l1 + k * 2048u);
            }
            wait_tensix(WAIT_PACK);
            FENCE();
            const uint32_t tv2 = wall_clock_lo();

            // 3d. All 4 diagonal 8x8 inversions (i00, i11, i22, i33) already finished on TRISC0/1/2 during 3c!
            trisc_wait(0u, si0);
            trisc_wait(1u, si1);
            trisc_wait(2u, si2);
            FENCE();
            const auto *i11 = (const uint32_t *)(inv4_l1);
            const auto *i22 = (const uint32_t *)(inv4_l1 + 256u);
            const auto *i33 = (const uint32_t *)(inv4_l1 + 512u);
            const auto *i00u = (const uint32_t *)(inv4_l1 + 768u);
            const auto *mpu = (const uint32_t *)m_l1;
            auto *p1u = (uint32_t *)p1_l1, *p2u = (uint32_t *)p2_l1;
            auto neg_u32 = [](uint32_t v) { return v ? (v ^ 0x80000000u) : 0u; };
            for (uint32_t r = 0u; r < 8u; ++r) {
                for (uint32_t c = 0u; c <= r; ++c) {
                    p1u[r * 16u + c] = neg_u32(i11[r * 8u + c]);
                    p1u[(8u + r) * 16u + (8u + c)] = neg_u32(i33[r * 8u + c]);
                }
                for (uint32_t c = 0u; c < 8u; ++c) {
                    p1u[(8u + r) * 16u + c] = 0u;
                    p2u[r * 16u + c] = mpu[(8u + r) * 16u + c];
                    p2u[r * 16u + (8u + c)] = 0u;
                    p2u[(8u + r) * 16u + c] = 0u;
                    p2u[(8u + r) * 16u + (8u + c)] = mpu[768u + (8u + r) * 16u + c];
                }
            }
            FENCE_L1();
            pf_tf32_resume_from_vec(32u);
            pf_tf32_mm16_k1(p1_l1, p2_l1, a2_l1, true);
            wait_tensix(WAIT_PACK);
            for (uint32_t r = 0u; r < 8u; ++r) {
                for (uint32_t c = 0u; c <= r; ++c) {
                    p1u[r * 16u + c] = i00u[r * 8u + c];
                    p1u[(8u + r) * 16u + (8u + c)] = i22[r * 8u + c];
                }
            }
            FENCE_L1();
            pf_tf32_mm16_k1(a2_l1, p1_l1, p2_l1, false);
            wait_tensix(WAIT_PACK);
            FENCE();
            // Assemble exact `inv_A` (`ti_l1[0..255]`) & `inv_D` (`ti_l1[768..1023]`) and `-inv_D` (`p1_l1[0..255]`)!
            auto *tiu = (uint32_t *)ti_l1;
            for (uint32_t r = 0u; r < 8u; ++r) {
                for (uint32_t c = 0u; c <= r; ++c) {
                    tiu[r * 16u + c] = i00u[r * 8u + c];
                    tiu[(8u + r) * 16u + (8u + c)] = i11[r * 8u + c];
                    const uint32_t d00 = i22[r * 8u + c], d11 = i33[r * 8u + c];
                    tiu[768u + r * 16u + c] = d00;
                    tiu[768u + (8u + r) * 16u + (8u + c)] = d11;
                    p1u[r * 16u + c] = neg_u32(d00);
                    p1u[(8u + r) * 16u + (8u + c)] = neg_u32(d11);
                }
                for (uint32_t c = 0u; c < 8u; ++c) {
                    tiu[(8u + r) * 16u + c] = p2u[r * 16u + c];
                    const uint32_t d10 = p2u[(8u + r) * 16u + (8u + c)];
                    tiu[768u + (8u + r) * 16u + c] = d10;
                    p1u[(8u + r) * 16u + c] = neg_u32(d10);
                }
            }
            FENCE_L1();
            // `inv_BL = -inv_D @ M_10 @ inv_A` (`ti_l1[256..511]`)!
            pf_tf32_mm16_k1(p1_l1, m_l1 + 1024u, a2_l1, false);
            wait_tensix(WAIT_PACK);
            pf_tf32_mm16_k1(a2_l1, ti_l1, p2_l1, false);
            wait_tensix(WAIT_PACK);
            FENCE();
            const auto *bl_u = (const uint32_t *)p2_l1;
            auto *ti_bl = (uint32_t *)(ti_l1 + 1024u);
            for (uint32_t u = 0u; u < 256u; ++u) ti_bl[u] = bl_u[u];
            FENCE_L1();
            // Round `Ti` -> 10b TF32 & compute exact 10b-TF32 `tinv = round10b(Ti * beta_col)` via 1-cycle TTI_INCRWC!
            pf_vec_resume_from_fpu();
            pf_vec_unpack_f32(ti_l1, 16u, 0u);
            pf_vec_unpack_f32(bc_l1, 2u, 128u);
            TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
            pf_sfpu_load_tf32_consts(false);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            TTI_SFPLOAD(6u, 3u, 0u, 128u);
            TTI_SFPLOAD(7u, 3u, 0u, 130u);
            for (uint32_t b = 0u; b < 8u; ++b) {
                TTI_SFPLOAD(0u, 3u, 0u, 0u); pf_sfpu_round_tf32_l0(); TTI_SFPSTORE(0u, 3u, 0u, 0u);
                TTI_SFPMUL(0u, 6u, 9u, 0u, 0u); pf_sfpu_round_tf32_l0(); TTI_SFPSTORE(0u, 3u, 0u, 64u);
                TTI_SFPLOAD(0u, 3u, 0u, 2u); pf_sfpu_round_tf32_l0(); TTI_SFPSTORE(0u, 3u, 0u, 2u);
                TTI_SFPMUL(0u, 7u, 9u, 0u, 0u); pf_sfpu_round_tf32_l0(); TTI_SFPSTORE(0u, 3u, 0u, 66u);
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            TTI_SFPLOAD(6u, 3u, 0u, 132u);
            TTI_SFPLOAD(7u, 3u, 0u, 134u);
            for (uint32_t b = 0u; b < 8u; ++b) {
                TTI_SFPLOAD(0u, 3u, 0u, 32u); pf_sfpu_round_tf32_l0(); TTI_SFPSTORE(0u, 3u, 0u, 32u);
                TTI_SFPMUL(0u, 6u, 9u, 0u, 0u); pf_sfpu_round_tf32_l0(); TTI_SFPSTORE(0u, 3u, 0u, 96u);
                TTI_SFPLOAD(0u, 3u, 0u, 34u); pf_sfpu_round_tf32_l0(); TTI_SFPSTORE(0u, 3u, 0u, 34u);
                TTI_SFPMUL(0u, 7u, 9u, 0u, 0u); pf_sfpu_round_tf32_l0(); TTI_SFPSTORE(0u, 3u, 0u, 98u);
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            pf_vec_pack(0u, 16u, ti_l1);
            pf_vec_pack(64u, 16u, out_l1 + 64u); // exact FP32 tinv!
            wait_tensix(WAIT_PACK);
            FENCE();

            // 3e. Fused `W = round10b(Ti @ bk)` ping-ponging Dst[0..31] / Dst[32..63] (FPU overlaps SFPU+PACK!)
            pf_tf32_resume_from_vec(32u);
            pf_sfpu_load_tf32_consts(false);
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
            tensix_instruction(TT_OP_SETDMAREG(0u, 16u, 0u, 0u));
            tensix_instruction(TT_OP_SETDMAREG(0u, 2u, 0u, 1u));
            tensix_instruction(TT_OP_WRCFG(0u, 0u, 65u));
            pf_set_base_pipelined(L1Base::Unpack1, ti_l1);
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t d = (k & 1u) * 32u;
                if (k >= 2u) TTI_STALLWAIT(STALL_MATH, WAIT_SFPU | WAIT_PACK);
                else if (k == 1u) TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
                if (d == 0u) { TTI_ZEROACC(1u, 1u, 0u, 0u, 0u); TTI_ZEROACC(1u, 1u, 0u, 0u, 1u); }
                else         { TTI_ZEROACC(1u, 1u, 0u, 0u, 2u); TTI_ZEROACC(1u, 1u, 0u, 0u, 3u); }
                TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
                pf_set_base_pipelined(L1Base::Unpack0, bk_l1 + k * 2048u);
                TTI_NOP; TTI_NOP; TTI_NOP;
                TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
                TTI_SETADC(2u, 0u, 1u, 0u);
                for (uint32_t kt = 0u; kt < 2u; ++kt) {
                    TTI_UNPACR(0u, 1u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    if (d == 0u) {
                        TTI_REPLAY(24u, 4u, 0u, 0u);
                        TTI_REPLAY(24u, 4u, 0u, 0u);
                        TTI_REPLAY(28u, 4u, 0u, 0u);
                    } else {
                        for (uint32_t p = 0u; p < 2u; ++p) {
                            TTI_MVMUL(0u, 0u, 3u, 32u); TTI_MVMUL(0u, 0u, 3u, 40u);
                            TTI_MVMUL(0u, 0u, 3u, 48u); TTI_MVMUL(0u, 0u, 4u, 56u);
                        }
                        TTI_MVMUL(0u, 0u, 3u, 32u); TTI_MVMUL(0u, 0u, 3u, 40u);
                        TTI_MVMUL(0u, 0u, 3u, 48u); TTI_MVMUL(3u, 0u, 7u, 56u);
                    }
                }
                TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                for (uint32_t b = 0u; b < 8u; ++b) {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d));      pf_sfpu_round_tf32_l0(); tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d));
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d + 2u)); pf_sfpu_round_tf32_l0(); tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d + 2u));
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                pf_vec_pack(d, 8u, out_l1 + 64u + 6144u + k * 2048u);
            }
            wait_tensix(WAIT_PACK);
            FENCE();
            const uint32_t tv3 = wall_clock_lo();
            noc_write_chunked_on(NOC1_BASE, g_cfg.dram_noc1[dch], dst_addr, out_l1, kGdnWyBlkBytes, wr_id,
                                 (w + wr_cnt) & 3u);
            const uint32_t tv4 = wall_clock_lo();
            if (g_cfg.is_root) {
                g_gdn_diag.c_diff_sm += tv1 - tv0;
                g_gdn_diag.c_qkbk += tv2 - tv1;
                g_gdn_diag.c_inv_w += tv3 - tv2;
                g_gdn_diag.c_wr += tv4 - tv3;
            }
            ++wr_cnt;
        }
    }
    noc_wait_id(NOC1_BASE, ID_OUT_WR);
    noc_wait_id(NOC1_BASE, ID_OUT_WR - 1u);
    pf_sync_chip();
}

} // namespace q38pf
