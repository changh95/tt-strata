// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// 32-Block (128 KV Tokens = 8 Slabs) Hardware-Transpose + HiFi3-MVMUL 6-Head BFP8 QSA Engine:
// - Amortizes setup, softmax, and o_acc across 32 blocks (only 5 batches for 146 blks on 8x4 8K/32K!)
// - 4-stage full 32-block async DRAM prefetch (IDs 0..3) overlapped behind K-dot, Softmax, V-acc, O-rescale!
// - Hardware BF16 PACR of P[8][8][16] (ZERO scalar f32->bf16 on BRISC!) + REPLAY(16, 15) HiFi3!
#pragma once

#include "qwen38_bm_qsa_sfpu.h"

namespace q38bm {

// Issue up to `lim_c` (<= 8) async BFP8 KV block reads on `id` into `raw_batch + rd_sent * blk_bytes`!
[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_mm32_issue_raw(uint32_t kv_rd_noc, uint32_t dram_u, const uint16_t *blks,
                                                    uint32_t b0, uint32_t nb, uint32_t raw_batch, uint32_t &rd_sent,
                                                    uint32_t lim_c, uint32_t id) {
    const uint32_t lim = (rd_sent + lim_c < nb) ? (rd_sent + lim_c) : nb;
    for (; rd_sent < lim; ++rd_sent) {
        const uint32_t blk = blks[b0 + rd_sent];
        noc_read_async_on(kv_rd_noc, g_cfg.dram_coord[blk & 7u], dram_u + (blk >> 3) * TT_Q38_KV_BFP8_BLK_BYTES,
                          raw_batch + rd_sent * TT_Q38_KV_BFP8_BLK_BYTES, TT_Q38_KV_BFP8_BLK_BYTES, id);
    }
}

// Pack `Q[6 heads][256 FP32]` (* 1/16) -> `q_tiled[16 K-tiles][8 rows][16 cols]` BF16 via SFPU + record HiFi2 REPLAYs!
[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_mm32_init_token(uint32_t q_tok_l1, uint32_t q_tiled_l1,
                                                                          uint32_t q_bf16_tmp) {
    sfpu_setup_f32(true);
    sfpu_unpack_f32(q_tok_l1, 24u, 0u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    sfpu_load_f32_imm<1u>(0.0625f);
    for (uint32_t r = 0u; r < 96u; r += 2u) {
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r));
        TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r));
    }
    sfpu_pack_blocks(0u, 24u, q_bf16_tmp);
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
    const auto *qs = (const uint32_t *)q_bf16_tmp;
    auto *qd = (uint32_t *)q_tiled_l1;
    for (uint32_t k = 0u; k < 16u; ++k) {
        for (uint32_t h = 0u; h < 6u; ++h) {
            const uint32_t *src = qs + (h * 16u + k) * 8u;
            uint32_t *dst = qd + (k * 8u + h) * 8u;
            for (uint32_t w = 0u; w < 8u; ++w)
                dst[w] = src[w];
        }
        uint32_t *z = qd + (k * 8u + 6u) * 8u;
        for (uint32_t w = 0u; w < 16u; ++w)
            z[w] = 0u;
    }
    FENCE_L1();
    invalidate_mvmul_cfg();
    g_mvmul_cfg.replay_dirty = true;
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    TTI_SETC16(14u, 0x0810u); // AddrMod 2: SrcA += 16, SrcB += 8
    PHYS_WR32(TENSIX_INST_BASE, TT_OP_REPLAY(0u, 8u, 0u, 1u));
    for (uint32_t t = 0u; t < 4u; ++t) {
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_MOVA2D(0u, t * 16u + 0u, 0u, 2u, t * 8u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_MOVA2D(0u, t * 16u + 8u, 0u, 2u, 128u + t * 8u));
    }
    PHYS_WR32(TENSIX_INST_BASE, TT_OP_REPLAY(8u, 8u, 0u, 1u));
    for (uint32_t t = 0u; t < 4u; ++t) {
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_MOVA2D(0u, t * 16u + 0u, 0u, 2u, 256u + t * 8u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_MOVA2D(0u, t * 16u + 8u, 0u, 2u, 384u + t * 8u));
    }
    // Slots 16..30 (15 insns): Row8 HiFi3 4-K-tile MVMUL (exact for BF16 SrcB x BF16 SrcA!).
    PHYS_WR32(TENSIX_INST_BASE, TT_OP_REPLAY(16u, 15u, 0u, 1u));
    PHYS_WR32(TENSIX_INST_BASE, TT_OP_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u));
    PHYS_WR32(TENSIX_INST_BASE, TT_OP_INCADCZW(1u, 0u, 0u, 0u, 4u));
    PHYS_WR32(TENSIX_INST_BASE, TT_OP_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u));
    for (uint32_t ph = 0u; ph < 3u; ++ph) {
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_MVMUL(0u, 0u, 2u, 0u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_MVMUL(0u, 0u, 2u, 8u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_MVMUL(0u, 0u, 2u, 0u));
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_MVMUL((ph == 2u) ? 3u : 0u, 0u, (ph == 2u) ? 7u : 4u, 8u));
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_mm32_tr_4blks(uint32_t raw_base, uint32_t half_off, uint32_t nb_k,
                                                                        uint32_t dst_base, bool is_v, uint32_t slot, bool wait_pack_before) {
    const uint32_t d_off = slot ? 256u : 0u;
    const uint32_t rep_st = slot ? 8u : 0u;
    if (wait_pack_before)
        TTI_STALLWAIT(STALL_MATH, WAIT_PACK);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    if (nb_k < 4u) {
        if (!wait_pack_before && slot == 0u)
            TTI_STALLWAIT(STALL_MATH, WAIT_PACK);
        for (uint32_t g = 0u; g < 16u; ++g)
            tensix_instruction(TT_OP_ZEROACC(1u, 0u, 0u, 0u, (slot ? 16u : 0u) + g));
    }
    for (uint32_t b4 = 0u; b4 < nb_k; ++b4) {
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
        set_base_pipelined(L1Base::Unpack0, raw_base + b4 * TT_Q38_KV_BFP8_BLK_BYTES + half_off);
        TTI_NOP; TTI_NOP; TTI_NOP;
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADC(1u, 1u, 1u, 0u);
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        tensix_instruction(TT_OP_REPLAY(rep_st, 8u, 0u, 0u));
        TTI_CLEARDVALID(1u, 0u);
        if (b4 + 1u < nb_k) {
            for (uint32_t k = 0u; k < 4u; ++k)
                TTI_INCRWC(0u, 8u, 0u, 0u);
        }
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    const uint32_t d_stride = is_v ? 4096u : 512u;
    for (uint32_t h = 0u; h < 2u; ++h) {
        if (h == 0u) TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON | STALL_PACK, WAIT_FPU | WAIT_PACK);
        else TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_PACK);
        set_base_pipelined(L1Base::Pack, dst_base + h * 8u * d_stride);
        TTI_NOP; TTI_NOP; TTI_NOP;
        TTI_SETADCZW(4u, 0u, 0u, 0u, 0u, 15u);
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, d_off + (h ? 128u : 0u)));
        for (uint32_t d = 0u; d < 8u; ++d) {
            TTI_PACR(0u, 0u, 1u, 1u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 1u, 1u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 1u, 1u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 0u);
            if (d == 7u) TTI_PACR(0u, 0u, 1u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
            else if (is_v) TTI_PACR(0u, 0u, 1u, 3u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
            else TTI_PACR(0u, 0u, 1u, 0u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 0u);
        }
    }
}

// SFPU online rescale: o_acc_tmp[d][h][0..15] = o_acc_tmp[d][h] * o_sc[h] + delta_o[d][h] (heads 0..5 -> LREG4/5/6!).
[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_mm32_o_rescale(uint32_t sc_l1, uint32_t delta_l1,
                                                                         uint32_t o_acc_tmp, const float o_sc[6]) {
    auto *os_b = (float *)sc_l1;
    for (uint32_t h = 0u; h < 6u; ++h)
        for (uint32_t c = 0u; c < 16u; ++c)
            os_b[h * 16u + c] = o_sc[h];
    for (uint32_t w = 6u * 16u; w < 8u * 16u; ++w)
        os_b[w] = 0.0f;
    FENCE_L1();
    sfpu_setup_f32(false);
    sfpu_unpack_f32(sc_l1, 2u, 128u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    TTI_SFPLOAD(4u, 3u, 0u, 128u); // rows 0..3 (even & odd cols)
    TTI_SFPLOAD(5u, 3u, 0u, 132u); // rows 4..7 (even & odd cols)
    TTI_STALLWAIT(STALL_UNPACK, WAIT_SFPU);
    sfpu_unpack_f32(delta_l1, 32u, 0u);
    wait_tensix(WAIT_UNPACK0);
    sfpu_unpack_f32(o_acc_tmp, 32u, 128u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    for (uint32_t d = 0u; d < 16u; ++d) {
        for (uint32_t eo = 0u; eo <= 6u; eo += 2u) {
            const uint32_t sc_r = (eo < 4u) ? 4u : 5u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d * 8u + eo));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 128u + d * 8u + eo));
            tensix_instruction(TT_OP_SFPMAD(1u, sc_r, 0u, 0u, 0u));
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d * 8u + eo));
        }
    }
    sfpu_pack_blocks(0u, 32u, o_acc_tmp);
}

// Repack [16 D-tiles][8 rows][16 FP32] -> BmQsaPart o_part_l1[6][256 FP32] ONCE per token!
[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_mm32_repack_o(uint32_t o_acc_tmp, uint32_t o_part_l1) {
    constexpr uint32_t kPartB = sizeof(BmQsaPart);
    const auto *acc = (const uint32_t *)o_acc_tmp;
    for (uint32_t h = 0u; h < 6u; ++h) {
        auto *dst = (uint32_t *)(o_part_l1 + h * kPartB + 16u);
        for (uint32_t d = 0u; d < 16u; ++d) {
            const uint32_t *a = acc + (d * 8u + h) * 16u;
            for (uint32_t c = 0u; c < 16u; ++c)
                dst[d * 16u + c] = a[c];
        }
    }
    FENCE_L1();
}

// Shared hardware phase setup for mm32 (0=Dst16b transpose, 1=K-dot HiFi3, 2=V-acc HiFi3).
[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_mm32_setup_phase_os(uint32_t phase, uint32_t n_sl,
                                                                              uint32_t u1_addr) {
    const uint32_t bfp8 = uint32_t(DataFormat::BFP8), bf16 = uint32_t(DataFormat::BF16), fp32 = uint32_t(DataFormat::FP32);
    if (phase == 0u) {
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
        cfg(1u, (bfp8 << 17) | (bf16 << 21) | (bf16 << 25));
        cfg(18u, 0u);
        cfg(70u, 0x00000551u);
        cfg(12u, 32u << 16);
        cfg(13u, 32u * 32u);
        cfg(15u, 4096u);
        cfg(64u, (16u << 16) | 0x10u | bfp8);
        cfg(65u, (4u << 16) | 16u);
        cfg(72u, bfp8);
        cfg(73u, 0x03u);
        cfg(86u, (16u << 16) | 16u);
        TTI_SETC16(5u, 4u);
        TTI_SETC16(37u, 0x2001u);
        TTI_SETC16(38u, 0x1000u);
        TTI_SETC16(39u, 0xA820u);
        TTI_SETC16(40u, 0x6001u);
        (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
        TTI_DMANOP;
        TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCZW(7u, 0u, 0u, 0u, 0u, 15u);
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_SETADCXX(1u, 1023u, 0u));
        TTI_SETADCXX(4u, 15u, 0u);
        return;
    }
    if (phase == 1u) {
        cfg(13u, 0u);
        cfg(15u, 0u);
        TTI_SETC16(37u, 0x0000u);
        TTI_SETC16(38u, 0x0004u);
        TTI_SETC16(39u, 0x0820u);
        TTI_SETC16(40u, 0x0000u);
        cfg(18u, 1u);
    } else {
        cfg(73u, 0x03u);
        cfg(86u, (16u << 16) | 16u);
    }
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    cfg(70u, 0x00000001u);
    cfg(12u, 64u << 16);
    cfg(64u, (16u << 16) | 0x10u | bf16);
    cfg(65u, ((phase == 1u ? 16u : n_sl) << 16) | 16u);
    cfg(72u, (phase == 1u) ? (bf16 | (1u << 8)) : bf16);
    cfg(112u, (512u << 16) | 0x10u | bf16);
    set_base_cfg(L1Base::Unpack1, u1_addr);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 112u * 4u);
    if (phase == 2u) {
        TTI_SETC16(5u, 4u);
        TTI_SETADCXX(1u, 1023u, 0u);
    }
    TTI_DMANOP;
    TTI_SETADCXX(2u, 511u, 0u);
    TTI_SETADC(1u, 0u, 2u, 0u);
    TTI_SETADC(1u, 1u, 1u, 0u);
    TTI_SETADC(4u, 0u, 1u, 0u);
}

// Tail `n_sl % 4` (1..3 slabs) HiFi3 MVMUL for final non-32-block V-acc batch!
[[gnu::noinline, gnu::optimize("Os")]] static void bm_qsa_mm32_vacc_tail_os(uint32_t tail) {
    if (tail >= 2u) {
        TTI_SETADCXX(1u, 511u, 0u);
        TTI_SETADCXX(2u, 255u, 0u);
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_INCADCZW(1u, 0u, 0u, 0u, 2u);
        TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        for (uint32_t ph = 0u; ph < 3u; ++ph) {
            TTI_MVMUL(0u, 0u, 2u, 0u);
            tensix_instruction(TT_OP_MVMUL((ph == 2u) ? 3u : 0u, 0u, (ph == 2u) ? 7u : 4u, 8u));
        }
    }
    if (tail & 1u) {
        TTI_SETADCXX(1u, 255u, 0u);
        tensix_instruction(TT_OP_SETADCXX(2u, (tail == 3u) ? 383u : 127u, (tail == 3u) ? 256u : 0u));
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        // Alternate Dst[0..7] -> Dst[8..15] -> Dst[0..7] so back-to-back HiFi3 phases NEVER hit a same-Dst RAW hazard!
        TTI_MVMUL(0u, 0u, 4u, 0u);
        TTI_MVMUL(0u, 0u, 4u, 8u);
        TTI_MVMUL(3u, 0u, 7u, 0u);
    }
    TTI_SETADCXX(1u, 1023u, 0u);
    TTI_SETADCXX(2u, 511u, 0u);
}

// Hot -O2 online Softmax across `n_kv = nb * 4` (<=128) scores + hardware BF16 PACR to `p_l1`!
[[gnu::noinline]] static void bm_qsa_mm32_softmax_o2(uint32_t sc_l1, uint32_t p_l1, uint32_t n_sl, uint32_t n_kv,
                                                     float mh[6], float lh[6], float o_sc[6]) {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const auto *sf = (const float *)sc_l1;
    auto *rm_b = (float *)(sc_l1 + 4096u);
    for (uint32_t h = 0u; h < 6u; ++h) {
        float mb = -1e30f;
        for (uint32_t sl = 0u; sl < n_sl; ++sl) {
            const float *r = sf + sl * 128u + h * 16u;
            const uint32_t lim = (n_kv - sl * 16u < 16u) ? (n_kv - sl * 16u) : 16u;
            for (uint32_t j = 0u; j < lim; j += 4u) {
                const float v0 = r[j], v1 = r[j + 1u], v2 = r[j + 2u], v3 = r[j + 3u];
                const float m01 = (v0 > v1) ? v0 : v1, m23 = (v2 > v3) ? v2 : v3;
                const float m03 = (m01 > m23) ? m01 : m23;
                if (m03 > mb) mb = m03;
            }
        }
        float ref_m;
        if (lh[h] == 0.0f) { mh[h] = mb; ref_m = mb; o_sc[h] = 0.0f; }
        else if (mb > mh[h]) { const float om = mh[h]; mh[h] = mb; ref_m = mb; o_sc[h] = q38_expf(om - mb); }
        else { ref_m = mh[h]; o_sc[h] = 1.0f; }
        const float nrm = -ref_m;
        for (uint32_t c = 0u; c < 16u; ++c) rm_b[h * 16u + c] = nrm;
    }
    for (uint32_t w = 6u * 16u; w < 8u * 16u; ++w) rm_b[w] = 0.0f;
    FENCE_L1();
    sfpu_setup_f32(false);
    sfpu_unpack_f32(sc_l1, n_sl * 2u, 0u);
    wait_tensix(WAIT_UNPACK0);
    sfpu_unpack_f32(sc_l1 + 4096u, 2u, 64u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    for (uint32_t eo = 0u; eo <= 6u; eo += 2u) {
        tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, 64u + eo));
        for (uint32_t sl = 0u; sl < n_sl; ++sl) {
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, sl * 8u + eo));
            TTI_SFPADD(10u, 0u, 7u, 0u, 0u);
            sfpu_exp_neg_lreg0();
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, sl * 8u + eo));
        }
    }
    sfpu_pack_blocks(0u, n_sl * 2u, sc_l1);
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (bf16 << 25) | (1u << 29));
    cfg(70u, 0x00000551u);
    cfg(12u, 32u << 16);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 70u * 4u);
    sfpu_pack_blocks_async(0u, n_sl * 2u, p_l1);
    for (uint32_t h = 0u; h < 6u; ++h) {
        float sum_w = lh[h] * o_sc[h];
        for (uint32_t sl = 0u; sl < n_sl; ++sl) {
            const float *r = sf + sl * 128u + h * 16u;
            const uint32_t lim = (n_kv - sl * 16u < 16u) ? (n_kv - sl * 16u) : 16u;
            for (uint32_t j = 0u; j < lim; j += 4u)
                sum_w += (r[j] + r[j + 1u]) + (r[j + 2u] + r[j + 3u]);
        }
        lh[h] = sum_w;
    }
    wait_tensix(WAIT_PACK);
    FENCE();
    if ((n_kv & 15u) != 0u) {
        auto *pb_last = (uint16_t *)(p_l1 + (n_sl - 1u) * 256u);
        for (uint32_t h = 0u; h < 8u; ++h)
            for (uint32_t j = n_kv & 15u; j < 16u; ++j)
                pb_last[h * 16u + j] = 0u;
        FENCE_L1();
    }
}

// Run 1..32 BFP8 blocks (`4..128` KV tokens = `1..8` slabs!) with 4-stage full 32-blk DRAM prefetch behind K/SM/V/O!
[[gnu::noinline, gnu::optimize("Os")]] static void
bm_qsa_mm32_run_tok(uint32_t dram_u, const uint16_t *blks, uint32_t n_blks, uint32_t q_tok_l1, uint32_t o_part_l1,
                    uint32_t kv_rd_noc, float mh[6], float lh[6]) {
    const uint32_t raw_batch = TT_BM_L1_SCRATCH_ADDR + 0x0A000u; // 69.6 KB [0x0A000..0x1B000) < 0x24000 rx_tok_blks!
    const uint32_t kt_l1 = TT_BM_L1_W_STAGE_ADDR;                // 64 KB   [0x00000..0x10000) (reused as delta_o!)
    const uint32_t vt_l1 = TT_BM_L1_W_PREFETCH_ADDR;             // 64 KB   [0x00000..0x10000) (16 d x 8 sl x 512 B)
    const uint32_t q_tiled = TT_BM_L1_W_STAGE_ADDR + 0x12000u;   // 4 KB
    const uint32_t p_l1 = TT_BM_L1_W_STAGE_ADDR + 0x13000u;      // 2 KB    (8 sl x 256 B)
    const uint32_t sc_l1 = TT_BM_L1_W_STAGE_ADDR + 0x13800u;     // 4.5 KB  (8 sl x 512 B + 512 B rm_b)
    const uint32_t o_acc_tmp = TT_BM_L1_W_STAGE_ADDR + 0x14C00u; // 8 KB    [0x14C00..0x16C00)

    // Prefetch first 8 blocks overlapped behind Q pack + REPLAY init!
    uint32_t nxt_sent = 0u;
    const uint32_t nb_first = (n_blks < 32u) ? n_blks : 32u;
    bm_qsa_mm32_issue_raw(kv_rd_noc, dram_u, blks, 0u, nb_first, raw_batch, nxt_sent, 8u, 0u);
    bm_qsa_mm32_init_token(q_tok_l1, q_tiled, sc_l1);

    for (uint32_t b0 = 0u; b0 < n_blks; b0 += 32u) {
        const uint32_t nb = (n_blks - b0 < 32u) ? (n_blks - b0) : 32u;
        const uint32_t n_sl = (nb + 3u) >> 2;
        const bool has_nxt = (b0 + nb < n_blks);
        const uint32_t nxt_nb = has_nxt ? ((n_blks - (b0 + nb) < 32u) ? (n_blks - (b0 + nb)) : 32u) : 0u;

        // 1. Hardware Dst16b BFP8->BF16 transpose of up to 8 slabs (32 blocks = 128 KV tokens)!
        bm_qsa_mm32_setup_phase_os(0u, n_sl, 0u);

        uint32_t cur_sent = nxt_sent;
        // On b0==0, chunks 1..3 aren't prefetched yet; issue chunk 1 right now (b0>0 already prefetched ALL 4 chunks!).
        if (cur_sent < nb)
            bm_qsa_mm32_issue_raw(kv_rd_noc, dram_u, blks, b0, nb, raw_batch, cur_sent, 8u, cur_sent >> 3);
        for (uint32_t sl = 0u; sl < n_sl; ++sl) {
            if ((sl & 1u) == 0u) {
                noc_wait_id(kv_rd_noc, sl >> 1);
                FENCE();
                if (cur_sent < nb)
                    bm_qsa_mm32_issue_raw(kv_rd_noc, dram_u, blks, b0, nb, raw_batch, cur_sent, 8u, cur_sent >> 3);
            }
            const uint32_t nb_k = (nb - sl * 4u < 4u) ? (nb - sl * 4u) : 4u;
            const uint32_t rbase = raw_batch + sl * 4u * TT_Q38_KV_BFP8_BLK_BYTES;
            bm_qsa_mm32_tr_4blks(rbase, 0u, nb_k, kt_l1 + sl * 8192u, false, 0u, true);
            bm_qsa_mm32_tr_4blks(rbase, TT_Q38_KV_BFP8_HALF_BYTES, nb_k, vt_l1 + sl * 512u, true, 1u, false);
        }

        // raw_batch is 100% dead after WAIT_UNPACK0 -> pace ALL 4 chunks (<=32 blks) of NEXT batch across K/SM/V/O!
        wait_tensix(WAIT_UNPACK0);
        nxt_sent = 0u;
        if (has_nxt)
            bm_qsa_mm32_issue_raw(kv_rd_noc, dram_u, blks, b0 + nb, nxt_nb, raw_batch, nxt_sent, 8u, 0u);
        wait_tensix(WAIT_PACK | WAIT_FPU);

        // 2. K-dot: `[8 rows, 256] x [256, 16]` HiFi3 MVMUL across all n_sl slabs!
        bm_qsa_mm32_setup_phase_os(1u, n_sl, q_tiled);
        for (uint32_t sl = 0u; sl < n_sl; ++sl) {
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK);
            set_base_pipelined(L1Base::Unpack0, kt_l1 + sl * 8192u);
            set_base_pipelined(L1Base::Pack, sc_l1 + sl * 512u);
            TTI_NOP; TTI_NOP; TTI_NOP;
            TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
            TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 10u);
            TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
            TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            for (uint32_t g = 0u; g < 4u; ++g)
                TTI_REPLAY(16u, 15u, 0u, 0u);
            TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
            sfpu_fold_rows(false);
            TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
        }
        if (has_nxt && nxt_sent < nxt_nb)
            bm_qsa_mm32_issue_raw(kv_rd_noc, dram_u, blks, b0 + nb, nxt_nb, raw_batch, nxt_sent, 8u, 1u);
        wait_tensix(WAIT_PACK);
        FENCE();

        // 3. Online Softmax across all `n_kv = nb * 4` tokens (<=128) + hardware BF16 PACR directly to `p_l1`!
        float o_sc[6];
        bm_qsa_mm32_softmax_o2(sc_l1, p_l1, n_sl, nb * 4u, mh, lh, o_sc);
        if (has_nxt && nxt_sent < nxt_nb)
            bm_qsa_mm32_issue_raw(kv_rd_noc, dram_u, blks, b0 + nb, nxt_nb, raw_batch, nxt_sent, 8u, 2u);

        // 4. V-acc: 16 D-tiles of `[8 rows, n_sl*16] x [n_sl*16, 16]` HiFi3 MVMUL -> o_acc_tmp (or kt_l1 delta_o)!
        const uint32_t out_base = (b0 == 0u) ? o_acc_tmp : kt_l1;
        bm_qsa_mm32_setup_phase_os(2u, n_sl, p_l1);
        const uint32_t full4 = n_sl & ~3u, tail = n_sl & 3u;
        for (uint32_t d = 0u; d < 16u; ++d) {
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK);
            set_base_pipelined(L1Base::Unpack0, vt_l1 + d * 4096u);
            set_base_pipelined(L1Base::Pack, out_base + d * 512u);
            TTI_NOP; TTI_NOP; TTI_NOP;
            TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
            TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 10u);
            TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
            TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            for (uint32_t k = 0u; k < full4; k += 4u)
                TTI_REPLAY(16u, 15u, 0u, 0u);
            if (tail != 0u)
                bm_qsa_mm32_vacc_tail_os(tail);
            TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
            sfpu_fold_rows(false);
            TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
        }
        if (has_nxt && nxt_sent < nxt_nb)
            bm_qsa_mm32_issue_raw(kv_rd_noc, dram_u, blks, b0 + nb, nxt_nb, raw_batch, nxt_sent, 8u, 3u);
        wait_tensix(WAIT_PACK);
        if (b0 > 0u)
            bm_qsa_mm32_o_rescale(sc_l1, kt_l1, o_acc_tmp, o_sc);
        FENCE();
    }
    TTI_SETADC(1u, 0u, 2u, 0u);
    invalidate_mvmul_cfg();
    bm_qsa_mm32_repack_o(o_acc_tmp, o_part_l1);
}

} // namespace q38bm
