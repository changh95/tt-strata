// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Co-Resident 3-TRISC GDN Chunked WY Recurrence (`TT_MM_TRISC_GDN_REC`):
// Executes ONE complete C=32 chunk (`U=tinv@V`, `WS=W@S_rd`, `Delta=round9b(U-WS)`,
// `O=Qd@S_rd+A@Delta`, `dS=Kd^T@Delta`, `S=S*alpha+dS`, `S_rd=round9b(S)`) on TRISC0/1/2 at 1-cycle TTI speed,
// leaving BRISC free to prefetch/multicast chunk `ck+1`'s 57.4 KB WY packet concurrently!
#pragma once

#ifdef TT_MM_Q27_LAYOUT

#if TT_TRISC_INDEX == 0

[[gnu::noinline, gnu::optimize("Os")]] static void gdn_u0_cfg_bf16_trisc0() {
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    unpack_cfg(64u, (16u << 16) | 0x10u | bf16);
    unpack_cfg(72u, bf16);
    unpack_cfg(73u, 0x03u);
    unpack_cfg(86u, (16u << 16) | 16u);
    TTI_NOP; TTI_NOP; TTI_NOP;
    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 255u, 0u);
    TTI_SETADCXX(2u, 511u, 0u); // 32 * 16 - 1
}

[[gnu::noinline, gnu::optimize("Os")]] static void gdn_u0_cfg_tf32_trisc0() {
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
    const uint32_t fp32 = uint32_t(DataFormat::FP32), tf32 = uint32_t(DataFormat::TF32);
    unpack_cfg(64u, (16u << 16) | 0x10u | fp32);
    unpack_cfg(72u, tf32);
    unpack_cfg(73u, 0x03u);
    unpack_cfg(86u, (16u << 16) | 16u);
    TTI_NOP; TTI_NOP; TTI_NOP;
    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 255u, 0u);
    TTI_SETADCXX(2u, 511u, 0u);
}

[[gnu::noinline, gnu::optimize("Os")]] static void gdn_u0_cfg_f32_trisc0() {
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    unpack_cfg(64u, (64u << 16) | 0x10u | fp32);
    unpack_cfg(65u, 1u);
    unpack_cfg(72u, fp32 | (1u << 11));
    unpack_cfg(73u, 0x11u);
    unpack_cfg(86u, (64u << 16) | 64u);
    TTI_NOP; TTI_NOP; TTI_NOP;
    TTI_SETC16(5u, 0u);
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
}

static inline void gdn_fpu_mm_trisc0(uint32_t a_l1, uint32_t b_l1, uint32_t k_tiles) {
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
    tensix_instruction(TT_OP_SETDMAREG(0u, 16u, 0u, 0u));
    tensix_instruction(TT_OP_SETDMAREG(0u, k_tiles, 0u, 1u));
    TTI_WRCFG(0u, 0u, 65u);
    set_base_pipelined(L1Base::Unpack0, b_l1);
    set_base_pipelined(L1Base::Unpack1, a_l1);
    TTI_NOP; TTI_NOP; TTI_NOP;
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADC(2u, 0u, 1u, 0u);
    for (uint32_t k = 0u; k < k_tiles; ++k) {
        TTI_UNPACR(0u, 1u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void gdn_u1_set_bf16_trisc0(bool is_bf16) {
    unpack_take(TT_MM_SEM_HALF_FREE); // Strict TRISC1 FPU-idle handshake before mutating shared cfg(1u)!
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_PACK);
    const uint32_t bf16 = uint32_t(DataFormat::BF16), fp32 = uint32_t(DataFormat::FP32), tf32 = uint32_t(DataFormat::TF32);
    const uint32_t sbf = is_bf16 ? bf16 : tf32;
    unpack_cfg(1u, (tf32 << 17) | (sbf << 21) | (fp32 << 25) | (1u << 29));
    unpack_cfg(112u, (512u << 16) | 0x10u | (is_bf16 ? bf16 : fp32));
    unpack_cfg(120u, sbf);
    TTI_NOP; TTI_NOP; TTI_NOP;
}

static void run_gdn_rec_trisc0(uint32_t cur_wy, uint32_t v_bf_ck, uint32_t work_base) {
    const uint32_t s_l1 = work_base, ds_l1 = work_base + 0x2000u, s_rd_l1 = work_base + 0x4000u;
    const uint32_t del_l1 = work_base + 0x6000u;
    const uint32_t tinv = cur_wy + 64u, amat = tinv + 4096u, wt = amat + 2048u;
    const uint32_t qdt = wt + 16384u, kdt = qdt + 8192u;

    // Phase 1+2 (FUSED in Dst!): U = tinv@V(BF16->TF32) -> Dst[0..31], WS = W@S_rd(FP32->TF32) -> Dst[64..95]!
    gdn_u0_cfg_bf16_trisc0();
    gdn_fpu_mm_trisc0(tinv, v_bf_ck, 2u);
    gdn_u0_cfg_tf32_trisc0();
    gdn_fpu_mm_trisc0(wt, s_rd_l1, 8u);
    // Phase 3a: Qd@S_rd (8 K-tiles) starts IMMEDIATELY while TRISC2 packs Delta! Only A@Delta waits for Delta in L1!
    gdn_u1_set_bf16_trisc0(true);
    gdn_fpu_mm_trisc0(qdt, s_rd_l1, 8u);
    unpack_take(TT_MM_SEM_LOADED);
    gdn_fpu_mm_trisc0(amat, del_l1, 2u);
    // Phase 3b: dS[0..3] = Kd^T(TF32) @ Delta (exact 3-phase HiFi3, ping-ponging Dst[0..31] / Dst[64..95]!)
    gdn_u1_set_bf16_trisc0(false);
    for (uint32_t q = 0u; q < 4u; ++q)
        gdn_fpu_mm_trisc0(kdt + q * 4096u, del_l1, 2u);
    // Phase 4: Wait both TRISC2 `dS[1]` pack (`SEM_LOADED`) AND TRISC1 `dS[3]` FPU idle (`SEM_HALF_FREE`) so Unpack0-to-Dst never overlaps FPU MVMUL!
    unpack_take(TT_MM_SEM_LOADED);
    unpack_take(TT_MM_SEM_HALF_FREE);
    gdn_u0_cfg_f32_trisc0();
    qsa_unpack_f32_trisc0(s_l1, 16u, 128u);
    qsa_unpack_f32_trisc0(ds_l1, 16u, 192u);
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
    TTI_SEMPOST(TT_MM_SEM_RELOAD);
    unpack_take(TT_MM_SEM_LOADED);
    qsa_unpack_f32_trisc0(s_l1 + 4096u, 16u, 0u);
    qsa_unpack_f32_trisc0(ds_l1 + 4096u, 16u, 64u);
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
    TTI_SEMPOST(TT_MM_SEM_RELOAD);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
}

#elif TT_TRISC_INDEX == 1

static inline void gdn_fpu_hifi3_trisc1(uint32_t k_tiles, uint32_t slot, bool zero_dst, bool post_filled,
                                        bool wait_empty_before, bool hifi3 = true) {
    if (wait_empty_before) {
        TTI_SEMWAIT(STALL_MATH | STALL_SYNC, TT_MM_SEM_EMPTY, 1u);
        TTI_SEMGET(TT_MM_SEM_EMPTY);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    if (zero_dst) {
        if (slot == 0u) {
            TTI_ZEROACC(1u, 1u, 0u, 0u, 0u);
            TTI_ZEROACC(1u, 1u, 0u, 0u, 1u);
        } else {
            TTI_ZEROACC(1u, 1u, 0u, 0u, 4u);
            TTI_ZEROACC(1u, 1u, 0u, 0u, 5u);
        }
    }
    for (uint32_t k = 0u; k < k_tiles; ++k) {
        if (slot == 0u) {
            TTI_REPLAY(0u, 4u, 0u, 0u);
            if (hifi3) TTI_REPLAY(0u, 4u, 0u, 0u);
            TTI_REPLAY(4u, 4u, 0u, 0u);
        } else {
            TTI_REPLAY(8u, 4u, 0u, 0u);
            if (hifi3) TTI_REPLAY(8u, 4u, 0u, 0u);
            TTI_REPLAY(12u, 4u, 0u, 0u);
        }
    }
    if (post_filled) {
        TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
        TTI_SEMPOST(TT_MM_SEM_FILLED);
    }
}

template <uint32_t DB> static inline void gdn_s_upd_half_tti() {
    TTI_SEMWAIT(STALL_SFPU | STALL_SYNC, TT_MM_SEM_RELOAD, 1u);
    TTI_SEMGET(TT_MM_SEM_RELOAD);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    for (uint32_t b = 0u; b < 16u; ++b) {
        TTI_SFPLOAD(0u, 3u, 0u, DB);      TTI_SFPLOAD(1u, 3u, 0u, DB + 64u);
        TTI_SFPMAD(0u, 3u, 1u, 0u, 0u);   TTI_SFPSTORE(0u, 3u, 0u, DB);
        TTI_SFPNOP; TTI_SFPIADD(0u, 4u, 0u, 4u); TTI_SFPAND(0u, 5u, 0u, 1u); TTI_SFPSTORE(0u, 3u, 0u, DB + 64u);
        TTI_SFPLOAD(0u, 3u, 0u, DB + 2u); TTI_SFPLOAD(1u, 3u, 0u, DB + 66u);
        TTI_SFPMAD(0u, 3u, 1u, 0u, 0u);   TTI_SFPSTORE(0u, 3u, 0u, DB + 2u);
        TTI_SFPNOP; TTI_SFPIADD(0u, 4u, 0u, 4u); TTI_SFPAND(0u, 5u, 0u, 1u); TTI_SFPSTORE(0u, 3u, 0u, DB + 66u);
        TTI_INCRWC(0u, 4u, 0u, 0u);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    TTI_SEMPOST(TT_MM_SEM_FILLED);
}

static void run_gdn_rec_trisc1(uint32_t alpha_bits, uint32_t do_rec) {
    if (do_rec) {
        // Record exact 2-phase BF16xBF16 HiFi2 MVMUL macros in slots 0..7 (Dst[0..31]) & 8..15 (Dst[64..95]) via homogeneous MMIO push port (required for REPLAY exec=0)!
        for (uint32_t m = 0u; m < 4u; ++m) {
            const uint32_t db = (m >= 2u) ? 64u : 0u;
            trisc_rec_op(TT_OP_REPLAY(m * 4u, 4u, 0u, 1u));
            for (uint32_t i = 0u; i < 3u; ++i)
                trisc_rec_op(TT_OP_MVMUL(0u, 0u, 3u, db + i * 8u));
            trisc_rec_op(TT_OP_MVMUL((m & 1u) ? 3u : 0u, 0u, (m & 1u) ? 7u : 4u, db + 24u));
        }
    }
    // Phase 1+2 (FUSED in Dst!): U = tinv@V (HiFi3 needed for 10b-TF32 tinv in SrcB!), WS = W@S_rd, Delta = round9b(U - WS)
    gdn_fpu_hifi3_trisc1(2u, 0u, true, false, false, true);
    gdn_fpu_hifi3_trisc1(8u, 8u, true, false, false, true);
    gr_load_imm_u32(4u, 0x00002000u);
    gr_load_imm_u32(5u, 0xFFFFC000u);
    TTI_STALLWAIT(STALL_MATH | STALL_SFPU | STALL_SYNC, WAIT_FPU);
    TTI_SEMPOST(TT_MM_SEM_HALF_FREE); // W@S_rd FPU idle & Pack idle -> safe for TRISC0 cfg(1u) BF16 switch!
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    for (uint32_t b = 0u; b < 8u; ++b) {
        TTI_SFPLOAD(0u, 3u, 0u, 0u); TTI_SFPLOAD(1u, 3u, 0u, 64u); TTI_SFPADD(10u, 0u, 1u, 0u, 2u);
        TTI_SFPNOP; TTI_SFPIADD(0u, 4u, 0u, 4u); TTI_SFPAND(0u, 5u, 0u, 1u); TTI_SFPSTORE(0u, 3u, 0u, 0u);
        TTI_SFPLOAD(0u, 3u, 0u, 2u); TTI_SFPLOAD(1u, 3u, 0u, 66u); TTI_SFPADD(10u, 0u, 1u, 0u, 2u);
        TTI_SFPNOP; TTI_SFPIADD(0u, 4u, 0u, 4u); TTI_SFPAND(0u, 5u, 0u, 1u); TTI_SFPSTORE(0u, 3u, 0u, 2u);
        TTI_INCRWC(0u, 4u, 0u, 0u);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    TTI_SEMPOST(TT_MM_SEM_FILLED); // Delta in Dst[0..31] ready! NO wait -> immediately compute O in Dst[64..95]!
    // Phase 3: ZERO-STALL ping-pong! O -> Dst[64..95], dS[0] -> Dst[0..31], dS[1] -> Dst[64..95], dS[2] -> Dst[0..31], dS[3] -> Dst[64..95]!
    gdn_fpu_hifi3_trisc1(8u, 8u, true, false, false, false);
    gdn_fpu_hifi3_trisc1(2u, 8u, false, true, false, false);
    TTI_SEMPOST(TT_MM_SEM_HALF_FREE); // A@Delta FPU idle -> safe for TRISC0 cfg(1u) TF32 switch!
    for (uint32_t q = 0u; q < 4u; ++q)
        gdn_fpu_hifi3_trisc1(2u, (q & 1u) ? 8u : 0u, true, true, true, true);
    TTI_SEMPOST(TT_MM_SEM_HALF_FREE); // FPU already drained by dS[3] post_filled -> release TRISC0 Phase 4 Unpack-to-Dst!
    // Phase 4: h=0 in Dst[128..255] overlaps dS[2..3] pack; h=1 in Dst[0..127] after dS[3] pack!
    gr_load_imm_u32(3u, alpha_bits);
    TTI_SEMWAIT(STALL_SYNC, TT_MM_SEM_EMPTY, 1u);
    TTI_SEMGET(TT_MM_SEM_EMPTY);
    gdn_s_upd_half_tti<128u>();
    TTI_SEMWAIT(STALL_SYNC, TT_MM_SEM_EMPTY, 1u);
    TTI_SEMGET(TT_MM_SEM_EMPTY);
    gdn_s_upd_half_tti<0u>();
    wait_tensix(WAIT_SFPU | WAIT_FPU);
}

#elif TT_TRISC_INDEX == 2

static inline void gdn_pack_fmt_trisc2(bool bf16) {
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    set_dma_reg(bf16 ? 0x00000551u : 0x00000001u); TTI_WRCFG(0u, 0u, 70u);
    set_dma_reg((bf16 ? 32u : 64u) << 16);         TTI_WRCFG(0u, 0u, 12u);
}

static inline void gdn_pack_step_trisc2(uint32_t dst_row, uint32_t blocks, uint32_t out_l1, bool post_empty,
                                        bool post_loaded) {
    pack_take(TT_MM_SEM_FILLED);
    gr_pack_rows_trisc2(dst_row, blocks, out_l1);
    TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
    if (post_empty) TTI_SEMPOST(TT_MM_SEM_EMPTY);
    if (post_loaded) TTI_SEMPOST(TT_MM_SEM_LOADED);
}

static void run_gdn_rec_trisc2(uint32_t o_ck, uint32_t work_base) {
    const uint32_t s_l1 = work_base, ds_l1 = work_base + 0x2000u, s_rd_l1 = work_base + 0x4000u;
    const uint32_t del_l1 = work_base + 0x6000u;
    // Entry invariant: Packer is in FP32 mode (`0x01`, 64B stride)!
    // Phase 1+2: FP32/TF32 Delta (Dst[0..31]) -> signal EMPTY (frees Dst[0..31] for dS[0]) and LOADED (for A@Delta)!
    gdn_pack_step_trisc2(0u, 8u, del_l1, true, true);
    // Phase 3: BF16 O (Dst[64..95]) -> switch back to FP32 for exact dS[0..3] (alternating Dst[0..31]/[64..95])!
    gdn_pack_fmt_trisc2(true);
    gdn_pack_step_trisc2(64u, 8u, o_ck, true, false);
    gdn_pack_fmt_trisc2(false);
    for (uint32_t q = 0u; q < 4u; ++q)
        gdn_pack_step_trisc2((q & 1u) ? 64u : 0u, 8u, ds_l1 + q * 2048u, true, (q == 1u) || (q == 3u));
    // Phase 4: Exact FP32 S & 9b-TF32 S_rd (h=0 in Dst[128..255], h=1 in Dst[0..127]! Leaves Packer in FP32 mode!)
    pack_take(TT_MM_SEM_FILLED);
    gr_pack_rows_trisc2(128u, 16u, s_l1);
    gr_pack_rows_trisc2(192u, 16u, s_rd_l1);
    pack_take(TT_MM_SEM_FILLED);
    gr_pack_rows_trisc2(0u, 16u, s_l1 + 4096u);
    gr_pack_rows_trisc2(64u, 16u, s_rd_l1 + 4096u);
    wait_tensix(WAIT_PACK);
}

#endif
// Shared across TRISC0/1/2: parallel 8x8 lower-triangular inversion `(I+M_8)^-1` hidden behind BRISC 3c!
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdn_inv8_trisc(uint32_t m_addr, uint32_t out_addr, uint32_t r0c0) {
    const auto *m16 = (const float *)m_addr;
    auto do_one = [&](uint32_t r0, uint32_t c0, float *out8) {
        for (uint32_t i = 0u; i < 8u; ++i) {
            for (uint32_t j = 0u; j < 8u; ++j) {
                float v = 0.0f;
                if (i == j) v = 1.0f;
                else if (j < i) {
                    float s = -m16[(r0 + i) * 16u + (c0 + j)];
                    for (uint32_t k = j + 1u; k < i; ++k)
                        s -= m16[(r0 + i) * 16u + (c0 + k)] * out8[k * 8u + j];
                    v = s;
                }
                out8[i * 8u + j] = v;
            }
        }
    };
    do_one(r0c0 & 0xFFu, (r0c0 >> 8) & 0xFFu, (float *)out_addr);
    if ((r0c0 >> 16) != 0u) do_one(0u, 0u, (float *)(out_addr + 768u));
    FENCE_L1();
}

// Shared across TRISC0/1/2: pure RISC-V L1 parallel route-extraction scan (`t_lo..t_hi` against read-only `head[512]`)!
[[gnu::optimize("O2")]] static void run_moe_ext_trisc(uint32_t tok_rts_l1, uint32_t head_l1, uint32_t out_buf_l1,
                                                      uint32_t t_lo, uint32_t t_hi) {
    const auto *head = (const int16_t *)head_l1;
    auto *out = (uint32_t *)out_buf_l1;
    uint32_t cnt = 0u;
    for (uint32_t t = t_lo; t < t_hi; ++t) {
        const uint32_t base = tok_rts_l1 + t * 48u;
        const auto *ew = (const uint32_t *)base;
        const uint32_t p0 = ew[0], p1 = ew[1], p2 = ew[2], p3 = ew[3], p4 = ew[4];
        const uint32_t e0 = p0 & 0xFFFFu, e1 = p0 >> 16, e2 = p1 & 0xFFFFu, e3 = p1 >> 16;
        const uint32_t e4 = p2 & 0xFFFFu, e5 = p2 >> 16, e6 = p3 & 0xFFFFu, e7 = p3 >> 16;
        const uint32_t e8 = p4 & 0xFFFFu, e9 = p4 >> 16;
        const int32_t h0 = head[e0], h1 = head[e1], h2 = head[e2], h3 = head[e3], h4 = head[e4];
        const int32_t h5 = head[e5], h6 = head[e6], h7 = head[e7], h8 = head[e8], h9 = head[e9];
        if ((h0 & h1 & h2 & h3 & h4 & h5 & h6 & h7 & h8 & h9) < 0) continue;
        const auto *wb = (const uint16_t *)(base + 20u);
        auto emit = [&](uint32_t e, uint32_t k, uint16_t wv) {
            if (cnt < 12286u) {
                const uint32_t idx = 2u + cnt * 2u;
                out[idx] = (t << 4) | k;
                out[idx + 1u] = (e << 16) | uint32_t(wv);
                ++cnt;
            }
        };
        if (h0 >= 0) emit(e0, 0u, wb[0]);
        if (h1 >= 0) emit(e1, 1u, wb[1]);
        if (h2 >= 0) emit(e2, 2u, wb[2]);
        if (h3 >= 0) emit(e3, 3u, wb[3]);
        if (h4 >= 0) emit(e4, 4u, wb[4]);
        if (h5 >= 0) emit(e5, 5u, wb[5]);
        if (h6 >= 0) emit(e6, 6u, wb[6]);
        if (h7 >= 0) emit(e7, 7u, wb[7]);
        if (h8 >= 0) emit(e8, 8u, wb[8]);
        if (h9 >= 0) emit(e9, 9u, wb[9]);
    }
    out[0] = cnt;
    FENCE_L1();
}

// Shared across TRISC0/1/2: 4-CPU parallel BFP8 `x_act -> x_tok` sub-group repack (`sg = 0..3`, `144 B` HW-tr ready)!
[[gnu::optimize("O2")]] static void run_moe_trx_trisc(uint32_t cur_bfp, uint32_t cur_dst, uint32_t n_tok,
                                                      uint32_t sg, uint32_t /*unused*/) {
    for (uint32_t b2 = 0u; b2 < 2u; ++b2) {
        const uint8_t *blk = (const uint8_t *)(cur_bfp + (sg * 2u + b2) * 4352u);
        const uint32_t *bdat = (const uint32_t *)(blk + 256u);
        for (uint32_t fc = 0u; fc < 4u; ++fc) {
            const uint32_t lf = b2 * 4u + fc;
            const uint8_t *fexp = blk + fc * 64u;
            const uint32_t *fdat = bdat + fc * 256u;
            for (uint32_t r = 0u; r < n_tok; ++r) {
                uint8_t *sg_b = (uint8_t *)(cur_dst + r * 576u + sg * 144u);
                sg_b[lf] = fexp[r];
                if (lf == 0u) { ((uint32_t *)(sg_b + 8u))[0] = 0u; ((uint32_t *)(sg_b + 8u))[1] = 0u; }
                uint32_t *dd = (uint32_t *)(sg_b + 16u + lf * 16u);
                const uint32_t *ss = fdat + r * 4u;
                dd[0] = ss[0]; dd[1] = ss[1]; dd[2] = ss[2]; dd[3] = ss[3];
            }
        }
    }
    FENCE_L1();
}

static inline float trisc_bf16_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    __builtin_memcpy(&f, &u, 4u);
    return f;
}

static inline uint16_t trisc_f32_to_bf16(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4u);
    if ((u & 0x7F800000u) == 0x7F800000u) return uint16_t((u >> 16) | ((u & 0xFFFFu) ? 0x0040u : 0u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

static inline float trisc_rsqrtf(float x) {
    uint32_t i;
    __builtin_memcpy(&i, &x, 4u);
    i = 0x5F3759DFu - (i >> 1);
    float y;
    __builtin_memcpy(&y, &i, 4u);
    const float hx = 0.5f * x;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}

static inline void trisc_qsa_norm_rope_f32(float *vec, const uint16_t *nw, uint32_t dim, const float *rope_cs) {
    float sq = 0.0f;
    for (uint32_t d = 0u; d < dim; ++d) sq += vec[d] * vec[d];
    const float inv_dim = (dim == 256u) ? (1.0f / 256.0f) : (1.0f / 128.0f);
    const float ir = trisc_rsqrtf(sq * inv_dim + 1e-6f);
    for (uint32_t d = 0u; d < dim; ++d)
        vec[d] = trisc_bf16_to_f32(trisc_f32_to_bf16(vec[d] * ir * (1.0f + trisc_bf16_to_f32(nw[d]))));
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float c = rope_cs[i], s = rope_cs[32u + i];
        const float x0 = vec[i], x1 = vec[i + 32u];
        vec[i] = x0 * c - x1 * s;
        vec[i + 32u] = x1 * c + x0 * s;
    }
}

// Shared across TRISC0/1/2: 4-CPU parallel QSA Phase 1b (contiguous K[8][256], V[8][256], IdxK[8][128] -> ZERO copy!)
[[gnu::noinline, gnu::optimize("Os")]] static void run_qsa_prep1b_trisc(uint32_t raw_l1, uint32_t out_l1, uint32_t rp_l1,
                                                         uint32_t p0_l1, uint32_t packed) {
    const uint32_t r0 = packed & 0xFu, r1 = (packed >> 4) & 0xFu;
    const uint32_t n_ok = (packed >> 8) & 0xFu;
    const bool my_iq = ((packed >> 16) & 1u) != 0u;
    const auto *kn_w = (const uint16_t *)(p0_l1 + 512u);
    const auto *iqn_w = (const uint16_t *)(p0_l1 + 1024u);
    const auto *rp = (const float *)rp_l1;
    auto *iq_out = (uint16_t *)out_l1;
    const uint32_t k_base = out_l1 + 0x02000u, v_base = out_l1 + 0x04000u, ik_base = out_l1 + 0x06000u;
    for (uint32_t r = r0; r < r1; ++r) {
        const bool ok = (r < n_ok);
        auto *kf = (float *)(k_base + r * 1024u);
        auto *vf = (float *)(v_base + r * 1024u);
        auto *ikf = (float *)(ik_base + r * 512u);
        for (uint32_t f = 0u; f < 16u; ++f) {
            const auto *kp = (const uint16_t *)(raw_l1 + f * 256u + r * 32u);
            const auto *vp = (const uint16_t *)(raw_l1 + (16u + f) * 256u + r * 32u);
            for (uint32_t l = 0u; l < 16u; ++l) {
                kf[f * 16u + l] = ok ? trisc_bf16_to_f32(kp[l]) : 0.0f;
                vf[f * 16u + l] = ok ? trisc_bf16_to_f32(vp[l]) : 0.0f;
            }
        }
        if (ok) trisc_qsa_norm_rope_f32(kf, kn_w, 256u, rp + r * 64u);
        for (uint32_t f = 0u; f < 8u; ++f) {
            const auto *ikp = (const uint16_t *)(raw_l1 + (64u + f) * 256u + r * 32u);
            for (uint32_t l = 0u; l < 16u; ++l)
                ikf[f * 16u + l] = ok ? trisc_bf16_to_f32(ikp[l]) : 0.0f;
        }
        if (my_iq) {
            for (uint32_t ih = 0u; ih < 4u; ++ih) {
                float iqv[128];
                if (ok) {
                    for (uint32_t f = 0u; f < 8u; ++f) {
                        const auto *qp = (const uint16_t *)(raw_l1 + (32u + ih * 8u + f) * 256u + r * 32u);
                        for (uint32_t l = 0u; l < 16u; ++l) iqv[f * 16u + l] = trisc_bf16_to_f32(qp[l]);
                    }
                    trisc_qsa_norm_rope_f32(iqv, iqn_w, 128u, rp + r * 64u);
                }
                const uint32_t sub4 = r >> 2, row16 = (r & 3u) * 4u + ih;
                for (uint32_t f = 0u; f < 8u; ++f) {
                    uint16_t *dp = iq_out + sub4 * 2048u + f * 256u + row16 * 16u;
                    for (uint32_t l = 0u; l < 16u; ++l) dp[l] = ok ? trisc_f32_to_bf16(iqv[f * 16u + l]) : 0u;
                }
            }
        }
    }
    FENCE_L1();
}

[[gnu::noinline, gnu::optimize("Os")]] static float trisc_expf(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    constexpr float kLog2E = 1.4426950408889634f, kLn2Hi = 0.693145751953125f, kLn2Lo = 1.428606765330187e-6f;
    constexpr float kMagic = 12582912.0f;
    const float z_rnd = x * kLog2E + kMagic;
    uint32_t zu;
    __builtin_memcpy(&zu, &z_rnd, 4u);
    const int32_t n = int32_t(zu) - int32_t(0x4B400000u);
    const float fn = z_rnd - kMagic;
    const float r = (x - fn * kLn2Hi) - fn * kLn2Lo;
    float p = 1.0f / 120.0f;
    p = p * r + 1.0f / 24.0f;
    p = p * r + 1.0f / 6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    const uint32_t sb = uint32_t(n + 127) << 23;
    float sc;
    __builtin_memcpy(&sc, &sb, 4u);
    return p * sc;
}

static inline float trisc_recipf(float x) {
    const float y = trisc_rsqrtf(x);
    return y * y;
}

// One expf + one recipf for both signs (the same operations on the same values as the two-branch form: x >= 0 gives
// recipf(1 + expf(-x)), else expf(x) * recipf(1 + expf(x)); 32 B less TRISC code for Q-L B1b).
static inline float trisc_sigmoid(float x) {
    const bool pos = (x >= 0.0f);
    const float e = trisc_expf(pos ? -x : x);
    const float r = trisc_recipf(1.0f + e);
    return pos ? r : (e * r);
}

// Shared across TRISC0/1/2: 4-CPU parallel BF16 Top-10 scan + exact softmax + shared-gate sigmoid!
// Writes final normalized `PfTokRouteLite` (48 B/tok) so BRISC only accumulates `loc_hist`!
// Arg 4 (Q-L B1b): n_rows | (E/16 << 16) | (K << 24), always packed by the BRISC (pf_moe_route_and_group). The 10-lane
// selection scans E/16 expert faces (face E/16 = shared gate); the softmax and the written lanes are k < K (the BRISC
// fills lanes k >= K with the no-expert id after the TRISC rows land).
[[gnu::noinline, gnu::optimize("Os", "no-tree-loop-distribute-patterns")]] static void run_moe_top10_trisc(uint32_t blk_l1, uint32_t out_rts,
                                                                       uint32_t face_b, uint32_t loc_r0,
                                                                       uint32_t rows_ek) {
    auto key_bf16 = [](uint16_t b) -> int32_t {
        const int32_t s = int32_t(int16_t(b));
        return s ^ ((s >> 31) & 0x7FFF);
    };
    const uint32_t n_rows = rows_ek & 0xFFu;
    const uint32_t n_exp_s = (rows_ek >> 16) & 0xFFu;
    const uint32_t top_k = rows_ek >> 24;
    for (uint32_t i = 0u; i < n_rows; ++i) {
        const uint32_t loc_r = loc_r0 + i;
        int32_t tk[10];
        uint16_t top_b[10];
        uint32_t top_i[10];
        for (uint32_t k = 0u; k < 10u; ++k) {
            tk[k] = -32769;
            top_b[k] = 0u;
            top_i[k] = 0xFFFFFFFFu;
        }
        int32_t k9 = -32769;
        uint32_t i9 = 0xFFFFFFFFu;
        for (uint32_t f = 0u; f < n_exp_s; ++f) {
            const auto *rp = (const uint32_t *)(blk_l1 + f * face_b + loc_r * 32u);
            const uint32_t e0 = f << 4;
            for (uint32_t u = 0u; u < 8u; ++u) {
                const uint32_t pair = rp[u];
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint16_t b = uint16_t(h ? (pair >> 16) : (pair & 0xFFFFu));
                    const int32_t kv = key_bf16(b);
                    if (__builtin_expect(kv >= k9, 0)) {
                        const uint32_t e = e0 + u * 2u + h;
                        if (kv > k9 || e < i9) {
                            uint32_t p = 9u;
                            while (p > 0u && (kv > tk[p - 1u] || (kv == tk[p - 1u] && e < top_i[p - 1u]))) {
                                tk[p] = tk[p - 1u]; top_b[p] = top_b[p - 1u]; top_i[p] = top_i[p - 1u];
                                --p;
                            }
                            tk[p] = kv; top_b[p] = b; top_i[p] = e;
                            k9 = tk[9]; i9 = top_i[9];
                        }
                    }
                }
            }
        }
        const float max_l = trisc_bf16_to_f32(top_b[0]);
        float ews[10], sum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            ews[k] = trisc_expf(trisc_bf16_to_f32(top_b[k]) - max_l);
            sum += ews[k];
        }
        const float inv = trisc_recipf(sum);
        auto *dst = (uint16_t *)(out_rts + i * 48u);
        for (uint32_t k = 0u; k < top_k; ++k) {
            dst[k] = uint16_t(top_i[k]);
            dst[10u + k] = trisc_f32_to_bf16(ews[k] * inv);
        }
        dst[20u] = trisc_f32_to_bf16(trisc_sigmoid(trisc_bf16_to_f32(*(const uint16_t *)(blk_l1 + n_exp_s * face_b + loc_r * 32u))));
        dst[21u] = dst[22u] = dst[23u] = 0u;
    }
    FENCE_L1();
}

// Shared across TRISC0/1/2: O(sz) exact in-place Top-512 partition + fast 1-branch QSA indexer slab filter!
// Each CPU owns disjoint token lane `r = 0 (BRISC), 1 (TRISC0), 2 (TRISC1), 3 (TRISC2)` -> 4x faster 32K/128K idx!
[[gnu::noinline, gnu::optimize("Os")]] static uint32_t trisc_idx_select_top512(uint32_t *ts, uint16_t *tb, uint32_t sz,
                                                                               uint32_t &min_b_out) {
    if (sz <= 512u) {
        min_b_out = 0xFFFFFFFFu;
        return 0u;
    }
    auto better = [](uint32_t ua, uint16_t ba, uint32_t ub, uint16_t bb) -> bool {
        return ua > ub || (ua == ub && ba < bb);
    };
    uint32_t lo = 0u, hi = sz;
    while (lo + 1u < hi) {
        const uint32_t last = hi - 1u, mid = lo + ((hi - lo) >> 1);
        const bool ab = better(ts[lo], tb[lo], ts[mid], tb[mid]);
        const bool ac = better(ts[lo], tb[lo], ts[last], tb[last]);
        const bool bc = better(ts[mid], tb[mid], ts[last], tb[last]);
        const uint32_t piv_i = (ab ^ ac) ? lo : ((!ab ^ bc) ? mid : last);
        const uint32_t pu = ts[piv_i];
        const uint16_t pb = tb[piv_i];
        ts[piv_i] = ts[last]; ts[last] = pu;
        tb[piv_i] = tb[last]; tb[last] = pb;
        uint32_t st = lo;
        for (uint32_t i = lo; i < last; ++i) {
            const uint32_t ui = ts[i];
            if (ui > pu || (ui == pu && tb[i] < pb)) {
                ts[i] = ts[st]; ts[st] = ui;
                const uint16_t tbi = tb[st]; tb[st] = tb[i]; tb[i] = tbi;
                ++st;
            }
        }
        ts[last] = ts[st]; ts[st] = pu;
        tb[last] = tb[st]; tb[st] = pb;
        if (st == 512u) break;
        if (st < 512u) lo = st + 1u; else hi = st;
    }
    uint32_t min_u = ts[0], max_b = tb[0];
    for (uint32_t i = 1u; i < 512u; ++i) {
        if (ts[i] < min_u || (ts[i] == min_u && tb[i] > max_b)) {
            min_u = ts[i];
            max_b = tb[i];
        }
    }
    min_b_out = max_b;
    return min_u;
}

[[gnu::noinline, gnu::optimize("O2")]] static void run_qsa_filt_trisc(uint32_t sc_base, uint32_t st_l1, uint32_t hs_l1,
                                                                      uint32_t arg3, uint32_t fs0) {
    const uint32_t r = arg3 >> 24, n_my = (arg3 >> 16) & 0xFFu, fcnt = arg3 & 0xFFu;
    auto *hs = (uint32_t *)hs_l1;
    auto *hb = (uint16_t *)(hs_l1 + 0x030000u);
    auto *st_arr = (uint32_t *)st_l1; // 4 x uint32_t per token ti: {q_lim, bsz, min_u, min_b}
    if (fcnt == 0u) {
        for (uint32_t gi = 0u; gi < n_my; ++gi) {
            const uint32_t ti = gi * 4u + r;
            uint32_t *st = st_arr + ti * 4u;
            if (st[0] > 512u && st[1] > 512u) {
                uint32_t dummy_b = 0u;
                trisc_idx_select_top512(hs + ti * 1024u, hb + ti * 1024u, st[1], dummy_b);
                st[1] = 512u;
            }
        }
        FENCE_L1();
        return;
    }
    for (uint32_t gi = 0u; gi < n_my; ++gi) {
        const uint32_t ti = gi * 4u + r;
        uint32_t *st = st_arr + ti * 4u;
        const uint32_t ql = st[0];
        if (ql <= 512u) continue;
        uint32_t *ts = hs + ti * 1024u;
        uint16_t *tb = hb + ti * 1024u;
        uint32_t sz = st[1], min_u = st[2], min_b = st[3];
        for (uint32_t si = 0u; si < fcnt; ++si) {
            const uint32_t s = fs0 + si, b0 = ((s >> 3) << 7) + (s & 7u);
            if (b0 >= ql) continue;
            const auto *sc_row = (const uint32_t *)(sc_base + (si * n_my + gi) * 256u + r * 64u);
            uint32_t min_eff = min_u + ((b0 >= min_b && min_u < 0x7F800000u) ? 1u : 0u);
            if (min_b != 0xFFFFFFFFu && min_eff > 0u && b0 + 120u < ql) {
                for (uint32_t row = 0u; row < 16u; row += 4u) {
                    const uint32_t v0 = sc_row[row], v1 = sc_row[row + 1u];
                    const uint32_t v2 = sc_row[row + 2u], v3 = sc_row[row + 3u];
                    if (__builtin_expect((v0 >= min_eff) | (v1 >= min_eff) | (v2 >= min_eff) | (v3 >= min_eff), 0)) {
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            const uint32_t v = sc_row[row + k];
                            if (v >= min_eff && v < 0x7F800000u) {
                                ts[sz] = v; tb[sz] = uint16_t(b0 + ((row + k) << 3));
                                if (++sz == 1024u) {
                                    min_u = trisc_idx_select_top512(ts, tb, sz, min_b);
                                    min_eff = min_u + ((b0 >= min_b && min_u < 0x7F800000u) ? 1u : 0u);
                                    sz = 512u;
                                }
                            }
                        }
                    }
                }
            } else {
                const uint32_t r_lim = (b0 + 120u < ql) ? 16u : (((ql - 1u - b0) >> 3) + 1u);
                for (uint32_t row = 0u; row < r_lim; ++row) {
                    const uint32_t m = sc_row[row] & 0x7FFFFFFFu;
                    const uint32_t u = (m >= 0x7F800000u) ? 0u : m;
                    const uint32_t b = b0 + (row << 3);
                    if (min_b != 0xFFFFFFFFu && (u < min_u || (u == min_u && b >= min_b))) continue;
                    ts[sz] = u; tb[sz] = uint16_t(b);
                    if (++sz == 1024u) {
                        min_u = trisc_idx_select_top512(ts, tb, sz, min_b);
                        sz = 512u;
                    }
                }
            }
        }
        st[1] = sz; st[2] = min_u; st[3] = min_b;
    }
    FENCE_L1();
}
#endif // TT_MM_Q27_LAYOUT
