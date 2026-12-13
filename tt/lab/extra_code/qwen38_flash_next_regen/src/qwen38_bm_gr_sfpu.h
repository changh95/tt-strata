// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Zero-transpose multi-row (R = 1..32) SFPU GR Write + sum_sq + RMSNorm for `brisc_qwen38_batch_mtp.cpp`.
#pragma once

#include "qwen38_bm_sfpu.h"

namespace q38bm {

static inline void fill_row4_bcast(uint32_t l1_addr, const float v[4]) {
    auto *p = (float *)l1_addr;
    for (uint32_t r = 0u; r < 4u; ++r) {
        const float vr = v[r];
        for (uint32_t c = 0u; c < 16u; c += 4u) {
            p[r * 16u + c + 0u] = vr;
            p[r * 16u + c + 1u] = vr;
            p[r * 16u + c + 2u] = vr;
            p[r * 16u + c + 3u] = vr;
        }
    }
    FENCE_L1();
}

// Unpack `n_strips` (<= 16, i.e. 10 on gr64) strips (`n_strips * 128` BF16 elements) into Dst[128..]!
// Uses WRCFG pipelined chunk switch (`8+2` strips) -> ZERO mid-chunk CPU wait_tensix/PHYS_RD32/FENCE!
static inline void sfpu_unpack_bf16_strips_to_dst128(uint32_t l1_addr, uint32_t n_strips) {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    wait_tensix(WAIT_UNPACK0 | WAIT_FPU);
    cfg(64u, (16u << 16) | 0x10u | bf16);
    cfg(72u, bf16);
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    TTI_SETC16(5u, 4u);
    uint32_t done_st = 0u;
    while (done_st < n_strips) {
        if (done_st > 0u)
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
        const uint32_t cur_st = (n_strips - done_st < 8u) ? (n_strips - done_st) : 8u;
        const uint32_t rows = cur_st * 8u;
        const uint32_t elems = cur_st * 128u;
        set_cfg_pipelined(65u, rows);
        set_base_pipelined(L1Base::Unpack0, l1_addr + done_st * 256u);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, elems - 1u));
        TTI_SETADC(1u, 0u, 2u, 0u);
        TTI_SETADC(1u, 1u, 1u, 0u);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        if (done_st == 0u)
            TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        const uint32_t base_r = 128u + done_st * 8u;
        for (uint32_t i = 0u; i < rows; i += 8u) {
            tensix_instruction(TT_OP_MOVA2D(0u, i, 0u, 2u, base_r + i));
        }
        TTI_CLEARDVALID(1u, 0u);
        done_st += cur_st;
    }
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
}

[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_gr_record_write_replays(bool do_write, bool gt4) {
    g_mvmul_cfg.replay_dirty = true;
    if (do_write) {
        TTI_REPLAY(0u, 12u, 0u, 1u);
        TTI_SFPLOAD(0u, 3u, 0u, 0u);
        TTI_SFPLOAD(1u, 3u, 0u, 128u);
        TTI_SFPLOAD(2u, 3u, 0u, 2u);
        TTI_SFPLOAD(3u, 3u, 0u, 130u);
        TTI_SFPMAD(4u, 1u, 0u, 0u, 0u);
        TTI_SFPMAD(4u, 3u, 2u, 2u, 0u);
        TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
        TTI_SFP_STOCH_RND(0u, 0u, 9u, 2u, 2u, 1u);
        TTI_SFPSTORE(0u, 3u, 0u, 0u);
        TTI_SFPSTORE(2u, 3u, 0u, 2u);
        TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
        TTI_SFPMAD(2u, 2u, 6u, 6u, 0u);
        if (gt4) {
            TTI_REPLAY(12u, 12u, 0u, 1u);
            TTI_SFPLOAD(0u, 3u, 0u, 4u);
            TTI_SFPLOAD(1u, 3u, 0u, 132u);
            TTI_SFPLOAD(2u, 3u, 0u, 6u);
            TTI_SFPLOAD(3u, 3u, 0u, 134u);
            TTI_SFPMAD(5u, 1u, 0u, 0u, 0u);
            TTI_SFPMAD(5u, 3u, 2u, 2u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 2u, 2u, 1u);
            TTI_SFPSTORE(0u, 3u, 0u, 4u);
            TTI_SFPSTORE(2u, 3u, 0u, 6u);
            TTI_SFPMAD(0u, 0u, 7u, 7u, 0u);
            TTI_SFPMAD(2u, 2u, 7u, 7u, 0u);
        }
    } else if (gt4) {
        TTI_REPLAY(0u, 8u, 0u, 1u);
        TTI_SFPLOAD(0u, 3u, 0u, 0u);
        TTI_SFPLOAD(2u, 3u, 0u, 2u);
        TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
        TTI_SFPMAD(2u, 2u, 6u, 6u, 0u);
        TTI_SFPLOAD(1u, 3u, 0u, 4u);
        TTI_SFPLOAD(3u, 3u, 0u, 6u);
        TTI_SFPMAD(1u, 1u, 7u, 7u, 0u);
        TTI_SFPMAD(3u, 3u, 7u, 7u, 0u);
    } else {
        TTI_REPLAY(0u, 4u, 0u, 1u);
        TTI_SFPLOAD(0u, 3u, 0u, 0u);
        TTI_SFPLOAD(2u, 3u, 0u, 2u);
        TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
        TTI_SFPMAD(2u, 2u, 6u, 6u, 0u);
    }
}

// Phase 1 (multi-row, `n_strips` = 20 on 32-core silicon OR 80 on 1-lead ttsim, 1 group of `ar` <= 8 rows):
// When `keep_16_in_dst` is true (`ng==1 && n_strips==20`): runs st0=16 (4 strips) FIRST, then st0=0 (16 strips)
// SECOND and reduces L6/L7 in Dst[128/132] so updated H_res[0..15] stays live in Dst[0..127] for Phase 2!
[[gnu::noinline]] static void sfpu_gr_write_sumsq_half_r8(uint32_t hres_f32, uint32_t sub_bf16, const float cf[8],
                                                   bool do_write, uint32_t ar, uint32_t tmp_l1, float out_sq[8],
                                                   uint32_t n_strips = 80u, bool keep_16_in_dst = false,
                                                   bool raw_inj = false) {
    sfpu_setup_f32(false);
    if (do_write) {
        fill_row4_bcast(tmp_l1, cf);
        if (ar > 4u)
            fill_row4_bcast(tmp_l1 + 256u, cf + 4u);
        sfpu_unpack_f32(tmp_l1, (ar > 4u) ? 2u : 1u, 0u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        if (raw_inj) {
            TTI_SFPLOAD(0u, 3u, 0u, 0u);
            TTI_SFPMULI(0x3E80u, 0u, 0u); // * 0.25f
            sfpu_sigmoid_lreg0();
            TTI_SFPMULI(0x4000u, 0u, 0u); // * 2.0f
            if (ar > 4u) {
                TTI_SFPSTORE(0u, 3u, 0u, 0u); // preserve rows 0..3 across second sfpu_sigmoid_lreg0 (clobbers L0..L7!)
                TTI_SFPLOAD(0u, 3u, 0u, 4u);
                TTI_SFPMULI(0x3E80u, 0u, 0u);
                sfpu_sigmoid_lreg0();
                TTI_SFPMULI(0x4000u, 0u, 0u);
                TTI_SFPMOV(0u, 0u, 5u, 2u);
                TTI_SFPLOAD(4u, 3u, 0u, 0u);
            } else {
                TTI_SFPMOV(0u, 0u, 4u, 2u);
            }
        } else {
            TTI_SFPLOAD(4u, 3u, 0u, 0u);
            if (ar > 4u)
                TTI_SFPLOAD(5u, 3u, 0u, 4u);
        }
        wait_tensix(WAIT_UNPACK0 | WAIT_SFPU);
    }
    sfpu_gr_record_write_replays(do_write, ar > 4u);
    TTI_SFPLOADI(6u, 0u, 0u);
    TTI_SFPLOADI(7u, 0u, 0u);

    const bool defer_hres_pack = (keep_16_in_dst && n_strips <= 16u && do_write);
    auto run_chunk = [&](uint32_t st0, uint32_t ns) {
        const uint32_t nblk = ns * 2u;
        const uint32_t h_off = st0 * 512u;
        sfpu_unpack_f32(hres_f32 + h_off, nblk, 0u);
        if (do_write) {
            sfpu_unpack_bf16_strips_to_dst128(sub_bf16 + st0 * 256u, ns);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            for (uint32_t k = 0u; k < ns; ++k) {
                TTI_REPLAY(0u, 12u, 0u, 0u);
                if (ar > 4u)
                    TTI_REPLAY(12u, 12u, 0u, 0u);
                TTI_INCRWC(0u, 8u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            if (!defer_hres_pack) {
                sfpu_pack_blocks(0u, nblk, hres_f32 + h_off);
                sfpu_restore_unpack_f32();
            }
        } else {
            TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            const uint32_t rlen = (ar > 4u) ? 8u : 4u;
            for (uint32_t k = 0u; k < ns; ++k) {
                tensix_instruction(TT_OP_REPLAY(0u, rlen, 0u, 0u));
                TTI_INCRWC(0u, 8u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            wait_tensix(WAIT_SFPU);
        }
    };
    if (keep_16_in_dst && n_strips <= 16u) {
        run_chunk(0u, n_strips);
    } else {
        for (uint32_t st0 = 0u; st0 < n_strips; st0 += 16u) {
            const uint32_t ns = (n_strips - st0 < 16u) ? (n_strips - st0) : 16u;
            run_chunk(st0, ns);
        }
    }
    const uint32_t red_dst = (keep_16_in_dst && n_strips <= 16u) ? 256u : 0u;
    TTI_SFPMOV(0u, 6u, 0u, 0u);
    sfpu_hreduce8_lreg0();
    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, red_dst));
    if (ar > 4u) {
        TTI_SFPMOV(0u, 7u, 0u, 0u);
        sfpu_hreduce8_lreg0();
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, red_dst + 4u));
    }
    sfpu_pack_blocks(red_dst, (ar > 4u) ? 2u : 1u, tmp_l1 + 512u);
    if (defer_hres_pack) {
        // Pack 5 KB updated H_res ASYNC while sq_all + inv_rms tree runs on NoC!
        sfpu_pack_blocks_async(0u, n_strips * 2u, hres_f32);
    }
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
    const auto *p_lo = (const float *)(tmp_l1 + 512u);
    const auto *p_hi = (const float *)(tmp_l1 + 768u);
    for (uint32_t r = 0u; r < 8u; ++r) {
        out_sq[r] = (r < ar) ? ((r < 4u) ? p_lo[r * 16u] : p_hi[(r - 4u) * 16u]) : 0.0f;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_gr_bcast_nw_dst128(uint32_t nw_bf16, uint32_t st0,
                                                                           uint32_t ns) {
    const uint32_t nq = (ns + 3u) >> 2;
    sfpu_unpack_bf16_to_dst(nw_bf16 + st0 * 32u, nq * 64u, 128u);
    for (int32_t q = int32_t(nq) - 1; q >= 0; --q) {
        const uint32_t wr = 128u + uint32_t(q) * 4u;
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, wr + 0u));
        TTI_SFPADD(10u, 0u, 10u, 0u, 0u);
        TTI_SFPMOV(0u, 0u, 1u, 2u);
        TTI_SFPMOV(0u, 0u, 2u, 2u);
        TTI_SFPMOV(0u, 0u, 3u, 2u);
        tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, wr + 2u));
        TTI_SFPADD(10u, 4u, 10u, 4u, 0u);
        TTI_SFPMOV(0u, 4u, 5u, 2u);
        TTI_SFPMOV(0u, 4u, 6u, 2u);
        TTI_SFPMOV(0u, 4u, 7u, 2u);
        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t br = 128u + (uint32_t(q) * 4u + k) * 8u;
            tensix_instruction(TT_OP_SFPSTORE(k, 3u, 0u, br + 0u));
            tensix_instruction(TT_OP_SFPSTORE(4u + k, 3u, 0u, br + 2u));
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_gr_record_norm_replays(bool gt4) {
    g_mvmul_cfg.replay_dirty = true;
    TTI_REPLAY(0u, 10u, 0u, 1u);
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 128u);
    TTI_SFPLOAD(2u, 3u, 0u, 2u);
    TTI_SFPLOAD(3u, 3u, 0u, 130u);
    TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
    TTI_SFPMUL(2u, 6u, 9u, 2u, 0u);
    TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
    TTI_SFPMUL(2u, 3u, 9u, 2u, 0u);
    TTI_SFPSTORE(0u, 3u, 0u, 0u);
    TTI_SFPSTORE(2u, 3u, 0u, 2u);
    if (gt4) {
        TTI_REPLAY(10u, 10u, 0u, 1u);
        TTI_SFPLOAD(0u, 3u, 0u, 4u);
        TTI_SFPLOAD(1u, 3u, 0u, 128u);
        TTI_SFPLOAD(2u, 3u, 0u, 6u);
        TTI_SFPLOAD(3u, 3u, 0u, 130u);
        TTI_SFPMUL(0u, 7u, 9u, 0u, 0u);
        TTI_SFPMUL(2u, 7u, 9u, 2u, 0u);
        TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
        TTI_SFPMUL(2u, 3u, 9u, 2u, 0u);
        TTI_SFPSTORE(0u, 3u, 0u, 4u);
        TTI_SFPSTORE(2u, 3u, 0u, 6u);
        TTI_REPLAY(20u, 3u, 0u, 1u);
        TTI_SFPLOADI(0u, 0u, 0u);
        TTI_SFPSTORE(0u, 3u, 0u, 4u);
        TTI_SFPSTORE(0u, 3u, 0u, 6u);
    } else {
        TTI_REPLAY(10u, 3u, 0u, 1u);
        TTI_SFPLOADI(0u, 0u, 0u);
        TTI_SFPSTORE(0u, 3u, 0u, 4u);
        TTI_SFPSTORE(0u, 3u, 0u, 6u);
    }
}

// Phase 2 (multi-row, `n_strips` = 10 on 64-core silicon OR 80 on 1-lead ttsim): single chunk on gr64!
[[gnu::noinline]] static void sfpu_gr_norm_half_r8(uint32_t hres_f32, uint32_t nw_bf16, uint32_t out_bf16,
                                            const float inv_rms[8], uint32_t ar, uint32_t tmp_l1,
                                            uint32_t n_strips = 80u, bool has_in_dst = false,
                                            bool nw0_prepped = false) {
    float ir8[8];
    for (uint32_t r = 0u; r < 8u; ++r) {
        ir8[r] = (r < ar) ? inv_rms[r] : 0.0f;
    }
    if (!nw0_prepped) {
        sfpu_setup_f32(true);
        sfpu_gr_record_norm_replays(ar > 4u);
    }
    fill_row4_bcast(tmp_l1, ir8);
    if (ar > 4u)
        fill_row4_bcast(tmp_l1 + 256u, ir8 + 4u);
    sfpu_unpack_f32_pipelined(tmp_l1, (ar > 4u) ? 2u : 1u, 256u, nw0_prepped);
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, 256u));
    if (ar > 4u)
        tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, 260u));
    if (!(has_in_dst && nw0_prepped))
        wait_tensix(WAIT_UNPACK0);

    const uint32_t hi_len = (ar > 4u) ? 10u : 3u;
    for (uint32_t st0 = 0u; st0 < n_strips; st0 += 16u) {
        const uint32_t ns = (n_strips - st0 < 16u) ? (n_strips - st0) : 16u;
        const uint32_t nblk = ns * 2u;
        if (!(has_in_dst && st0 == 0u)) {
            sfpu_unpack_f32(hres_f32 + st0 * 512u, nblk, 0u);
        }
        if (!(nw0_prepped && st0 == 0u)) {
            sfpu_gr_bcast_nw_dst128(nw_bf16, st0, ns);
            tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, 256u));
            if (ar > 4u)
                tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, 260u));
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        for (uint32_t k = 0u; k < ns; ++k) {
            TTI_REPLAY(0u, 10u, 0u, 0u);
            tensix_instruction(TT_OP_REPLAY(10u, hi_len, 0u, 0u));
            TTI_INCRWC(0u, 8u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        sfpu_pack_blocks(0u, nblk, out_bf16 + st0 * 256u);
        if (st0 + 16u < n_strips)
            sfpu_restore_unpack_f32();
    }
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

// Fused multi-group Phase 1 GR Write + sum_sq for 64-core silicon (`ng > 1`, `n_strips == 10` = 1 SINGLE CHUNK!):
// Pre-unpacks ALL `ng*2` `cf` blocks into Dst[256..287] ONCE, packs `hreduce8(L6/L7)` in <=2 chunks,
// and packs `g == ng-1`'s updated H_res ASYNC so Dst[0..79] stays live for Phase 2!
[[gnu::noinline]] static void sfpu_gr_write_sumsq_groups_r8(uint32_t hres_base, uint32_t sub_base, uint32_t sub_q_off,
                                                            const float *prev_inj, uint32_t s, bool do_write,
                                                            uint32_t rows, uint32_t ng, uint32_t tmp_l1,
                                                            float *sq_all) {
    sfpu_setup_f32(false);
    if (do_write) {
        for (uint32_t g0 = 0u; g0 < ng; g0 += 2u) {
            const uint32_t gc = (ng - g0 < 2u) ? (ng - g0) : 2u;
            for (uint32_t gi = 0u; gi < gc; ++gi) {
                const uint32_t g = g0 + gi;
                const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
                float cf[8]{};
                for (uint32_t r = 0u; r < ar; ++r)
                    cf[r] = prev_inj[(g * 8u + r) * 4u + s];
                fill_row4_bcast(tmp_l1 + gi * 512u, cf);
                fill_row4_bcast(tmp_l1 + gi * 512u + 256u, cf + 4u);
            }
            sfpu_unpack_f32(tmp_l1, gc * 2u, 256u + g0 * 8u);
            wait_tensix(WAIT_UNPACK0);
        }
        // Compute 2.0f * sigmoid(0.25f * prev_inj) in hardware SFPU across all ng*2 blocks (~0.06 us vs 8.6 us soft-float!).
        for (uint32_t b = 0u; b < ng * 2u; ++b) {
            const uint32_t dr = 256u + b * 4u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dr));
            TTI_SFPMULI(0x3E80u, 0u, 0u);
            sfpu_sigmoid_lreg0();
            TTI_SFPMULI(0x4000u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dr));
        }
        wait_tensix(WAIT_SFPU);
    }
    sfpu_gr_record_write_replays(do_write, true);
    for (uint32_t g = 0u; g < ng; ++g) {
        const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
        if (do_write) {
            tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, 256u + g * 8u));
            if (ar > 4u)
                tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, 260u + g * 8u));
        }
        TTI_SFPLOADI(6u, 0u, 0u);
        TTI_SFPLOADI(7u, 0u, 0u);
        const uint32_t hg = hres_base + g * 5120u;
        const uint32_t sg = sub_base + g * TT_BM_X_GROUP_STRIDE + sub_q_off;
        sfpu_unpack_f32(hg, 20u, 0u);
        if (do_write) {
            sfpu_unpack_bf16_strips_to_dst128(sg, 10u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            for (uint32_t k = 0u; k < 10u; ++k) {
                TTI_REPLAY(0u, 12u, 0u, 0u);
                if (ar > 4u)
                    TTI_REPLAY(12u, 12u, 0u, 0u);
                TTI_INCRWC(0u, 8u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            if (g + 1u < ng) {
                sfpu_pack_blocks(0u, 20u, hg);
                sfpu_restore_unpack_f32();
            }
        } else {
            TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            const uint32_t rlen = (ar > 4u) ? 8u : 4u;
            for (uint32_t k = 0u; k < 10u; ++k) {
                tensix_instruction(TT_OP_REPLAY(0u, rlen, 0u, 0u));
                TTI_INCRWC(0u, 8u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            wait_tensix(WAIT_SFPU);
        }
        TTI_SFPMOV(0u, 6u, 0u, 0u);
        sfpu_hreduce8_lreg0();
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 288u + g * 8u));
        if (ar > 4u) {
            TTI_SFPMOV(0u, 7u, 0u, 0u);
            sfpu_hreduce8_lreg0();
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 292u + g * 8u));
        }
    }
    for (uint32_t g0 = 0u; g0 < ng; g0 += 2u) {
        const uint32_t gc = (ng - g0 < 2u) ? (ng - g0) : 2u;
        sfpu_pack_blocks(288u + g0 * 8u, gc * 2u, tmp_l1);
        FENCE();
        for (uint32_t gi = 0u; gi < gc; ++gi) {
            const uint32_t g = g0 + gi;
            const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
            const auto *p_lo = (const float *)(tmp_l1 + gi * 512u);
            const auto *p_hi = (const float *)(tmp_l1 + gi * 512u + 256u);
            for (uint32_t r = 0u; r < ar; ++r)
                sq_all[g * 8u + r] = (r < 4u) ? p_lo[r * 16u] : p_hi[(r - 4u) * 16u];
        }
    }
    if (do_write) {
        // Pack final group g == ng-1 updated H_res ASYNC while sq_all + inv_rms tree runs on NoC!
        sfpu_pack_blocks_async(0u, 20u, hres_base + (ng - 1u) * 5120u);
    }
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

// Fused multi-group Phase 2 RMSNorm for 64-core silicon (`ng > 1`, `n_strips == 10` = 1 SINGLE CHUNK!):
// Consumes pre-prepped `nw_bf16` in Dst[128..207] AND runs `g == ng-1` FIRST directly from live Dst[0..79]!
[[gnu::noinline]] static void sfpu_gr_norm_groups_r8(uint32_t hres_base, uint32_t nw_bf16, uint32_t out_base,
                                                     const float *ir_all, uint32_t rows, uint32_t ng, uint32_t tmp_l1,
                                                     bool nw0_prepped = false, bool has_last_in_dst = false) {
    if (!nw0_prepped) {
        sfpu_setup_f32(true);
    }
    for (uint32_t g0 = 0u; g0 < ng; g0 += 2u) {
        const uint32_t gc = (ng - g0 < 2u) ? (ng - g0) : 2u;
        for (uint32_t gi = 0u; gi < gc; ++gi) {
            const uint32_t g = g0 + gi;
            const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
            float ir8[8];
            for (uint32_t r = 0u; r < 8u; ++r)
                ir8[r] = (r < ar) ? ir_all[g * 8u + r] : 0.0f;
            fill_row4_bcast(tmp_l1 + gi * 512u, ir8);
            fill_row4_bcast(tmp_l1 + gi * 512u + 256u, ir8 + 4u);
        }
        sfpu_unpack_f32(tmp_l1, gc * 2u, 256u + g0 * 8u);
        wait_tensix(WAIT_UNPACK0);
    }
    if (!nw0_prepped) {
        sfpu_gr_record_norm_replays(true);
        sfpu_gr_bcast_nw_dst128(nw_bf16, 0u, 10u);
        wait_tensix(WAIT_SFPU);
        sfpu_restore_unpack_f32();
    }
    for (uint32_t step = 0u; step < ng; ++step) {
        // Run g == ng - 1 FIRST so live Dst[0..79] avoids a 5 KB L1 re-unpack!
        const uint32_t g = has_last_in_dst ? ((step == 0u) ? (ng - 1u) : (step - 1u)) : step;
        const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
        if (!(has_last_in_dst && step == 0u)) {
            sfpu_unpack_f32(hres_base + g * 5120u, 20u, 0u);
            TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        }
        tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, 256u + g * 8u));
        if (ar > 4u)
            tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, 260u + g * 8u));
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        for (uint32_t k = 0u; k < 10u; ++k) {
            TTI_REPLAY(0u, 10u, 0u, 0u);
            if (ar > 4u)
                TTI_REPLAY(10u, 10u, 0u, 0u);
            else
                TTI_REPLAY(20u, 3u, 0u, 0u);
            TTI_INCRWC(0u, 8u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        sfpu_pack_blocks(0u, 20u, out_base + g * 2560u);
    }
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

// Fused SFPU 5-part sum + 0.25 * SiLU -> BF16 across ALL `ng` groups (ONE sfpu_setup_f32(true), ZERO scalar sum!).
[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_gr_sum5_silu_bf16(uint32_t p0_base, uint32_t part_out_b,
                                                                          uint32_t out_gstride, uint32_t out_s,
                                                                          uint32_t ctrl_st_b, uint32_t ng,
                                                                          uint32_t rows, bool row1) {
    sfpu_setup_f32(true);
    for (uint32_t g = 0u; g < ng; ++g) {
        const uint32_t ar = (rows - g * 8u < 8u) ? (rows - g * 8u) : 8u;
        const uint32_t nb = (row1 || ar <= 4u) ? 1u : 2u;
        if (ng == 1u && nb == 2u && part_out_b == 512u) {
            sfpu_unpack_f32(p0_base, 10u, 0u);
        } else {
            for (uint32_t p = 0u; p < 5u; ++p) {
                sfpu_unpack_f32_pipelined(p0_base + p * part_out_b + g * out_gstride, nb, p * 8u, p > 0u || g > 0u);
            }
        }
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        const uint32_t n_eo = nb * 2u;
        for (uint32_t i = 0u; i < n_eo; ++i) {
            const uint32_t dr = (i >> 1) * 4u + (i & 1u) * 2u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dr));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 8u + dr));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 16u + dr));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 24u + dr));
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 32u + dr));
            TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            TTI_SFPMULI(0x3E80u, 0u, 0u);
            sfpu_silu_lreg0();
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dr));
        }
        const uint32_t dst_g = out_s + g * ctrl_st_b;
        if (row1) {
            set_base_cfg(L1Base::Pack, dst_g);
            (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Pack) * 4u);
            TTI_SETADC(4u, 0u, 1u, 0u);
            TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
            TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
            wait_tensix(WAIT_PACK);
        } else {
            sfpu_pack_blocks(0u, nb, dst_g);
            if (ar <= 4u) {
                auto *zp = (uint32_t *)(dst_g + 128u);
                for (uint32_t w = 0u; w < 32u; ++w)
                    zp[w] = 0u;
            }
            if (ar < 8u && ar != 4u) {
                auto *zp = (uint32_t *)(dst_g + ar * 32u);
                for (uint32_t w = 0u; w < (8u - ar) * 8u; ++w)
                    zp[w] = 0u;
            }
        }
    }
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE_L1();
}

// Fast R=1 slice GR Write + sumsq + RMSNorm (`n_blocks` = 5 for 20-strip 32-core silicon, 20 for 80-strip!).
[[gnu::noinline, gnu::optimize("Os")]] inline float sfpu_gr_write_sumsq_half_r1(uint32_t hres_f32, uint32_t sub_bf16,
                                                                                float cf, bool do_write,
                                                                                uint32_t tmp_sc,
                                                                                uint32_t n_blocks = 20u) {
    sfpu_setup_f32(false);
    sfpu_load_f32_imm<5u>(cf);
    TTI_SFPLOADI(6u, 0u, 0u);
    TTI_SFPLOADI(7u, 0u, 0u);
    sfpu_unpack_f32(hres_f32, n_blocks, 0u);
    if (do_write) {
        for (uint32_t b0 = 0u; b0 < n_blocks; b0 += 16u) {
            const uint32_t nb = (n_blocks - b0 < 16u) ? (n_blocks - b0) : 16u;
            sfpu_unpack_bf16_to_dst(sub_bf16 + b0 * 128u, nb * 64u, 80u);
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint32_t r = (b0 + b) * 4u, sr = 80u + b * 4u;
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
        sfpu_pack_blocks(0u, n_blocks, hres_f32);
    } else {
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint32_t r = b * 4u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
            TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
            TTI_SFPMAD(2u, 2u, 7u, 7u, 0u);
        }
    }
    return sfpu_reduce_l67_scalar(tmp_sc, 160u);
}

[[gnu::noinline, gnu::optimize("Os")]] inline void sfpu_gr_norm_half_r1(uint32_t nw_bf16, uint32_t out_bf16,
                                                                        float inv_rms, uint32_t n_blocks = 20u) {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    wait_tensix(WAIT_UNPACK0 | WAIT_FPU);
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (bf16 << 25) | (1u << 29));
    cfg(70u, 0x00000551u);
    cfg(12u, 32u << 16);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 70u * 4u);
    sfpu_load_f32_imm<5u>(inv_rms);
    for (uint32_t b0 = 0u; b0 < n_blocks; b0 += 16u) {
        const uint32_t nb = (n_blocks - b0 < 16u) ? (n_blocks - b0) : 16u;
        sfpu_unpack_bf16_to_dst(nw_bf16 + b0 * 128u, nb * 64u, 80u);
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint32_t r = (b0 + b) * 4u, wr = 80u + b * 4u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, wr + 0u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, wr + 2u));
            TTI_SFPADD(10u, 1u, 10u, 1u, 0u);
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
    sfpu_pack_blocks(0u, n_blocks, out_bf16);
    TTI_SETADC(1u, 0u, 2u, 0u);
    FENCE();
}

// Fast 3-block (192-elem padded) SFPU R=1 10-strip GR Write + sumsq on 64-core silicon!
[[gnu::noinline, gnu::optimize("Os")]] inline float gr64_write_sumsq_r1(uint32_t hres_f32, uint32_t sub_bf16, float cf,
                                                                        bool do_write, uint32_t tmp_l1) {
    auto *hp = (uint32_t *)(hres_f32 + 640u);
    for (uint32_t w = 0u; w < 32u; ++w)
        hp[w] = 0u;
    if (do_write) {
        const auto *sp = (const uint32_t *)sub_bf16;
        auto *dp = (uint32_t *)tmp_l1;
        for (uint32_t w = 0u; w < 80u; ++w)
            dp[w] = sp[w];
        for (uint32_t w = 80u; w < 96u; ++w)
            dp[w] = 0u;
    }
    FENCE_L1();
    return sfpu_gr_write_sumsq_half_r1(hres_f32, tmp_l1, cf, do_write, tmp_l1 + 512u, 3u);
}

static inline void gr64_norm_r1(uint32_t hres_f32, uint32_t nw_bf16, uint32_t out_bf16, float inv_rms) {
    (void)hres_f32;
    sfpu_gr_norm_half_r1(nw_bf16, out_bf16, inv_rms, 3u);
}

} // namespace q38bm
