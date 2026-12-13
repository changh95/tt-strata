// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Multi-row (R = 1..32, G = 1..4) Tensix FPU MVMUL execution kernels for `brisc_qwen38_batch_mtp.cpp`.
#pragma once

#include "qwen38_bm_mvmul.h"

namespace q38bm {

static void mvmul_strip_hifi2(uint32_t stage_addr, uint32_t out_addr, uint32_t k_tiles, uint32_t wfmt, bool row1,
                              uint32_t next_coord, uint32_t next_dram, uint32_t next_bytes, uint32_t next_slot,
                              uint32_t next_dst, bool wait_pack);

template<bool Row1>
[[gnu::noinline]] static void
mvmul_strip_lofi(uint32_t stage_addr, uint32_t out_addr, uint32_t k_tiles, uint32_t wfmt, uint32_t next_coord = 0u,
                 uint32_t next_dram = 0u, uint32_t next_bytes = 0u, uint32_t next_slot = 0u, uint32_t next_dst = 0u,
                 bool wait_pack = true) {
    // tt-strata Q-L A3 (TT_BM_FLAG_HIFI2): send BFP8 strips through the two-phase HiFi2 kernel when opted in.
    if (g_bm_hifi2 && wfmt == TT_Q38_WFMT_BFP8) {
        mvmul_strip_hifi2(stage_addr, out_addr, k_tiles, wfmt, Row1, next_coord, next_dram, next_bytes, next_slot,
                          next_dst, wait_pack);
        return;
    }
    constexpr uint32_t bcast = Row1 ? 1u : 0u;
    const uint32_t tile_bytes = (wfmt == TT_Q38_WFMT_BFP4) ? 144u : (wfmt == TT_Q38_WFMT_BFP8 ? 272u : 512u);
    if (!wait_pack)
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK);
    set_base_pipelined(L1Base::Pack, out_addr);
    if constexpr (Row1) {
        TTI_ZEROACC(1u, 0u, 0u, 0u, 0u);
        TTI_ZEROACC(1u, 0u, 0u, 0u, 1u);
    } else {
        TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
    }
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 10u);

    for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
        const uint32_t rem = k_tiles - first_t;
        const uint32_t ct = (rem < 128u) ? rem : 128u;
        if (first_t > 0u) {
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
        }
        set_cfg_pipelined(65u, (ct << 16) | 16u);
        set_base_pipelined(L1Base::Unpack0, stage_addr + first_t * tile_bytes);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);

        const uint32_t full4 = ct & ~3u;
        if (full4 > 0u) {
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
            TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            if constexpr (Row1) {
                for (uint32_t k = 4u; k < full4; k += 4u)
                    TTI_REPLAY(0u, 7u, 0u, 0u);
                TTI_REPLAY(3u, 4u, 0u, 0u);
            } else {
                for (uint32_t k = 4u; k < full4; k += 4u)
                    TTI_REPLAY(8u, 7u, 0u, 0u);
                TTI_REPLAY(11u, 4u, 0u, 0u);
            }
        }
        const uint32_t tail = ct & 3u;
        if (tail >= 2u) {
            TTI_SETADCXX(1u, 511u, 0u);
            if constexpr (Row1)
                TTI_SETADCXX(2u, 31u, 0u);
            else
                TTI_SETADCXX(2u, 255u, 0u);
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 2u);
            TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_MVMUL(0u, bcast, 2u, 0u);
            TTI_MVMUL(3u, bcast, 7u, 8u);
        }
        if (tail & 1u) {
            TTI_SETADCXX(1u, 255u, 0u);
            if constexpr (Row1)
                tensix_instruction(TT_OP_SETADCXX(2u, (tail == 3u) ? 47u : 15u, (tail == 3u) ? 32u : 0u));
            else
                tensix_instruction(TT_OP_SETADCXX(2u, (tail == 3u) ? 383u : 127u, (tail == 3u) ? 256u : 0u));
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_MVMUL(3u, bcast, 7u, 0u);
        }
        if (tail != 0u) {
            TTI_SETADCXX(1u, 1023u, 0u);
            if constexpr (Row1)
                TTI_SETADCXX(2u, 63u, 0u);
            else
                TTI_SETADCXX(2u, 511u, 0u);
        }
    }

    if (next_bytes != 0u) {
        wait_tensix(WAIT_UNPACK0);
        noc_read_async(next_coord, next_dram, next_dst ? next_dst : stage_addr, next_bytes, next_slot);
    }

    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    sfpu_fold_rows(Row1);
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    if constexpr (Row1) {
        TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
    } else {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
    }
    if (wait_pack)
        wait_tensix(WAIT_PACK);
}

// Compact Row1 two-phase HiFi2 4-tile loop shared by mvmul_strip_hifi2, mvmul_strip_2seg_lofi, and mvmul_strip_r1_acc_dst.
// Caller must already have issued the initial k = 0 UNPACR pair for full4 > 0 (a multiple of 4).
[[gnu::noinline, gnu::optimize("Os")]] static void mvmul_r1_hifi2_full4(uint32_t full4) {
    for (uint32_t k = 0u; k < full4; k += 4u) {
        if (k > 0u) {
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
            TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
        TTI_MVMUL(0u, 1u, 2u, 0u);
        TTI_MVMUL(0u, 1u, 2u, 8u);
        TTI_MVMUL(0u, 1u, 2u, 0u);
        TTI_MVMUL(0u, 1u, 4u, 8u);
        TTI_MVMUL(0u, 1u, 2u, 0u);
        TTI_MVMUL(0u, 1u, 2u, 8u);
        TTI_MVMUL(0u, 1u, 2u, 0u);
        TTI_MVMUL(3u, 1u, 7u, 8u);
    }
}

// Compact cold BF16-HiFi2 MVMUL (only used by non-default --router-fmt bf16 / --shexp-fmt bf16 / bench / TT_BM_FLAG_HIFI2!).
[[gnu::noinline, gnu::optimize("Os")]] static void mvmul_strip_hifi2(uint32_t stage_addr, uint32_t out_addr,
                                                                     uint32_t k_tiles, uint32_t wfmt, bool row1,
                                                                     uint32_t next_coord = 0u, uint32_t next_dram = 0u,
                                                                     uint32_t next_bytes = 0u, uint32_t next_slot = 0u,
                                                                     uint32_t next_dst = 0u, bool wait_pack = true) {
    const uint32_t bcast = row1 ? 1u : 0u;
    const uint32_t tile_bytes = (wfmt == TT_Q38_WFMT_BFP4) ? 144u : (wfmt == TT_Q38_WFMT_BFP8 ? 272u : 512u);
    if (!wait_pack)
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK);
    set_base_pipelined(L1Base::Pack, out_addr);
    if (row1) {
        TTI_ZEROACC(1u, 0u, 0u, 0u, 0u);
        TTI_ZEROACC(1u, 0u, 0u, 0u, 1u);
    } else {
        TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
    }
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 10u);
    for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
        const uint32_t rem = k_tiles - first_t;
        const uint32_t ct = (rem < 128u) ? rem : 128u;
        if (first_t > 0u)
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
        set_cfg_pipelined(65u, (ct << 16) | 16u);
        set_base_pipelined(L1Base::Unpack0, stage_addr + first_t * tile_bytes);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
        const uint32_t full4 = ct & ~3u;
        if (full4 > 0u) {
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
            TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            if (!row1) {
                for (uint32_t k = 4u; k < full4; k += 4u)
                    TTI_REPLAY(16u, 11u, 0u, 0u);
                TTI_REPLAY(19u, 8u, 0u, 0u);
            } else {
                mvmul_r1_hifi2_full4(full4);
            }
        }
        const uint32_t tail = ct & 3u;
        if (tail >= 2u) {
            TTI_SETADCXX(1u, 511u, 0u);
            tensix_instruction(TT_OP_SETADCXX(2u, row1 ? 31u : 255u, 0u));
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 2u);
            TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            tensix_instruction(TT_OP_MVMUL(0u, bcast, 2u, 0u));
            tensix_instruction(TT_OP_MVMUL(0u, bcast, 4u, 8u));
            tensix_instruction(TT_OP_MVMUL(0u, bcast, 2u, 0u));
            tensix_instruction(TT_OP_MVMUL(3u, bcast, 7u, 8u));
        }
        if (tail & 1u) {
            TTI_SETADCXX(1u, 255u, 0u);
            const uint32_t hi = row1 ? ((tail == 3u) ? 47u : 15u) : ((tail == 3u) ? 383u : 127u);
            const uint32_t lo = row1 ? ((tail == 3u) ? 32u : 0u) : ((tail == 3u) ? 256u : 0u);
            tensix_instruction(TT_OP_SETADCXX(2u, hi, lo));
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            tensix_instruction(TT_OP_MVMUL(0u, bcast, 4u, 0u));
            tensix_instruction(TT_OP_MVMUL(3u, bcast, 7u, 0u));
        }
        if (tail != 0u) {
            TTI_SETADCXX(1u, 1023u, 0u);
            tensix_instruction(TT_OP_SETADCXX(2u, row1 ? 63u : 511u, 0u));
        }
    }
    if (next_bytes != 0u) {
        wait_tensix(WAIT_UNPACK0);
        noc_read_async(next_coord, next_dram, next_dst ? next_dst : stage_addr, next_bytes, next_slot);
    }
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    sfpu_fold_rows(row1);
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    if (row1) {
        TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
    } else {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
    }
    if (wait_pack)
        wait_tensix(WAIT_PACK);
}

template<bool HiFi2, bool Row1>
static inline void mvmul_strip(uint32_t stage_addr, uint32_t out_addr, uint32_t k_tiles, uint32_t wfmt,
                               uint32_t next_coord = 0u, uint32_t next_dram = 0u, uint32_t next_bytes = 0u,
                               uint32_t next_slot = 0u, uint32_t next_dst = 0u, bool wait_pack = true) {
    if constexpr (HiFi2) {
        mvmul_strip_hifi2(stage_addr, out_addr, k_tiles, wfmt, Row1, next_coord, next_dram, next_bytes, next_slot,
                          next_dst, wait_pack);
    } else {
        mvmul_strip_lofi<Row1>(stage_addr, out_addr, k_tiles, wfmt, next_coord, next_dram, next_bytes, next_slot,
                               next_dst, wait_pack);
    }
}

// Row1 LoFi (BFP4/BFP8) MVMUL accumulating `wt * y` directly into FP32 Dst[dst_row, dst_row+2]
// (`dst_row = 16 + rr * 4`, fits ALL 32 rows in Dst[16..143] simultaneously!).
// Uses hardware-pipelined WRCFG (`set_base_pipelined`) -> ZERO CPU wait_tensix/PHYS_RD32/FENCE per route!
static inline void mvmul_strip_r1_acc_dst(uint32_t stage_addr, uint32_t x_addr, uint32_t k_tiles, uint32_t dst_row,
                                          float wt, bool first_acc, bool new_stage = true, uint32_t next_coord = 0u,
                                          uint32_t next_dram = 0u, uint32_t next_bytes = 0u, uint32_t next_slot = 0u) {
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
    if (new_stage) {
        set_base_pipelined(L1Base::Unpack0, stage_addr);
    }
    if (g_mvmul_cfg.x_addr != x_addr) {
        set_base_pipelined(L1Base::Unpack1, x_addr);
        g_mvmul_cfg.x_addr = x_addr;
    }
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
    TTI_ZEROACC(1u, 0u, 0u, 0u, 0u);
    TTI_ZEROACC(1u, 0u, 0u, 0u, 1u);
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 10u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
    const bool hifi2 = g_bm_hifi2 && (g_mvmul_cfg.wfmt == TT_Q38_WFMT_BFP8);
    const uint32_t full4 = k_tiles & ~3u;
    if (full4 > 0u) {
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
        TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        if (hifi2) {
            mvmul_r1_hifi2_full4(full4);
        } else {
            for (uint32_t k = 4u; k < full4; k += 4u) {
                TTI_REPLAY(0u, 7u, 0u, 0u);
            }
            TTI_REPLAY(3u, 4u, 0u, 0u);
        }
    }
    if ((k_tiles & 3u) == 2u) {
        TTI_SETADCXX(1u, 511u, 0u);
        TTI_SETADCXX(2u, 31u, 0u);
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_INCADCZW(1u, 0u, 0u, 0u, 2u);
        TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_MVMUL(0u, 1u, 2u, 0u);
        if (hifi2) {
            TTI_MVMUL(0u, 1u, 4u, 8u);
            TTI_MVMUL(0u, 1u, 2u, 0u);
        }
        TTI_MVMUL(3u, 1u, 7u, 8u);
        TTI_SETADCXX(1u, 1023u, 0u);
        TTI_SETADCXX(2u, 63u, 0u);
    }
    if (next_bytes != 0u) {
        wait_tensix(WAIT_UNPACK0);
        noc_read_async(next_coord, next_dram, stage_addr, next_bytes, next_slot);
    }
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 2u);
    TTI_SFPLOAD(2u, 3u, 0u, 8u);
    TTI_SFPLOAD(3u, 3u, 0u, 10u);
    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
    TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
    const uint32_t wbits = q38_f32_to_u32(wt);
    tensix_instruction(TT_OP_SFPLOADI(4u, 8u, wbits >> 16));
    tensix_instruction(TT_OP_SFPLOADI(4u, 10u, wbits & 0xFFFFu));
    if (first_acc) {
        TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
        TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
    } else {
        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, dst_row));
        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, dst_row + 2u));
        TTI_SFPMAD(0u, 4u, 2u, 0u, 0u);
        TTI_SFPMAD(1u, 4u, 3u, 1u, 0u);
    }
    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dst_row));
    tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, dst_row + 2u));
}

// Pack ALL `rows` FP32 accumulators from Dst[16 + rr * 4] into contiguous `out_base` (`rows * 64 B`)!
// Pipelined WRCFG Pack base -> ZERO per-row CPU wait_tensix(WAIT_PACK) stalls (1 drain at end)!
[[gnu::noinline, gnu::optimize("Os")]] static void mvmul_pack_dst_rows_r1(uint32_t out_base, uint32_t rows,
                                                                          uint32_t seen_mask) {
    bool any_pacr = false;
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    for (uint32_t rr = 0u; rr < rows; ++rr) {
        const uint32_t dst_addr = out_base + rr * 64u;
        if (seen_mask & (1u << rr)) {
            if (any_pacr)
                TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_PACK);
            set_base_pipelined(L1Base::Pack, dst_addr);
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, 16u + rr * 4u));
            TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
            any_pacr = true;
        } else {
            auto *zp = (uint32_t *)dst_addr;
            for (uint32_t l = 0u; l < 16u; ++l)
                zp[l] = 0u;
        }
    }
    if (any_pacr)
        wait_tensix(WAIT_PACK);
    TTI_SETADC(4u, 0u, 1u, 0u);
    FENCE_L1();
}

// Compute ONE L1-staged weight strip across all `n_groups` (1..4) of 8 rows WITHOUT re-reading DRAM!
// Fires `next_bytes` async DRAM prefetch into `stage_addr` on the final group `g == n_groups - 1`.
[[gnu::noinline, gnu::optimize("Os")]] static void
mvmul_strip_groups_impl(bool hifi2, uint32_t stage_addr, uint32_t x_base, uint32_t x_group_stride, uint32_t out_base,
                        uint32_t out_group_stride, uint32_t k_tiles, uint32_t wfmt, uint32_t rows, uint32_t next_coord,
                        uint32_t next_dram, uint32_t next_bytes, uint32_t next_slot) {
    if (g_mvmul_cfg.row1 == 1u) {
        if (hifi2)
            mvmul_strip_hifi2(stage_addr, out_base, k_tiles, wfmt, true, next_coord, next_dram, next_bytes, next_slot);
        else
            mvmul_strip_lofi<true>(stage_addr, out_base, k_tiles, wfmt, next_coord, next_dram, next_bytes, next_slot);
        return;
    }
    const uint32_t ng = (rows + 7u) >> 3;
    for (uint32_t g = 0u; g < ng; ++g) {
        const uint32_t xg = x_base + g * x_group_stride;
        if (g_mvmul_cfg.x_addr != xg) {
            set_base_pipelined(L1Base::Unpack1, xg);
            g_mvmul_cfg.x_addr = xg;
        }
        const bool last = (g + 1u == ng);
        const uint32_t nc = last ? next_coord : 0u, na = last ? next_dram : 0u, nb = last ? next_bytes : 0u;
        if (hifi2)
            mvmul_strip_hifi2(stage_addr, out_base + g * out_group_stride, k_tiles, wfmt, false, nc, na, nb, next_slot);
        else
            mvmul_strip_lofi<false>(stage_addr, out_base + g * out_group_stride, k_tiles, wfmt, nc, na, nb, next_slot);
    }
}

template<bool HiFi2>
static inline void mvmul_strip_groups(uint32_t stage_addr, uint32_t x_base, uint32_t x_group_stride, uint32_t out_base,
                                      uint32_t out_group_stride, uint32_t k_tiles, uint32_t wfmt, uint32_t rows,
                                      uint32_t next_coord = 0u, uint32_t next_dram = 0u, uint32_t next_bytes = 0u,
                                      uint32_t next_slot = 0u) {
    mvmul_strip_groups_impl(HiFi2, stage_addr, x_base, x_group_stride, out_base, out_group_stride, k_tiles, wfmt, rows,
                            next_coord, next_dram, next_bytes, next_slot);
}

// Compute ONE L1-staged 2-segment BFP8-LoFi strip (`seg_tiles` tiles from x0 + `seg_tiles` tiles from x1,
// e.g. 96+96 = 192 K-tiles for 4-chip GDN/QSA out_proj directly out of `[chip][group][96 tiles]` ERISC1 AG layout!)
// accumulating both segments directly in Dst with ZERO repack & pipelined WRCFG!
[[gnu::noinline]] static void mvmul_strip_2seg_lofi(uint32_t stage_addr, uint32_t x0_addr, uint32_t x1_addr,
                                                    uint32_t out_addr, uint32_t seg_tiles, bool row1,
                                                    uint32_t next_coord = 0u, uint32_t next_dram = 0u,
                                                    uint32_t next_bytes = 0u, uint32_t next_slot = 0u) {
    const uint32_t seg_bytes = seg_tiles * 272u;
    set_base_pipelined(L1Base::Pack, out_addr);
    if (row1) {
        TTI_ZEROACC(1u, 0u, 0u, 0u, 0u);
        TTI_ZEROACC(1u, 0u, 0u, 0u, 1u);
    } else {
        TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
    }
    set_cfg_pipelined(65u, (seg_tiles << 16) | 16u);
    const uint32_t x_addrs[2] = {x0_addr, x1_addr};
    for (uint32_t seg = 0u; seg < 2u; ++seg) {
        if (seg > 0u) {
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
        }
        set_base_pipelined(L1Base::Unpack1, x_addrs[seg]);
        set_base_pipelined(L1Base::Unpack0, stage_addr + seg * seg_bytes);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 10u);
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
        TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        if (row1) {
            if (g_bm_hifi2) {
                mvmul_r1_hifi2_full4(seg_tiles);
            } else {
                for (uint32_t k = 4u; k < seg_tiles; k += 4u) {
                    TTI_REPLAY(0u, 7u, 0u, 0u);
                }
                TTI_REPLAY(3u, 4u, 0u, 0u);
            }
        } else if (g_bm_hifi2) {
            for (uint32_t k = 4u; k < seg_tiles; k += 4u) {
                TTI_REPLAY(16u, 11u, 0u, 0u);
            }
            TTI_REPLAY(19u, 8u, 0u, 0u);
        } else {
            for (uint32_t k = 4u; k < seg_tiles; k += 4u) {
                TTI_REPLAY(8u, 7u, 0u, 0u);
            }
            TTI_REPLAY(11u, 4u, 0u, 0u);
        }
    }
    g_mvmul_cfg.x_addr = x1_addr;
    if (next_bytes != 0u) {
        wait_tensix(WAIT_UNPACK0);
        noc_read_async(next_coord, next_dram, stage_addr, next_bytes, next_slot);
    }
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    sfpu_fold_rows(row1);
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    if (row1) {
        TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
    } else {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
    }
    wait_tensix(WAIT_PACK);
}

} // namespace q38bm
