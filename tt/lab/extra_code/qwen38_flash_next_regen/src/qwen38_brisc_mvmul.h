// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Tensix initialization and unified R=1..8 MVMUL kernel (BFP4-LoFi, BFP8-HiFi2, BF16-HiFi2)
// supporting both BF16 and FP32 outputs and non-multiple-of-4 K tails (e.g. K=160 -> 10 tiles).
#pragma once

#include "ckernel_ops.h"
#include "qwen38_brisc_noc.h"

namespace q38fw {

static inline void wait_tensix(uint32_t wait_mask) {
    volatile uint32_t *done = (volatile uint32_t *)(TENSIX_REGFILE_BASE + 63u * sizeof(uint32_t));
    *done = 0u;
    while (*done) {
    }
    tensix_instruction(TT_OP_STALLWAIT(STALL_THCON, wait_mask));
    TTI_SETDMAREG(0u, 1u, 0u, 126u);
    while (!*done) {
    }
}

static inline void set_base_cfg(L1Base base, uint32_t l1_addr) {
    cfg(uint32_t(base), l1_addr / 16u - 1u);
}

static inline void brisc_tensix_init() {
    static constexpr uint32_t cleared[] = {0u, 1u, 2u, 3u, 7u, 11u, 41u};
    for (const uint32_t reg : cleared) {
        tensix_instruction(TT_OP_SETC16(reg, 0u));
    }
    cfg(0u, 0u);
    for (uint32_t reg = 180u; reg < 184u; ++reg) {
        cfg(reg, 0u);
    }
    cfg(2u, 0x00000000u);
    cfg(20u, 0x00000000u);
    cfg(24u, 0x0000FFFFu);
    cfg(28u, 0x00000100u);
    cfg(50u, 0x00000100u);
    cfg(56u, 0x00100000u);
    cfg(59u, 0x00000100u);
    cfg(84u, 0x00400040u);

    // Unpacker 1: 4 K-tiles of [8 rows x 16 cols] BF16 = 512 BF16 = 1024 B per Y step.
    cfg(112u, (512u << 16) | 0x10u | uint32_t(DataFormat::BF16));
    cfg(113u, 0x00000008u);
    cfg(120u, uint32_t(DataFormat::BF16));
    cfg(121u, 0x00000003u);

    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    TTI_ZEROACC(3u, 0u, 0u, 0u, 0u);

    // Math AddrMods for unified R=1..8 MVMUL.
    TTI_SETC16(12u, 0x0000u);
    TTI_SETC16(28u, 0x0000u);
    TTI_SETC16(14u, 0x0810u); // AddrMod2: SrcA += 16, SrcB += 8
    TTI_SETC16(30u, 0x0000u);
    TTI_SETC16(16u, 0x8080u); // AddrMod4: rewind A/B, advance fidelity
    TTI_SETC16(32u, 0x2000u);
    TTI_SETC16(19u, 0x8080u); // AddrMod7: clear A/B & fidelity
    TTI_SETC16(35u, 0x8000u);

    // Packer AddrMods.
    TTI_SETC16(37u, 0x0000u);
    TTI_SETC16(38u, 0x0004u); // AddrMod1: source Y += 4 rows
    TTI_SETC16(39u, 0x0820u); // AddrMod2: clear source Y/carry & dest Y

    TTI_SETADCXX(1u, 1023u, 0u);
    TTI_SETADCXX(2u, 511u, 0u);
    TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(4u, 15u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

    // Firmware-wide SFPU constants: LReg13 = log2(e) (0x3FB8AA3B), LReg14 = ln(2) (0x3F317218).
    tensix_instruction(TT_OP_SFPLOADI(0u, 8u, 0x3FB8u));
    tensix_instruction(TT_OP_SFPLOADI(0u, 10u, 0xAA3Bu));
    TTI_SFPCONFIG(0u, 13u, 0u);
    tensix_instruction(TT_OP_SFPLOADI(0u, 8u, 0x3F31u));
    tensix_instruction(TT_OP_SFPLOADI(0u, 10u, 0x7218u));
    TTI_SFPCONFIG(0u, 14u, 0u);

    // Record hardware REPLAY bodies for R=1 MVMUL inner loops:
    //   slot 0..6   (7 insns):  LoFi R=1 unpack64 + math64
    //   slot 8..19  (12 insns): HiFi2 R=1 unpack64 + math64
    TTI_REPLAY(0u, 7u, 0u, 1u);
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
    TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_MVMUL(0u, 1u, 2u, 0u);
    TTI_MVMUL(0u, 1u, 2u, 8u);
    TTI_MVMUL(0u, 1u, 2u, 0u);
    TTI_MVMUL(3u, 1u, 7u, 8u);

    //   slot 8..18  (11 insns): HiFi2 R=1 unpack64 + math64
    TTI_REPLAY(8u, 11u, 0u, 1u);
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
    TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_MVMUL(0u, 1u, 2u, 0u);
    TTI_MVMUL(0u, 1u, 2u, 8u);
    TTI_MVMUL(0u, 1u, 2u, 0u);
    TTI_MVMUL(0u, 1u, 4u, 8u);
    TTI_MVMUL(0u, 1u, 2u, 0u);
    TTI_MVMUL(0u, 1u, 2u, 8u);
    TTI_MVMUL(0u, 1u, 2u, 0u);
    TTI_MVMUL(3u, 1u, 7u, 8u);

    //   slot 20..30 (11 insns): HiFi2 R=2..8 unpack64 + math64 (prefix 20..25 also serves LoFi R=2..8!)
    TTI_REPLAY(20u, 11u, 0u, 1u);
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
    TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_MVMUL(0u, 0u, 2u, 0u);
    TTI_MVMUL(0u, 0u, 2u, 8u);
    TTI_MVMUL(0u, 0u, 2u, 0u);
    TTI_MVMUL(0u, 0u, 4u, 8u);
    TTI_MVMUL(0u, 0u, 2u, 0u);
    TTI_MVMUL(0u, 0u, 2u, 8u);
    TTI_MVMUL(0u, 0u, 2u, 0u);
    TTI_MVMUL(3u, 0u, 7u, 8u);

    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    FENCE();
}

static inline void hw_init() {
    // Disable Blackhole non-coherent L1 D$ (bit 3) and Tensix store gathering (bit 18).
    __asm__ volatile("fence\n"
                     "li t1, 0x8\n"
                     "csrrs zero, 0x7c0, t1\n"
                     "li t1, 0x2\n"
                     "csrrs zero, 0x7c0, t1\n"
                     "li t1, 0x1\n"
                     "slli t1, t1, 18\n"
                     "fence\n"
                     "csrrs zero, 0x7c0, t1\n"
                     "li t1, 0x2\n"
                     "csrrc zero, 0x7c0, t1\n"
                     "fence\n" ::
                         : "t1", "memory");
    // Keep NIU command FIFOs disabled (bit 16 = 0, matching brisc_mm.cpp) so NOC_CMD_CTRL guarantees backpressure
    // and eliminates silent FIFO drops or stale FIFO replay across resets!
    PHYS_WR32(NOC0_BASE + 0x100u, PHYS_RD32(NOC0_BASE + 0x100u) & ~(1u << 16));
    PHYS_WR32(NOC1_BASE + 0x100u, PHYS_RD32(NOC1_BASE + 0x100u) & ~(1u << 16));
    PHYS_WR32(NOC0_BASE + NOC_COUNTER_CLEAR, 0xFFFFu);
    PHYS_WR32(NOC1_BASE + NOC_COUNTER_CLEAR, 0xFFFFu);
    noc_wait_cmd_all(NOC0_BASE);
    noc_wait_cmd_all(NOC1_BASE);
    brisc_tensix_init();
}

static inline void sfpu_fold_1row() {
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 2u);
    TTI_SFPLOAD(2u, 3u, 0u, 8u);
    TTI_SFPLOAD(3u, 3u, 0u, 10u);
    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
    TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
    TTI_SFPSTORE(0u, 3u, 0u, 0u);
    TTI_SFPSTORE(1u, 3u, 0u, 2u);
}

static inline void sfpu_fold_8rows() {
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 2u);
    TTI_SFPLOAD(2u, 3u, 0u, 8u);
    TTI_SFPLOAD(3u, 3u, 0u, 10u);
    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
    TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
    TTI_SFPSTORE(0u, 3u, 0u, 0u);
    TTI_SFPSTORE(1u, 3u, 0u, 2u);

    TTI_SFPLOAD(0u, 3u, 0u, 4u);
    TTI_SFPLOAD(1u, 3u, 0u, 6u);
    TTI_SFPLOAD(2u, 3u, 0u, 12u);
    TTI_SFPLOAD(3u, 3u, 0u, 14u);
    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
    TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
    TTI_SFPSTORE(0u, 3u, 0u, 4u);
    TTI_SFPSTORE(1u, 3u, 0u, 6u);
}

static inline void mvmul_unpack64_r8() {
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
    TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
}

template<bool HiFi2, bool Row1> static inline void mvmul_math64() {
    constexpr uint32_t bcast = Row1 ? 1u : 0u;
    TTI_MVMUL(0u, bcast, 2u, 0u);
    TTI_MVMUL(0u, bcast, 2u, 8u);
    TTI_MVMUL(0u, bcast, 2u, 0u);
    if constexpr (!HiFi2) {
        TTI_MVMUL(3u, bcast, 7u, 8u);
    } else {
        TTI_MVMUL(0u, bcast, 4u, 8u);
        TTI_MVMUL(0u, bcast, 2u, 0u);
        TTI_MVMUL(0u, bcast, 2u, 8u);
        TTI_MVMUL(0u, bcast, 2u, 0u);
        TTI_MVMUL(3u, bcast, 7u, 8u);
    }
}

static inline void mvmul_setup(uint32_t wfmt, uint32_t k_tiles, uint32_t x_act_addr, bool fp32_out, bool row1 = false) {
    const DataFormat df = (wfmt == TT_Q38_WFMT_BFP4)   ? DataFormat::BFP4
                          : (wfmt == TT_Q38_WFMT_BFP8) ? DataFormat::BFP8
                                                       : DataFormat::BF16;
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t out_df = fp32_out ? uint32_t(DataFormat::FP32) : bf16;
    cfg(1u, (uint32_t(df) << 17) | (bf16 << 21) | (out_df << 25) | (1u << 29));
    cfg(18u, 1u);
    cfg(70u, fp32_out ? 0x00000001u : 0x00000551u);
    cfg(71u, 0u);
    cfg(12u, (fp32_out ? 64u : 32u) << 16);

    const uint32_t transpose = (wfmt == TT_Q38_WFMT_BF16) ? 0u : 1u;
    cfg(64u, (16u << 16) | 0x10u | uint32_t(df));
    cfg(65u, (k_tiles << 16) | 16u);
    cfg(72u, uint32_t(df) | (transpose << 8));
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    TTI_SETC16(5u, 4u);

    cfg(112u, ((row1 ? 64u : 512u) << 16) | 0x10u | bf16);
    if (row1) {
        TTI_SETC16(14u, 0x0110u); // SrcA += 16, SrcB += 1
    } else {
        TTI_SETC16(14u, 0x0810u); // SrcA += 16, SrcB += 8
    }

    set_base_cfg(L1Base::Unpack1, x_act_addr);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack1) * 4u);
    TTI_SETADC(1u, 0u, 2u, 0u);
    TTI_SETADC(1u, 1u, 1u, 0u);
    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADC(4u, 0u, 1u, 0u);
    TTI_SETADCXX(1u, 1023u, 0u);
    if (row1) {
        TTI_SETADCXX(2u, 63u, 0u);
    } else {
        TTI_SETADCXX(2u, 511u, 0u);
    }
    TTI_SETADCXX(4u, 15u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}

template<bool HiFi2, bool Row1 = false>
static inline void mvmul_one_strip(uint32_t stage_addr, uint32_t out_addr, uint32_t k_tiles, uint32_t wfmt,
                                   uint32_t next_dnoc = 0u, uint32_t next_dram_addr = 0u, uint32_t next_bytes = 0u,
                                   uint32_t next_slot = 0u, uint32_t chunk_tiles = 128u) {
    const uint32_t tile_bytes = (wfmt == TT_Q38_WFMT_BFP4) ? 144u : (wfmt == TT_Q38_WFMT_BFP8 ? 272u : 512u);
    set_base_cfg(L1Base::Pack, out_addr);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Pack) * 4u);
    if constexpr (Row1) {
        TTI_ZEROACC(1u, 0u, 0u, 0u, 0u);
        TTI_ZEROACC(1u, 0u, 0u, 0u, 1u);
    } else {
        TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
    }
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 10u);

    for (uint32_t first_t = 0u; first_t < k_tiles; first_t += chunk_tiles) {
        const uint32_t rem = k_tiles - first_t;
        const uint32_t ct = (rem < chunk_tiles) ? rem : chunk_tiles;
        if (first_t > 0u) {
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
        }
        cfg(65u, (ct << 16) | 16u);
        set_base_cfg(L1Base::Unpack0, stage_addr + first_t * tile_bytes);
        (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack0) * 4u);
        FENCE();
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);

        const uint32_t full4 = ct & ~3u;
        if (full4 > 0u) {
            mvmul_unpack64_r8();
            if constexpr (Row1 && !HiFi2) {
                for (uint32_t k = 4u; k < full4; k += 4u) {
                    TTI_REPLAY(0u, 7u, 0u, 0u);
                }
                TTI_REPLAY(3u, 4u, 0u, 0u);
            } else if constexpr (Row1 && HiFi2) {
                for (uint32_t k = 4u; k < full4; k += 4u) {
                    TTI_REPLAY(8u, 11u, 0u, 0u);
                }
                TTI_REPLAY(11u, 8u, 0u, 0u);
            } else if constexpr (!Row1 && HiFi2) {
                for (uint32_t k = 4u; k < full4; k += 4u) {
                    TTI_REPLAY(20u, 11u, 0u, 0u);
                }
                TTI_REPLAY(23u, 8u, 0u, 0u);
            } else {
                for (uint32_t k = 4u; k < full4; k += 4u) {
                    TTI_REPLAY(20u, 6u, 0u, 0u);
                    TTI_MVMUL(3u, 0u, 7u, 8u);
                }
                TTI_REPLAY(23u, 3u, 0u, 0u);
                TTI_MVMUL(3u, 0u, 7u, 8u);
            }
        }
        const uint32_t tail = ct & 3u;
        if (tail >= 2u) {
            constexpr uint32_t bcast = Row1 ? 1u : 0u;
            TTI_SETADCXX(1u, 511u, 0u);
            if constexpr (Row1) {
                TTI_SETADCXX(2u, 31u, 0u);
            } else {
                TTI_SETADCXX(2u, 255u, 0u);
            }
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 2u);
            TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            if (tail == 3u) {
                TTI_INCADCZW(2u, 0u, 0u, 0u, 2u);
            }
            TTI_MVMUL(0u, bcast, 2u, 0u);
            if constexpr (!HiFi2) {
                TTI_MVMUL(3u, bcast, 7u, 8u);
            } else {
                TTI_MVMUL(0u, bcast, 4u, 8u);
                TTI_MVMUL(0u, bcast, 2u, 0u);
                TTI_MVMUL(3u, bcast, 7u, 8u);
            }
        }
        if (tail & 1u) {
            constexpr uint32_t bcast = Row1 ? 1u : 0u;
            TTI_SETADCXX(1u, 255u, 0u);
            if constexpr (Row1) {
                TTI_SETADCXX(2u, 15u, 0u);
            } else {
                TTI_SETADCXX(2u, 127u, 0u);
            }
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            if constexpr (!HiFi2) {
                TTI_MVMUL(3u, bcast, 7u, 0u);
            } else {
                TTI_MVMUL(0u, bcast, 4u, 0u);
                TTI_MVMUL(3u, bcast, 7u, 0u);
            }
        }
        if (tail != 0u) {
            TTI_SETADCXX(1u, 1023u, 0u);
            if constexpr (Row1) {
                TTI_SETADCXX(2u, 63u, 0u);
            } else {
                TTI_SETADCXX(2u, 511u, 0u);
            }
        }
    }

    // Issue next DRAM prefetch into `stage_addr` as soon as UNPACK0 finishes reading it (overlaps SFPU+PACR!).
    if (next_bytes != 0u) {
        wait_tensix(WAIT_UNPACK0);
        noc_read_chunked_async(next_dnoc, g_cfg.dram_coord, next_dram_addr, stage_addr, next_bytes, next_slot, 0u);
    }

    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    if constexpr (Row1) {
        sfpu_fold_1row();
        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
        TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
    } else {
        sfpu_fold_8rows();
        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
    }
    wait_tensix(WAIT_PACK);
}

static inline uint32_t run_local_mat(const Qwen38MatDesc &mat, uint32_t x_act_addr, uint32_t out_l1, bool fp32_out,
                                     uint32_t rows = TT_Q38_MAX_ROWS) {
    uint32_t s0 = 0u;
    uint32_t s1 = 0u;
    q38_strip_range(mat.total_strips, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
    const uint32_t count = s1 - s0;
    if (count == 0u) {
        return 0u;
    }

    const bool row1 = (rows == 1u);
    const uint32_t k_tiles = mat.cols / 16u;
    const uint32_t dnoc = noc_base(g_cfg.dram_noc);
    const bool quarter_packed = (mat.dram_addr & 1u) != 0u;
    const uint32_t chunk_tiles = quarter_packed ? 40u : 128u;
    const uint32_t dram_base = (mat.dram_addr & ~63u) + g_cfg.dram_sub * mat.max_strips_per_w * mat.strip_bytes;
    const uint32_t out_stride = row1 ? (fp32_out ? 64u : 32u) : (fp32_out ? 512u : 256u);
    const bool hifi2 = (mat.wfmt == TT_Q38_WFMT_BF16) || (mat.wfmt == TT_Q38_WFMT_BFP8 && !g_bfp8_lofi);
    mvmul_setup(mat.wfmt, k_tiles, x_act_addr, fp32_out, row1);

    if (mat.strip_bytes > TT_Q38_L1_W_SLOT_STRIDE) {
        for (uint32_t i = 0u; i < count; ++i) {
            noc_read_chunked_async(dnoc, g_cfg.dram_coord, dram_base + i * mat.strip_bytes, TT_Q38_L1_W_STAGE_ADDR,
                                   mat.strip_bytes, 0u, 0u);
            noc_wait_id(dnoc, 0u);
            if (row1) {
                mvmul_one_strip<true, true>(TT_Q38_L1_W_STAGE_ADDR, out_l1 + i * out_stride, k_tiles, mat.wfmt, 0u, 0u,
                                            0u, 0u, chunk_tiles);
            } else {
                mvmul_one_strip<true, false>(TT_Q38_L1_W_STAGE_ADDR, out_l1 + i * out_stride, k_tiles, mat.wfmt, 0u, 0u,
                                             0u, 0u, chunk_tiles);
            }
        }
        FENCE();
        return count;
    }

    for (uint32_t i = 0u; i < 2u && i < count; ++i) {
        const uint32_t slot = i & 1u;
        noc_read_chunked_async(dnoc, g_cfg.dram_coord, dram_base + i * mat.strip_bytes,
                               TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE, mat.strip_bytes, slot, 0u);
    }
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t slot = i & 1u;
        noc_wait_id(dnoc, slot);
        const uint32_t stage = TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE;
        const uint32_t dst = out_l1 + i * out_stride;
        const uint32_t naddr = (i + 2u < count) ? (dram_base + (i + 2u) * mat.strip_bytes) : 0u;
        const uint32_t nbytes = (i + 2u < count) ? mat.strip_bytes : 0u;
        if (row1) {
            if (hifi2) {
                mvmul_one_strip<true, true>(stage, dst, k_tiles, mat.wfmt, dnoc, naddr, nbytes, slot, chunk_tiles);
            } else {
                mvmul_one_strip<false, true>(stage, dst, k_tiles, mat.wfmt, dnoc, naddr, nbytes, slot, chunk_tiles);
            }
        } else {
            if (hifi2) {
                mvmul_one_strip<true, false>(stage, dst, k_tiles, mat.wfmt, dnoc, naddr, nbytes, slot, chunk_tiles);
            } else {
                mvmul_one_strip<false, false>(stage, dst, k_tiles, mat.wfmt, dnoc, naddr, nbytes, slot, chunk_tiles);
            }
        }
    }
    FENCE();
    return count;
}

// 4x K-split (K=2560 -> 4 x 640) for narrow high-K matrices (gr.down_proj 21 strips, moe.router_mat 32 strips),
// supporting BOTH rows==1 (flat) and rows=2..8 (tiled [8x16])!
static inline void run_local_mat_ksplit4(const Qwen38MatDesc &mat, uint32_t x_act_addr, uint32_t coord_aux,
                                         uint32_t part_stride, uint32_t rows = 1u) {
    const uint32_t sub_cnt = g_cfg.num_workers / TT_Q38_DRAM_CHANNELS;
    const uint32_t ch_w0 = g_cfg.dram_ch * sub_cnt;
    uint32_t ch_s[8];
    uint32_t ch_owner_sub[8];
    uint32_t n_ch = 0u;
    for (uint32_t sub = 0u; sub < sub_cnt; ++sub) {
        uint32_t s0 = 0u, s1 = 0u;
        q38_strip_range(mat.total_strips, ch_w0 + sub, g_cfg.num_workers, s0, s1);
        for (uint32_t s = s0; s < s1; ++s) {
            ch_s[n_ch] = s;
            ch_owner_sub[n_ch] = sub;
            ++n_ch;
        }
    }
    const uint32_t total_tasks = n_ch * 4u;
    uint32_t task_s[4];
    uint32_t task_q[4];
    uint32_t task_dram[4];
    uint32_t tcnt = 0u;
    const uint32_t dram_base = mat.dram_addr & ~63u;
    const uint32_t q_bytes = mat.strip_bytes >> 2;
    for (uint32_t t = g_cfg.dram_sub; t < total_tasks; t += sub_cnt) {
        const uint32_t ls = t >> 2;
        const uint32_t q = t & 3u;
        task_s[tcnt] = ch_s[ls];
        task_q[tcnt] = q;
        task_dram[tcnt] = dram_base + ch_owner_sub[ls] * mat.strip_bytes + q * q_bytes;
        ++tcnt;
    }
    if (tcnt == 0u) {
        return;
    }
    const bool row1 = (rows == 1u);
    const uint32_t x_q_stride = row1 ? 1280u : 10240u; // 40 strips x (32 B or 256 B)
    const uint32_t out_stride = row1 ? 64u : 512u;
    const uint32_t post_bytes = rows * 64u;
    const uint32_t dnoc = noc_base(g_cfg.dram_noc);
    const uint32_t q_k_tiles = (mat.cols / 16u) >> 2; // 40 k-tiles
    const bool hifi2 = (mat.wfmt == TT_Q38_WFMT_BF16) || (mat.wfmt == TT_Q38_WFMT_BFP8 && !g_bfp8_lofi);
    mvmul_setup(mat.wfmt, q_k_tiles, x_act_addr + task_q[0] * x_q_stride, true, row1);
    for (uint32_t i = 0u; i < 2u && i < tcnt; ++i) {
        const uint32_t slot = i & 1u;
        noc_read_chunked_async(dnoc, g_cfg.dram_coord, task_dram[i],
                               TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE, q_bytes, slot, 0u);
    }
    for (uint32_t i = 0u; i < tcnt; ++i) {
        if (i > 0u) {
            set_base_cfg(L1Base::Unpack1, x_act_addr + task_q[i] * x_q_stride);
            (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack1) * 4u);
        }
        const uint32_t slot = i & 1u;
        noc_wait_id(dnoc, slot);
        const uint32_t stage = TT_Q38_L1_W_STAGE_ADDR + slot * TT_Q38_L1_W_SLOT_STRIDE;
        const uint32_t dst_loc = TT_Q38_SCRATCH_Y_LOCAL + i * out_stride;
        const uint32_t naddr = (i + 2u < tcnt) ? task_dram[i + 2u] : 0u;
        const uint32_t nbytes = (i + 2u < tcnt) ? q_bytes : 0u;
        if (row1) {
            if (hifi2) {
                mvmul_one_strip<true, true>(stage, dst_loc, q_k_tiles, mat.wfmt, dnoc, naddr, nbytes, slot);
            } else {
                mvmul_one_strip<false, true>(stage, dst_loc, q_k_tiles, mat.wfmt, dnoc, naddr, nbytes, slot);
            }
        } else {
            if (hifi2) {
                mvmul_one_strip<true, false>(stage, dst_loc, q_k_tiles, mat.wfmt, dnoc, naddr, nbytes, slot);
            } else {
                mvmul_one_strip<false, false>(stage, dst_loc, q_k_tiles, mat.wfmt, dnoc, naddr, nbytes, slot);
            }
        }
    }
    FENCE();
    for (uint32_t i = 0u; i < tcnt; ++i) {
        const uint32_t dst_addr = coord_aux + task_q[i] * part_stride + task_s[i] * post_bytes;
        const uint32_t src_addr = TT_Q38_SCRATCH_Y_LOCAL + i * out_stride;
        if (g_cfg.worker_idx == 0u) {
            auto *dp = (uint32_t *)dst_addr;
            const auto *sp = (const uint32_t *)src_addr;
            for (uint32_t w = 0u; w < post_bytes / 4u; ++w) {
                dp[w] = sp[w];
            }
        } else {
            noc_write_posted_coord(dst_addr, src_addr, post_bytes);
        }
    }
}

} // namespace q38fw
