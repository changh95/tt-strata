// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Dedicated B=1 (Row1) Tensix initialization and fast MVMUL engine for `brisc_qwen38_decode.cpp`:
// BFP4-LoFi, BFP8-LoFi (single fidelity phase), and BF16-HiFi2 with cached Tensix config,
// double-buffered nearest-endpoint DRAM reads, and full k_tiles % 4 tail handling (1, 2, 3).
#pragma once

#include "ckernel_ops.h"
#include "qwen38_dec_noc.h"

namespace q38dec {

// Cached live Tensix config so consecutive strips of the same format skip redundant cfg() MMIO writes.
struct LiveMvmulCfg {
    uint32_t wfmt = 0u;
    uint32_t fp32_out = 2u;
    uint32_t x_addr = 0xFFFFFFFFu;
    bool hifi2_dirty = false;
};
inline LiveMvmulCfg g_mvmul_cfg{};

static inline void cfg(uint32_t reg, uint32_t value) {
    PHYS_WR32(TENSIX_CFG_BASE + reg * 4u, value);
}

static inline void set_base_cfg(L1Base base, uint32_t l1_addr) {
    cfg(uint32_t(base), l1_addr / 16u - 1u);
}

static inline void invalidate_mvmul_cfg() {
    g_mvmul_cfg.wfmt = 0u;
    g_mvmul_cfg.fp32_out = 2u;
    g_mvmul_cfg.x_addr = 0xFFFFFFFFu;
}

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

static inline void dec_tensix_init() {
    static constexpr uint32_t cleared[] = {0u, 1u, 2u, 3u, 7u, 11u, 41u};
    for (const uint32_t reg : cleared) {
        tensix_instruction(TT_OP_SETC16(reg, 0u));
    }
    cfg(0u, 0u);
    for (uint32_t reg = 180u; reg < 184u; ++reg) {
        cfg(reg, 0u);
    }
    cfg(2u, 0x00000000u);
    cfg(13u, 0x00000000u);
    cfg(15u, 0x00000000u);
    cfg(68u, 0x00000000u);
    cfg(92u, 0x00000000u);
    cfg(20u, 0x00000000u);
    cfg(24u, 0x0000FFFFu);
    cfg(28u, 0x00000100u);
    cfg(50u, 0x00000100u);
    cfg(56u, 0x00100000u);
    cfg(59u, 0x00000100u);
    cfg(84u, 0x00400040u);

    // Unpacker 1: Row1 B=1 mode -> 4 K-tiles x 16 BF16 = 64 datums per Y step.
    cfg(112u, (64u << 16) | 0x10u | uint32_t(DataFormat::BF16));
    cfg(113u, 0x00000008u);
    cfg(120u, uint32_t(DataFormat::BF16));
    cfg(121u, 0x00000003u);

    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    TTI_ZEROACC(3u, 0u, 0u, 0u, 0u);

    // Math AddrMods for Row1 B=1 MVMUL.
    TTI_SETC16(12u, 0x0000u);
    TTI_SETC16(28u, 0x0000u);
    TTI_SETC16(14u, 0x0110u); // AddrMod2: SrcA += 16, SrcB += 1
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
    TTI_SETADCXX(2u, 63u, 0u);
    TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(4u, 15u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

    // SFPU constants: LReg13 = log2(e), LReg14 = ln(2).
    tensix_instruction(TT_OP_SFPLOADI(0u, 8u, 0x3FB8u));
    tensix_instruction(TT_OP_SFPLOADI(0u, 10u, 0xAA3Bu));
    TTI_SFPCONFIG(0u, 13u, 0u);
    tensix_instruction(TT_OP_SFPLOADI(0u, 8u, 0x3F31u));
    tensix_instruction(TT_OP_SFPLOADI(0u, 10u, 0x7218u));
    TTI_SFPCONFIG(0u, 14u, 0u);

    // Resident REPLAY bodies:
    //   slot 0..6   (7 insns):  LoFi Row1 unpack64 + math64 (BFP4-LoFi & BFP8-LoFi!)
    TTI_REPLAY(0u, 7u, 0u, 1u);
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
    TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_MVMUL(0u, 1u, 2u, 0u);
    TTI_MVMUL(0u, 1u, 2u, 8u);
    TTI_MVMUL(0u, 1u, 2u, 0u);
    TTI_MVMUL(3u, 1u, 7u, 8u);

    //   slot 8..18  (11 insns): HiFi2 Row1 unpack64 + math64 (BF16 router)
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

    //   slot 20..27 (8 insns):  Row1 SFPU fold (Dst[0,2] += Dst[8,10])
    TTI_REPLAY(20u, 8u, 0u, 1u);
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 2u);
    TTI_SFPLOAD(2u, 3u, 0u, 8u);
    TTI_SFPLOAD(3u, 3u, 0u, 10u);
    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
    TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
    TTI_SFPSTORE(0u, 3u, 0u, 0u);
    TTI_SFPSTORE(1u, 3u, 0u, 2u);

    invalidate_mvmul_cfg();
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    FENCE();
}

static inline void dec_hw_init() {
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
    dec_noc_init();
    dec_tensix_init();
}

static inline void mvmul_setup_row1(uint32_t wfmt, uint32_t k_tiles, uint32_t x_act_addr, bool fp32_out) {
    const uint32_t fp32_u = fp32_out ? 1u : 0u;
    if (g_mvmul_cfg.wfmt != wfmt || g_mvmul_cfg.fp32_out != fp32_u) {
        if (g_mvmul_cfg.wfmt != 0u) {
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU);
        }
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

        cfg(112u, (64u << 16) | 0x10u | bf16);
        TTI_SETC16(14u, 0x0110u);
        TTI_SETADC(1u, 0u, 2u, 0u);
        TTI_SETADC(1u, 1u, 1u, 0u);
        TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADC(4u, 0u, 1u, 0u);
        TTI_SETADCXX(1u, 1023u, 0u);
        TTI_SETADCXX(2u, 63u, 0u);
        TTI_SETADCXX(4u, 15u, 0u);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        if (wfmt == TT_Q38_WFMT_BF16 && g_mvmul_cfg.hifi2_dirty) {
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
            g_mvmul_cfg.hifi2_dirty = false;
        }
        g_mvmul_cfg.wfmt = wfmt;
        g_mvmul_cfg.fp32_out = fp32_u;
    }
    if (g_mvmul_cfg.x_addr != x_act_addr) {
        set_base_cfg(L1Base::Unpack1, x_act_addr);
        (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack1) * 4u);
        g_mvmul_cfg.x_addr = x_act_addr;
    }
}

// tt-strata Q-L A3 (TT_DEC_FLAG_HIFI2): opt-in Row1 BFP8 matvecs at HiFi2, set per command in dispatch_cmd (default off).
inline bool g_dec_hifi2 = false;
[[gnu::noinline]] static void dec_strip_hifi2(uint32_t stage_addr, uint32_t out_addr, uint32_t k_tiles, uint32_t wfmt,
                                              uint32_t next_coord, uint32_t next_dram, uint32_t next_bytes,
                                              uint32_t next_slot, bool two_seg);

template<bool HiFi2>
static inline void mvmul_strip_row1(uint32_t stage_addr, uint32_t out_addr, uint32_t k_tiles, uint32_t wfmt,
                                    uint32_t next_coord = 0u, uint32_t next_dram = 0u, uint32_t next_bytes = 0u,
                                    uint32_t next_slot = 0u, bool two_seg = false) {
    if constexpr (!HiFi2) {
        if (g_dec_hifi2 && wfmt == TT_Q38_WFMT_BFP8) {
            dec_strip_hifi2(stage_addr, out_addr, k_tiles, wfmt, next_coord, next_dram, next_bytes, next_slot, two_seg);
            return;
        }
    }
    const uint32_t tile_bytes = (wfmt == TT_Q38_WFMT_BFP4) ? 144u : (wfmt == TT_Q38_WFMT_BFP8 ? 272u : 512u);
    set_base_cfg(L1Base::Pack, out_addr);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Pack) * 4u);
    TTI_ZEROACC(1u, 0u, 0u, 0u, 0u);
    TTI_ZEROACC(1u, 0u, 0u, 0u, 1u);
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 10u);

    const uint32_t max_ck = two_seg ? 96u : 128u;
    for (uint32_t first_t = 0u; first_t < k_tiles; first_t += max_ck) {
        const uint32_t rem = k_tiles - first_t;
        const uint32_t ct = (rem < max_ck) ? rem : max_ck;
        if (first_t > 0u) {
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
        }
        cfg(65u, (ct << 16) | 16u);
        set_base_cfg(L1Base::Unpack0, stage_addr + first_t * tile_bytes);
        (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack0) * 4u);
        FENCE();
        TTI_DMANOP; // Latch updated ZDim in ThCon for BFP exponent-section skip on silicon!
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);

        const uint32_t full4 = ct & ~3u;
        if (full4 > 0u) {
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
            TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            if constexpr (!HiFi2) {
                for (uint32_t k = 4u; k < full4; k += 4u) {
                    TTI_REPLAY(0u, 7u, 0u, 0u);
                }
                TTI_REPLAY(3u, 4u, 0u, 0u);
            } else {
                for (uint32_t k = 4u; k < full4; k += 4u) {
                    TTI_REPLAY(8u, 11u, 0u, 0u);
                }
                TTI_REPLAY(11u, 8u, 0u, 0u);
            }
        }
        const uint32_t tail = ct & 3u;
        if (tail >= 2u) {
            TTI_SETADCXX(1u, 511u, 0u);
            TTI_SETADCXX(2u, 31u, 0u);
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 2u);
            TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_MVMUL(0u, 1u, 2u, 0u);
            if constexpr (!HiFi2) {
                TTI_MVMUL(3u, 1u, 7u, 8u);
            } else {
                TTI_MVMUL(0u, 1u, 4u, 8u);
                TTI_MVMUL(0u, 1u, 2u, 0u);
                TTI_MVMUL(3u, 1u, 7u, 8u);
            }
        }
        if (tail & 1u) {
            TTI_SETADCXX(1u, 255u, 0u);
            if (tail == 3u) {
                TTI_SETADCXX(2u, 47u, 32u);
            } else {
                TTI_SETADCXX(2u, 15u, 0u);
            }
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            if constexpr (!HiFi2) {
                TTI_MVMUL(3u, 1u, 7u, 0u);
            } else {
                TTI_MVMUL(0u, 1u, 4u, 0u);
                TTI_MVMUL(3u, 1u, 7u, 0u);
            }
        }
        if (tail != 0u) {
            TTI_SETADCXX(1u, 1023u, 0u);
            TTI_SETADCXX(2u, 63u, 0u);
        }
    }

    if (next_bytes != 0u) {
        wait_tensix(WAIT_UNPACK0);
        noc_read_async(next_coord, next_dram, stage_addr, next_bytes, next_slot);
    }

    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    TTI_REPLAY(20u, 8u, 0u, 0u);
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
    wait_tensix(WAIT_PACK);
}

// tt-strata Q-L A3 (TT_DEC_FLAG_HIFI2): two-phase HiFi2 path for BFP8 strips, re-recording REPLAY slots 8..18 whenever
// QSA / GDN SFPU code clobbered them since (hifi2_dirty), as mvmul_setup_row1 does for BF16.
[[gnu::noinline]] static void dec_ensure_hifi2_replay() {
    if (!g_mvmul_cfg.hifi2_dirty)
        return;
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU);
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
    g_mvmul_cfg.hifi2_dirty = false;
}

[[gnu::noinline]] static void dec_strip_hifi2(uint32_t stage_addr, uint32_t out_addr, uint32_t k_tiles, uint32_t wfmt,
                                              uint32_t next_coord, uint32_t next_dram, uint32_t next_bytes,
                                              uint32_t next_slot, bool two_seg) {
    dec_ensure_hifi2_replay();
    mvmul_strip_row1<true>(stage_addr, out_addr, k_tiles, wfmt, next_coord, next_dram, next_bytes, next_slot, two_seg);
}

// LoFi Row1 MVMUL (or HiFi2 for BFP8 under TT_DEC_FLAG_HIFI2) with direct in-Dst weighted accumulation into Dst[16]:
// Dst[16] = first ? wt*y : Dst[16] + wt*y! Eliminates per-expert PACR, WAIT_PACK, and 16 uncached L1 reads in MoE down_proj.
static inline void mvmul_strip_row1_acc_dst16(uint32_t stage_addr, uint32_t k_tiles, uint32_t wfmt, float wt,
                                              bool first_acc, uint32_t next_coord = 0u, uint32_t next_dram = 0u,
                                              uint32_t next_bytes = 0u, uint32_t next_slot = 0u) {
    const bool hifi2 = g_dec_hifi2 && (wfmt == TT_Q38_WFMT_BFP8);
    if (hifi2)
        dec_ensure_hifi2_replay();
    const uint32_t tile_bytes = (wfmt == TT_Q38_WFMT_BFP4) ? 144u : 272u;
    TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
    TTI_ZEROACC(1u, 0u, 0u, 0u, 0u);
    TTI_ZEROACC(1u, 0u, 0u, 0u, 1u);
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 10u);

    for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
        const uint32_t rem = k_tiles - first_t;
        const uint32_t ct = (rem < 128u) ? rem : 128u;
        if (first_t > 0u) {
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
        }
        cfg(65u, (ct << 16) | 16u);
        set_base_cfg(L1Base::Unpack0, stage_addr + first_t * tile_bytes);
        (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack0) * 4u);
        FENCE();
        TTI_DMANOP;
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);

        const uint32_t full4 = ct & ~3u;
        if (full4 > 0u) {
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
            TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            if (hifi2) {
                for (uint32_t k = 4u; k < full4; k += 4u) {
                    TTI_REPLAY(8u, 11u, 0u, 0u);
                }
                TTI_REPLAY(11u, 8u, 0u, 0u);
            } else {
                for (uint32_t k = 4u; k < full4; k += 4u) {
                    TTI_REPLAY(0u, 7u, 0u, 0u);
                }
                TTI_REPLAY(3u, 4u, 0u, 0u);
            }
        }
        const uint32_t tail = ct & 3u;
        if (tail >= 2u) {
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
        }
        if (tail & 1u) {
            TTI_SETADCXX(1u, 255u, 0u);
            if (tail == 3u) {
                TTI_SETADCXX(2u, 47u, 32u);
            } else {
                TTI_SETADCXX(2u, 15u, 0u);
            }
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            if (hifi2)
                TTI_MVMUL(0u, 1u, 4u, 0u);
            TTI_MVMUL(3u, 1u, 7u, 0u);
        }
        if (tail != 0u) {
            TTI_SETADCXX(1u, 1023u, 0u);
            TTI_SETADCXX(2u, 63u, 0u);
        }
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
        TTI_SFPLOAD(2u, 3u, 0u, 16u);
        TTI_SFPLOAD(3u, 3u, 0u, 18u);
        TTI_SFPMAD(0u, 4u, 2u, 0u, 0u);
        TTI_SFPMAD(1u, 4u, 3u, 1u, 0u);
    }
    TTI_SFPSTORE(0u, 3u, 0u, 16u);
    TTI_SFPSTORE(1u, 3u, 0u, 18u);
}

static inline void mvmul_pack_dst16_row1(uint32_t out_addr) {
    set_base_cfg(L1Base::Pack, out_addr);
    (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Pack) * 4u);
    TTI_SETADC(4u, 0u, 1u, 16u);
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
    wait_tensix(WAIT_PACK);
    TTI_SETADC(4u, 0u, 1u, 0u);
}

} // namespace q38dec
