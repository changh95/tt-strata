// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Multi-row (R = 1..32, G = 1..4 groups of <= 8 rows) Tensix MVMUL engine for `brisc_qwen38_batch_mtp.cpp`:
// - Permanently resident REPLAY bodies: Row1-LoFi (0..6), Row8-LoFi (8..14), Row8-HiFi2 (16..26)
// - Full k_tiles % 4 == 1, 2, 3 tail handling WITHOUT mutating Unpack1 Ch0_Z (Track 1 Audit H4 clean!)
// - `mvmul_strip_groups`: reads each DRAM weight strip ONCE across all G = 1..4 8-row groups!
#pragma once

#include "ckernel_ops.h"
#include "qwen38_bm_eth.h"

namespace q38bm {

#ifdef TT_BM_WITH_TEST_OPS
// The test image (qwen38-bm-check, qwen38-sample-check, qwen38-grammar-check) keeps all component-test ops under the
// 160 KB cap and does not use serving's TT_BM_FLAG_HIFI2.
inline constexpr bool g_bm_hifi2 = false;
#else
// tt-strata Q-L A3 (TT_BM_FLAG_HIFI2): opt-in BFP8 dense matvecs at HiFi2, set per command in dispatch_cmd (default off).
inline bool g_bm_hifi2 = false;
#endif

struct LiveMvmulCfg {
    uint32_t wfmt = 0u;
    uint32_t fp32_out = 2u;
    uint32_t row1 = 2u;
    uint32_t x_addr = 0xFFFFFFFFu;
    bool replay_dirty = false;
};
inline LiveMvmulCfg g_mvmul_cfg{};

static inline void cfg(uint32_t reg, uint32_t value) {
    PHYS_WR32(TENSIX_CFG_BASE + reg * 4u, value);
}

static inline void set_base_cfg(L1Base base, uint32_t l1_addr) {
    cfg(uint32_t(base), l1_addr / 16u - 1u);
}

static inline void set_cfg_pipelined(uint32_t reg, uint32_t val) {
    tensix_instruction(TT_OP_SETDMAREG(0u, val & 0xFFFFu, 0u, 0u));
    tensix_instruction(TT_OP_SETDMAREG(0u, val >> 16, 0u, 1u));
    tensix_instruction(TT_OP_WRCFG(0u, 0u, reg));
}

static inline void set_base_pipelined(L1Base base, uint32_t l1_addr) {
    set_cfg_pipelined(uint32_t(base), (l1_addr >> 4) - 1u);
}

static inline void invalidate_mvmul_cfg() {
    g_mvmul_cfg.wfmt = 0u;
    g_mvmul_cfg.fp32_out = 2u;
    g_mvmul_cfg.row1 = 2u;
    g_mvmul_cfg.x_addr = 0xFFFFFFFFu;
}

static inline void wait_tensix_fast(uint32_t wait_mask) {
    volatile uint32_t *done = (volatile uint32_t *)(TENSIX_REGFILE_BASE + 63u * sizeof(uint32_t));
    *done = 0u;
    while (*done) {
    }
    tensix_instruction(TT_OP_STALLWAIT(STALL_THCON, wait_mask));
    TTI_SETDMAREG(0u, 1u, 0u, 126u);
    while (!*done) {
    }
}

[[gnu::noinline]] inline void wait_tensix(uint32_t wait_mask) {
    wait_tensix_fast(wait_mask);
}

[[gnu::noinline, gnu::optimize("Os")]] inline void record_mvmul_replays() {
    // Slots 0..6 (7 insns): Row1 LoFi (bcast=1)
    TTI_REPLAY(0u, 7u, 0u, 1u);
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
    TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_MVMUL(0u, 1u, 2u, 0u);
    TTI_MVMUL(0u, 1u, 2u, 8u);
    TTI_MVMUL(0u, 1u, 2u, 0u);
    TTI_MVMUL(3u, 1u, 7u, 8u);

    // Slots 8..14 (7 insns): Row8 LoFi (bcast=0) — 1 replay per 4 K-tiles for BFP4/BFP8-LoFi!
    TTI_REPLAY(8u, 7u, 0u, 1u);
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
    TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_MVMUL(0u, 0u, 2u, 0u);
    TTI_MVMUL(0u, 0u, 2u, 8u);
    TTI_MVMUL(0u, 0u, 2u, 0u);
    TTI_MVMUL(3u, 0u, 7u, 8u);

    // Slots 16..26 (11 insns): Row8 HiFi2 (bcast=0) — BF16 router & QSA indexer!
    TTI_REPLAY(16u, 11u, 0u, 1u);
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
    g_mvmul_cfg.replay_dirty = false;
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_tensix_init() {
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

    cfg(112u, (512u << 16) | 0x10u | uint32_t(DataFormat::BF16));
    cfg(113u, 0x00000008u);
    cfg(120u, uint32_t(DataFormat::BF16));
    cfg(121u, 0x00000003u);

    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    TTI_ZEROACC(3u, 0u, 0u, 0u, 0u);

    TTI_SETC16(12u, 0x0000u);
    TTI_SETC16(28u, 0x0000u);
    TTI_SETC16(14u, 0x0810u); // AddrMod2: SrcA += 16, SrcB += 8
    TTI_SETC16(30u, 0x0000u);
    TTI_SETC16(16u, 0x8080u); // AddrMod4: rewind A/B, advance fidelity
    TTI_SETC16(32u, 0x2000u);
    TTI_SETC16(19u, 0x8080u); // AddrMod7: clear A/B & fidelity
    TTI_SETC16(35u, 0x8000u);

    TTI_SETC16(37u, 0x0000u);
    TTI_SETC16(38u, 0x0004u); // Packer AddrMod1: source Y += 4 rows
    TTI_SETC16(39u, 0x0820u); // Packer AddrMod2: clear source Y/carry & dest Y

    TTI_SETADCXX(1u, 1023u, 0u);
    TTI_SETADCXX(2u, 511u, 0u);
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

    record_mvmul_replays();
    invalidate_mvmul_cfg();
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_hw_init() {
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
    bm_noc_init();
    bm_tensix_init();
}

[[gnu::noinline, gnu::optimize("Os")]] static void mvmul_setup(uint32_t wfmt, uint32_t k_tiles, uint32_t x_act_addr,
                                                               bool fp32_out, bool row1) {
    const uint32_t fp32_u = fp32_out ? 1u : 0u;
    const uint32_t r1_u = row1 ? 1u : 0u;
    if (g_mvmul_cfg.wfmt != wfmt || g_mvmul_cfg.fp32_out != fp32_u || g_mvmul_cfg.row1 != r1_u) {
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

        cfg(112u, ((row1 ? 64u : 512u) << 16) | 0x10u | bf16);
        if (row1) {
            TTI_SETC16(14u, 0x0110u);
        } else {
            TTI_SETC16(14u, 0x0810u);
        }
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
        g_mvmul_cfg.wfmt = wfmt;
        g_mvmul_cfg.fp32_out = fp32_u;
        g_mvmul_cfg.row1 = r1_u;
    }
    if (g_mvmul_cfg.replay_dirty) {
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_SFPU);
        record_mvmul_replays();
    }
    if (g_mvmul_cfg.x_addr != x_act_addr) {
        set_base_cfg(L1Base::Unpack1, x_act_addr);
        (void)PHYS_RD32(TENSIX_CFG_BASE + uint32_t(L1Base::Unpack1) * 4u);
        g_mvmul_cfg.x_addr = x_act_addr;
    }
}

static inline void sfpu_fold_rows(bool row1) {
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 2u);
    TTI_SFPLOAD(2u, 3u, 0u, 8u);
    TTI_SFPLOAD(3u, 3u, 0u, 10u);
    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
    TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
    TTI_SFPSTORE(0u, 3u, 0u, 0u);
    TTI_SFPSTORE(1u, 3u, 0u, 2u);
    if (!row1) {
        TTI_SFPLOAD(0u, 3u, 0u, 4u);
        TTI_SFPLOAD(1u, 3u, 0u, 6u);
        TTI_SFPLOAD(2u, 3u, 0u, 12u);
        TTI_SFPLOAD(3u, 3u, 0u, 14u);
        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
        TTI_SFPSTORE(0u, 3u, 0u, 4u);
        TTI_SFPSTORE(1u, 3u, 0u, 6u);
    }
}

} // namespace q38bm
