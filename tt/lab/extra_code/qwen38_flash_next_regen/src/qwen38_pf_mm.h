// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Co-resident 3-TRISC 2D-multicast 64x64 matmul driver (`trisc_mm.cpp` @ TT_MM_Q27_LAYOUT)
// for Track 3 `brisc_qwen38_prefill.cpp`.
// Supports:
// - BF16 / BFP8 / BFP4 weights (LoFi or HiFi2)
// - BF16 or BFP8 activations (`out_mode & 8`, zero-repack 4352 B/64x64 block!)
// - BF16 or BFP8 outputs (`out_mode & 16`, 4352 B/64x64 block -> 1.88x less DRAM write!)
// - DRAM layouts: mode 0 (`out_idx%8`), mode 1 (`row_striped gm%8`), mode 2 (`4-shard RS`)
// - Clean TRISC start (icache invalidate) & park (`TT_MM_TRISC_PARK` before firmware switch!)
#pragma once

#include "qwen38_pf_noc.h"

namespace q38pf {

static inline uint32_t trisc_issue(uint32_t idx, uint32_t cmd, uint32_t a0 = 0u, uint32_t a1 = 0u, uint32_t a2 = 0u,
                                   uint32_t a3 = 0u, uint32_t a4 = 0u) {
    volatile TtMmTriscMailbox &box = *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(idx);
    box.args[0] = a0;
    box.args[1] = a1;
    box.args[2] = a2;
    box.args[3] = a3;
    box.args[4] = a4;
    box.command = cmd;
    FENCE_L1();
    const uint32_t seq = box.seq + 1u;
    box.seq = seq;
    FENCE();
    return seq;
}

static inline void trisc_wait(uint32_t idx, uint32_t seq) {
    volatile TtMmTriscMailbox &box = *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(idx);
    while (box.done != seq) {
        FENCE();
    }
}

static inline void pf_trisc_hw_init_and_start() {
    // Clear NIU_CFG_0 bit 16 (command FIFOs off) and reset outstanding counters on both NoCs.
    PHYS_WR32(NOC0_BASE + 0x100u, PHYS_RD32(NOC0_BASE + 0x100u) & ~(1u << 16));
    PHYS_WR32(NOC1_BASE + 0x100u, PHYS_RD32(NOC1_BASE + 0x100u) & ~(1u << 16));
    PHYS_WR32(NOC0_BASE + 0x060u, 0xFFFFu);
    PHYS_WR32(NOC1_BASE + 0x060u, 0xFFFFu);
    // Clean cold-boot BRISC thread SETC16 (Erratum 70 / DEST_REGW_BASE) + Tensix global cfg registers once!
    static constexpr uint32_t kClearedC16[] = {0u, 1u, 2u, 3u, 7u, 11u, 41u};
    for (const uint32_t reg : kClearedC16) tensix_instruction(TT_OP_SETC16(reg, 0u));
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    cfg(0u, 0u);
    cfg(15u, 0u);
    for (uint32_t reg = 180u; reg < 184u; ++reg) cfg(reg, 0u);

    auto *sp = (volatile uint32_t *)TT_MM_SYNC_ADDR;
    for (uint32_t i = 0u; i < sizeof(TtMmSync) / 4u; ++i) {
        sp[i] = 0u;
    }
    for (uint32_t t = 0u; t < 3u; ++t) {
        auto *m = (volatile uint32_t *)TT_MM_TRISC_MAILBOX(t);
        for (uint32_t i = 0u; i < sizeof(TtMmTriscMailbox) / 4u; ++i) {
            m[i] = 0u;
        }
    }
    // Override TRISC0/1/2 reset PCs to TT_MM_Q27_LAYOUT (0x170000..0x17C000), invalidate icaches, release reset.
    PHYS_WR32(0xFFB12228u, TT_MM_TRISC0_ADDR);
    PHYS_WR32(0xFFB1222Cu, TT_MM_TRISC1_ADDR);
    PHYS_WR32(0xFFB12230u, TT_MM_TRISC2_ADDR);
    PHYS_WR32(0xFFB12234u, 7u);
    cfg(185u, 0xEu); // Invalidate TRISC0/1/2 icaches (INDEX.md #5b!)
    FENCE();
    PHYS_WR32(0xFFB121B0u, PHYS_RD32(0xFFB121B0u) & ~(7u << 12));

    uint32_t s[3];
    for (uint32_t t = 0u; t < 3u; ++t) {
        s[t] = trisc_issue(t, TT_MM_TRISC_SETUP);
    }
    for (uint32_t t = 0u; t < 3u; ++t) {
        trisc_wait(t, s[t]);
    }
    g_trisc_running = true;
}

static inline void pf_trisc_park_all() {
    if (!g_trisc_running) {
        return;
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    uint32_t s[3];
    for (uint32_t t = 0u; t < 3u; ++t) {
        s[t] = trisc_issue(t, TT_MM_TRISC_PARK);
    }
    for (uint32_t t = 0u; t < 3u; ++t) {
        trisc_wait(t, s[t]);
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    g_trisc_running = false;
}

static inline void pf_mm_restore_tensix_cfg(const TtMmDesc &mm) {
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    cfg(0u, 0u);
    for (uint32_t reg = 180u; reg < 184u; ++reg) {
        cfg(reg, 0u);
    }
    cfg(2u, 0x00000000u);
    cfg(18u, 0x00000001u); // pack reads 32-bit FP32 Dst
    cfg(68u, 0u);          // clear BFP8 exp_section_size left by BRISC BFP8 pack!
    cfg(71u, 0u);          // clear pack Z stride
    cfg(13u, 0u);          // clear pack Z stride left by hardware transpose!
    cfg(15u, 0u);          // clear pack Zdst_stride left by fused KV transpose!
    cfg(20u, 0x00000000u);
    cfg(24u, 0x0000FFFFu);
    cfg(28u, 0x00000100u);
    cfg(50u, 0x00000100u); // unpack0: add destination counters to context base
    cfg(56u, 0x00100000u);
    cfg(59u, 0x00000100u); // unpack1: destination Z stride, in bytes
    cfg(84u, 0x00400040u); // unpack0 contexts: compensate for 4-row destination offset
    const uint32_t wfmt = (mm.w_format == TT_MM_FMT_BFP4)   ? uint32_t(DataFormat::BFP4)
                          : (mm.w_format == TT_MM_FMT_BFP8) ? uint32_t(DataFormat::BFP8)
                                                            : uint32_t(DataFormat::BF16);
    const bool a_bfp8 = (mm.out_mode & 8u) != 0u;
    const uint32_t afmt = a_bfp8 ? uint32_t(DataFormat::BFP8) : uint32_t(DataFormat::BF16);
    cfg(1u, (wfmt << 17) | (afmt << 21) | (uint32_t(DataFormat::FP32) << 25) | (1u << 29));
    cfg(12u, 64u << 16); // pack source Y stride = 64 B
    if (a_bfp8) {
        cfg(112u, (16u << 16) | 0x10u | afmt);
        cfg(113u, (16u << 16) | 16u); // 4 faces x 4 tiles = 16 tiles (256 B exp section per 4352 B block!)
        cfg(120u, afmt);
        cfg(121u, 0x03u);
    } else {
        cfg(112u, (1024u << 16) | 0x10u | afmt);
        cfg(113u, 0x00000008u);
        cfg(120u, afmt);
        cfg(121u, 0x03u);
    }
    cfg(uint32_t(L1Base::Unpack1), mm.a_slots / 16u - 1u);
    FENCE();
}

struct PfSideSender {
    bool active = false;
    bool is_a = false;
    uint32_t noc = 0u;
    uint32_t rects[4]{};
    uint32_t receivers = 0u;
    uint32_t next_t = 0u;
    bool streaming = false;
    uint32_t blocks = 0u;
    uint32_t issued = 0u;
    uint32_t landed = 0u;
    uint32_t cast_idx = 0u;
    uint32_t slot = 0u;
};

static inline bool pf_all_free(const volatile TtMmSyncWord *arr, uint32_t count, uint32_t seq, uint32_t need) {
    if (need == 0u) {
        return true;
    }
    FENCE();
    for (uint32_t i = 0u; i < count; ++i) {
        if (!mm_reached(arr[i].value, seq, need)) {
            return false;
        }
    }
    return true;
}

static inline uint32_t pf_mm_a_dram_ch_off(const TtMmDesc &mm, uint32_t gm, uint32_t ks, uint32_t a_block_bytes,
                                           uint32_t &ch_out) {
    const uint32_t k_steps = mm_k_steps(mm);
    // Bit 5 (`out_mode & 32`): K-step sharded A `[ks][m_per_ch][a_block_bytes]` (direct post-AG input for `sh_dn`!).
    if ((mm.out_mode & 32u) != 0u) {
        const uint32_t m_per_ch = (mm.m_blocks + 7u) >> 3;
        ch_out = gm & 7u;
        return mm.a_dram_base + (ks * m_per_ch + (gm >> 3)) * a_block_bytes;
    }
    // Bit 2 (`out_mode & 4`) selects 4-shard RS layout for input A; bits 0..1 select output O layout.
    if ((mm.out_mode & 4u) != 0u && g_cfg.num_chips == 4u && (mm.m_blocks & 3u) == 0u) {
        const uint32_t sm = mm.m_blocks >> 2;
        const uint32_t s = gm / sm;
        const uint32_t lgm = gm - s * sm;
        const uint32_t ch_slots = (sm + 7u) >> 3;
        ch_out = lgm & 7u;
        return mm.a_dram_base + ((s * ch_slots + (lgm >> 3)) * k_steps + ks) * a_block_bytes;
    }
    ch_out = gm & 7u;
    return mm.a_dram_base + ((gm >> 3) * k_steps + ks) * a_block_bytes;
}

[[gnu::noinline]] static void pf_pump_sender(const TtMmDesc &mm, PfSideSender &s, uint32_t seq, uint32_t end_t) {
    if (!s.active) {
        return;
    }
    volatile TtMmSync &sync = *(volatile TtMmSync *)TT_MM_SYNC_ADDR;
    const uint32_t k_steps = mm_k_steps(mm);
    const uint32_t vc = (mm.row + mm.col) & 3u;
    const bool a_bfp8 = (mm.out_mode & 8u) != 0u;

    if (!s.streaming) {
        if (s.next_t >= end_t) {
            return;
        }
        const uint32_t need = s.next_t >= 2u ? (s.next_t - 1u) : 0u;
        const volatile TtMmSyncWord *free_arr = s.is_a ? sync.a_free : sync.w_free;
        if (!pf_all_free(free_arr, s.receivers, seq, need)) {
            return;
        }
        const MmStep step = mm_step_info(mm, s.next_t);
        s.streaming = true;
        s.blocks = s.is_a ? step.mc : step.nc;
        s.issued = 0u;
        s.landed = 0u;
        s.cast_idx = 0u;
        s.slot = s.next_t & 1u;
    }

    const MmStep step = mm_step_info(mm, s.next_t);
    const uint32_t id_base = s.is_a ? ID_A_READ_BASE : ID_W_READ_BASE;
    const uint32_t block_bytes = s.is_a ? (mm.step_faces * (a_bfp8 ? 1088u : TT_MM_FACE_BYTES)) : mm.w_block_bytes;
    const uint32_t l1_base =
        s.is_a ? (mm.a_slots + s.slot * mm.mb * block_bytes) : (mm.w_slots + s.slot * mm.nb * block_bytes);

    while (s.issued < s.blocks && (s.issued - s.landed) < 4u) {
        const uint32_t bi = s.issued;
        uint32_t ch = 0u, dram_off = 0u;
        if (s.is_a) {
            dram_off = pf_mm_a_dram_ch_off(mm, mm.m_first + step.m0 + bi, step.ks, block_bytes, ch);
        } else {
            const uint32_t gn = mm.n_first + step.n0 + bi;
            ch = gn & 7u;
            dram_off = mm.w_dram_base + ((gn >> 3) * k_steps + step.ks) * block_bytes;
        }
        noc_read_chunked(mm.dram_noc0[ch], dram_off, l1_base + bi * block_bytes, block_bytes, id_base + (bi & 3u), vc);
        ++s.issued;
    }
    while (s.landed < s.issued && noc_id_idle(NOC0_BASE, id_base + (s.landed & 3u))) {
        ++s.landed;
    }
    while (s.cast_idx < s.landed) {
        const uint32_t l1_src = l1_base + s.cast_idx * block_bytes;
        for (uint32_t r = 0u; r < 4u; ++r) {
            if (s.rects[r]) {
                for (uint32_t off = 0u; off < block_bytes; off += 16384u) {
                    const uint32_t rem = block_bytes - off;
                    noc_mcast_send(s.noc, s.rects[r], l1_src + off, l1_src + off, rem < 16384u ? rem : 16384u);
                }
            }
        }
        ++s.cast_idx;
    }
    if (s.cast_idx == s.blocks) {
        const uint32_t ready_val = mm_tag(seq, s.next_t + 1u);
        volatile TtMmSyncWord &flag = s.is_a ? sync.a_flag[s.slot] : sync.w_flag[s.slot];
        volatile TtMmSyncWord &ready = s.is_a ? sync.a_ready : sync.w_ready;
        flag.value = ready_val;
        ready.value = ready_val;
        FENCE_L1();
        const uint32_t ready_addr =
            TT_MM_SYNC_ADDR + (s.is_a ? offsetof(TtMmSync, a_ready) : offsetof(TtMmSync, w_ready));
        const uint32_t flag_addr = TT_MM_SYNC_ADDR +
                                   (s.is_a ? offsetof(TtMmSync, a_flag) : offsetof(TtMmSync, w_flag)) +
                                   s.slot * sizeof(TtMmSyncWord);
        for (uint32_t r = 0u; r < 4u; ++r) {
            if (s.rects[r]) {
                noc_mcast_send(s.noc, s.rects[r], flag_addr, ready_addr, 16u);
            }
        }
        s.streaming = false;
        ++s.next_t;
    }
}

struct PfOutWriter {
    bool active = false;
    uint32_t m0 = 0u, mc = 0u, n0 = 0u, nc = 0u;
    uint32_t idx = 0u, total = 0u, base_t = 0u, pace_steps = 0u, next_macro_allow = 0u;
};

[[gnu::noinline]] static void pf_pump_out_writer(const TtMmDesc &mm, PfOutWriter &ow, uint32_t seq, uint32_t freed,
                                                 uint32_t wr_vc, bool flush) {
    if (!ow.active) {
        return;
    }
    uint32_t allow = ow.total;
    if (!flush && ow.pace_steps > 0u) {
        const uint32_t done_steps = freed > ow.base_t ? (freed - ow.base_t) : 0u;
        allow = (done_steps >= ow.pace_steps)
                    ? ow.total
                    : (((done_steps + 1u) * ow.total + ow.pace_steps - 1u) / ow.pace_steps);
        if (allow > ow.total) {
            allow = ow.total;
        }
    }
    const bool o_bfp8 = (mm.out_mode & 16u) != 0u;
    const bool o_last_bf16 = o_bfp8 && ((mm.out_mode & 64u) != 0u);
    const uint32_t stage_stride = (o_bfp8 && !o_last_bf16) ? 4352u : TT_MM_BF16_BLOCK_BYTES;
    const uint32_t blk_bytes = o_bfp8 ? 4352u : TT_MM_BF16_BLOCK_BYTES;
    const uint32_t mode = mm.out_mode & 3u;
    while (ow.idx < allow) {
        const uint32_t j = ow.idx / ow.mc;
        const uint32_t i = ow.idx - j * ow.mc;
        const uint32_t b = i * mm.nb + j;
        const uint32_t gm = mm.m_first + ow.m0 + i;
        const uint32_t gn = mm.n_first + ow.n0 + j;
        uint32_t ch = 0u, dst_addr = 0u;
        const uint32_t wr_bytes = (o_last_bf16 && (gn + 1u == mm.n_blocks)) ? TT_MM_BF16_BLOCK_BYTES : blk_bytes;
        if (mode == 0u) {
            const uint32_t out_idx = gm * mm.n_blocks + gn;
            ch = out_idx & 7u;
            dst_addr = mm.o_dram_base + (out_idx >> 3) * blk_bytes;
        } else if (mode == 2u && g_cfg.num_chips == 4u && (mm.m_blocks & 3u) == 0u) {
            const uint32_t sm = mm.m_blocks >> 2;
            const uint32_t s = gm / sm;
            const uint32_t lgm = gm - s * sm;
            const uint32_t ch_slots = (sm + 7u) >> 3;
            ch = lgm & 7u;
            dst_addr = mm.o_dram_base + ((s * ch_slots + (lgm >> 3)) * mm.n_blocks + gn) * blk_bytes;
        } else {
            ch = gm & 7u;
            const uint32_t gm_stride = o_last_bf16 ? ((mm.n_blocks - 1u) * 4352u + TT_MM_BF16_BLOCK_BYTES)
                                                   : (mm.n_blocks * blk_bytes);
            dst_addr = mm.o_dram_base + (gm >> 3) * gm_stride + gn * blk_bytes;
        }
        const uint32_t src_l1 = mm.stages + b * stage_stride;
        // Write DRAM outputs on NoC 1 (never collides with NoC 0 A/W bulk reads -> zero NoC1 bulk-read hazard!).
        noc_write_async_on(NOC1_BASE, mm.dram_noc1[ch], dst_addr, src_l1, wr_bytes, ID_OUT_WR, true, wr_vc);
        ++ow.idx;
    }
    if (ow.idx == ow.total && noc_id_idle(NOC1_BASE, ID_OUT_WR)) {
        ow.active = false;
        if (ow.next_macro_allow) {
            volatile TtMmSync &sync = *(volatile TtMmSync *)TT_MM_SYNC_ADDR;
            sync.stages_free.value = mm_tag(seq, ow.next_macro_allow);
            FENCE();
        }
    }
}

inline uint32_t g_mm_run_seq = 1u;

// Reserve tag `0` (boot zero / MoE raw counters) and `0xFFF` (single-core `pf_run_local_l1_mm`) so `mm_tag` never collides!
static inline uint32_t pf_next_mm_seq() {
    uint32_t seq = g_mm_run_seq++;
    while ((seq & 0xFFFu) == 0u || (seq & 0xFFFu) == 0xFFFu) {
        seq = g_mm_run_seq++;
    }
    return seq;
}

// Run one 3-TRISC 2D-multicast matmul across the full grid (`M x K @ N x K -> M x N`).
// Automatically chooses optimal `(mb, nb)` fitting in TT_PF_L1_ARENA_ADDR [0x040000..0x170000).
[[gnu::noinline]] static void pf_run_trisc_mm(uint32_t m_blocks, uint32_t k_faces, uint32_t n_blocks,
                                              uint32_t step_faces, uint32_t w_format, uint32_t phases,
                                              uint32_t a_dram_base, uint32_t w_dram_base, uint32_t o_dram_base,
                                              uint32_t out_mode, bool write_output = true,
                                              bool need_trisc_setup = false) {
    pf_sync_chip();

    const bool a_bfp8 = (out_mode & 8u) != 0u;
    const bool o_bfp8 = (out_mode & 16u) != 0u;
    const bool o_last_bf16 = o_bfp8 && ((out_mode & 64u) != 0u);
    const uint32_t w_block_bytes = mm_w_block_bytes(w_format, step_faces);
    const uint32_t a_block_bytes = step_faces * (a_bfp8 ? 1088u : TT_MM_FACE_BYTES);
    const uint32_t o_block_bytes = (o_bfp8 && !o_last_bf16) ? 4352u : TT_MM_BF16_BLOCK_BYTES;
    const bool single_k = (k_faces == step_faces);

    // 2-way M-split across left/right column halves when `n_blocks <= grid_cols/2` (e.g. GR down=6, MoE sh_gu=5 -> 2x cores!).
    const uint32_t half_c = g_cfg.grid_cols >> 1;
    const bool m_split2 =
        (g_cfg.grid_cols >= 4u) && ((g_cfg.grid_cols & 1u) == 0u) && (n_blocks <= half_c) && (m_blocks > g_cfg.grid_rows);
    const uint32_t half_id = m_split2 ? ((g_cfg.col >= half_c) ? 1u : 0u) : 0u;
    const uint32_t eff_rows = m_split2 ? (g_cfg.grid_rows * 2u) : g_cfg.grid_rows;
    const uint32_t eff_cols = m_split2 ? half_c : g_cfg.grid_cols;
    const uint32_t eff_row = m_split2 ? (half_id * g_cfg.grid_rows + g_cfg.row) : g_cfg.row;
    const uint32_t eff_col = m_split2 ? (g_cfg.col - half_id * half_c) : g_cfg.col;

    const uint32_t m_per_row = (m_blocks + eff_rows - 1u) / eff_rows;
    const uint32_t n_per_col = (n_blocks + eff_cols - 1u) / eff_cols;
    uint32_t mb = (m_per_row < 4u) ? (m_per_row ? m_per_row : 1u) : 4u;
    uint32_t nb = (n_per_col < 7u) ? (n_per_col ? n_per_col : 1u) : 7u;
    auto l1_end = [&](uint32_t m_b, uint32_t n_b) {
        const bool one_step = single_k && (m_per_row <= m_b) && (n_per_col <= n_b);
        const uint32_t n_slots = one_step ? 1u : 2u;
        const uint32_t a_s = TT_MM_DATA_ADDR;
        const uint32_t w_s = a_s + n_slots * m_b * a_block_bytes;
        const uint32_t p_s = (w_s + n_slots * n_b * w_block_bytes + 63u) & ~63u;
        const uint32_t st_s = single_k ? p_s : (p_s + m_b * n_b * TT_MM_FP32_BLOCK_BYTES);
        return st_s + m_b * n_b * o_block_bytes;
    };
    while (l1_end(mb, nb) > TT_MM_TRISC0_ADDR - 0x1000u) {
        if (mb > 1u && mb * 2u >= nb) {
            --mb;
        } else if (nb > 1u) {
            --nb;
        } else {
            break;
        }
    }
    const uint32_t m_macros = (m_per_row > 0u) ? ((m_per_row + mb - 1u) / mb) : 1u;
    const uint32_t n_macros = (n_per_col > 0u) ? ((n_per_col + nb - 1u) / nb) : 1u;
    const uint32_t ab_slots = (single_k && m_macros == 1u && n_macros == 1u) ? 1u : 2u;

    TtMmDesc mm{};
    mm.write_output = write_output ? 1u : 0u;
    mm.row = g_cfg.row;
    mm.col = eff_col;
    mm.rows = g_cfg.grid_rows;
    mm.cols = eff_cols;
    mm.self = g_cfg.my_noc0;
    if (m_split2) {
        const uint32_t col_lo = half_id * half_c;
        const uint32_t row_off = g_cfg.row * g_cfg.grid_cols;
        mm.a_sender = g_cfg.core_coords[row_off + col_lo];
        if (mm.a_sender == mm.self && eff_cols > 1u) {
            const uint32_t y = (mm.self >> 6) & 0x3Fu;
            const uint32_t sx = mm.self & 0x3Fu;
            uint32_t ri = 0u, rx0 = sx, rx1 = sx;
            for (uint32_t c = 1u; c < eff_cols; ++c) {
                const uint32_t x = g_cfg.core_coords[row_off + col_lo + c] & 0x3Fu;
                if (x == rx1 + 1u) {
                    rx1 = x;
                } else {
                    if (!(rx0 == rx1 && rx0 == sx) && ri < 4u)
                        mm.a_rects[ri++] = (rx0 << 12) | (y << 18) | rx1 | (y << 6);
                    rx0 = rx1 = x;
                }
            }
            if (!(rx0 == rx1 && rx0 == sx) && ri < 4u)
                mm.a_rects[ri++] = (rx0 << 12) | (y << 18) | rx1 | (y << 6);
        }
    } else {
        mm.a_sender = g_cfg.a_sender;
        for (uint32_t r = 0u; r < 4u; ++r) {
            mm.a_rects[r] = g_cfg.a_rects[r];
        }
    }
    mm.w_sender = g_cfg.w_sender;
    mm.w_rect = g_cfg.w_rect;
    mm.cast_reserve = g_cfg.cast_reserve;
    mm.m_blocks = m_blocks;
    mm.n_blocks = n_blocks;
    mm.k_faces = k_faces;
    mm.step_faces = step_faces;
    mm.m_first = mm_split_first(m_blocks, eff_rows, eff_row);
    mm.m_count = mm_split_first(m_blocks, eff_rows, eff_row + 1u) - mm.m_first;
    mm.n_first = mm_split_first(n_blocks, eff_cols, eff_col);
    mm.n_count = mm_split_first(n_blocks, eff_cols, eff_col + 1u) - mm.n_first;
    mm.mb = mb;
    mm.nb = nb;
    mm.m_macros = m_macros;
    mm.n_macros = n_macros;
    mm.w_format = w_format;
    mm.phases = phases;
    mm.w_block_bytes = w_block_bytes;
    mm.a_slots = TT_MM_DATA_ADDR;
    mm.w_slots = mm.a_slots + ab_slots * mb * a_block_bytes;
    mm.partials = (mm.w_slots + ab_slots * nb * w_block_bytes + 63u) & ~63u;
    mm.stages = single_k ? mm.partials : (mm.partials + mb * nb * TT_MM_FP32_BLOCK_BYTES);
    mm.a_dram_base = a_dram_base;
    mm.w_dram_base = w_dram_base;
    mm.o_dram_base = o_dram_base;
    for (uint32_t ch = 0u; ch < TT_MM_DRAM_CHANNELS; ++ch) {
        mm.dram_noc0[ch] = g_cfg.dram_noc0[ch];
        mm.dram_noc1[ch] = g_cfg.dram_noc1[ch];
    }
    mm.out_mode = out_mode;

    auto *dst_d = (volatile uint32_t *)TT_MM_DESC_ADDR;
    const auto *src_d = (const uint32_t *)&mm;
    for (uint32_t i = 0u; i < sizeof(TtMmDesc) / 4u; ++i) {
        dst_d[i] = src_d[i];
    }
    FENCE_L1();

    if (need_trisc_setup) {
        uint32_t s[3];
        for (uint32_t t = 0u; t < 3u; ++t) {
            s[t] = trisc_issue(t, TT_MM_TRISC_SETUP);
        }
        for (uint32_t t = 0u; t < 3u; ++t) {
            trisc_wait(t, s[t]);
        }
    }
    pf_mm_restore_tensix_cfg(mm);

    const uint32_t seq = pf_next_mm_seq();
    const uint32_t k_steps = mm_k_steps(mm);
    const uint32_t macros = m_macros * n_macros;
    const uint32_t total_steps = macros * k_steps;
    volatile TtMmSync &sync = *(volatile TtMmSync *)TT_MM_SYNC_ADDR;

    noc_mcast_setup(NOC0_BASE, mm.cast_reserve);
    noc_mcast_setup(NOC1_BASE, mm.cast_reserve);

    PfSideSender a_send{}, w_send{};
    a_send.active = (mm.a_sender == mm.self);
    a_send.is_a = true;
    a_send.noc = NOC0_BASE;
    for (uint32_t r = 0u; r < 4u; ++r) {
        a_send.rects[r] = mm.a_rects[r];
    }
    a_send.receivers = mm.cols;

    w_send.active = (mm.w_sender == mm.self);
    w_send.is_a = false;
    w_send.noc = NOC1_BASE;
    w_send.rects[0] = mm.w_rect;
    w_send.receivers = mm.rows;

    volatile uint32_t *unpacked_gpr = (volatile uint32_t *)(TENSIX_REGFILE_BASE + TT_MM_UNPACKED_GPR * 4u);
    *unpacked_gpr = TT_MM_SEQ_MASK;
    sync.stages_free.value = mm_tag(seq, 1u);
    FENCE();

    uint32_t freed = 0u;
    const uint32_t wr_vc = (mm.row + mm.col) & 3u;
    PfOutWriter ow{};

    for (uint32_t macro = 0u; macro < macros; ++macro) {
        const uint32_t t0 = macro * k_steps;
        const uint32_t t1 = t0 + k_steps;
        const uint32_t s_init = trisc_issue(0u, 3u);
        trisc_wait(0u, s_init);

        const uint32_t s0 = trisc_issue(0u, TT_MM_TRISC_RUN, seq, t0, t1, 0u);
        const uint32_t s1 = trisc_issue(1u, TT_MM_TRISC_RUN, seq, t0, t1, 0u);
        const uint32_t s2 = trisc_issue(2u, TT_MM_TRISC_RUN, seq, t0, t1, 0u);

        while (freed < t1) {
            pf_pump_sender(mm, a_send, seq, total_steps);
            pf_pump_sender(mm, w_send, seq, total_steps);
            pf_pump_out_writer(mm, ow, seq, freed, wr_vc, false);
            const uint32_t u = *unpacked_gpr & TT_MM_SEQ_MASK;
            if (u != TT_MM_SEQ_MASK && u >= freed) {
                freed = u + 1u;
                const uint32_t free_val = mm_tag(seq, freed);
                if (a_send.active) {
                    sync.a_free[mm.col].value = free_val;
                } else {
                    sync.free_scratch[0].value = free_val;
                    FENCE_L1();
                    noc_write_async_on(NOC0_BASE, mm.a_sender,
                                       TT_MM_SYNC_ADDR + offsetof(TtMmSync, a_free) + mm.col * sizeof(TtMmSyncWord),
                                       TT_MM_SYNC_ADDR + offsetof(TtMmSync, free_scratch), 16u, ID_FREE, false, wr_vc);
                }
                if (w_send.active) {
                    sync.w_free[mm.row].value = free_val;
                } else {
                    sync.free_scratch[1].value = free_val;
                    FENCE_L1();
                    noc_write_async_on(NOC1_BASE, mm.w_sender,
                                       TT_MM_SYNC_ADDR + offsetof(TtMmSync, w_free) + mm.row * sizeof(TtMmSyncWord),
                                       TT_MM_SYNC_ADDR + offsetof(TtMmSync, free_scratch) + sizeof(TtMmSyncWord), 16u,
                                       ID_FREE, false, wr_vc);
                }
            }
        }
        volatile TtMmTriscMailbox &m0 = *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(0u);
        volatile TtMmTriscMailbox &m1 = *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(1u);
        volatile TtMmTriscMailbox &m2 = *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(2u);
        while (m0.done != s0 || m1.done != s1 || m2.done != s2) {
            pf_pump_sender(mm, a_send, seq, total_steps);
            pf_pump_sender(mm, w_send, seq, total_steps);
            pf_pump_out_writer(mm, ow, seq, freed, wr_vc, true);
            FENCE();
        }
        if (mm.write_output && mm.m_count > 0u && mm.n_count > 0u) {
            const MmStep step = mm_step_info(mm, t0);
            if (step.mc > 0u && step.nc > 0u) {
                ow.active = true;
                ow.m0 = step.m0;
                ow.mc = step.mc;
                ow.n0 = step.n0;
                ow.nc = step.nc;
                ow.idx = 0u;
                ow.total = step.mc * step.nc;
                ow.base_t = t1;
                ow.pace_steps = (macro + 1u < macros && k_steps > 2u) ? (k_steps - 2u) : 0u;
                ow.next_macro_allow = (macro + 1u < macros) ? (macro + 2u) : 0u;
                if (macro + 1u == macros) {
                    while (ow.active) {
                        pf_pump_out_writer(mm, ow, seq, freed, wr_vc, true);
                    }
                }
            } else if (macro + 1u < macros) {
                sync.stages_free.value = mm_tag(seq, macro + 2u);
                FENCE();
            }
        } else if (macro + 1u < macros) {
            sync.stages_free.value = mm_tag(seq, macro + 2u);
            FENCE();
        }
    }
    while ((a_send.active && a_send.next_t < total_steps) || (w_send.active && w_send.next_t < total_steps)) {
        pf_pump_sender(mm, a_send, seq, total_steps);
        pf_pump_sender(mm, w_send, seq, total_steps);
    }
    if (a_send.active) {
        while (!pf_all_free(sync.a_free, mm.cols, seq, total_steps)) {
        }
    }
    if (w_send.active) {
        while (!pf_all_free(sync.w_free, mm.rows, seq, total_steps)) {
        }
    }
    noc_wait_wr_sent(NOC0_BASE, ID_CAST);
    noc_wait_wr_sent(NOC1_BASE, ID_CAST);
    noc_wait_wr_sent(NOC0_BASE, ID_FREE);
    noc_wait_wr_sent(NOC1_BASE, ID_FREE);
    pf_sync_chip();
}

} // namespace q38pf
