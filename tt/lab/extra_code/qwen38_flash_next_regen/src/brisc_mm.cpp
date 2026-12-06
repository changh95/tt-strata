// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Standalone BRISC firmware for the 3-TRISC + BRISC 2D-multicast 64x64 matmul benchmark (Bench #2).
// - Starts TRISC0/1/2 from L1 slots (invalidating TRISC icaches first).
// - Diagonal A senders read A from DRAM (NoC 0) and multicast along rows (NoC 0, up to 2 rects).
// - Diagonal W senders read W from DRAM (NoC 0) and multicast down columns (NoC 1, 1 rect).
// - Double-buffered A/W slots overlapped with TRISC0/1/2 compute.
// - Writes BF16 output blocks to DRAM on NoC 1 (static VC) after each macro block.

#include <stddef.h>
#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "mm_bench.h"

extern "C" void *memset(void *dst, int v, size_t n) {
    auto *p = (uint8_t *)dst;
    for (size_t i = 0; i < n; ++i) {
        p[i] = uint8_t(v);
    }
    return dst;
}

namespace {

constexpr uint32_t NOC1_BASE = 0xFFB30000u;
constexpr uint32_t NOC_OUTSTANDING_ID_BASE = 0x240u; // 16 per-ID outstanding req counters (& 0xFF)

constexpr uint32_t NOC_READ_BUF = 0u;
constexpr uint32_t NOC_WRITE_BUF = 1u;
constexpr uint32_t NOC_CAST_BUF = 3u;

constexpr uint32_t ID_A_READ_BASE = 0u; // 0..3 on NoC 0
constexpr uint32_t ID_W_READ_BASE = 4u; // 4..7 on NoC 0
constexpr uint32_t ID_CAST = 8u;
constexpr uint32_t ID_FREE = 9u;
constexpr uint32_t ID_OUT_WR = 10u;

static inline uint32_t wall_clock() {
    return PHYS_RD32(0xFFB121F0u);
}

static inline void cfg(uint32_t reg, uint32_t value) {
    PHYS_WR32(TENSIX_CFG_BASE + reg * 4u, value);
}

static inline void noc_wait_cmd(uint32_t noc, uint32_t buf) {
    // Wait for all active initiators on this NoC to finish initiating before triggering any buffer
    // while request FIFOs are disabled (prevents stale disabled-FIFO entries if later firmware enables bit 16).
    (void)buf;
    while (PHYS_RD32(noc + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) |
           PHYS_RD32(noc + 1u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) |
           PHYS_RD32(noc + 3u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
    }
}

static inline bool noc_read_idle(uint32_t noc, uint32_t id) {
    return (PHYS_RD32(noc + NOC_OUTSTANDING_ID_BASE + id * 4u) & 0xFFu) == 0u;
}

static inline bool noc_write_idle(uint32_t noc, uint32_t id) {
    return (PHYS_RD32(noc + NOC_OUTSTANDING_ID_BASE + id * 4u) & 0xFFu) == 0u;
}

static inline void noc_read_async(uint32_t coord, uint32_t dram_addr, uint32_t l1_addr, uint32_t bytes, uint32_t id,
                                  uint32_t vc) {
    const uint32_t base = NOC0_BASE + NOC_READ_BUF * NOC_CMD_BUF_OFFSET;
    noc_wait_cmd(NOC0_BASE, NOC_READ_BUF);
    PHYS_WR32(base + NOC_TARG_ADDR_LO, dram_addr);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, coord);
    PHYS_WR32(base + NOC_RET_ADDR_LO, l1_addr);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, PHYS_RD32(NOC0_BASE + NOC_ID_LOGICAL) & 0xFFFu);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_CTRL, 0x10u | 0x80u | (vc << 13)); // read, resp_marked, static VC
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    while (PHYS_RD32(base + NOC_CMD_CTRL)) { // wait until NIU accepts cmd and increments outstanding counter
    }
}

static inline void noc_write_async(uint32_t noc, uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes,
                                   uint32_t id, bool nonposted, uint32_t vc) {
    const uint32_t base = noc + NOC_WRITE_BUF * NOC_CMD_BUF_OFFSET;
    noc_wait_cmd(noc, NOC_WRITE_BUF);
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, PHYS_RD32(noc + NOC_ID_LOGICAL) & 0xFFFu);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_CTRL, 0x2u | (nonposted ? 0x10u : 0u) | 0x80u | (vc << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    if (nonposted) {
        while (PHYS_RD32(base + NOC_CMD_CTRL)) {
        }
    }
}

static inline void noc_mcast_setup(uint32_t noc, uint32_t cast_reserve) {
    const uint32_t base = noc + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET;
    noc_wait_cmd(noc, NOC_CAST_BUF);
    PHYS_WR32(base + NOC_CTRL, 0x2u | 0x20u | 0x80u | (4u << 13) | cast_reserve); // posted bcast static VC 4
    PHYS_WR32(base + NOC_PACKET_TAG, ID_CAST << 10);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, PHYS_RD32(noc + NOC_ID_LOGICAL) & 0xFFFu);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
}

static inline void noc_mcast_send(uint32_t noc, uint32_t rect, uint32_t l1_addr, uint32_t bytes) {
    const uint32_t base = noc + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET;
    noc_wait_cmd(noc, NOC_CAST_BUF);
    PHYS_WR32(base + NOC_TARG_ADDR_LO, l1_addr);
    PHYS_WR32(base + NOC_RET_ADDR_LO, l1_addr);
    PHYS_WR32(base + NOC_RET_ADDR_HI, rect);
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
}

static inline void noc_read_chunked(uint32_t coord, uint32_t dram_addr, uint32_t l1_addr, uint32_t bytes, uint32_t id,
                                    uint32_t vc) {
    for (uint32_t off = 0u; off < bytes; off += 16384u) {
        const uint32_t rem = bytes - off;
        noc_read_async(coord, dram_addr + off, l1_addr + off, rem < 16384u ? rem : 16384u, id, vc);
    }
}

static inline void noc_mcast_chunked(uint32_t noc, uint32_t rect, uint32_t l1_addr, uint32_t bytes) {
    for (uint32_t off = 0u; off < bytes; off += 16384u) {
        const uint32_t rem = bytes - off;
        noc_mcast_send(noc, rect, l1_addr + off, rem < 16384u ? rem : 16384u);
    }
}

static inline uint32_t trisc_issue(uint32_t idx, uint32_t cmd, uint32_t a0 = 0u, uint32_t a1 = 0u, uint32_t a2 = 0u,
                                   uint32_t a3 = 0u) {
    volatile TtMmTriscMailbox &box = *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(idx);
    box.args[0] = a0;
    box.args[1] = a1;
    box.args[2] = a2;
    box.args[3] = a3;
    box.args[4] = 0u;
    box.command = cmd;
    FENCE();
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

static void hw_init_and_start_triscs() {
    // Clear NIU_CFG_0 bit 16 (command FIFOs off) and outstanding-ID counters on both NoCs so prior firmware
    // (e.g. brisc.cpp on row 0) cannot leave FIFO mode enabled or stale outstanding counts.
    PHYS_WR32(NOC0_BASE + 0x100u, PHYS_RD32(NOC0_BASE + 0x100u) & ~(1u << 16));
    PHYS_WR32(NOC1_BASE + 0x100u, PHYS_RD32(NOC1_BASE + 0x100u) & ~(1u << 16));
    PHYS_WR32(NOC0_BASE + 0x060u, 0xFFFFu);
    PHYS_WR32(NOC1_BASE + 0x060u, 0xFFFFu);

    cfg(0u, 0u);
    for (uint32_t reg = 180u; reg < 184u; ++reg) {
        cfg(reg, 0u);
    }
    cfg(2u, 0x00000000u);
    cfg(18u, 0x00000001u); // pack reads 32-bit FP32 Dst
    cfg(20u, 0x00000000u);
    cfg(24u, 0x0000FFFFu);
    cfg(28u, 0x00000100u);
    cfg(50u, 0x00000100u); // unpack0: add destination counters to context base
    cfg(56u, 0x00100000u);
    cfg(59u, 0x00000100u); // unpack1: destination Z stride, in bytes
    cfg(84u, 0x00400040u); // unpack0 contexts: compensate for 4-row destination offset
    cfg(113u, 0x00000008u);
    cfg(120u, uint32_t(DataFormat::BF16));
    cfg(121u, 0x00000003u);

    // Zero sync block once at boot.
    auto *sp = (volatile uint32_t *)TT_MM_SYNC_ADDR;
    for (uint32_t i = 0u; i < sizeof(TtMmSync) / 4u; ++i) {
        sp[i] = 0u;
    }

    // Zero TRISC mailboxes and start TRISC0, TRISC1, TRISC2.
    for (uint32_t t = 0u; t < 3u; ++t) {
        auto *m = (volatile uint32_t *)TT_MM_TRISC_MAILBOX(t);
        for (uint32_t i = 0u; i < sizeof(TtMmTriscMailbox) / 4u; ++i) {
            m[i] = 0u;
        }
    }
    PHYS_WR32(0xFFB12228u, TT_MM_TRISC0_ADDR);
    PHYS_WR32(0xFFB1222Cu, TT_MM_TRISC1_ADDR);
    PHYS_WR32(0xFFB12230u, TT_MM_TRISC2_ADDR);
    PHYS_WR32(0xFFB12234u, 7u); // override reset PCs for TRISC0/1/2
    cfg(185u, 0xEu);            // invalidate TRISC0/1/2 instruction caches
    FENCE();
    PHYS_WR32(0xFFB121B0u, PHYS_RD32(0xFFB121B0u) & ~(7u << 12));

    // Have all 3 TRISCs clear their thread state and configure AddrMods.
    uint32_t s[3];
    for (uint32_t t = 0u; t < 3u; ++t) {
        s[t] = trisc_issue(t, TT_MM_TRISC_SETUP);
    }
    for (uint32_t t = 0u; t < 3u; ++t) {
        trisc_wait(t, s[t]);
    }
}

static void setup_tensix_cfg(const TtMmDesc &mm) {
    const uint32_t wfmt = (mm.w_format == TT_MM_FMT_BFP4)   ? uint32_t(DataFormat::BFP4)
                          : (mm.w_format == TT_MM_FMT_BFP8) ? uint32_t(DataFormat::BFP8)
                                                            : uint32_t(DataFormat::BF16);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    cfg(1u, (wfmt << 17) | (bf16 << 21) | (uint32_t(DataFormat::FP32) << 25) | (1u << 29));
    cfg(12u, 64u << 16); // pack source Y stride = 64 B (matches FP32 intermediate format)
    // Unpacker 1: activations (BF16 64x16 faces = 1024 datums per Y).
    cfg(112u, (1024u << 16) | 0x10u | bf16);
    cfg(120u, bf16);
    cfg(121u, 0x03u);
    cfg(uint32_t(L1Base::Unpack1), mm.a_slots / 16u - 1u);
    FENCE();
}

// One side (A or W) DRAM reader + 2D multicast sender.
struct SideSender {
    bool active = false;
    bool is_a = false;
    uint32_t noc = 0u;
    uint32_t rects[4]{};
    uint32_t receivers = 0u;
    uint32_t self_idx = 0u;
    uint32_t next_t = 0u;
    bool streaming = false;
    uint32_t blocks = 0u;
    uint32_t issued = 0u;
    uint32_t landed = 0u;
    uint32_t cast_idx = 0u;
    uint32_t slot = 0u;
};

static bool all_receivers_free(const volatile TtMmSyncWord *arr, uint32_t count, uint32_t seq, uint32_t need) {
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

static void pump_sender(const TtMmDesc &mm, SideSender &s, uint32_t seq, uint32_t end_t) {
    if (!s.active) {
        return;
    }
    volatile TtMmSync &sync = *(volatile TtMmSync *)TT_MM_SYNC_ADDR;
    const uint32_t k_steps = mm_k_steps(mm);
    const uint32_t vc = (mm.row + mm.col) & 3u;

    if (!s.streaming) {
        if (s.next_t >= end_t) {
            return;
        }
        // Double-buffered: slot (next_t % 2) is free once all receivers finished step (next_t - 2).
        const uint32_t need = s.next_t >= 2u ? (s.next_t - 1u) : 0u;
        const volatile TtMmSyncWord *free_arr = s.is_a ? sync.a_free : sync.w_free;
        if (!all_receivers_free(free_arr, s.receivers, seq, need)) {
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
    const uint32_t block_bytes = s.is_a ? (mm.step_faces * TT_MM_FACE_BYTES) : mm.w_block_bytes;
    const uint32_t l1_base =
        s.is_a ? (mm.a_slots + s.slot * mm.mb * block_bytes) : (mm.w_slots + s.slot * mm.nb * block_bytes);

    // 1. Issue up to 4 in-flight DRAM block reads on NoC 0 (striped across all 8 DRAM channels!).
    while (s.issued < s.blocks && (s.issued - s.landed) < 4u) {
        const uint32_t bi = s.issued;
        const uint32_t global_b = s.is_a ? (mm.m_first + step.m0 + bi) : (mm.n_first + step.n0 + bi);
        const uint32_t ch = global_b & 7u;
        const uint32_t ch_b = global_b >> 3;
        const uint32_t dram_base = s.is_a ? mm.a_dram_base : mm.w_dram_base;
        const uint32_t dram_off = dram_base + (ch_b * k_steps + step.ks) * block_bytes;
        const uint32_t l1_dst = l1_base + bi * block_bytes;
        const uint32_t id = id_base + (bi & 3u);
        noc_read_chunked(mm.dram_noc0[ch], dram_off, l1_dst, block_bytes, id, vc);
        ++s.issued;
    }

    // 2. Check completed reads.
    while (s.landed < s.issued && noc_read_idle(NOC0_BASE, id_base + (s.landed & 3u))) {
        ++s.landed;
    }

    // 3. Multicast landed blocks along row (NoC 0) or down column (NoC 1).
    while (s.cast_idx < s.landed) {
        const uint32_t l1_src = l1_base + s.cast_idx * block_bytes;
        for (uint32_t r = 0u; r < 4u; ++r) {
            if (s.rects[r]) {
                noc_mcast_chunked(s.noc, s.rects[r], l1_src, block_bytes);
            }
        }
        ++s.cast_idx;
    }

    // 4. Once all blocks of this step are multicast, publish ready tag locally and to all receivers.
    if (s.cast_idx == s.blocks) {
        const uint32_t ready_val = mm_tag(seq, s.next_t + 1u);
        volatile TtMmSyncWord &flag = s.is_a ? sync.a_flag[s.slot] : sync.w_flag[s.slot];
        volatile TtMmSyncWord &ready = s.is_a ? sync.a_ready : sync.w_ready;
        flag.value = ready_val;
        ready.value = ready_val;
        FENCE();
        const uint32_t ready_addr =
            TT_MM_SYNC_ADDR + (s.is_a ? offsetof(TtMmSync, a_ready) : offsetof(TtMmSync, w_ready));
        const uint32_t flag_addr = TT_MM_SYNC_ADDR +
                                   (s.is_a ? offsetof(TtMmSync, a_flag) : offsetof(TtMmSync, w_flag)) +
                                   s.slot * sizeof(TtMmSyncWord);
        for (uint32_t r = 0u; r < 4u; ++r) {
            if (s.rects[r]) {
                const uint32_t base = s.noc + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET;
                noc_wait_cmd(s.noc, NOC_CAST_BUF);
                PHYS_WR32(base + NOC_TARG_ADDR_LO, flag_addr);
                PHYS_WR32(base + NOC_RET_ADDR_LO, ready_addr);
                PHYS_WR32(base + NOC_RET_ADDR_HI, s.rects[r]);
                PHYS_WR32(base + NOC_AT_LEN_BE, 16u);
                PHYS_WR32(base + NOC_CMD_CTRL, 1u);
            }
        }
        s.streaming = false;
        ++s.next_t;
    }
}

struct OutWriter {
    bool active = false;
    uint32_t m0 = 0u;
    uint32_t mc = 0u;
    uint32_t n0 = 0u;
    uint32_t nc = 0u;
    uint32_t idx = 0u;
    uint32_t total = 0u;
    uint32_t base_t = 0u;
    uint32_t pace_steps = 0u; // 0 = issue all immediately
    uint32_t next_macro_allow = 0u;
};

static void pump_out_writer(const TtMmDesc &mm, OutWriter &ow, uint32_t seq, uint32_t freed, uint32_t wr_vc,
                            bool flush) {
    if (!ow.active) {
        return;
    }
    uint32_t allow = ow.total;
    if (!flush && ow.pace_steps > 0u) {
        const uint32_t done_steps = freed > ow.base_t ? (freed - ow.base_t) : 0u;
        if (done_steps >= ow.pace_steps) {
            allow = ow.total;
        } else {
            allow = ((done_steps + 1u) * ow.total + ow.pace_steps - 1u) / ow.pace_steps;
            if (allow > ow.total) {
                allow = ow.total;
            }
        }
    }
    while (ow.idx < allow) {
        const uint32_t j = ow.idx / ow.mc;
        const uint32_t i = ow.idx - j * ow.mc;
        const uint32_t b = i * mm.nb + j;
        const uint32_t gm = mm.m_first + ow.m0 + i;
        const uint32_t gn = mm.n_first + ow.n0 + j;
        const uint32_t out_idx = gm * mm.n_blocks + gn;
        const uint32_t ch = out_idx & 7u;
        const uint32_t ch_idx = out_idx >> 3;
        const uint32_t dst_addr = mm.o_dram_base + ch_idx * TT_MM_BF16_BLOCK_BYTES;
        const uint32_t src_l1 = mm.stages + b * TT_MM_BF16_BLOCK_BYTES;
        const bool use_noc0 = ((ow.idx + mm.row + mm.col) & 1u) == 0u;
        if (use_noc0) {
            noc_write_async(NOC0_BASE, mm.dram_noc0[ch], dst_addr, src_l1, TT_MM_BF16_BLOCK_BYTES, ID_OUT_WR, true,
                            wr_vc);
        } else {
            noc_write_async(NOC1_BASE, mm.dram_noc1[ch], dst_addr, src_l1, TT_MM_BF16_BLOCK_BYTES, ID_OUT_WR, true,
                            wr_vc);
        }
        ++ow.idx;
    }
    if (ow.idx == ow.total && noc_write_idle(NOC0_BASE, ID_OUT_WR) && noc_write_idle(NOC1_BASE, ID_OUT_WR)) {
        ow.active = false;
        if (ow.next_macro_allow) {
            volatile TtMmSync &sync = *(volatile TtMmSync *)TT_MM_SYNC_ADDR;
            sync.stages_free.value = mm_tag(seq, ow.next_macro_allow);
            FENCE();
        }
    }
}

static void run_one_matmul(const TtMmDesc &mm, uint32_t seq) {
    const uint32_t k_steps = mm_k_steps(mm);
    const uint32_t macros = mm.m_macros * mm.n_macros;
    const uint32_t total_steps = macros * k_steps;
    volatile TtMmSync &sync = *(volatile TtMmSync *)TT_MM_SYNC_ADDR;

    noc_mcast_setup(NOC0_BASE, mm.cast_reserve);
    noc_mcast_setup(NOC1_BASE, mm.cast_reserve);

    SideSender a_send{};
    a_send.active = (mm.a_sender == mm.self);
    a_send.is_a = true;
    a_send.noc = NOC0_BASE;
    for (uint32_t r = 0u; r < 4u; ++r) {
        a_send.rects[r] = mm.a_rects[r];
    }
    a_send.receivers = mm.cols;
    a_send.self_idx = mm.col;

    SideSender w_send{};
    w_send.active = (mm.w_sender == mm.self);
    w_send.is_a = false;
    w_send.noc = NOC1_BASE;
    w_send.rects[0] = mm.w_rect;
    w_send.rects[1] = 0u;
    w_send.rects[2] = 0u;
    w_send.rects[3] = 0u;
    w_send.receivers = mm.rows;
    w_send.self_idx = mm.row;

    // Reset thread 0's unpacked GPR2 to sentinel 0x3FFF before starting steps.
    volatile uint32_t *unpacked_gpr = (volatile uint32_t *)(TENSIX_REGFILE_BASE + TT_MM_UNPACKED_GPR * 4u);
    *unpacked_gpr = TT_MM_SEQ_MASK;
    // Macro 0 is immediately allowed to pack into stages.
    sync.stages_free.value = mm_tag(seq, 1u);
    FENCE();

    uint32_t freed = 0u;
    const uint32_t wr_vc = (mm.row + mm.col) & 3u;
    OutWriter ow{};

    setup_tensix_cfg(mm);

    for (uint32_t macro = 0u; macro < macros; ++macro) {
        const uint32_t t0 = macro * k_steps;
        const uint32_t t1 = t0 + k_steps;

        // Initialize Unpacker 0/1 thread state & semaphores on TRISC0 (while TRISC1/2 are idle).
        const uint32_t s_init = trisc_issue(0u, 3u);
        trisc_wait(0u, s_init);

        // Kick all 3 TRISCs for this macro block.
        const uint32_t s0 = trisc_issue(0u, TT_MM_TRISC_RUN, seq, t0, t1, 0u);
        const uint32_t s1 = trisc_issue(1u, TT_MM_TRISC_RUN, seq, t0, t1, 0u);
        const uint32_t s2 = trisc_issue(2u, TT_MM_TRISC_RUN, seq, t0, t1, 0u);

        // Pump A/W senders, paced prior-macro output writes, and unpacked step frees while TRISCs run.
        while (freed < t1) {
            pump_sender(mm, a_send, seq, total_steps);
            pump_sender(mm, w_send, seq, total_steps);
            pump_out_writer(mm, ow, seq, freed, wr_vc, false);
            const uint32_t u = *unpacked_gpr & TT_MM_SEQ_MASK;
            if (u != TT_MM_SEQ_MASK && u >= freed) {
                freed = u + 1u;
                const uint32_t free_val = mm_tag(seq, freed);
                if (a_send.active) {
                    sync.a_free[mm.col].value = free_val;
                } else {
                    sync.free_scratch[0].value = free_val;
                    FENCE();
                    noc_write_async(NOC0_BASE, mm.a_sender,
                                    TT_MM_SYNC_ADDR + offsetof(TtMmSync, a_free) + mm.col * sizeof(TtMmSyncWord),
                                    TT_MM_SYNC_ADDR + offsetof(TtMmSync, free_scratch), 16u, ID_FREE, false, wr_vc);
                }
                if (w_send.active) {
                    sync.w_free[mm.row].value = free_val;
                } else {
                    sync.free_scratch[1].value = free_val;
                    FENCE();
                    noc_write_async(NOC1_BASE, mm.w_sender,
                                    TT_MM_SYNC_ADDR + offsetof(TtMmSync, w_free) + mm.row * sizeof(TtMmSyncWord),
                                    TT_MM_SYNC_ADDR + offsetof(TtMmSync, free_scratch) + sizeof(TtMmSyncWord), 16u,
                                    ID_FREE, false, wr_vc);
                }
            }
        }

        // Wait for all 3 TRISCs to finish hardware drain for this macro block, pumping ahead for the next.
        volatile TtMmTriscMailbox &m0 = *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(0u);
        volatile TtMmTriscMailbox &m1 = *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(1u);
        volatile TtMmTriscMailbox &m2 = *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(2u);
        while (m0.done != s0 || m1.done != s1 || m2.done != s2) {
            pump_sender(mm, a_send, seq, total_steps);
            pump_sender(mm, w_send, seq, total_steps);
            pump_out_writer(mm, ow, seq, freed, wr_vc, true);
            FENCE();
        }

        // Schedule BF16 output writes from `stages` across NoC 0 + NoC 1!
        // For non-final macros, overlap & pace writes across the next macro's K steps (TRISC2 waits on stages_free).
        if (mm.write_output) {
            const MmStep step = mm_step_info(mm, t0);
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
                    pump_out_writer(mm, ow, seq, freed, wr_vc, true);
                }
            }
        } else if (macro + 1u < macros) {
            sync.stages_free.value = mm_tag(seq, macro + 2u);
            FENCE();
        }
    }

    // Drain any remaining sender steps and ensure all receivers finished unpacking before next iter.
    while ((a_send.active && a_send.next_t < total_steps) || (w_send.active && w_send.next_t < total_steps)) {
        pump_sender(mm, a_send, seq, total_steps);
        pump_sender(mm, w_send, seq, total_steps);
    }
    if (a_send.active) {
        while (!all_receivers_free(sync.a_free, mm.cols, seq, total_steps)) {
        }
    }
    if (w_send.active) {
        while (!all_receivers_free(sync.w_free, mm.rows, seq, total_steps)) {
        }
    }
}

} // namespace

extern "C" void brisc_main() {
    hw_init_and_start_triscs();
    volatile TtMmDesc &desc = *(volatile TtMmDesc *)TT_MM_DESC_ADDR;
    uint32_t seen = 0u;
    uint32_t run_seq = 1u;
    for (;;) {
        FENCE();
        const uint32_t go = desc.go;
        if (go == seen) {
            continue;
        }
        if (go == TT_MM_CMD_STOP) {
            uint32_t s[3];
            for (uint32_t t = 0u; t < 3u; ++t) {
                s[t] = trisc_issue(t, TT_MM_TRISC_PARK);
            }
            for (uint32_t t = 0u; t < 3u; ++t) {
                trisc_wait(t, s[t]);
            }
            desc.done = TT_MM_CMD_STOP;
            FENCE();
            for (;;) {
            }
        }

        // Snapshot descriptor.
        TtMmDesc mm;
        const auto *src = (const volatile uint32_t *)TT_MM_DESC_ADDR;
        auto *dst = (uint32_t *)&mm;
        for (uint32_t i = 0u; i < sizeof(mm) / 4u; ++i) {
            dst[i] = src[i];
        }
        desc.starved = 0u;
        FENCE();

        const uint32_t iters = mm.iters ? mm.iters : 1u;
        const uint32_t begin = wall_clock();
        for (uint32_t iter = 0u; iter < iters; ++iter) {
            run_one_matmul(mm, run_seq++);
        }
        const uint32_t elapsed = wall_clock() - begin;
        desc.cycles = elapsed;
        FENCE();
        desc.done = seen = go;
        FENCE();
    }
}
