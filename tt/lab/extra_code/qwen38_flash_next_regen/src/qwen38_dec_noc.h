// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Dual-NoC helpers, PCIe P2P lean rounds, sequenced contribute/collect/release,
// and per-core TT_LAB_TRACE event recorder for `brisc_qwen38_decode.cpp`.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "fw.h"
#include "qwen38_dec_fw.h"
#include "qwen38_math.h"

namespace q38dec {

constexpr uint32_t NOC1_BASE = 0xFFB30000u;
constexpr uint32_t NOC_COUNTER_CLEAR = 0x060u;
constexpr uint32_t NOC_OUTSTANDING_ID_BASE = 0x240u; // + id*4
constexpr uint32_t NOC_OUTGOING_WR_ID_BASE = 0x280u; // + id*4 (writes leaving L1)

constexpr uint32_t NOC_READ_BUF = 0u;
constexpr uint32_t NOC_WRITE_BUF = 1u;
constexpr uint32_t NOC_CAST_BUF = 3u;

// Static VC 1 non-posted write guarantees in-order arrival to a destination, including across PCIe P2P!
constexpr uint32_t NOC_CTRL_WR_VC1 = 0x12u | 0x80u | (1u << 13);
constexpr uint32_t NOC_CTRL_RD_VC0 = 0x10u | 0x80u;

// Transaction IDs: 0..1 double-buffered DRAM reads, 2 async next-phase prefetch, 3 PCIe P2P send,
// 4 multicast, 5 general sync, 12 post_sequenced sequence word.
constexpr uint32_t ID_PREFETCH = 2u;
constexpr uint32_t ID_PCIE = 3u;
constexpr uint32_t ID_CAST = 4u;
constexpr uint32_t ID_SYNC = 5u;
constexpr uint32_t ID_SEQ = 12u;

inline DecConfig g_cfg{};
inline uint32_t g_my_noc0 = 0u;
inline uint32_t g_my_noc1 = 0u;
inline uint32_t g_round = 0u;
inline uint32_t g_pcie_round = 0u;
inline bool g_trace_on = false;
inline uint32_t g_trace_idx = 0u;

static inline uint32_t wall_clock_lo() {
    return PHYS_RD32(0xFFB121F0u);
}

static inline uint32_t wall_clock_hi() {
    return PHYS_RD32(0xFFB121F8u);
}

static inline void dec_trace_reset() {
    g_trace_idx = 0u;
    auto *hdr = (volatile DecTraceHeader *)TT_DEC_L1_TRACE_ADDR;
    hdr->count = 0u;
    hdr->overflow = 0u;
    hdr->chip_idx = g_cfg.chip_idx;
    hdr->core_idx = g_cfg.core_idx;
    FENCE();
}

static inline void dec_trace(uint32_t tag, uint32_t arg) {
    if (!g_trace_on) {
        return;
    }
    const uint32_t lo = wall_clock_lo();
    const uint32_t hi = wall_clock_hi();
    if (g_trace_idx < TT_DEC_TRACE_MAX_EVENTS) {
        auto *ev = (volatile DecTraceEvent *)(TT_DEC_L1_TRACE_ADDR + sizeof(DecTraceHeader) +
                                              g_trace_idx * sizeof(DecTraceEvent));
        ev->tag = tag;
        ev->arg = arg;
        ev->cyc_lo = lo;
        ev->cyc_hi = hi;
        ++g_trace_idx;
    } else {
        auto *hdr = (volatile DecTraceHeader *)TT_DEC_L1_TRACE_ADDR;
        hdr->overflow = hdr->overflow + 1u;
    }
}

static inline void dec_trace_flush() {
    auto *hdr = (volatile DecTraceHeader *)TT_DEC_L1_TRACE_ADDR;
    hdr->count = g_trace_idx;
    FENCE();
}

static inline void noc_wait_cmd_all(uint32_t noc) {
    while (PHYS_RD32(noc + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) |
           PHYS_RD32(noc + 1u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) |
           PHYS_RD32(noc + 2u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) |
           PHYS_RD32(noc + 3u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
    }
}

static inline void noc_wait_id(uint32_t noc, uint32_t id) {
    while ((PHYS_RD32(noc + NOC_OUTSTANDING_ID_BASE + id * 4u) & 0xFFu) != 0u) {
    }
}

static inline void noc_wait_wr_sent(uint32_t noc, uint32_t id) {
    while ((PHYS_RD32(noc + NOC_OUTGOING_WR_ID_BASE + id * 4u) & 0xFFu) != 0u) {
    }
}

inline uint32_t g_mcast_ctrl[2]{};

static inline void dec_noc_init() {
    g_my_noc0 = PHYS_RD32(NOC0_BASE + NOC_ID_LOGICAL) & 0xFFFu;
    g_my_noc1 = PHYS_RD32(NOC1_BASE + NOC_ID_LOGICAL) & 0xFFFu;
    const uint32_t rx = g_cfg.my_noc0 & 63u;
    const uint32_t ry = g_cfg.my_noc0 >> 6;
    for (uint32_t r = 0u; r < 2u; ++r) {
        const uint32_t rect = g_cfg.mcast_rect[r];
        const uint32_t x1 = rect & 63u;
        const uint32_t y1 = (rect >> 6) & 63u;
        const uint32_t x0 = (rect >> 12) & 63u;
        const uint32_t y0 = (rect >> 18) & 63u;
        const bool contains_me = (g_cfg.mcast_count[r] > 0u) && (rx >= x0 && rx <= x1 && ry >= y0 && ry <= y1);
        g_mcast_ctrl[r] = 0x2u | 0x20u | 0x80u | (4u << 13) | g_cfg.cast_reserve | (contains_me ? (1u << 17) : 0u);
    }
    for (uint32_t ni = 0u; ni < 2u; ++ni) {
        const uint32_t noc = ni ? NOC1_BASE : NOC0_BASE;
        const uint32_t my_c = ni ? g_my_noc1 : g_my_noc0;
        // Disable NIU command FIFOs (bit 16 = 0) per Blackhole hardware safety rules.
        PHYS_WR32(noc + 0x100u, PHYS_RD32(noc + 0x100u) & ~(1u << 16));
        PHYS_WR32(noc + NOC_COUNTER_CLEAR, 0xFFFFu);
        noc_wait_cmd_all(noc);
        const uint32_t rb = noc + NOC_READ_BUF * NOC_CMD_BUF_OFFSET;
        PHYS_WR32(rb + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(rb + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(rb + NOC_RET_ADDR_HI, my_c);
        PHYS_WR32(rb + NOC_CTRL, NOC_CTRL_RD_VC0);
        const uint32_t wb = noc + NOC_WRITE_BUF * NOC_CMD_BUF_OFFSET;
        PHYS_WR32(wb + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(wb + NOC_TARG_ADDR_HI, my_c);
        PHYS_WR32(wb + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(wb + NOC_CTRL, NOC_CTRL_WR_VC1);
        const uint32_t cb = noc + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET;
        PHYS_WR32(cb + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(cb + NOC_TARG_ADDR_HI, my_c);
        PHYS_WR32(cb + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(cb + NOC_PACKET_TAG, ID_CAST << 10);
        PHYS_WR32(cb + NOC_CTRL, g_mcast_ctrl[ni]);
    }
}

static inline void noc_read_async(uint32_t src_coord, uint32_t src_addr, uint32_t dst_l1, uint32_t bytes, uint32_t id) {
    const uint32_t base = NOC0_BASE + NOC_READ_BUF * NOC_CMD_BUF_OFFSET;
    for (uint32_t off = 0u; off < bytes; off += 16384u) {
        const uint32_t rem = bytes - off;
        const uint32_t len = (rem < 16384u) ? rem : 16384u;
        while (PHYS_RD32(base + NOC_CMD_CTRL)) {
        }
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src_addr + off);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, src_coord);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst_l1 + off);
        PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
        PHYS_WR32(base + NOC_AT_LEN_BE, len);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        while (PHYS_RD32(base + NOC_CMD_CTRL)) {
        }
    }
}

// 64-bit PCIe NoC read from pinned host-RAM expert arena (Q-L B2): handles 4 GiB IOVA crossings and restores MID=0.
[[gnu::noinline, gnu::optimize("Os")]] static void noc_read_pcie_async(uint64_t src_addr, uint32_t dst_l1,
                                                                       uint32_t bytes, uint32_t id) {
    if (bytes == 0u || src_addr == 0ull) {
        return;
    }
    auto *b = (volatile uint32_t *)(NOC0_BASE + NOC_READ_BUF * NOC_CMD_BUF_OFFSET);
    const uint32_t tag = id << 10;
    while (bytes != 0u) {
        const uint32_t len = (bytes < 16384u) ? bytes : 16384u;
        while (b[NOC_CMD_CTRL >> 2]) {
        }
        b[NOC_TARG_ADDR_LO >> 2] = uint32_t(src_addr);
        b[NOC_TARG_ADDR_MID >> 2] = uint32_t(src_addr >> 32);
        b[NOC_TARG_ADDR_HI >> 2] = TT_DEC_PCIE_COORD;
        b[NOC_RET_ADDR_LO >> 2] = dst_l1;
        b[NOC_PACKET_TAG >> 2] = tag;
        b[NOC_AT_LEN_BE >> 2] = len;
        b[NOC_CMD_CTRL >> 2] = 1u;
        while (b[NOC_CMD_CTRL >> 2]) {
        }
        src_addr += len;
        dst_l1 += len;
        bytes -= len;
    }
    b[NOC_TARG_ADDR_MID >> 2] = 0u;
}

static inline void noc_read_sync(uint32_t src_coord, uint32_t src_addr, uint32_t dst_l1, uint32_t bytes) {
    if (bytes == 0u) {
        return;
    }
    noc_read_async(src_coord, src_addr, dst_l1, bytes, ID_SYNC);
    noc_wait_id(NOC0_BASE, ID_SYNC);
    FENCE();
}

static inline void noc_write_async_on(uint32_t noc, uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1,
                                      uint32_t bytes, uint32_t id) {
    const uint32_t base = noc + NOC_WRITE_BUF * NOC_CMD_BUF_OFFSET;
    for (uint32_t off = 0u; off < bytes; off += 16384u) {
        const uint32_t rem = bytes - off;
        const uint32_t len = (rem < 16384u) ? rem : 16384u;
        while (PHYS_RD32(base + NOC_CMD_CTRL)) {
        }
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr + off);
        PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
        PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
        PHYS_WR32(base + NOC_AT_LEN_BE, len);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        while (PHYS_RD32(base + NOC_CMD_CTRL)) {
        }
    }
}

static inline void noc_write_async(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes,
                                   uint32_t id) {
    noc_write_async_on(NOC0_BASE, dst_coord, dst_addr, src_l1, bytes, id);
}

static inline void noc_write_sync(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes) {
    if (bytes == 0u) {
        return;
    }
    FENCE_L1();
    noc_write_async(dst_coord, dst_addr, src_l1, bytes, ID_SYNC);
    noc_wait_id(NOC0_BASE, ID_SYNC);
}

// Posted unicast [payload] + sequenced 4-byte [seq] on static VC 1 (in-order arrival guaranteed).
static inline void post_sequenced_on(uint32_t noc, uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1,
                                     uint32_t bytes, uint32_t flag_addr, uint32_t seq) {
    FENCE_L1();
    if (bytes > 0u) {
        noc_write_async_on(noc, dst_coord, dst_addr, src_l1, bytes, 0u);
    }
    noc_wait_wr_sent(noc, ID_SEQ);
    const uint32_t seq_src = TT_DEC_L1_SEQ_SRC_ADDR + ((noc == NOC1_BASE) ? 16u : 0u);
    PHYS_WR32(seq_src, seq);
    FENCE_L1();
    noc_write_async_on(noc, dst_coord, flag_addr, seq_src, 4u, ID_SEQ);
}

static inline void post_sequenced(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes,
                                  uint32_t flag_addr, uint32_t seq) {
    post_sequenced_on(NOC0_BASE, dst_coord, dst_addr, src_l1, bytes, flag_addr, seq);
}

// Dual-NoC round_contribute: even slots use NOC0, odd slots use NOC1 on silicon -> 2x Root ingestion BW!
static inline void round_contribute(uint32_t src_l1, uint32_t dst_stage_addr, uint32_t bytes, uint32_t slot,
                                    uint32_t seq) {
    const uint32_t noc = (g_cfg.is_silicon && (slot & 1u)) ? NOC1_BASE : NOC0_BASE;
    post_sequenced_on(noc, g_cfg.root_noc0, dst_stage_addr, src_l1, bytes, TT_DEC_L1_ROUND_SEQ_ADDR + slot * 16u, seq);
    dec_trace(15u, slot);
}

static inline bool seq_lt(uint32_t a, uint32_t b) {
    return int32_t(a - b) < 0;
}

static inline void wait_exact(uint32_t addr, uint32_t seq) {
    while (PHYS_RD32(addr) != seq) {
        FENCE();
    }
    FENCE();
}

static inline void wait_round(uint32_t seq) {
    while (seq_lt(PHYS_RD32(TT_DEC_L1_ROUND_FLAG_ADDR), seq)) {
        FENCE();
    }
    FENCE();
    dec_trace(10u, seq);
}

static inline void round_collect(uint32_t contributors, uint32_t seq) {
    for (uint32_t i = 0u; i < contributors; ++i) {
        wait_exact(TT_DEC_L1_ROUND_SEQ_ADDR + i * 16u, seq);
    }
    dec_trace(5u, seq);
}

static inline void noc_mcast_chunk(uint32_t noc, uint32_t rect, uint32_t src_l1, uint32_t dst_l1, uint32_t len) {
    const uint32_t base = noc + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL)) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_l1);
    PHYS_WR32(base + NOC_RET_ADDR_HI, rect);
    PHYS_WR32(base + NOC_AT_LEN_BE, len);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
}

// Dual-NoC hardware multicast covering ALL cores on the chip (including root via bit 17, zero BRISC copy!).
static inline void mcast_all_src_dst(uint32_t src_l1, uint32_t dst_l1, uint32_t bytes) {
    if (bytes == 0u) {
        return;
    }
    FENCE_L1();
    if (g_cfg.num_cores <= 1u) {
        if (dst_l1 != src_l1) {
            auto *d = (uint32_t *)dst_l1;
            const auto *s = (const uint32_t *)src_l1;
            for (uint32_t i = 0u; i < bytes / 4u; ++i) {
                d[i] = s[i];
            }
        }
        return;
    }
    if (g_cfg.is_silicon && g_cfg.mcast_count[0] > 1u && g_cfg.mcast_count[1] > 1u) {
        const uint32_t rect0 = g_cfg.mcast_rect[0];
        const uint32_t r1 = g_cfg.mcast_rect[1];
        const uint32_t rect1 = ((r1 & 0xFFFu) << 12) | ((r1 >> 12) & 0xFFFu);
        for (uint32_t off = 0u; off < bytes; off += 16384u) {
            const uint32_t rem = bytes - off;
            const uint32_t len = (rem < 16384u) ? rem : 16384u;
            noc_mcast_chunk(NOC0_BASE, rect0, src_l1 + off, dst_l1 + off, len);
            noc_mcast_chunk(NOC1_BASE, rect1, src_l1 + off, dst_l1 + off, len);
        }
        return;
    }
    for (uint32_t r = 0u; r < 2u; ++r) {
        if (g_cfg.mcast_count[r] == 0u) {
            continue;
        }
        if (g_cfg.mcast_count[r] == 1u) {
            const uint32_t dst = g_cfg.mcast_rect[r] & 0xFFFu;
            if (dst == g_cfg.my_noc0) {
                if (dst_l1 != src_l1) {
                    auto *d = (uint32_t *)dst_l1;
                    const auto *s = (const uint32_t *)src_l1;
                    for (uint32_t i = 0u; i < bytes / 4u; ++i) {
                        d[i] = s[i];
                    }
                }
            } else {
                noc_write_sync(dst, dst_l1, src_l1, bytes);
            }
            continue;
        }
        const uint32_t cb = NOC0_BASE + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET;
        while (PHYS_RD32(cb + NOC_CMD_CTRL)) {
        }
        PHYS_WR32(cb + NOC_CTRL, g_mcast_ctrl[r]);
        for (uint32_t off = 0u; off < bytes; off += 16384u) {
            const uint32_t rem = bytes - off;
            noc_mcast_chunk(NOC0_BASE, g_cfg.mcast_rect[r], src_l1 + off, dst_l1 + off, (rem < 16384u) ? rem : 16384u);
        }
    }
}

static inline void round_release(uint32_t seq) {
    // Wait for NIU command-buffer acceptance BEFORE polling outgoing-write counter so ID_CAST cannot race!
    while (PHYS_RD32(NOC0_BASE + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
    }
    noc_wait_wr_sent(NOC0_BASE, ID_CAST);
    if (g_cfg.is_silicon) {
        while (PHYS_RD32(NOC1_BASE + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
        }
        noc_wait_wr_sent(NOC1_BASE, ID_CAST);
    }
    const uint32_t ring_src = TT_DEC_L1_ROUND_FLAG_ADDR + 16u + (seq & 1u) * 16u;
    PHYS_WR32(ring_src, seq);
    mcast_all_src_dst(ring_src, TT_DEC_L1_ROUND_FLAG_ADDR, 4u);
    dec_trace(8u, seq);
}

// Lean PCIe P2P all-to-all exchange: each chip sends [stage(bytes[self]) | seq] to all peers'
// RX parity bank and multicasts every chip's slice into `dst_data` in arrival order!
static inline void round_exchange(uint32_t dst_data, const uint32_t bytes[TT_DEC_MAX_CHIPS], uint32_t seq) {
    const uint32_t chips = g_cfg.num_chips;
    const uint32_t self = g_cfg.chip_idx;
    const uint32_t own = bytes[self];
    uint32_t offsets[TT_DEC_MAX_CHIPS];
    for (uint32_t c = 0u, off = 0u; c < chips; ++c) {
        offsets[c] = off;
        off += bytes[c];
    }
    const uint32_t stage = TT_DEC_L1_ROUND_STAGE_ADDR;
    if (chips == 1u) {
        if (own > 0u) {
            mcast_all_src_dst(stage, dst_data, own);
        }
        dec_trace(6u, seq);
        return;
    }
    ++g_pcie_round;
    const uint32_t rx = TT_DEC_L1_ROUND_RX_ADDR + (g_pcie_round & 1u) * TT_DEC_ROUND_RX_PARITY;
    PHYS_WR32(stage + own, seq);
    FENCE_L1();

    const uint32_t wb = NOC0_BASE + NOC_WRITE_BUF * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(wb + NOC_CMD_CTRL)) {
    }
    PHYS_WR32(wb + NOC_PACKET_TAG, ID_PCIE << 10);
    PHYS_WR32(wb + NOC_RET_ADDR_HI, TT_DEC_PCIE_COORD);
    for (uint32_t at = 0u; at < own + 16u; at += 16384u) {
        const uint32_t rem = own + 16u - at;
        const uint32_t len = (rem < 16384u) ? rem : 16384u;
        PHYS_WR32(wb + NOC_TARG_ADDR_LO, stage + at);
        PHYS_WR32(wb + NOC_AT_LEN_BE, len);
        for (uint32_t c = 0u; c < chips; ++c) {
            if (c == self) {
                continue;
            }
            const uint64_t peer =
                ((uint64_t(g_cfg.peer_bar_hi[c]) << 32) | g_cfg.peer_bar_lo[c]) + rx + offsets[self] + self * 16u + at;
            while (PHYS_RD32(wb + NOC_CMD_CTRL)) {
            }
            PHYS_WR32(wb + NOC_RET_ADDR_MID, uint32_t(peer >> 32));
            PHYS_WR32(wb + NOC_RET_ADDR_LO, uint32_t(peer));
            PHYS_WR32(wb + NOC_CMD_CTRL, 1u);
        }
    }
    while (PHYS_RD32(wb + NOC_CMD_CTRL)) {
    }
    PHYS_WR32(wb + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(wb + NOC_PACKET_TAG, 0u);
    dec_trace(7u, seq);

    if (own > 0u) {
        mcast_all_src_dst(stage, dst_data + offsets[self], own);
    }
    uint32_t pending = ((1u << chips) - 1u) & ~(1u << self);
    while (pending) {
        for (uint32_t c = 0u; c < chips; ++c) {
            if (!(pending & (1u << c))) {
                continue;
            }
            const uint32_t src = rx + offsets[c] + c * 16u;
            if (PHYS_RD32(src + bytes[c]) != seq) {
                continue;
            }
            pending &= ~(1u << c);
            if (bytes[c] > 0u) {
                mcast_all_src_dst(src, dst_data + offsets[c], bytes[c]);
            }
        }
        FENCE();
    }
    noc_wait_wr_sent(NOC0_BASE, ID_PCIE);
    dec_trace(6u, seq);
}

static inline void round_gather_equal(uint32_t contributors, uint32_t dst_data, uint32_t slice_bytes, uint32_t seq) {
    uint32_t sizes[TT_DEC_MAX_CHIPS];
    for (uint32_t c = 0u; c < g_cfg.num_chips; ++c) {
        sizes[c] = slice_bytes;
    }
    round_collect(contributors, seq);
    round_exchange(dst_data, sizes, seq);
    round_release(seq);
}

} // namespace q38dec
