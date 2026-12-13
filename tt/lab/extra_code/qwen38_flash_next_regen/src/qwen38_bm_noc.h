// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Dual-NoC helpers, sequenced local rounds, ERISC1 2-VC ring all-gather (`erisc_qb2.cpp`),
// and per-core TT_LAB_TRACE event recorder for Track 2 `brisc_qwen38_batch_mtp.cpp`.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "fw.h"
#include "qwen38_bm_fw.h"
#include "qwen38_math.h"

#ifdef TT_BM_WITH_TEST_OPS
#define TT_BM_ENABLE_HOST_PULL 0
#else
#define TT_BM_ENABLE_HOST_PULL 1
#endif
#define TT_BM_ENABLE_PULL_STRESS (TT_BM_ENABLE_HOST_PULL && TT_BM_WITH_PULL_STRESS)
#define TT_BM_ENABLE_CPU_LANE TT_BM_ENABLE_HOST_PULL // tt-strata Q-L B3: serving image only (the _test image has no host tier)

namespace q38bm {

constexpr uint32_t NOC1_BASE = 0xFFB30000u;
constexpr uint32_t NOC_COUNTER_CLEAR = 0x060u;
constexpr uint32_t NOC_OUTSTANDING_ID_BASE = 0x240u;
constexpr uint32_t NOC_OUTGOING_WR_ID_BASE = 0x280u;

constexpr uint32_t NOC_READ_BUF = 0u;
constexpr uint32_t NOC_WRITE_BUF = 1u;
constexpr uint32_t NOC_CAST_BUF = 3u;

constexpr uint32_t NOC_CTRL_WR_VC1 = 0x12u | 0x80u | (1u << 13);
constexpr uint32_t NOC_CTRL_RD_VC0 = 0x10u | 0x80u;

// Transaction IDs: 0..1 double-buffered DRAM reads, 2 async prefetch, 3 ETH trigger,
// 4 multicast, 5 general sync, 12 post_sequenced sequence word.
constexpr uint32_t ID_PREFETCH = 2u;
constexpr uint32_t ID_ETH = 3u;
constexpr uint32_t ID_CAST = 4u;
constexpr uint32_t ID_SYNC = 5u;
constexpr uint32_t ID_SEQ = 12u;
constexpr uint32_t ID_PCIE = 14u;
constexpr uint32_t ID_LANE = 13u; // tt-strata Q-L B3: CPU-lane record writes (root, MoE stage only; 13 is MTP's otherwise)

inline BmConfig g_cfg{};
inline uint32_t g_my_noc0 = 0u;
inline uint32_t g_my_noc1 = 0u;
inline uint32_t g_round = 0u;
inline uint32_t g_eth_seq = 0u;
inline uint32_t g_pcie_round = 0u;
inline uint32_t g_last_eth_base = 0u;
inline uint32_t g_last_eth_stride = 0u;
inline bool g_trace_on = false;
inline uint32_t g_trace_idx = 0u;
inline uint32_t g_mcast_ctrl[2]{};
inline uint32_t g_mcast_ctrl_noself[2]{};
#if TT_BM_ENABLE_HOST_PULL
inline uint32_t g_p2p_cycles = 0u;
#endif
#if TT_BM_ENABLE_CPU_LANE
inline bool g_bm_cpu_lane = false; // TT_BM_FLAG_CPU_LANE of the current command
inline uint32_t g_bm_cmd_seq = 0u; // the current command's seq (the lane record tag is (seq << 6) | layer)
#endif
#if TT_BM_ENABLE_PULL_STRESS
inline bool g_p2p_pull_stress = false;
inline uint32_t g_stress_off = 0u;
#endif

static inline uint32_t wall_clock_lo() {
    return PHYS_RD32(0xFFB121F0u);
}

static inline uint32_t wall_clock_hi() {
    return PHYS_RD32(0xFFB121F8u);
}

static inline void bm_trace_reset() {
    g_trace_idx = 0u;
    auto *hdr = (volatile BmTraceHeader *)TT_BM_L1_TRACE_ADDR;
    hdr->count = 0u;
    hdr->overflow = 0u;
    hdr->chip_idx = g_cfg.chip_idx;
    hdr->core_idx = g_cfg.core_idx;
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void bm_trace_slow(uint32_t tag, uint32_t arg) {
    const uint32_t lo = wall_clock_lo();
    const uint32_t hi = wall_clock_hi();
    if (g_trace_idx < TT_BM_TRACE_MAX_EVENTS) {
        auto *ev =
            (volatile BmTraceEvent *)(TT_BM_L1_TRACE_ADDR + sizeof(BmTraceHeader) + g_trace_idx * sizeof(BmTraceEvent));
        ev->tag = tag;
        ev->arg = arg;
        ev->cyc_lo = lo;
        ev->cyc_hi = hi;
        ++g_trace_idx;
    } else {
        auto *hdr = (volatile BmTraceHeader *)TT_BM_L1_TRACE_ADDR;
        hdr->overflow = hdr->overflow + 1u;
    }
}

static inline void bm_trace(uint32_t tag, uint32_t arg) {
    if (__builtin_expect(g_trace_on, 0)) {
        bm_trace_slow(tag, arg);
    }
}

static inline void bm_trace_flush() {
    auto *hdr = (volatile BmTraceHeader *)TT_BM_L1_TRACE_ADDR;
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

[[gnu::noinline, gnu::optimize("Os")]] static void bm_noc_init() {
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
        const uint32_t base = 0x2u | 0x20u | 0x80u | (4u << 13) | g_cfg.cast_reserve;
        g_mcast_ctrl_noself[r] = base;
        g_mcast_ctrl[r] = base | (contains_me ? (1u << 17) : 0u);
    }
    for (uint32_t ni = 0u; ni < 2u; ++ni) {
        const uint32_t noc = ni ? NOC1_BASE : NOC0_BASE;
        const uint32_t my_c = ni ? g_my_noc1 : g_my_noc0;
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

[[gnu::noinline]] static void noc_read_async_on(uint32_t noc, uint32_t src_coord, uint32_t src_addr, uint32_t dst_l1,
                                                uint32_t bytes, uint32_t id) {
    auto *b = (volatile uint32_t *)(noc + NOC_READ_BUF * NOC_CMD_BUF_OFFSET);
    const uint32_t tag = id << 10;
    while (bytes != 0u) {
        const uint32_t len = (bytes < 16384u) ? bytes : 16384u;
        while (b[NOC_CMD_CTRL >> 2]) {
        }
        b[NOC_TARG_ADDR_LO >> 2] = src_addr;
        b[NOC_TARG_ADDR_HI >> 2] = src_coord;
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
}

// Fast single-chunk (bytes <= 16384) inline NoC read for hot inner loops only!
static inline void noc_read_1_on(uint32_t noc, uint32_t src_coord, uint32_t src_addr, uint32_t dst_l1, uint32_t bytes,
                                 uint32_t id) {
    const uint32_t base = noc + NOC_READ_BUF * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL)) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_addr);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, src_coord);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_l1);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    while (PHYS_RD32(base + NOC_CMD_CTRL)) {
    }
}

static inline void noc_read_async(uint32_t src_coord, uint32_t src_addr, uint32_t dst_l1, uint32_t bytes, uint32_t id) {
    noc_read_async_on(NOC0_BASE, src_coord, src_addr, dst_l1, bytes, id);
}

#if TT_BM_ENABLE_HOST_PULL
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
        b[NOC_TARG_ADDR_HI >> 2] = TT_BM_PCIE_COORD;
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
#endif

[[gnu::noinline, gnu::optimize("Os")]] inline void noc_read_sync(uint32_t src_coord, uint32_t src_addr, uint32_t dst_l1,
                                                                 uint32_t bytes) {
    if (bytes == 0u) {
        return;
    }
    noc_read_async(src_coord, src_addr, dst_l1, bytes, ID_SYNC);
    noc_wait_id(NOC0_BASE, ID_SYNC);
    FENCE();
}

[[gnu::noinline]] static void noc_write_async_on(uint32_t noc, uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1,
                                                 uint32_t bytes, uint32_t id) {
    auto *b = (volatile uint32_t *)(noc + NOC_WRITE_BUF * NOC_CMD_BUF_OFFSET);
    const uint32_t tag = id << 10;
    while (bytes != 0u) {
        const uint32_t len = (bytes < 16384u) ? bytes : 16384u;
        while (b[NOC_CMD_CTRL >> 2]) {
        }
        b[NOC_TARG_ADDR_LO >> 2] = src_l1;
        b[NOC_RET_ADDR_LO >> 2] = dst_addr;
        b[NOC_RET_ADDR_HI >> 2] = dst_coord;
        b[NOC_PACKET_TAG >> 2] = tag;
        b[NOC_AT_LEN_BE >> 2] = len;
        b[NOC_CMD_CTRL >> 2] = 1u;
        while (b[NOC_CMD_CTRL >> 2]) {
        }
        src_l1 += len;
        dst_addr += len;
        bytes -= len;
    }
}

// Fast single-chunk (bytes <= 16384) inline NoC write for hot inner loops only!
static inline void noc_write_1_on(uint32_t noc, uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1,
                                  uint32_t bytes, uint32_t id) {
    const uint32_t base = noc + NOC_WRITE_BUF * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL)) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr);
    PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    while (PHYS_RD32(base + NOC_CMD_CTRL)) {
    }
}

static inline void noc_write_async(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes,
                                   uint32_t id) {
    noc_write_async_on(NOC0_BASE, dst_coord, dst_addr, src_l1, bytes, id);
}

[[gnu::noinline, gnu::optimize("Os")]] inline void noc_write_sync(uint32_t dst_coord, uint32_t dst_addr,
                                                                  uint32_t src_l1, uint32_t bytes) {
    if (bytes == 0u) {
        return;
    }
    FENCE_L1();
    noc_write_async(dst_coord, dst_addr, src_l1, bytes, ID_SYNC);
    noc_wait_id(NOC0_BASE, ID_SYNC);
}

[[gnu::noinline]] static void post_sequenced_on(uint32_t noc, uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1,
                                                uint32_t bytes, uint32_t flag_addr, uint32_t seq) {
    FENCE_L1();
    auto *b = (volatile uint32_t *)(noc + NOC_WRITE_BUF * NOC_CMD_BUF_OFFSET);
    while (bytes != 0u) {
        const uint32_t len = (bytes < 16384u) ? bytes : 16384u;
        while (b[NOC_CMD_CTRL >> 2]) {
        }
        b[NOC_TARG_ADDR_LO >> 2] = src_l1;
        b[NOC_RET_ADDR_LO >> 2] = dst_addr;
        b[NOC_RET_ADDR_HI >> 2] = dst_coord;
        b[NOC_PACKET_TAG >> 2] = 0u;
        b[NOC_AT_LEN_BE >> 2] = len;
        b[NOC_CMD_CTRL >> 2] = 1u;
        while (b[NOC_CMD_CTRL >> 2]) {
        }
        src_l1 += len;
        dst_addr += len;
        bytes -= len;
    }
    noc_wait_wr_sent(noc, ID_SEQ);
    const uint32_t seq_src = TT_BM_L1_SEQ_SRC_ADDR + ((noc == NOC1_BASE) ? 16u : 0u);
    PHYS_WR32(seq_src, seq);
    FENCE_L1();
    while (b[NOC_CMD_CTRL >> 2]) {
    }
    b[NOC_TARG_ADDR_LO >> 2] = seq_src;
    b[NOC_RET_ADDR_LO >> 2] = flag_addr;
    b[NOC_RET_ADDR_HI >> 2] = dst_coord;
    b[NOC_PACKET_TAG >> 2] = ID_SEQ << 10;
    b[NOC_AT_LEN_BE >> 2] = 4u;
    b[NOC_CMD_CTRL >> 2] = 1u;
    while (b[NOC_CMD_CTRL >> 2]) {
    }
}

// Prime seq_src ONCE before a multi-target scatter loop with identical `seq` -> ZERO noc_wait_wr_sent(ID_SEQ) stalls!
static inline void post_seq_prime(uint32_t seq) {
    noc_wait_wr_sent(NOC0_BASE, ID_SEQ);
    if (g_cfg.is_silicon) {
        noc_wait_wr_sent(NOC1_BASE, ID_SEQ);
    }
    PHYS_WR32(TT_BM_L1_SEQ_SRC_ADDR, seq);
    PHYS_WR32(TT_BM_L1_SEQ_SRC_ADDR + 16u, seq);
    FENCE_L1();
}

static inline void post_sequenced_primed_on(uint32_t noc, uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1,
                                            uint32_t bytes, uint32_t flag_addr) {
    if (bytes > 0u) {
        noc_write_1_on(noc, dst_coord, dst_addr, src_l1, bytes, 0u);
    }
    const uint32_t seq_src = TT_BM_L1_SEQ_SRC_ADDR + ((noc == NOC1_BASE) ? 16u : 0u);
    noc_write_1_on(noc, dst_coord, flag_addr, seq_src, 4u, ID_SEQ);
}

static inline void post_sequenced(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes,
                                  uint32_t flag_addr, uint32_t seq) {
    post_sequenced_on(NOC0_BASE, dst_coord, dst_addr, src_l1, bytes, flag_addr, seq);
}

static inline void round_contribute(uint32_t src_l1, uint32_t dst_stage_addr, uint32_t bytes, uint32_t slot,
                                    uint32_t seq) {
    const uint32_t noc = (g_cfg.is_silicon && (slot & 1u)) ? NOC1_BASE : NOC0_BASE;
    post_sequenced_on(noc, g_cfg.root_noc0, dst_stage_addr, src_l1, bytes, TT_BM_L1_ROUND_SEQ_ADDR + slot * 16u, seq);
    bm_trace(15u, slot);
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

#if TT_BM_ENABLE_PULL_STRESS
// Opt-in B0 P2P+pull concurrency stress on helper 55 (non-GR32 owner, unused L1_TRACE when !g_trace_on):
// saturates PCIe Gen4 x4 downstream link with 4 x 16 KiB pulls while Root executes PCIe P2P rounds.
[[gnu::noinline, gnu::optimize("Os")]] static void bm_wait_round_pull_stress(uint32_t seq) {
    const auto &gd = *(const BmGlobalDesc *)(TT_BM_L1_LAYERS_ADDR + kBmGlobalOff);
    const uint64_t arena = (uint64_t(gd.host_arena_hi) << 32) | gd.host_arena_lo;
    if (arena == 0u) {
        while (seq_lt(PHYS_RD32(TT_BM_L1_ROUND_FLAG_ADDR), seq)) {
            FENCE();
        }
        FENCE();
        return;
    }
    auto *b = (volatile uint32_t *)(NOC0_BASE + NOC_READ_BUF * NOC_CMD_BUF_OFFSET);
    uint32_t off = g_stress_off;
    uint32_t used_mask = 0u;
    while (seq_lt(PHYS_RD32(TT_BM_L1_ROUND_FLAG_ADDR), seq)) {
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t id = 6u + s;
            if ((PHYS_RD32(NOC0_BASE + NOC_OUTSTANDING_ID_BASE + id * 4u) & 0xFFu) == 0u) {
                const uint64_t addr = arena + (off & 0x03FFC000u);
                off += 16384u;
                while (b[NOC_CMD_CTRL >> 2]) {
                }
                b[NOC_TARG_ADDR_LO >> 2] = uint32_t(addr);
                b[NOC_TARG_ADDR_MID >> 2] = uint32_t(addr >> 32);
                b[NOC_TARG_ADDR_HI >> 2] = TT_BM_PCIE_COORD;
                b[NOC_RET_ADDR_LO >> 2] = TT_BM_L1_TRACE_ADDR + s * 16384u;
                b[NOC_PACKET_TAG >> 2] = id << 10;
                b[NOC_AT_LEN_BE >> 2] = 16384u;
                b[NOC_CMD_CTRL >> 2] = 1u;
                while (b[NOC_CMD_CTRL >> 2]) {
                }
                used_mask |= (1u << s);
                if (!seq_lt(PHYS_RD32(TT_BM_L1_ROUND_FLAG_ADDR), seq)) {
                    break;
                }
            }
        }
        FENCE();
    }
    g_stress_off = off;
    for (uint32_t s = 0u; s < 4u; ++s) {
        if (used_mask & (1u << s)) {
            noc_wait_id(NOC0_BASE, 6u + s);
        }
    }
    b[NOC_TARG_ADDR_MID >> 2] = 0u;
    FENCE();
}
#endif

[[gnu::noinline, gnu::optimize("Os")]] static void wait_round(uint32_t seq) {
#if TT_BM_ENABLE_PULL_STRESS
    if (__builtin_expect(g_p2p_pull_stress, 0)) {
        bm_wait_round_pull_stress(seq);
        return;
    }
#endif
    while (seq_lt(PHYS_RD32(TT_BM_L1_ROUND_FLAG_ADDR), seq)) {
        FENCE();
    }
    FENCE();
    bm_trace(10u, seq);
}

static inline void round_collect(uint32_t contributors, uint32_t seq) {
    for (uint32_t i = 0u; i < contributors; ++i) {
        wait_exact(TT_BM_L1_ROUND_SEQ_ADDR + i * 16u, seq);
    }
    bm_trace(5u, seq);
}

} // namespace q38bm
