// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Dual-NoC, chip barrier, multicast, gather, and ERISC1 ring-AG helpers for `brisc_qwen38.cpp`.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "fw.h"
#include "qb2_eth.h"
#include "qwen38_fw.h"
#include "qwen38_math.h"

namespace q38fw {

constexpr uint32_t NOC1_BASE = 0xFFB30000u;
constexpr uint32_t NOC_COUNTER_CLEAR = 0x060u;
constexpr uint32_t NOC_OUTSTANDING_ID_BASE = 0x240u;
constexpr uint32_t NOC_AT_INCR_GET = 0x107Cu;

constexpr uint32_t NOC_READ_BUF = 0u;
constexpr uint32_t NOC_WRITE_BUF = 1u;
constexpr uint32_t NOC_ATOMIC_BUF = 2u;
constexpr uint32_t NOC_CAST_BUF = 3u;

// Transaction IDs: 0..2 triple-buffered DRAM reads, 3 general unicast, 4 cast/misc.
constexpr uint32_t ID_UNI = 3u;
constexpr uint32_t ID_CAST = 4u;

constexpr float kRmsEps = 1e-6f;
constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr float kInvSqrt256 = 0.0625f;
constexpr float kInvSqrt2560 = 0.01976423537605237f;

inline Qwen38Config g_cfg{};
inline uint32_t g_phase = 0u;
inline uint32_t g_bar_cnt = 0u;
inline uint32_t g_eth_seq = 0u;
inline uint32_t g_last_eth_bytes = 0u;
inline uint32_t g_cast_reserve = 0u;
inline bool g_bfp8_lofi = false;
inline bool g_ag_bf16 = false;
inline bool g_save_ckpt = false;
inline bool g_batched = false;
inline uint32_t g_batch_pos[TT_Q38_MAX_ROWS]{};
inline uint32_t g_batch_slot[TT_Q38_MAX_ROWS]{};
inline bool g_h_res_f32_valid = false;
inline float g_h_res_sum_sq = 0.0f;
inline uint32_t g_my_noc0 = 0u;
inline uint32_t g_my_noc1 = 0u;
// Fine-grained sub-stage cycle accumulators (worker 0 only, exported via trace_rms when TRACE_RMS is set):
// [0]=gr_read, [1]=gdn_mats, [2]=gdn_rec, [3]=gdn_outnorm, [4]=gdn_outproj,
// [5]=qsa_mats, [6]=qsa_prep, [7]=qsa_attn, [8]=qsa_red, [9]=qsa_gate_out,
// [10]=moe_router, [11]=moe_sh, [12]=moe_gu, [13]=moe_swiglu, [14]=moe_dn, [15]=moe_ar
inline uint32_t g_sub_cyc[16]{};

static inline uint32_t wall_clock() {
    return PHYS_RD32(0xFFB121F0u);
}

static inline void cfg(uint32_t reg, uint32_t value) {
    PHYS_WR32(TENSIX_CFG_BASE + reg * 4u, value);
}

static inline uint32_t noc_base(uint32_t noc_idx) {
    return noc_idx ? NOC1_BASE : NOC0_BASE;
}

static inline void noc_wait_cmd_all(uint32_t noc) {
    while (PHYS_RD32(noc + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) |
           PHYS_RD32(noc + 1u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) |
           PHYS_RD32(noc + 2u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) |
           PHYS_RD32(noc + 3u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
    }
}

static inline bool noc_id_idle(uint32_t noc, uint32_t id) {
    return (PHYS_RD32(noc + NOC_OUTSTANDING_ID_BASE + id * 4u) & 0xFFu) == 0u;
}

static inline void noc_wait_id(uint32_t noc, uint32_t id) {
    while (!noc_id_idle(noc, id)) {
    }
}

static inline void brisc_noc_init() {
    g_my_noc0 = PHYS_RD32(NOC0_BASE + NOC_ID_LOGICAL) & 0xFFFu;
    g_my_noc1 = PHYS_RD32(NOC1_BASE + NOC_ID_LOGICAL) & 0xFFFu;
    for (uint32_t ni = 0u; ni < 2u; ++ni) {
        const uint32_t noc = ni ? NOC1_BASE : NOC0_BASE;
        const uint32_t my_c = ni ? g_my_noc1 : g_my_noc0;
        const uint32_t rb = noc + NOC_READ_BUF * NOC_CMD_BUF_OFFSET;
        PHYS_WR32(rb + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(rb + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(rb + NOC_RET_ADDR_HI, my_c);
        const uint32_t wb = noc + NOC_WRITE_BUF * NOC_CMD_BUF_OFFSET;
        PHYS_WR32(wb + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(wb + NOC_TARG_ADDR_HI, my_c);
        PHYS_WR32(wb + NOC_RET_ADDR_MID, 0u);
        const uint32_t cb = noc + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET;
        PHYS_WR32(cb + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(cb + NOC_TARG_ADDR_HI, my_c);
        PHYS_WR32(cb + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(cb + NOC_PACKET_TAG, ID_CAST << 10);
        PHYS_WR32(cb + NOC_CTRL, 0x2u | 0x20u | 0x80u | (4u << 13) | g_cast_reserve);
    }
    // Pre-configure NOC0 atomic cmd_buf ONCE for sync_chip() -> 2 MMIO ops per barrier!
    const uint32_t ab = NOC0_BASE + NOC_ATOMIC_BUF * NOC_CMD_BUF_OFFSET;
    PHYS_WR32(ab + NOC_TARG_ADDR_LO, TT_Q38_L1_BARRIER_ADDR);
    PHYS_WR32(ab + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(ab + NOC_TARG_ADDR_HI, g_cfg.coord_noc);
    PHYS_WR32(ab + NOC_RET_ADDR_LO, TT_Q38_L1_ETH_TRIG_ADDR + 240u);
    PHYS_WR32(ab + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(ab + NOC_RET_ADDR_HI, g_my_noc0);
    PHYS_WR32(ab + NOC_PACKET_TAG, ID_CAST << 10);
    PHYS_WR32(ab + NOC_CTRL, 0x01u | 0x80u);
    PHYS_WR32(ab + NOC_AT_DATA, 1u);
    PHYS_WR32(ab + NOC_AT_LEN_BE, NOC_AT_INCR_GET | ((TT_Q38_L1_BARRIER_ADDR >> 2) & 3u));
}

static inline void noc_read_one_async(uint32_t noc, uint32_t src_coord, uint32_t src_addr, uint32_t dst_l1,
                                      uint32_t bytes, uint32_t id, uint32_t vc) {
    const uint32_t base = noc + NOC_READ_BUF * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL)) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_addr);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, src_coord);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_l1);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_CTRL, 0x10u | 0x80u | (vc << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    while (PHYS_RD32(base + NOC_CMD_CTRL)) {
    }
}

static inline void noc_read_chunked_async(uint32_t noc, uint32_t src_coord, uint32_t src_addr, uint32_t dst_l1,
                                          uint32_t bytes, uint32_t id, uint32_t vc) {
    for (uint32_t off = 0u; off < bytes; off += 16384u) {
        const uint32_t rem = bytes - off;
        noc_read_one_async(noc, src_coord, src_addr + off, dst_l1 + off, rem < 16384u ? rem : 16384u, id, vc);
    }
}

static inline void noc_read_sync(uint32_t noc, uint32_t src_coord, uint32_t src_addr, uint32_t dst_l1, uint32_t bytes) {
    if (bytes == 0u) {
        return;
    }
    noc_read_chunked_async(noc, src_coord, src_addr, dst_l1, bytes, ID_UNI, 0u);
    noc_wait_id(noc, ID_UNI);
    FENCE();
}

static inline void noc_write_one_async(uint32_t noc, uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1,
                                       uint32_t bytes, uint32_t id, bool nonposted, uint32_t vc) {
    const uint32_t base = noc + NOC_WRITE_BUF * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL)) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr);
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

static inline void noc_write_sync(uint32_t noc, uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1,
                                  uint32_t bytes) {
    if (bytes == 0u) {
        return;
    }
    FENCE();
    for (uint32_t off = 0u; off < bytes; off += 16384u) {
        const uint32_t rem = bytes - off;
        noc_write_one_async(noc, dst_coord, dst_addr + off, src_l1 + off, rem < 16384u ? rem : 16384u, ID_UNI, true,
                            0u);
    }
    noc_wait_id(noc, ID_UNI);
}

static inline void noc_barrier_inc() {
    // Drain any prior non-posted writes on NOC0 ID_UNI (guarantees receiver L1 commit before atomic!).
    noc_wait_id(NOC0_BASE, ID_UNI);
    const uint32_t base = NOC0_BASE + NOC_ATOMIC_BUF * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL)) {
    }
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    while (PHYS_RD32(base + NOC_CMD_CTRL)) {
    }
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

static inline void mcast_all_workers_src_dst(uint32_t src_l1, uint32_t dst_l1, uint32_t bytes) {
    if (bytes == 0u || g_cfg.num_workers <= 1u) {
        return;
    }
    FENCE();
    if (g_cfg.is_silicon && g_cfg.mcast_count[0] > 1u && g_cfg.mcast_count[1] > 1u) {
        const uint32_t rect0 = g_cfg.mcast_rect[0];
        const uint32_t r1 = g_cfg.mcast_rect[1];
        const uint32_t rect1 = ((r1 & 0xFFFu) << 12) | ((r1 >> 12) & 0xFFFu);
        for (uint32_t off = 0u; off < bytes; off += 16384u) {
            const uint32_t rem = bytes - off;
            const uint32_t len = rem < 16384u ? rem : 16384u;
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
            if (dst != g_cfg.my_noc) {
                noc_write_sync(NOC0_BASE, dst, dst_l1, src_l1, bytes);
            }
            continue;
        }
        for (uint32_t off = 0u; off < bytes; off += 16384u) {
            const uint32_t rem = bytes - off;
            noc_mcast_chunk(NOC0_BASE, g_cfg.mcast_rect[r], src_l1 + off, dst_l1 + off, rem < 16384u ? rem : 16384u);
        }
    }
}

static inline void mcast_all_workers(uint32_t l1_addr, uint32_t bytes) {
    mcast_all_workers_src_dst(l1_addr, l1_addr, bytes);
}

static inline void mcast_phase_release() {
    // Source from alternating 16B-aligned slots (0x16FC50 / 0x16FC60, matching 0 mod 16 of PHASE_ADDR 0x16FC40!)
    // so back-to-back syncs can never overwrite an in-flight posted phase mcast!
    const uint32_t ring_src = TT_Q38_L1_PHASE_ADDR + 16u + (g_phase & 1u) * 16u;
    PHYS_WR32(ring_src, g_phase);
    PHYS_WR32(TT_Q38_L1_PHASE_ADDR, g_phase);
    mcast_all_workers_src_dst(ring_src, TT_Q38_L1_PHASE_ADDR, 4u);
}

static inline bool seq_lt(uint32_t a, uint32_t b) {
    return int32_t(a - b) < 0;
}

static inline void sync_chip() {
    ++g_phase;
    ++g_bar_cnt;
    if (g_cfg.num_workers <= 1u) {
        PHYS_WR32(TT_Q38_L1_PHASE_ADDR, g_phase);
        FENCE();
        return;
    }
    if (g_cfg.worker_idx == 0u) {
        const uint32_t target = g_bar_cnt * (g_cfg.num_workers - 1u);
        while (seq_lt(PHYS_RD32(TT_Q38_L1_BARRIER_ADDR), target)) {
            FENCE();
        }
        mcast_phase_release();
    } else {
        FENCE();
        noc_barrier_inc();
        while (seq_lt(PHYS_RD32(TT_Q38_L1_PHASE_ADDR), g_phase)) {
            FENCE();
        }
    }
    FENCE();
}

static inline void sync_chip_mcast(uint32_t l1_addr, uint32_t bytes) {
    ++g_phase;
    ++g_bar_cnt;
    if (g_cfg.num_workers <= 1u) {
        PHYS_WR32(TT_Q38_L1_PHASE_ADDR, g_phase);
        FENCE();
        return;
    }
    if (g_cfg.worker_idx == 0u) {
        const uint32_t target = g_bar_cnt * (g_cfg.num_workers - 1u);
        while (seq_lt(PHYS_RD32(TT_Q38_L1_BARRIER_ADDR), target)) {
            FENCE();
        }
        if (bytes > 0u) {
            mcast_all_workers(l1_addr, bytes);
        }
        mcast_phase_release();
    } else {
        FENCE();
        noc_barrier_inc();
        while (seq_lt(PHYS_RD32(TT_Q38_L1_PHASE_ADDR), g_phase)) {
            FENCE();
        }
    }
    FENCE();
}

static inline void sync_chip_release_mcast(uint32_t l1_addr, uint32_t bytes) {
    // Worker 0 already knows all peers are synced; mcast payload + ring-buffered PHASE_ADDR on VC 4!
    ++g_phase;
    if (g_cfg.num_workers <= 1u) {
        PHYS_WR32(TT_Q38_L1_PHASE_ADDR, g_phase);
        FENCE();
        return;
    }
    if (g_cfg.worker_idx == 0u) {
        if (bytes > 0u) {
            mcast_all_workers(l1_addr, bytes);
        }
        mcast_phase_release();
    } else {
        while (seq_lt(PHYS_RD32(TT_Q38_L1_PHASE_ADDR), g_phase)) {
            FENCE();
        }
    }
    FENCE();
}

static inline void noc_write_posted_coord(uint32_t dst_addr, uint32_t src_l1, uint32_t bytes) {
    // Non-posted pipelined write on NOC0 ID_UNI (drained once inside sync_chip() before noc_barrier_inc() to guarantee
    // receiver L1 commit on Blackhole without per-packet round-trip stalls!).
    FENCE();
    noc_write_one_async(NOC0_BASE, g_cfg.coord_noc, dst_addr, src_l1, bytes, ID_UNI, true, 0u);
}

static inline uint32_t gather_noc() {
    return (g_cfg.is_silicon && (g_cfg.worker_idx & 1u)) ? NOC1_BASE : NOC0_BASE;
}

static inline void ring_all_gather(uint32_t total_bytes) {
    if (g_cfg.num_chips <= 1u || g_cfg.worker_idx != 0u) {
        return;
    }
    ++g_eth_seq;
    if (g_eth_seq == 0u || g_eth_seq == TT_ETH_STOP) {
        g_eth_seq = 1u;
    }
    if (total_bytes == g_last_eth_bytes) {
        PHYS_WR32(TT_Q38_L1_ETH_TRIG_ADDR, g_eth_seq);
        FENCE();
        for (uint32_t lane = 0u; lane < TT_QB2_ETH_LANES; ++lane) {
            noc_write_one_async(NOC0_BASE, g_cfg.eth_coords[lane], TT_ETH_TRIGGER_ADDR, TT_Q38_L1_ETH_TRIG_ADDR, 4u,
                                ID_UNI, false, 0u);
        }
    } else {
        auto *trig = (volatile TtQb2EthTrigger *)TT_Q38_L1_ETH_TRIG_ADDR;
        trig->seq = g_eth_seq;
        trig->q_bytes = total_bytes / 4u;
        trig->src_coord = g_cfg.coord_noc;
        trig->src_addr = TT_Q38_L1_AG_BUF_ADDR + g_cfg.chip_idx * total_bytes;
        trig->dst_coord = g_cfg.coord_noc;
        trig->dst_base = TT_Q38_L1_AG_BUF_ADDR;
        trig->dst_stride = total_bytes;
        trig->flags = 0u;
        FENCE();
        // Non-posted 28B descriptor write + ack drain before seq write (prevents BH 4-stream reordering!).
        for (uint32_t lane = 0u; lane < TT_QB2_ETH_LANES; ++lane) {
            noc_write_one_async(NOC0_BASE, g_cfg.eth_coords[lane], TT_ETH_TRIGGER_ADDR + 4u,
                                TT_Q38_L1_ETH_TRIG_ADDR + 4u, 28u, ID_UNI, true, 0u);
        }
        noc_wait_id(NOC0_BASE, ID_UNI);
        for (uint32_t lane = 0u; lane < TT_QB2_ETH_LANES; ++lane) {
            noc_write_one_async(NOC0_BASE, g_cfg.eth_coords[lane], TT_ETH_TRIGGER_ADDR, TT_Q38_L1_ETH_TRIG_ADDR, 4u,
                                ID_UNI, false, 0u);
        }
        g_last_eth_bytes = total_bytes;
    }
    for (uint32_t lane = 0u; lane < TT_QB2_ETH_LANES; ++lane) {
        while (PHYS_RD32(TT_Q38_L1_ETH_DONE_ADDR + lane * 16u) != g_eth_seq) {
            FENCE();
        }
    }
    FENCE();
}

static inline void gather_tiled_to_coord(uint32_t total_strips, uint32_t src_l1, uint32_t dst_l1, uint32_t elem_bytes,
                                         bool also_mcast = false) {
    uint32_t s0 = 0u;
    uint32_t s1 = 0u;
    q38_strip_range(total_strips, g_cfg.worker_idx, g_cfg.num_workers, s0, s1);
    const uint32_t count = s1 - s0;
    if (count > 0u) {
        const uint32_t bytes = count * elem_bytes;
        const uint32_t dst = dst_l1 + s0 * elem_bytes;
        if (g_cfg.worker_idx == 0u) {
            if (src_l1 != dst) {
                auto *d = (uint32_t *)dst;
                const auto *s = (const uint32_t *)src_l1;
                for (uint32_t i = 0u; i < bytes / 4u; ++i) {
                    d[i] = s[i];
                }
            }
        } else if (bytes <= 256u) {
            noc_write_posted_coord(dst, src_l1, bytes);
        } else {
            noc_write_sync(gather_noc(), g_cfg.coord_noc, dst, src_l1, bytes);
        }
    }
    if (also_mcast) {
        sync_chip_mcast(dst_l1, total_strips * elem_bytes);
    } else {
        sync_chip();
    }
}

} // namespace q38fw
