// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Blackhole-hardened NoC0/NoC1, chip-wide barrier, and ERISC1 8-ch striped DRAM RS/AG
// primitives for Track 3 `brisc_qwen38_prefill.cpp`.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "qwen38_math.h"
#include "qwen38_pf_fw.h"

namespace q38pf {

constexpr uint32_t NOC1_BASE = 0xFFB30000u;
constexpr uint32_t NOC_OUTSTANDING_ID_BASE = 0x240u;
constexpr uint32_t NOC_WR_SENT_BASE = 0x280u;
constexpr uint32_t NOC_READ_BUF = 0u;
constexpr uint32_t NOC_WRITE_BUF = 1u;
constexpr uint32_t NOC_AT_BUF = 2u;
constexpr uint32_t NOC_CAST_BUF = 3u;

// Disjoint NoC transaction IDs (0..15):
constexpr uint32_t ID_A_READ_BASE = 0u; // 0..3
constexpr uint32_t ID_W_READ_BASE = 4u; // 4..7
constexpr uint32_t ID_CAST = 8u;
constexpr uint32_t ID_FREE = 9u;
constexpr uint32_t ID_OUT_WR = 10u;
constexpr uint32_t ID_UNI = 11u;
constexpr uint32_t ID_SYNC = 12u;
constexpr uint32_t ID_ETH = 13u;
constexpr uint32_t ID_AUX0 = 14u;
constexpr uint32_t ID_AUX1 = 15u;

inline PfConfig g_cfg{};
inline uint32_t g_my_noc0 = 0u;
inline uint32_t g_my_noc1 = 0u;
inline uint32_t g_phase = 0u;
inline uint32_t g_eth_seq = 0u;
inline bool g_trisc_running = false;

struct PfPackCfg {
    bool active = false;
    uint32_t n_segs = 1u;
    uint32_t seg_len = 0u;
    uint32_t uslot[4]{};
    uint32_t next_tok[4]{};
};
inline PfPackCfg g_pack{};

static inline uint32_t wall_clock_lo() {
    return PHYS_RD32(0xFFB121F0u);
}

static inline void cfg(uint32_t reg, uint32_t value) {
    PHYS_WR32(TENSIX_CFG_BASE + reg * 4u, value);
}

static inline void set_base_cfg(L1Base base, uint32_t l1_addr) {
    cfg(uint32_t(base), l1_addr / 16u - 1u);
}

static inline void wait_tensix(uint32_t mask) {
    volatile uint32_t *done = (volatile uint32_t *)(TENSIX_REGFILE_BASE + 63u * sizeof(uint32_t));
    *done = 0u;
    while (*done) {
    }
    if ((mask & WAIT_PACK) != 0u) {
        tensix_instruction(TT_OP_STALLWAIT(STALL_THCON, WAIT_SFPU | WAIT_FPU | WAIT_PACK));
        TTI_NOP; TTI_NOP; TTI_NOP;
    }
    tensix_instruction(TT_OP_STALLWAIT(STALL_THCON, mask));
    tensix_instruction(TT_OP_SETDMAREG(0u, 1u, 0u, 126u));
    while (!*done) {
    }
}

static inline void noc_wait_cmd(uint32_t noc) {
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
    FENCE();
}

static inline void noc_wait_wr_sent(uint32_t noc, uint32_t id) {
    while ((PHYS_RD32(noc + NOC_WR_SENT_BASE + id * 4u) & 0xFFu) != 0u) {
    }
}

// Non-blocking DRAM/L1 read on NoC 0 (never bulk DRAM reads on NoC 1 while NoC 1 carries DRAM writes!).
static inline void noc_read_async(uint32_t coord, uint32_t src_addr, uint32_t dst_l1, uint32_t bytes, uint32_t id,
                                  uint32_t vc = 0u) {
    const uint32_t base = NOC0_BASE + NOC_READ_BUF * NOC_CMD_BUF_OFFSET;
    noc_wait_cmd(NOC0_BASE);
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_addr);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, coord);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_l1);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, g_my_noc0);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_CTRL, 0x10u | 0x80u | (vc << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    while (PHYS_RD32(base + NOC_CMD_CTRL)) {
    }
}

static inline void noc_read_chunked(uint32_t coord, uint32_t src_addr, uint32_t dst_l1, uint32_t bytes, uint32_t id,
                                    uint32_t vc = 0u) {
    uint32_t infl = 0u;
    for (uint32_t off = 0u; off < bytes; off += 16384u) {
        if (infl == 8u) {
            noc_wait_id(NOC0_BASE, id);
            infl = 0u;
        }
        const uint32_t rem = bytes - off;
        noc_read_async(coord, src_addr + off, dst_l1 + off, rem < 16384u ? rem : 16384u, id, vc);
        ++infl;
    }
}

static inline void noc_read_sync(uint32_t coord, uint32_t src_addr, uint32_t dst_l1, uint32_t bytes) {
    noc_read_chunked(coord, src_addr, dst_l1, bytes, ID_SYNC, 0u);
    noc_wait_id(NOC0_BASE, ID_SYNC);
}

// 64-bit PCIe NoC read from pinned host-RAM expert arena (Q-L B2): handles 4 GiB IOVA crossings and restores MID=0.
[[gnu::noinline, gnu::optimize("Os")]] static void noc_read_pcie_async(uint64_t src_addr, uint32_t dst_l1,
                                                                       uint32_t bytes, uint32_t id, uint32_t vc = 0u) {
    if (bytes == 0u || src_addr == 0ull) {
        return;
    }
    auto *b = (volatile uint32_t *)(NOC0_BASE + NOC_READ_BUF * NOC_CMD_BUF_OFFSET);
    const uint32_t tag = id << 10;
    const uint32_t ctrl = 0x10u | 0x80u | (vc << 13);
    uint32_t infl = 0u;
    while (bytes != 0u) {
        if (infl == 8u) {
            noc_wait_id(NOC0_BASE, id);
            infl = 0u;
        }
        const uint32_t len = (bytes < 16384u) ? bytes : 16384u;
        noc_wait_cmd(NOC0_BASE);
        b[NOC_TARG_ADDR_LO >> 2] = uint32_t(src_addr);
        b[NOC_TARG_ADDR_MID >> 2] = uint32_t(src_addr >> 32);
        b[NOC_TARG_ADDR_HI >> 2] = TT_PF_PCIE_COORD;
        b[NOC_RET_ADDR_LO >> 2] = dst_l1;
        b[NOC_RET_ADDR_MID >> 2] = 0u;
        b[NOC_RET_ADDR_HI >> 2] = g_my_noc0;
        b[NOC_PACKET_TAG >> 2] = tag;
        b[NOC_CTRL >> 2] = ctrl;
        b[NOC_AT_LEN_BE >> 2] = len;
        b[NOC_CMD_CTRL >> 2] = 1u;
        while (b[NOC_CMD_CTRL >> 2]) {
        }
        src_addr += len;
        dst_l1 += len;
        bytes -= len;
        ++infl;
    }
    b[NOC_TARG_ADDR_MID >> 2] = 0u;
}

static inline void noc_write_async_on(uint32_t noc, uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1,
                                      uint32_t bytes, uint32_t id, bool nonposted = true, uint32_t vc = 0u) {
    const uint32_t base = noc + NOC_WRITE_BUF * NOC_CMD_BUF_OFFSET;
    const uint32_t me = (noc == NOC1_BASE) ? g_my_noc1 : g_my_noc0;
    noc_wait_cmd(noc);
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, me);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_CTRL, 0x2u | (nonposted ? 0x10u : 0u) | 0x80u | (vc << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    while (PHYS_RD32(base + NOC_CMD_CTRL)) {
    }
}

static inline void noc_write_chunked_on(uint32_t noc, uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1,
                                        uint32_t bytes, uint32_t id, uint32_t vc = 0u) {
    uint32_t infl = 0u;
    for (uint32_t off = 0u; off < bytes; off += 16384u) {
        if (infl == 8u) {
            noc_wait_id(noc, id);
            infl = 0u;
        }
        const uint32_t rem = bytes - off;
        noc_write_async_on(noc, dst_coord, dst_addr + off, src_l1 + off, rem < 16384u ? rem : 16384u, id, true, vc);
        ++infl;
    }
}

static inline void noc_write_sync(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes) {
    FENCE_L1();
    noc_write_chunked_on(NOC0_BASE, dst_coord, dst_addr, src_l1, bytes, ID_SYNC, 0u);
    noc_wait_id(NOC0_BASE, ID_SYNC);
}

static inline void noc_mcast_setup(uint32_t noc, uint32_t cast_reserve) {
    const uint32_t base = noc + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET;
    const uint32_t me = (noc == NOC1_BASE) ? g_my_noc1 : g_my_noc0;
    noc_wait_cmd(noc);
    PHYS_WR32(base + NOC_CTRL, 0x2u | 0x20u | 0x80u | (4u << 13) | cast_reserve);
    PHYS_WR32(base + NOC_PACKET_TAG, ID_CAST << 10);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, me);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
}

static inline void noc_mcast_send(uint32_t noc, uint32_t rect, uint32_t src_l1, uint32_t dst_l1, uint32_t bytes) {
    const uint32_t base = noc + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET;
    noc_wait_cmd(noc);
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_l1);
    PHYS_WR32(base + NOC_RET_ADDR_HI, rect);
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    while (PHYS_RD32(base + NOC_CMD_CTRL)) {
    }
}

static inline void mcast_all_async(uint32_t src_l1, uint32_t dst_l1, uint32_t bytes) {
    FENCE_L1();
    noc_mcast_setup(NOC0_BASE, g_cfg.cast_reserve);
    for (uint32_t r = 0u; r < 2u; ++r) {
        if (!g_cfg.mcast_rect[r]) {
            continue;
        }
        for (uint32_t off = 0u; off < bytes; off += 16384u) {
            const uint32_t rem = bytes - off;
            noc_mcast_send(NOC0_BASE, g_cfg.mcast_rect[r], src_l1 + off, dst_l1 + off, rem < 16384u ? rem : 16384u);
        }
    }
}

static inline void mcast_all(uint32_t src_l1, uint32_t dst_l1, uint32_t bytes) {
    mcast_all_async(src_l1, dst_l1, bytes);
    noc_wait_wr_sent(NOC0_BASE, ID_CAST);
}

static inline void noc_atomic_inc(uint32_t dst_coord, uint32_t dst_addr) {
    const uint32_t base = NOC0_BASE + NOC_AT_BUF * NOC_CMD_BUF_OFFSET;
    noc_wait_cmd(NOC0_BASE);
    PHYS_WR32(base + NOC_TARG_ADDR_LO, dst_addr);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, dst_coord);
    PHYS_WR32(base + NOC_RET_ADDR_LO, TT_PF_L1_ETH_TRIG_ADDR + 240u);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, g_my_noc0);
    PHYS_WR32(base + NOC_PACKET_TAG, ID_CAST << 10);
    PHYS_WR32(base + NOC_CTRL, 0x1u | 0x80u); // posted atomic
    PHYS_WR32(base + NOC_AT_DATA, 1u);
    PHYS_WR32(base + NOC_AT_LEN_BE, 0x107Cu | ((dst_addr >> 2) & 3u));
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    while (PHYS_RD32(base + NOC_CMD_CTRL)) {
    }
}

static inline void pf_sync_chip() {
    noc_wait_id(NOC0_BASE, ID_UNI);
    noc_wait_id(NOC0_BASE, ID_SYNC);
    noc_wait_id(NOC0_BASE, ID_OUT_WR);
    noc_wait_id(NOC1_BASE, ID_OUT_WR);
    noc_wait_id(NOC1_BASE, ID_UNI);
    const uint32_t target = ++g_phase;
    if (g_cfg.is_root) {
        const uint32_t need = target * (g_cfg.num_cores - 1u);
        while (PHYS_RD32(TT_PF_L1_BARRIER_ADDR) != need) {
            FENCE();
        }
        const uint32_t slot_addr = TT_PF_L1_PHASE_ADDR + 16u + (target & 3u) * 16u;
        PHYS_WR32(slot_addr, target);
        PHYS_WR32(TT_PF_L1_PHASE_ADDR, target);
        mcast_all(slot_addr, TT_PF_L1_PHASE_ADDR, 16u);
    } else {
        noc_atomic_inc(g_cfg.root_noc0, TT_PF_L1_BARRIER_ADDR);
        while (PHYS_RD32(TT_PF_L1_PHASE_ADDR) != target) {
            FENCE();
        }
    }
    FENCE();
}

// Trigger 4-chip ERISC1 8-channel striped DRAM collective on Root (pcie_root_coord), returning ERISC1 seq.
// `is_rs=true`: TT_ETH_FLAG_RS_STRIPED8 (q_bytes = ch_shard); `is_rs=false`: TT_ETH_FLAG_STRIPED8 (q_bytes = 2*ch_shard).
static inline uint32_t pf_eth_dram8_start(uint32_t src_addr, uint32_t dst_base, uint32_t ch_shard, bool is_rs) {
    if (g_cfg.num_chips <= 1u || !g_cfg.is_root) {
        return 0u;
    }
    ++g_eth_seq;
    if (g_eth_seq == 0u || g_eth_seq == TT_ETH_STOP) {
        g_eth_seq = 1u;
    }
    auto *t = (TtQb2EthTrigger *)TT_PF_L1_ETH_TRIG_ADDR;
    t->seq = g_eth_seq;
    t->q_bytes = is_rs ? ch_shard : (2u * ch_shard);
    t->src_coord = 0u;
    t->src_addr = src_addr;
    t->dst_coord = 0u;
    t->dst_base = dst_base;
    t->dst_stride = ch_shard;
    t->flags = (is_rs ? TT_ETH_FLAG_RS_STRIPED8 : TT_ETH_FLAG_STRIPED8) | 1u;
    FENCE_L1();
    for (uint32_t l = 0u; l < TT_QB2_ETH_LANES; ++l) {
        noc_write_async_on(NOC0_BASE, g_cfg.eth_coords[l], TT_ETH_TRIGGER_ADDR + 4u, TT_PF_L1_ETH_TRIG_ADDR + 4u,
                           sizeof(TtQb2EthTrigger) - 4u, ID_ETH, true, 0u);
    }
    noc_wait_id(NOC0_BASE, ID_ETH);
    for (uint32_t l = 0u; l < TT_QB2_ETH_LANES; ++l) {
        noc_write_async_on(NOC0_BASE, g_cfg.eth_coords[l], TT_ETH_TRIGGER_ADDR, TT_PF_L1_ETH_TRIG_ADDR, 4u, ID_ETH,
                           true, 0u);
    }
    noc_wait_id(NOC0_BASE, ID_ETH);
    return g_eth_seq;
}

static inline void pf_eth_dram8_wait(uint32_t seq) {
    if (g_cfg.num_chips <= 1u || !g_cfg.is_root || seq == 0u) {
        return;
    }
    for (uint32_t l = 0u; l < TT_QB2_ETH_LANES; ++l) {
        while (PHYS_RD32(TT_PF_L1_ETH_DONE_ADDR + l * 16u) != seq) {
            FENCE();
        }
    }
    FENCE();
}

static inline void pf_eth_dram8_sync(uint32_t src_addr, uint32_t dst_base, uint32_t ch_shard, bool is_rs) {
    pf_sync_chip();
    if (g_cfg.num_chips > 1u && g_cfg.is_root) {
        const uint32_t s = pf_eth_dram8_start(src_addr, dst_base, ch_shard, is_rs);
        pf_eth_dram8_wait(s);
    }
    pf_sync_chip();
}

} // namespace q38pf
