// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Dual-NoC multicast release and single-barrier ERISC1 2-VC ring collectives for `brisc_qwen38_batch_mtp.cpp`.
#pragma once

#include "qwen38_bm_noc.h"

namespace q38bm {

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

// Dual-NoC hardware multicast covering ALL cores on the chip.
// When `src_l1 == dst_l1`, skips self-include on Root to save Root L1 write port bandwidth!
[[gnu::noinline, gnu::optimize("Os")]] inline void mcast_all_src_dst(uint32_t src_l1, uint32_t dst_l1, uint32_t bytes) {
    if (bytes == 0u) {
        return;
    }
    FENCE_L1();
    const bool same = (src_l1 == dst_l1);
    if (g_cfg.num_cores <= 1u) {
        if (!same) {
            auto *d = (uint32_t *)dst_l1;
            const auto *s = (const uint32_t *)src_l1;
            for (uint32_t i = 0u; i < bytes / 4u; ++i) {
                d[i] = s[i];
            }
        }
        return;
    }
    if (g_cfg.is_silicon && g_cfg.mcast_count[0] > 1u && g_cfg.mcast_count[1] > 1u) {
        const uint32_t cb0 = NOC0_BASE + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET;
        const uint32_t cb1 = NOC1_BASE + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET;
        while (PHYS_RD32(cb0 + NOC_CMD_CTRL) | PHYS_RD32(cb1 + NOC_CMD_CTRL)) {
        }
        PHYS_WR32(cb0 + NOC_CTRL, same ? g_mcast_ctrl_noself[0] : g_mcast_ctrl[0]);
        PHYS_WR32(cb1 + NOC_CTRL, same ? g_mcast_ctrl_noself[1] : g_mcast_ctrl[1]);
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
                if (!same) {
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
        PHYS_WR32(cb + NOC_CTRL, same ? g_mcast_ctrl_noself[r] : g_mcast_ctrl[r]);
        for (uint32_t off = 0u; off < bytes; off += 16384u) {
            const uint32_t rem = bytes - off;
            noc_mcast_chunk(NOC0_BASE, g_cfg.mcast_rect[r], src_l1 + off, dst_l1 + off, (rem < 16384u) ? rem : 16384u);
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] inline void mcast_all_begin(bool same) {
    FENCE_L1();
    if (g_cfg.is_silicon && g_cfg.mcast_count[0] > 1u && g_cfg.mcast_count[1] > 1u) {
        const uint32_t cb0 = NOC0_BASE + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET;
        const uint32_t cb1 = NOC1_BASE + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET;
        while (PHYS_RD32(cb0 + NOC_CMD_CTRL) | PHYS_RD32(cb1 + NOC_CMD_CTRL)) {
        }
        PHYS_WR32(cb0 + NOC_CTRL, same ? g_mcast_ctrl_noself[0] : g_mcast_ctrl[0]);
        PHYS_WR32(cb1 + NOC_CTRL, same ? g_mcast_ctrl_noself[1] : g_mcast_ctrl[1]);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] inline void mcast_all_piece(uint32_t src_l1, uint32_t dst_l1, uint32_t bytes) {
    if (bytes == 0u)
        return;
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
    mcast_all_src_dst(src_l1, dst_l1, bytes);
}

static inline void round_release(uint32_t seq) {
    // Obey Track 1 audit M1: wait for NIU command-buffer acceptance BEFORE noc_wait_wr_sent!
    while (PHYS_RD32(NOC0_BASE + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
    }
    noc_wait_wr_sent(NOC0_BASE, ID_CAST);
    if (g_cfg.is_silicon) {
        while (PHYS_RD32(NOC1_BASE + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
        }
        noc_wait_wr_sent(NOC1_BASE, ID_CAST);
    }
    const uint32_t ring_src = TT_BM_L1_ROUND_FLAG_ADDR + 16u + (seq & 1u) * 16u;
    PHYS_WR32(ring_src, seq);
    mcast_all_src_dst(ring_src, TT_BM_L1_ROUND_FLAG_ADDR, 4u);
    bm_trace(8u, seq);
}

#if TT_BM_ENABLE_CPU_LANE
// Q-L B3: put `val` at `src` and multicast it to `dst` on every core once the earlier multicasts have left (the ordering
// round_release uses), so a core that sees `val` sees the data multicast before it.
[[gnu::noinline, gnu::optimize("Os")]] static void round_release_word(uint32_t src, uint32_t dst, uint32_t val) {
    while (PHYS_RD32(NOC0_BASE + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
    }
    noc_wait_wr_sent(NOC0_BASE, ID_CAST);
    if (g_cfg.is_silicon) {
        while (PHYS_RD32(NOC1_BASE + NOC_CAST_BUF * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
        }
        noc_wait_wr_sent(NOC1_BASE, ID_CAST);
    }
    PHYS_WR32(src, val);
    mcast_all_src_dst(src, dst, 4u);
}
#endif

// True when hybrid PCIe P2P fast path is active on 4-chip gr64 silicon for `stride_bytes <= TT_BM_P2P_MAX_STRIDE`.
inline bool bm_p2p_use(uint32_t stride_bytes) {
    if (g_cfg.num_chips <= 1u || !g_cfg.is_silicon || g_cfg.num_leads < 8u || g_cfg.num_helpers < 112u)
        return false;
    if (stride_bytes == 0u || stride_bytes > TT_BM_P2P_MAX_STRIDE)
        return false;
    const uint32_t other = (g_cfg.chip_idx == 0u) ? 1u : 0u;
    return (g_cfg.peer_bar_lo[other] | g_cfg.peer_bar_hi[other]) != 0u;
}

// Lean PCIe P2P 4-chip all-gather on Root (Lead 0):
// - Writes own slice `buf_base + self * stride_bytes` + 4 B seq word to all 3 peers' 2-parity RX bank
// - When `do_mcast == true`: overlaps self-mcast with PCIe flight AND multicasts each peer in arrival order
//   (also writes Root's own `buf_base + c * stride_bytes` via mcast self-include -> ZERO BRISC/DMA copy!)
// - When `do_mcast == false`: self-DMAs each arrived peer into `buf_base + c * stride_bytes`!
[[gnu::noinline, gnu::optimize("Os")]] inline void bm_p2p_ag_root(uint32_t buf_base, uint32_t stride_bytes,
                                                                  bool do_mcast) {
#if TT_BM_ENABLE_HOST_PULL
    const uint32_t tp0 = wall_clock_lo();
#endif
    const uint32_t chips = g_cfg.num_chips;
    const uint32_t self = g_cfg.chip_idx;
    if (++g_pcie_round == 0u)
        g_pcie_round = 1u;
    const uint32_t seq = g_pcie_round;
    const uint32_t parity = seq & 1u;
    const uint32_t rx_bank = TT_BM_L1_P2P_RX_ADDR + parity * TT_BM_P2P_BANK_BYTES;
    const uint32_t seq_src = TT_BM_L1_ETH_TRIG_ADDR + 64u + parity * 16u;
    const uint32_t src_self = buf_base + self * stride_bytes;
    PHYS_WR32(seq_src, seq);
    FENCE_L1();

    const uint32_t wb = NOC0_BASE + NOC_WRITE_BUF * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(wb + NOC_CMD_CTRL)) {
    }
    PHYS_WR32(wb + NOC_PACKET_TAG, ID_PCIE << 10);
    PHYS_WR32(wb + NOC_RET_ADDR_HI, TT_BM_PCIE_COORD);
    auto send_p2p_peers = [&](uint32_t src_l1, uint32_t dst_off, uint32_t len) {
        while (PHYS_RD32(wb + NOC_CMD_CTRL)) {
        }
        PHYS_WR32(wb + NOC_TARG_ADDR_LO, src_l1);
        PHYS_WR32(wb + NOC_AT_LEN_BE, len);
        for (uint32_t c = 0u; c < chips; ++c) {
            if (c == self)
                continue;
            const uint32_t slot_self = (self < c) ? self : (self - 1u);
            const uint64_t peer = ((uint64_t(g_cfg.peer_bar_hi[c]) << 32) | g_cfg.peer_bar_lo[c]) + rx_bank +
                                  slot_self * TT_BM_P2P_SLOT_BYTES + dst_off;
            while (PHYS_RD32(wb + NOC_CMD_CTRL)) {
            }
            PHYS_WR32(wb + NOC_RET_ADDR_MID, uint32_t(peer >> 32));
            PHYS_WR32(wb + NOC_RET_ADDR_LO, uint32_t(peer));
            PHYS_WR32(wb + NOC_CMD_CTRL, 1u);
        }
    };
    for (uint32_t at = 0u; at < stride_bytes; at += 16384u) {
        const uint32_t rem = stride_bytes - at;
        send_p2p_peers(src_self + at, at, (rem < 16384u) ? rem : 16384u);
    }
    send_p2p_peers(seq_src, stride_bytes, 4u);
    while (PHYS_RD32(wb + NOC_CMD_CTRL)) {
    }
    PHYS_WR32(wb + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(wb + NOC_PACKET_TAG, 0u);
    bm_trace(7u, seq);

    if (do_mcast) {
        mcast_all_src_dst(src_self, src_self, stride_bytes);
    }
    uint32_t pending = ((1u << chips) - 1u) & ~(1u << self);
    while (pending) {
        for (uint32_t c = 0u; c < chips; ++c) {
            if (!(pending & (1u << c)))
                continue;
            const uint32_t slot_c = (c < self) ? c : (c - 1u);
            const uint32_t rx_src = rx_bank + slot_c * TT_BM_P2P_SLOT_BYTES;
            if (PHYS_RD32(rx_src + stride_bytes) != seq)
                continue;
            pending &= ~(1u << c);
            if (do_mcast) {
                mcast_all_src_dst(rx_src, buf_base + c * stride_bytes, stride_bytes);
            } else {
                noc_write_async(g_my_noc0, buf_base + c * stride_bytes, rx_src, stride_bytes, ID_SYNC);
            }
        }
        FENCE();
    }
    if (!do_mcast) {
        noc_wait_id(NOC0_BASE, ID_SYNC);
    }
    noc_wait_wr_sent(NOC0_BASE, ID_PCIE);
    FENCE();
#if TT_BM_ENABLE_HOST_PULL
    g_p2p_cycles += wall_clock_lo() - tp0;
#endif
    bm_trace(6u, seq);
}

// Direct arrival-order PCIe P2P all-gather + scatter-mcast for ng==1 GR r_ctrl (1x5: 1,536 B -> ~1.6 us vs 4.03 us!).
[[gnu::noinline, gnu::optimize("Os")]] static void bm_p2p_gr_ctrl_ng1(uint32_t buf_base, uint32_t ctrl_stride,
                                                                      uint32_t total_s, uint32_t ctrl_st_b,
                                                                      uint32_t ctrl_out_base, uint32_t rows) {
#if TT_BM_ENABLE_HOST_PULL
    const uint32_t tp0 = wall_clock_lo();
#endif
    const uint32_t chips = g_cfg.num_chips, self = g_cfg.chip_idx;
    if (++g_pcie_round == 0u)
        g_pcie_round = 1u;
    const uint32_t seq = g_pcie_round, parity = seq & 1u;
    const uint32_t rx_bank = TT_BM_L1_P2P_RX_ADDR + parity * TT_BM_P2P_BANK_BYTES;
    const uint32_t seq_src = TT_BM_L1_ETH_TRIG_ADDR + 64u + parity * 16u;
    const uint32_t src_self = buf_base + self * ctrl_stride;
    PHYS_WR32(seq_src, seq);
    FENCE_L1();
    const uint32_t wb = NOC0_BASE + NOC_WRITE_BUF * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(wb + NOC_CMD_CTRL)) {
    }
    PHYS_WR32(wb + NOC_PACKET_TAG, ID_PCIE << 10);
    PHYS_WR32(wb + NOC_RET_ADDR_HI, TT_BM_PCIE_COORD);
    auto send_p2p = [&](uint32_t sl1, uint32_t doff, uint32_t len) {
        while (PHYS_RD32(wb + NOC_CMD_CTRL)) {
        }
        PHYS_WR32(wb + NOC_TARG_ADDR_LO, sl1);
        PHYS_WR32(wb + NOC_AT_LEN_BE, len);
        for (uint32_t c = 0u; c < chips; ++c) {
            if (c == self)
                continue;
            const uint32_t slot_self = (self < c) ? self : (self - 1u);
            const uint64_t peer = ((uint64_t(g_cfg.peer_bar_hi[c]) << 32) | g_cfg.peer_bar_lo[c]) + rx_bank +
                                  slot_self * TT_BM_P2P_SLOT_BYTES + doff;
            while (PHYS_RD32(wb + NOC_CMD_CTRL)) {
            }
            PHYS_WR32(wb + NOC_RET_ADDR_MID, uint32_t(peer >> 32));
            PHYS_WR32(wb + NOC_RET_ADDR_LO, uint32_t(peer));
            PHYS_WR32(wb + NOC_CMD_CTRL, 1u);
        }
    };
    send_p2p(src_self, 0u, ctrl_stride);
    send_p2p(seq_src, ctrl_stride, 4u);
    while (PHYS_RD32(wb + NOC_CMD_CTRL)) {
    }
    PHYS_WR32(wb + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(wb + NOC_PACKET_TAG, 0u);
    bm_trace(7u, seq);

    const uint32_t inj_off = 20u * ctrl_st_b;
    auto mcast_chip = [&](uint32_t c, uint32_t src_c) {
        const uint32_t c0 = (total_s * c) / chips;
        const uint32_t c1 = (total_s * (c + 1u)) / chips;
        const uint32_t n_ctrl = (c1 > 20u ? 20u : c1) - c0;
        if (n_ctrl > 0u)
            mcast_all_piece(src_c, ctrl_out_base + c0 * ctrl_st_b, n_ctrl * ctrl_st_b);
        if (c1 > 20u)
            mcast_all_piece(src_c + n_ctrl * ctrl_st_b, ctrl_out_base + inj_off, rows * 16u);
    };
    mcast_all_begin(false);
    mcast_chip(self, src_self);
    uint32_t pending = ((1u << chips) - 1u) & ~(1u << self);
    while (pending) {
        for (uint32_t c = 0u; c < chips; ++c) {
            if (!(pending & (1u << c)))
                continue;
            const uint32_t slot_c = (c < self) ? c : (c - 1u);
            const uint32_t rx_src = rx_bank + slot_c * TT_BM_P2P_SLOT_BYTES;
            if (PHYS_RD32(rx_src + ctrl_stride) != seq)
                continue;
            pending &= ~(1u << c);
            mcast_chip(c, rx_src);
        }
        FENCE();
    }
    noc_wait_wr_sent(NOC0_BASE, ID_PCIE);
    FENCE();
#if TT_BM_ENABLE_HOST_PULL
    g_p2p_cycles += wall_clock_lo() - tp0;
#endif
    bm_trace(6u, seq);
}

// Pre-write the 28 B ERISC1 descriptor BEFORE round_collect so the 0.61 us ID_ETH drain is 100% hidden!
[[gnu::noinline, gnu::optimize("Os")]] inline void bm_ring_ag_prime(uint32_t buf_base, uint32_t stride_bytes) {
    if (g_cfg.num_chips <= 1u || stride_bytes == 0u || bm_p2p_use(stride_bytes))
        return;
    if (buf_base == g_last_eth_base && stride_bytes == g_last_eth_stride)
        return;
    noc_wait_wr_sent(NOC0_BASE, ID_ETH);
    auto *trig = (volatile TtQb2EthTrigger *)TT_BM_L1_ETH_TRIG_ADDR;
    trig->q_bytes = stride_bytes >> 2;
    trig->src_coord = g_cfg.root_noc0;
    trig->src_addr = buf_base + g_cfg.chip_idx * stride_bytes;
    trig->dst_coord = g_cfg.root_noc0;
    trig->dst_base = buf_base;
    trig->dst_stride = stride_bytes;
    trig->flags = TT_ETH_FLAG_HOP1_NOTIFY;
    FENCE_L1();
    for (uint32_t lane = 0u; lane < TT_QB2_ETH_LANES; ++lane) {
        noc_write_async(g_cfg.eth_coords[lane], TT_ETH_TRIGGER_ADDR + 4u, TT_BM_L1_ETH_TRIG_ADDR + 4u, 28u, ID_ETH);
    }
    g_last_eth_base = buf_base;
    g_last_eth_stride = stride_bytes;
}

inline uint32_t bm_eth_fire_ag(uint32_t buf_base, uint32_t stride_bytes) {
    ++g_eth_seq;
    if (g_eth_seq == 0u || g_eth_seq == TT_ETH_STOP) {
        g_eth_seq = 1u;
    }
    FENCE_L1();
    if (buf_base != g_last_eth_base || stride_bytes != g_last_eth_stride) {
        bm_ring_ag_prime(buf_base, stride_bytes);
    }
    noc_wait_id(NOC0_BASE, ID_ETH);
    PHYS_WR32(TT_BM_L1_ETH_TRIG_ADDR, g_eth_seq);
    FENCE_L1();
    for (uint32_t lane = 0u; lane < TT_QB2_ETH_LANES; ++lane) {
        noc_write_async(g_cfg.eth_coords[lane], TT_ETH_TRIGGER_ADDR, TT_BM_L1_ETH_TRIG_ADDR, 4u, ID_ETH);
    }
    bm_trace(7u, g_eth_seq);
    return g_eth_seq;
}

// Hybrid All-Gather on Root (Lead 0): PCIe P2P for <= 4 KB, ERISC1 2-VC ring for > 4 KB!
[[gnu::noinline, gnu::optimize("Os")]] inline void bm_ring_ag_root(uint32_t buf_base, uint32_t stride_bytes) {
    if (g_cfg.num_chips <= 1u || stride_bytes == 0u) {
        return;
    }
    if (bm_p2p_use(stride_bytes)) {
        bm_p2p_ag_root(buf_base, stride_bytes, false);
        return;
    }
    const uint32_t seq = bm_eth_fire_ag(buf_base, stride_bytes);
    for (uint32_t lane = 0u; lane < TT_QB2_ETH_LANES; ++lane) {
        while (PHYS_RD32(TT_BM_L1_ETH_DONE_ADDR + lane * 16u) != seq) {
            FENCE();
        }
    }
    FENCE();
    bm_trace(6u, seq);
}

// Unified Hybrid All-Gather + 3-of-4 Chip Overlapped Multicast on Root:
// - `ng == 0`: flat in-place `buf_base + c * stride_bytes` (same=true, skips Root self-write!)
// - `ng > 0`: grouped scatter `SUB_BUF[c][g] -> X_ACT[g][c]` (same=false)
// Overlaps self (t=0) + peer_cw (Hop-1 CW) + peer_ccw (Hop-1 CCW) mcasts 100% behind ERISC1 Hop-2 flight!
[[gnu::noinline, gnu::optimize("Os")]] inline void bm_ag_mcast_impl(uint32_t buf_base, uint32_t stride_bytes,
                                                                    uint32_t ng, uint32_t chip_g_b) {
    if (stride_bytes == 0u)
        return;
    const bool grouped = (ng > 0u);
    auto mcast_chip = [&](uint32_t c) {
        if (!grouped) {
            mcast_all_piece(buf_base + c * stride_bytes, buf_base + c * stride_bytes, stride_bytes);
        } else {
            for (uint32_t g = 0u; g < ng; ++g) {
                mcast_all_piece(buf_base + c * stride_bytes + g * chip_g_b,
                                TT_BM_L1_X_ACT_ADDR + g * TT_BM_X_GROUP_STRIDE + c * chip_g_b, chip_g_b);
            }
        }
    };
    if (g_cfg.num_chips <= 1u) {
        mcast_all_begin(!grouped);
        mcast_chip(0u);
        return;
    }
    if (bm_p2p_use(stride_bytes)) {
        bm_p2p_ag_root(buf_base, stride_bytes, !grouped);
        if (grouped) {
            mcast_all_begin(false);
            for (uint32_t c = 0u; c < g_cfg.num_chips; ++c)
                mcast_chip(c);
        }
        return;
    }
    const uint32_t seq = bm_eth_fire_ag(buf_base, stride_bytes);
    const uint32_t self = g_cfg.chip_idx;
    const uint32_t cw = (self + 1u) & 3u, opp = (self + 2u) & 3u, ccw = (self + 3u) & 3u;
    mcast_all_begin(!grouped);
    mcast_chip(self);
    bool cw_sent = false, ccw_sent = false;
    for (;;) {
        FENCE();
        const uint32_t d0 = PHYS_RD32(TT_BM_L1_ETH_DONE_ADDR + 0u), d1 = PHYS_RD32(TT_BM_L1_ETH_DONE_ADDR + 16u);
        const uint32_t d2 = PHYS_RD32(TT_BM_L1_ETH_DONE_ADDR + 32u), d3 = PHYS_RD32(TT_BM_L1_ETH_DONE_ADDR + 48u);
        if (!cw_sent && ((d0 == seq) || (PHYS_RD32(TT_BM_L1_ETH_DONE_ADDR + 8u) == seq)) &&
            ((d1 == seq) || (PHYS_RD32(TT_BM_L1_ETH_DONE_ADDR + 24u) == seq))) {
            mcast_chip(cw);
            cw_sent = true;
        }
        if (!ccw_sent && ((d2 == seq) || (PHYS_RD32(TT_BM_L1_ETH_DONE_ADDR + 40u) == seq)) &&
            ((d3 == seq) || (PHYS_RD32(TT_BM_L1_ETH_DONE_ADDR + 56u) == seq))) {
            mcast_chip(ccw);
            ccw_sent = true;
        }
        if (d0 == seq && d1 == seq && d2 == seq && d3 == seq)
            break;
    }
    FENCE();
    bm_trace(6u, seq);
    if (!cw_sent)
        mcast_chip(cw);
    if (!ccw_sent)
        mcast_chip(ccw);
    mcast_chip(opp);
}

static inline void bm_ag_and_mcast_root(uint32_t buf_base, uint32_t stride_bytes) {
    bm_ag_mcast_impl(buf_base, stride_bytes, 0u, 0u);
}

static inline void bm_ag_and_mcast_groups_root(uint32_t stride_bytes, uint32_t ng, uint32_t chip_g_b) {
    bm_ag_mcast_impl(TT_BM_L1_SUB_BUF_ADDR, stride_bytes, ng, chip_g_b);
}

// Complete global round via hybrid PCIe P2P / ERISC1 2-VC ring + multicast + release!
[[gnu::noinline, gnu::optimize("Os")]] static void round_gather_eth(uint32_t contributors, uint32_t buf_base,
                                                                    uint32_t stride_bytes, uint32_t seq) {
    bm_ring_ag_prime(buf_base, stride_bytes);
    round_collect(contributors, seq);
    bm_ag_and_mcast_root(buf_base, stride_bytes);
    round_release(seq);
}

// Pure 4-chip barrier round (uses 256 B dummy AG in dedicated LEAD_GR_TMP top 1 KB so SUB_BUF is NEVER clobbered!).
[[gnu::noinline, gnu::optimize("Os")]] static void round_barrier_all(uint32_t contributors, uint32_t seq) {
    round_collect(contributors, seq);
    if (g_cfg.num_chips > 1u) {
        bm_ring_ag_root(TT_BM_L1_LEAD_GR_TMP_ADDR + 0x0C00u, 256u);
    }
    round_release(seq);
}

} // namespace q38bm
