// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// ERISC1 firmware for QB2 4-chip 2-link bidirectional ring all-gather.
// Runs on all 4 active ETH tiles per chip (2 CW + 2 CCW), leaving ERISC0 base firmware untouched.
//
// Deadlock-free 2-VC pipelined 2-hop schedule (works for any payload size from 256 B to >100 MB):
//   - VC0 (6 RX slots): carries Hop-1 local quarters:
//       Phase 0: my_q_fwd   (forwarded by peer's same-link partner for Hop-2 -> opposite chip)
//       Phase 1: my_q_other (delivered to direct peer only)
//   - VC1 (4 RX slots): carries Hop-2 forwarded quarters (Phase 2), written unconditionally to dst
//     without needing any FWD credit. Because VC1 never blocks and TX prioritizes VC1 over VC0,
//     FWD slots always drain and VC0 can never deadlock at any chunk count.
//
// Disjoint NoC 1 transaction IDs (0..15):
//   0..5  : RX VC0 writes (dst + partner FWD)
//   6..9  : RX VC1 writes (dst)
//   10..13: Local TX reads (src -> TX slot)
//   14    : Partner FWD credit write
//   15    : Completion notify write to local Tensix lead

#include "erisc.h"
#include "qb2_eth.h"

namespace {

constexpr uint32_t NOC_RX0_ID_BASE = 0u;
constexpr uint32_t NOC_RX0_IDS = 6u;
constexpr uint32_t NOC_RX1_ID_BASE = 6u;
constexpr uint32_t NOC_RX1_IDS = 6u;
constexpr uint32_t NOC_READ_ID_BASE = 12u;
constexpr uint32_t NOC_READ_IDS = 2u;
constexpr uint32_t NOC_FWD_CREDIT_ID = 14u;
constexpr uint32_t NOC_DONE_ID = 15u;
constexpr uint32_t ETH_MAGIC_RX = 0xE714C0DEu;
constexpr uint32_t ETH_MAGIC_FWD = 0xF00DCAFEu;

inline uint32_t inc6(uint32_t s) {
    ++s;
    return (s == 6u) ? 0u : s;
}

inline uint32_t tx_slot_addr_idx(uint32_t slot_idx) {
    return TT_ETH_TX_ADDR + slot_idx * TT_ETH_SLOT_STRIDE;
}

inline uint32_t rx0_slot_addr_idx(uint32_t slot_idx) {
    return TT_ETH_RX0_ADDR + slot_idx * TT_ETH_SLOT_STRIDE;
}

inline uint32_t rx1_slot_addr_idx(uint32_t slot_idx) {
    return TT_ETH_RX1_ADDR + slot_idx * TT_ETH_SLOT_STRIDE;
}

inline uint32_t fwd_slot_addr(uint32_t pos) {
    return TT_ETH_FWD_ADDR + (pos & (TT_ETH_FWD_SLOTS - 1u)) * TT_ETH_SLOT_STRIDE;
}

inline bool seq_lt(uint32_t a, uint32_t b) {
    return int32_t(a - b) < 0;
}

inline uint32_t chunk_len(uint32_t q_bytes, uint32_t chunk_idx) {
    const uint32_t off = chunk_idx * TT_ETH_CHUNK_MAX;
    const uint32_t rem = q_bytes - off;
    return rem < TT_ETH_CHUNK_MAX ? rem : TT_ETH_CHUNK_MAX;
}

} // namespace

extern "C" void erisc_main() {
    auto *cfg = (volatile TtQb2EthConfig *)TT_ETH_CONFIG_ADDR;
    const uint32_t peer_index = cfg->peer_index;
    const uint32_t opp_index = cfg->opp_index;
    const uint32_t dir = cfg->dir;
    const uint32_t link = cfg->link;
    const uint32_t partner_coord = cfg->partner_coord;
    const uint32_t done_coord = cfg->done_coord;
    const uint32_t done_addr = cfg->done_addr;
    uint32_t dram_coords[8];
    for (uint32_t c = 0u; c < 8u; ++c) {
        dram_coords[c] = cfg->dram_coords[c];
    }
    // tt-strata Q-L U1-4 (tt-lab upstream ec2e623): NoC 1 is this core's alone (ERISC0 owns NoC 0). Command FIFOs off (NIU_CFG_0
    // bit 16) and the request counters cleared, as the Tensix images do: then CMD_CTRL backpressures, and noc_idle() counts every
    // command (with the FIFOs on, a queued command is not counted yet, and a trigger into a full FIFO is dropped).
    PHYS_WR32(NOC1_BASE + 0x100u, PHYS_RD32(NOC1_BASE + 0x100u) & ~(1u << 16));
    PHYS_WR32(NOC1_BASE + 0x060u, 0xFFFFu);
    // Self-zero RX0/RX1/FWD in local L1 SRAM (~0.09 ms on all 16 ERISC1s in parallel vs ~15 ms host UC BAR0!).
    auto *zp = (uint32_t *)TT_ETH_RX0_ADDR;
    for (uint32_t i = 0u; i < TT_ETH_RX_FWD_BYTES / 4u; i += 4u) {
        zp[i] = 0u;
        zp[i + 1u] = 0u;
        zp[i + 2u] = 0u;
        zp[i + 3u] = 0u;
    }
    FENCE();
    cfg->stopped = 0xB007E71Cu;
    FENCE();

    const uint32_t my_q_fwd = (dir == 0u) ? (2u * link) : (2u * link + 1u);
    const uint32_t my_q_other = my_q_fwd ^ 1u;

    uint32_t tx_read_issued = 0u;
    uint32_t tx_read_slot = 0u;
    uint32_t tx_read_done = 0u;
    uint32_t tx0_pos = 0u;
    uint32_t tx0_slot = 0u;
    uint32_t tx1_pos = 0u; // also equals fwd_sent
    uint32_t tx1_rx1_slot = 0u;
    uint32_t rx0_issued = 0u;
    uint32_t rx0_issued_slot = 0u;
    uint32_t rx0_freed = 0u;
    uint32_t rx0_freed_slot = 0u;
    uint32_t rx1_issued = 0u;
    uint32_t rx1_issued_slot = 0u;
    uint32_t rx1_freed = 0u;
    uint32_t rx1_freed_slot = 0u;
    uint32_t rx0_credit_sent = 0u;
    uint32_t rx1_credit_sent = 0u;
    uint32_t partner_fwd_pos = 0u;
    uint32_t fwd_freed = 0u;

    uint32_t seq = 1u;
    for (;;) {
        uint32_t cmd = 0u;
        for (;;) {
            FENCE();
            cmd = PHYS_RD32(TT_ETH_TRIGGER_ADDR);
            if (cmd == TT_ETH_STOP || cmd == seq) {
                break;
            }
        }
        if (cmd == TT_ETH_STOP) {
            while (txq_busy()) {
            }
            for (uint32_t id = 0u; id < 16u; ++id) {
                while (!noc_idle(id)) {
                }
            }
            cfg->stopped = 1u;
            FENCE();
            for (;;) {
            }
        }

        TtQb2EthTrigger trig;
        const auto *src_trig = (const volatile uint32_t *)TT_ETH_TRIGGER_ADDR;
        auto *dst_trig = (uint32_t *)&trig;
        for (uint32_t i = 0u; i < sizeof(TtQb2EthTrigger) / 4u; ++i) {
            dst_trig[i] = src_trig[i];
        }

        const uint32_t begin_cycle = PHYS_RD32(WALL_CLOCK);
        const uint32_t q_bytes = trig.q_bytes;
        const uint32_t src_coord = trig.src_coord;
        const uint32_t src_addr = trig.src_addr;
        const uint32_t dst_coord = trig.dst_coord;
        const uint32_t dst_base = trig.dst_base;
        const uint32_t dst_stride = trig.dst_stride;
        const uint32_t mode_flags = trig.flags & 0xFFFF0000u;
        const uint32_t iters = (trig.flags & 0xFFFFu) ? (trig.flags & 0xFFFFu) : 1u;

        const bool striped8 = (mode_flags & TT_ETH_FLAG_STRIPED8) != 0u;
        const bool rs_striped8 = (mode_flags & TT_ETH_FLAG_RS_STRIPED8) != 0u;
        const bool l1_quad = (mode_flags & TT_ETH_FLAG_L1_QUAD) != 0u;
        const bool hop1_notify = (mode_flags & TT_ETH_FLAG_HOP1_NOTIFY) != 0u;
        const uint32_t ch_bytes = rs_striped8 ? q_bytes : (striped8 ? (q_bytes >> 1) : q_bytes);
        const uint32_t n_ch_chunks = (ch_bytes + TT_ETH_CHUNK_MAX - 1u) / TT_ETH_CHUNK_MAX;
        const uint32_t n0 = (striped8 || rs_striped8) ? (2u * n_ch_chunks) : n_ch_chunks;
        const uint32_t n1 = rs_striped8 ? (4u * n_ch_chunks) : n0;
        const uint32_t local_pkts = n0 + n1;
        const uint32_t vc1_pkts = n0;

        auto pkt_bytes_p0 = [&](uint32_t ci) -> uint32_t {
            return chunk_len(ch_bytes, (striped8 || rs_striped8) ? (ci >> 1) : ci);
        };
        auto pkt_bytes_p1 = [&](uint32_t ci) -> uint32_t {
            if (rs_striped8) {
                return chunk_len(ch_bytes, ci >> 2);
            }
            return chunk_len(ch_bytes, striped8 ? (ci >> 1) : ci);
        };

        const bool early_done = (iters == 1u);
        for (uint32_t iter = 0u; iter < iters; ++iter) {
            uint32_t read_in_coll = 0u;
            uint32_t tx0_in_coll = 0u;
            uint32_t tx1_in_coll = 0u;
            uint32_t rx0_in_coll = 0u;
            uint32_t rx1_in_coll = 0u;
            bool hop1_sent = false;
            while (tx0_in_coll < local_pkts || tx1_in_coll < vc1_pkts || rx0_in_coll < local_pkts ||
                   rx1_in_coll < vc1_pkts || seq_lt(rx0_freed, rx0_issued) || seq_lt(rx1_freed, rx1_issued) ||
                   (!early_done && (seq_lt(rx0_credit_sent, rx0_freed) || seq_lt(rx1_credit_sent, rx1_freed) ||
                                    seq_lt(fwd_freed, tx1_pos) || seq_lt(PHYS_RD32(TT_ETH_CREDIT_ADDR + 0u), tx0_pos) ||
                                    seq_lt(PHYS_RD32(TT_ETH_CREDIT_ADDR + 4u), tx1_pos)))) {
                // 1. Issue local NoC 1 reads for VC0 (Phase 0 forward, then Phase 1 direct).
                // Never overwrite a TX slot until the remote peer has confirmed receipt of its previous occupant!
                FENCE();
                const uint32_t peer_vc0_ack = PHYS_RD32(TT_ETH_CREDIT_ADDR + 0u);
                while (read_in_coll < local_pkts && (tx_read_issued - tx0_pos) < NOC_READ_IDS &&
                       (tx_read_issued - peer_vc0_ack) < TT_ETH_TX_SLOTS) {
                    const uint32_t phase = read_in_coll < n0 ? 0u : 1u;
                    const uint32_t ci = phase == 0u ? read_in_coll : read_in_coll - n0;
                    uint32_t r_coord = src_coord;
                    uint32_t r_addr = 0u;
                    uint32_t bytes = 0u;
                    if (rs_striped8) {
                        if (phase == 0u) {
                            const uint32_t ch = (my_q_fwd << 1) | (ci & 1u);
                            r_coord = dram_coords[ch];
                            r_addr = src_addr + opp_index * dst_stride + (ci >> 1) * TT_ETH_CHUNK_MAX;
                            bytes = chunk_len(ch_bytes, ci >> 1);
                        } else {
                            const uint32_t ch = (link << 2) | (ci & 3u);
                            r_coord = dram_coords[ch];
                            r_addr = src_addr + peer_index * dst_stride + (ci >> 2) * TT_ETH_CHUNK_MAX;
                            bytes = chunk_len(ch_bytes, ci >> 2);
                        }
                    } else if (striped8) {
                        const uint32_t q = phase == 0u ? my_q_fwd : my_q_other;
                        const uint32_t ch = (q << 1) | (ci & 1u);
                        r_coord = dram_coords[ch];
                        r_addr = src_addr + (ci >> 1) * TT_ETH_CHUNK_MAX;
                        bytes = chunk_len(ch_bytes, ci >> 1);
                    } else if (l1_quad) {
                        r_coord = (phase == 0u) ? src_coord : dst_coord;
                        r_addr = src_addr + ci * TT_ETH_CHUNK_MAX;
                        bytes = chunk_len(q_bytes, ci);
                    } else {
                        const uint32_t q = phase == 0u ? my_q_fwd : my_q_other;
                        r_addr = src_addr + q * q_bytes + ci * TT_ETH_CHUNK_MAX;
                        bytes = chunk_len(q_bytes, ci);
                    }
                    const uint32_t slot = tx_slot_addr_idx(tx_read_slot);
                    const uint32_t id = NOC_READ_ID_BASE + (tx_read_issued & (NOC_READ_IDS - 1u));
                    noc_read(r_coord, r_addr, slot, bytes, id);
                    ++tx_read_issued;
                    tx_read_slot = inc6(tx_read_slot);
                    ++read_in_coll;
                }

                // 2. Advance completed local reads.
                while (seq_lt(tx_read_done, tx_read_issued) &&
                       noc_idle(NOC_READ_ID_BASE + (tx_read_done & (NOC_READ_IDS - 1u)))) {
                    ++tx_read_done;
                }

                // 3. Free completed RX VC0 and VC1 slots and send packed {rx0_freed, rx1_freed} credit.
                while (seq_lt(rx0_freed, rx0_issued) && noc_idle(NOC_RX0_ID_BASE + rx0_freed_slot)) {
                    ++rx0_freed;
                    rx0_freed_slot = inc6(rx0_freed_slot);
                }
                while (seq_lt(rx1_freed, rx1_issued) && noc_idle(NOC_RX1_ID_BASE + rx1_freed_slot)) {
                    ++rx1_freed;
                    rx1_freed_slot = inc6(rx1_freed_slot);
                }
                if (hop1_notify && !hop1_sent && rx0_in_coll == local_pkts && rx0_freed == rx0_issued &&
                    noc_idle(NOC_DONE_ID)) {
                    PHYS_WR32(TT_ETH_STAGING_ADDR + 56u, seq);
                    FENCE_L1();
                    noc_write(done_coord, done_addr + 8u, TT_ETH_STAGING_ADDR + 56u, 4u, NOC_DONE_ID,
                              NOC_CTRL_WRITE | NOC_CTRL_NONPOSTED);
                    hop1_sent = true;
                }
                if ((seq_lt(rx0_credit_sent, rx0_freed) || seq_lt(rx1_credit_sent, rx1_freed)) && !txq_busy()) {
                    PHYS_WR32(TT_ETH_STAGING_ADDR + 0u, rx0_freed);
                    PHYS_WR32(TT_ETH_STAGING_ADDR + 4u, rx1_freed);
                    FENCE_L1();
                    eth_send(TT_ETH_STAGING_ADDR, TT_ETH_CREDIT_ADDR, 16u);
                    rx0_credit_sent = rx0_freed;
                    rx1_credit_sent = rx1_freed;
                }

                // 4. Free FWD slots only after remote peer confirms receipt of those VC1 packets!
                FENCE();
                const uint32_t peer_vc1_ack = PHYS_RD32(TT_ETH_CREDIT_ADDR + 4u);
                if (seq_lt(fwd_freed, peer_vc1_ack) && noc_idle(NOC_FWD_CREDIT_ID)) {
                    PHYS_WR32(TT_ETH_STAGING_ADDR + 16u, peer_vc1_ack);
                    FENCE_L1();
                    noc_write(partner_coord, TT_ETH_FWD_CREDIT_ADDR, TT_ETH_STAGING_ADDR + 16u, 16u, NOC_FWD_CREDIT_ID,
                              NOC_CTRL_WRITE | NOC_CTRL_NONPOSTED);
                    fwd_freed = peer_vc1_ack;
                }

                // 5. Issue next ETH TX packet (prioritize VC1/FWD over VC0 so FWD never backs up).
                if (!txq_busy()) {
                    bool sent = false;
                    if (tx1_in_coll < vc1_pkts) {
                        FENCE();
                        const uint32_t peer_vc1_freed = PHYS_RD32(TT_ETH_CREDIT_ADDR + 4u);
                        if (tx1_pos - peer_vc1_freed < TT_ETH_RX1_SLOTS) {
                            const uint32_t bytes = pkt_bytes_p0(tx1_in_coll);
                            const uint32_t fslot = fwd_slot_addr(tx1_pos);
                            const uint32_t want_f = tx1_pos + 1u;
                            if (PHYS_RD32(fslot + bytes + 4u) == want_f &&
                                PHYS_RD32(fslot + bytes + 12u) == (ETH_MAGIC_FWD ^ want_f)) {
                                PHYS_WR32(fslot + bytes, want_f);
                                PHYS_WR32(fslot + bytes + 8u, ETH_MAGIC_RX ^ want_f);
                                FENCE_L1();
                                eth_send(fslot, rx1_slot_addr_idx(tx1_rx1_slot), bytes + 64u);
                                ++tx1_pos;
                                tx1_rx1_slot = inc6(tx1_rx1_slot);
                                ++tx1_in_coll;
                                sent = true;
                            }
                        }
                    }
                    if (!sent && tx0_in_coll < local_pkts && seq_lt(tx0_pos, tx_read_done)) {
                        FENCE();
                        const uint32_t peer_vc0_freed = PHYS_RD32(TT_ETH_CREDIT_ADDR + 0u);
                        if (tx0_pos - peer_vc0_freed < TT_ETH_RX0_SLOTS) {
                            const uint32_t bytes =
                                (tx0_in_coll < n0) ? pkt_bytes_p0(tx0_in_coll) : pkt_bytes_p1(tx0_in_coll - n0);
                            const uint32_t slot = tx_slot_addr_idx(tx0_slot);
                            const uint32_t want0 = tx0_pos + 1u;
                            PHYS_WR32(slot + bytes, want0);
                            PHYS_WR32(slot + bytes + 8u, ETH_MAGIC_RX ^ want0);
                            FENCE_L1();
                            eth_send(slot, rx0_slot_addr_idx(tx0_slot), bytes + 64u);
                            ++tx0_pos;
                            tx0_slot = inc6(tx0_slot);
                            ++tx0_in_coll;
                        }
                    }
                }

                // 6. Process arrived VC1 (Hop-2) packet unconditionally (never needs FWD credit).
                if (rx1_in_coll < vc1_pkts) {
                    const uint32_t bytes = pkt_bytes_p0(rx1_in_coll);
                    const uint32_t r1slot = rx1_slot_addr_idx(rx1_issued_slot);
                    const uint32_t want1 = rx1_issued + 1u;
                    FENCE();
                    if (PHYS_RD32(r1slot + bytes) == want1 &&
                        PHYS_RD32(r1slot + bytes + 8u) == (ETH_MAGIC_RX ^ want1)) {
                        const uint32_t id = NOC_RX1_ID_BASE + rx1_issued_slot;
                        uint32_t w_coord = dst_coord;
                        uint32_t w_addr = 0u;
                        if (rs_striped8 || striped8) {
                            const uint32_t ch = (my_q_other << 1) | (rx1_in_coll & 1u);
                            w_coord = dram_coords[ch];
                            w_addr = dst_base + opp_index * dst_stride + (rx1_in_coll >> 1) * TT_ETH_CHUNK_MAX;
                        } else if (l1_quad) {
                            w_coord = dst_coord;
                            w_addr = dst_base + opp_index * dst_stride + rx1_in_coll * TT_ETH_CHUNK_MAX;
                        } else {
                            w_addr = dst_base + opp_index * dst_stride + my_q_other * q_bytes +
                                     rx1_in_coll * TT_ETH_CHUNK_MAX;
                        }
                        noc_write(w_coord, w_addr, r1slot, bytes, id, NOC_CTRL_WRITE | NOC_CTRL_NONPOSTED);
                        ++rx1_issued;
                        rx1_issued_slot = inc6(rx1_issued_slot);
                        ++rx1_in_coll;
                    }
                }

                // 7. Process arrived VC0 (Hop-1) packet: write dst and/or forward Phase 0 to partner.
                if (rx0_in_coll < local_pkts) {
                    const uint32_t phase = rx0_in_coll < n0 ? 0u : 1u;
                    const uint32_t ci = phase == 0u ? rx0_in_coll : rx0_in_coll - n0;
                    const uint32_t bytes = (phase == 0u) ? pkt_bytes_p0(ci) : pkt_bytes_p1(ci);
                    const uint32_t r0slot = rx0_slot_addr_idx(rx0_issued_slot);
                    const uint32_t want0 = rx0_issued + 1u;
                    FENCE();
                    if (PHYS_RD32(r0slot + bytes) == want0 &&
                        PHYS_RD32(r0slot + bytes + 8u) == (ETH_MAGIC_RX ^ want0)) {
                        const bool need_fwd = (phase == 0u);
                        bool can_go = true;
                        if (need_fwd) {
                            const uint32_t pf_freed = PHYS_RD32(TT_ETH_FWD_CREDIT_ADDR);
                            can_go = (partner_fwd_pos - pf_freed) < (TT_ETH_FWD_SLOTS - 2u);
                        }
                        if (can_go) {
                            const uint32_t id = NOC_RX0_ID_BASE + rx0_issued_slot;
                            if (rs_striped8) {
                                if (phase == 1u) {
                                    const uint32_t ch = (link << 2) | (ci & 3u);
                                    const uint32_t w_addr =
                                        dst_base + peer_index * dst_stride + (ci >> 2) * TT_ETH_CHUNK_MAX;
                                    noc_write(dram_coords[ch], w_addr, r0slot, bytes, id,
                                              NOC_CTRL_WRITE | NOC_CTRL_NONPOSTED);
                                }
                            } else if (striped8) {
                                const uint32_t q = (phase == 0u) ? my_q_other : my_q_fwd;
                                const uint32_t ch = (q << 1) | (ci & 1u);
                                const uint32_t w_addr =
                                    dst_base + peer_index * dst_stride + (ci >> 1) * TT_ETH_CHUNK_MAX;
                                noc_write(dram_coords[ch], w_addr, r0slot, bytes, id,
                                          NOC_CTRL_WRITE | NOC_CTRL_NONPOSTED);
                            } else if (l1_quad) {
                                const uint32_t w_coord = (phase == 0u) ? dst_coord : src_coord;
                                const uint32_t dst = dst_base + peer_index * dst_stride + ci * TT_ETH_CHUNK_MAX;
                                noc_write(w_coord, dst, r0slot, bytes, id, NOC_CTRL_WRITE | NOC_CTRL_NONPOSTED);
                            } else {
                                const uint32_t q = (phase == 0u) ? my_q_other : my_q_fwd;
                                const uint32_t dst =
                                    dst_base + peer_index * dst_stride + q * q_bytes + ci * TT_ETH_CHUNK_MAX;
                                noc_write(dst_coord, dst, r0slot, bytes, id, NOC_CTRL_WRITE | NOC_CTRL_NONPOSTED);
                            }
                            if (need_fwd) {
                                const uint32_t pf_slot = fwd_slot_addr(partner_fwd_pos);
                                const uint32_t want_f = partner_fwd_pos + 1u;
                                PHYS_WR32(r0slot + bytes + 4u, want_f);
                                PHYS_WR32(r0slot + bytes + 12u, ETH_MAGIC_FWD ^ want_f);
                                FENCE_L1();
                                noc_write(partner_coord, pf_slot, r0slot, bytes + 64u, id,
                                          NOC_CTRL_WRITE | NOC_CTRL_NONPOSTED);
                                ++partner_fwd_pos;
                            }
                            ++rx0_issued;
                            rx0_issued_slot = inc6(rx0_issued_slot);
                            ++rx0_in_coll;
                        }
                    }
                }
            }
        }

        if (early_done) {
            // All local AG_BUF reads & remote AG_BUF writes are 100% committed: notify w0 IMMEDIATELY, then drain
            // final peer credits & FWD credits in the background while Tensix cores run post-AG compute!
            while (!noc_idle(NOC_DONE_ID)) {
            }
            const uint32_t elapsed = PHYS_RD32(WALL_CLOCK) - begin_cycle;
            PHYS_WR32(TT_ETH_STAGING_ADDR + 32u, seq);
            PHYS_WR32(TT_ETH_STAGING_ADDR + 36u, elapsed);
            PHYS_WR32(TT_ETH_STAGING_ADDR + 40u, seq);
            FENCE_L1();
            noc_write(done_coord, done_addr, TT_ETH_STAGING_ADDR + 32u, 16u, NOC_DONE_ID,
                      NOC_CTRL_WRITE | NOC_CTRL_NONPOSTED);

            while (seq_lt(rx0_credit_sent, rx0_freed) || seq_lt(rx1_credit_sent, rx1_freed) ||
                   seq_lt(fwd_freed, tx1_pos) || seq_lt(PHYS_RD32(TT_ETH_CREDIT_ADDR + 0u), tx0_pos) ||
                   seq_lt(PHYS_RD32(TT_ETH_CREDIT_ADDR + 4u), tx1_pos) || txq_busy() || !noc_idle(NOC_FWD_CREDIT_ID) ||
                   !noc_idle(NOC_DONE_ID)) {
                FENCE();
                if ((seq_lt(rx0_credit_sent, rx0_freed) || seq_lt(rx1_credit_sent, rx1_freed)) && !txq_busy()) {
                    PHYS_WR32(TT_ETH_STAGING_ADDR + 0u, rx0_freed);
                    PHYS_WR32(TT_ETH_STAGING_ADDR + 4u, rx1_freed);
                    FENCE_L1();
                    eth_send(TT_ETH_STAGING_ADDR, TT_ETH_CREDIT_ADDR, 16u);
                    rx0_credit_sent = rx0_freed;
                    rx1_credit_sent = rx1_freed;
                }
                const uint32_t peer_vc1_ack = PHYS_RD32(TT_ETH_CREDIT_ADDR + 4u);
                if (seq_lt(fwd_freed, peer_vc1_ack) && noc_idle(NOC_FWD_CREDIT_ID)) {
                    PHYS_WR32(TT_ETH_STAGING_ADDR + 16u, peer_vc1_ack);
                    FENCE_L1();
                    noc_write(partner_coord, TT_ETH_FWD_CREDIT_ADDR, TT_ETH_STAGING_ADDR + 16u, 16u, NOC_FWD_CREDIT_ID,
                              NOC_CTRL_WRITE | NOC_CTRL_NONPOSTED);
                    fwd_freed = peer_vc1_ack;
                }
            }
        } else {
            // Wait for final TXQ & FWD credit write to complete before signaling done.
            while (txq_busy() || !noc_idle(NOC_FWD_CREDIT_ID) || !noc_idle(NOC_DONE_ID)) {
            }
            const uint32_t elapsed = PHYS_RD32(WALL_CLOCK) - begin_cycle;
            PHYS_WR32(TT_ETH_STAGING_ADDR + 32u, seq);
            PHYS_WR32(TT_ETH_STAGING_ADDR + 36u, elapsed);
            PHYS_WR32(TT_ETH_STAGING_ADDR + 40u, seq);
            FENCE_L1();
            noc_write(done_coord, done_addr, TT_ETH_STAGING_ADDR + 32u, 16u, NOC_DONE_ID,
                      NOC_CTRL_WRITE | NOC_CTRL_NONPOSTED);
            while (!noc_idle(NOC_DONE_ID)) {
            }
        }
        ++seq;
        if (seq == 0u || seq == TT_ETH_STOP) {
            seq = 1u;
        }
    }
}
