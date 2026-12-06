// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared protocol constants and structs for QB2 4-chip 2-link bidirectional ERISC1 ring all-gather.
#pragma once

#include <stdint.h>

#define TT_QB2_CHIPS 4u
#define TT_QB2_ETH_LINKS 2u
#define TT_QB2_ETH_LANES 4u // 2 CW (dir=0, link=0..1) + 2 CCW (dir=1, link=0..1)
#define TT_ETH_COORD(channel) ((20u + (channel)) | (25u << 6))

#define TT_ETH_FW_ADDR 0x60000u
#define TT_ETH_CONFIG_ADDR 0x5F000u
#define TT_ETH_TRIGGER_ADDR 0x5E000u
#define TT_ETH_CREDIT_ADDR 0x5E040u     // peer's freed RX count (written over ETH)
#define TT_ETH_FWD_CREDIT_ADDR 0x5E050u // partner's freed FWD count (written over NoC 1)
#define TT_ETH_STAGING_ADDR 0x5E080u    // staging lines for ETH credit / NoC done writes
#define TT_ETH_FLAGS_BYTES 0x100u

#define TT_ETH_CHUNK_MAX 13696u // 6 even chunks for 81920 B (5x13696 + 13440), zero 320B tail, <=16 KB single transfer!
#define TT_ETH_SLOT_STRIDE 13760u // 13696 + 64B trailer (64B aligned, 26 slots = 357760 B <= 368640 B!)
#define TT_ETH_TX_SLOTS 6u
#define TT_ETH_RX0_SLOTS 6u // VC0: Hop-1 local packets (6 == n0 -> zero Phase 0 stalls, 1:1 NoC IDs!)
#define TT_ETH_RX1_SLOTS 6u // VC1: Hop-2 forwarded packets (6 == n0 -> zero VC1 credit stalls, 1:1 NoC IDs!)
#define TT_ETH_FWD_SLOTS 8u // Partner-forwarded Hop-2 staging slots (6 in-flight + 2 drain margin -> zero FWD stalls!)

#define TT_ETH_TX_ADDR 0x4000u
#define TT_ETH_RX0_ADDR (TT_ETH_TX_ADDR + TT_ETH_TX_SLOTS * TT_ETH_SLOT_STRIDE)
#define TT_ETH_RX1_ADDR (TT_ETH_RX0_ADDR + TT_ETH_RX0_SLOTS * TT_ETH_SLOT_STRIDE)
#define TT_ETH_FWD_ADDR (TT_ETH_RX1_ADDR + TT_ETH_RX1_SLOTS * TT_ETH_SLOT_STRIDE)
#define TT_ETH_RX_FWD_BYTES ((TT_ETH_RX0_SLOTS + TT_ETH_RX1_SLOTS + TT_ETH_FWD_SLOTS) * TT_ETH_SLOT_STRIDE)
#define TT_ETH_STOP 0xFFFFFFFFu

// Optional mode bits in TtQb2EthTrigger::flags (low 16 bits = repeat count, 0 means 1).
#define TT_ETH_FLAG_STRIPED8 (1u << 16)    // 8-channel striped DRAM All-Gather (q_bytes = 2 * ch_bytes)
#define TT_ETH_FLAG_RS_STRIPED8 (1u << 17) // 8-channel striped DRAM Reduce-Scatter (q_bytes = ch_bytes per shard)
#define TT_ETH_FLAG_L1_QUAD (1u << 18)     // 4-quadrant L1 All-Gather: my_q_fwd on src_coord, my_q_other on dst_coord
#define TT_ETH_FLAG_HOP1_NOTIFY (1u << 19) // Notify done_addr + 8u (8B-aligned src+dst) when Hop-1 RX0 writes commit

static_assert(TT_ETH_FWD_ADDR + TT_ETH_FWD_SLOTS * TT_ETH_SLOT_STRIDE <= TT_ETH_TRIGGER_ADDR);
static_assert(TT_ETH_TRIGGER_ADDR + TT_ETH_FLAGS_BYTES <= TT_ETH_CONFIG_ADDR);

// Per-ERISC static configuration written by host before releasing ERISC1 from reset.
struct TtQb2EthConfig {
    uint32_t ring_index;     // 0..3
    uint32_t peer_index;     // (ring_index + 1) % 4 if dir==0 else (ring_index + 3) % 4
    uint32_t opp_index;      // (ring_index + 2) % 4
    uint32_t dir;            // 0 = CW, 1 = CCW
    uint32_t link;           // 0 or 1
    uint32_t partner_coord;  // same-chip partner ERISC NoC coord (cw[link] <-> ccw[link])
    uint32_t done_coord;     // local Tensix lead coord to notify on completion
    uint32_t done_addr;      // L1 address at done_coord where this ERISC writes {seq, cycles}
    uint32_t stopped;        // set to 1 by ERISC1 upon TT_ETH_STOP
    uint32_t dram_coords[8]; // NoC 1 coordinates for all 8 DRAM channels (endpoint 1)
    uint32_t reserved[3];
};
static_assert(sizeof(TtQb2EthConfig) == 80u);

// Per-collective trigger written to TT_ETH_TRIGGER_ADDR on all 4 ERISCs (seq written last).
struct TtQb2EthTrigger {
    uint32_t seq;        // 1, 2, 3, ... or TT_ETH_STOP
    uint32_t q_bytes;    // quarter size Q = total_bytes / 4 (multiple of 64 B)
    uint32_t src_coord;  // local source NoC coord (Tensix L1 or DRAM)
    uint32_t src_addr;   // source base address for this chip's [0..4Q)
    uint32_t dst_coord;  // local destination NoC coord (Tensix L1 or DRAM)
    uint32_t dst_base;   // destination base: chip c lands at dst_base + c * dst_stride
    uint32_t dst_stride; // per-chip stride (>= 4Q)
    uint32_t flags;      // 0
};
static_assert(sizeof(TtQb2EthTrigger) == 32u);

// Completion slots on local Tensix lead (4 ERISCs x 16 bytes = 64 bytes).
#define TT_L1_ETH_DONE_ADDR 0x6200u
static_assert(TT_L1_ETH_DONE_ADDR + TT_QB2_ETH_LANES * 16u <= 0x6300u);
