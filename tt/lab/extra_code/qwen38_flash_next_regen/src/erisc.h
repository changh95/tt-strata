// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// ERISC1 helpers for Blackhole Ethernet tiles (ETH TXQ0 + NoC 1 only; ERISC0 owns NoC 0).
#pragma once

#include <cstdint>

#include "ckernel_ops.h"
#include "fw.h"

#define ETH_TXQ0 0xFFB90000u
#define ETH_TXQ_CMD 0x4u
#define ETH_TXQ_STATUS 0x8u
#define ETH_TXQ_TRANSFER_START_ADDR 0x14u
#define ETH_TXQ_TRANSFER_SIZE_BYTES 0x18u
#define ETH_TXQ_DEST_ADDR 0x1Cu
#define ETH_TXQ_CMD_START_DATA 0x2u

#define NOC1_BASE 0xFFB30000u
#define NOC_COUNTER_BASE 0x200u
#define NOC_MST_REQS_OUTSTANDING_ID0 16u
#define NOC_READ_BUF 0u
#define NOC_WRITE_BUF 1u
#define WALL_CLOCK 0xFFB121F0u

#define NOC_CTRL_READ 0x10u
#define NOC_CTRL_WRITE (0x02u | 0x80u | (1u << 13)) // Static VC 1.
#define NOC_CTRL_NONPOSTED 0x10u

// Reading CMD before STATUS spaces out successive polls of the ongoing bit (BH-55).
static inline bool txq_busy() {
    PHYS_RD32(ETH_TXQ0 + ETH_TXQ_CMD);
    return (PHYS_RD32(ETH_TXQ0 + ETH_TXQ_STATUS) >> 16) & 1u;
}

static inline void eth_wait_txq() {
    while (txq_busy()) {
    }
}

// Remote L1 at `dst` receives local [src, src + bytes); transfers on TXQ0 arrive in order.
static inline void eth_send(uint32_t src, uint32_t dst, uint32_t bytes) {
    eth_wait_txq();
    PHYS_WR32(ETH_TXQ0 + ETH_TXQ_TRANSFER_START_ADDR, src);
    PHYS_WR32(ETH_TXQ0 + ETH_TXQ_DEST_ADDR, dst);
    PHYS_WR32(ETH_TXQ0 + ETH_TXQ_TRANSFER_SIZE_BYTES, bytes);
    PHYS_WR32(ETH_TXQ0 + ETH_TXQ_CMD, ETH_TXQ_CMD_START_DATA);
}

static inline void noc1_wr(uint32_t buf, uint32_t reg, uint32_t value) {
    PHYS_WR32(NOC1_BASE + buf * NOC_CMD_BUF_OFFSET + reg, value);
}

static inline void noc_wait_accepted(uint32_t buf) {
    while (PHYS_RD32(NOC1_BASE + buf * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
    }
}

static inline uint32_t noc_status(uint32_t counter) {
    return PHYS_RD32(NOC1_BASE + NOC_COUNTER_BASE + counter * 4u);
}

static inline bool noc_idle(uint32_t id) {
    return !(noc_status(NOC_MST_REQS_OUTSTANDING_ID0 + id) & 0xFFu);
}

static inline uint32_t local_coord() {
    return PHYS_RD32(NOC1_BASE + NOC_ID_LOGICAL) & 0xFFFu;
}

static inline void noc_read(uint32_t coord, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t id) {
    noc_wait_accepted(NOC_READ_BUF);
    noc1_wr(NOC_READ_BUF, NOC_CTRL, NOC_CTRL_READ);
    noc1_wr(NOC_READ_BUF, NOC_TARG_ADDR_LO, src);
    noc1_wr(NOC_READ_BUF, NOC_TARG_ADDR_MID, 0u);
    noc1_wr(NOC_READ_BUF, NOC_TARG_ADDR_HI, coord);
    noc1_wr(NOC_READ_BUF, NOC_RET_ADDR_LO, dst);
    noc1_wr(NOC_READ_BUF, NOC_RET_ADDR_MID, 0u);
    noc1_wr(NOC_READ_BUF, NOC_RET_ADDR_HI, local_coord());
    noc1_wr(NOC_READ_BUF, NOC_PACKET_TAG, id << 10);
    noc1_wr(NOC_READ_BUF, NOC_AT_LEN_BE, bytes);
    noc1_wr(NOC_READ_BUF, NOC_CMD_CTRL, 1u);
    noc_wait_accepted(NOC_READ_BUF);
}

static inline void noc_write(uint32_t coord, uint32_t dst, uint32_t src, uint32_t bytes, uint32_t id, uint32_t ctrl) {
    noc_wait_accepted(NOC_WRITE_BUF);
    noc1_wr(NOC_WRITE_BUF, NOC_CTRL, ctrl);
    noc1_wr(NOC_WRITE_BUF, NOC_TARG_ADDR_LO, src);
    noc1_wr(NOC_WRITE_BUF, NOC_TARG_ADDR_MID, 0u);
    noc1_wr(NOC_WRITE_BUF, NOC_TARG_ADDR_HI, local_coord());
    noc1_wr(NOC_WRITE_BUF, NOC_RET_ADDR_LO, dst);
    noc1_wr(NOC_WRITE_BUF, NOC_RET_ADDR_MID, 0u);
    noc1_wr(NOC_WRITE_BUF, NOC_RET_ADDR_HI, coord);
    noc1_wr(NOC_WRITE_BUF, NOC_PACKET_TAG, id << 10);
    noc1_wr(NOC_WRITE_BUF, NOC_AT_LEN_BE, bytes);
    noc1_wr(NOC_WRITE_BUF, NOC_CMD_CTRL, 1u);
    noc_wait_accepted(NOC_WRITE_BUF);
}
