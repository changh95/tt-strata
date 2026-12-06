// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared on-chip DRAM firmware switcher contract (`~1.5 ms` switching across Track 1/2/3!).
// Lives strictly in [0x028700 .. 0x029000) inside the 4 KB CONFIG page — 100% disjoint from
// [0x00000..0x28000) firmware, [0x028000..0x028600) PfConfig/BmConfig/DecConfig, and [0x029000..) LAYERS!
#pragma once

#include <stdint.h>

#define TT_UNI_OP_SWITCH_IMAGE 0xFFFFFFFEu
#define TT_UNI_SWITCH_DESC_ADDR 0x028700u   // 64 B: UniSwitchDesc broadcast from Root to all cores
#define TT_UNI_SWITCH_BARR_ADDR 0x0287C0u   // 16 B: Root atomic barrier counter (non-root arrival)
#define TT_UNI_SWITCH_DONE_ADDR 0x0287F0u   // 16 B: Root completion sentinel polled by host
#define TT_UNI_SWITCH_STUB_ADDR 0x028800u   // 2 KB [0x028800..0x029000): resident DRAM image loader stub
#define TT_UNI_SWITCH_STUB_MAX_BYTES 0x0800u

struct UniSwitchDesc {
    uint32_t done_seq;          // non-zero completion token written to TT_UNI_SWITCH_DONE_ADDR
    uint32_t fw_dram_addr;      // DRAM ch 0 address of target BRISC binary (64B aligned)
    uint32_t fw_bytes;          // target BRISC binary length (4B padded, <= 0x28000)
    uint32_t bss_bytes;         // bytes to zero immediately after fw_bytes (4B aligned)
    uint32_t cfg_dram_addr;     // DRAM ch 0 address of target per-core configs array [num_cores][cfg_bytes]
    uint32_t cfg_bytes;         // bytes per core config (<= 0x600)
    uint32_t sync_zero_addr;    // L1 sync region to zero on all cores
    uint32_t sync_zero_bytes;   // bytes to zero at sync_zero_addr (4B aligned)
    uint32_t root_zero_addr;    // optional L1 region to zero on Root only (e.g. P2P RX banks)
    uint32_t root_zero_bytes;   // bytes to zero at root_zero_addr (4B aligned)
    uint32_t root_u32_zero_addr;// optional single u32 to zero on Root (e.g. PLE_SEQ_ADDR)
    uint32_t pad[5];
};
static_assert(sizeof(UniSwitchDesc) == 64u);
