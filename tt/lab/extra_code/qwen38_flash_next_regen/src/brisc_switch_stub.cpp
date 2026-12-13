// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Resident on-chip DRAM firmware switcher stub (`@ 0x028800`, `< 700 B`, zero globals, zero `.bss`!).
// Hardware-coord indexed (`slot = (y - 2) * 18 + x`) so `prefill <-> batch_mtp <-> decode` switches are 100%
// independent of per-image `core_idx` ordering, and 2-phase barrier guarantees every core finishes before reset!
#include <stdint.h>

#include "qwen38_switch_fw.h"

#define S_RD32(a) (*(volatile uint32_t *)(a))
#define S_WR32(a, v) do { *(volatile uint32_t *)(a) = (v); } while (0)
#define S_FENCE() __asm__ volatile("fence rw, rw" ::: "memory")
// tt-strata Q-L U1-1: fw.h's FENCE_L1, inline (the stub has its own 2 KB budget): the flag word is in L1 before the mcast reads it.
#define S_FENCE_L1()                                                                                                   \
    do {                                                                                                               \
        uint32_t fence_l1_word;                                                                                        \
        __asm__ volatile("fence rw, rw\n\tlw %0, 0(x0)\n\taddi x0, %0, 0" : "=&r"(fence_l1_word) : : "memory");        \
    } while (0)

namespace {

constexpr uint32_t kNoc0 = 0xFFB20000u;
constexpr uint32_t kBufStr = 0x800u;
constexpr uint32_t kTargLo = 0x000u, kTargMid = 0x004u, kTargHi = 0x008u;
constexpr uint32_t kRetLo = 0x00Cu, kRetMid = 0x010u, kRetHi = 0x014u;
constexpr uint32_t kTag = 0x018u, kCtrl = 0x01Cu, kLen = 0x020u, kAtData = 0x028u, kCmdCtrl = 0x040u;
constexpr uint32_t kIdLog = 0x148u, kOutId = 0x240u, kWrSent = 0x280u;

static inline void stub_wait_cmd() {
    while (S_RD32(kNoc0 + 0u * kBufStr + kCmdCtrl) | S_RD32(kNoc0 + 1u * kBufStr + kCmdCtrl) |
           S_RD32(kNoc0 + 2u * kBufStr + kCmdCtrl) | S_RD32(kNoc0 + 3u * kBufStr + kCmdCtrl)) {
    }
}

static inline void stub_read_dram(uint32_t my_noc0, uint32_t dram_coord, uint32_t dram_addr, uint32_t dst_l1,
                                  uint32_t bytes) {
    const uint32_t b = kNoc0 + 0u * kBufStr;
    stub_wait_cmd();
    S_WR32(b + kTargLo, dram_addr);
    S_WR32(b + kTargMid, 0u);
    S_WR32(b + kTargHi, dram_coord);
    S_WR32(b + kRetLo, dst_l1);
    S_WR32(b + kRetMid, 0u);
    S_WR32(b + kRetHi, my_noc0);
    S_WR32(b + kTag, 15u << 10);
    S_WR32(b + kCtrl, 0x10u | 0x80u);
    S_WR32(b + kLen, bytes);
    S_WR32(b + kCmdCtrl, 1u);
    while (S_RD32(b + kCmdCtrl)) {
    }
    while ((S_RD32(kNoc0 + kOutId + 15u * 4u) & 0xFFu) != 0u) {
    }
    S_FENCE();
}

static inline void stub_zero_u32(uint32_t addr, uint32_t bytes) {
    auto *p = (volatile uint32_t *)addr;
    const uint32_t n = bytes >> 2;
    for (uint32_t i = 0u; i < n; ++i) {
        p[i] = 0u;
    }
}

static inline void stub_mcast_setup(uint32_t my_noc0) {
    const uint32_t b = kNoc0 + 3u * kBufStr;
    stub_wait_cmd();
    S_WR32(b + kCtrl, 0x2u | 0x20u | 0x80u | (4u << 13));
    S_WR32(b + kTag, 14u << 10);
    S_WR32(b + kTargMid, 0u);
    S_WR32(b + kTargHi, my_noc0);
    S_WR32(b + kRetMid, 0u);
}

static inline void stub_mcast_send(uint32_t rect, uint32_t src_dst_l1, uint32_t bytes) {
    if (rect == 0u || bytes == 0u) {
        return;
    }
    const uint32_t b = kNoc0 + 3u * kBufStr;
    stub_wait_cmd();
    S_WR32(b + kTargLo, src_dst_l1);
    S_WR32(b + kRetLo, src_dst_l1);
    S_WR32(b + kRetHi, rect);
    S_WR32(b + kLen, bytes);
    S_WR32(b + kCmdCtrl, 1u);
    while (S_RD32(b + kCmdCtrl)) {
    }
}

static inline void stub_atomic_inc(uint32_t my_noc0, uint32_t dst_coord, uint32_t dst_addr) {
    const uint32_t b = kNoc0 + 2u * kBufStr;
    stub_wait_cmd();
    S_WR32(b + kTargLo, dst_addr);
    S_WR32(b + kTargMid, 0u);
    S_WR32(b + kTargHi, dst_coord);
    S_WR32(b + kRetLo, TT_UNI_SWITCH_DESC_ADDR + 0xB0u);
    S_WR32(b + kRetMid, 0u);
    S_WR32(b + kRetHi, my_noc0);
    S_WR32(b + kTag, 14u << 10);
    S_WR32(b + kCtrl, 0x1u | 0x80u);
    S_WR32(b + kAtData, 1u);
    S_WR32(b + kLen, 0x107Cu | ((dst_addr >> 2) & 3u));
    S_WR32(b + kCmdCtrl, 1u);
    while (S_RD32(b + kCmdCtrl)) {
    }
}

} // namespace

extern "C" [[gnu::section(".text.entry"), gnu::noreturn]] void
switch_stub_entry(uint32_t is_root, uint32_t root_noc0, uint32_t dram_ch0_noc0, uint32_t mcast_r0, uint32_t mcast_r1,
                  uint32_t num_cores) {
    const uint32_t my_noc0 = S_RD32(kNoc0 + kIdLog) & 0xFFFu;
    UniSwitchDesc d;
    const auto *ds = (const volatile uint32_t *)TT_UNI_SWITCH_DESC_ADDR;
    auto *dd = (uint32_t *)&d;
    for (uint32_t i = 0u; i < sizeof(UniSwitchDesc) / 4u; ++i) {
        dd[i] = ds[i];
    }
    const uint32_t x = my_noc0 & 63u, y = (my_noc0 >> 6) & 63u;
    const uint32_t slot = (y - 2u) * 18u + x;

    if (d.cfg_bytes > 0u) {
        stub_read_dram(my_noc0, dram_ch0_noc0, d.cfg_dram_addr + slot * 1024u, 0x028000u, d.cfg_bytes);
    }
    if (d.bss_bytes > 0u) {
        stub_zero_u32(d.fw_bytes, d.bss_bytes);
    }
    if (d.sync_zero_bytes > 0u) {
        stub_zero_u32(d.sync_zero_addr, d.sync_zero_bytes);
    }
    if (is_root) {
        if (d.root_zero_bytes > 0u) {
            stub_zero_u32(d.root_zero_addr, d.root_zero_bytes);
        }
        if (d.root_u32_zero_addr != 0u) {
            *(volatile uint32_t *)d.root_u32_zero_addr = 0u;
        }
    }
    S_FENCE();

    constexpr uint32_t kFlagAddr = TT_UNI_SWITCH_DESC_ADDR + 0xD0u; // 0x0287D0
    if (!is_root) {
        *(volatile uint32_t *)kFlagAddr = 0u;
        S_FENCE();
        stub_atomic_inc(my_noc0, root_noc0, TT_UNI_SWITCH_BARR_ADDR);
        while (*(volatile uint32_t *)kFlagAddr != d.done_seq) {
            S_FENCE();
        }
        stub_atomic_inc(my_noc0, root_noc0, TT_UNI_SWITCH_BARR_ADDR);
        for (;;) {
        }
    }

    volatile uint32_t *barr = (volatile uint32_t *)TT_UNI_SWITCH_BARR_ADDR;
    const uint32_t need = num_cores - 1u;
    while (*barr < need) {
        S_FENCE();
    }
    *barr = 0u;
    S_FENCE();

    stub_mcast_setup(my_noc0);
    for (uint32_t off = 0u; off < d.fw_bytes; off += 16384u) {
        const uint32_t rem = d.fw_bytes - off;
        const uint32_t chunk = (rem < 16384u) ? rem : 16384u;
        stub_read_dram(my_noc0, dram_ch0_noc0, d.fw_dram_addr + off, off, chunk);
        stub_mcast_send(mcast_r0, off, chunk);
        stub_mcast_send(mcast_r1, off, chunk);
    }
    *(volatile uint32_t *)kFlagAddr = d.done_seq;
    S_FENCE_L1();
    stub_mcast_send(mcast_r0, kFlagAddr, 16u);
    stub_mcast_send(mcast_r1, kFlagAddr, 16u);
    while ((S_RD32(kNoc0 + kWrSent + 14u * 4u) & 0xFFu) != 0u) {
    }
    while (*barr < need) {
        S_FENCE();
    }
    *barr = 0u;
    S_FENCE();

    *(volatile uint32_t *)TT_UNI_SWITCH_DONE_ADDR = d.done_seq;
    S_FENCE();
    for (;;) {
    }
}
