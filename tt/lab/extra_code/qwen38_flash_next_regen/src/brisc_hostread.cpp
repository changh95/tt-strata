// SPDX-FileCopyrightText: 2026 the tt-strata authors
// SPDX-License-Identifier: Apache-2.0

// tt-strata Q-L B0, the device-pull probe's BRISC firmware (layout: hostread.h). On the host's `go` it reads its region of pinned host
// memory into L1 with NoC reads to the PCIe tile, `slots` reads in flight (slot s under transaction id s + 1), and records the AICLK
// cycles from the first read issued to the last one completed. With `verify` it compares every word with the host's pattern before a
// slot is reused. In mode 0 it only reads: no NoC write leaves the core, and the host pins its memory read-only.
// tt-strata Q-L B3 step 1: modes 1 and 2 (hostread.h) write a record into a host buffer pinned device-writable (the host pins it
// without READ_ONLY: FOLL_WRITE, DMA_BIDIRECTIONAL) with non-posted NoC writes to the PCIe tile, the address's high word in
// NOC_RET_ADDR_MID, as brisc.cpp's exchange_across_chips writes a peer's BAR (brisc.cpp:760-790: the writes acked, then a non-posted
// read of the same PCIe target fences them before the sequence word). Every write stays inside the cfg's [lo, hi).
// The NoC read is the one brisc.cpp uses for its PCIe fence read (brisc.cpp:780-784: the address's high word in NOC_TARG_ADDR_MID,
// the PCIe tile in NOC_TARG_ADDR_HI); the init is the Qwen firmware's (qwen38_brisc_mvmul.h:129-150: L1 D$ off, so L1 the NoC wrote
// is read as written; NIU command FIFOs off, so NOC_CMD_CTRL backpressures; the request counters cleared). The wall clock is the
// Blackhole RISC-V debug register pair (tt-metal tensix.h:228-229: reading the low word latches the high word).

#include <stddef.h>
#include <stdint.h>

#include "ckernel_ops.h" // fw.h needs its INSTRUCTION_WORD, as in brisc_mm.cpp
#include "fw.h"
#include "hostread.h"

extern "C" void *memset(void *dst, int v, size_t n) {
    auto *p = (uint8_t *)dst;
    for (size_t i = 0; i < n; ++i) {
        p[i] = uint8_t(v);
    }
    return dst;
}

namespace {

constexpr uint32_t NIU_CFG_0 = 0x100u;
constexpr uint32_t NOC_COUNTER_CLEAR = 0x060u;
constexpr uint32_t NOC_COUNTER_BASE = 0x200u;
constexpr uint32_t NOC_MST_REQS_OUTSTANDING_ID0 = 16u;
constexpr uint32_t NOC_CTRL_RD_NONPOSTED = 0x10u;
constexpr uint32_t NOC_CTRL_WR_NONPOSTED = 0x12u;
constexpr uint32_t NOC_READ_CMD_BUF = 0u;
constexpr uint32_t NOC_WRITE_CMD_BUF = 1u;
constexpr uint32_t ID_WRITE = 1u;  // write mode: record writes
constexpr uint32_t ID_FENCE = 2u;  // write mode: the fence read
constexpr uint32_t FENCE_L1 = TT_HR_RING_ADDR + TT_HR_RING_BYTES - 64u; // the fence read's landing word (beyond any record)
constexpr uint32_t WALL_CLOCK_L = 0xFFB121F0u;
constexpr uint32_t WALL_CLOCK_H = 0xFFB121F8u;

inline void noc_wr(uint32_t offset, uint32_t value) {
    PHYS_WR32(NOC0_BASE + offset, value);
}

inline uint32_t noc_rd(uint32_t offset) {
    return PHYS_RD32(NOC0_BASE + offset);
}

inline uint32_t rd_cmd(uint32_t reg) {
    return NOC_READ_CMD_BUF * NOC_CMD_BUF_OFFSET + reg;
}

inline uint32_t wr_cmd(uint32_t reg) {
    return NOC_WRITE_CMD_BUF * NOC_CMD_BUF_OFFSET + reg;
}

inline uint64_t wall_clock() {
    const uint32_t lo = PHYS_RD32(WALL_CLOCK_L);
    const uint32_t hi = PHYS_RD32(WALL_CLOCK_H);
    return (uint64_t(hi) << 32) | lo;
}

inline uint32_t outstanding(uint32_t id) {
    return noc_rd(NOC_COUNTER_BASE + (NOC_MST_REQS_OUTSTANDING_ID0 + id) * sizeof(uint32_t)) & 0xFFu;
}

void hw_init() {
    __asm__ volatile("fence\n"
                     "li t1, 0x8\n"
                     "csrrs zero, 0x7c0, t1\n"
                     "li t1, 0x2\n"
                     "csrrs zero, 0x7c0, t1\n"
                     "li t1, 0x1\n"
                     "slli t1, t1, 18\n"
                     "fence\n"
                     "csrrs zero, 0x7c0, t1\n"
                     "li t1, 0x2\n"
                     "csrrc zero, 0x7c0, t1\n"
                     "fence\n" ::
                         : "t1", "memory");
    noc_wr(NIU_CFG_0, noc_rd(NIU_CFG_0) & ~(1u << 16));
    noc_wr(NOC_COUNTER_CLEAR, 0xFFFFu);
    while (noc_rd(rd_cmd(NOC_CMD_CTRL))) {
    }
    const uint32_t me = noc_rd(NOC_ID_LOGICAL) & 0xFFFu;
    noc_wr(rd_cmd(NOC_RET_ADDR_MID), 0u);
    noc_wr(rd_cmd(NOC_RET_ADDR_HI), me);
    noc_wr(rd_cmd(NOC_CTRL), NOC_CTRL_RD_NONPOSTED);
    while (noc_rd(wr_cmd(NOC_CMD_CTRL))) {
    }
    noc_wr(wr_cmd(NOC_TARG_ADDR_MID), 0u);
    noc_wr(wr_cmd(NOC_TARG_ADDR_HI), me);
    noc_wr(wr_cmd(NOC_RET_ADDR_MID), 0u);
    noc_wr(wr_cmd(NOC_CTRL), NOC_CTRL_WR_NONPOSTED);
}

// One non-posted NoC write of `size` bytes of L1 at `src` to `addr` behind the PCIe tile (the high word in NOC_RET_ADDR_MID).
void write_async(uint32_t id, uint32_t pcie_coord, uint64_t addr, uint32_t src, uint32_t size) {
    noc_wr(wr_cmd(NOC_TARG_ADDR_LO), src);
    noc_wr(wr_cmd(NOC_RET_ADDR_LO), uint32_t(addr));
    noc_wr(wr_cmd(NOC_RET_ADDR_MID), uint32_t(addr >> 32));
    noc_wr(wr_cmd(NOC_RET_ADDR_HI), pcie_coord);
    noc_wr(wr_cmd(NOC_PACKET_TAG), id << 10);
    noc_wr(wr_cmd(NOC_AT_LEN_BE), size);
    noc_wr(wr_cmd(NOC_CMD_CTRL), 1u);
    while (noc_rd(wr_cmd(NOC_CMD_CTRL))) {
    }
}

void read_async(uint32_t id, uint32_t pcie_coord, uint64_t addr, uint32_t dst, uint32_t size) {
    noc_wr(rd_cmd(NOC_TARG_ADDR_LO), uint32_t(addr));
    noc_wr(rd_cmd(NOC_TARG_ADDR_MID), uint32_t(addr >> 32));
    noc_wr(rd_cmd(NOC_TARG_ADDR_HI), pcie_coord);
    noc_wr(rd_cmd(NOC_RET_ADDR_LO), dst);
    noc_wr(rd_cmd(NOC_PACKET_TAG), id << 10);
    noc_wr(rd_cmd(NOC_AT_LEN_BE), size);
    noc_wr(rd_cmd(NOC_CMD_CTRL), 1u);
    while (noc_rd(rd_cmd(NOC_CMD_CTRL))) {
    }
}

// Words of one completed read against the host's pattern: word w of the region holds (word0 + w) ^ salt.
uint32_t check(uint32_t l1, uint32_t bytes, uint32_t region_word, uint32_t word0, uint32_t salt, uint32_t &first_bad) {
    const volatile uint32_t *w = (const volatile uint32_t *)l1;
    uint32_t errors = 0u;
    for (uint32_t i = 0u; i < bytes / 4u; ++i) {
        if (w[i] != ((word0 + region_word + i) ^ salt)) {
            if (errors == 0u && first_bad == 0xFFFFFFFFu) {
                first_bad = region_word + i;
            }
            ++errors;
        }
    }
    return errors;
}

// Modes 1 and 2: the record [pattern of `bytes`][64-byte trailer] to the host, then (mode 2) the host's partial.
void run_write(volatile TtHostReadCfg &cfg, volatile TtHostReadResult &res, uint32_t go) {
    volatile TtHostWriteResult &wres = *(volatile TtHostWriteResult *)TT_HW_RESULT_ADDR;
    const uint64_t base = (uint64_t(cfg.addr_hi) << 32) | cfg.addr_lo;
    const uint64_t lo = (uint64_t(cfg.lo_hi) << 32) | cfg.lo_lo, hi = (uint64_t(cfg.hi_hi) << 32) | cfg.hi_lo;
    const uint32_t bytes = cfg.bytes, chunk = cfg.read_bytes, word0 = cfg.word0, salt = cfg.salt, pcie_coord = cfg.pcie_coord;
    const uint32_t mode = cfg.mode, in_bytes = cfg.in_bytes;
    const bool valid = bytes % 64u == 0u && bytes != 0u && bytes + TT_HW_TRAILER_BYTES <= TT_HR_RING_BYTES - 64u &&
                       chunk % 64u == 0u && chunk != 0u && chunk <= TT_HR_MAX_READ_BYTES && lo < hi && base >= lo && base < hi &&
                       uint64_t(bytes) + TT_HW_TRAILER_BYTES <= hi - base &&
                       (mode == 1u || (in_bytes % 64u == 0u && in_bytes != 0u && in_bytes <= TT_HW_INBOX_BYTES));
    uint32_t writes = 0u, in_errors = 0u, in_first_bad = 0xFFFFFFFFu;
    uint64_t t0 = 0u, t_fence = 0u, t1 = 0u, t2 = 0u;
    if (valid) {
        volatile uint32_t *src = (volatile uint32_t *)TT_HR_RING_ADDR;
        for (uint32_t i = 0u; i < bytes / 4u; ++i) {
            src[i] = (word0 + i) ^ salt;
        }
        volatile uint32_t *tr = src + bytes / 4u;
        tr[0] = go;
        tr[1] = ~go;
        tr[2] = bytes;
        tr[3] = salt;
        for (uint32_t i = 4u; i < TT_HW_TRAILER_BYTES / 4u; ++i) {
            tr[i] = 0u;
        }
        FENCE();
        t0 = wall_clock();
        for (uint32_t off = 0u; off < bytes; off += chunk) {
            const uint32_t len = bytes - off < chunk ? bytes - off : chunk;
            write_async(ID_WRITE, pcie_coord, base + off, TT_HR_RING_ADDR + off, len);
            ++writes;
        }
        while (outstanding(ID_WRITE)) {
        }
        read_async(ID_FENCE, pcie_coord, base, FENCE_L1, 64u); // PCIe: a read does not pass the posted writes before it
        while (outstanding(ID_FENCE)) {
        }
        t_fence = wall_clock();
        write_async(ID_WRITE, pcie_coord, base + bytes, TT_HR_RING_ADDR + bytes, TT_HW_TRAILER_BYTES);
        ++writes;
        while (outstanding(ID_WRITE)) {
        }
        t1 = wall_clock();
        if (mode == 2u) {
            volatile uint32_t &seq = *(volatile uint32_t *)TT_HW_INBOX_SEQ_ADDR;
            while (seq != go) {
                FENCE();
            }
            t2 = wall_clock();
            FENCE();
            const volatile uint32_t *in = (const volatile uint32_t *)TT_HW_INBOX_ADDR;
            for (uint32_t i = 0u; i < in_bytes / 4u; ++i) {
                if (in[i] != ((i + go) ^ salt ^ 0xA5A5A5A5u)) {
                    if (in_first_bad == 0xFFFFFFFFu) {
                        in_first_bad = i;
                    }
                    ++in_errors;
                }
            }
        }
    } else {
        in_errors = 0xFFFFFFFFu; // a bad config: nothing was written
    }
    wres.rec_cycles = uint32_t(t1 - t0);
    wres.fence_cycles = uint32_t(t_fence - t0);
    wres.rt_cycles = mode == 2u ? uint32_t(t2 - t0) : 0u;
    wres.in_errors = in_errors;
    wres.in_first_bad = in_first_bad;
    wres.writes = writes;
    res.cycles_lo = uint32_t(t1 - t0);
    res.cycles_hi = 0u;
    res.errors = valid ? 0u : 0xFFFFFFFFu;
    res.first_bad = 0xFFFFFFFFu;
    res.reads = 1u;
    res.start_lo = uint32_t(t0);
    res.start_hi = uint32_t(t0 >> 32);
    FENCE();
    res.done = go;
    FENCE();
}

// Mode 3 (tt-strata Q-L C2-0): the region [base, base + bytes) from `slots` chunk buffers, then the trailer (hostread.h).
void run_bulk(volatile TtHostReadCfg &cfg, volatile TtHostReadResult &res, uint32_t go) {
    volatile TtHostWriteResult &wres = *(volatile TtHostWriteResult *)TT_HW_RESULT_ADDR;
    const uint64_t base = (uint64_t(cfg.addr_hi) << 32) | cfg.addr_lo;
    const uint64_t lo = (uint64_t(cfg.lo_hi) << 32) | cfg.lo_lo, hi = (uint64_t(cfg.hi_hi) << 32) | cfg.hi_lo;
    const uint32_t bytes = cfg.bytes, chunk = cfg.read_bytes, slots = cfg.slots, word0 = cfg.word0, salt = cfg.salt;
    const uint32_t pcie_coord = cfg.pcie_coord;
    const uint32_t tr_addr = TT_HR_RING_ADDR + slots * chunk; // the trailer's L1, after the chunk buffers
    const bool valid = chunk % 64u == 0u && chunk != 0u && chunk <= TT_HR_MAX_READ_BYTES && bytes != 0u && bytes % chunk == 0u &&
                       slots >= 1u && slots <= TT_HR_MAX_SLOTS && slots * chunk + TT_HW_TRAILER_BYTES <= TT_HR_RING_BYTES - 64u &&
                       lo < hi && base >= lo && base < hi && uint64_t(bytes) + TT_HW_TRAILER_BYTES <= hi - base;
    uint32_t writes = 0u;
    uint64_t t0 = 0u, t_fence = 0u, t1 = 0u;
    if (valid) {
        for (uint32_t s = 0u; s < slots; ++s) {
            volatile uint32_t *w = (volatile uint32_t *)(TT_HR_RING_ADDR + s * chunk);
            for (uint32_t i = 2u; i < chunk / 4u; ++i) {
                w[i] = salt ^ (i * 0x9E3779B1u);
            }
        }
        volatile uint32_t *tr = (volatile uint32_t *)tr_addr;
        tr[0] = go;
        tr[1] = ~go;
        tr[2] = bytes;
        tr[3] = salt;
        for (uint32_t i = 4u; i < TT_HW_TRAILER_BYTES / 4u; ++i) {
            tr[i] = 0u;
        }
        FENCE();
        t0 = wall_clock();
        const uint32_t n = bytes / chunk;
        for (uint32_t k = 0u; k < n; ++k) {
            const uint32_t s = k % slots;
            if (k >= slots) {
                while (outstanding(s + 1u)) { // the slot's previous chunk has left L1 (acked)
                }
            }
            volatile uint32_t *w = (volatile uint32_t *)(TT_HR_RING_ADDR + s * chunk);
            w[0] = word0 + k;
            w[1] = ~(word0 + k);
            FENCE();
            write_async(s + 1u, pcie_coord, base + uint64_t(k) * chunk, TT_HR_RING_ADDR + s * chunk, chunk);
            ++writes;
        }
        for (uint32_t s = 0u; s < slots; ++s) {
            while (outstanding(s + 1u)) {
            }
        }
        read_async(ID_FENCE, pcie_coord, base, FENCE_L1, 64u); // PCIe: a read does not pass the posted writes before it
        while (outstanding(ID_FENCE)) {
        }
        t_fence = wall_clock();
        write_async(ID_WRITE, pcie_coord, base + bytes, tr_addr, TT_HW_TRAILER_BYTES);
        ++writes;
        while (outstanding(ID_WRITE)) {
        }
        t1 = wall_clock();
    }
    wres.rec_cycles = uint32_t(t1 - t0);
    wres.fence_cycles = uint32_t(t_fence - t0);
    wres.rt_cycles = 0u;
    wres.in_errors = valid ? 0u : 0xFFFFFFFFu;
    wres.in_first_bad = 0xFFFFFFFFu;
    wres.writes = writes;
    res.cycles_lo = uint32_t(t1 - t0);
    res.cycles_hi = uint32_t((t1 - t0) >> 32);
    res.errors = valid ? 0u : 0xFFFFFFFFu;
    res.first_bad = 0xFFFFFFFFu;
    res.reads = writes;
    res.start_lo = uint32_t(t0);
    res.start_hi = uint32_t(t0 >> 32);
    FENCE();
    res.done = go;
    FENCE();
}

} // namespace

extern "C" void brisc_main() {
    hw_init();
    volatile TtHostReadCfg &cfg = *(volatile TtHostReadCfg *)TT_HR_CFG_ADDR;
    volatile TtHostReadResult &res = *(volatile TtHostReadResult *)TT_HR_RESULT_ADDR;
    uint32_t last = 0u; // the host zeroes the config before it releases the core, and its first go is 1: no start race
    for (;;) {
        uint32_t go;
        // go 0 never starts a run: the host posts 1, 2, ... (skipping 0), so a config block written with go = 0 cannot start one.
        while ((go = cfg.go) == last || go == 0u) {
            FENCE();
        }
        last = go;
        FENCE();
        if (cfg.mode == 1u || cfg.mode == 2u) {
            run_write(cfg, res, go);
            continue;
        }
        if (cfg.mode == 3u) {
            run_bulk(cfg, res, go);
            continue;
        }
        const uint64_t base = (uint64_t(cfg.addr_hi) << 32) | cfg.addr_lo;
        const uint64_t lo = (uint64_t(cfg.lo_hi) << 32) | cfg.lo_lo, hi = (uint64_t(cfg.hi_hi) << 32) | cfg.hi_lo;
        const uint32_t bytes = cfg.bytes, read_bytes = cfg.read_bytes, slots = cfg.slots, verify = cfg.verify;
        const uint32_t word0 = cfg.word0, salt = cfg.salt, pcie_coord = cfg.pcie_coord;
        uint32_t errors = 0u, first_bad = 0xFFFFFFFFu, reads = 0u;
        const bool valid = bytes % 64u == 0u && read_bytes % 64u == 0u && read_bytes && read_bytes <= TT_HR_MAX_READ_BYTES &&
                           slots >= 1u && slots <= TT_HR_MAX_SLOTS && slots * read_bytes <= TT_HR_RING_BYTES && lo < hi &&
                           base >= lo && base <= hi && bytes <= hi - base;
        uint64_t t0 = 0u, t1 = 0u;
        if (valid) {
            uint32_t slot_off[TT_HR_MAX_SLOTS];
            uint32_t slot_len[TT_HR_MAX_SLOTS];
            const uint32_t n = (bytes + read_bytes - 1u) / read_bytes;
            t0 = wall_clock();
            // Step i retires read i - slots (its slot is reused next) and issues read i.
            for (uint32_t i = 0u; i < n + slots; ++i) {
                if (i >= slots && i - slots < n) {
                    const uint32_t s = (i - slots) % slots;
                    while (outstanding(s + 1u)) {
                    }
                    if (verify) {
                        errors += check(TT_HR_RING_ADDR + s * read_bytes, slot_len[s], slot_off[s] / 4u, word0, salt, first_bad);
                    }
                }
                if (i < n) {
                    const uint32_t s = i % slots;
                    const uint32_t off = i * read_bytes;
                    const uint32_t len = bytes - off < read_bytes ? bytes - off : read_bytes;
                    slot_off[s] = off;
                    slot_len[s] = len;
                    read_async(s + 1u, pcie_coord, base + off, TT_HR_RING_ADDR + s * read_bytes, len);
                    ++reads;
                }
            }
            t1 = wall_clock();
        } else {
            errors = 0xFFFFFFFFu; // a bad config: the host reports it, nothing was read
        }
        res.cycles_lo = uint32_t(t1 - t0);
        res.cycles_hi = uint32_t((t1 - t0) >> 32);
        res.errors = errors;
        res.first_bad = first_bad;
        res.reads = reads;
        res.start_lo = uint32_t(t0);
        res.start_hi = uint32_t(t0 >> 32);
        FENCE();
        res.done = go;
        FENCE();
    }
}
