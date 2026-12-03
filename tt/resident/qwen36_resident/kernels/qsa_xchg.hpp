// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// tt-strata P1 R4.3d: the chip-split selection's exchange between the attention leaders, through the hubs (mlp_hub.cpp qsa_phase,
// attn_leader_writer.cpp qsa_select). From kCsMinBlocks complete blocks (and with named arg qsa_cs) each chip scores a quarter of the
// compressed tile rows; per QSA layer three rounds: the leader writes its chip's entry into its hub's buffer (round k, chip c at
// (k kChips + c) kXE words) and counts the hub's word kXCnt + kChips; the hub sends the entry to the other hubs (one fabric packet each
// way: the write and a count on the receiver's word kXCnt + c), waits for theirs, writes the round's four entries into the leader's
// receive area and counts its semaphore sem_selx. Entries: round 1 [n, n x (bin << 16 | count)] (the chip's high-byte histogram),
// round 2 [n, the chip's count above B1, n x (bin << 16 | count)] (its low bytes within B1), round 3 [m, the chip's m block ids].
#pragma once

#include <cstdint>

namespace qsa_xchg {
constexpr uint32_t kChips = 4;
constexpr uint32_t kXE = 528;  // an entry's words (round 3: 1 + 512 ids; 16 B aligned)
constexpr uint32_t kRounds = 3;
constexpr uint32_t kXCnt = kRounds * kChips * kXE;  // the hub's count words: per sending chip, then the leader's
constexpr uint32_t kXWords = kXCnt + 64;            // the hub's buffer (+ 16: the probe's status words at kXStat; + 32: kXTok)
// (the token state's 64 B read lands in a 64 B-aligned slot from word kXTok: Blackhole's DRAM reads keep the source's offset modulo
// NOC_DRAM_READ_ALIGNMENT_BYTES = 64 (noc_parameters.h:379); the first R4.3d read went to kXCnt + 8, 32 B off, and read garbage:
// the hubs computed complete = 0 and never ran the split while the leaders did — the hang, hp-qsa 2026-12-03)
constexpr uint32_t kXTok = kXCnt + 32;
// chip-split from more complete blocks than this (P1 R7 (b): model.py sets the define QSA_CS_MIN_BLOCKS, from RESIDENT_QSA_CS_MIN_BLOCKS,
// only when it is not 8192 — the default builds compile as before)
#ifndef QSA_CS_MIN_BLOCKS
#define QSA_CS_MIN_BLOCKS 8192
#endif
constexpr uint32_t kCsMinBlocks = QSA_CS_MIN_BLOCKS;
// (hang probe, named arg qsa_cs_probe: every exchange wait bounded by kProbeTicks of the wall clock (~19 ms: a 0.749 ns tick), the hub's
// fabric slot waits too; a wait that runs out records its status (the first failure of the run is kept: the host zeroes the
// buffers once, the kernels never clear them) and drops the chip-split for the rest of the launch (the step completes, its output
// is wrong). Hub (kXStat ..): 0 launches with the split on, 1 phases entered, 2 rounds done, 3 the failed wait: 1 + 16 k + (0 its
// leader's entry | 1 + c peer c's | 8 + dir a fabric slot), 4 its count seen (or the free slots), 5 wanted, 6..9 the peers' counts
// then, 10 its leader's, 11 the launch (word 0) of the failure, 12 it, 13 complete. Leader (kSelLeadWords ..): 0 launches with the
// split on, 1 rounds done, 2 the failed round + 1, 3 sem_selx seen, 4 wanted, 5 it, 6 the launch of the failure, 7 complete)
constexpr uint32_t kXStat = kXCnt + 16, kLeadStat = 16;
constexpr uint32_t kProbeTicks = 25000000;
template <bool kProbe, typename Conn>
FORCE_INLINE bool probe_slot(Conn& conn) {  // (perform_payload_send's wait_for_empty_write_slot, edm_fabric_worker_adapters.hpp:322)
    if constexpr (!kProbe) {
        return true;
    } else {
        volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
        const uint32_t t0 = *clk;
        do {
            invalidate_l1_cache();
            if (conn.edm_has_space_for_packet()) {  // (edm_fabric_worker_adapters.hpp:318)
                return true;
            }
        } while (*clk - t0 < kProbeTicks);
        return false;
    }
}
template <bool kProbe>
FORCE_INLINE bool probe_wait(volatile tt_l1_ptr uint32_t* a, uint32_t v) {
    if constexpr (!kProbe) {
        noc_semaphore_wait_min(a, v);
        return true;
    } else {
        volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
        const uint32_t t0 = *clk;
        do {
            invalidate_l1_cache();
            if (*a >= v) {
                return true;
            }
        } while (*clk - t0 < kProbeTicks);
        return false;
    }
}
}  // namespace qsa_xchg
