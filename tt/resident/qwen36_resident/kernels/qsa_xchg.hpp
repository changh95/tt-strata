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
constexpr uint32_t kXWords = kXCnt + 16;            // the hub's buffer
constexpr uint32_t kCsMinBlocks = 8192;             // chip-split from more complete blocks than this
}  // namespace qsa_xchg
