// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Expert slot tables (Strata milestone Q-L B1): every routed-expert weight address uses the expert's slot, not its id.
// - One row per model layer (49, the MTP layer included) and per generation (2): a uint16 per expert id, TT_Q38_SLOT_ROW_BYTES a row.
// - Entry: bits 0-13 the slot in the layer's expert region; TT_Q38_SLOT_MISS: the expert is not resident (B2 serves misses;
//   B1 never writes one); TT_Q38_SLOT_STAGED: reserved for B2.
// - The rows live in DRAM channel 0, the same bytes on every chip. A layer descriptor holds generation 0's row
//   (`moe_slot_tab_addr`, 0 = no table: slot = expert id) and the distance to generation 1's (`moe_slot_gen_stride`); each command
//   names the generation (`expert_gen`), so one command reads one consistent table.
// - Routes, unions, histograms, tasks and every sum stay keyed by expert id; only the weight reads use the slot.
// This header is shared by the three serving firmware images and the host (C++ only, no library).
#pragma once

#include <stdint.h>

#define TT_Q38_SLOT_ROW_ENTRIES 512u // the largest expert count (TT_Q38_NUM_EXPERTS)
#define TT_Q38_SLOT_ROW_BYTES 1024u
#define TT_Q38_SLOT_MASK 0x3FFFu
#define TT_Q38_SLOT_STAGED 0x4000u
#define TT_Q38_SLOT_MISS 0x8000u

// DRAM address of the row a command reads (0 when the layer has no table).
static inline uint32_t q38_slot_row_addr(uint32_t tab_addr, uint32_t gen_stride, uint32_t gen) {
    return (tab_addr == 0u) ? 0u : (tab_addr + (gen & 1u) * gen_stride);
}

// The weight slot of expert `e` (B1: every expert is resident, so the miss bit is never set).
static inline uint32_t q38_slot_of(const uint16_t *row, uint32_t e) {
    return uint32_t(row[e]) & TT_Q38_SLOT_MASK;
}

// Map n expert ids to their slots in place (decode routes: uint32_t; batch union: uint16_t).
template <typename T> static inline void q38_map_slots(T *ids, uint32_t n, const uint16_t *row) {
    for (uint32_t i = 0u; i < n; ++i) {
        ids[i] = T(q38_slot_of(row, uint32_t(ids[i])));
    }
}

// The identity row (prefill fills its meta copy with it when a layer has no table).
static inline void q38_slot_row_identity(uint16_t *row) {
    for (uint32_t e = 0u; e < TT_Q38_SLOT_ROW_ENTRIES; ++e) {
        row[e] = uint16_t(e);
    }
}
