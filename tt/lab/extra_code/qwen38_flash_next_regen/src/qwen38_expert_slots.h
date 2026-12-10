// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Expert slot tables (Strata milestone Q-L B1/B2): every routed-expert weight address uses the expert's slot, not its id.
// - One row per model layer (49, the MTP layer included) and per generation (2): a uint16 per expert id, TT_Q38_SLOT_ROW_BYTES a row.
// - Entry: bits 0-13 the slot in the layer's expert region; TT_Q38_SLOT_MISS: the expert is not resident in GDDR6 and is pulled
//   directly from the chip's pinned host-RAM arena (Q-L B2); TT_Q38_SLOT_STAGED: reserved.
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

// Runtime routed-expert count E and top-k K per layer (Q-L B1b): `moe_ek` in every layer descriptor packs E | (K << 16).
// E is a multiple of 64 in [64, 512]; K is in [1, 10]. A zero field (an unfilled test descriptor) means the maxima (512, 10).
// TT_Q38_NUM_EXPERTS / TT_Q38_TOP_K (qwen38_fw.h) stay the compile-time capacities of every array and table.
#define TT_Q38_MIN_EXPERTS 64u
#define TT_Q38_MAX_EXPERTS 512u
#define TT_Q38_MAX_TOP_K 10u

static inline uint32_t q38_pack_moe_ek(uint32_t n_experts, uint32_t top_k) {
    return (n_experts & 0xFFFFu) | ((top_k & 0xFFFFu) << 16);
}

static inline uint32_t q38_moe_n_experts(uint32_t moe_ek) {
    const uint32_t e = moe_ek & 0xFFFFu;
    return (e != 0u) ? e : TT_Q38_MAX_EXPERTS;
}

static inline uint32_t q38_moe_top_k(uint32_t moe_ek) {
    const uint32_t k = moe_ek >> 16;
    return (k != 0u) ? k : TT_Q38_MAX_TOP_K;
}

static inline bool q38_moe_ek_valid(uint32_t n_experts, uint32_t top_k) {
    return n_experts >= TT_Q38_MIN_EXPERTS && n_experts <= TT_Q38_MAX_EXPERTS && (n_experts & 63u) == 0u &&
           top_k >= 1u && top_k <= TT_Q38_MAX_TOP_K;
}

// Per-layer compact routing log exported by Chip 0 Root to DRAM ch 0 for LFU-decay host tier updates (Q-L B2):
//   Header (4 B): uint16_t n_unique, uint16_t n_misses
//   Entries ([n_unique] uint16_t): (cnt << 10) | (was_miss << 9) | orig_eid
//     bits 0..8  : orig_eid in [0..511]
//     bit  9     : was_miss (1 if slot_row[orig_eid] & TT_Q38_SLOT_MISS)
//     bits 10..15: route count in [1..32] (decode always 1)
#define TT_Q38_RLOG_LAYERS 48u
#define TT_Q38_RLOG_STRIDE_SMALL 128u // rows <= 5: 4 + 50*2 = 104 B <= 128 B (6,144 B total)
#define TT_Q38_RLOG_STRIDE_LARGE 704u // rows <= 32: 4 + 320*2 = 644 B <= 704 B (33,792 B total, 64 B aligned)
#define TT_Q38_RLOG_TOTAL_BYTES (TT_Q38_RLOG_LAYERS * TT_Q38_RLOG_STRIDE_LARGE)
#define TT_Q38_PF_HIST_BYTES (TT_Q38_RLOG_LAYERS * 1024u)

static inline uint16_t q38_rlog_pack(uint32_t eid, uint32_t was_miss, uint32_t cnt) {
    const uint32_t c = (cnt > 63u) ? 63u : cnt;
    return uint16_t((c << 10) | ((was_miss & 1u) << 9) | (eid & 0x1FFu));
}

static inline uint32_t q38_rlog_eid(uint16_t entry) { return uint32_t(entry) & 0x1FFu; }
static inline bool q38_rlog_miss(uint16_t entry) { return (uint32_t(entry) & 0x200u) != 0u; }
static inline uint32_t q38_rlog_cnt(uint16_t entry) { return uint32_t(entry) >> 10; }

// DRAM address of the row a command reads (0 when the layer has no table).
static inline uint32_t q38_slot_row_addr(uint32_t tab_addr, uint32_t gen_stride, uint32_t gen) {
    return (tab_addr == 0u) ? 0u : (tab_addr + (gen & 1u) * gen_stride);
}

// Encoded weight slot of expert `e`:
// - Resident (row[e] bit 15 == 0): bits 0..13 = DRAM slot.
// - Missed (row[e] & TT_Q38_SLOT_MISS): returns (TT_Q38_SLOT_MISS | e) so every firmware consumer
//   recovers both miss status (bit 15) and raw expert id `e` (bits 0..13) with 0 extra bytes.
static inline uint32_t q38_slot_of(const uint16_t *row, uint32_t e) {
    const uint32_t v = uint32_t(row[e]);
    return (v & TT_Q38_SLOT_MISS) ? (TT_Q38_SLOT_MISS | e) : (v & TT_Q38_SLOT_MASK);
}

static inline bool q38_slot_is_miss(uint32_t encoded) {
    return (encoded & TT_Q38_SLOT_MISS) != 0u;
}

static inline uint32_t q38_slot_index(uint32_t encoded) {
    return encoded & TT_Q38_SLOT_MASK;
}

// Map n expert ids to their encoded slots in place (decode routes: uint32_t; batch union: uint16_t).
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
