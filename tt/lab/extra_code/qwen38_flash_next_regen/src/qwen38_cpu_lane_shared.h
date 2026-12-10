// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// tt-strata Q-L B3: the CPU expert lane's selection rule, shared by the batch_mtp firmware (qwen38_bm_moe_rtr.h) and the
// host (qwen38_cpu_lane.h, its CPU tests), so the host can predict and check exactly which experts a layer hands over.
//
// Per layer a 128 B lane row (TT_BM_LANE_ROW_BYTES): pick[n] (n = 0..63) = how many of the layer's n misses the device
// pulls (B2); the rest go to the CPU. force[64] = a 512-bit mask of experts that always go to the CPU (the plumbing check
// forces a fixed set at 100% residency).
#pragma once

#include <stdint.h>

#define Q38_LANE_PICK_ENTRIES 64u
#define Q38_LANE_FORCE_OFF 64u

// me[nm] / mc[nm]: the layer's misses (forced experts excluded) in ascending expert id order with their route counts
// (1..32); fe[nf]: the forced experts; nu_total: unique experts in the union before the split; cap: the most CPU experts a
// layer takes. Writes the CPU experts to cpu[] and returns their count: the forced ones first, then the misses with the
// FEWEST routes, as many as are left over when the device pulls pick[nm] of them (count ascending; within a count, the
// highest expert ids first). At least one expert always stays on the device.
static inline uint32_t q38_lane_pick_cpu(const uint16_t *me, const uint8_t *mc, uint32_t nm, const uint16_t *fe,
                                         uint32_t nf, uint32_t nu_total, const uint8_t *lane_row, uint32_t cap,
                                         uint16_t *cpu) {
    if (nu_total == 0u) return 0u;
    if (cap > nu_total - 1u) cap = nu_total - 1u;
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < nf && n < cap; ++i) cpu[n++] = fe[i];
    const uint32_t pull = lane_row[(nm < Q38_LANE_PICK_ENTRIES - 1u) ? nm : (Q38_LANE_PICK_ENTRIES - 1u)];
    uint32_t need = (nm > pull) ? (nm - pull) : 0u;
    for (uint32_t c = 1u; c <= 32u && need != 0u && n < cap; ++c)
        for (uint32_t i = nm; i-- > 0u && need != 0u && n < cap;)
            if (mc[i] == c) {
                cpu[n++] = me[i];
                --need;
            }
    return n;
}

static inline bool q38_lane_forced(const uint8_t *lane_row, uint32_t e) {
    return ((lane_row[Q38_LANE_FORCE_OFF + (e >> 3)] >> (e & 7u)) & 1u) != 0u;
}
