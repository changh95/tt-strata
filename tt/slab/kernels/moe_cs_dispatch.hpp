// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 slab MoE on the column-split layout: the dispatch D' (docs/tt/prefill-rp1-slab-moe.md §20.4), the tables and work lists of
// tt/slab/moe_cs.py build_cs from the routing on the device. Plain C++ on uint32 arrays (no tt-metal calls): moe_cs_dispatch.cpp runs it
// on the data-movement RISC-Vs, and tt/tests/test_slab_cs_dispatch.py compiles it on the host and checks it word for word against
// build_cs.
//
// Every pair is local (512 experts, no owner filter) and every chip builds the same lists. Split over cores (moe_cs_dispatch.cpp):
//   worker k (tokens [S k, S k + S)): count_slice -> each prefix core its 64 experts' counts;
//   prefix core p (experts [64 p, 64 p + 64)): prefix_range (the totals, the tiles of the range, per worker the earlier workers'
//     counts) and range_sums (its share of the A' and B' targets' sums) -> the other prefix cores its range's tiles;
//     first_tiles_range (the range's first tiles after the earlier ranges' tiles) -> the builders the totals, first tiles and sums,
//     then each worker its bases (32 first tile + earlier counts);
//   worker k: place_slice (its rows-table entries, grouped into runs of one expert's consecutive rows, and its tokens' token-table
//     words) -> DRAM;
//   builder A' / B': the target from the 8 ranges' sums, gate_up_units_at / down_units_at, sort_units_qkey, lpt_fast, pack_pages;
//     builder C: combine units of 10 planes (every token has its 10 slots), as the packed dispatch's, lpt_fast and pack_pages.
// Everything is integer: 32-bit sums (moe_cs asserts they stay below 2^32) and integer division, so the device equals the host.
#pragma once

#include <stdint.h>

#include "moe_dispatch.hpp"

namespace slab {
namespace cs_dispatch {

using dispatch::Rates;
using dispatch::Unit;
using dispatch::ceil_div;   // (and dispatch::make_unit: the unit's 6 words, as the packed dispatch's)

constexpr uint32_t kExperts = 512;
constexpr uint32_t kTopK = 10;
constexpr uint32_t kRing = 8;
constexpr uint32_t kRanges = 8;                    // prefix cores
constexpr uint32_t kRangeExperts = kExperts / kRanges;   // 64
constexpr uint32_t kCols = 5;                      // a chip's intermediate tiles
constexpr uint32_t kW01Bytes = kRing * 57600;      // an expert's W01 on one chip: 460,800
constexpr uint32_t kW2PieceBytes = 28800;          // a role's W2 piece
constexpr uint32_t kXRowBytes = 5120;
constexpr uint32_t kATileBytes = 2048;
constexpr uint32_t kRoleOutBytes = 640;            // a role's 320 output values of one row, BF16
constexpr uint32_t kBTileDiv = 4;                  // a B' row tile and role: 5 x 10 tile products, a quarter of B's 20 x 10

// ---- workers ------------------------------------------------------------------------------------------------------------------------
// idx: S rows of 10 global expert ids, row t at idx[t * stride + k]; counts[512] = this slice's pairs per expert.
inline void count_slice(const uint16_t* idx, uint32_t stride, uint32_t S, uint32_t* counts) {
    for (uint32_t e = 0; e < kExperts; e++) {
        counts[e] = 0;
    }
    for (uint32_t t = 0; t < S; t++) {
        for (uint32_t k = 0; k < kTopK; k++) {
            counts[idx[t * stride + k]]++;
        }
    }
}

// Places a worker's tokens [t0, t0 + S): for each token in order and each of its slots in order, the pair gets the next row of its
// expert, p = base[e]++; entry (p, token, score bits) appended to rows_out (3 words each); the token's 16 token-table words (10, then
// the rows in slot order, then zeros) in tok_out[(t - t0) * 16 ..]. Returns the number of entries (10 S). A worker's rows of one
// expert are consecutive gathered rows: runs() below groups them for one write each.
inline uint32_t place_slice(const uint16_t* idx, const uint16_t* sbits, uint32_t stride, uint32_t S, uint32_t t0, uint32_t* base,
                            uint32_t* rows_out, uint32_t* tok_out) {
    uint32_t n = 0;
    for (uint32_t t = 0; t < S; t++) {
        uint32_t* tok = tok_out + t * 16;
        tok[0] = kTopK;
        for (uint32_t k = 0; k < kTopK; k++) {
            const uint32_t e = idx[t * stride + k];
            const uint32_t p = base[e]++;
            rows_out[3 * n] = p;
            rows_out[3 * n + 1] = t0 + t;
            rows_out[3 * n + 2] = sbits[t * stride + k];
            n++;
            tok[1 + k] = p;
        }
        for (uint32_t j = 1 + kTopK; j < 16; j++) {
            tok[j] = 0;
        }
    }
    return n;
}

// ---- prefix cores ---------------------------------------------------------------------------------------------------------------------
// Range p's 64 experts from the K workers' slices (worker k's count of expert 64 p + i at slices[k * 64 + i]): totals[i], before[k * 64 +
// i] = the earlier workers' count (sum over j < k), and returns the range's gathered row tiles (sum of ceil(total / 32)).
inline uint32_t prefix_range(const uint32_t* slices, uint32_t K, uint32_t* totals, uint32_t* before) {
    for (uint32_t i = 0; i < kRangeExperts; i++) {
        totals[i] = 0;
    }
    for (uint32_t k = 0; k < K; k++) {
        for (uint32_t i = 0; i < kRangeExperts; i++) {
            before[k * kRangeExperts + i] = totals[i];
            totals[i] += slices[k * kRangeExperts + i];
        }
    }
    uint32_t tiles = 0;
    for (uint32_t i = 0; i < kRangeExperts; i++) {
        tiles += ceil_div(totals[i], 32);
    }
    return tiles;
}

// The range's first tiles: the earlier ranges' tiles (offset), then the range's used experts in order (moe_cs.build_cs; an unused
// expert's first tile is 0, as build_cs's `ft`)
inline void first_tiles_range(const uint32_t* totals, uint32_t offset, uint32_t* first) {
    uint32_t g = offset;
    for (uint32_t i = 0; i < kRangeExperts; i++) {
        first[i] = totals[i] ? g : 0;
        g += ceil_div(totals[i], 32);
    }
}

// ---- builders -------------------------------------------------------------------------------------------------------------------------
// moe_cs.GateUpUnit: (e, g0, mt, 0, 8, nvalid); its bytes and cost
inline uint32_t a_bytes(uint32_t mt, bool x_l1) { return kW01Bytes + (x_l1 ? 0 : mt * 32 * kXRowBytes) + mt * kCols * kATileBytes; }

inline uint32_t a_cost(uint32_t mt, bool x_l1, const Rates& r) {
    const uint32_t read = a_bytes(mt, x_l1) / r.core_bpns, work = mt * kCols * r.a_tile_ns;
    return (read > work ? read : work) + r.unit_ns;
}

// moe_cs.DownUnit: (e, g0, mt, lo, hi, nvalid); its bytes and cost
inline uint32_t b_bytes(uint32_t mt, uint32_t n_roles, uint32_t nvalid, bool wr_valid) {
    return n_roles * kW2PieceBytes + mt * kCols * kATileBytes + n_roles * (wr_valid ? nvalid : mt * 32) * kRoleOutBytes;
}

inline uint32_t b_cost(uint32_t mt, uint32_t n_roles, uint32_t nvalid, bool wr_valid, const Rates& r) {
    const uint32_t read = b_bytes(mt, n_roles, nvalid, wr_valid) / r.core_bpns, work = mt * n_roles * (r.b_tile_ns / kBTileDiv);
    return (read > work ? read : work) + r.unit_ns;
}

// A phase's target (moe_cs.gate_up_units / down_units): max(a core's fair share of the whole units' cost, their DRAM floor) / split_den
inline uint32_t phase_target(uint32_t sum_cost, uint32_t sum_bytes, uint32_t cores, const Rates& r, uint32_t split_den) {
    const uint32_t fair = sum_cost / cores, floor = sum_bytes / r.chip_bpns;
    return (fair > floor ? fair : floor) / split_den;
}

// The sums behind the A' and B' targets over `n` experts' counts: the whole-expert A' units' cost and bytes, the whole-run B' blocks' cost
// and bytes. A prefix core takes its range's (D'2), the builders add the 8 ranges' (integer sums: their order does not matter).
struct Sums {
    uint32_t a_cost, a_bytes, b_cost, b_bytes;
};

inline Sums range_sums(const uint32_t* counts, uint32_t n, const Rates& r, bool x_l1, uint32_t mt_b, bool wr_valid) {
    Sums s = {0, 0, 0, 0};
    for (uint32_t e = 0; e < n; e++) {
        const uint32_t c = counts[e];
        if (!c) {
            continue;
        }
        const uint32_t mt_e = ceil_div(c, 32), parts = ceil_div(mt_e, mt_b);
        s.a_cost += a_cost(mt_e, x_l1, r);
        s.a_bytes += a_bytes(mt_e, x_l1);
        uint32_t row0 = 0;
        for (uint32_t i = 0; i < parts; i++) {
            const uint32_t size = mt_e / parts + (i < mt_e % parts ? 1 : 0);
            const uint32_t left = c - row0, nvalid = size * 32 < left ? size * 32 : left;
            s.b_cost += b_cost(size, kRing, nvalid, wr_valid, r);
            s.b_bytes += b_bytes(size, kRing, nvalid, wr_valid);
            row0 += size * 32;
        }
    }
    return s;
}

// moe_cs.gate_up_units with its target given (phase_target of the A' sums): each used expert's row tiles in near-equal row blocks, the
// fewest whose (largest) block costs at most the target. Returns the units, or cap + 1 if they do not fit `out`.
inline uint32_t gate_up_units_at(const uint32_t* counts, const uint32_t* first, uint32_t target, const Rates& r, bool x_l1, Unit* out,
                                 uint32_t cap) {
    uint32_t n = 0;
    for (uint32_t e = 0; e < kExperts; e++) {
        if (!counts[e]) {
            continue;
        }
        const uint32_t mt_e = ceil_div(counts[e], 32);
        uint32_t parts = 1;
        while (parts < mt_e && a_cost(ceil_div(mt_e, parts), x_l1, r) > target) {
            parts++;
        }
        uint32_t g0 = first[e], row0 = 0;
        for (uint32_t i = 0; i < parts; i++) {
            const uint32_t size = mt_e / parts + (i < mt_e % parts ? 1 : 0);
            const uint32_t left = counts[e] - row0, nvalid = size * 32 < left ? size * 32 : left;
            if (n >= cap) {
                return cap + 1;
            }
            dispatch::make_unit(out[n++], e, g0, size, 0, kRing, nvalid, a_cost(size, x_l1, r));
            g0 += size;
            row0 += size * 32;
        }
    }
    return n;
}

// moe_cs.down_units with its target given (phase_target of the B' sums, over the whole-run blocks): each used expert's row tiles in
// near-equal blocks of at most mt_b, each block split into 1, 2, 4 or 8 role runs, the fewest whose units all cost at most the target.
// Returns the units, or cap + 1.
inline uint32_t down_units_at(const uint32_t* counts, const uint32_t* first, uint32_t target, const Rates& r, uint32_t mt_b, bool wr_valid,
                              Unit* out, uint32_t cap) {
    uint32_t n = 0;
    for (uint32_t e = 0; e < kExperts; e++) {
        if (!counts[e]) {
            continue;
        }
        const uint32_t mt_e = ceil_div(counts[e], 32), parts = ceil_div(mt_e, mt_b);
        uint32_t g0 = first[e], row0 = 0;
        for (uint32_t i = 0; i < parts; i++) {
            const uint32_t size = mt_e / parts + (i < mt_e % parts ? 1 : 0);
            const uint32_t left = counts[e] - row0, nvalid = size * 32 < left ? size * 32 : left;
            uint32_t runs = 1;
            for (; runs < kRing; runs *= 2) {
                if (b_cost(size, kRing / runs, nvalid, wr_valid, r) <= target) {
                    break;
                }
            }
            for (uint32_t lo = 0; lo < kRing; lo += kRing / runs) {
                if (n >= cap) {
                    return cap + 1;
                }
                dispatch::make_unit(out[n++], e, g0, size, lo, lo + kRing / runs, nvalid, b_cost(size, kRing / runs, nvalid, wr_valid, r));
            }
            g0 += size;
            row0 += size * 32;
        }
    }
    return n;
}

// The whole-slab forms (the host reference): the sums over all 512 experts, the target, the units
inline uint32_t gate_up_units(const uint32_t* counts, const uint32_t* first, uint32_t cores, const Rates& r, bool x_l1, uint32_t split_den,
                              Unit* out, uint32_t cap) {
    const Sums s = range_sums(counts, kExperts, r, x_l1, 1, true);
    return gate_up_units_at(counts, first, phase_target(s.a_cost, s.a_bytes, cores, r, split_den), r, x_l1, out, cap);
}

inline uint32_t down_units(const uint32_t* counts, const uint32_t* first, uint32_t cores, const Rates& r, uint32_t mt_b, bool wr_valid,
                           uint32_t split_den, Unit* out, uint32_t cap) {
    const Sums s = range_sums(counts, kExperts, r, true, mt_b, wr_valid);
    return down_units_at(counts, first, phase_target(s.b_cost, s.b_bytes, cores, r, split_den), r, mt_b, wr_valid, out, cap);
}

// The order LPT takes a phase's units in (moe_cs.lpt_order): a stable counting sort on the key (hi - cost) >> shift, hi and lo the
// phase's largest and smallest cost and shift the fewest bits that bring hi - lo under 256, so costs descending in 256 buckets, ties in
// emission order (ascending words, as gate_up_units_at / down_units_at emit them). One pass (the radix sort on the exact cost took
// three, about 100 us of D''s 0.44 ms at 450 units). count: 256 words.
inline void sort_units_qkey(const Unit* u, uint32_t n, uint32_t* order, uint32_t* count) {
    uint32_t hi = 0, lo = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t c = u[i].cost;
        hi = c > hi ? c : hi;
        lo = c < lo ? c : lo;
    }
    uint32_t shift = 0;
    while (n && ((hi - lo) >> shift) > 255) {
        shift++;
    }
    for (uint32_t b = 0; b < 256; b++) {
        count[b] = 0;
    }
    for (uint32_t i = 0; i < n; i++) {
        count[(hi - u[i].cost) >> shift]++;
    }
    for (uint32_t b = 0, at = 0; b < 256; b++) {
        const uint32_t c = count[b];
        count[b] = at;
        at += c;
    }
    for (uint32_t i = 0; i < n; i++) {
        order[count[(hi - u[i].cost) >> shift]++] = i;
    }
}

// A phase's list pages, packed (moe_work.list_image): core c's page at pack + at[c] words (16 B aligned), its unit count then its units'
// words in assignment order (core_of[i] is the core of the i-th unit in `order`, as lpt_fast leaves it; per_core its counts); at[cores]
// = the packed words. Returns false if a page would hold more than max_words (status 3). Two passes in assignment order (bucket and
// encode_page walked each core's units through two indirections). fill: cores words (the kernel's are RISC-local).
inline bool pack_pages(const Unit* u, const uint32_t* order, const uint32_t* core_of, const uint32_t* per_core, uint32_t n, uint32_t cores,
                       uint32_t max_words, uint32_t* at, uint32_t* fill, uint32_t* pack) {
    for (uint32_t c = 0; c < cores; c++) {
        fill[c] = 1;
    }
    for (uint32_t i = 0; i < n; i++) {
        fill[core_of[i]] += u[order[i]].nw;
    }
    uint32_t w = 0;
    for (uint32_t c = 0; c < cores; c++) {
        if (fill[c] > max_words) {
            return false;
        }
        at[c] = w;
        pack[w] = per_core[c];
        w += (fill[c] + 3) / 4 * 4;
        fill[c] = at[c] + 1;
    }
    at[cores] = w;
    for (uint32_t i = 0; i < n; i++) {
        const Unit& x = u[order[i]];
        uint32_t* dst = pack + fill[core_of[i]];
        for (uint32_t j = 0; j < x.nw; j++) {
            dst[j] = x.w[j];
        }
        fill[core_of[i]] += x.nw;
    }
    return true;
}

}  // namespace cs_dispatch
}  // namespace slab
