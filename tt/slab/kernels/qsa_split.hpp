// SPDX-License-Identifier: Apache-2.0
// tt-strata qsa.slab option 2, the split (docs/tt/prefill-rp3-qsa.md §9): a layer's union chunks spread evenly over the attention
// program's cores. Plain C++ on uint32 arrays (no tt-metal calls): every kernel of the attend and merge programs runs it on its own RISC-V
// from the same tile key counts (the mark program's), and tt/tests/test_slab_qsa_split.py compiles it on the host
// (tt/tests/slab_qsa_split_harness.cpp, under AddressSanitizer) to show that every core, run separately, derives the same partition and
// that it covers every chunk of every tile exactly once.
//
// The layer's chunks in tile order are positions 0 .. T - 1 (tile t's chunks n_t = chunk_count(K_t) at P_t .. P_t + n_t - 1, P the
// prefix sums). With U = min(N, T) cores taking positions, core k < U takes [k T / U, (k + 1) T / U) (64-bit products, floor) and the
// cores from U on take none, so the used cores' ranges tile [0, T) with sizes differing by at most one and none of them empty. (With
// N over T cores some ranges would be empty, and an idle core could sit between two cores of one tile: the merge, which reads the slots
// of the tile's cores first .. last, would read the idle core's slot, which no one wrote.) A core's segments are its range cut at the
// tile boundaries: (tile t, chunks c0 .. c1 - 1 of the tile). A tile whose chunks one core holds whole is finished by that core; any
// other tile's segments leave partial (m, l, O) states, each in slot k + t (k and t never both stay the same from one segment to the
// next along the positions, so k + t is unique), merged by the merge program's core for that tile. Integer arithmetic only, the same on
// every RISC-V and on the host.
#pragma once

#include <stdint.h>

#include "qsa_union.hpp"

namespace slab {
namespace qsa {

struct Seg {
    uint32_t tile, c0, c1, slot;
    bool whole;                                  // the segment is the tile's every chunk: no partial state, no merge
};

// The tiles' chunk counts n[t] from their key counts K[t] (at least one chunk a tile: chunk_count) and their prefix P[t]; returns T.
inline uint32_t tile_chunks(const uint32_t* K, uint32_t tiles, uint32_t chunk, uint32_t* n, uint32_t* P) {
    uint32_t total = 0;
    for (uint32_t t = 0; t < tiles; t++) {
        n[t] = chunk_count(K[t], chunk);
        P[t] = total;
        total += n[t];
    }
    return total;
}

// Core k's position range [lo, hi) of T over the U = min(N, T) used cores: every core when the layer has at least as many chunks, else
// one chunk a core and the rest idle (an empty range); a used core's range is never empty. T >= N: the division by N as before (the
// kernels pass N as a compile-time constant, so 1024- and 2048-row slabs run the same instructions); T < N: core k < T takes position
// k, no division.
inline void core_range(uint32_t total, uint32_t cores, uint32_t k, uint32_t& lo, uint32_t& hi) {
    if (total >= cores) {
        lo = static_cast<uint32_t>(static_cast<uint64_t>(k) * total / cores);
        hi = static_cast<uint32_t>(static_cast<uint64_t>(k + 1) * total / cores);
        return;
    }
    lo = k < total ? k : total;
    hi = k < total ? k + 1 : total;
}

// Core k's segments, in position order, into out[0 .. returned) (at most `tiles` of them).
inline uint32_t core_segments(const uint32_t* n, const uint32_t* P, uint32_t tiles, uint32_t total, uint32_t cores, uint32_t k,
                              Seg* out) {
    uint32_t lo, hi, m = 0;
    core_range(total, cores, k, lo, hi);
    for (uint32_t t = 0; t < tiles && lo < hi; t++) {
        const uint32_t a = P[t], b = P[t] + n[t];
        if (b <= lo || a >= hi) {
            continue;
        }
        const uint32_t s = lo > a ? lo : a, e = hi < b ? hi : b;
        out[m].tile = t;
        out[m].c0 = s - a;
        out[m].c1 = e - a;
        out[m].slot = k + t;
        out[m].whole = (s == a && e == b);
        m++;
    }
    return m;
}

// The cores whose ranges meet tile t, k_first .. k_last (its segments' slots are k + t for those k; every core between them holds one
// of its segments, as no used core's range is empty): one core, the tile is whole.
inline void tile_cores(const uint32_t* n, const uint32_t* P, uint32_t total, uint32_t cores, uint32_t t, uint32_t& k_first,
                       uint32_t& k_last) {
    const uint32_t a = P[t], b = P[t] + n[t];
    k_first = cores;
    k_last = 0;
    for (uint32_t k = 0; k < cores; k++) {
        uint32_t lo, hi;
        core_range(total, cores, k, lo, hi);
        if (lo < hi && lo < b && hi > a) {
            k_first = k < k_first ? k : k_first;
            k_last = k > k_last ? k : k_last;
        }
    }
}

}  // namespace qsa
}  // namespace slab
