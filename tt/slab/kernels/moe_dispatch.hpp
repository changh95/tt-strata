// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP1 slab MoE, phase 0 (dispatch): the work lists and tables of tt/slab/moe_work.py `build`, built from the routing on the
// device. Plain C++ on uint32 arrays (no tt-metal calls): moe_dispatch.cpp runs it on the data-movement RISC-Vs, and
// tt/tests/test_slab_dispatch.py compiles it on the host and checks it word for word against moe_work.build.
//
// Split over cores (moe_dispatch.cpp): K workers own S = R / K tokens each (whole row tiles), one leader owns the lists.
//   worker k: count_slice (its tokens' local pairs per expert, the largest local slot count per row tile) -> the leader;
//   leader:   first_tiles (each used expert's first gathered row tile), worker_bases (where worker k's rows of expert e start) -> worker k;
//   worker k: place_slice (its rows-table entries and its tokens' token-table words) -> DRAM;
//   leader:   phase_units (A, B) / combine_units (C), lpt, encode -> the three list tensors.
// Everything is integer: 32-bit sums (moe_work asserts they stay below 2^32) and integer division, so the device equals the host.
#pragma once

#include <stdint.h>

namespace slab {
namespace dispatch {

constexpr uint32_t kExperts = 128;                // local experts per chip
constexpr uint32_t kTopK = 10;
constexpr uint32_t kRoles = 8;
constexpr uint32_t kChunks = 8;                   // combine chunks: one role's 10 output tiles each (moe_common.hpp kCombineTiles)
constexpr uint32_t kCombinePlaneBytes = 32 * 320 * 2;   // a combine plane: 32 rows x 320 bf16 (moe_work.CombineUnit.nbytes)
constexpr uint32_t kMaxWords = 6;
constexpr uint32_t kRoleTiles[kRoles] = {3, 2, 3, 2, 3, 2, 3, 2};
constexpr uint32_t kStripBlocks[kRoles] = {12, 8, 12, 8, 12, 8, 12, 8};
constexpr uint32_t kBlockBytes = 23040, kW2BankBytes = 115200, kXRowBytes = 5120, kTileBytes = 2048;

struct Rates {
    uint32_t chip_bpns, core_bpns, a_tile_ns, b_tile_ns, unit_ns;
};

struct Unit {
    uint32_t w[kMaxWords];
    uint32_t nw;
    uint32_t cost;
};

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// ---- workers --------------------------------------------------------------------------------------------------------------------------
// idx: S rows of 10 global expert ids, row t at idx[t * idx_stride + k]; counts[128] += this slice's local pairs per expert;
// tile_max[S / 32] = the largest local slot count of the row tile's tokens.
inline void count_slice(
    const uint16_t* idx, uint32_t idx_stride, uint32_t S, uint32_t chip, uint32_t* counts, uint32_t* tile_max) {
    const uint32_t base = chip * kExperts;
    for (uint32_t e = 0; e < kExperts; e++) {
        counts[e] = 0;
    }
    for (uint32_t rt = 0; rt < S / 32; rt++) {
        uint32_t most = 0;
        for (uint32_t t = rt * 32; t < rt * 32 + 32; t++) {
            uint32_t local = 0;
            for (uint32_t k = 0; k < kTopK; k++) {
                const uint32_t e = (uint32_t)idx[t * idx_stride + k] - base;
                if (e < kExperts) {
                    counts[e]++;
                    local++;
                }
            }
            most = local > most ? local : most;
        }
        tile_max[rt] = most;
    }
}

// The rows of worker k's tokens: the next gathered row of expert e for this slice. Its tokens follow every earlier worker's (tokens
// ascending within an expert). Returns nothing; base[e] = 32 first_tile[e] + sum of counts_j[e] for j < k.
inline void worker_base(const uint32_t* first_tile, const uint32_t* earlier_counts_sum, uint32_t* base) {
    for (uint32_t e = 0; e < kExperts; e++) {
        base[e] = first_tile[e] * 32 + earlier_counts_sum[e];
    }
}

// Places worker k's tokens [t0, t0 + S): for each token in order and each of its slots in order, a local pair gets the next row of its
// expert: entry (p, token, score bits) appended to rows_out (3 words each); the token's token-table words (16: count, then the rows in
// slot order) in tok_out[(t - t0) * 16 ..]. Returns the number of entries.
inline uint32_t place_slice(
    const uint16_t* idx,
    const uint16_t* sbits,
    uint32_t stride,
    uint32_t S,
    uint32_t t0,
    uint32_t chip,
    uint32_t* base,
    uint32_t* rows_out,
    uint32_t* tok_out) {
    const uint32_t lo = chip * kExperts;
    uint32_t n = 0;
    for (uint32_t t = 0; t < S; t++) {
        uint32_t* tok = tok_out + t * 16;
        uint32_t c = 0;
        for (uint32_t k = 0; k < kTopK; k++) {
            const uint32_t e = (uint32_t)idx[t * stride + k] - lo;
            if (e < kExperts) {
                const uint32_t p = base[e]++;
                rows_out[3 * n] = p;
                rows_out[3 * n + 1] = t0 + t;
                rows_out[3 * n + 2] = sbits[t * stride + k];
                n++;
                tok[1 + c++] = p;
            }
        }
        tok[0] = c;
        for (uint32_t j = 1 + c; j < 16; j++) {
            tok[j] = 0;
        }
    }
    return n;
}

// ---- the leader ------------------------------------------------------------------------------------------------------------------------
// Each used expert's first gathered row tile (experts ascending, each padded to whole tiles); returns the number of gathered row tiles.
inline uint32_t first_tiles(const uint32_t* counts, uint32_t* first_tile) {
    uint32_t g = 0;
    for (uint32_t e = 0; e < kExperts; e++) {
        first_tile[e] = counts[e] ? g : 0;
        g += ceil_div(counts[e], 32);
    }
    return g;
}

inline uint32_t gate_up_bytes(uint32_t mt, uint32_t lo, uint32_t hi, uint32_t& cols) {
    uint32_t blocks = 0;
    cols = 0;
    for (uint32_t r = lo; r < hi; r++) {
        blocks += kStripBlocks[r];
        cols += kRoleTiles[r];
    }
    return blocks * kBlockBytes + mt * 32 * kXRowBytes + mt * cols * kTileBytes;
}

inline uint32_t down_bytes(uint32_t mt, uint32_t lo, uint32_t hi) {
    const uint32_t n = hi - lo;
    return n * kW2BankBytes + mt * 20 * kTileBytes + n * mt * 32 * 640;
}

// one unit's bytes and cost (moe_work GateUpUnit / DownUnit)
inline uint32_t unit_cost(bool down, uint32_t mt, uint32_t lo, uint32_t hi, const Rates& r, uint32_t& bytes) {
    uint32_t work;
    if (down) {
        bytes = down_bytes(mt, lo, hi);
        work = mt * (hi - lo) * r.b_tile_ns;
    } else {
        uint32_t cols;
        bytes = gate_up_bytes(mt, lo, hi, cols);
        work = mt * cols * r.a_tile_ns;
    }
    const uint32_t read = bytes / r.core_bpns;
    return (read > work ? read : work) + r.unit_ns;
}

// The phase's unit costs by (row tiles, role run), filled on first use (phase_units evaluates the same few pairs many times: about
// 3 per block plus 1 per unit). Run index: runs of length 8 / r, r in {1, 2, 4, 8}, the j-th at (r - 1) + j: 15 runs.
constexpr uint32_t kMaxMt = 8;
struct CostTable {
    uint32_t cost[kMaxMt + 1][15];
    uint32_t bytes[kMaxMt + 1][15];
    void clear() {
        for (uint32_t m = 0; m <= kMaxMt; m++) {
            for (uint32_t i = 0; i < 15; i++) {
                cost[m][i] = 0;
            }
        }
    }
};

inline uint32_t run_index(uint32_t lo, uint32_t hi) {
    const uint32_t len = hi - lo, r = kRoles / len;
    return (r - 1) + lo / len;
}

// unit_cost through the table when there is one (a cost is never 0: it holds at least the bytes over the core's rate)
inline uint32_t cost_of(bool down, uint32_t mt, uint32_t lo, uint32_t hi, const Rates& r, uint32_t& bytes, CostTable* tab) {
    if (tab == nullptr || mt > kMaxMt) {
        return unit_cost(down, mt, lo, hi, r, bytes);
    }
    const uint32_t i = run_index(lo, hi);
    if (tab->cost[mt][i] == 0) {
        tab->cost[mt][i] = unit_cost(down, mt, lo, hi, r, tab->bytes[mt][i]);
    }
    bytes = tab->bytes[mt][i];
    return tab->cost[mt][i];
}

inline void make_unit(Unit& u, uint32_t e, uint32_t g0, uint32_t mt, uint32_t lo, uint32_t hi, uint32_t nvalid, uint32_t cost) {
    u.w[0] = e;
    u.w[1] = g0;
    u.w[2] = mt;
    u.w[3] = lo;
    u.w[4] = hi;
    u.w[5] = nvalid;
    u.nw = 6;
    u.cost = cost;
}

// Phase A (down = false, mt_max = MT_A) or B's units (moe_work.phase_units): each used expert's row tiles in near-equal blocks of at most
// mt_max tiles, each block split into 1, 2, 4 or 8 role runs, the fewest whose units all cost at most the target (8 if none). Returns the
// number of units, or cap + 1 if they do not fit `out`.
inline uint32_t phase_units(
    const uint32_t* counts,
    const uint32_t* first_tile,
    uint32_t mt_max,
    bool down,
    uint32_t cores,
    const Rates& r,
    Unit* out,
    uint32_t cap,
    CostTable* tab = nullptr) {
    if (tab != nullptr) {
        tab->clear();
    }
    // the target: a core's fair share of the whole-block units' cost, or the floor of their bytes at the chip's rate
    uint32_t sum_cost = 0, sum_bytes = 0;
    for (uint32_t e = 0; e < kExperts; e++) {
        if (!counts[e]) {
            continue;
        }
        const uint32_t mt_e = ceil_div(counts[e], 32), parts = ceil_div(mt_e, mt_max);
        for (uint32_t i = 0; i < parts; i++) {
            const uint32_t size = mt_e / parts + (i < mt_e % parts ? 1 : 0);
            uint32_t bytes;
            sum_cost += cost_of(down, size, 0, kRoles, r, bytes, tab);
            sum_bytes += bytes;
        }
    }
    const uint32_t fair = sum_cost / cores, floor = sum_bytes / r.chip_bpns;
    const uint32_t target = fair > floor ? fair : floor;
    uint32_t n = 0;
    for (uint32_t e = 0; e < kExperts; e++) {
        if (!counts[e]) {
            continue;
        }
        const uint32_t mt_e = ceil_div(counts[e], 32), parts = ceil_div(mt_e, mt_max);
        uint32_t g0 = first_tile[e], row0 = 0;
        for (uint32_t i = 0; i < parts; i++) {
            const uint32_t size = mt_e / parts + (i < mt_e % parts ? 1 : 0);
            const uint32_t left = counts[e] - row0, nvalid = size * 32 < left ? size * 32 : left;
            uint32_t runs = 1;
            for (; runs < kRoles; runs *= 2) {
                uint32_t most = 0;
                for (uint32_t lo = 0; lo < kRoles; lo += kRoles / runs) {
                    uint32_t bytes;
                    const uint32_t c = cost_of(down, size, lo, lo + kRoles / runs, r, bytes, tab);
                    most = c > most ? c : most;
                }
                if (most <= target) {
                    break;
                }
            }
            for (uint32_t lo = 0; lo < kRoles; lo += kRoles / runs) {
                if (n >= cap) {
                    return cap + 1;
                }
                uint32_t bytes;
                const uint32_t c = cost_of(down, size, lo, lo + kRoles / runs, r, bytes, tab);
                make_unit(out[n++], e, g0, size, lo, lo + kRoles / runs, nvalid, c);
            }
            g0 += size;
            row0 += size * 32;
        }
    }
    return n;
}

// Phase C's units: per row tile and chunk, the planes of the row tile (its largest local slot count, at least 1).
inline uint32_t combine_units(const uint32_t* tile_max, uint32_t row_tiles, const Rates& r, Unit* out, uint32_t cap) {
    uint32_t n = 0;
    for (uint32_t rt = 0; rt < row_tiles; rt++) {
        const uint32_t planes = tile_max[rt] ? tile_max[rt] : 1;
        const uint32_t cost = (planes + 1) * kCombinePlaneBytes / r.core_bpns + r.unit_ns;
        for (uint32_t ch = 0; ch < kChunks; ch++) {
            if (n >= cap) {                     // as phase_units: more units than the buffer holds (incident 2026-12-04 (2))
                return cap + 1;
            }
            Unit& u = out[n++];
            u.w[0] = rt;
            u.w[1] = ch;
            u.w[2] = planes;
            u.nw = 3;
            u.cost = cost;
        }
    }
    return n;
}

// a before b in moe_work.assign's order: cost descending, then words ascending
inline bool before(const Unit& a, const Unit& b) {
    if (a.cost != b.cost) {
        return a.cost > b.cost;
    }
    for (uint32_t i = 0; i < a.nw; i++) {
        if (a.w[i] != b.w[i]) {
            return a.w[i] < b.w[i];
        }
    }
    return false;
}

// order[0 .. n) = the units in that order (heapsort; the order is total, no two units share their words)
inline void sort_units(const Unit* u, uint32_t n, uint32_t* order) {
    for (uint32_t i = 0; i < n; i++) {
        order[i] = i;
    }
    // a heap whose root is the unit that comes last
    auto sift = [&](uint32_t i, uint32_t end) {
        while (true) {
            uint32_t big = i;
            const uint32_t l = 2 * i + 1, rr = 2 * i + 2;
            if (l < end && before(u[order[big]], u[order[l]])) {
                big = l;
            }
            if (rr < end && before(u[order[big]], u[order[rr]])) {
                big = rr;
            }
            if (big == i) {
                return;
            }
            const uint32_t t = order[i];
            order[i] = order[big];
            order[big] = t;
            i = big;
        }
    };
    for (uint32_t i = n / 2; i-- > 0;) {
        sift(i, n);
    }
    for (uint32_t end = n; end > 1; end--) {
        const uint32_t t = order[0];
        order[0] = order[end - 1];
        order[end - 1] = t;
        sift(0, end - 1);
    }
}

// The same order as sort_units, by a stable LSD radix sort on the cost's bytes, each pass keyed on 255 - byte (so costs descending): the
// ties keep the emission order, which is ascending words (phase_units emits units by expert, row block and first role; combine_units by
// row tile and chunk), the order sort_units' `before` gives them. A pass whose byte is the same for every unit is skipped. `tmp`: n
// words; `count`: 256 words. Linear in n (heapsort with six-word compares was most of the dispatch's time).
inline void sort_units_radix(const Unit* u, uint32_t n, uint32_t* order, uint32_t* tmp, uint32_t* count) {
    for (uint32_t i = 0; i < n; i++) {
        order[i] = i;
    }
    uint32_t* src = order;
    uint32_t* dst = tmp;
    for (uint32_t shift = 0; shift < 32; shift += 8) {
        for (uint32_t b = 0; b < 256; b++) {
            count[b] = 0;
        }
        for (uint32_t i = 0; i < n; i++) {
            count[255 - ((u[src[i]].cost >> shift) & 255)]++;
        }
        bool trivial = false;
        for (uint32_t b = 0; b < 256; b++) {
            trivial |= count[b] == n;
        }
        if (trivial) {
            continue;
        }
        for (uint32_t b = 0, at = 0; b < 256; b++) {
            const uint32_t c = count[b];
            count[b] = at;
            at += c;
        }
        for (uint32_t i = 0; i < n; i++) {
            dst[count[255 - ((u[src[i]].cost >> shift) & 255)]++] = src[i];
        }
        uint32_t* t = src;
        src = dst;
        dst = t;
    }
    if (src != order) {
        for (uint32_t i = 0; i < n; i++) {
            order[i] = src[i];
        }
    }
}

// Longest processing time first (moe_work.assign): the units in `order`, each to the least-loaded core, ties to the lower core.
// core_of[i] = the core of the i-th unit in order; per_core[c] = its unit count. heap and load: `cores` words each.
inline void lpt(const Unit* u, const uint32_t* order, uint32_t n, uint32_t cores, uint32_t* core_of, uint32_t* per_core, uint32_t* heap,
                uint32_t* load) {
    for (uint32_t c = 0; c < cores; c++) {
        heap[c] = c;            // equal loads: index order is already a heap
        load[c] = 0;
        per_core[c] = 0;
    }
    auto less = [&](uint32_t a, uint32_t b) { return load[a] != load[b] ? load[a] < load[b] : a < b; };
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t c = heap[0];
        core_of[i] = c;
        per_core[c]++;
        load[c] += u[order[i]].cost;
        uint32_t j = 0;          // the root's load grew: sift it down
        while (true) {
            uint32_t m = j;
            const uint32_t l = 2 * j + 1, r = 2 * j + 2;
            if (l < cores && less(heap[l], heap[m])) {
                m = l;
            }
            if (r < cores && less(heap[r], heap[m])) {
                m = r;
            }
            if (m == j) {
                break;
            }
            const uint32_t t = heap[j];
            heap[j] = heap[m];
            heap[m] = t;
            j = m;
        }
    }
}

// lpt's assignment, faster (the dispatch's marks: lpt was 53-127 us a phase on the DM RISC-V, where every L1 access costs several
// cycles). The first `cores` units go to cores 0, 1, ... in order: every load is 0 then and every cost is above 0, so the least-loaded
// core with the lowest index is the next one. Then a binary heap of packed keys, load << 8 | core: one 64-bit compare orders by load
// and then by core, as lpt's `less` does, with no indirection through a load array. Needs cores <= 256. heap: cores words x 2.
inline void lpt_fast(const Unit* u, const uint32_t* order, uint32_t n, uint32_t cores, uint32_t* core_of, uint32_t* per_core,
                     uint64_t* heap) {
    for (uint32_t c = 0; c < cores; c++) {
        per_core[c] = 0;
        heap[c] = c;                 // load 0
    }
    const uint32_t first = n < cores ? n : cores;
    for (uint32_t i = 0; i < first; i++) {
        core_of[i] = i;
        per_core[i] = 1;
        heap[i] = ((uint64_t)u[order[i]].cost << 8) | i;
    }
    if (first == n) {
        return;
    }
    auto sift = [&](uint32_t j) {
        const uint64_t key = heap[j];
        while (true) {
            const uint32_t l = 2 * j + 1;
            if (l >= cores) {
                break;
            }
            uint32_t m = l;
            if (l + 1 < cores && heap[l + 1] < heap[l]) {
                m = l + 1;
            }
            if (heap[m] >= key) {
                break;
            }
            heap[j] = heap[m];
            j = m;
        }
        heap[j] = key;
    };
    for (uint32_t j = cores / 2; j-- > 0;) {
        sift(j);
    }
    for (uint32_t i = first; i < n; i++) {
        const uint32_t c = (uint32_t)(heap[0] & 0xFF);
        core_of[i] = c;
        per_core[c]++;
        heap[0] += (uint64_t)u[order[i]].cost << 8;
        sift(0);
    }
}

// combine_units' order for sort_units: by planes descending (a combine unit's cost grows with its planes), ties in emission order; a
// counting sort over the 10 plane counts. count: 11 words.
inline void sort_combine(const Unit* u, uint32_t n, uint32_t* order, uint32_t* count) {
    for (uint32_t p = 0; p <= kTopK; p++) {
        count[p] = 0;
    }
    for (uint32_t i = 0; i < n; i++) {
        count[kTopK - u[i].w[2]]++;
    }
    for (uint32_t p = 0, at = 0; p <= kTopK; p++) {
        const uint32_t c = count[p];
        count[p] = at;
        at += c;
    }
    for (uint32_t i = 0; i < n; i++) {
        order[count[kTopK - u[i].w[2]]++] = i;
    }
}

// The units grouped by core, each core's in assignment order: slot[start[c] .. start[c + 1]) are core c's positions in `order`.
// start: cores + 1 words; slot: n + cores words (the last cores are scratch).
inline void bucket(const uint32_t* core_of, uint32_t n, const uint32_t* per_core, uint32_t cores, uint32_t* start, uint32_t* slot) {
    start[0] = 0;
    for (uint32_t c = 0; c < cores; c++) {
        start[c + 1] = start[c] + per_core[c];
    }
    // a stable placement: walk the units in order and drop each into its core's next free slot
    uint32_t* fill = slot + n;       // cores words of scratch after the n slots
    for (uint32_t c = 0; c < cores; c++) {
        fill[c] = start[c];
    }
    for (uint32_t i = 0; i < n; i++) {
        slot[fill[core_of[i]]++] = i;
    }
}

// Core c's list page (moe_work.list_image): word 0 its unit count, then its units' words in assignment order. Returns the words
// written, or 0 if the page cannot hold them.
inline uint32_t encode_page(const Unit* u, const uint32_t* order, const uint32_t* start, const uint32_t* slot, uint32_t c, uint32_t* page,
                            uint32_t max_words) {
    uint32_t w = 1;
    for (uint32_t i = start[c]; i < start[c + 1]; i++) {
        const Unit& x = u[order[slot[i]]];
        if (w + x.nw > max_words) {
            return 0;
        }
        for (uint32_t j = 0; j < x.nw; j++) {
            page[w++] = x.w[j];
        }
    }
    page[0] = start[c + 1] - start[c];
    return w;
}

// ---- the builders' scratch layout ----------------------------------------------------------------------------------------------------
// Offsets in the dispatch's scratch circular buffer (moe_dispatch.cpp), one definition for the kernel and the host harness
// (tt/tests/slab_dispatch_harness.cpp runs the builders in one buffer laid out like this, under AddressSanitizer in the tests): the
// workers' reports first (the same offset on every dispatch core), then the builder's regions. units, order and core_of hold `cap`
// entries, slot cap + kMaxCores (the bucket's fill counters after the slots, the radix sort's 256 counters). Every builder step stays
// within them only because phase_units and combine_units stop at cap (incident 2026-12-04 (2): combine_units did not, and at a forced cap
// of 128 phase C's 512 units ran into the next regions; docs/tt/prefill-rp1-slab-moe.md §19).
constexpr uint32_t kMaxWorkers = 16;
constexpr uint32_t kReportBytes = 576;          // 128 counts + 4 tile maxima, padded to 64 B
constexpr uint32_t kMaxCores = 128;
constexpr uint32_t kMarkWords = 32;             // a core's marks page: 128 B
constexpr uint32_t kPackBytes = 80 * 1024;      // the packed pages of one phase: at most cores x 16 + cap x 24 + cores x 4 B
constexpr uint32_t kReportsEnd = kMaxWorkers * kReportBytes;

template <uint32_t cap>
struct BuilderLayout {
    static constexpr uint32_t total = kReportsEnd, first = total + 512, tile_max = first + 512, pages = tile_max + 512;
    static constexpr uint32_t status = pages + 2 * 2048, errors = status + 64, units = errors + 64;
    static constexpr uint32_t order = units + cap * sizeof(Unit), core_of = order + cap * 4, slot = core_of + cap * 4;
    static constexpr uint32_t small = slot + (cap + kMaxCores) * 4;     // per_core, heap, load, start: kMaxCores + 1 words each
    static constexpr uint32_t heap = (small + 4 * (kMaxCores + 1) * 4 + 7) / 8 * 8, table = heap + kMaxCores * 8;
    static constexpr uint32_t pack = (table + sizeof(CostTable) + 63) / 64 * 64, marks = pack + kPackBytes, end = marks + kMarkWords * 4;
    static_assert(sizeof(Unit) == 32, "a unit is 8 words");
    static_assert(kReportsEnd % 64 == 0 && errors % 64 == 0, "the errors page is read from DRAM into a 64 B aligned slot");
    static_assert(kMaxCores * 16 + cap * 24 + kMaxCores * 4 <= kPackBytes, "the packed region holds a phase's pages");
    static_assert(cap + kMaxCores >= 256, "the radix sort's counters live in the slot region");
};

}  // namespace dispatch
}  // namespace slab
