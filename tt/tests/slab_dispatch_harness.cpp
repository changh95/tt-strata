// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP1: the device dispatch's algorithm (tt/slab/kernels/moe_dispatch.hpp) run on the host, in the order the kernel runs it
// (K workers count, the leader takes first tiles and worker bases, the workers place, the leader builds the three lists), for
// tt/tests/test_slab_dispatch.py to compare word for word with tt/slab/moe_work.py build.
// stdin: "R K chip cores mt_a mt_b chip_bpns core_bpns a_tile_ns b_tile_ns unit_ns dsort dcost dlpt [cap]" (the kernel's switches: the
// radix sort, the cost table, lpt_fast with C's counting sort; cap 128, 512 or 3072, default 3072 as moe.py's DISPATCH_CAP), then R lines
// of 10 expert ids and 10 score bits.
// stdout: "tiles G", "row p token bits" per placed row, "tok t w0 .. w15" per token, "overflow X" for a phase whose units exceed the cap,
// "list X c w0 .. wn" per core (X = A, B, C; after an overflow every page of the phase says 0 units, as the kernel writes).
// The builders run in one scratch buffer laid out as the kernel's (moe_dispatch.hpp BuilderLayout<cap>), so an index past a region
// lands in the next one as on the device: the regions after the units are compared before and after a phase's units are made (exit 5,
// "overrun X", when they changed), and the tests also build this harness with AddressSanitizer.
#include <cstdio>
#include <cstring>
#include <vector>

#include "../slab/kernels/moe_dispatch.hpp"

using namespace slab::dispatch;

constexpr uint32_t kScratchBytes = 256 * 1024;      // moe.py DISPATCH_SCRATCH

// the three builders, as moe_dispatch.cpp runs them, in one scratch buffer with the kernel's layout for this cap
template <uint32_t cap>
int builders(const std::vector<uint32_t>& total, const std::vector<uint32_t>& first, const std::vector<uint32_t>& tile_max, unsigned R,
             unsigned cores, unsigned mt_a, unsigned mt_b, const Rates& r, unsigned dsort, unsigned dcost, unsigned dlpt) {
    using LY = BuilderLayout<cap>;
    static_assert(LY::end <= kScratchBytes, "the layout fits the scratch");
    std::vector<uint64_t> words(kScratchBytes / 8, 0xABABABABABABABABull);
    uint8_t* base = reinterpret_cast<uint8_t*>(words.data());
    memcpy(base + LY::total, total.data(), kExperts * 4);
    memcpy(base + LY::first, first.data(), kExperts * 4);
    memcpy(base + LY::tile_max, tile_max.data(), tile_max.size() * 4);
    Unit* units = reinterpret_cast<Unit*>(base + LY::units);
    uint32_t* order = reinterpret_cast<uint32_t*>(base + LY::order);
    uint32_t* core_of = reinterpret_cast<uint32_t*>(base + LY::core_of);
    uint32_t* slot = reinterpret_cast<uint32_t*>(base + LY::slot);
    uint32_t* per_core = reinterpret_cast<uint32_t*>(base + LY::small);
    uint32_t* heap = per_core + (kMaxCores + 1);
    uint32_t* load = heap + (kMaxCores + 1);
    uint32_t* start = load + (kMaxCores + 1);
    uint64_t* heap64 = reinterpret_cast<uint64_t*>(base + LY::heap);
    CostTable* table = dcost ? reinterpret_cast<CostTable*>(base + LY::table) : nullptr;
    uint32_t* page = reinterpret_cast<uint32_t*>(base + LY::pages);
    const uint32_t* tm = reinterpret_cast<const uint32_t*>(base + LY::tile_max);
    const uint32_t table_end = LY::table + sizeof(CostTable);
    for (int phase = 0; phase < 3; phase++) {
        // the regions after the units (but the cost table, which phase_units fills) must not change while the units are made
        const std::vector<uint8_t> was(base + LY::order, base + LY::end);
        uint32_t n;
        if (phase < 2) {
            n = phase_units(reinterpret_cast<const uint32_t*>(base + LY::total), reinterpret_cast<const uint32_t*>(base + LY::first),
                            phase == 0 ? mt_a : mt_b, phase == 1, cores, r, units, cap, table);
        } else {
            n = combine_units(tm, R / 32, r, units, cap);
        }
        if (memcmp(was.data(), base + LY::order, LY::table - LY::order) != 0 ||
            memcmp(was.data() + (table_end - LY::order), base + table_end, LY::end - table_end) != 0) {
            printf("overrun %c\n", "ABC"[phase]);
            return 5;
        }
        if (n > cap) {
            printf("overflow %c\n", "ABC"[phase]);
            for (unsigned c = 0; c < cores; c++) printf("list %c %u 0\n", "ABC"[phase], c);
            continue;
        }
        if (phase == 2 && dlpt) {
            sort_combine(units, n, order, slot);
        } else if (dsort) {
            sort_units_radix(units, n, order, core_of, slot);
        } else {
            sort_units(units, n, order);
        }
        if (dlpt) {
            lpt_fast(units, order, n, cores, core_of, per_core, heap64);
        } else {
            lpt(units, order, n, cores, core_of, per_core, heap, load);
        }
        bucket(core_of, n, per_core, cores, start, slot);
        for (unsigned c = 0; c < cores; c++) {
            const uint32_t w = encode_page(units, order, start, slot, c, page, 512);
            if (!w) return 4;
            printf("list %c %u", "ABC"[phase], c);
            for (uint32_t j = 0; j < w; j++) printf(" %u", page[j]);
            printf("\n");
        }
    }
    return 0;
}

int main() {
    unsigned R, K, chip, cores, mt_a, mt_b, dsort, dcost, dlpt, cap = 3072;
    Rates r;
    if (scanf("%u %u %u %u %u %u %u %u %u %u %u %u %u %u", &R, &K, &chip, &cores, &mt_a, &mt_b, &r.chip_bpns, &r.core_bpns, &r.a_tile_ns,
              &r.b_tile_ns, &r.unit_ns, &dsort, &dcost, &dlpt) != 14) {
        return 2;
    }
    if (scanf(" cap %u", &cap) != 1) {
        cap = 3072;
    }
    if (cores > kMaxCores) return 2;
    const unsigned S = R / K, stride = 32;               // the device keeps a token's 10 ids at the start of a 64 B page
    std::vector<uint16_t> idx(R * stride), sb(R * stride);
    for (unsigned t = 0; t < R; t++) {
        for (unsigned k = 0; k < 10; k++) {
            unsigned v;
            if (scanf("%u", &v) != 1) return 2;
            idx[t * stride + k] = (uint16_t)v;
        }
        for (unsigned k = 0; k < 10; k++) {
            unsigned v;
            if (scanf("%u", &v) != 1) return 2;
            sb[t * stride + k] = (uint16_t)v;
        }
    }
    // workers: count
    std::vector<uint32_t> counts(K * kExperts), tile_max(R / 32);
    for (unsigned k = 0; k < K; k++) {
        count_slice(&idx[k * S * stride], stride, S, chip, &counts[k * kExperts], &tile_max[k * S / 32]);
    }
    // leader: totals, first tiles, bases
    std::vector<uint32_t> total(kExperts, 0), first(kExperts), earlier(kExperts, 0), base(K * kExperts);
    for (unsigned k = 0; k < K; k++)
        for (unsigned e = 0; e < kExperts; e++) total[e] += counts[k * kExperts + e];
    const uint32_t tiles = first_tiles(total.data(), first.data());
    for (unsigned k = 0; k < K; k++) {
        worker_base(first.data(), earlier.data(), &base[k * kExperts]);
        for (unsigned e = 0; e < kExperts; e++) earlier[e] += counts[k * kExperts + e];
    }
    printf("tiles %u\n", tiles);
    // workers: place
    for (unsigned k = 0; k < K; k++) {
        std::vector<uint32_t> rows(S * 10 * 3), tok(S * 16);
        const uint32_t n = place_slice(&idx[k * S * stride], &sb[k * S * stride], stride, S, k * S, chip, &base[k * kExperts], rows.data(),
                                       tok.data());
        for (uint32_t i = 0; i < n; i++) printf("row %u %u %u\n", rows[3 * i], rows[3 * i + 1], rows[3 * i + 2]);
        for (unsigned t = 0; t < S; t++) {
            printf("tok %u", k * S + t);
            for (unsigned j = 0; j < 16; j++) printf(" %u", tok[t * 16 + j]);
            printf("\n");
        }
    }
    // leader: the three lists
    switch (cap) {
        case 128: return builders<128>(total, first, tile_max, R, cores, mt_a, mt_b, r, dsort, dcost, dlpt);
        case 512: return builders<512>(total, first, tile_max, R, cores, mt_a, mt_b, r, dsort, dcost, dlpt);
        case 3072: return builders<3072>(total, first, tile_max, R, cores, mt_a, mt_b, r, dsort, dcost, dlpt);
        default: return 2;
    }
}
