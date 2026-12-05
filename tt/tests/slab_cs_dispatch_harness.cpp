// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 slab MoE on the column-split layout: the dispatch D' (tt/slab/kernels/moe_cs_dispatch.hpp) run on the host in the order the
// kernel runs it (the K workers count; the 8 prefix cores take their ranges' totals, the earlier workers' counts and, after the earlier
// ranges' tiles, the first tiles; the workers place; the builders A', B', C make the lists), for tt/tests/test_slab_cs_dispatch.py to
// compare word for word with tt/slab/moe_cs.py build_cs.
// stdin: "R K cores chip_bpns core_bpns a_tile_ns b_tile_ns unit_ns x_l1 wr_valid mt_b split_den cap", then R lines of 10 expert ids and
// 10 score bits.
// stdout: "tiles G", "row p token bits" per placed row, "runs k n" per worker (its entries in runs of one expert's consecutive rows), "tok
// t w0 .. w15" per token, "overflow X" for a phase whose units exceed the cap, "list X c w0 .. wn" per core (X = A, B, C).
#include <cstdio>
#include <cstring>
#include <vector>

#include "../slab/kernels/moe_cs_dispatch.hpp"

using namespace slab::cs_dispatch;
using slab::dispatch::bucket;
using slab::dispatch::combine_units;
using slab::dispatch::encode_page;
using slab::dispatch::kMaxCores;
using slab::dispatch::lpt_fast;
using slab::dispatch::sort_combine;
using slab::dispatch::sort_units_radix;

int lists(char name, std::vector<Unit>& units, uint32_t n, unsigned cores, bool combine) {
    std::vector<uint32_t> order(n + kMaxCores + 256), core_of(n + 256), slot(n + kMaxCores + 256), per_core(kMaxCores + 1),
        start(kMaxCores + 1), page(512);
    std::vector<uint64_t> heap(kMaxCores);
    if (combine) {
        sort_combine(units.data(), n, order.data(), slot.data());
    } else {
        sort_units_radix(units.data(), n, order.data(), core_of.data(), slot.data());
    }
    lpt_fast(units.data(), order.data(), n, cores, core_of.data(), per_core.data(), heap.data());
    bucket(core_of.data(), n, per_core.data(), cores, start.data(), slot.data());
    for (unsigned c = 0; c < cores; c++) {
        const uint32_t w = encode_page(units.data(), order.data(), start.data(), slot.data(), c, page.data(), 512);
        if (!w) return 4;
        printf("list %c %u", name, c);
        for (uint32_t j = 0; j < w; j++) printf(" %u", page[j]);
        printf("\n");
    }
    return 0;
}

int main() {
    unsigned R, K, cores, x_l1, wr_valid, mt_b, split_den, cap;
    Rates r;
    if (scanf("%u %u %u %u %u %u %u %u %u %u %u %u %u", &R, &K, &cores, &r.chip_bpns, &r.core_bpns, &r.a_tile_ns, &r.b_tile_ns, &r.unit_ns,
              &x_l1, &wr_valid, &mt_b, &split_den, &cap) != 13) {
        return 2;
    }
    if (cores > kMaxCores || R % K || (R / K) % 32) return 2;
    const unsigned S = R / K, stride = 32;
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
    std::vector<uint32_t> counts(K * kExperts);
    for (unsigned k = 0; k < K; k++) count_slice(&idx[k * S * stride], stride, S, &counts[k * kExperts]);
    // prefix cores: totals, the earlier workers' counts, the range's tiles; then the first tiles after the earlier ranges'
    std::vector<uint32_t> total(kExperts), first(kExperts), before(K * kExperts), range_tiles(kRanges);
    for (unsigned p = 0; p < kRanges; p++) {
        std::vector<uint32_t> slices(K * kRangeExperts), bef(K * kRangeExperts);
        for (unsigned k = 0; k < K; k++)
            for (unsigned i = 0; i < kRangeExperts; i++) slices[k * kRangeExperts + i] = counts[k * kExperts + p * kRangeExperts + i];
        range_tiles[p] = prefix_range(slices.data(), K, &total[p * kRangeExperts], bef.data());
        for (unsigned k = 0; k < K; k++)
            for (unsigned i = 0; i < kRangeExperts; i++) before[k * kExperts + p * kRangeExperts + i] = bef[k * kRangeExperts + i];
    }
    uint32_t tiles = 0;
    for (unsigned p = 0; p < kRanges; p++) {
        first_tiles_range(&total[p * kRangeExperts], tiles, &first[p * kRangeExperts]);
        tiles += range_tiles[p];
    }
    printf("tiles %u\n", tiles);
    // workers: place, and the runs of one expert's consecutive rows
    for (unsigned k = 0; k < K; k++) {
        std::vector<uint32_t> base(kExperts), rows(S * 10 * 3), tok(S * 16);
        for (unsigned e = 0; e < kExperts; e++) base[e] = 32 * first[e] + before[k * kExperts + e];
        const uint32_t n = place_slice(&idx[k * S * stride], &sb[k * S * stride], stride, S, k * S, base.data(), rows.data(), tok.data());
        unsigned runs = 0;
        for (unsigned e = 0; e < kExperts; e++) runs += counts[k * kExperts + e] ? 1 : 0;
        printf("runs %u %u\n", k, runs);
        for (uint32_t i = 0; i < n; i++) printf("row %u %u %u\n", rows[3 * i], rows[3 * i + 1], rows[3 * i + 2]);
        for (unsigned t = 0; t < S; t++) {
            printf("tok %u", k * S + t);
            for (unsigned j = 0; j < 16; j++) printf(" %u", tok[t * 16 + j]);
            printf("\n");
        }
    }
    // builders
    std::vector<Unit> units(cap + 1);
    for (int phase = 0; phase < 3; phase++) {
        uint32_t n;
        if (phase == 0) {
            n = gate_up_units(total.data(), first.data(), cores, r, x_l1, split_den, units.data(), cap);
        } else if (phase == 1) {
            n = down_units(total.data(), first.data(), cores, r, mt_b, wr_valid, split_den, units.data(), cap);
        } else {
            std::vector<uint32_t> tile_max(R / 32, kTopK);
            n = combine_units(tile_max.data(), R / 32, r, units.data(), cap);
        }
        if (n > cap) {
            printf("overflow %c\n", "ABC"[phase]);
            for (unsigned c = 0; c < cores; c++) printf("list %c %u 0\n", "ABC"[phase], c);
            continue;
        }
        const int rc = lists("ABC"[phase], units, n, cores, phase == 2);
        if (rc) return rc;
    }
    return 0;
}
