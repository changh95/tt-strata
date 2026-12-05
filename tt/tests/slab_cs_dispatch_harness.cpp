// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 slab MoE on the column-split layout: the dispatch D' (tt/slab/kernels/moe_cs_dispatch.hpp) run on the host in the order the
// kernel runs it (the K workers count; the 8 prefix cores take their ranges' totals, the earlier workers' counts, their share of the
// targets' sums and, after the earlier ranges' tiles, the first tiles; the workers place; the builders A', B', C make the lists from the
// ranges' sums: the units, sort_units_qkey (A', B') or sort_combine (C), lpt_fast, pack_pages), for tt/tests/test_slab_cs_dispatch.py
// to compare word for word with tt/slab/moe_cs.py build_cs.
// stdin: "R K cores chip_bpns core_bpns a_tile_ns b_tile_ns unit_ns x_l1 wr_valid mt_b split_den cap", then R lines of 10 expert ids and
// 10 score bits.
// stdout: "tiles G", "row p token bits" per placed row, "runs k n" per worker (its entries in runs of one expert's consecutive rows), "tok
// t w0 .. w15" per token, "overflow X" for a phase whose units exceed the cap, "list X c w0 .. wn" per core (X = A, B, C).
#include <cstdio>
#include <cstring>
#include <vector>

#include "../slab/kernels/moe_cs_dispatch.hpp"

using namespace slab::cs_dispatch;
using slab::dispatch::combine_units;
using slab::dispatch::kMaxCores;
using slab::dispatch::lpt_fast;
using slab::dispatch::sort_combine;

int lists(char name, std::vector<Unit>& units, uint32_t n, unsigned cores, bool combine) {
    std::vector<uint32_t> order(n + 1), core_of(n + 1), count(256), per_core(kMaxCores + 1), at(kMaxCores + 1), fill(kMaxCores),
        pack(kMaxCores * 4 + n * 6 + 4);
    std::vector<uint64_t> heap(kMaxCores);
    if (combine) {
        sort_combine(units.data(), n, order.data(), count.data());
    } else {
        sort_units_qkey(units.data(), n, order.data(), count.data());
    }
    lpt_fast(units.data(), order.data(), n, cores, core_of.data(), per_core.data(), heap.data());
    if (!pack_pages(units.data(), order.data(), core_of.data(), per_core.data(), n, cores, 512, at.data(), fill.data(), pack.data())) {
        return 4;
    }
    if (at[cores] > pack.size()) return 5;
    std::vector<uint32_t> words(cores, 1);                                // each page's words: its count, then its units'
    for (uint32_t i = 0; i < n; i++) words[core_of[i]] += units[order[i]].nw;
    for (unsigned c = 0; c < cores; c++) {
        const uint32_t w = words[c];
        if (at[c] % 4 || at[c] + w > at[c + 1] || at[c + 1] - at[c] != (w + 3) / 4 * 4 || pack[at[c]] != per_core[c]) return 6;
        printf("list %c %u", name, c);
        for (uint32_t j = 0; j < w; j++) printf(" %u", pack[at[c] + j]);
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
    // prefix cores: totals, the earlier workers' counts, the range's tiles and its sums; then the first tiles after the earlier ranges'
    std::vector<uint32_t> total(kExperts), first(kExperts), before(K * kExperts), range_tiles(kRanges);
    std::vector<Sums> sums(kRanges);
    for (unsigned p = 0; p < kRanges; p++) {
        std::vector<uint32_t> slices(K * kRangeExperts), bef(K * kRangeExperts);
        for (unsigned k = 0; k < K; k++)
            for (unsigned i = 0; i < kRangeExperts; i++) slices[k * kRangeExperts + i] = counts[k * kExperts + p * kRangeExperts + i];
        range_tiles[p] = prefix_range(slices.data(), K, &total[p * kRangeExperts], bef.data());
        sums[p] = range_sums(&total[p * kRangeExperts], kRangeExperts, r, x_l1, mt_b, wr_valid);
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
    // builders: the targets from the ranges' sums (and the same units as the whole-slab reference's)
    Sums all = {0, 0, 0, 0};
    for (unsigned p = 0; p < kRanges; p++) {
        all.a_cost += sums[p].a_cost;
        all.a_bytes += sums[p].a_bytes;
        all.b_cost += sums[p].b_cost;
        all.b_bytes += sums[p].b_bytes;
    }
    std::vector<Unit> units(cap + 1), whole(cap + 1);
    for (int phase = 0; phase < 3; phase++) {
        uint32_t n;
        if (phase == 0) {
            n = gate_up_units_at(total.data(), first.data(), phase_target(all.a_cost, all.a_bytes, cores, r, split_den), r, x_l1,
                                 units.data(), cap);
            if (n != gate_up_units(total.data(), first.data(), cores, r, x_l1, split_den, whole.data(), cap)) return 7;
        } else if (phase == 1) {
            n = down_units_at(total.data(), first.data(), phase_target(all.b_cost, all.b_bytes, cores, r, split_den), r, mt_b, wr_valid,
                              units.data(), cap);
            if (n != down_units(total.data(), first.data(), cores, r, mt_b, wr_valid, split_den, whole.data(), cap)) return 7;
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
