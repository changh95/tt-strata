// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP1: the device dispatch's algorithm (tt/slab/kernels/moe_dispatch.hpp) run on the host, in the order the kernel runs it
// (K workers count, the leader takes first tiles and worker bases, the workers place, the leader builds the three lists), for
// tt/tests/test_slab_dispatch.py to compare word for word with tt/slab/moe_work.py build.
// stdin: "R K chip cores mt_a mt_b chip_bpns core_bpns a_tile_ns b_tile_ns unit_ns dsort dcost dlpt" (the kernel's switches: the radix
// sort, the cost table, lpt_fast with C's counting sort), then R lines of 10 expert ids and 10 score bits.
// stdout: "tiles G", "row p token bits" per placed row, "tok t w0 .. w15" per token, "list X c w0 .. wn" per core (X = A, B, C).
#include <cstdio>
#include <vector>

#include "../slab/kernels/moe_dispatch.hpp"

using namespace slab::dispatch;

int main() {
    unsigned R, K, chip, cores, mt_a, mt_b, dsort, dcost, dlpt;
    Rates r;
    if (scanf("%u %u %u %u %u %u %u %u %u %u %u %u %u %u", &R, &K, &chip, &cores, &mt_a, &mt_b, &r.chip_bpns, &r.core_bpns, &r.a_tile_ns,
              &r.b_tile_ns, &r.unit_ns, &dsort, &dcost, &dlpt) != 14) {
        return 2;
    }
    std::vector<uint64_t> heap64(cores);
    CostTable table;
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
    const unsigned cap = 4096;
    std::vector<Unit> units(cap);
    std::vector<uint32_t> order(cap), core_of(cap), per_core(cores), heap(cores), load(cores), start(cores + 1), slot(cap + cores), page(512);
    for (int phase = 0; phase < 3; phase++) {
        uint32_t n;
        if (phase < 2) {
            n = phase_units(total.data(), first.data(), phase == 0 ? mt_a : mt_b, phase == 1, cores, r, units.data(), cap,
                            dcost ? &table : nullptr);
            if (n > cap) return 3;
        } else {
            n = combine_units(tile_max.data(), R / 32, r, units.data());
        }
        if (phase == 2 && dlpt) {
            sort_combine(units.data(), n, order.data(), slot.data());
        } else if (dsort) {
            sort_units_radix(units.data(), n, order.data(), core_of.data(), slot.data());
        } else {
            sort_units(units.data(), n, order.data());
        }
        if (dlpt) {
            lpt_fast(units.data(), order.data(), n, cores, core_of.data(), per_core.data(), heap64.data());
        } else {
            lpt(units.data(), order.data(), n, cores, core_of.data(), per_core.data(), heap.data(), load.data());
        }
        bucket(core_of.data(), n, per_core.data(), cores, start.data(), slot.data());
        for (unsigned c = 0; c < cores; c++) {
            const uint32_t w = encode_page(units.data(), order.data(), start.data(), slot.data(), c, page.data(), 512);
            if (!w) return 4;
            printf("list %c %u", "ABC"[phase], c);
            for (uint32_t j = 0; j < w; j++) printf(" %u", page[j]);
            printf("\n");
        }
    }
    return 0;
}
