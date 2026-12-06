// SPDX-License-Identifier: Apache-2.0
// tt-strata: the QSA reader's two markers (tt/slab/kernels/qsa_union.hpp) on the host, for tt/tests/test_slab_qsa_union.py: mark_blocks on
// each row's top-k block ids and position, mark_row on the same row expanded (tt/slab/indexer_stats.py closed_form), into separate
// word arrays, tile by tile (32 rows), as the reader runs them.
// stdin: "rows limit P", then `rows` lines of 512 block ids, then `rows` lines of 2080 expanded ids (row j at position P + j). `limit`:
// the allocated context in tokens (the word array: limit / 4 words; a multiple of 4).
// stdout: per tile "tile t words W lo_a hi_a lo_b hi_b base_a base_b" (W: 1 when both word arrays are equal, then how many words are
// set), per row "top j a b", then "clear ok|bad".
#include <cstdio>
#include <vector>

#include "../slab/kernels/qsa_union.hpp"

using namespace slab::qsa;

int main() {
    unsigned rows, limit, P;
    if (scanf("%u %u %u", &rows, &limit, &P) != 3 || rows % kTileRows != 0 || limit % kCompress != 0) {
        return 2;
    }
    std::vector<uint32_t> ids(size_t(rows) * 512), rows_ids(size_t(rows) * 2080);
    for (auto& v : ids) {
        if (scanf("%u", &v) != 1) {
            return 2;
        }
    }
    for (auto& v : rows_ids) {
        if (scanf("%u", &v) != 1) {
            return 2;
        }
    }
    const uint32_t nblocks = limit / kCompress;
    std::vector<uint32_t> wa(nblocks, 0), wb(nblocks, 0), ta(kTileRows), tb(kTileRows);
    bool clear = true;
    for (unsigned t = 0; t < rows / kTileRows; t++) {
        Range ra{0xFFFFFFFFu, 0}, rb{0xFFFFFFFFu, 0};
        for (unsigned r = 0; r < kTileRows; r++) {
            const unsigned j = t * kTileRows + r;
            mark_row(&rows_ids[size_t(j) * 2080], 2080, limit, r, wa.data(), ra, ta[r]);
            mark_blocks(&ids[size_t(j) * 512], 512, P + j, limit, r, wb.data(), rb, tb[r]);
            printf("top %u %u %u\n", j, ta[r], tb[r]);
        }
        unsigned set = 0;
        bool same = true;
        for (uint32_t b = 0; b < nblocks; b++) {
            same &= wa[b] == wb[b];
            set += wa[b] != 0;
        }
        printf("tile %u words %d %u %u %u %u %u %u %u\n", t, same ? 1 : 0, set, ra.lo, ra.hi, rb.lo, rb.hi, tile_base(ta.data(), kTileRows),
               tile_base(tb.data(), kTileRows));
        clear_words(wa.data(), ra);
        clear_words(wb.data(), rb);
        for (uint32_t b = 0; b < nblocks; b++) {
            clear &= wa[b] == 0 && wb[b] == 0;
        }
    }
    printf("clear %s\n", clear ? "ok" : "bad");
    return 0;
}
