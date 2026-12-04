// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP3a: the slab QSA reader's union and membership (tt/slab/kernels/qsa_union.hpp) run on the host, as the reader runs it
// for one query tile, for tt/tests/test_slab_qsa_union.py to compare with the rows' own lists (tt/slab/qsa_stats.py).
// stdin: "rows cap base blocks chunk", then `rows` lines of `cap` ids (0xFFFFFFFF sentinels). `blocks`: the size of the word array
// (the allocated context / 4); `chunk`: keys per chunk.
// Ids past the word array are left in: mark_row must pass over them (AddressSanitizer would catch a write past `words`).
// stdout: "count n" (the row list lengths' sum), "base", "keys", "nchunks" (chunk_count), "slot0" (chunk_key of an empty chunk), then per
// chunk "chunk c n" and n lines "key u col", then "mask c t" and the 1024 values
// of key tile t of chunk c (tile order) for the first chunk's tiles, "full c t 0|1" for every key tile, "mask32 c t 1|0" (mask_tile32
// equals mask_tile) for every key tile, "clear ok|bad" at the end.
#include <cstdio>
#include <vector>

#include "../slab/kernels/qsa_union.hpp"

using namespace slab::qsa;

int main() {
    unsigned rows, cap, base, blocks, chunk;
    if (scanf("%u %u %u %u %u", &rows, &cap, &base, &blocks, &chunk) != 5 || rows > kTileRows || chunk % 32 != 0) {
        return 2;
    }
    std::vector<uint32_t> ids(rows * cap);
    for (auto& v : ids) {
        if (scanf("%u", &v) != 1) {
            return 2;
        }
    }
    std::vector<uint32_t> words(blocks, 0), keys(chunk), cols(chunk);
    std::vector<uint16_t> tile(1024);
    std::vector<uint32_t> tile32(512), rowbits(32);
    Range rg{0xFFFFFFFFu, 0};
    unsigned count = 0;
    std::vector<uint32_t> tops(rows);
    for (unsigned r = 0; r < rows; r++) {
        count += mark_row(&ids[r * cap], cap, blocks * kCompress, r, words.data(), rg, tops[r]);
    }
    printf("count %u\n", count);
    printf("base %u\n", tile_base(tops.data(), rows));
    const uint32_t nkeys = count_keys(words.data(), rg, base);
    printf("keys %u\n", nkeys);
    printf("nchunks %u\n", chunk_count(nkeys, chunk));
    printf("slot0 %u\n", chunk_key(keys.data(), 0, 5));
    Cursor cur{0, 0};
    for (unsigned c = 0;; c++) {
        const uint32_t n = next_chunk(words.data(), rg, base, cur, keys.data(), cols.data(), chunk);
        if (n == 0) {
            break;
        }
        printf("chunk %u %u\n", c, n);
        for (uint32_t k = 0; k < n; k++) {
            printf("key %u %u\n", keys[k], cols[k]);
        }
        for (uint32_t t = 0; t < chunk / 32; t++) {
            const uint32_t m = n > t * 32 ? (n - t * 32 < 32 ? n - t * 32 : 32) : 0;
            printf("full %u %u %d\n", c, t, full_tile(&cols[t * 32], m) ? 1 : 0);
            mask_tile(&cols[t * 32], m, tile.data());
            mask_tile32(&cols[t * 32], m, rowbits.data(), tile32.data());
            bool same = true;
            for (uint32_t e = 0; e < 512; e++) {
                same &= tile32[e] == (tile[2 * e] | (uint32_t(tile[2 * e + 1]) << 16));
            }
            printf("mask32 %u %u %d\n", c, t, same ? 1 : 0);
            if (c == 0) {
                printf("mask %u %u", c, t);
                for (uint32_t i = 0; i < 1024; i++) {
                    printf(" %u", tile[i]);
                }
                printf("\n");
            }
        }
    }
    clear_words(words.data(), rg);
    bool clear = true;
    for (auto w : words) {
        clear &= w == 0;
    }
    printf("clear %s\n", clear ? "ok" : "bad");
    return 0;
}
