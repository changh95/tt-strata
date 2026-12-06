// SPDX-License-Identifier: Apache-2.0
// tt-strata qsa.slab option 2: the split's partition (tt/slab/kernels/qsa_split.hpp) on the host, for tt/tests/test_slab_qsa_split.py.
// stdin: "tiles cores chunk", then `tiles` key counts K_t. Each core's view is computed on its own, from its own copy of the counts (as
// each RISC-V computes it from the counts it read): per core k "core k lo hi", then "seg k tile c0 c1 slot whole" per segment; per tile
// "tile t first last" (tile_cores, computed on its own too), then "total T".
#include <cstdio>
#include <vector>

#include "../slab/kernels/qsa_split.hpp"

using namespace slab::qsa;

int main() {
    unsigned tiles, cores, chunk;
    if (scanf("%u %u %u", &tiles, &cores, &chunk) != 3 || tiles == 0 || cores == 0 || chunk == 0) {
        return 2;
    }
    std::vector<uint32_t> K(tiles);
    for (auto& v : K) {
        if (scanf("%u", &v) != 1) {
            return 2;
        }
    }
    uint32_t total = 0;
    for (unsigned k = 0; k < cores; k++) {
        std::vector<uint32_t> mine(K), n(tiles), P(tiles);       // this core's own copy and arrays
        std::vector<Seg> seg(tiles);
        total = tile_chunks(mine.data(), tiles, chunk, n.data(), P.data());
        uint32_t lo, hi;
        core_range(total, cores, k, lo, hi);
        printf("core %u %u %u\n", k, lo, hi);
        const uint32_t m = core_segments(n.data(), P.data(), tiles, total, cores, k, seg.data());
        for (uint32_t i = 0; i < m; i++) {
            printf("seg %u %u %u %u %u %d\n", k, seg[i].tile, seg[i].c0, seg[i].c1, seg[i].slot, seg[i].whole ? 1 : 0);
        }
    }
    for (unsigned t = 0; t < tiles; t++) {
        std::vector<uint32_t> mine(K), n(tiles), P(tiles);
        const uint32_t tot = tile_chunks(mine.data(), tiles, chunk, n.data(), P.data());
        uint32_t first, last;
        tile_cores(n.data(), P.data(), tot, cores, t, first, last);
        printf("tile %u %u %u\n", t, first, last);
    }
    printf("total %u\n", total);
    return 0;
}
