// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP2b (docs/tt/prefill-rp2b-gdn.md §3): where a slab's next FIR history comes from, for gdn_post_reader_norm.cpp and
// gdn_post_writer_norm.cpp. The history is the slab's rows A - 3 .. A - 1 of q | k | v (demo ttnn/gdn.py:3233-3268), A its committed
// rows: T for a full slab; for a padded slab the count of 1.0 rows of the slab pad's mask [1, 1, T, 1] fp32 (1.0 below A, 0.0 from A
// on: demo ttnn/slab_pad.py:80-99), any count in [33, T) (the tail fold, docs/tt/prefill-tail-fold.md §3; without it a multiple of
// 32). So the three rows lie in one tile row or straddle two.
// committed_rows: a binary search on the first word of each mask tile (row 0, column 0 of tile c: mask[32 c]) for the last tile with a
// committed row, then that tile's column 0 counted; about log2(NC) + 1 dependent DRAM reads, once per kernel, each landed in `scratch`
// (one fp32 tile of L1 the caller owns).
#pragma once

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

namespace gdn {
constexpr uint32_t fp32_one_bits = 0x3F800000u;
constexpr uint32_t tile_rows_ = 32;

constexpr uint32_t column0(uint32_t row) { return ((row >> 4) * 2) * 256 + (row & 15) * 16; }  // element (row, 0) of a tile

template <typename Accessor>
uint32_t read_word0(const Noc& noc, const Accessor& mask, uint32_t page, uint32_t scratch) {
    noc.async_read(mask, CoreLocalMem<uint32_t>(scratch), mask.get_aligned_page_size(), {.page_id = page}, {});
    noc.async_read_barrier();
    return CoreLocalMem<volatile uint32_t>(scratch)[0];
}

template <bool padded, typename Accessor>
uint32_t committed_rows(const Noc& noc, const Accessor& mask, uint32_t chunks, uint32_t scratch) {
    if constexpr (!padded) {
        return chunks * tile_rows_;
    } else {
        uint32_t lo = 0, hi = chunks - 1;  // tile 0 holds committed rows: a padded slab commits at least 33
        while (lo < hi) {
            const uint32_t mid = (lo + hi + 1) / 2;
            if (read_word0(noc, mask, mid, scratch) == fp32_one_bits) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        read_word0(noc, mask, lo, scratch);  // the whole last committed tile: count its committed rows (a prefix)
        const CoreLocalMem<volatile uint32_t> word(scratch);
        uint32_t n = 0;
        while (n < tile_rows_ && word[column0(n)] == fp32_one_bits) {
            ++n;
        }
        return lo * tile_rows_ + n;
    }
}
}  // namespace gdn
