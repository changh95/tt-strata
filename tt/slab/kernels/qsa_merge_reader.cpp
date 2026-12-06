// SPDX-License-Identifier: Apache-2.0
// tt-strata qsa.slab option 2, the split's merge program, reader (docs/tt/prefill-rp3-qsa.md §9): for this core's query tile, the cores
// whose segments hold it (qsa_split.hpp tile_cores, from the same key counts the attend program partitioned; slot k + t each). A tile one
// core held whole is done (its rows are in the output): a control page of 0. Otherwise a control page with the segment count (to the
// compute, and to the writer through cb_wctrl), then two passes over the segments' partial statistics and outputs (the attend writer's
// slots): first every segment's running max (cb_m_in, QH tiles), for the tile's overall max; then per segment its max, its sum
// (cb_l_in, QH tiles) and its unnormalized output (cb_o_in, QH x vDHt tiles). It reads only, on its own NOC, with the plain barrier.
// APIs (tt-metal pinned tree): InterleavedAddrGen::get_noc_addr, dataflow_api_addrgen.h:281-303; noc_async_read / noc_async_read_barrier,
// dataflow_api.h; cb_reserve_back / cb_push_back / get_write_ptr.
// Named compile-time args: QH, vDHt, Skt, tiles, cores (the attend program's). Common runtime args: 0 the counts, 1 the partial outputs,
// 2 the partial statistics. Runtime args: 0 the tile.
#include "api/dataflow/dataflow_api.h"
#include "qsa_cbs.hpp"
#include "qsa_split.hpp"

using namespace slab::qsa;

constexpr uint32_t QH = get_named_compile_time_arg_val("QH");
constexpr uint32_t vDHt = get_named_compile_time_arg_val("vDHt");
constexpr uint32_t Skt = get_named_compile_time_arg_val("Skt");
constexpr uint32_t tiles = get_named_compile_time_arg_val("tiles");
constexpr uint32_t cores = get_named_compile_time_arg_val("cores");
constexpr uint32_t kChunk = Skt * 32;
constexpr uint32_t kTileBytes = 2048;
constexpr uint32_t kDramAlign = 64;
// the scratch CB (tt/slab/qsa.py SplitShape.merge_cb_pages): the tiles' counts pages, then the key counts, chunk counts and prefix sums
constexpr uint32_t S_COUNTS = 0, S_K = S_COUNTS + tiles * kDramAlign, S_N = S_K + tiles * 4, S_P = S_N + tiles * 4,
                   S_END = S_P + tiles * 4;

template <typename A>
void read_tiles(const A& gen, uint32_t first, uint32_t count, uint32_t cb) {
    cb_reserve_back(cb, count);
    const uint32_t l1 = get_write_ptr(cb);
    for (uint32_t i = 0; i < count; i++) {
        noc_async_read(gen.get_noc_addr(first + i), l1 + i * kTileBytes, kTileBytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb, count);
}

void kernel_main() {
    const InterleavedAddrGen<true> counts{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kDramAlign};
    const InterleavedAddrGen<true> part_o{.bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = kTileBytes};
    const InterleavedAddrGen<true> part_ml{.bank_base_address = get_common_arg_val<uint32_t>(2), .page_size = kTileBytes};
    const uint32_t t = get_arg_val<uint32_t>(0);

    cb_reserve_back(cb_scratch, 1);
    const uint32_t base_l1 = get_write_ptr(cb_scratch);
    uint32_t* K = reinterpret_cast<uint32_t*>(base_l1 + S_K);
    uint32_t* n = reinterpret_cast<uint32_t*>(base_l1 + S_N);
    uint32_t* P = reinterpret_cast<uint32_t*>(base_l1 + S_P);
    for (uint32_t i = 0; i < tiles; i++) {
        noc_async_read(counts.get_noc_addr(i), base_l1 + S_COUNTS + i * kDramAlign, kDramAlign);
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < tiles; i++) {
        K[i] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base_l1 + S_COUNTS + i * kDramAlign)[0];
    }
    const uint32_t total = tile_chunks(K, tiles, kChunk, n, P);
    uint32_t first, last;
    tile_cores(n, P, total, cores, t, first, last);
    const uint32_t segs = last > first ? last - first + 1 : 0u;       // a tile held whole by one core is not merged

    cb_reserve_back(cb_ctrl, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl))[0] = segs;
    cb_push_back(cb_ctrl, 1);
    cb_reserve_back(cb_wctrl, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_wctrl))[0] = segs;
    cb_push_back(cb_wctrl, 1);
    if (segs == 0) {
        return;
    }
    for (uint32_t k = first; k <= last; k++) {                         // pass 1: the maxima
        read_tiles(part_ml, (k + t) * 2 * QH, QH, cb_m_in);
    }
    for (uint32_t k = first; k <= last; k++) {                         // pass 2: max, sum, output of each segment
        read_tiles(part_ml, (k + t) * 2 * QH, QH, cb_m_in);
        read_tiles(part_ml, (k + t) * 2 * QH + QH, QH, cb_l_in);
        read_tiles(part_o, (k + t) * QH * vDHt, QH * vDHt, cb_o_in);
    }
}
