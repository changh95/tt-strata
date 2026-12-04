// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP1 slab MoE, phase C (combine), writer: each unit's 10 tiles (one role's 320 columns) to the partial, TILE bf16 [R, 2560]
// interleaved in DRAM, tile (rt, 10 ch + j) at page rt * 80 + 10 ch + j. wr_noc2: the tiles alternate between NOC 0 and NOC 1 (the
// core's reader issues no writes). It issues no NOC reads.
// APIs: as moe_a_writer.cpp. Common runtime args: 0 the partial's address. The list page comes from the reader (cb_list).
#include "api/dataflow/dataflow_api.h"
#include "moe_common.hpp"

using namespace slab;

constexpr uint32_t cb_list = 0, cb_out = 16;
constexpr bool kTwoNoc = get_named_compile_time_arg_val("wr_noc2") != 0;
inline uint8_t wr_noc(uint32_t i) { return (kTwoNoc && (i & 1)) ? (noc_index == 0 ? 1 : 0) : noc_index; }

void kernel_main() {
    const InterleavedAddrGen<true> out{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kBf16Tile};
    cb_wait_front(cb_list, 1);
    volatile tt_l1_ptr uint32_t* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_list));
    const uint32_t n = list[0];
    for (uint32_t u = 0; u < n; u++) {
        volatile tt_l1_ptr uint32_t* w = list + 1 + kCombineWords * u;
        const uint32_t rt = w[0], ch = w[1];
        cb_wait_front(cb_out, kCombineTiles);
        const uint32_t src = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < kCombineTiles; j++) {
            const uint8_t noc = wr_noc(j);
            noc_async_write(src + j * kBf16Tile, out.get_noc_addr(rt * kHt + ch * kCombineTiles + j, 0, noc), kBf16Tile, noc);
        }
        noc_async_writes_flushed(noc_index);
        if constexpr (kTwoNoc) {
            noc_async_writes_flushed(noc_index == 0 ? 1 : 0);
        }
        cb_pop_front(cb_out, kCombineTiles);
    }
    noc_async_write_barrier(noc_index);
    if constexpr (kTwoNoc) {
        noc_async_write_barrier(noc_index == 0 ? 1 : 0);
    }
}
