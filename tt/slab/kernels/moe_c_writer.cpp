// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP1 slab MoE, phase C (combine), writer: each unit's 16 tiles to the partial, TILE bf16 [R, 2560] interleaved in DRAM,
// tile (rt, 16 ch + j) at page rt * 80 + 16 ch + j.
// APIs: as moe_a_writer.cpp. Common runtime args: 0 the partial's address. The list page comes from the reader (cb_list).
#include "api/dataflow/dataflow_api.h"
#include "moe_common.hpp"

using namespace slab;

constexpr uint32_t cb_list = 0, cb_out = 16;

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
            noc_async_write(src + j * kBf16Tile, out.get_noc_addr(rt * kHt + ch * kCombineTiles + j), kBf16Tile);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, kCombineTiles);
    }
    noc_async_write_barrier();
}
