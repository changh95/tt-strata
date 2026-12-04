// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP1 slab MoE, phase C (combine), reader. Per unit (row tile rt, chunk ch, planes P), see tt/slab/moe_work.py: the token
// table's page for rt (per token: its local slot count, then the gathered rows of its local slots in slot order), then P planes, each the
// 32 tokens' 1,024 B (512 columns from 512 ch) of their p-th local slot's contribution row (ROW_MAJOR [G * 32, 2560], page per row), or
// a zeroed L1 run for a token with fewer slots; pushed as a fixed 10-plane slot (160 tiles' worth).
// APIs: as moe_a_reader.cpp.
// Runtime args: 0 the core's list slot. Common runtime args: 0 list tensor, 1 token table, 2 contribution buffer.
#include "api/dataflow/dataflow_api.h"
#include "moe_common.hpp"

using namespace slab;

constexpr uint32_t cb_list = 0, cb_planes = 1, cb_scratch = 2;
constexpr uint32_t list_bytes = get_named_compile_time_arg_val("list_bytes");
constexpr uint32_t kTokPageBytes = 32 * kTokWords * 4;                // 2,048
constexpr uint32_t kPlaneBytes = 32 * kCombineRowBytes;               // 32,768
constexpr uint32_t kPlaneSlot = kMaxPlanes * kCombineTiles;           // 160 tiles

void kernel_main() {
    const uint32_t slot = get_arg_val<uint32_t>(0);
    const InterleavedAddrGen<true> lists{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = list_bytes};
    const InterleavedAddrGen<true> toks{.bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = kTokPageBytes};
    const InterleavedAddrGen<true> contrib{.bank_base_address = get_common_arg_val<uint32_t>(2), .page_size = kContribRowBytes};

    cb_reserve_back(cb_list, 1);
    const uint32_t list_l1 = get_write_ptr(cb_list);
    noc_async_read(lists.get_noc_addr(slot), list_l1, list_bytes);
    const uint32_t tab_l1 = get_write_ptr(cb_scratch);
    const uint32_t zero_l1 = tab_l1 + kTokPageBytes;
    volatile tt_l1_ptr uint32_t* zero = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1);
    for (uint32_t i = 0; i < kCombineRowBytes / 4; i++) {
        zero[i] = 0;
    }
    noc_async_read_barrier();
    cb_push_back(cb_list, 1);

    volatile tt_l1_ptr uint32_t* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(list_l1);
    volatile tt_l1_ptr uint32_t* tab = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tab_l1);
    const uint32_t n = list[0];
    uint32_t cached = kPad;
    for (uint32_t u = 0; u < n; u++) {
        volatile tt_l1_ptr uint32_t* w = list + 1 + kCombineWords * u;
        const uint32_t rt = w[0], ch = w[1], planes = w[2];
        if (rt != cached) {
            noc_async_read(toks.get_noc_addr(rt), tab_l1, kTokPageBytes);
            noc_async_read_barrier();
            cached = rt;
        }
        cb_reserve_back(cb_planes, kPlaneSlot);
        const uint32_t base = get_write_ptr(cb_planes);
        for (uint32_t p = 0; p < planes; p++) {
            for (uint32_t r = 0; r < 32; r++) {
                const uint32_t count = tab[r * kTokWords];
                const uint64_t src = p < count ? contrib.get_noc_addr(tab[r * kTokWords + 1 + p], ch * kCombineRowBytes)
                                               : get_noc_addr(zero_l1);
                noc_async_read(src, base + p * kPlaneBytes + r * kCombineRowBytes, kCombineRowBytes);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_planes, kPlaneSlot);
    }
}
