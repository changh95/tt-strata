// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP1 slab MoE, phase C (combine), reader. Per unit (row tile rt, role ch, planes P), see tt/slab/moe_work.py: the token
// table's page for rt (per token: its local slot count, then the gathered rows of its local slots in slot order), then P planes, each the
// 32 tokens' 640 B (the role's 320 columns) of their p-th local slot's contribution row q: 640 B at row q % 32 of the contribution block
// (q / 32, ch) (moe_common.hpp contrib_page), or a zeroed L1 run for a token with fewer slots; pushed as a fixed 10-plane slot (100
// tiles' worth). c_rd2: the plane reads alternate between NOC 0 and NOC 1 on a transaction id, waited for per id (moe_read.hpp
// RowReads; the core's writer issues no reads); otherwise the reader's NOC with the plain barrier.
// APIs: as moe_a_reader.cpp and moe_read.hpp; noc_async_read (src, dst, size, noc), tt_metal/hw/inc/api/dataflow/dataflow_api.h:547;
// InterleavedAddrGen::get_noc_addr (id, offset, noc), tt_metal/hw/inc/internal/dataflow/dataflow_api_addrgen.h:292; get_noc_addr
// (l1 addr, noc), :272.
// The contribution blocks of row tiles below N come from the L1 store, the rest from the DRAM scratch (moe_store.hpp, docs §21).
// Runtime args: 0 the core's list slot. Common runtime args: 0 list tensor, 1 token table, 2 contribution buffer (DRAM), 3 the L1 store,
// 4 its pages (8 N).
#include "api/dataflow/dataflow_api.h"
#include "moe_common.hpp"
#include "moe_read.hpp"
#include "moe_store.hpp"

using namespace slab;

constexpr uint32_t cb_list = 0, cb_planes = 1, cb_scratch = 2;
constexpr uint32_t list_bytes = get_named_compile_time_arg_val("list_bytes");
constexpr bool kTwoNoc = get_named_compile_time_arg_val("c_rd2") != 0;
using R = RowReads<kTwoNoc>;
constexpr uint32_t kTokPageBytes = 32 * kTokWords * 4;                // 2,048
constexpr uint32_t kPlaneBytes = 32 * kCombineRowBytes;               // 20,480
constexpr uint32_t kPlaneSlot = kMaxPlanes * kCombineTiles;           // 100 tiles

void kernel_main() {
    const uint32_t slot = get_arg_val<uint32_t>(0);
    const InterleavedAddrGen<true> lists{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = list_bytes};
    const InterleavedAddrGen<true> toks{.bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = kTokPageBytes};
    const ContribStore contrib =
        contrib_store(get_common_arg_val<uint32_t>(2), get_common_arg_val<uint32_t>(3), get_common_arg_val<uint32_t>(4));

    R::begin();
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
        R::start();
        for (uint32_t p = 0; p < planes; p++) {
            for (uint32_t r = 0; r < 32; r++) {
                const uint32_t count = tab[r * kTokWords];
                const uint8_t noc = R::noc(r);
                uint64_t src;
                if (p < count) {
                    const uint32_t q = tab[r * kTokWords + 1 + p];
                    src = contrib.get_noc_addr(contrib_page(q / 32, ch), (q % 32) * kCombineRowBytes, noc);
                } else {
                    src = get_noc_addr(zero_l1, noc);
                }
                R::read(src, base + p * kPlaneBytes + r * kCombineRowBytes, kCombineRowBytes, noc);
            }
        }
        R::wait();
        cb_push_back(cb_planes, kPlaneSlot);
    }
}
