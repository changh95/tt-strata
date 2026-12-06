// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 slab MoE, the contribution store (docs/tt/prefill-rp1-slab-moe.md §21): the blocks of gathered row tiles g < N sit in an
// L1 interleaved buffer allocated per call between phases A and C, the rest in the DRAM scratch at the same page index. Both buffers have
// 20,480 B pages, and contrib_page(g, role) lies in [8 g, 8 g + 8), so the pages below 8 N are exactly the blocks of row tiles below N.
// Phase B's writer and phase C's reader take their addresses here; nothing else changes (the same bytes, the same summation order).
// N = 0: every page in DRAM (the L1 base is then never read).
// APIs: InterleavedAddrGen<DRAM> (DRAM true: the DRAM banks; false: the L1 banks, one per worker core) and its get_noc_addr (id, offset,
// noc), tt_metal/hw/inc/internal/dataflow/dataflow_api_addrgen.h:281-305 (L1 bank tables :28-59).
#pragma once

#include "api/dataflow/dataflow_api.h"
#include "moe_common.hpp"

namespace slab {

struct ContribStore {
    const InterleavedAddrGen<true> dram;
    const InterleavedAddrGen<false> l1;
    const uint32_t l1_pages;  // 8 N

    FORCE_INLINE uint64_t get_noc_addr(uint32_t page, uint32_t offset, uint8_t noc) const {
        return page < l1_pages ? l1.get_noc_addr(page, offset, noc) : dram.get_noc_addr(page, offset, noc);
    }
};

// The store from three common runtime args: the DRAM scratch, the L1 buffer (0 when N = 0), 8 N.
FORCE_INLINE ContribStore contrib_store(uint32_t dram_addr, uint32_t l1_addr, uint32_t l1_pages) {
    return ContribStore{
        .dram = {.bank_base_address = dram_addr, .page_size = kContribBlockBytes},
        .l1 = {.bank_base_address = l1_addr, .page_size = kContribBlockBytes},
        .l1_pages = l1_pages};
}

}  // namespace slab
