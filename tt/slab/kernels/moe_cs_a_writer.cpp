// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 slab MoE on the column-split layout (docs/tt/prefill-rp1-slab-moe.md §20; tt/slab/moe_cs.py), phase A' (gate/up),
// writer: each row tile's cb_a slot (5 tiles: a for the chip's 5 intermediate tiles) to the a scratch, TILE bf16 [G * 32, 160]
// interleaved in DRAM: row tile g's tile j is page g * 5 + j. It issues no NOC reads (the core's reads are the reader's).
// APIs: as moe_a_writer.cpp (InterleavedAddrGen, tt_metal/hw/inc/internal/dataflow/dataflow_api_addrgen.h:281-303; the writes,
// moe_write.hpp; cb_wait_front / cb_pop_front / get_read_ptr, tt_metal/hw/inc/api/dataflow/dataflow_api.h:479 / :260 / :346).
// probe: kProbeNoWrites pops the slots unwritten (timing only). wr_noc2: the writes over both NOCs on a transaction id (moe_write.hpp).
// Common runtime args: 0 the a scratch's address. The list page comes from the reader (cb_list).
#include "api/dataflow/dataflow_api.h"
#include "moe_common.hpp"
#include "moe_write.hpp"

using namespace slab;

constexpr uint32_t cb_list = 0, cb_a = 16;
constexpr uint32_t probe = get_named_compile_time_arg_val("probe");
constexpr bool kWrites = (probe & kProbeNoWrites) == 0;
using Wr = Writes<get_named_compile_time_arg_val("wr_noc2") != 0>;

void kernel_main() {
    const InterleavedAddrGen<true> as{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kBf16Tile};
    Wr::begin();
    cb_wait_front(cb_list, 1);
    volatile tt_l1_ptr uint32_t* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_list));
    const uint32_t n = list[0];
    for (uint32_t u = 0; u < n; u++) {
        volatile tt_l1_ptr uint32_t* w = list + 1 + kUnitWords * u;
        const uint32_t g0 = w[1], mt = w[2];
        for (uint32_t rt = 0; rt < mt; rt++) {
            cb_wait_front(cb_a, kCsCols);
            const uint32_t src = get_read_ptr(cb_a);
            if constexpr (kWrites) {
                for (uint32_t j = 0; j < kCsCols; j++) {
                    const uint8_t noc = Wr::noc(j);
                    Wr::write(src + j * kBf16Tile, as.get_noc_addr((g0 + rt) * kCsCols + j, 0, noc), kBf16Tile, noc);
                }
                Wr::flushed();
            }
            cb_pop_front(cb_a, kCsCols);
        }
    }
    Wr::end();
}
