// SPDX-License-Identifier: Apache-2.0
// tt-strata qsa.slab option 2, the split's merge program, writer (docs/tt/prefill-rp3-qsa.md §9): the compute's persistent column
// identity (normalize_row_streaming's row sum; as qsa_writer.cpp writes it, with local stores), then, for a tile the attend program left
// in segments (the reader's cb_wctrl page: the segment count, 0 for a tile already done), its QH x vDHt merged and normalized tiles to the
// output [1, 6, rows, 256] TILE. It writes only, on its own NOC (moe_write.hpp Writes<false>).
// Named compile-time args: QH, vDHt, rows. Common runtime args: 0 the output. Runtime args: 0 the tile.
#include "api/dataflow/dataflow_api.h"
#include "moe_write.hpp"
#include "qsa_cbs.hpp"

using namespace slab;
using namespace slab::qsa;

constexpr uint32_t QH = get_named_compile_time_arg_val("QH");
constexpr uint32_t vDHt = get_named_compile_time_arg_val("vDHt");
constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
constexpr uint32_t kTileBytes = 2048;
constexpr uint16_t kOne = 0x3F80;                             // bf16 1.0
using Wr = Writes<false>;

void kernel_main() {
    const InterleavedAddrGen<true> out{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kTileBytes};
    const uint32_t t = get_arg_val<uint32_t>(0);
    cb_reserve_back(cb_col_identity, 1);                            // column 0 of faces 0 and 2 = 1.0, the rest 0 (qsa_writer.cpp)
    volatile tt_l1_ptr uint16_t* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_col_identity));
    for (uint32_t i = 0; i < 1024; i++) {
        p[i] = 0;
    }
    for (uint32_t face = 0; face < 4; face += 2) {
        for (uint32_t r = 0; r < 16; r++) {
            p[face * 256 + r * 16] = kOne;
        }
    }
    cb_push_back(cb_col_identity, 1);
    cb_wait_front(cb_wctrl, 1);
    invalidate_l1_cache();
    const uint32_t segs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_wctrl))[0];
    cb_pop_front(cb_wctrl, 1);
    if (segs == 0) {
        return;
    }
    Wr::begin();
    cb_wait_front(cb_out, QH * vDHt);
    const uint32_t src = get_read_ptr(cb_out);
    for (uint32_t h = 0; h < QH; h++) {
        for (uint32_t c = 0; c < vDHt; c++) {
            const uint8_t noc = Wr::noc(h * vDHt + c);
            Wr::write(src + (h * vDHt + c) * kTileBytes, out.get_noc_addr((h * (rows / 32) + t) * vDHt + c, 0, noc), kTileBytes, noc);
        }
    }
    Wr::flushed();
    cb_pop_front(cb_out, QH * vDHt);
    Wr::end();
}
