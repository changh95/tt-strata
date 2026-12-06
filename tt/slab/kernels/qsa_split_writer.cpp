// SPDX-License-Identifier: Apache-2.0
// tt-strata qsa.slab option 2, the split's attend program, writer (docs/tt/prefill-rp3-qsa.md §9): as the slab writer (qsa_writer.cpp:
// the compute's two persistent tiles, then per chunk the reader's key columns into the mask tiles), per segment of this core (the count
// from the reader's first cb_cols page): after the segment's last chunk, a tile held whole goes to the output ([1, 6, rows, 256] TILE,
// normalized by the compute), any other segment's unnormalized output to its slot of the partial outputs and its running max and sum
// (cb_ml, QH tiles each) to its slot of the partial statistics, for the merge program. The tile, slot and flag come in the segment's
// cb_cols pages. It writes only, on its own NOC (moe_write.hpp Writes<false>).
// Named compile-time args: QH, vDHt, rows, Skt. Common runtime args: 0 the output, 1 the partial outputs ([slots x QH x vDHt] tiles),
// 2 the partial statistics ([slots x 2 QH] tiles: the max, then the sum).
#include "api/dataflow/dataflow_api.h"
#include "moe_write.hpp"
#include "qsa_cbs.hpp"
#include "qsa_union.hpp"

using namespace slab;
using namespace slab::qsa;

constexpr uint32_t QH = get_named_compile_time_arg_val("QH");
constexpr uint32_t vDHt = get_named_compile_time_arg_val("vDHt");
constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
constexpr uint32_t Skt = get_named_compile_time_arg_val("Skt");
constexpr uint32_t kTileBytes = 2048;
constexpr uint16_t kOne = 0x3F80;                             // bf16 1.0
using Wr = Writes<false>;

void persistent_tile(uint32_t cb, bool col_identity) {
    cb_reserve_back(cb, 1);
    volatile tt_l1_ptr uint16_t* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb));
    for (uint32_t i = 0; i < 1024; i++) {
        p[i] = 0;
    }
    if (col_identity) {
        for (uint32_t face = 0; face < 4; face += 2) {                  // faces 0 and 2: column 0 of rows 0..31
            for (uint32_t r = 0; r < 16; r++) {
                p[face * 256 + r * 16] = kOne;
            }
        }
    } else {
        for (uint32_t face = 0; face < 4; face++) {                     // row 0 of each face
            for (uint32_t c = 0; c < 16; c++) {
                p[face * 256 + c] = kOne;
            }
        }
    }
    cb_push_back(cb, 1);
}

void kernel_main() {
    const InterleavedAddrGen<true> out{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kTileBytes};
    const InterleavedAddrGen<true> part_o{.bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = kTileBytes};
    const InterleavedAddrGen<true> part_ml{.bank_base_address = get_common_arg_val<uint32_t>(2), .page_size = kTileBytes};
    persistent_tile(cb_scale, false);
    persistent_tile(cb_col_identity, true);
    cb_reserve_back(cb_wscratch, 1);
    uint32_t* rowbits = reinterpret_cast<uint32_t*>(get_write_ptr(cb_wscratch));
    cb_wait_front(cb_cols, 1);                                          // the reader's first page: this core's segment count
    invalidate_l1_cache();
    const uint32_t segs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_cols))[0];
    cb_pop_front(cb_cols, 1);
    Wr::begin();
    for (uint32_t s = 0; s < segs; s++) {
        uint32_t t = 0, slot = 0, partial = 0;
        for (bool last = false; !last;) {
            cb_wait_front(cb_cols, 1);
            invalidate_l1_cache();
            volatile tt_l1_ptr uint32_t* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_cols));
            const uint32_t n = page[0];
            last = page[1] != 0;
            t = page[2];
            slot = page[3];
            partial = page[4];
            cb_reserve_back(cb_mask, Skt);
            const uint32_t mask_l1 = get_write_ptr(cb_mask);
            for (uint32_t kt = 0; kt < Skt; kt++) {
                const uint32_t m = n > kt * 32 ? (n - kt * 32 < 32 ? n - kt * 32 : 32) : 0;
                mask_tile32(page + COLS_HEAD + kt * 32, m, rowbits, reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mask_l1 + kt * kTileBytes));
            }
            cb_push_back(cb_mask, Skt);
            cb_pop_front(cb_cols, 1);
        }
        cb_wait_front(cb_out, QH * vDHt);
        const uint32_t src = get_read_ptr(cb_out);
        for (uint32_t h = 0; h < QH; h++) {
            for (uint32_t c = 0; c < vDHt; c++) {
                const uint8_t noc = Wr::noc(h * vDHt + c);
                const uint64_t dst = partial ? part_o.get_noc_addr((slot * QH + h) * vDHt + c, 0, noc)
                                             : out.get_noc_addr((h * (rows / 32) + t) * vDHt + c, 0, noc);
                Wr::write(src + (h * vDHt + c) * kTileBytes, dst, kTileBytes, noc);
            }
        }
        if (partial) {
            cb_wait_front(cb_ml, 2 * QH);
            const uint32_t ml = get_read_ptr(cb_ml);
            for (uint32_t j = 0; j < 2 * QH; j++) {
                const uint8_t noc = Wr::noc(j);
                Wr::write(ml + j * kTileBytes, part_ml.get_noc_addr(slot * 2 * QH + j, 0, noc), kTileBytes, noc);
            }
        }
        Wr::flushed();
        cb_pop_front(cb_out, QH * vDHt);
        if (partial) {
            cb_pop_front(cb_ml, 2 * QH);
        }
    }
    Wr::end();
}
