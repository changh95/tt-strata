// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP3a slab QSA attention, writer (docs/tt/prefill-rp3-qsa.md §4): first the compute's two persistent tiles, written with
// local stores (no NOC): the reduce scaler (bf16 1.0 in row 0 of each face, as tt-metal's prepare_reduce_scaler fills it for
// Float16_b, ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.inl:48-64) and the column identity (column 0 of faces 0 and 2 = 1.0, as
// generate_bcast_col_scalar, ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar.hpp; the rest zero); then per work item its QH x vDHt
// output tiles to [1, 6, rows, 256] TILE, after the item's mask tiles: per chunk the reader's key columns (cb_cols) become the Skt
// mask tiles of the compute (cb_mask; qsa_union.hpp mask_tile32, with local stores) until the page that says it is the item's last.
// It writes only, on its own NOC (moe_write.hpp Writes<false>); it issues no NOC reads.
// probe (timing only; 0 everywhere else): bit 2 no mask fill (the pages still go). The values are then wrong.
// Named compile-time args: QH, vDHt, groups, rows, Skt, probe. Common runtime args: 0 the output. Runtime args: 0 the item count, then
// the items.
#include "api/dataflow/dataflow_api.h"
#include "moe_write.hpp"
#include "qsa_cbs.hpp"
#include "qsa_union.hpp"

using namespace slab;
using namespace slab::qsa;

constexpr uint32_t QH = get_named_compile_time_arg_val("QH");
constexpr uint32_t vDHt = get_named_compile_time_arg_val("vDHt");
constexpr uint32_t groups = get_named_compile_time_arg_val("groups");
constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
constexpr uint32_t Skt = get_named_compile_time_arg_val("Skt");
constexpr uint32_t probe = get_named_compile_time_arg_val("probe");
constexpr bool kMasks = (probe & 2) == 0;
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
    const uint32_t items = get_arg_val<uint32_t>(0);
    persistent_tile(cb_scale, false);
    persistent_tile(cb_col_identity, true);
    cb_reserve_back(cb_wscratch, 1);
    uint32_t* rowbits = reinterpret_cast<uint32_t*>(get_write_ptr(cb_wscratch));
    Wr::begin();
    for (uint32_t i = 0; i < items; i++) {
        const uint32_t item = get_arg_val<uint32_t>(1 + i);
        const uint32_t t = item / groups, g = item % groups;
        // the item's mask tiles, chunk by chunk, until the reader's last-chunk page
        for (bool last = false; !last;) {
            cb_wait_front(cb_cols, 1);
            invalidate_l1_cache();                                       // the page's words as the reader wrote them
            volatile tt_l1_ptr uint32_t* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_cols));
            const uint32_t n = page[0];
            last = page[1] != 0;
            cb_reserve_back(cb_mask, Skt);
            if constexpr (kMasks) {
                const uint32_t mask_l1 = get_write_ptr(cb_mask);
                for (uint32_t kt = 0; kt < Skt; kt++) {
                    const uint32_t m = n > kt * 32 ? (n - kt * 32 < 32 ? n - kt * 32 : 32) : 0;
                    mask_tile32(page + COLS_HEAD + kt * 32, m, rowbits,
                                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mask_l1 + kt * kTileBytes));
                }
            }
            cb_push_back(cb_mask, Skt);
            cb_pop_front(cb_cols, 1);
        }
        cb_wait_front(cb_out, QH * vDHt);
        const uint32_t src = get_read_ptr(cb_out);
        for (uint32_t h = 0; h < QH; h++) {
            for (uint32_t c = 0; c < vDHt; c++) {
                const uint8_t noc = Wr::noc(h * vDHt + c);
                Wr::write(src + (h * vDHt + c) * kTileBytes, out.get_noc_addr(((g * QH + h) * (rows / 32) + t) * vDHt + c, 0, noc),
                          kTileBytes, noc);
            }
        }
        Wr::flushed();
        cb_pop_front(cb_out, QH * vDHt);
    }
    Wr::end();
}
