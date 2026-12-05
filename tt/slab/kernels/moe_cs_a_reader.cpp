// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 slab MoE on the column-split layout (docs/tt/prefill-rp1-slab-moe.md §20; tt/slab/moe_cs.py), phase A' (gate/up),
// reader. Per unit (expert e, row tiles [g0, g0 + mt), nvalid; list words [e, g0, mt, 0, 8, nvalid]):
//   1. the expert's W01: its 8 bank pieces, each one contiguous 57,600 B run in bank ring_order[b] at w01 + e * 57,600, into one cb_w slot
//      of 800 tiles at b * 100 (tile (k, j) at 10 k + j: K tile k = 10 b + i is row i of piece b). The pieces are issued from bank
//      e mod 8 on, which spreads the cores over the banks; the compute waits for all of them, so the order does not reach the bits.
//   2. per row tile: its rows-table page (512 B: per row [token, score bf16 bits, 0, 0]), then x in 4 quarters (640 columns, 1,280 B a
//      row, pushed as 20 tiles' worth of row-major data for the compute's tilize), then its score tile. x_src 0: the ROW_MAJOR x
//      [R, 2560] in DRAM (one 5,120 B page per token); x_src 1: the L1 shard (row tile j of x on shard core j, row-major, from the
//      tensor's address; the cores' NOC coordinates are runtime args 1..). Rows past the unit's nvalid are padding, read from a zeroed
//      L1 run. The W01 slot is pushed after row tile 0's x and score, so x is in flight while the weights are.
// probe (moe_common.hpp): kProbeNoReads skips the weights' and x's reads, kProbeNoWReads the weights', kProbeNoXReads x's (the slots are
// pushed as they are), for timing only. rd_mode / rd_pkt: the read path (moe_read.hpp; rd_pkt must divide 57,600). The rows-table pages
// go through the activation path (transaction id kTridX with rd_mode 1 or 2), so their waits never wait for the weights in flight.
// The core's list page (cb_list) is read first and pushed once; the compute and the writer read it, nobody pops it.
// APIs (tt-metal pinned tree): InterleavedAddrGen, tt_metal/hw/inc/internal/dataflow/dataflow_api_addrgen.h:281-303; get_noc_addr(x, y,
// addr, noc), :209 (per NOC: noc_address_backend_xy.h:23-25); get_noc_addr(l1 addr, noc), :272; noc_async_read,
// tt_metal/hw/inc/api/dataflow/dataflow_api.h:547; noc_async_read_barrier, :1921; cb_reserve_back / cb_push_back / get_write_ptr, :406 /
// :208 / :325; get_arg_val / get_common_arg_val, :148 / :168.
// Runtime args: 0 the core's list slot; with x_src 1, 1 .. R / 32 the shard cores' NOC coordinates (x | y << 16).
// Common runtime args: 0 list tensor, 1 rows table, 2 x (DRAM ROW_MAJOR, or the L1 shard), 3 the column-split W01 (addresses).
#include "api/dataflow/dataflow_api.h"
#include "moe_common.hpp"
#include "moe_read.hpp"

using namespace slab;

constexpr uint32_t cb_list = 0, cb_stage = 1, cb_score = 4, cb_w = 3, cb_scratch = 5;
constexpr uint32_t probe = get_named_compile_time_arg_val("probe");
constexpr uint32_t x_src = get_named_compile_time_arg_val("x_src");
constexpr bool kWReads = (probe & (kProbeNoReads | kProbeNoWReads)) == 0;
constexpr bool kXReads = (probe & (kProbeNoReads | kProbeNoXReads)) == 0;
constexpr uint32_t rd_mode = get_named_compile_time_arg_val("rd_mode");
using R = Reads<rd_mode, get_named_compile_time_arg_val("rd_pkt"), kCsW01PieceBytes>;
constexpr uint32_t list_bytes = get_named_compile_time_arg_val("list_bytes");
constexpr uint32_t bank[kRing] = {
    get_named_compile_time_arg_val("bank0"), get_named_compile_time_arg_val("bank1"), get_named_compile_time_arg_val("bank2"),
    get_named_compile_time_arg_val("bank3"), get_named_compile_time_arg_val("bank4"), get_named_compile_time_arg_val("bank5"),
    get_named_compile_time_arg_val("bank6"), get_named_compile_time_arg_val("bank7")};

void kernel_main() {
    const uint32_t slot = get_arg_val<uint32_t>(0);
    const InterleavedAddrGen<true> lists{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = list_bytes};
    const InterleavedAddrGen<true> rows{.bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = kRowsWords * 4};
    const uint32_t x_addr = get_common_arg_val<uint32_t>(2);
    const InterleavedAddrGen<true> xs{.bank_base_address = x_addr, .page_size = kXRowBytes};
    const uint32_t w01 = get_common_arg_val<uint32_t>(3);
    R::begin();

    cb_reserve_back(cb_list, 1);
    const uint32_t list_l1 = get_write_ptr(cb_list);
    noc_async_read(lists.get_noc_addr(slot), list_l1, list_bytes);
    // scratch: one rows-table page (512 B), then a zero x quarter row
    const uint32_t rows_l1 = get_write_ptr(cb_scratch);
    const uint32_t zero_l1 = rows_l1 + kRowsWords * 4;
    volatile tt_l1_ptr uint32_t* zero = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1);
    for (uint32_t i = 0; i < kXQuarterBytes / 4; i++) {
        zero[i] = 0;
    }
    noc_async_read_barrier();
    cb_push_back(cb_list, 1);

    volatile tt_l1_ptr uint32_t* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(list_l1);
    volatile tt_l1_ptr uint32_t* tab = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows_l1);
    const uint32_t n = list[0];
    for (uint32_t u = 0; u < n; u++) {
        volatile tt_l1_ptr uint32_t* wd = list + 1 + kUnitWords * u;
        const uint32_t e = wd[0], g0 = wd[1], mt = wd[2], nvalid = wd[5];

        // 1. the expert's W01, all 8 pieces (one slot; with w_slots 2 the next unit's is issued while this one computes)
        cb_reserve_back(cb_w, kCsW01Tiles);
        const uint32_t wdst = get_write_ptr(cb_w);
        if constexpr (kWReads) {
            for (uint32_t i = 0; i < kRing; i++) {
                const uint32_t b = (e + i) & (kRing - 1);
                R::weights(bank[b], w01 + e * kCsW01PieceBytes, wdst + b * kCsW01PieceBytes, kCsW01PieceBytes);
            }
        }

        for (uint32_t rt = 0; rt < mt; rt++) {
            // 2. the row tile's rows-table page, x, the score tile
            R::act_begin();
            R::act(rows.get_noc_addr(g0 + rt, 0, noc_index), rows_l1, kRowsWords * 4, noc_index);
            R::act_wait();
            for (uint32_t q = 0; q < 4; q++) {
                cb_reserve_back(cb_stage, kXQuarterTiles);
                const uint32_t dst = get_write_ptr(cb_stage);
                if constexpr (kXReads) {
                    R::act_begin();
                    for (uint32_t r = 0; r < 32; r++) {
                        const bool real = rt * 32 + r < nvalid;
                        const uint8_t noc = R::act_noc(r);
                        const uint32_t t = tab[r * kRowEntryWords];
                        uint64_t src = get_noc_addr(zero_l1, noc);
                        if (real) {
                            if constexpr (x_src == 0) {
                                src = xs.get_noc_addr(t, q * kXQuarterBytes, noc);
                            } else {
                                const uint32_t xy = get_arg_val<uint32_t>(1 + (t >> 5));
                                src = get_noc_addr(xy & 0xFFFF, xy >> 16, x_addr + (t & 31) * kXRowBytes + q * kXQuarterBytes, noc);
                            }
                        }
                        R::act(src, dst + r * kXQuarterBytes, kXQuarterBytes, noc);
                    }
                    R::act_wait();
                }
                cb_push_back(cb_stage, kXQuarterTiles);
            }
            // the score tile: bf16 32 x 32 in four 16 x 16 faces (face (r / 16) * 2 + c / 16, element (r % 16) * 16 + c % 16)
            cb_reserve_back(cb_score, 1);
            volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_score));
            for (uint32_t r = 0; r < 32; r++) {
                const uint32_t v = rt * 32 + r < nvalid ? tab[r * kRowEntryWords + 1] & 0xFFFF : 0;
                const uint32_t word = v | (v << 16);
                const uint32_t face = (r >> 4) * 2;
                for (uint32_t f = face; f < face + 2; f++) {
                    for (uint32_t c = 0; c < 8; c++) {
                        s[f * 128 + (r & 15) * 8 + c] = word;
                    }
                }
            }
            cb_push_back(cb_score, 1);
            if (rt == 0) {
                if constexpr (kWReads) {
                    R::weights_wait();
                }
                cb_push_back(cb_w, kCsW01Tiles);
            }
        }
    }
    R::end();
}
