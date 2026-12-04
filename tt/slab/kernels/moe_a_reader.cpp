// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP1 slab MoE, phase A (gate/up), reader. Per unit (expert e, row tiles [g0, g0 + mt), roles [role_lo, role_hi)), see
// tt/slab/moe_work.py:
//   1. the rows-table pages of the unit's row tiles (per row a 16 B entry: token id, bf16 score);
//   2. x: for each row tile and quarter (640 columns), the 32 rows' 1,280 B from the ROW_MAJOR x [R, 2560] (one page per token row);
//      the unit's rows past its first nvalid are padding, read from a zeroed L1 run; pushed as 20 tiles' worth of row-major data for the
//      compute's tilize;
//   3. the score tiles (one per row tile, bf16, row r = the row's score in all 32 columns), mt_max tiles pushed;
//   4. per role, its gate/up strip: 12 (even role) or 8 (odd) blocks of 23,040 B, each one contiguous run in bank ring_order[shard]
//      at w01 + e * 230,400 + block * 23,040 (tt/slab/bf4_layout.py), pushed as a 480-tile slot; the first role's strip is read
//      before step 2, so that it overlaps the previous unit's compute. The roles run in the unit's order (moe_common.hpp unit_role: with
//      role_rot a core starts at role_lo + role_rotation(slot) mod the run's length, so the cores spread their strip reads over the 8
//      banks).
// probe (moe_common.hpp): kProbeNoReads skips the strips' and x's reads, kProbeNoWReads the strips', kProbeNoXReads x's (the slots are
// pushed as they are), for timing only. rd_mode / rd_pkt choose the read path (moe_read.hpp); with rd_mode 1 or 2 the first strip is
// waited for after x, so it is in flight while x is read.
// The core's list page (cb_list) is read first and pushed once; the compute and the writer read it, nobody pops it.
// APIs (tt-metal pinned tree): InterleavedAddrGen, tt_metal/hw/inc/internal/dataflow/dataflow_api_addrgen.h:281-303;
// get_noc_addr_from_bank_id<true>, :516; get_noc_addr(l1 addr), :272; noc_async_read, tt_metal/hw/inc/api/dataflow/dataflow_api.h:547;
// noc_async_read_barrier, :1921; cb_reserve_back / cb_push_back / get_write_ptr, :406 / :208 / :325; get_arg_val / get_common_arg_val,
// :148 / :168.
// Runtime args: 0 the core's list slot. Common runtime args: 0 list tensor, 1 rows table, 2 x (ROW_MAJOR), 3 packed w0_w1 (addresses).
#include "api/dataflow/dataflow_api.h"
#include "moe_common.hpp"
#include "moe_read.hpp"

using namespace slab;

constexpr uint32_t cb_list = 0, cb_stage = 1, cb_score = 4, cb_w = 3, cb_scratch = 5;
constexpr uint32_t mt_max = get_named_compile_time_arg_val("mt_max");
constexpr uint32_t role_rot = get_named_compile_time_arg_val("role_rot");
constexpr uint32_t probe = get_named_compile_time_arg_val("probe");
constexpr bool kWReads = (probe & (kProbeNoReads | kProbeNoWReads)) == 0;
constexpr bool kXReads = (probe & (kProbeNoReads | kProbeNoXReads)) == 0;
constexpr uint32_t rd_mode = get_named_compile_time_arg_val("rd_mode");
using R = Reads<rd_mode, get_named_compile_time_arg_val("rd_pkt")>;
constexpr uint32_t list_bytes = get_named_compile_time_arg_val("list_bytes");
constexpr uint32_t bank[kRing] = {
    get_named_compile_time_arg_val("bank0"), get_named_compile_time_arg_val("bank1"), get_named_compile_time_arg_val("bank2"),
    get_named_compile_time_arg_val("bank3"), get_named_compile_time_arg_val("bank4"), get_named_compile_time_arg_val("bank5"),
    get_named_compile_time_arg_val("bank6"), get_named_compile_time_arg_val("bank7")};

// a role's gate/up strip into the next cb_w slot: issue (reserving the slot), then wait and push. The strip's blocks are two
// contiguous runs (an even role: its shard's blocks 0-9 and its neighbour's 0-1; an odd role: blocks 2-9), each read as one run.
inline void issue_strip(uint32_t w01, uint32_t e, uint32_t role) {
    cb_reserve_back(cb_w, kW01StripTiles);
    const uint32_t dst = get_write_ptr(cb_w);
    if constexpr (kWReads) {
        uint32_t i = 0;
        while (i < w01_strip_blocks(role)) {
            uint32_t shard, block;
            w01_strip_block(role, i, shard, block);
            uint32_t n = 1;                                  // the run: the next blocks in the same shard, consecutive
            for (uint32_t s2, b2; i + n < w01_strip_blocks(role); n++) {
                w01_strip_block(role, i + n, s2, b2);
                if (s2 != shard || b2 != block + n) {
                    break;
                }
            }
            R::weights(bank[shard], w01 + e * kW01BankBytes + block * kBlockBytes, dst + i * kBlockBytes, n * kBlockBytes);
            i += n;
        }
    }
}

inline void finish_strip() {
    if constexpr (kWReads) {
        R::weights_wait();
    }
    cb_push_back(cb_w, kW01StripTiles);
}

void kernel_main() {
    const uint32_t slot = get_arg_val<uint32_t>(0);
    const uint32_t rot = role_rot ? role_rotation(slot) : 0;
    const InterleavedAddrGen<true> lists{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = list_bytes};
    const InterleavedAddrGen<true> rows{.bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = kRowsWords * 4};
    const InterleavedAddrGen<true> xs{.bank_base_address = get_common_arg_val<uint32_t>(2), .page_size = kXRowBytes};
    const uint32_t w01 = get_common_arg_val<uint32_t>(3);
    R::begin();

    cb_reserve_back(cb_list, 1);
    const uint32_t list_l1 = get_write_ptr(cb_list);
    noc_async_read(lists.get_noc_addr(slot), list_l1, list_bytes);
    // scratch: the unit's rows-table pages (mt_max x 512 B), then a zero x quarter row
    const uint32_t rows_l1 = get_write_ptr(cb_scratch);
    const uint32_t zero_l1 = rows_l1 + mt_max * kRowsWords * 4;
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
        volatile tt_l1_ptr uint32_t* w = list + 1 + kUnitWords * u;
        const uint32_t e = w[0], g0 = w[1], mt = w[2], role_lo = w[3], role_hi = w[4], nvalid = w[5];

        for (uint32_t i = 0; i < mt; i++) {
            noc_async_read(rows.get_noc_addr(g0 + i), rows_l1 + i * kRowsWords * 4, kRowsWords * 4);
        }
        noc_async_read_barrier();
        // the first role's strip ahead of x: it overlaps the previous unit's compute (exactly one ahead: cb_w has two slots and the
        // compute takes x before any strip, so a second one ahead could wait for a slot the compute frees only after x). Version 0's path
        // (rd_mode 0) waits for it before x; with transaction ids it is waited for after x and the scores.
        issue_strip(w01, e, unit_role(role_lo, role_hi, 0, rot));
        if constexpr (rd_mode == 0) {
            finish_strip();
        }

        for (uint32_t rt = 0; rt < mt; rt++) {
            for (uint32_t q = 0; q < 4; q++) {
                cb_reserve_back(cb_stage, kXQuarterTiles);
                const uint32_t dst = get_write_ptr(cb_stage);
                if constexpr (kXReads) {
                    R::act_begin();
                    for (uint32_t r = 0; r < 32; r++) {
                        const bool real = rt * 32 + r < nvalid;
                        const uint8_t noc = R::act_noc(r);
                        const uint64_t src = real ? xs.get_noc_addr(tab[rt * kRowsWords + r * kRowEntryWords], q * kXQuarterBytes, noc)
                                                  : get_noc_addr(zero_l1, noc);
                        R::act(src, dst + r * kXQuarterBytes, kXQuarterBytes, noc);
                    }
                    R::act_wait();
                }
                cb_push_back(cb_stage, kXQuarterTiles);
            }
        }

        // the score tiles: bf16 32 x 32 in four 16 x 16 faces (face (r / 16) * 2 + c / 16, element (r % 16) * 16 + c % 16)
        cb_reserve_back(cb_score, mt_max);
        for (uint32_t rt = 0; rt < mt; rt++) {
            volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_score) + rt * kBf16Tile);
            for (uint32_t r = 0; r < 32; r++) {
                const uint32_t v = rt * 32 + r < nvalid ? tab[rt * kRowsWords + r * kRowEntryWords + 1] & 0xFFFF : 0;
                const uint32_t word = v | (v << 16);
                const uint32_t face = (r >> 4) * 2;
                for (uint32_t f = face; f < face + 2; f++) {
                    for (uint32_t c = 0; c < 8; c++) {
                        s[f * 128 + (r & 15) * 8 + c] = word;
                    }
                }
            }
        }
        cb_push_back(cb_score, mt_max);
        if constexpr (rd_mode != 0) {
            finish_strip();
        }

        for (uint32_t i = 1; i < role_hi - role_lo; i++) {
            issue_strip(w01, e, unit_role(role_lo, role_hi, i, rot));
            finish_strip();
        }
        R::end();                                            // the next unit's table reads are plain reads
    }
    R::end();
}
