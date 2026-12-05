// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 slab MoE on the column-split layout (docs/tt/prefill-rp1-slab-moe.md §20; tt/slab/moe_cs.py), phase B' (down), reader.
// Per unit (expert e, row tiles [g0, g0 + mt), roles [role_lo, role_hi)): the first role's W2 piece (ahead, to overlap the previous
// unit's compute), the unit's a tiles (pages g0 * 5 .. (g0 + mt) * 5 of the TILE scratch [G * 32, 160], contiguous page ids), pushed as
// an mt_max * 5 slot; then the other roles' pieces. Role r's piece: 50 tiles, one contiguous 28,800 B run in bank ring_order[r] at
// w2 + e * 28,800 (row j = the chip's intermediate tile 5c + j, the output tiles 10 r .. 10 r + 9: tile 10 j + t), pushed as a
// 50-tile slot. The core's list page is read first and pushed once (cb_list). The roles run in the unit's order (moe_common.hpp
// unit_role: with role_rot a core starts at role_lo + role_rotation(slot) mod the run's length). probe: kProbeNoReads skips the pieces'
// and the a tiles' reads, kProbeNoWReads the pieces', kProbeNoXReads the a tiles' (timing only). rd_mode / rd_pkt: the read path
// (moe_read.hpp; rd_pkt must divide 28,800); with rd_mode 1 or 2 the first piece is waited for after the a tiles.
// APIs: as moe_b_reader.cpp (InterleavedAddrGen, get_noc_addr_from_bank_id<true>, noc_async_read, cb_*, get_*_arg_val).
// Runtime args: 0 the core's list slot. Common runtime args: 0 list tensor, 1 a scratch, 2 the column-split W2.
#include "api/dataflow/dataflow_api.h"
#include "moe_common.hpp"
#include "moe_read.hpp"

using namespace slab;

constexpr uint32_t cb_list = 0, cb_ain = 1, cb_w2 = 2;
constexpr uint32_t mt_max = get_named_compile_time_arg_val("mt_max");
constexpr uint32_t role_rot = get_named_compile_time_arg_val("role_rot");
constexpr uint32_t probe = get_named_compile_time_arg_val("probe");
constexpr bool kWReads = (probe & (kProbeNoReads | kProbeNoWReads)) == 0;
constexpr bool kAReads = (probe & (kProbeNoReads | kProbeNoXReads)) == 0;
constexpr uint32_t rd_mode = get_named_compile_time_arg_val("rd_mode");
using R = Reads<rd_mode, get_named_compile_time_arg_val("rd_pkt"), kCsW2PieceBytes>;
constexpr uint32_t list_bytes = get_named_compile_time_arg_val("list_bytes");
constexpr uint32_t bank[kRing] = {
    get_named_compile_time_arg_val("bank0"), get_named_compile_time_arg_val("bank1"), get_named_compile_time_arg_val("bank2"),
    get_named_compile_time_arg_val("bank3"), get_named_compile_time_arg_val("bank4"), get_named_compile_time_arg_val("bank5"),
    get_named_compile_time_arg_val("bank6"), get_named_compile_time_arg_val("bank7")};

inline void issue_piece(uint32_t w2, uint32_t e, uint32_t role) {
    cb_reserve_back(cb_w2, kCsW2PieceTiles);
    if constexpr (kWReads) {
        R::weights(bank[role], w2 + e * kCsW2PieceBytes, get_write_ptr(cb_w2), kCsW2PieceBytes);
    }
}

inline void finish_piece() {
    if constexpr (kWReads) {
        R::weights_wait();
    }
    cb_push_back(cb_w2, kCsW2PieceTiles);
}

void kernel_main() {
    const uint32_t slot = get_arg_val<uint32_t>(0);
    const uint32_t rot = role_rot ? role_rotation(slot) : 0;
    const InterleavedAddrGen<true> lists{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = list_bytes};
    const InterleavedAddrGen<true> as{.bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = kBf16Tile};
    const uint32_t w2 = get_common_arg_val<uint32_t>(2);
    R::begin();

    cb_reserve_back(cb_list, 1);
    const uint32_t list_l1 = get_write_ptr(cb_list);
    noc_async_read(lists.get_noc_addr(slot), list_l1, list_bytes);
    noc_async_read_barrier();
    cb_push_back(cb_list, 1);

    volatile tt_l1_ptr uint32_t* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(list_l1);
    const uint32_t n = list[0];
    for (uint32_t u = 0; u < n; u++) {
        volatile tt_l1_ptr uint32_t* wd = list + 1 + kUnitWords * u;
        const uint32_t e = wd[0], g0 = wd[1], mt = wd[2], role_lo = wd[3], role_hi = wd[4];
        issue_piece(w2, e, unit_role(role_lo, role_hi, 0, rot));
        if constexpr (rd_mode == 0) {
            finish_piece();
        }

        cb_reserve_back(cb_ain, mt_max * kCsCols);
        const uint32_t dst = get_write_ptr(cb_ain);
        if constexpr (kAReads) {
            R::act_begin();
            for (uint32_t i = 0; i < mt * kCsCols; i++) {
                const uint8_t noc = R::act_noc(i);
                R::act(as.get_noc_addr(g0 * kCsCols + i, 0, noc), dst + i * kBf16Tile, kBf16Tile, noc);
            }
            R::act_wait();
        }
        cb_push_back(cb_ain, mt_max * kCsCols);
        if constexpr (rd_mode != 0) {
            finish_piece();
        }

        for (uint32_t i = 1; i < role_hi - role_lo; i++) {
            issue_piece(w2, e, unit_role(role_lo, role_hi, i, rot));
            finish_piece();
        }
        R::end();
    }
    R::end();
}
