// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP1 slab MoE, phase B (down), reader. Per unit (expert e, row tiles [g0, g0 + mt), roles [role_lo, role_hi)), see
// tt/slab/moe_work.py: the first role's down strip (ahead, to overlap the previous unit's compute), the unit's a tiles (pages
// g0 * 20 .. (g0 + mt) * 20 of the TILE scratch, contiguous page ids), pushed as an mt_max * 20 slot; then the other roles' strips.
// A role's down strip is the 5 blocks of shard `role` at w2 + e * 115,200, one contiguous 115,200 B run in bank ring_order[role]
// (tt/slab/bf4_layout.py), pushed as a 200-tile slot. The core's list page is read first and pushed once (cb_list). The roles run in the
// unit's order (moe_common.hpp unit_role: with role_rot a core starts at role_lo + role_rotation(slot) mod the run's length, spreading
// the cores' strip reads over the 8 banks). probe: kProbeNoReads skips the strips' and the a tiles' reads, kProbeNoWReads the strips',
// kProbeNoXReads the a tiles' (timing only). rd_mode / rd_pkt choose the read path (moe_read.hpp); with rd_mode 1 or 2 the first strip
// is waited for after the a tiles, so it is in flight while they are read.
// APIs: as moe_a_reader.cpp (InterleavedAddrGen, get_noc_addr_from_bank_id<true>, noc_async_read, cb_*, get_*_arg_val).
// Runtime args: 0 the core's list slot. Common runtime args: 0 list tensor, 1 a scratch, 2 packed w2.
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
using R = Reads<rd_mode, get_named_compile_time_arg_val("rd_pkt")>;
constexpr uint32_t list_bytes = get_named_compile_time_arg_val("list_bytes");
constexpr uint32_t bank[kRing] = {
    get_named_compile_time_arg_val("bank0"), get_named_compile_time_arg_val("bank1"), get_named_compile_time_arg_val("bank2"),
    get_named_compile_time_arg_val("bank3"), get_named_compile_time_arg_val("bank4"), get_named_compile_time_arg_val("bank5"),
    get_named_compile_time_arg_val("bank6"), get_named_compile_time_arg_val("bank7")};

// a role's down strip (5 blocks, one contiguous 115,200 B run) into the next cb_w2 slot: issue (reserving it), then wait and push
inline void issue_strip(uint32_t w2, uint32_t e, uint32_t role) {
    cb_reserve_back(cb_w2, kW2StripTiles);
    if constexpr (kWReads) {
        R::weights(bank[role], w2 + e * kW2BankBytes, get_write_ptr(cb_w2), kW2BankBytes);
    }
}

inline void finish_strip() {
    if constexpr (kWReads) {
        R::weights_wait();
    }
    cb_push_back(cb_w2, kW2StripTiles);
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
        volatile tt_l1_ptr uint32_t* w = list + 1 + kUnitWords * u;
        const uint32_t e = w[0], g0 = w[1], mt = w[2], role_lo = w[3], role_hi = w[4];
        // the first role's strip ahead of the a tiles (cb_ain has one slot, freed when the previous unit ends; cb_w2 has two); version
        // 0's path (rd_mode 0) waits for it before the a tiles, with transaction ids it is waited for after them
        issue_strip(w2, e, unit_role(role_lo, role_hi, 0, rot));
        if constexpr (rd_mode == 0) {
            finish_strip();
        }

        cb_reserve_back(cb_ain, mt_max * kNt);
        const uint32_t dst = get_write_ptr(cb_ain);
        if constexpr (kAReads) {
            R::act_begin();
            for (uint32_t i = 0; i < mt * kNt; i++) {
                const uint8_t noc = R::act_noc(i);
                R::act(as.get_noc_addr(g0 * kNt + i, 0, noc), dst + i * kBf16Tile, kBf16Tile, noc);
            }
            R::act_wait();
        }
        cb_push_back(cb_ain, mt_max * kNt);
        if constexpr (rd_mode != 0) {
            finish_strip();
        }

        for (uint32_t i = 1; i < role_hi - role_lo; i++) {
            issue_strip(w2, e, unit_role(role_lo, role_hi, i, rot));
            finish_strip();
        }
        R::end();
    }
    R::end();
}
