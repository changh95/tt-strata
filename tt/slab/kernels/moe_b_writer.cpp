// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP1 slab MoE, phase B (down), writer. Per unit it reads the rows-table pages of its row tiles (token ids; PAD marks a
// padding row), then for each (role, row tile) slot of cb_out (a row-major [32, 320] bf16 block) writes every real row's 640 B to the
// contribution buffer, ROW_MAJOR bf16 [G * 32, 2560] interleaved in DRAM (one page per gathered row), at page 32 g + r, byte 640 role.
// The roles come in the unit's order (moe_common.hpp unit_role; the core's slot is runtime arg 0).
// APIs: as moe_a_writer.cpp, plus noc_async_read / noc_async_read_barrier (dataflow_api.h:547 / :1921) for the rows table.
// Runtime args: 0 the core's list slot. Common runtime args: 0 rows table, 1 contribution buffer. The list page comes from the reader (cb_list).
#include "api/dataflow/dataflow_api.h"
#include "moe_common.hpp"

using namespace slab;

constexpr uint32_t cb_list = 0, cb_scratch = 3, cb_out = 16;
constexpr uint32_t role_rot = get_named_compile_time_arg_val("role_rot");

void kernel_main() {
    const InterleavedAddrGen<true> rows{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kRowsWords * 4};
    const InterleavedAddrGen<true> contrib{.bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = kContribRowBytes};
    const uint32_t tab_l1 = get_write_ptr(cb_scratch);
    const uint32_t rot = role_rot ? role_rotation(get_arg_val<uint32_t>(0)) : 0;
    volatile tt_l1_ptr uint32_t* tab = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tab_l1);
    cb_wait_front(cb_list, 1);
    volatile tt_l1_ptr uint32_t* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_list));
    const uint32_t n = list[0];
    for (uint32_t u = 0; u < n; u++) {
        volatile tt_l1_ptr uint32_t* w = list + 1 + kUnitWords * u;
        const uint32_t g0 = w[1], mt = w[2], role_lo = w[3], role_hi = w[4];
        for (uint32_t i = 0; i < mt; i++) {
            noc_async_read(rows.get_noc_addr(g0 + i), tab_l1 + i * kRowsWords * 4, kRowsWords * 4);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < role_hi - role_lo; i++) {
            const uint32_t role = unit_role(role_lo, role_hi, i, rot);
            for (uint32_t rt = 0; rt < mt; rt++) {
                cb_wait_front(cb_out, kW2RoleTiles);
                const uint32_t src = get_read_ptr(cb_out);
                for (uint32_t r = 0; r < 32; r++) {
                    if (tab[rt * kRowsWords + r] != kPad) {
                        noc_async_write(src + r * kRoleOutBytes, contrib.get_noc_addr((g0 + rt) * 32 + r, role * kRoleOutBytes),
                                        kRoleOutBytes);
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out, kW2RoleTiles);
            }
        }
    }
    noc_async_write_barrier();
}
