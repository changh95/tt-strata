// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP1 slab MoE, phase A (gate/up), writer: each (role, row tile) slot of cb_a (3 tiles; an odd role fills 2) to the a
// scratch, TILE bf16 [G * 32, 640] interleaved in DRAM: row tile g's intermediate tile c is page g * 20 + c. The roles come in the unit's
// order (moe_common.hpp unit_role; the core's slot is runtime arg 0).
// APIs (tt-metal pinned tree): InterleavedAddrGen, tt_metal/hw/inc/internal/dataflow/dataflow_api_addrgen.h:281-303; noc_async_write,
// tt_metal/hw/inc/api/dataflow/dataflow_api.h:876; noc_async_writes_flushed / noc_async_write_barrier, :1980 / :1951;
// cb_wait_front / cb_pop_front / get_read_ptr, :479 / :260 / :346.
// Runtime args: 0 the core's list slot. Common runtime args: 0 the a scratch's address.
#include "api/dataflow/dataflow_api.h"
#include "moe_common.hpp"

using namespace slab;

constexpr uint32_t cb_list = 0, cb_a = 16;
constexpr uint32_t role_rot = get_named_compile_time_arg_val("role_rot");

void kernel_main() {
    const InterleavedAddrGen<true> as{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kBf16Tile};
    const uint32_t rot = role_rot ? role_rotation(get_arg_val<uint32_t>(0)) : 0;
    cb_wait_front(cb_list, 1);
    volatile tt_l1_ptr uint32_t* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_list));
    const uint32_t n = list[0];
    for (uint32_t u = 0; u < n; u++) {
        volatile tt_l1_ptr uint32_t* w = list + 1 + kUnitWords * u;
        const uint32_t g0 = w[1], mt = w[2], role_lo = w[3], role_hi = w[4];
        for (uint32_t i = 0; i < role_hi - role_lo; i++) {
            const uint32_t role = unit_role(role_lo, role_hi, i, rot);
            const uint32_t c0 = role_col0(role), cols = role_tiles(role);
            for (uint32_t rt = 0; rt < mt; rt++) {
                cb_wait_front(cb_a, 3);
                const uint32_t src = get_read_ptr(cb_a);
                for (uint32_t j = 0; j < cols; j++) {
                    noc_async_write(src + j * kBf16Tile, as.get_noc_addr((g0 + rt) * kNt + c0 + j), kBf16Tile);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_a, 3);
            }
        }
    }
    noc_async_write_barrier();
}
