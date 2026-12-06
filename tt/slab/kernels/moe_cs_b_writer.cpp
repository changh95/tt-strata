// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 slab MoE on the column-split layout (docs/tt/prefill-rp1-slab-moe.md §20; tt/slab/moe_cs.py), phase B' (down), writer.
// Each (role, row tile) slot of cb_out (a row-major [32, 320] bf16 block) goes to its block of the contribution buffer (moe_common.hpp
// contrib_page: page g * 8 + (role + g) mod 8, g the gathered row tile), as moe_b_writer.cpp, with wr_valid (named compile-time arg):
// 0 the whole 20,480 B block; 1 only its valid rows, one write of v * 640 B, v = min(32, nvalid - 32 rt) (phase C never reads the
// padding rows). It issues no NOC reads (the core's reads are the reader's). The roles come in the unit's order (moe_common.hpp
// unit_role; the core's slot is runtime arg 0). probe: kProbeNoWrites pops the slots unwritten (timing only). wr_noc2: the writes over
// both NOCs on a transaction id (moe_write.hpp).
// The store as moe_b_writer.cpp's (moe_store.hpp).
// APIs: as moe_b_writer.cpp. Runtime args: 0 the core's list slot. Common runtime args: 0 the contribution buffer (DRAM), 1 the L1
// store, 2 its pages (8 N).
#include "api/dataflow/dataflow_api.h"
#include "moe_common.hpp"
#include "moe_store.hpp"
#include "moe_write.hpp"

using namespace slab;

constexpr uint32_t cb_list = 0, cb_out = 16;
constexpr uint32_t role_rot = get_named_compile_time_arg_val("role_rot");
constexpr uint32_t probe = get_named_compile_time_arg_val("probe");
constexpr bool kWrites = (probe & kProbeNoWrites) == 0;
constexpr bool kValid = get_named_compile_time_arg_val("wr_valid") != 0;
using Wr = Writes<get_named_compile_time_arg_val("wr_noc2") != 0>;

void kernel_main() {
    const ContribStore contrib =
        contrib_store(get_common_arg_val<uint32_t>(0), get_common_arg_val<uint32_t>(1), get_common_arg_val<uint32_t>(2));
    uint32_t k = 0;
    const uint32_t rot = role_rot ? role_rotation(get_arg_val<uint32_t>(0)) : 0;
    Wr::begin();
    cb_wait_front(cb_list, 1);
    volatile tt_l1_ptr uint32_t* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_list));
    const uint32_t n = list[0];
    for (uint32_t u = 0; u < n; u++) {
        volatile tt_l1_ptr uint32_t* w = list + 1 + kUnitWords * u;
        const uint32_t g0 = w[1], mt = w[2], role_lo = w[3], role_hi = w[4], nvalid = w[5];
        for (uint32_t i = 0; i < role_hi - role_lo; i++) {
            const uint32_t role = unit_role(role_lo, role_hi, i, rot);
            for (uint32_t rt = 0; rt < mt; rt++) {
                cb_wait_front(cb_out, kW2RoleTiles);
                const uint32_t src = get_read_ptr(cb_out);
                if constexpr (kWrites) {
                    const uint32_t left = nvalid - rt * 32;
                    const uint32_t bytes = kValid ? (left < 32 ? left : 32) * kRoleOutBytes : kContribBlockBytes;
                    const uint8_t noc = Wr::noc(k++);
                    Wr::write(src, contrib.get_noc_addr(contrib_page(g0 + rt, role), 0, noc), bytes, noc);
                    Wr::flushed();
                }
                cb_pop_front(cb_out, kW2RoleTiles);
            }
        }
    }
    Wr::end();
}
