// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP1 slab MoE, phase B (down), writer. For each (role, row tile) slot of cb_out (a row-major [32, 320] bf16 block) it
// writes the unit's real rows (its first nvalid rows; the rest are an expert's padding) to the contribution buffer, ROW_MAJOR bf16
// [G * 32, 2560] interleaved in DRAM (one page per gathered row), at page 32 g + r, byte 640 role. It issues no NOC reads (the core's
// reads are the reader's, on the other NOC). The roles come in the unit's order (moe_common.hpp unit_role; the core's slot is runtime
// arg 0).
// probe: kProbeNoWrites pops the slots unwritten (timing only). wr_noc2: the writes over both NOCs (below).
// APIs: as moe_a_writer.cpp. Runtime args: 0 the core's list slot. Common runtime args: 0 the contribution buffer. The list page comes
// from the reader (cb_list).
#include "api/dataflow/dataflow_api.h"
#include "moe_common.hpp"

using namespace slab;

constexpr uint32_t cb_list = 0, cb_out = 16;
constexpr uint32_t role_rot = get_named_compile_time_arg_val("role_rot");
constexpr uint32_t probe = get_named_compile_time_arg_val("probe");
constexpr bool kWrites = (probe & kProbeNoWrites) == 0;
constexpr bool kTwoNoc = get_named_compile_time_arg_val("wr_noc2") != 0;
// wr_noc2: the writes alternate between NOC 0 and NOC 1 (piece i on the other NOC when i is odd). The core's reader issues no writes, and
// the two RISC-Vs use different command buffers of a NOC (reads: the read buffer, writes: the write buffer; tt_metal/hw/inc/internal/
// dataflow/dataflow_cmd_bufs.h:20-30, noc_nonblocking_api.h:64-70), so the writer may write on the reader's NOC.
inline uint8_t wr_noc(uint32_t i) { return (kTwoNoc && (i & 1)) ? (noc_index == 0 ? 1 : 0) : noc_index; }
inline void flushed() {
    noc_async_writes_flushed(noc_index);
    if constexpr (kTwoNoc) {
        noc_async_writes_flushed(noc_index == 0 ? 1 : 0);
    }
}
inline void write_barrier() {
    noc_async_write_barrier(noc_index);
    if constexpr (kTwoNoc) {
        noc_async_write_barrier(noc_index == 0 ? 1 : 0);
    }
}

void kernel_main() {
    const InterleavedAddrGen<true> contrib{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kContribRowBytes};
    const uint32_t rot = role_rot ? role_rotation(get_arg_val<uint32_t>(0)) : 0;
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
                    for (uint32_t r = 0; r < 32 && rt * 32 + r < nvalid; r++) {
                        const uint8_t noc = wr_noc(r);
                        noc_async_write(src + r * kRoleOutBytes, contrib.get_noc_addr((g0 + rt) * 32 + r, role * kRoleOutBytes, noc),
                                        kRoleOutBytes, noc);
                    }
                    flushed();
                }
                cb_pop_front(cb_out, kW2RoleTiles);
            }
        }
    }
    write_barrier();
}
