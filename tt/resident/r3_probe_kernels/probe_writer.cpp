// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 R3 probe (tt/resident/r3_probe.py), writer (BRISC): (a)'s fp32 32 x 32 tiles to tile r Nt + c of a TILE tensor
// [R Nt 32, 32]; (b)'s 1 x 32 bf16 tiles (= 32 consecutive row-major values) to row f R + r, columns 32 c .. of a row-major
// [3 R, 32 Nt] bf16 tensor. Compile-time args: 0 R, 1 Kt, 2 Nt. Runtime args: 0 (a)'s tensor, 1 (b)'s tensor (DRAM, interleaved).
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t R = get_compile_time_arg_val(0), Nt = get_compile_time_arg_val(2);
constexpr uint32_t cb_out_a = 16, cb_out_b = 17;

void kernel_main() {
    const InterleavedAddrGen<true> oa{.bank_base_address = get_arg_val<uint32_t>(0), .page_size = 4096};
    for (uint32_t c = 0; c < Nt; c++) {
        for (uint32_t r = 0; r < R; r++) {
            cb_wait_front(cb_out_a, 1);
            noc_async_write(get_read_ptr(cb_out_a), oa.get_noc_addr(r * Nt + c), 4096);
            noc_async_write_barrier();
            cb_pop_front(cb_out_a, 1);
        }
    }
    const InterleavedAddrGen<true> ob{.bank_base_address = get_arg_val<uint32_t>(1), .page_size = Nt * 64};
    for (uint32_t f = 0; f < 3; f++) {
        for (uint32_t c = 0; c < Nt; c++) {
            for (uint32_t r = 0; r < R; r++) {
                cb_wait_front(cb_out_b, 1);
                noc_async_write(get_read_ptr(cb_out_b), ob.get_noc_addr(f * R + r, c * 64), 64);
                noc_async_write_barrier();
                cb_pop_front(cb_out_b, 1);
            }
        }
    }
}
