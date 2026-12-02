// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 R3 probe 2 (tt/resident/r3_probe2.py), writer: every output tile's 32 fp32 values (mode 0: the 1 x 32 tile as is; else
// row 0 of the 32 x 32 tile: face 0 row 0, face 1 row 0) copied to an L1 staging buffer (cb_stage: R x 32 N fp32, row-major) as the
// compute pushes them, so the timed loop has no DRAM write; after the loop the R rows to the row-major fp32 [R, 32 N] tensor, then the
// two wall-clock stamps (64 B page). Compile-time args: 0 R, 1 K, 2 N, 3 mode, 4 ct, 5 weight tile bytes. Runtime args: 0 outputs,
// 1 stamps (DRAM).
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t R = get_compile_time_arg_val(0), N = get_compile_time_arg_val(2), mode = get_compile_time_arg_val(3);
constexpr uint32_t cb_out_t = 16, cb_out_f = 17, cb_ts = 18, cb_stage = 19;

void kernel_main() {
    const InterleavedAddrGen<true> o{.bank_base_address = get_arg_val<uint32_t>(0), .page_size = N * 128};
    const uint32_t out = mode == 0 ? cb_out_t : cb_out_f;
    volatile tt_l1_ptr uint32_t* stage = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_stage));
    for (uint32_t r = 0; r < R; r++) {
        for (uint32_t c = 0; c < N; c++) {
            cb_wait_front(out, 1);
            volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(out));
            volatile tt_l1_ptr uint32_t* dst = stage + (r * N + c) * 32;
            for (uint32_t i = 0; i < 32; i++) {
                dst[i] = mode == 0 ? src[i] : src[i < 16 ? i : 256 + i - 16];
            }
            cb_pop_front(out, 1);
        }
    }
    for (uint32_t r = 0; r < R; r++) {
        noc_async_write(reinterpret_cast<uint32_t>(stage + r * N * 32), o.get_noc_addr(r), N * 128);
    }
    const InterleavedAddrGen<true> ts{.bank_base_address = get_arg_val<uint32_t>(1), .page_size = 64};
    cb_wait_front(cb_ts, 1);
    noc_async_write(get_read_ptr(cb_ts), ts.get_noc_addr(0), 64);
    noc_async_write_barrier();
    cb_pop_front(cb_ts, 1);
}
