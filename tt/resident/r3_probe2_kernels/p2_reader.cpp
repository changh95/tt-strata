// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 R3 probe 2 (tt/resident/r3_probe2.py), reader: the R rows of h (1 x 32 bf16 tiles, K per row) and the N x K bf8 weight
// tiles (in the variant's layout, see r3_probe2.weight_tiles) into L1, all before compute starts (nothing read from DRAM while timed).
// Compile-time args: 0 R, 1 K, 2 N, 3 mode, 4 ct, 5 weight tile bytes (bf8 1088, bf16 2048). Runtime args: 0 rows address, 1 weights
// address (DRAM, interleaved).
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t R = get_compile_time_arg_val(0), K = get_compile_time_arg_val(1), N = get_compile_time_arg_val(2);
constexpr uint32_t cb_x = 0, cb_w = 1, kTileW = get_compile_time_arg_val(5);

void kernel_main() {
    const InterleavedAddrGen<true> x{.bank_base_address = get_arg_val<uint32_t>(0), .page_size = K * 64};
    const InterleavedAddrGen<true> w{.bank_base_address = get_arg_val<uint32_t>(1), .page_size = kTileW};
    cb_reserve_back(cb_x, R * K);
    for (uint32_t r = 0; r < R; r++) {
        noc_async_read(x.get_noc_addr(r), get_write_ptr(cb_x) + r * K * 64, K * 64);
    }
    cb_reserve_back(cb_w, N * K);
    for (uint32_t t = 0; t < N * K; t++) {
        noc_async_read(w.get_noc_addr(t), get_write_ptr(cb_w) + t * kTileW, kTileW);
    }
    noc_async_read_barrier();
    cb_push_back(cb_x, R * K);
    cb_push_back(cb_w, N * K);
}
