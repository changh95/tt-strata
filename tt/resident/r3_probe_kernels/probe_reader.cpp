// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 R3 probe (tt/resident/r3_probe.py), reader (NCRISC): the R rows of h as 1 x 32 bf16 tiles (Kt per row, row-major in
// DRAM: tile k of row r = h[r, 32 k .. 32 k + 32)), then the weight column tiles (Kt K tiles of column c, column after column) of
// test (a) (bf16, HiFi4 matmul_tiles) and of test (b) (custom_mm on the bf16, bf8 and bf4 copies), one column at a time per CB.
// Compile-time args: 0 R, 1 Kt, 2 Nt. Runtime args: 0 rows address, 1 bf16 weights, 2 bf8 weights, 3 bf4 weights (DRAM, interleaved).
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t R = get_compile_time_arg_val(0), Kt = get_compile_time_arg_val(1), Nt = get_compile_time_arg_val(2);
constexpr uint32_t cb_x = 0, cb_w16 = 1, cb_w8 = 2, cb_w4 = 3;

template <uint32_t cb, uint32_t tile>
void stream(uint32_t addr) {
    const InterleavedAddrGen<true> w{.bank_base_address = addr, .page_size = tile};
    for (uint32_t c = 0; c < Nt; c++) {
        cb_reserve_back(cb, Kt);
        const uint32_t l1 = get_write_ptr(cb);
        for (uint32_t k = 0; k < Kt; k++) {
            noc_async_read(w.get_noc_addr(c * Kt + k), l1 + k * tile, tile);
        }
        noc_async_read_barrier();
        cb_push_back(cb, Kt);
    }
}

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const InterleavedAddrGen<true> x{.bank_base_address = x_addr, .page_size = Kt * 64};
    cb_reserve_back(cb_x, R * Kt);
    for (uint32_t r = 0; r < R; r++) {
        noc_async_read(x.get_noc_addr(r), get_write_ptr(cb_x) + r * Kt * 64, Kt * 64);
    }
    noc_async_read_barrier();
    cb_push_back(cb_x, R * Kt);
    stream<cb_w16, 2048>(get_arg_val<uint32_t>(1));  // (a)
    stream<cb_w16, 2048>(get_arg_val<uint32_t>(1));  // (b) bf16
    stream<cb_w8, 1088>(get_arg_val<uint32_t>(2));   // (b) bf8
    stream<cb_w4, 576>(get_arg_val<uint32_t>(3));    // (b) bf4
}
