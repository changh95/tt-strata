// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP3b step (b), the slab indexer's merge writer: per (row, chunk) unit of this core, in the reader's order, the compute's
// masked 2 KB chunk (CB 16) into row r, columns c x 1024 .. + 1023 of the [512, blocks] BF16 ROW_MAJOR output (what the demo's
// score_merge_units_writer.cpp writes, by InterleavedAddrGen instead of a TensorAccessor). Write only.
// Named compile-time args: chunks, out_row_bytes (blocks x 2). Runtime args: 0 the output, 1 first unit, 2 units.
// APIs: InterleavedAddrGen::get_noc_addr (page, offset), tt_metal/hw/inc/internal/dataflow/dataflow_api_addrgen.h:281-305; cb_wait_front
// / get_read_ptr / cb_pop_front; noc_async_write / noc_async_write_barrier, tt_metal/hw/inc/api/dataflow/dataflow_api.h.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t chunks = get_named_compile_time_arg_val("chunks");
constexpr uint32_t out_row_bytes = get_named_compile_time_arg_val("out_row_bytes");
constexpr uint32_t cb_out = 16, kChunkBytes = 2048;

void kernel_main() {
    const InterleavedAddrGen<true> out{.bank_base_address = get_arg_val<uint32_t>(0), .page_size = out_row_bytes};
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t units = get_arg_val<uint32_t>(2);
    for (uint32_t u = first; u < first + units; ++u) {
        const uint32_t r = u / chunks, c = u % chunks;
        cb_wait_front(cb_out, 1);
        noc_async_write(get_read_ptr(cb_out), out.get_noc_addr(r, c * kChunkBytes), kChunkBytes);
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
    }
}
