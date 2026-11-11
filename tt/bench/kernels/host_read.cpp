// host_read.cpp: Tensix data-movement kernel for Stage D2 (host tier bandwidth). It reads pinned host memory, held as separate
// 2 MiB pins, over PCIe into L1. Not model code: a microbenchmark.
//
// The PCIe read pattern is the one tt-metal's own device-pull kernels use (tests/tt_metal/tt_metal/test_kernels/misc/socket/
// pcie_noc_utils.h:30-39, h2d_throughput_device_pull.cpp): noc_read_with_state with the PCIe tile's xy encoding and the full
// 64-bit bus address, NOC_MAX_BURST_SIZE per request. noc_read_init_state is called first because the 64-bit PCIe read needs
// RESP_MARKED set (tt_metal/hw/inc/api/tt_uva.h:229-231, internal/tt-1xx/blackhole/noc_nonblocking_api.h:2057-2062), and the
// kernel ends with noc_async_read_clear_pcie_state: MID stays set otherwise and the next kernel's on-chip reads on this
// command buffer would go to the host (api/dataflow/dataflow_api.h:714-730, 740-747).
//
// Compile-time args: 0 landing L1 address (batch * page bytes), 1 verify L1 address (n_chunks * 2 * sample bytes), 2 page bytes,
//                    3 batch (reads in flight before each barrier), 4 chunk bytes, 5 sample bytes.
// Runtime args:      0 pcie_xy_enc, 1 n_chunks, 2 iterations (passes over the whole pool), 3 first chunk (staggers cores),
//                    4.. (lo, hi) bus address of each chunk.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void pcie_read(uint32_t pcie_xy_enc, uint64_t src, uint32_t dst_l1, uint32_t size) {
    while (size) {
        const uint32_t n = size > NOC_MAX_BURST_SIZE ? NOC_MAX_BURST_SIZE : size;
        noc_read_with_state<noc_mode, read_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT>(
            NOC_INDEX, pcie_xy_enc, src, dst_l1, n);
        src += n;
        dst_l1 += n;
        size -= n;
    }
}

void kernel_main() {
    constexpr uint32_t landing = get_compile_time_arg_val(0);
    constexpr uint32_t verify_buf = get_compile_time_arg_val(1);
    constexpr uint32_t page = get_compile_time_arg_val(2);
    constexpr uint32_t batch = get_compile_time_arg_val(3);
    constexpr uint32_t chunk_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t sample = get_compile_time_arg_val(5);

    const uint32_t pcie_xy_enc = get_arg_val<uint32_t>(0);
    const uint32_t n_chunks = get_arg_val<uint32_t>(1);
    const uint32_t iters = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    constexpr uint32_t table_arg = 4;

    noc_read_init_state<read_cmd_buf>(NOC_INDEX);

    auto chunk_addr = [&](uint32_t c) -> uint64_t {
        return (static_cast<uint64_t>(get_arg_val<uint32_t>(table_arg + 2 * c + 1)) << 32) |
               static_cast<uint64_t>(get_arg_val<uint32_t>(table_arg + 2 * c));
    };

    // Correctness samples: the first and the last `sample` bytes of every chunk, for the host to compare.
    for (uint32_t c = 0; c < n_chunks; c++) {
        const uint64_t base = chunk_addr(c);
        pcie_read(pcie_xy_enc, base, verify_buf + (2 * c) * sample, sample);
        pcie_read(pcie_xy_enc, base + chunk_bytes - sample, verify_buf + (2 * c + 1) * sample, sample);
    }
    noc_async_read_barrier();

    for (uint32_t it = 0; it < iters; it++) {
        for (uint32_t k = 0; k < n_chunks; k++) {
            uint32_t c = first + k;
            if (c >= n_chunks) {
                c -= n_chunks;
            }
            const uint64_t base = chunk_addr(c);
            for (uint32_t off = 0; off < chunk_bytes; off += page * batch) {
                for (uint32_t b = 0; b < batch; b++) {
                    pcie_read(pcie_xy_enc, base + off + b * page, landing + b * page, page);
                }
                noc_async_read_barrier();
            }
        }
    }

    noc_async_read_clear_pcie_state(NOC_INDEX, read_cmd_buf);
}
