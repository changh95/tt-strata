// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP2a: a host stand-in for tt-metal's dataflow API, only for tt/tests/slab_gr_harness.cpp, which compiles the real GR
// reader and writer kernels on the host. Memory is one arena below 4 GB (the kernels hold L1 and DRAM addresses in 32 bits); a NOC read
// or write is a memcpy (the harness counts the writes into each output page); the barrier calls do nothing; the CB calls go to the
// harness's ring model.
#pragma once

#include "../../gr_host_common.h"

#define NOC_MAX_BURST_SIZE 16384

#ifndef GR_NOC_INDEX
#define GR_NOC_INDEX 1
#endif
constexpr uint8_t noc_index = GR_NOC_INDEX;
constexpr uint32_t write_cmd_buf = 0;

template <bool DRAM>
struct InterleavedAddrGen {
    uint32_t bank_base_address;
    uint32_t page_size;
    uint64_t get_noc_addr(uint32_t id, uint32_t offset = 0, uint8_t noc = noc_index) const {
        (void)noc;
        return uint64_t(bank_base_address) + uint64_t(id) * page_size + offset;
    }
};

inline void noc_async_read(uint64_t src, uint32_t dst, uint32_t bytes, uint8_t noc = noc_index) {
    (void)noc;
    host_noc_copy(src, dst, bytes);
}
inline void noc_async_write(uint32_t src, uint64_t dst, uint32_t bytes, uint8_t noc = noc_index) {
    (void)noc;
    host_noc_copy(src, dst, bytes);
}
inline void noc_async_read_barrier(uint8_t = noc_index) { invalidate_l1_cache(); }
inline void noc_async_write_barrier(uint8_t = noc_index) {}
inline void noc_async_writes_flushed(uint8_t = noc_index) {}
inline void reset_noc_trid_barrier_counter(uint32_t = 0xFFFF, uint32_t = noc_index) {}
template <bool update_counter = true, bool posted = false>
inline void noc_async_write_one_packet_with_trid(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t, uint8_t = write_cmd_buf,
                                                 uint8_t = noc_index, uint8_t = 0) {
    host_noc_copy(src, dst, bytes);
}
inline void noc_async_write_barrier_with_trid(uint32_t, uint8_t = noc_index) {}
inline void noc_async_write_flushed_with_trid(uint32_t, uint8_t = noc_index) {}
inline void noc_async_write_set_trid(uint32_t = 0, uint8_t = noc_index) {}
