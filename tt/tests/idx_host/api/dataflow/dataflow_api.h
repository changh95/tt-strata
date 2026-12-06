// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP3b step (b): a host stand-in for tt-metal's dataflow API, only for tt/tests/slab_idx_harness.cpp, which compiles the
// indexer's data-movement kernels (tt/slab/kernels/idx_expand.cpp, idx_merge_reader.cpp) on the host. Memory is one arena below 2 GB
// (the kernels hold L1 and DRAM addresses in 32 bits); a NOC read or write is a memcpy; the barriers do nothing; the CB calls go to the
// harness (a fixed buffer per CB, pushes recorded). Named compile-time args come from -D IDX_* flags.
#pragma once

#include <stdint.h>
#include <string.h>

#include <string_view>
#include <utility>

#define FORCE_INLINE inline
#define tt_l1_ptr

#ifndef IDX_CHUNKS
#define IDX_CHUNKS 1
#endif
#ifndef IDX_HEAD_ROW_BYTES
#define IDX_HEAD_ROW_BYTES 2048
#endif
#ifndef IDX_VALID_BITS
#define IDX_VALID_BITS 0x8000
#endif
#ifndef IDX_SCRATCH_CB
#define IDX_SCRATCH_CB 0
#endif
constexpr uint8_t noc_index = 0;

constexpr std::pair<std::string_view, uint32_t> kIdxNamedArgs[] = {
    {"chunks", IDX_CHUNKS}, {"head_row_bytes", IDX_HEAD_ROW_BYTES}, {"valid_bits", IDX_VALID_BITS}, {"scratch_cb", IDX_SCRATCH_CB}};
constexpr uint32_t get_named_compile_time_arg_val(std::string_view name) {
    for (const auto& kv : kIdxNamedArgs) {
        if (kv.first == name) {
            return kv.second;
        }
    }
    return 0xDEADBEEFu;
}

// the harness (slab_idx_harness.cpp)
void cb_reserve_back(uint32_t cb, uint32_t n);
void cb_push_back(uint32_t cb, uint32_t n);
uint32_t get_write_ptr(uint32_t cb);
uint32_t host_arg(uint32_t i);
void host_noc_copy(uint64_t src, uint64_t dst, uint32_t bytes);
inline void invalidate_l1_cache() {}

template <typename T>
inline T get_arg_val(uint32_t i) {
    return static_cast<T>(host_arg(i));
}

// pages at their aligned size (64 bytes, the DRAM allocator alignment), one bank: the address arithmetic of
// tt_metal/hw/inc/internal/dataflow/dataflow_api_addrgen.h:281-305 with a single bank
template <bool DRAM>
struct InterleavedAddrGen {
    uint32_t bank_base_address;
    const uint32_t page_size;
    uint64_t get_noc_addr(uint32_t id, uintptr_t offset = 0, uint8_t noc = noc_index) const {
        (void)noc;
        const uint32_t aligned = (page_size + 63) / 64 * 64;
        return uint64_t(bank_base_address) + uint64_t(id) * aligned + offset;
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
inline void noc_async_read_barrier(uint8_t = noc_index) {}
inline void noc_async_write_barrier(uint8_t = noc_index) {}
inline void noc_async_writes_flushed(uint8_t = noc_index) {}
