// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP3a: a host stand-in for tt-metal's dataflow API, only for tt/tests/slab_qsa_cb_harness.cpp, which compiles the real
// QSA reader and writer kernels on the host to walk their circular-buffer traffic. Memory is one arena below 4 GB (the kernels hold L1
// and DRAM addresses in 32 bits); a NOC read or write is a memcpy; the transaction-id and barrier calls do nothing; the CB calls go to the
// harness's counting model. Named compile-time args come from -D QSA_* flags.
#pragma once

#include <stdint.h>
#include <string.h>

#include <string_view>
#include <utility>

#define FORCE_INLINE inline
#define tt_l1_ptr
#define NOC_MAX_BURST_SIZE 16384

#ifndef QSA_NOC_INDEX
#define QSA_NOC_INDEX 1
#endif
constexpr uint8_t noc_index = QSA_NOC_INDEX;
constexpr uint32_t write_cmd_buf = 0;

#ifndef QSA_IDX_BLOCKS
#define QSA_IDX_BLOCKS 0                               // the reader's select: 0 index rows, 1 block ids and the position
#endif
#ifndef QSA_PROBE
#define QSA_PROBE 0
#endif
#ifndef QSA_CMAX                                       // the split (tt/slab/qsa_split.py): list pages a tile, tiles, attend cores
#define QSA_CMAX 520
#endif
#ifndef QSA_TILES
#define QSA_TILES (QSA_ROWS / 32)
#endif
#ifndef QSA_CORES
#define QSA_CORES 1
#endif
constexpr std::pair<std::string_view, uint32_t> kQsaNamedArgs[] = {
    {"QH", QSA_QH}, {"DHt", 8}, {"vDHt", 8}, {"groups", 6 / QSA_QH}, {"rows", QSA_ROWS}, {"idx_cap", 2080},
    {"idx_blocks", QSA_IDX_BLOCKS}, {"blocks", QSA_BLOCKS}, {"Skt", QSA_SKT}, {"probe", QSA_PROBE}, {"q_dram", 1}, {"idx_dram", 1},
    {"cmax", QSA_CMAX}, {"tiles", QSA_TILES}, {"cores", QSA_CORES}};
constexpr uint32_t get_named_compile_time_arg_val(std::string_view name) {
    for (const auto& kv : kQsaNamedArgs) {
        if (kv.first == name) {
            return kv.second;
        }
    }
    return 0xDEADBEEFu;
}

// the harness's model (slab_qsa_cb_harness.cpp)
void cb_reserve_back(uint32_t cb, uint32_t n);
void cb_push_back(uint32_t cb, uint32_t n);
void cb_wait_front(uint32_t cb, uint32_t n);
void cb_pop_front(uint32_t cb, uint32_t n);
uint32_t get_write_ptr(uint32_t cb);
uint32_t get_read_ptr(uint32_t cb);
uint32_t host_arg(uint32_t i);
uint32_t host_common_arg(uint32_t i);
void host_noc_copy(uint64_t src, uint64_t dst, uint32_t bytes);
void invalidate_l1_cache();

template <typename T>
inline T get_arg_val(uint32_t i) {
    return static_cast<T>(host_arg(i));
}
template <typename T>
inline T get_common_arg_val(uint32_t i) {
    return static_cast<T>(host_common_arg(i));
}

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
template <bool DRAM>
inline uint64_t get_noc_addr_from_bank_id(uint32_t, uint32_t addr, uint8_t noc = noc_index) {
    (void)noc;
    return addr;
}
inline void noc_async_read_barrier(uint8_t = noc_index) {}
inline void noc_async_write_barrier(uint8_t = noc_index) {}
inline void noc_async_writes_flushed(uint8_t = noc_index) {}
inline void noc_async_read_one_packet_set_state(uint64_t, uint32_t, uint32_t = 0, uint8_t = noc_index) {}
inline void noc_async_read_set_trid(uint32_t = 0, uint8_t = noc_index) {}
inline void noc_async_read_one_packet_with_state_with_trid(uint32_t, uint32_t, uint32_t, uint32_t = 0, uint8_t = noc_index) {}
inline void noc_async_read_barrier_with_trid(uint32_t, uint8_t = noc_index) {}
inline void reset_noc_trid_barrier_counter(uint32_t = 0xFFFF, uint32_t = noc_index) {}
template <bool update_counter = true, bool posted = false>
inline void noc_async_write_one_packet_with_trid(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t, uint8_t = write_cmd_buf,
                                                 uint8_t = noc_index, uint8_t = 0) {
    host_noc_copy(src, dst, bytes);
}
inline void noc_async_write_barrier_with_trid(uint32_t, uint8_t = noc_index) {}
inline void noc_async_write_flushed_with_trid(uint32_t, uint8_t = noc_index) {}
inline void noc_async_write_set_trid(uint32_t = 0, uint8_t = noc_index) {}
