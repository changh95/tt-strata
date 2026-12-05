// tt-strata P1 2b: a stand-in for tt-metal's dataflow API, for the real attn_worker_reader / attn_worker_writer /
// attn_leader_reader / attn_leader_writer compiled on the host (one shared object per kernel, tt/tests/attn_walk.cpp loads them).
// The semantics follow the pinned tree (strata-deps/tt-metal-p1/tt_metal):
//   CBs: hw/inc/api/dataflow/dataflow_api.h:208-228 (push), 260-280 (pop), 406-424 (reserve: 16-bit free count), 479-490 (wait);
//        pointers in bytes, a wrap only at fifo_limit exactly.
//   NOC addresses: hw/inc/internal/tt-1xx/blackhole/noc/noc_parameters.h:221-222, 336-344 (36 local bits, 6-bit x / y; multicast
//        start x / y at bits 48 / 54). DRAM banks here: x 63, y the bank (the kernels never build a DRAM coordinate themselves).
//   Interleaved pages: hw/inc/internal/dataflow/dataflow_api_addrgen.h:281-303 (bank id % banks, offset (id / banks) x the page
//        aligned to 64 B for InterleavedAddrGen; InterleavedAddrGenFast: the tile size of its format, 2048 B for Float16_b).
// Every call carries its call site (__builtin_FILE / __builtin_LINE default arguments) for the walk's reports.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "../../rt.h"

#define FORCE_INLINE inline __attribute__((always_inline))
#define ALWI inline __attribute__((always_inline))
#define tt_l1_ptr
#define tt_reg_ptr
#define RISCV_DEBUG_REG_WALL_CLOCK_L (walk::kClockAddr)
#define ASSERT(...) ((void)0)
#define WAYPOINT(...) ((void)0)
#define NOC_MAX_BURST_SIZE 16384

#ifndef WALK_NOC_INDEX
#error "WALK_NOC_INDEX: the kernel's NOC (reader 1, writer 0)"
#endif
constexpr uint8_t noc_index = WALK_NOC_INDEX;
#define my_x (walk_my_x())
#define my_y (walk_my_y())

enum class DataFormat : uint8_t { Float32 = 0, Float16 = 1, Bfp8 = 2, Bfp4 = 3, Float16_b = 5, Bfp8_b = 6, Bfp4_b = 7, Bfp2_b = 15,
                                  UInt32 = 24, Invalid = 0xff };

#define WALK_SITE const char *walk_f = __builtin_FILE(), int walk_l = __builtin_LINE()

// ---- circular buffers
inline LocalCBInterface& get_local_cb_interface(uint32_t cb) { return walk_cb_iface(cb); }
inline void cb_reserve_back(uint32_t cb, uint32_t n, WALK_SITE) { walk_cb_reserve_back(cb, n, walk_f, walk_l); }
inline void cb_push_back(uint32_t cb, uint32_t n, WALK_SITE) { walk_cb_push_back(cb, n, walk_f, walk_l); }
inline void cb_wait_front(uint32_t cb, uint32_t n, WALK_SITE) { walk_cb_wait_front(cb, n, walk_f, walk_l); }
inline void cb_pop_front(uint32_t cb, uint32_t n, WALK_SITE) { walk_cb_pop_front(cb, n, walk_f, walk_l); }
inline uint32_t get_write_ptr(uint32_t cb) { return walk_cb_iface(cb).fifo_wr_ptr; }
inline uint32_t get_read_ptr(uint32_t cb) { return walk_cb_iface(cb).fifo_rd_ptr; }
inline volatile uint32_t* get_cb_tiles_acked_ptr(uint32_t cb) { return walk_cb_acked(cb); }
inline volatile uint32_t* get_cb_tiles_received_ptr(uint32_t cb) { return walk_cb_received(cb); }

// ---- args and semaphores
template <typename T>
inline T get_arg_val(uint32_t i, WALK_SITE) {
    return static_cast<T>(walk_arg(i, walk_f, walk_l));
}
template <typename T>
inline T get_common_arg_val(uint32_t i, WALK_SITE) {
    return static_cast<T>(walk_common_arg(i, walk_f, walk_l));
}
inline uint32_t get_semaphore(uint32_t id, WALK_SITE) { return walk_semaphore(id, walk_f, walk_l); }

// ---- NOC addresses
inline uint64_t walk_xy(uint32_t x, uint32_t y, uint64_t addr) { return (uint64_t(y) << 42) | (uint64_t(x) << 36) | addr; }
inline uint64_t get_noc_addr(uint32_t x, uint32_t y, uint32_t addr, uint8_t noc = noc_index) {
    (void)noc;
    return walk_xy(x, y, addr);
}
inline uint64_t get_noc_addr(uint32_t addr, uint8_t noc = noc_index) { return walk_xy(my_x[noc], my_y[noc], addr); }
template <bool DRAM>
inline uint64_t get_noc_addr_from_bank_id(uint32_t bank, uint32_t addr, uint8_t noc = noc_index) {
    static_assert(DRAM, "the walk models DRAM banks only");
    (void)noc;
    return walk_xy(walk::kDramX, bank, addr);
}
inline uint64_t get_noc_multicast_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr, uint8_t noc = noc_index) {
    (void)noc;
    return (uint64_t(x0) << 48) | (uint64_t(y0) << 54) | (uint64_t(x1) << 36) | (uint64_t(y1) << 42) | addr;
}

template <bool DRAM>
struct InterleavedAddrGen {
    uint32_t bank_base_address;
    uint32_t page_size;
    uint64_t get_noc_addr(uint32_t id, uint32_t offset = 0, uint8_t noc = noc_index) const {
        static_assert(DRAM, "the walk models DRAM banks only");
        (void)noc;
        const uint32_t aligned = (page_size + walk::kDramAlign - 1) & ~(walk::kDramAlign - 1);
        return walk_xy(walk::kDramX, id % walk::kDramBanks, bank_base_address + (id / walk::kDramBanks) * aligned + offset);
    }
};
template <bool DRAM>
struct InterleavedAddrGenFast {
    uint32_t bank_base_address;
    uint32_t page_size;
    DataFormat data_format;
    uint64_t get_noc_addr(uint32_t id, uint32_t offset = 0, uint8_t noc = noc_index) const {
        static_assert(DRAM, "the walk models DRAM banks only");
        (void)noc;
        const uint32_t tile = data_format == DataFormat::Float16_b ? 2048u : 0u;
        if (tile == 0 || page_size != tile) {
            walk_assert_fail("InterleavedAddrGenFast: only Float16_b tiles of 2048 B are modelled", __FILE__, __LINE__);
        }
        return walk_xy(walk::kDramX, id % walk::kDramBanks, bank_base_address + (id / walk::kDramBanks) * tile + offset);
    }
};

// ---- NOC transfers (attn_walk.cpp: a read lands at its barrier, a write at its barrier / flush; see its header)
inline void noc_async_read(uint64_t src, uint32_t dst, uint32_t bytes, uint8_t noc = noc_index, WALK_SITE) {
    walk_noc_read(src, dst, bytes, noc, walk_f, walk_l);
}
template <typename AddrGen>
inline void noc_async_read_page(uint32_t id, const AddrGen& g, uint32_t dst, uint32_t offset = 0, uint8_t noc = noc_index, WALK_SITE) {
    walk_noc_read(g.get_noc_addr(id, offset, noc), dst, g.page_size, noc, walk_f, walk_l);
}
inline void noc_async_write(uint32_t src, uint64_t dst, uint32_t bytes, uint8_t noc = noc_index, WALK_SITE) {
    walk_noc_write(src, dst, bytes, noc, false, 0, walk_f, walk_l);
}
inline void noc_async_write_multicast(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t num_dests, bool linked = false,
                                      uint8_t noc = noc_index, WALK_SITE) {
    (void)linked;
    walk_noc_write(src, dst, bytes, noc, true, num_dests, walk_f, walk_l);
}
inline void noc_semaphore_set_multicast(uint32_t src, uint64_t dst, uint32_t num_dests, bool linked = false, uint8_t noc = noc_index,
                                        WALK_SITE) {
    (void)linked;
    walk_noc_write(src, dst, 4, noc, true, num_dests, walk_f, walk_l);
}
inline void noc_inline_dw_write(uint64_t dst, uint32_t val, uint8_t be = 0xF, uint8_t noc = noc_index, WALK_SITE) {
    walk_noc_inline_write(dst, val, be, noc, walk_f, walk_l);
}
inline void noc_semaphore_inc(uint64_t dst, uint32_t incr, uint8_t noc = noc_index, WALK_SITE) {
    walk_noc_sem_inc(dst, incr, noc, walk_f, walk_l);
}
inline void noc_async_read_barrier(uint8_t noc = noc_index, WALK_SITE) { walk_noc_read_barrier(noc, -1, walk_f, walk_l); }
inline void noc_async_read_set_trid(uint32_t trid = 0, uint8_t noc = noc_index, WALK_SITE) {
    walk_noc_set_read_trid(trid, noc, walk_f, walk_l);
}
inline void noc_async_read_barrier_with_trid(uint32_t trid, uint8_t noc = noc_index, WALK_SITE) {
    walk_noc_read_barrier(noc, int(trid), walk_f, walk_l);
}
inline void noc_async_write_barrier(uint8_t noc = noc_index, WALK_SITE) { walk_noc_write_barrier(noc, walk_f, walk_l); }
inline void noc_async_writes_flushed(uint8_t noc = noc_index, WALK_SITE) { walk_noc_write_barrier(noc, walk_f, walk_l); }
inline void noc_async_atomic_barrier(uint8_t noc = noc_index, WALK_SITE) { walk_noc_atomic_barrier(noc, walk_f, walk_l); }
inline void noc_local_state_init(uint8_t noc, WALK_SITE) { walk_noc_state_init(noc, walk_f, walk_l); }

// ---- semaphores (local)
inline void noc_semaphore_wait_min(volatile uint32_t* sem, uint32_t val, WALK_SITE) { walk_sem_wait_min(sem, val, walk_f, walk_l); }
inline void noc_semaphore_set(volatile uint32_t* sem, uint32_t val) { *sem = val; }

inline void invalidate_l1_cache() { walk_spin(); }
