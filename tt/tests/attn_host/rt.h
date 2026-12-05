// tt-strata P1 2b: the host walk of the resident attention kernels — the runtime interface the dataflow stand-in
// (api/dataflow/dataflow_api.h) calls into. Implemented in tt/tests/attn_walk.cpp. One process per core: the core's L1 is mapped at its
// device addresses, so a kernel's raw L1 pointers work as they are.
#pragma once
#include <stdint.h>

// (tt-metal hw/inc/internal/circular_buffer_interface.h:89-107, the fields the kernels touch; dataflow pointers in bytes)
struct LocalCBInterface {
    uint32_t fifo_size;
    uint32_t fifo_limit;
    uint32_t fifo_page_size;
    uint32_t fifo_num_pages;
    uint32_t fifo_rd_ptr;
    uint32_t fifo_wr_ptr;
    uint32_t tiles_acked_received_init;
    uint32_t fifo_wr_tile_ptr;
};

namespace walk {
constexpr uint32_t kSemBase = 0x18000;    // get_semaphore(id) = kSemBase + 16 id (below the CBs, as the kernel config buffer is)
constexpr uint32_t kClockAddr = 0x1f000;  // RISCV_DEBUG_REG_WALL_CLOCK_L stand-in
constexpr uint32_t kL1Low = 0x10000;      // the mapped part of a core's L1: [kL1Low, kL1Top)
constexpr uint32_t kL1Top = 0x180000;
constexpr uint32_t kDramX = 63;           // a DRAM bank's NOC address: x 63, y the bank
constexpr uint32_t kDramBanks = 8;
constexpr uint32_t kDramAlign = 64;

// a site in the code (kernel file:line, or a citation of the compute kernel for the replay)
struct Site {
    const char* file;
    int line;
};
}  // namespace walk

LocalCBInterface& walk_cb_iface(uint32_t cb);
volatile uint32_t* walk_cb_received(uint32_t cb);
volatile uint32_t* walk_cb_acked(uint32_t cb);
void walk_cb_reserve_back(uint32_t cb, uint32_t n, const char* f, int l);
void walk_cb_push_back(uint32_t cb, uint32_t n, const char* f, int l);
void walk_cb_wait_front(uint32_t cb, uint32_t n, const char* f, int l);
void walk_cb_pop_front(uint32_t cb, uint32_t n, const char* f, int l);
uint32_t walk_arg(uint32_t i, const char* f, int l);
uint32_t walk_common_arg(uint32_t i, const char* f, int l);
uint32_t walk_semaphore(uint32_t id, const char* f, int l);
uint8_t* walk_my_x();
uint8_t* walk_my_y();
void walk_noc_read(uint64_t src, uint32_t dst, uint32_t bytes, uint8_t noc, const char* f, int l);
void walk_noc_write(uint32_t src, uint64_t dst, uint32_t bytes, uint8_t noc, bool mcast, uint32_t num_dests, const char* f, int l);
void walk_noc_inline_write(uint64_t dst, uint32_t val, uint8_t be, uint8_t noc, const char* f, int l);
void walk_noc_sem_inc(uint64_t dst, uint32_t incr, uint8_t noc, const char* f, int l);
void walk_noc_read_barrier(uint8_t noc, int trid, const char* f, int l);
void walk_noc_write_barrier(uint8_t noc, const char* f, int l);
void walk_noc_atomic_barrier(uint8_t noc, const char* f, int l);
void walk_noc_set_read_trid(uint32_t trid, uint8_t noc, const char* f, int l);
void walk_noc_state_init(uint8_t noc, const char* f, int l);
void walk_sem_wait_min(volatile uint32_t* sem, uint32_t val, const char* f, int l);
void walk_spin();  // invalidate_l1_cache: a spin loop's body — yield, and note the thread is alive
void walk_assert_fail(const char* what, const char* f, int l);
