// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP2a: what the GR host stand-ins share (tt/tests/slab_gr_harness.cpp runs the real reader, writer and compute kernels
// on the host): the named compile-time args (-D GR_MODE, GR_RT, GR_INV_H, GR_EPS, GR_PROBE and GR_LAYOUT default 0), the CB calls and
// argument getters the harness implements; GR_DEST_TILES (default 4): DEST's fp32 tiles, 8 for a full-sync program (gr.py full_sync).
#pragma once

#include <stdint.h>
#include <string.h>

#include <string_view>
#include <utility>

#define FORCE_INLINE inline
#define ALWI inline
#define tt_l1_ptr

#ifndef GR_PROBE
#define GR_PROBE 0
#endif
#ifndef GR_LAYOUT
#define GR_LAYOUT 0
#endif
#ifndef GR_DEST_TILES
#define GR_DEST_TILES 4
#endif
#ifndef GR_SUMMED
#define GR_SUMMED 0
#endif
constexpr std::pair<std::string_view, uint32_t> kGrNamedArgs[] = {
    {"mode", GR_MODE}, {"RT", GR_RT}, {"inv_h", GR_INV_H}, {"eps", GR_EPS}, {"probe", GR_PROBE},
    {"layout", GR_LAYOUT}, {"summed", GR_SUMMED}};                             // GR_INV_H, GR_EPS: tt/slab/gr.py f32_bits
constexpr uint32_t get_named_compile_time_arg_val(std::string_view name) {
    for (const auto& kv : kGrNamedArgs) {
        if (kv.first == name) {
            return kv.second;
        }
    }
    return 0xDEADBEEFu;
}

// the harness's model (slab_gr_harness.cpp)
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
// the compute's view of a CB: its format, whether the mode unpacks it straight to DEST, the pages at its front, the next pack slot
bool host_cb_fp32(uint32_t cb);
bool host_cb_to_dest(uint32_t cb);
uint32_t host_cb_front(uint32_t cb);
uint32_t host_pack_slot(uint32_t cb);
[[noreturn]] void host_fail(const char* what, uint32_t a = 0, uint32_t b = 0, uint32_t c = 0);

template <typename T>
inline T get_arg_val(uint32_t i) {
    return static_cast<T>(host_arg(i));
}
template <typename T>
inline T get_common_arg_val(uint32_t i) {
    return static_cast<T>(host_common_arg(i));
}
