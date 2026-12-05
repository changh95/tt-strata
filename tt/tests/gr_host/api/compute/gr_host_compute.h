// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP2a: a host stand-in for the tt-metal compute API calls kernels/gr_compute.cpp makes, so the real compute kernel runs on
// the host next to the real reader and writer (tt/tests/slab_gr_harness.cpp). DEST is 4 fp32 tiles (fp32 DEST, half sync; 8 for a
// full-sync program, GR_DEST_TILES), row-major
// 32 x 32 once unpacked; a CB page is a TILE-layout tile (4 faces of 16 x 16), BF16 or fp32. The arithmetic is float32 as the API
// documents it (an SFPU op on fp32 DEST; the transcendentals from <math.h>, not the SFPU's own). The stand-in also enforces the
// kernel's rules, and fails the run (host_fail) when one breaks:
//   - the DEST cycle: acquire, then copies and SFPU ops, commit, wait, packs, release; tile indices below GR_DEST_TILES;
//   - a copy reads a tile within the pages at its CB's front, after copy_init and the SrcA format of that CB;
//   - an fp32 CB is copied only when the mode unpacks it straight to DEST (else SrcA would cut it to TF32);
//   - a BF16 copy (the FPU) never lands on a DEST tile an SFPU op touched in the same acquire;
//   - every SFPU op follows its own init (another SFPU op's init in between counts as lost: the column broadcast's mask and replay
//     slot, the binary ops' and the transcendentals' state);
//   - a pack goes to the CB's next reserved slot (the harness checks a push hands over exactly the packed pages), with that CB's pack
//     format configured.
#pragma once

#include <math.h>

#include "../../gr_host_common.h"

enum class HostSfpu { none, add, mul, bcast_col, scalar, rsqrt, sigmoid, silu };

struct HostDest {
    float t[GR_DEST_TILES][1024];
    bool sfpu[GR_DEST_TILES];
    int phase = 0;                          // 0 released, 1 acquired, 2 committed, 3 waited
    HostSfpu sfpu_init = HostSfpu::none;
    uint32_t copy_cb = 0xFFFF, srca_cb = 0xFFFF, pack_cb = 0xFFFF;
};
inline HostDest g_dest;

inline uint32_t host_tile_offset(uint32_t r, uint32_t c) {          // a TILE-layout element: faces 0..3, rows of 16
    return ((r / 16) * 2 + c / 16) * 256 + (r % 16) * 16 + (c % 16);
}
inline float host_bf16_to_f32(uint16_t v) {
    uint32_t b = uint32_t(v) << 16;
    float f;
    memcpy(&f, &b, 4);
    return f;
}
inline uint16_t host_f32_to_bf16(float f) {                         // round to nearest even
    uint32_t b;
    memcpy(&b, &f, 4);
    return uint16_t((b + 0x7FFF + ((b >> 16) & 1)) >> 16);
}
inline float host_bits_f32(uint32_t b) {
    float f;
    memcpy(&f, &b, 4);
    return f;
}

inline void host_need(bool ok, const char* what, uint32_t a = 0, uint32_t b = 0) {
    if (!ok) {
        host_fail(what, a, b);
    }
}
inline void host_math(uint32_t d) {
    host_need(g_dest.phase == 1, "a DEST op outside acquire / commit", d);
    host_need(d < GR_DEST_TILES, "a DEST tile past the program's DEST (4 fp32 half sync, 8 full sync)", d);
}
inline void host_sfpu(HostSfpu kind, uint32_t a, uint32_t b = 0, uint32_t o = 0) {
    host_need(g_dest.sfpu_init == kind, "an SFPU op without its init", uint32_t(kind), uint32_t(g_dest.sfpu_init));
    host_math(a);
    host_math(b);
    host_math(o);
    g_dest.sfpu[a] = g_dest.sfpu[b] = g_dest.sfpu[o] = true;
}

// ---- api/compute: the DEST cycle, inits, copies, packs ----
ALWI void compute_kernel_hw_startup(uint32_t icb0, uint32_t icb1, uint32_t ocb) {
    (void)icb1;
    g_dest.srca_cb = icb0;
    g_dest.pack_cb = ocb;
}
ALWI void compute_kernel_hw_startup(uint32_t icb0, uint32_t ocb) { compute_kernel_hw_startup(icb0, icb0, ocb); }
ALWI void tile_regs_acquire() {
    host_need(g_dest.phase == 0, "acquire twice");
    g_dest.phase = 1;
    for (bool& s : g_dest.sfpu) {
        s = false;
    }
}
ALWI void tile_regs_commit() {
    host_need(g_dest.phase == 1, "commit without acquire");
    g_dest.phase = 2;
}
ALWI void tile_regs_wait() {
    host_need(g_dest.phase == 2, "wait without commit");
    g_dest.phase = 3;
}
ALWI void tile_regs_release() {
    host_need(g_dest.phase == 3, "release without wait");
    g_dest.phase = 0;
}
ALWI void reconfig_data_format_srca(uint32_t cb) { g_dest.srca_cb = cb; }
ALWI void pack_reconfig_data_format(uint32_t cb) { g_dest.pack_cb = cb; }
ALWI void copy_init(uint32_t cb) { g_dest.copy_cb = cb; }
ALWI void copy_tile(uint32_t cb, uint32_t tile, uint32_t d) {
    host_math(d);
    host_need(g_dest.copy_cb == cb, "copy_tile without copy_init of its CB", cb, g_dest.copy_cb);
    host_need(g_dest.srca_cb == cb || host_cb_fp32(g_dest.srca_cb) == host_cb_fp32(cb), "copy_tile with another CB's SrcA format", cb);
    host_need(tile < host_cb_front(cb), "copy_tile past the pages at the CB's front", cb, tile);
    const uint32_t page = get_read_ptr(cb) + tile * (host_cb_fp32(cb) ? 4096u : 2048u);
    if (host_cb_fp32(cb)) {
        host_need(host_cb_to_dest(cb), "an fp32 CB copied through SrcA (TF32)", cb);
        const float* s = reinterpret_cast<const float*>(uintptr_t(page));
        for (uint32_t r = 0; r < 32; ++r) {
            for (uint32_t c = 0; c < 32; ++c) {
                g_dest.t[d][r * 32 + c] = s[host_tile_offset(r, c)];
            }
        }
    } else {
        host_need(!g_dest.sfpu[d], "a BF16 copy (the FPU) onto a DEST tile the SFPU touched in this acquire", d, cb);
        const uint16_t* s = reinterpret_cast<const uint16_t*>(uintptr_t(page));
        for (uint32_t r = 0; r < 32; ++r) {
            for (uint32_t c = 0; c < 32; ++c) {
                g_dest.t[d][r * 32 + c] = host_bf16_to_f32(s[host_tile_offset(r, c)]);
            }
        }
    }
}
ALWI void pack_tile(uint32_t d, uint32_t cb, uint32_t out_index = 0) {
    host_need(out_index == 0, "an out-of-order pack");
    host_need(g_dest.phase == 3, "a pack outside wait / release", d);
    host_need(d < GR_DEST_TILES, "a pack of a DEST tile past the program's DEST", d);
    host_need(g_dest.pack_cb == cb || host_cb_fp32(g_dest.pack_cb) == host_cb_fp32(cb), "a pack with another CB's format", cb);
    const uint32_t page = host_pack_slot(cb);
    if (host_cb_fp32(cb)) {
        float* o = reinterpret_cast<float*>(uintptr_t(page));
        for (uint32_t r = 0; r < 32; ++r) {
            for (uint32_t c = 0; c < 32; ++c) {
                o[host_tile_offset(r, c)] = g_dest.t[d][r * 32 + c];
            }
        }
    } else {
        uint16_t* o = reinterpret_cast<uint16_t*>(uintptr_t(page));
        for (uint32_t r = 0; r < 32; ++r) {
            for (uint32_t c = 0; c < 32; ++c) {
                o[host_tile_offset(r, c)] = host_f32_to_bf16(g_dest.t[d][r * 32 + c]);
            }
        }
    }
}

// ---- the SFPU ops kernels/gr_compute.cpp uses ----
ALWI void add_binary_tile_init() { g_dest.sfpu_init = HostSfpu::add; }
ALWI void mul_binary_tile_init() { g_dest.sfpu_init = HostSfpu::mul; }
ALWI void sfpu_bcast_col_init() { g_dest.sfpu_init = HostSfpu::bcast_col; }
ALWI void binop_with_scalar_tile_init() { g_dest.sfpu_init = HostSfpu::scalar; }
ALWI void rsqrt_tile_init() { g_dest.sfpu_init = HostSfpu::rsqrt; }
ALWI void sigmoid_tile_init() { g_dest.sfpu_init = HostSfpu::sigmoid; }
ALWI void silu_tile_init() { g_dest.sfpu_init = HostSfpu::silu; }
ALWI void add_binary_tile(uint32_t a, uint32_t b, uint32_t o) {
    host_sfpu(HostSfpu::add, a, b, o);
    for (uint32_t i = 0; i < 1024; ++i) {
        g_dest.t[o][i] = g_dest.t[a][i] + g_dest.t[b][i];
    }
}
ALWI void mul_binary_tile(uint32_t a, uint32_t b, uint32_t o) {
    host_sfpu(HostSfpu::mul, a, b, o);
    for (uint32_t i = 0; i < 1024; ++i) {
        g_dest.t[o][i] = g_dest.t[a][i] * g_dest.t[b][i];
    }
}
// DEST[d][r][c] *= DEST[v][r][0]: only column 0 of v is read (sfpu_binary_bcast.h: its other columns are masked off bitwise)
template <bool unused = true>
ALWI void sfpu_mul_bcast_col(uint32_t d, uint32_t v) {
    host_sfpu(HostSfpu::bcast_col, d, v, d);
    for (uint32_t r = 0; r < 32; ++r) {
        const float s = g_dest.t[v][r * 32];
        for (uint32_t c = 0; c < 32; ++c) {
            g_dest.t[d][r * 32 + c] *= s;
        }
    }
}
ALWI void mul_unary_tile(uint32_t d, uint32_t bits) {
    host_sfpu(HostSfpu::scalar, d, d, d);
    for (float& x : g_dest.t[d]) {
        x *= host_bits_f32(bits);
    }
}
ALWI void add_unary_tile(uint32_t d, uint32_t bits) {
    host_sfpu(HostSfpu::scalar, d, d, d);
    for (float& x : g_dest.t[d]) {
        x += host_bits_f32(bits);
    }
}
ALWI void rsqrt_tile(uint32_t d) {
    host_sfpu(HostSfpu::rsqrt, d, d, d);
    for (float& x : g_dest.t[d]) {
        x = 1.0f / sqrtf(x);
    }
}
ALWI void sigmoid_tile(uint32_t d) {
    host_sfpu(HostSfpu::sigmoid, d, d, d);
    for (float& x : g_dest.t[d]) {
        x = 1.0f / (1.0f + expf(-x));
    }
}
ALWI void silu_tile(uint32_t d) {
    host_sfpu(HostSfpu::silu, d, d, d);
    for (float& x : g_dest.t[d]) {
        x = x * (1.0f / (1.0f + expf(-x)));
    }
}
