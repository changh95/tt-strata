// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP2a slab gated residual, compute (docs/tt/prefill-rp2-gr.md §4). HiFi4, fp32 DEST, half sync (4 tiles), approx off
// (tt/slab/gr.py). One mode a program. All arithmetic runs on the SFPU in fp32 DEST, from the inputs to one BF16 rounding at each
// output's pack; the FPU only copies BF16 tiles (exact) into DEST:
//   norm  (unit b * RT + rt): inv = rsqrt((s0 + s1 + s2 + s3) / 2560 + 1e-6) from the 4 chips' sums of squares (column 0 of each
//         statistics tile; chip order 0..3), packed fp32 (the writer's 1 / rms output and this unit's own); then per hidden tile
//         n = (r * inv) * gamma: r times column 0 of inv broadcast over the columns, times the gamma rows tile; packed BF16.
//   mid   (unit rt): per partial tile t = 0..10 the 4 chips' tiles added in chip order 0..3; t < 10 (the 320 rank columns): silu,
//         packed BF16 (low; its tiles 10, 11 are the writer's zeros: the 60 pad and the 4 injection columns never reach silu); t = 10
//         (columns 320..351, the 4 injection logits in its columns 0..3): 2 sigmoid, packed fp32 (the injection; its columns 4..31,
//         2 sigmoid(0) of the zero pad, are never used).
//   gate  (unit g * RT + rt): per hidden tile ct = g * 5 + j the branch sum, in branch order 0..3, of sigmoid(up_b) * n_b with n_b made
//         again exactly as norm makes it ((r * inv) * gamma, the same instructions, so the same fp32 bits as the n norm rounds to BF16
//         for the down matmul); the running sum is held fp32 in cb_acc between the branches; packed BF16 after branch 3.
//   write (unit b * RT + rt): per hidden tile r + y * inj_b, inj_b column 0 of the injection tile (the reader moved column b there)
//         broadcast over the columns; packed BF16.
// Within one tile_regs_acquire the BF16 copies (the FPU's MOVA2D) come first, into DEST tiles the SFPU has not touched in it; fp32
// inputs are unpacked straight into DEST (UnpackToDestFp32, per mode in tt/slab/gr.py), which waits for the SFPU
// (cmath_common.h:246-253).
// tt-metal compute API (pinned tree, tt_metal/hw/inc/api/compute/): copy_init tile_move_copy.h:47, copy_tile :126; sfpu_bcast_col_init
// sfpu_binary_bcast.h:36, sfpu_mul_bcast_col :107 (column 0 broadcast in DEST, fp32, masked bitwise so the other columns' values never
// enter); add_binary_tile / mul_binary_tile (+ _init) eltwise_binary_sfpu.h:68, :103, :268-276; binop_with_scalar_tile_init /
// add_unary_tile / mul_unary_tile eltwise_unary/binop_with_scalar.h:36, :61, :157; rsqrt_tile (+ _init) eltwise_unary/rsqrt.h:21, :45;
// sigmoid_tile / silu_tile (+ _init) compute_kernel_api.h:127-209; reconfig_data_format_srca reconfig_data_format.h:195,
// pack_reconfig_data_format :472; pack_tile pack.h:87; compute_kernel_hw_startup compute_kernel_hw_startup.h:60; the CB, DEST and
// argument calls through common.h (cb_api.h, reg_api.h, get_arg_val :88).
// Named compile-time args: mode, RT, inv_h (fp32 bits of 1/2560), eps (fp32 bits of 1e-6), probe (timing only, slab_check gr
// --gr-programs; 0 in serving: then every `if constexpr (kMath)` below is taken and the kernel is the one without the arg; bit 2: no
// arithmetic, the CB traffic, DEST cycles and packs stay). Runtime args: 0 the unit count, then the units.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "gr_cbs.hpp"

using namespace slab::gr;

constexpr uint32_t mode = get_named_compile_time_arg_val("mode");
constexpr uint32_t RT = get_named_compile_time_arg_val("RT");
constexpr uint32_t inv_h = get_named_compile_time_arg_val("inv_h");
constexpr uint32_t eps = get_named_compile_time_arg_val("eps");
constexpr uint32_t probe = get_named_compile_time_arg_val("probe");
constexpr bool kMath = (probe & 2) == 0;
constexpr uint32_t kTwo = 0x40000000;                       // fp32 2.0

ALWI void copy_from(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

// commit DEST tile dst and pack it as one page of cb
ALWI void pack_one(uint32_t dst, uint32_t cb) {
    cb_reserve_back(cb, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb);
    pack_tile(dst, cb);
    tile_regs_release();
    cb_push_back(cb, 1);
}

// DEST 0 = ((DEST 0 + DEST 1) + DEST 2) + DEST 3 (the 4 chips' terms, chip order)
ALWI void sum4() {
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    add_binary_tile(0, 2, 0);
    add_binary_tile(0, 3, 0);
}

// DEST d = (DEST d * column 0 of DEST v) * DEST g: n from the residual tile, 1 / rms and the gamma tile (norm and gate alike)
ALWI void scale(uint32_t d, uint32_t v, uint32_t g) {
    sfpu_bcast_col_init();
    sfpu_mul_bcast_col(d, v);
    mul_binary_tile_init();
    mul_binary_tile(d, g, d);
}

void norm(uint32_t units) {
    uint32_t last_b = kB;
    for (uint32_t i = 0; i < units; ++i) {
        const uint32_t b = get_arg_val<uint32_t>(1 + i) / RT;
        if (b != last_b) {                                      // gamma's 20 tiles: kept while the branch stays
            if (last_b != kB) {
                cb_pop_front(cb_c, kHL);
            }
            cb_wait_front(cb_c, kHL);
            last_b = b;
        }
        cb_wait_front(cb_b, 4);
        tile_regs_acquire();
        if constexpr (kMath) {
            for (uint32_t c = 0; c < 4; ++c) {
                copy_from(cb_b, c, c);
            }
            sum4();
            binop_with_scalar_tile_init();
            mul_unary_tile(0, inv_h);
            add_unary_tile(0, eps);
            rsqrt_tile_init();
            rsqrt_tile(0);
        }
        cb_reserve_back(cb_tmp, 1);
        cb_reserve_back(cb_out2, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_tmp);
        pack_tile(0, cb_tmp);
        pack_tile(0, cb_out2);
        tile_regs_release();
        cb_push_back(cb_tmp, 1);
        cb_push_back(cb_out2, 1);
        cb_pop_front(cb_b, 4);
        cb_wait_front(cb_tmp, 1);
        for (uint32_t ct = 0; ct < kHL; ct += 2) {
            cb_wait_front(cb_a, 2);
            cb_reserve_back(cb_out, 2);
            tile_regs_acquire();
            if constexpr (kMath) {
                copy_from(cb_a, 0, 0);                          // r (BF16, the FPU) first
                copy_tile(cb_a, 1, 1);
                copy_from(cb_tmp, 0, 2);                        // 1 / rms
                copy_from(cb_c, ct, 3);                         // gamma
                scale(0, 2, 3);
                copy_from(cb_c, ct + 1, 3);
                scale(1, 2, 3);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_out);
            pack_tile(0, cb_out);
            pack_tile(1, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 2);
            cb_pop_front(cb_a, 2);
        }
        cb_pop_front(cb_tmp, 1);
    }
    if (last_b != kB) {
        cb_pop_front(cb_c, kHL);
    }
}

void mid(uint32_t units) {
    for (uint32_t i = 0; i < units; ++i) {
        for (uint32_t t = 0; t <= kInjT; ++t) {
            cb_wait_front(cb_a, 4);
            tile_regs_acquire();
            if constexpr (kMath) {
                for (uint32_t c = 0; c < 4; ++c) {
                    copy_from(cb_a, c, c);
                }
                sum4();
            }
            if (t < kRankT) {
                if constexpr (kMath) {
                    silu_tile_init();
                    silu_tile(0);
                }
                pack_one(0, cb_out);
            } else {
                if constexpr (kMath) {
                    sigmoid_tile_init();
                    sigmoid_tile(0);
                    binop_with_scalar_tile_init();
                    mul_unary_tile(0, kTwo);
                }
                pack_one(0, cb_out2);
            }
            cb_pop_front(cb_a, 4);
        }
    }
}

void gate(uint32_t units) {
    uint32_t last_g = kGroups;
    for (uint32_t i = 0; i < units; ++i) {
        const uint32_t g = get_arg_val<uint32_t>(1 + i) / RT;
        if (g != last_g) {                                      // the group's 4 x 5 gamma tiles: kept while the group stays
            if (last_g != kGroups) {
                cb_pop_front(cb_c, kB * kGroupT);
            }
            cb_wait_front(cb_c, kB * kGroupT);
            last_g = g;
        }
        cb_wait_front(cb_d, kB);
        for (uint32_t j = 0; j < kGroupT; ++j) {
            cb_wait_front(cb_a, kB);
            cb_wait_front(cb_b, kB);
            for (uint32_t b = 0; b < kB; ++b) {
                tile_regs_acquire();
                if constexpr (kMath) {
                    copy_from(cb_a, b, 0);                      // up_b, r_b (BF16, the FPU) first
                    copy_from(cb_b, b, 1);
                    copy_from(cb_d, b, 2);                      // 1 / rms (b, rt)
                    copy_from(cb_c, b * kGroupT + j, 3);        // gamma (b, ct)
                    scale(1, 2, 3);                             // n_b
                    sigmoid_tile_init();
                    sigmoid_tile(0);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);                   // sigmoid(up_b) * n_b
                }
                if (b > 0) {
                    cb_wait_front(cb_acc, 1);
                    if constexpr (kMath) {
                        copy_from(cb_acc, 0, 2);
                        add_binary_tile_init();
                        add_binary_tile(2, 0, 0);               // the sum of branches 0..b-1, plus branch b
                    }
                    cb_pop_front(cb_acc, 1);
                }
                pack_one(0, b + 1 < kB ? cb_acc : cb_out);
            }
            cb_pop_front(cb_a, kB);
            cb_pop_front(cb_b, kB);
        }
        cb_pop_front(cb_d, kB);
    }
    if (last_g != kGroups) {
        cb_pop_front(cb_c, kB * kGroupT);
    }
}

void write(uint32_t units) {
    for (uint32_t i = 0; i < units; ++i) {
        cb_wait_front(cb_c, 1);
        for (uint32_t ct = 0; ct < kHL; ++ct) {
            cb_wait_front(cb_a, 1);
            cb_wait_front(cb_b, 1);
            tile_regs_acquire();
            if constexpr (kMath) {
                copy_from(cb_a, 0, 0);                          // r, y (BF16, the FPU) first
                copy_from(cb_b, 0, 1);
                copy_from(cb_c, 0, 2);                          // the injection, column 0 the branch's
                sfpu_bcast_col_init();
                sfpu_mul_bcast_col(1, 2);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            pack_one(0, cb_out);
            cb_pop_front(cb_a, 1);
            cb_pop_front(cb_b, 1);
        }
        cb_pop_front(cb_c, 1);
    }
}

void kernel_main() {
    const uint32_t units = get_arg_val<uint32_t>(0);
    if constexpr (mode == kNorm) {
        compute_kernel_hw_startup(cb_a, cb_b, cb_out);
        norm(units);
    } else if constexpr (mode == kMid) {
        compute_kernel_hw_startup(cb_a, cb_out);
        mid(units);
    } else if constexpr (mode == kGate) {
        compute_kernel_hw_startup(cb_a, cb_b, cb_out);
        gate(units);
    } else {
        compute_kernel_hw_startup(cb_a, cb_b, cb_out);
        write(units);
    }
}
