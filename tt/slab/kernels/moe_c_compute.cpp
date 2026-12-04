// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP1 slab MoE, phase C (combine), compute. Per unit: the P planes (row-major [32, 320] bf16 each, one role's columns, read
// as 10 tiles of 1,024 contiguous values) summed element by element in fp32 DEST, plane after plane in slot order (copy_tile + add_binary_tile on the
// SFPU; an element-wise sum does not care that the data is row-major, the unpack and the pack keep each value's position), packed to
// cb_sum (bf16, still row-major), then tilized into cb_out: 10 TILE tiles of the partial.
// DEST holds 8 fp32 tiles: passes of up to 4 accumulators (DEST 0, 2, 4, 6) and their operands (DEST 1, 3, 5, 7): 4, 4 and 2 tiles.
// APIs (tt-metal pinned tree, tt_metal/hw/inc/api/compute/): compute_kernel_hw_startup, compute_kernel_hw_startup.h:59-60;
// copy_init / copy_tile, tile_move_copy.h:47 / :126; add_binary_tile_init / add_binary_tile, eltwise_binary_sfpu.h:272 / :103;
// pack_tile<out_of_order>, pack.h:86-87; tilize_init / tilize_block / tilize_uninit, tilize.h:51 / :163 / :235; tile_regs_*, reg_api.h;
// cb_*, cb_api.h; get_tile_address, cb_api.h:172; ckernel::zeroacc as moe_compute's compute.cpp:275.
#include <stdint.h>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "moe_common.hpp"

using namespace slab;

constexpr uint32_t cb_list = 0, cb_planes = 1, cb_sum = 3, cb_out = 16;
constexpr uint32_t kPlaneSlot = kMaxPlanes * kCombineTiles;
constexpr uint32_t kPass = 4;

void kernel_main() {
    compute_kernel_hw_startup(cb_planes, cb_planes, cb_sum);
    MATH((ckernel::zeroacc()));

    cb_wait_front(cb_list, 1);
    volatile uint32_t* list = reinterpret_cast<volatile uint32_t*>(get_tile_address(cb_list, 0));
    const uint32_t n = list[0];
    for (uint32_t u = 0; u < n; u++) {
        const uint32_t planes = list[1 + kCombineWords * u + 2];
        cb_wait_front(cb_planes, kPlaneSlot);
        cb_reserve_back(cb_sum, kCombineTiles);
        for (uint32_t j0 = 0; j0 < kCombineTiles; j0 += kPass) {
            const uint32_t np = kCombineTiles - j0 < kPass ? kCombineTiles - j0 : kPass;     // 10 tiles: passes of 4, 4, 2
            tile_regs_acquire();
            copy_init(cb_planes);
            for (uint32_t j = 0; j < np; j++) {
                copy_tile(cb_planes, j0 + j, 2 * j);
            }
            for (uint32_t p = 1; p < planes; p++) {
                // the previous plane's SFPU adds read DEST 2j+1; the FPU copies below overwrite it, and an FPU op after an SFPU op
                // does not wait for it on its own (only the SFPU waits for the FPU, llk_math_eltwise_sfpu_common.h:20): stall the math
                // thread until the SFPU is done, as tt-llk's reduce does (tt_llk_blackhole/llk_lib/llk_math_reduce.h:52)
                MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
                copy_init(cb_planes);
                for (uint32_t j = 0; j < np; j++) {
                    copy_tile(cb_planes, p * kCombineTiles + j0 + j, 2 * j + 1);
                }
                add_binary_tile_init();
                for (uint32_t j = 0; j < np; j++) {
                    add_binary_tile(2 * j, 2 * j + 1, 2 * j);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < np; j++) {
                pack_tile<true>(2 * j, cb_sum, j0 + j);
            }
            tile_regs_release();
        }
        cb_push_back(cb_sum, kCombineTiles);
        cb_pop_front(cb_planes, kPlaneSlot);

        cb_wait_front(cb_sum, kCombineTiles);
        cb_reserve_back(cb_out, kCombineTiles);
        tilize_init(cb_sum, kCombineTiles, cb_out);
        tilize_block(cb_sum, kCombineTiles, cb_out);
        tilize_uninit(cb_sum, cb_out);
        cb_push_back(cb_out, kCombineTiles);
        cb_pop_front(cb_sum, kCombineTiles);
    }
}
