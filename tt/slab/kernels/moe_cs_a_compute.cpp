// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 slab MoE on the column-split layout (docs/tt/prefill-rp1-slab-moe.md §20; tt/slab/moe_cs.py), phase A' (gate/up),
// compute. Per unit (expert e, row tiles [g0, g0 + mt)): wait for nothing until row tile 0's x is tilized, then the expert's W01 slot
// (800 tiles, tile (k, j) at 10 k + j, row k = [G c0, U c0, G c1, U c1, ..., G c4, U c4]); per row tile:
//   1. tilize its x: 4 quarters (20 tiles each) into cb_x (80 tiles, K tile k at k);
//   2. pass 1, fp32 DEST: matmul_block ct 4 at in1 10 k (G c0, U c0, G c1, U c1 -> DEST 0..3) and ct 2 at 10 k + 4 (G c2, U c2 -> DEST 4,
//      5) over k = 0..79 in order; the score tile to DEST 6 (times score_comp); a = silu(G x) * (U x) * s for DEST 0, 2, 4, packed
//      to cb_a slot positions 0, 1, 2;
//   3. pass 2: ct 4 at 10 k + 6 (G c3, U c3, G c4, U c4 -> DEST 0..3), the score to DEST 6, a for DEST 0, 2 packed to positions 3, 4;
//      cb_a's slot (5 tiles: the row tile's a for the chip's 5 intermediate tiles) pushed.
// Today's phase A arithmetic (moe_a_compute.cpp: an even role's 3 columns, then an odd role's 2), with the in1 indices of this layout.
// score_comp (named compile-time arg, fp32 bits; 0 = off): the LoFi score compensation (tt/slab/moe_work.py SCORE_COMP).
// probe (moe_common.hpp): with kProbeNoMath no tilize, matmul or SFPU work runs (the packs still do), for timing only.
// The matmul maps in0 (x) to SrcB and in1 (the bf4 weights) to SrcA (compute_kernel_hw_startup<SrcOrder::Reverse>), so SrcA is
// reconfigured to bf16 around the tilize and the score copy, and back to bf4 for the matmuls.
// APIs (tt-metal pinned tree, tt_metal/hw/inc/api/compute/): as moe_a_compute.cpp: compute_kernel_hw_startup, compute_kernel_hw_startup.h:
// 59-60; matmul_block_init / matmul_block, matmul.h:208 / :258; tilize_init / tilize_block / tilize_uninit, tilize.h:51 / :163 / :235;
// copy_init / copy_tile, tile_move_copy.h:47 / :126; binop_with_scalar_tile_init / mul_unary_tile, eltwise_unary/binop_with_scalar.h:157 /
// :61; silu_tile_init / silu_tile, compute_kernel_api.h:209 / :194; mul_binary_tile_init / mul_binary_tile, eltwise_binary_sfpu.h:268 /
// :68; reconfig_data_format_srca, reconfig_data_format.h:205; pack_tile<out_of_order>, pack.h:86-87; tile_regs_*, reg_api.h:50-106;
// cb_wait_front / cb_pop_front / cb_reserve_back / cb_push_back, cb_api.h:44 / :76 / :92 / :130; get_tile_address, cb_api.h:172;
// ckernel::zeroacc as moe_compute's compute (ttnn/cpp/ttnn/operations/experimental/ccl/moe_compute/device/kernels/compute.cpp:275).
#include <stdint.h>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "moe_common.hpp"

using namespace slab;

constexpr uint32_t cb_list = 0, cb_stage = 1, cb_x = 2, cb_w = 3, cb_score = 4, cb_a = 16;
constexpr uint32_t probe = get_named_compile_time_arg_val("probe");
constexpr uint32_t score_comp = get_named_compile_time_arg_val("score_comp");
constexpr bool kMath = (probe & kProbeNoMath) == 0;
constexpr uint32_t kScoreDst = 6;

// one pass over K: ct_a tiles at in1 10 k + off_a (DEST 0..), then (ct_b > 0) ct_b tiles at 10 k + off_b (DEST ct_a..); the score at
// DEST 6; a = silu(G) * U * s for the G / U pairs; `pairs` a tiles packed to cb_a positions pos0..
template <uint32_t ct_a, uint32_t off_a, uint32_t ct_b, uint32_t off_b>
inline void pass(uint32_t pos0) {
    constexpr uint32_t pairs = (ct_a + ct_b) / 2;
    if constexpr (kMath) {
        matmul_block_init(cb_x, cb_w, 0, ct_a, 1, 1);
    }
    tile_regs_acquire();
    if constexpr (kMath) {
        for (uint32_t k = 0; k < kHt; k++) {
            matmul_block(cb_x, cb_w, k, kCsW01RowTiles * k + off_a, 0, 0, ct_a, 1, 1);
        }
        if constexpr (ct_b > 0) {
            matmul_block_init(cb_x, cb_w, 0, ct_b, 1, 1);
            for (uint32_t k = 0; k < kHt; k++) {
                matmul_block(cb_x, cb_w, k, kCsW01RowTiles * k + off_b, ct_a, 0, ct_b, 1, 1);
            }
        }
        reconfig_data_format_srca(cb_w, cb_score);
        copy_init(cb_score);
        copy_tile(cb_score, 0, kScoreDst);
        if constexpr (score_comp != 0) {
            binop_with_scalar_tile_init();
            mul_unary_tile(kScoreDst, score_comp);
        }
        silu_tile_init();
        for (uint32_t p = 0; p < pairs; p++) {
            silu_tile(2 * p);
        }
        mul_binary_tile_init();
        for (uint32_t p = 0; p < pairs; p++) {
            mul_binary_tile(2 * p, 2 * p + 1, 2 * p);
            mul_binary_tile(2 * p, kScoreDst, 2 * p);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t p = 0; p < pairs; p++) {
        pack_tile<true>(2 * p, cb_a, pos0 + p);
    }
    tile_regs_release();
    if constexpr (kMath) {
        reconfig_data_format_srca(cb_score, cb_w);
    }
}

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_a);
    MATH((ckernel::zeroacc()));

    cb_wait_front(cb_list, 1);
    volatile uint32_t* list = reinterpret_cast<volatile uint32_t*>(get_tile_address(cb_list, 0));
    const uint32_t n = list[0];
    for (uint32_t u = 0; u < n; u++) {
        volatile uint32_t* wd = list + 1 + kUnitWords * u;
        const uint32_t mt = wd[2];
        for (uint32_t rt = 0; rt < mt; rt++) {
            // 1. x, tilized
            if constexpr (kMath) {
                reconfig_data_format_srca(cb_w, cb_stage);
                tilize_init(cb_stage, kXQuarterTiles, cb_x);
            }
            cb_reserve_back(cb_x, kHt);
            for (uint32_t q = 0; q < 4; q++) {
                cb_wait_front(cb_stage, kXQuarterTiles);
                if constexpr (kMath) {
                    tilize_block(cb_stage, kXQuarterTiles, cb_x, 0, q * kXQuarterTiles);
                }
                cb_pop_front(cb_stage, kXQuarterTiles);
            }
            if constexpr (kMath) {
                tilize_uninit(cb_stage, cb_x);
            }
            cb_push_back(cb_x, kHt);
            cb_wait_front(cb_x, kHt);
            cb_wait_front(cb_score, 1);
            if (rt == 0) {
                cb_wait_front(cb_w, kCsW01Tiles);
            }
            if constexpr (kMath) {
                reconfig_data_format_srca(cb_stage, cb_w);
            }
            // 2, 3. the two passes, one cb_a slot of 5 tiles
            cb_reserve_back(cb_a, kCsCols);
            pass<4, 0, 2, 4>(0);
            pass<4, 6, 0, 0>(3);
            cb_push_back(cb_a, kCsCols);
            cb_pop_front(cb_score, 1);
            cb_pop_front(cb_x, kHt);
        }
        cb_pop_front(cb_w, kCsW01Tiles);
    }
}
