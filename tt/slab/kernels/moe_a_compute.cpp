// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP1 slab MoE, phase A (gate/up), compute. Per unit (tt/slab/moe_work.py):
//   1. tilize the unit's x rows: 4 quarters (20 tiles each) per row tile into cb_x, row tile rt's K tile k at rt * 80 + k;
//   2. per role and row tile, in fp32 DEST: the pair's gate/up tiles from the strip's rows [G c, U c, G c+1, U c+1] (matmul_block
//      ct 4, in1 index 4 k: DEST 0..3), an even role's half column [G, U] (ct 2, in1 index 320 + 2 k: DEST 4, 5) — the strip maps of
//      tt/slab/bf4_layout.py; the row tile's score tile copied to DEST 6;
//      a = silu(G x) * (U x) * s on the SFPU: DEST 0, 2 (and 4) packed to cb_a (bf16), always a 3-tile slot.
// The roles run in the unit's order (moe_common.hpp unit_role, the reader's and the writer's order; the core's slot is runtime arg 0).
// score_comp (named compile-time arg, fp32 bits; 0 = off): the score tile is multiplied by it before use. LoFi feeds SrcB (x here, a in
// phase B) with the hidden bit and 6 mantissa bits, truncated toward zero: for log-uniform mantissas the products are low by
// 2^-8 / (2 ln 2) = 0.282% on average per truncated operand. Three such products meet in a contribution (G x through silu, U x, and the
// down projection), so the host sets score_comp = (1 - 0.00282)^-3 (tt/slab/moe_work.py SCORE_COMP); the systematic part of the LoFi
// error goes away, the random part stays (docs/tt/prefill-rp1-slab-moe.md §11).
// probe (moe_common.hpp): with kProbeNoMath no tilize, matmul or SFPU work runs (the packs still do), for timing only.
// The matmul maps in0 (x) to SrcB and in1 (the bf4 weights) to SrcA (compute_kernel_hw_startup<SrcOrder::Reverse>), so SrcA is
// reconfigured to bf16 around the tilize and the score copy, and back to bf4 for the matmuls.
// APIs (tt-metal pinned tree, tt_metal/hw/inc/api/compute/): compute_kernel_hw_startup, compute_kernel_hw_startup.h:59-60;
// matmul_block_init / matmul_block, matmul.h:208 / :258; tilize_init / tilize_block / tilize_uninit, tilize.h:51 / :163 / :235;
// copy_init / copy_tile, tile_move_copy.h:47 / :126; binop_with_scalar_tile_init / mul_unary_tile, eltwise_unary/binop_with_scalar.h:157 /
// :61; silu_tile_init / silu_tile,
// compute_kernel_api.h:209 / :194; mul_binary_tile_init / mul_binary_tile, eltwise_binary_sfpu.h:268 / :68;
// reconfig_data_format_srca(old, new), reconfig_data_format.h:205; pack_tile<out_of_order>, pack.h:86-87; tile_regs_*, reg_api.h:50-106;
// cb_wait_front / cb_pop_front / cb_reserve_back / cb_push_back, cb_api.h:44 / :76 / :92 / :130; get_tile_address (the list page on all
// three threads), cb_api.h:172; ckernel::zeroacc as moe_compute's compute (ttnn/cpp/ttnn/operations/experimental/ccl/moe_compute/
// device/kernels/compute.cpp:275).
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
constexpr uint32_t mt_max = get_named_compile_time_arg_val("mt_max");
constexpr uint32_t role_rot = get_named_compile_time_arg_val("role_rot");
constexpr uint32_t probe = get_named_compile_time_arg_val("probe");
constexpr uint32_t score_comp = get_named_compile_time_arg_val("score_comp");
constexpr bool kMath = (probe & kProbeNoMath) == 0;
constexpr uint32_t kXSlot = mt_max * kHt;
constexpr uint32_t kHalf = 8 * kBlockTiles;    // an even role's half-column blocks start after its 8 pair blocks: 320
constexpr uint32_t kScoreDst = 6;

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_a);
    MATH((ckernel::zeroacc()));
    const uint32_t rot = role_rot ? role_rotation(get_arg_val<uint32_t>(0)) : 0;

    cb_wait_front(cb_list, 1);
    volatile uint32_t* list = reinterpret_cast<volatile uint32_t*>(get_tile_address(cb_list, 0));
    const uint32_t n = list[0];
    for (uint32_t u = 0; u < n; u++) {
        volatile uint32_t* w = list + 1 + kUnitWords * u;
        const uint32_t mt = w[2], role_lo = w[3], role_hi = w[4];

        // 1. x, tilized once for all the unit's roles
        if constexpr (kMath) {
            reconfig_data_format_srca(cb_w, cb_stage);
            tilize_init(cb_stage, kXQuarterTiles, cb_x);
        }
        cb_reserve_back(cb_x, kXSlot);
        for (uint32_t rt = 0; rt < mt; rt++) {
            for (uint32_t q = 0; q < 4; q++) {
                cb_wait_front(cb_stage, kXQuarterTiles);
                if constexpr (kMath) {
                    tilize_block(cb_stage, kXQuarterTiles, cb_x, 0, rt * kHt + q * kXQuarterTiles);
                }
                cb_pop_front(cb_stage, kXQuarterTiles);
            }
        }
        if constexpr (kMath) {
            tilize_uninit(cb_stage, cb_x);
        }
        cb_push_back(cb_x, kXSlot);
        cb_wait_front(cb_x, kXSlot);
        cb_wait_front(cb_score, mt_max);
        if constexpr (kMath) {
            reconfig_data_format_srca(cb_stage, cb_w);
        }

        // 2. per role (in the unit's order) and row tile: gate/up, then s * silu(g) * u
        for (uint32_t i = 0; i < role_hi - role_lo; i++) {
            const uint32_t role = unit_role(role_lo, role_hi, i, rot);
            const bool even = (role & 1) == 0;
            cb_wait_front(cb_w, kW01StripTiles);
            for (uint32_t rt = 0; rt < mt; rt++) {
                if constexpr (kMath) {
                    matmul_block_init(cb_x, cb_w, 0, 4, 1, 1);
                }
                tile_regs_acquire();
                if constexpr (kMath) {
                    for (uint32_t k = 0; k < kHt; k++) {
                        matmul_block(cb_x, cb_w, rt * kHt + k, 4 * k, 0, 0, 4, 1, 1);
                    }
                    if (even) {
                        matmul_block_init(cb_x, cb_w, 0, 2, 1, 1);
                        for (uint32_t k = 0; k < kHt; k++) {
                            matmul_block(cb_x, cb_w, rt * kHt + k, kHalf + 2 * k, 4, 0, 2, 1, 1);
                        }
                    }
                    reconfig_data_format_srca(cb_w, cb_score);
                    copy_init(cb_score);
                    copy_tile(cb_score, rt, kScoreDst);
                    if constexpr (score_comp != 0) {
                        binop_with_scalar_tile_init();
                        mul_unary_tile(kScoreDst, score_comp);
                    }
                    silu_tile_init();
                    silu_tile(0);
                    silu_tile(2);
                    if (even) {
                        silu_tile(4);
                    }
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                    mul_binary_tile(2, 3, 2);
                    mul_binary_tile(0, kScoreDst, 0);
                    mul_binary_tile(2, kScoreDst, 2);
                    if (even) {
                        mul_binary_tile(4, 5, 4);
                        mul_binary_tile(4, kScoreDst, 4);
                    }
                }
                tile_regs_commit();
                cb_reserve_back(cb_a, 3);
                tile_regs_wait();
                pack_tile<true>(0, cb_a, 0);
                pack_tile<true>(2, cb_a, 1);
                if (even) {
                    pack_tile<true>(4, cb_a, 2);
                }
                tile_regs_release();
                cb_push_back(cb_a, 3);
                if constexpr (kMath) {
                    reconfig_data_format_srca(cb_score, cb_w);
                }
            }
            cb_pop_front(cb_w, kW01StripTiles);
        }
        cb_pop_front(cb_score, mt_max);
        cb_pop_front(cb_x, kXSlot);
    }
}
