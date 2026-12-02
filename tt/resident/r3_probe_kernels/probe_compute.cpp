// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 R3 probe (tt/resident/r3_probe.py), compute. The compute config is HiFi4, fp32 DEST, full sync (the engine streamers').
//   (a) per column c, per row r: sum over k of matmul_tiles(h tile (r, k) [1 x 32 bf16], W tile (k, c) [32 x 32 bf16]) at the kernel's
//       fidelity (matmul.h:107-123: MATH_FIDELITY; in0 -> SrcB, in1 -> SrcA; the 1 x 32 in0's face rows from its CB,
//       llk_unpack_AB_matmul_api.h:88-96), packed as a 32 x 32 fp32 tile (row 0 holds the 32 logits)
//   (b) per weight copy (bf16, bf8, bf4), column, row: custom_mm_block (LoFi only, custom_mm.h:38) with ct 1, kt Kt, DefaultSplitAcc as
//       the engine's matmul, packed as a 1 x 32 bf16 tile (pack_block_contiguous, as the engine)
// Compile-time args: 0 R, 1 Kt, 2 Nt.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/experimental/custom_mm.h"
#include "api/compute/experimental/pack_block.h"

namespace {
constexpr uint32_t R = get_compile_time_arg_val(0), Kt = get_compile_time_arg_val(1), Nt = get_compile_time_arg_val(2);
constexpr uint32_t cb_x = 0, cb_w16 = 1, cb_w8 = 2, cb_w4 = 3, cb_out_a = 16, cb_out_b = 17;
constexpr auto L = CustomMmDestLayout::DefaultSplitAcc;

template <uint32_t cbw>
void custom_mm_test() {
    reconfig_full_operand<SrcOrder::Reverse>(cb_x, cbw);
    custom_mm_block_init_short<false, L>(cb_x, cbw, cb_out_b);
    pack_reconfig_data_format<true>(cb_out_b);
    pack_block_contiguous_init(cb_out_b);
    for (uint32_t c = 0; c < Nt; c++) {
        cb_wait_front(cbw, Kt);
        for (uint32_t r = 0; r < R; r++) {
            cb_reserve_back(cb_out_b, 1);
            tile_regs_acquire();
            custom_mm_block<L, true>(cb_x, cbw, r * Kt, 0, 0, Kt, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_block_contiguous(0, cb_out_b, 1);
            tile_regs_release();
            cb_push_back(cb_out_b, 1);
        }
        cb_pop_front(cbw, Kt);
    }
    custom_mm_block_uninit<L>(cb_out_b);
}
}  // namespace

void kernel_main() {
    custom_mm_block_init<false, L>(cb_x, cb_w16, cb_out_b);  // (the full init, as the engine's streamer compute starts)
    custom_mm_block_uninit<L>(cb_out_b);
    cb_wait_front(cb_x, R * Kt);
    // (a)
    reconfig_full_operand<SrcOrder::Reverse>(cb_x, cb_w16);
    matmul_init(cb_x, cb_w16);
    pack_reconfig_data_format<true>(cb_out_a);
    pack_init(cb_out_a);
    for (uint32_t c = 0; c < Nt; c++) {
        cb_wait_front(cb_w16, Kt);
        for (uint32_t r = 0; r < R; r++) {
            cb_reserve_back(cb_out_a, 1);
            tile_regs_acquire();
            for (uint32_t k = 0; k < Kt; k++) {
                matmul_tiles(cb_x, cb_w16, r * Kt + k, k, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out_a);
            tile_regs_release();
            cb_push_back(cb_out_a, 1);
        }
        cb_pop_front(cb_w16, Kt);
    }
    // (b)
    custom_mm_test<cb_w16>();
    custom_mm_test<cb_w8>();
    custom_mm_test<cb_w4>();
}
