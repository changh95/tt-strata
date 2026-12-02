// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 R3 probe 2 (tt/resident/r3_probe2.py), compute: out[r, c] = h_r (1 x 32 bf16 tiles) . W[:, c] (bf8 tiles) for R rows and N
// column tiles over K tiles, every product from L1, in the variant `mode` (the kernel's fidelity is the program's compute config):
//   0 custom_mm_block (LoFi only), ct columns per call, kt = K (the engine's form with ct = 1): fp32 1 x 32 tiles (pack_block_contiguous)
//   1 matmul_tiles, one weight tile per call (matmul.h:166): fp32 32 x 32 tiles (row 0 holds the output)
//   2 matmul_block, ct weight tiles per call sharing the in0 tile (matmul.h:208-277), rt 1: fp32 32 x 32 tiles
//   3 matmul_tiles as 1, packed by pack_tile (pack_init) into a bf16 1 x 32 tile (cb 20): the engine's kProjHiFi pack
//   4 matmul_tiles as 1, packed by pack_block_contiguous (pack_init, pack_block_contiguous_init) into the bf16 1 x 32 tile
// The PACK thread stamps the wall clock after the first output's pack and after the last (cb_ts, 2 words), each after tensix_sync
// (tt_llk_blackhole/common/inc/ckernel.h:224-227: blocks until the thread's issued Tensix instructions are done, so the stamp is the
// packer's real progress, not the RISC-V's issue time): the loop's ticks per product tile are (t1 - t0) / ((R N / ct - 1) ct K).
// The writer only copies each output's 32 values to L1 (no DRAM write in the timed loop).
// Compile-time args: 0 R, 1 K, 2 N, 3 mode, 4 ct, 5 weight tile bytes (reader).
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/experimental/custom_mm.h"
#include "api/compute/experimental/pack_block.h"

namespace {
constexpr uint32_t R = get_compile_time_arg_val(0), K = get_compile_time_arg_val(1), N = get_compile_time_arg_val(2);
constexpr uint32_t mode = get_compile_time_arg_val(3), ct = get_compile_time_arg_val(4);
constexpr uint32_t cb_x = 0, cb_w = 1, cb_out_t = 16, cb_out_f = 17, cb_ts = 18, cb_out_b = 20;
constexpr auto L = CustomMmDestLayout::DefaultSplitAcc;
constexpr uint32_t G = N / ct;  // column groups per row
static_assert(N % ct == 0 && ct <= 8, "ct columns per call, within DEST");

uint32_t t0 = 0;
FORCE_INLINE void stamp(uint32_t i) {
    PACK(({
        ckernel::tensix_sync();
        const uint32_t now = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
        if (i == 0) {
            t0 = now;
        } else {
            volatile tt_l1_ptr uint32_t* p =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_ts).fifo_wr_ptr << cb_addr_shift);
            p[0] = t0;
            p[1] = now;
        }
    }));
}
}  // namespace

void kernel_main() {
    custom_mm_block_init<false, L>(cb_x, cb_w, cb_out_t);  // (the full init, as the engine's streamer compute starts)
    if constexpr (mode != 0) {
        custom_mm_block_uninit<L>(cb_out_t);
    }
    cb_wait_front(cb_x, R * K);
    cb_wait_front(cb_w, N * K);
    cb_reserve_back(cb_ts, 1);
    if constexpr (mode == 0) {
        reconfig_full_operand<SrcOrder::Reverse>(cb_x, cb_w);
        custom_mm_block_init_short<false, L>(cb_x, cb_w, cb_out_t, ct);
        pack_reconfig_data_format<true>(cb_out_t);
        pack_block_contiguous_init(cb_out_t);
    } else {
        reconfig_full_operand<SrcOrder::Reverse>(cb_x, cb_w);
        if constexpr (mode == 2) {
            matmul_block_init(cb_x, cb_w, 0, ct, 1, K);
        } else {
            matmul_init(cb_x, cb_w);
        }
        constexpr uint32_t ocb = mode >= 3 ? cb_out_b : cb_out_f;
        pack_reconfig_data_format<true>(ocb);
        pack_init(ocb);
        if constexpr (mode == 4) {
            pack_block_contiguous_init(ocb);
        }
    }
    for (uint32_t r = 0; r < R; r++) {
        for (uint32_t g = 0; g < G; g++) {
            const uint32_t out = mode == 0 ? cb_out_t : (mode >= 3 ? cb_out_b : cb_out_f);
            cb_reserve_back(out, ct);
            tile_regs_acquire();
            if constexpr (mode == 0) {
                custom_mm_block<L, true>(cb_x, cb_w, r * K, g * K * ct, 0, K, ct);
            } else if constexpr (mode == 1 || mode >= 3) {
                for (uint32_t k = 0; k < K; k++) {
                    matmul_tiles(cb_x, cb_w, r * K + k, g * K + k, 0);
                }
            } else {
                for (uint32_t k = 0; k < K; k++) {
                    matmul_block(cb_x, cb_w, r * K + k, g * K * ct + k * ct, 0, 0, ct, 1, K);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (mode == 0) {
                pack_block_contiguous(0, cb_out_t, ct);
            } else if constexpr (mode == 3) {
                pack_tile(0, cb_out_b);
            } else if constexpr (mode == 4) {
                pack_block_contiguous(0, cb_out_b, 1);
            } else {
                for (uint32_t j = 0; j < ct; j++) {
                    pack_tile(j, cb_out_f);
                }
            }
            tile_regs_release();
            cb_push_back(out, ct);
            if (r == 0 && g == 0) {
                stamp(0);
            }
        }
    }
    stamp(1);
    cb_push_back(cb_ts, 1);
    if constexpr (mode == 0) {
        custom_mm_block_uninit<L>(cb_out_t);
    }
}
