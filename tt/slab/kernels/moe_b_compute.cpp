// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP1 slab MoE, phase B (down), compute. Per unit, role and row tile: y = a D^T for the role's 10 output tiles, from the
// a tiles (in0 = SrcB, index rt * 20 + K) and the role's down strip (in1 = SrcA; tt/slab/bf4_layout.py: stored K position q holds
// intermediate tile rot[q]; outputs 0-3 at block q / 10, row q % 10; outputs 4-7 at block 2 + q / 10; outputs 8, 9 in the half block 4
// at 160 + 2 q). fp32 DEST holds 8 tiles, so two passes of 5 outputs:
//   pass 0: outputs 0-3 (ct 4) and 4 (ct 1, column 0 of blocks 2/3) -> DEST 0..4;
//   pass 1: outputs 5-7 (ct 3, columns 1-3 of blocks 2/3) and 8, 9 (ct 2, block 4) -> DEST 0..4;
// each pass untilized by the packer into its half of a row-major [32, 320] bf16 block (pack_untilize_dest<5, 10>, block 0 / 1), the
// 10-tile slot the writer scatters by row. pack_untilize is initialised once for the kernel (moe_compute keeps it hoisted for the same
// reason: re-initialising it per block races on Blackhole, ttnn/cpp/ttnn/operations/experimental/ccl/moe_compute/device/kernels/
// compute.cpp:373-380). The roles run in the unit's order (moe_common.hpp unit_role; the core's slot is runtime arg 0). probe: with
// kProbeNoMath no matmul runs (the packs still do), timing only.
// APIs (tt-metal pinned tree, tt_metal/hw/inc/api/compute/): compute_kernel_hw_startup, compute_kernel_hw_startup.h:59-60;
// matmul_block_init / matmul_block, matmul.h:208 / :258; pack_untilize_dest_init / pack_untilize_dest / pack_untilize_uninit,
// pack_untilize.h:140 / :338 / :374; tile_regs_*, reg_api.h; cb_*, cb_api.h; get_tile_address, cb_api.h:172; ckernel::zeroacc as
// moe_compute's compute.cpp:275.
#include <stdint.h>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack_untilize.h"
#include "moe_common.hpp"

using namespace slab;

constexpr uint32_t cb_list = 0, cb_ain = 1, cb_w2 = 2, cb_out = 16;
constexpr uint32_t mt_max = get_named_compile_time_arg_val("mt_max");
constexpr uint32_t role_rot = get_named_compile_time_arg_val("role_rot");
constexpr uint32_t probe = get_named_compile_time_arg_val("probe");
constexpr bool kMath = (probe & kProbeNoMath) == 0;
constexpr uint32_t kASlot = mt_max * kNt;
constexpr uint32_t kHalfBlock = 4 * kBlockTiles;    // block 4 (outputs 8, 9): 160

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_ain, cb_w2, cb_out);
    MATH((ckernel::zeroacc()));
    pack_untilize_dest_init<5, kW2RoleTiles>(cb_out);
    const uint32_t rot = role_rot ? role_rotation(get_arg_val<uint32_t>(0)) : 0;

    cb_wait_front(cb_list, 1);
    volatile uint32_t* list = reinterpret_cast<volatile uint32_t*>(get_tile_address(cb_list, 0));
    const uint32_t n = list[0];
    uint32_t krot[kNt];
    for (uint32_t u = 0; u < n; u++) {
        volatile uint32_t* w = list + 1 + kUnitWords * u;
        const uint32_t mt = w[2], role_lo = w[3], role_hi = w[4];
        cb_wait_front(cb_ain, kASlot);
        for (uint32_t i = 0; i < role_hi - role_lo; i++) {
            const uint32_t role = unit_role(role_lo, role_hi, i, rot);
            w2_rot(role, krot);
            cb_wait_front(cb_w2, kW2StripTiles);
            for (uint32_t rt = 0; rt < mt; rt++) {
                const uint32_t a0 = rt * kNt;
                cb_reserve_back(cb_out, kW2RoleTiles);

                if constexpr (kMath) {
                    matmul_block_init(cb_ain, cb_w2, 0, 4, 1, 1);
                }
                tile_regs_acquire();
                if constexpr (kMath) {
                    for (uint32_t q = 0; q < kNt; q++) {
                        matmul_block(cb_ain, cb_w2, a0 + krot[q], (q / 10) * kBlockTiles + 4 * (q % 10), 0, 0, 4, 1, 1);
                    }
                    matmul_block_init(cb_ain, cb_w2, 0, 1, 1, 1);
                    for (uint32_t q = 0; q < kNt; q++) {
                        matmul_block(cb_ain, cb_w2, a0 + krot[q], (2 + q / 10) * kBlockTiles + 4 * (q % 10), 4, 0, 1, 1, 1);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_untilize_dest<5, kW2RoleTiles>(cb_out, 1, 0);
                tile_regs_release();

                if constexpr (kMath) {
                    matmul_block_init(cb_ain, cb_w2, 0, 3, 1, 1);
                }
                tile_regs_acquire();
                if constexpr (kMath) {
                    for (uint32_t q = 0; q < kNt; q++) {
                        matmul_block(cb_ain, cb_w2, a0 + krot[q], (2 + q / 10) * kBlockTiles + 4 * (q % 10) + 1, 0, 0, 3, 1, 1);
                    }
                    matmul_block_init(cb_ain, cb_w2, 0, 2, 1, 1);
                    for (uint32_t q = 0; q < kNt; q++) {
                        matmul_block(cb_ain, cb_w2, a0 + krot[q], kHalfBlock + 2 * q, 3, 0, 2, 1, 1);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_untilize_dest<5, kW2RoleTiles>(cb_out, 1, 1);
                tile_regs_release();

                cb_push_back(cb_out, kW2RoleTiles);
            }
            cb_pop_front(cb_w2, kW2StripTiles);
        }
        cb_pop_front(cb_ain, kASlot);
    }
    pack_untilize_uninit(cb_out);
}
