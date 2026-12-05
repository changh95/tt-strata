// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 slab MoE on the column-split layout (docs/tt/prefill-rp1-slab-moe.md §20; tt/slab/moe_cs.py), phase B' (down), compute.
// Per unit, role and row tile: y = a D[:, I_c]^T for the role's 10 output tiles, K = the chip's 5 intermediate tiles, from the a tiles
// (in0 = SrcB, index rt * 5 + j) and the role's W2 piece (in1 = SrcA, tile (j, t) at 10 j + t). fp32 DEST holds 8 tiles, so two passes of
// 5 outputs (ct 5 at 10 j, then at 10 j + 5), K in order j = 0..4, each untilized by the packer into its half of a row-major [32, 320] bf16
// block (pack_untilize_dest<5, 10>, block 0 / 1), the 10-tile slot the writer writes. pack_untilize is initialised once for the kernel, as
// moe_b_compute.cpp does (re-initialising it per block races on Blackhole, ttnn/cpp/ttnn/operations/experimental/ccl/moe_compute/device/
// kernels/compute.cpp:373-380). The pieces come in the unit's role order (the reader's and the writer's: moe_common.hpp unit_role). probe: with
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
constexpr uint32_t probe = get_named_compile_time_arg_val("probe");
constexpr bool kMath = (probe & kProbeNoMath) == 0;
constexpr uint32_t kASlot = mt_max * kCsCols;

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_ain, cb_w2, cb_out);
    MATH((ckernel::zeroacc()));
    pack_untilize_dest_init<5, kW2RoleTiles>(cb_out);

    cb_wait_front(cb_list, 1);
    volatile uint32_t* list = reinterpret_cast<volatile uint32_t*>(get_tile_address(cb_list, 0));
    const uint32_t n = list[0];
    for (uint32_t u = 0; u < n; u++) {
        volatile uint32_t* w = list + 1 + kUnitWords * u;
        const uint32_t mt = w[2], role_lo = w[3], role_hi = w[4];
        cb_wait_front(cb_ain, kASlot);
        for (uint32_t i = 0; i < role_hi - role_lo; i++) {
            cb_wait_front(cb_w2, kCsW2PieceTiles);
            for (uint32_t rt = 0; rt < mt; rt++) {
                cb_reserve_back(cb_out, kW2RoleTiles);
                for (uint32_t half = 0; half < 2; half++) {
                    if constexpr (kMath) {
                        matmul_block_init(cb_ain, cb_w2, 0, 5, 1, 1);
                    }
                    tile_regs_acquire();
                    if constexpr (kMath) {
                        for (uint32_t j = 0; j < kCsCols; j++) {
                            matmul_block(cb_ain, cb_w2, rt * kCsCols + j, kW2RoleTiles * j + 5 * half, 0, 0, 5, 1, 1);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_untilize_dest<5, kW2RoleTiles>(cb_out, 1, half);
                    tile_regs_release();
                }
                cb_push_back(cb_out, kW2RoleTiles);
            }
            cb_pop_front(cb_w2, kCsW2PieceTiles);
        }
        cb_pop_front(cb_ain, kASlot);
    }
    pack_untilize_uninit(cb_out);
}
