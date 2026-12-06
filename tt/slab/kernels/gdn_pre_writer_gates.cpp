// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// tt-strata P1 RP2b (docs/tt/prefill-rp2b-gdn.md §3): the slab's group B writer, derived from the demo's
// ttnn/fused/gdn_pre_rows/kernels/writer_gates.cpp (pinned tree d98dbd5621d, Apache-2.0), for the flat path's token-major gates.
//   * A z unit (kind 1..12, value head kind - 1) writes cb_sig's four bf16 tiles to `sig` [1, 1, T, 1536] token-major, page
//     c * 48 + 4 hv + d (the same page map as `v`); sig takes no row mask, as in the chain.
//   * The a/b unit (kind 0) writes the fp32 beta and g tiles as they are (tokens down the rows, heads across the columns) to
//     page c of `beta` / `g` [1, 1, T, 12] fp32: the rows state's token-major gates the chunk kernel's flat path reads (demo
//     ttnn/gdn.py:2746-2810; chunk_gated_delta_rule.hpp: g, beta [B, T, HV]). A padded slab's masked rows were multiplied by
//     the mask in the compute kernel, as the chain does.
//
// Compile-time args: TensorAccessorArgs of beta, g, sig.  Runtime args: 0 beta, 1 g, 2 sig addresses, 3 units, then
// (tile row, kind) pairs.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_beta = 23, cb_g = 24, cb_sig = 25;
constexpr uint32_t head_tiles = 4, value_tiles = 48;
constexpr uint32_t bf16_tile_bytes = 2048;
}  // namespace

void kernel_main() {
    constexpr auto beta_args = TensorAccessorArgs<0>();
    constexpr auto g_args = TensorAccessorArgs<beta_args.next_compile_time_args_offset()>();
    constexpr auto sig_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

    const uint32_t beta_addr = get_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_arg_val<uint32_t>(1);
    const uint32_t sig_addr = get_arg_val<uint32_t>(2);
    const uint32_t units = get_arg_val<uint32_t>(3);
    uint32_t arg = 4;

    const auto beta = TensorAccessor(beta_args, beta_addr);
    const auto g = TensorAccessor(g_args, g_addr);
    const auto sig = TensorAccessor(sig_args, sig_addr);
    const Noc noc;

    for (uint32_t unit = 0; unit < units; ++unit) {
        const uint32_t chunk = get_arg_val<uint32_t>(arg++);
        const uint32_t kind = get_arg_val<uint32_t>(arg++);
        if (kind == 0) {
            CircularBuffer(cb_beta).wait_front(1);
            CircularBuffer(cb_g).wait_front(1);
            noc.async_write(CircularBuffer(cb_beta), beta, beta.get_aligned_page_size(), {.offset_bytes = 0}, {.page_id = chunk});
            noc.async_write(CircularBuffer(cb_g), g, g.get_aligned_page_size(), {.offset_bytes = 0}, {.page_id = chunk});
            noc.async_write_barrier();
            CircularBuffer(cb_beta).pop_front(1);
            CircularBuffer(cb_g).pop_front(1);
        } else {
            const uint32_t head = kind - 1;
            CircularBuffer(cb_sig).wait_front(head_tiles);
            for (uint32_t d = 0; d < head_tiles; ++d) {
                noc.async_write(
                    CircularBuffer(cb_sig),
                    sig,
                    sig.get_aligned_page_size(),
                    {.offset_bytes = d * bf16_tile_bytes},
                    {.page_id = chunk * value_tiles + head * head_tiles + d});
            }
            noc.async_write_barrier();
            CircularBuffer(cb_sig).pop_front(head_tiles);
        }
    }
}
