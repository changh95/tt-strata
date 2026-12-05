// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP2a slab gated residual, writer (docs/tt/prefill-rp2-gr.md §4): the compute's output tiles to DRAM interleaved tensors,
// and for `mid` a zero tile made with local stores (no NOC). It writes only, on its own NOC (moe_write.hpp Writes<false>:
// noc_async_write, noc_async_writes_flushed, noc_async_write_barrier); it issues no NOC reads.
//   norm  (unit b * RT + rt): the 1 / rms tile to [1, 4, rows, 32] fp32 at (b, rt) (gate's input); then 20 tiles of n to the flat
//         [1, 1, rows, 2560] BF16 rows at (rt, b * 20 + ct).
//   mid   (unit rt): low [1, 1, rows, 384] BF16 tiles 0..9 from the compute, tiles 10 and 11 zero (the up projection's rows 320..383
//         are zero; the injection columns never reach silu); the injection tile to [1, 1, rows, 32] fp32 at rt (columns 0..3 the
//         branches' coefficients: the state the write takes).
//   gate  (unit g * RT + rt): the block tiles (rt, g * 5 + j), j = 0..4, of [1, 1, rows, 640] BF16.
//   write (unit b * RT + rt): 20 tiles (b, rt, ct) of the written residual [1, 4, rows, 640] BF16.
// Named compile-time args: mode, RT, probe (timing only; 0 in serving; bit 4: no NOC writes, the CB pages are popped as they come).
// Common runtime args: the outputs' addresses (norm n, 1 / rms; mid low, injection; gate block;
// write the residual). Runtime args: 0 the unit count, then the units.
#include "api/dataflow/dataflow_api.h"
#include "gr_cbs.hpp"
#include "moe_write.hpp"

using namespace slab::gr;

constexpr uint32_t mode = get_named_compile_time_arg_val("mode");
constexpr uint32_t RT = get_named_compile_time_arg_val("RT");
constexpr bool kWrites = (get_named_compile_time_arg_val("probe") & 4) == 0;
using Wr = slab::Writes<false>;

FORCE_INLINE void write_tile(uint32_t cb, const InterleavedAddrGen<true>& dst, uint32_t index, uint32_t bytes) {
    cb_wait_front(cb, 1);
    if constexpr (kWrites) {
        Wr::write(get_read_ptr(cb), dst.get_noc_addr(index), bytes, noc_index);
        Wr::flushed();
    }
    cb_pop_front(cb, 1);
}

void kernel_main() {
    const uint32_t units = get_arg_val<uint32_t>(0);
    Wr::begin();
    if constexpr (mode == kNorm) {
        const InterleavedAddrGen<true> n{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kBf16Tile};
        const InterleavedAddrGen<true> inv{.bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = kFp32Tile};
        for (uint32_t i = 0; i < units; ++i) {
            const uint32_t u = get_arg_val<uint32_t>(1 + i);
            const uint32_t b = u / RT, rt = u % RT;
            write_tile(cb_out2, inv, u, kFp32Tile);
            for (uint32_t ct = 0; ct < kHL; ++ct) {
                write_tile(cb_out, n, rt * kFlat + b * kHL + ct, kBf16Tile);
            }
        }
    } else if constexpr (mode == kMid) {
        const InterleavedAddrGen<true> low{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kBf16Tile};
        const InterleavedAddrGen<true> inj{.bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = kFp32Tile};
        cb_reserve_back(cb_zero, 1);                                      // the writer's own: never pushed
        const uint32_t zero = get_write_ptr(cb_zero);
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero);
        for (uint32_t i = 0; i < kBf16Tile / 4; ++i) {
            z[i] = 0;
        }
        for (uint32_t i = 0; i < units; ++i) {
            const uint32_t rt = get_arg_val<uint32_t>(1 + i);
            for (uint32_t t = 0; t < kRankT; ++t) {
                write_tile(cb_out, low, rt * kPw + t, kBf16Tile);
            }
            for (uint32_t t = kRankT; t < kPw && kWrites; ++t) {
                Wr::write(zero, low.get_noc_addr(rt * kPw + t), kBf16Tile, noc_index);
            }
            if constexpr (kWrites) {
                Wr::flushed();
            }
            write_tile(cb_out2, inj, rt, kFp32Tile);
        }
    } else if constexpr (mode == kGate) {
        const InterleavedAddrGen<true> blk{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kBf16Tile};
        for (uint32_t i = 0; i < units; ++i) {
            const uint32_t u = get_arg_val<uint32_t>(1 + i);
            const uint32_t g = u / RT, rt = u % RT;
            for (uint32_t j = 0; j < kGroupT; ++j) {
                write_tile(cb_out, blk, rt * kHL + g * kGroupT + j, kBf16Tile);
            }
        }
    } else {
        const InterleavedAddrGen<true> out{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kBf16Tile};
        for (uint32_t i = 0; i < units; ++i) {
            const uint32_t u = get_arg_val<uint32_t>(1 + i);
            for (uint32_t ct = 0; ct < kHL; ++ct) {
                write_tile(cb_out, out, u * kHL + ct, kBf16Tile);
            }
        }
    }
    Wr::end();
}
