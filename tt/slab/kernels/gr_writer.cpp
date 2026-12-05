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
// Layout 1 (named arg "layout"):
//   norm  the 1 / rms tile's column 0 gathered into the stage page and written as the compact page b * RT + rt of [1, 4, rows / 32, 32]
//         fp32 row-major (gate's input); n's tiles two a flush, as the compute packs them.
//   mid   (unit rt * 11 + t): low's tile t (t < 10); for t = 10 low's zero tiles 10 and 11 and the injection tile rt.
//   gate  (unit ct * RT + rt): the block tile (rt, ct).
//   write kBatch tiles a flush.
// Layout 2 (as layout 1 but the write):
//   write (unit rt * 4 + g): per hidden tile ct = g * 5 + j the 4 branches' tiles (b, rt, ct), one flush.
// Named compile-time args: mode, RT, probe (timing only; 0 in serving; bit 4: no NOC writes, the CB pages are popped as they come),
// layout.
// Common runtime args: the outputs' addresses (norm n, 1 / rms; mid low, injection; gate block;
// write the residual). Runtime args: 0 the unit count, then the units.
#include "api/dataflow/dataflow_api.h"
#include "gr_cbs.hpp"
#include "moe_write.hpp"

using namespace slab::gr;

constexpr uint32_t mode = get_named_compile_time_arg_val("mode");
constexpr uint32_t RT = get_named_compile_time_arg_val("RT");
constexpr bool kWrites = (get_named_compile_time_arg_val("probe") & 4) == 0;
constexpr uint32_t layout = get_named_compile_time_arg_val("layout");
using Wr = slab::Writes<false>;

FORCE_INLINE void write_tile(uint32_t cb, const InterleavedAddrGen<true>& dst, uint32_t index, uint32_t bytes) {
    cb_wait_front(cb, 1);
    if constexpr (kWrites) {
        Wr::write(get_read_ptr(cb), dst.get_noc_addr(index), bytes, noc_index);
        Wr::flushed();
    }
    cb_pop_front(cb, 1);
}

// n consecutive pages of cb to dst pages index .. index + n - 1, one flush
FORCE_INLINE void write_tiles(uint32_t cb, const InterleavedAddrGen<true>& dst, uint32_t index, uint32_t n, uint32_t bytes) {
    cb_wait_front(cb, n);
    if constexpr (kWrites) {
        const uint32_t src = get_read_ptr(cb);
        for (uint32_t j = 0; j < n; ++j) {
            Wr::write(src + j * bytes, dst.get_noc_addr(index + j), bytes, noc_index);
        }
        Wr::flushed();
    }
    cb_pop_front(cb, n);
}

void kernel_main() {
    const uint32_t units = get_arg_val<uint32_t>(0);
    Wr::begin();
    if constexpr (mode == kNorm && layout >= 1) {
        const InterleavedAddrGen<true> n{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kBf16Tile};
        const InterleavedAddrGen<true> inv{.bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = kInvPage};
        cb_reserve_back(cb_stage, 1);                                     // the writer's own: never pushed
        const uint32_t stage = get_write_ptr(cb_stage);
        for (uint32_t i = 0; i < units; ++i) {
            const uint32_t u = get_arg_val<uint32_t>(1 + i);
            const uint32_t b = u / RT, rt = u % RT;
            cb_wait_front(cb_out2, 1);
            if constexpr (kWrites) {
                volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_out2));
                volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
                for (uint32_t row = 0; row < 32; ++row) {
                    p[row] = s[col0_word(row)];
                }
                Wr::write(stage, inv.get_noc_addr(u), kInvPage, noc_index);
                Wr::flushed();
            }
            cb_pop_front(cb_out2, 1);
            for (uint32_t ct = 0; ct < kHL; ct += 2) {
                write_tiles(cb_out, n, rt * kFlat + b * kHL + ct, 2, kBf16Tile);
            }
        }
    } else if constexpr (mode == kNorm) {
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
            const uint32_t u = get_arg_val<uint32_t>(1 + i);
            const uint32_t rt = layout == 0 ? u : u / kMidT;
            const uint32_t t0 = layout == 0 ? 0 : u % kMidT, t1 = layout == 0 ? kInjT : u % kMidT;     // this unit's tiles t0..t1
            for (uint32_t t = t0; t <= t1 && t < kRankT; ++t) {
                write_tile(cb_out, low, rt * kPw + t, kBf16Tile);
            }
            if (t1 == kInjT) {
                for (uint32_t t = kRankT; t < kPw && kWrites; ++t) {
                    Wr::write(zero, low.get_noc_addr(rt * kPw + t), kBf16Tile, noc_index);
                }
                if constexpr (kWrites) {
                    Wr::flushed();
                }
                write_tile(cb_out2, inj, rt, kFp32Tile);
            }
        }
    } else if constexpr (mode == kGate) {
        const InterleavedAddrGen<true> blk{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kBf16Tile};
        for (uint32_t i = 0; i < units; ++i) {
            const uint32_t u = get_arg_val<uint32_t>(1 + i);
            if constexpr (layout == 0) {
                const uint32_t g = u / RT, rt = u % RT;
                for (uint32_t j = 0; j < kGroupT; ++j) {
                    write_tile(cb_out, blk, rt * kHL + g * kGroupT + j, kBf16Tile);
                }
            } else {
                write_tile(cb_out, blk, (u % RT) * kHL + u / RT, kBf16Tile);          // (rt, ct)
            }
        }
    } else {
        const InterleavedAddrGen<true> out{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kBf16Tile};
        for (uint32_t i = 0; i < units; ++i) {
            const uint32_t u = get_arg_val<uint32_t>(1 + i);
            if constexpr (layout == 2) {
                const uint32_t rt = u / kGroups, g = u % kGroups;
                for (uint32_t j = 0; j < kGroupT; ++j) {
                    const uint32_t ct = g * kGroupT + j;
                    cb_wait_front(cb_out, kB);
                    if constexpr (kWrites) {
                        const uint32_t src = get_read_ptr(cb_out);
                        for (uint32_t b = 0; b < kB; ++b) {
                            Wr::write(src + b * kBf16Tile, out.get_noc_addr((b * RT + rt) * kHL + ct), kBf16Tile, noc_index);
                        }
                        Wr::flushed();
                    }
                    cb_pop_front(cb_out, kB);
                }
            } else if constexpr (layout == 0) {
                for (uint32_t ct = 0; ct < kHL; ++ct) {
                    write_tile(cb_out, out, u * kHL + ct, kBf16Tile);
                }
            } else {
                for (uint32_t ct = 0; ct < kHL; ct += kBatch) {
                    write_tiles(cb_out, out, u * kHL + ct, kBatch, kBf16Tile);
                }
            }
        }
    }
    Wr::end();
}
