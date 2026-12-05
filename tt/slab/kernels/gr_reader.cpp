// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP2a slab gated residual, reader (docs/tt/prefill-rp2-gr.md §4): per work unit the tiles its compute takes, in the
// compute's order, from DRAM interleaved tensors (InterleavedAddrGen, tt_metal/hw/inc/internal/dataflow/dataflow_api_addrgen.h:281-303;
// noc_async_read, noc_async_read_barrier (which also invalidates this core's L1 cache, api/dataflow/dataflow_api.h:1921-1932),
// cb_reserve_back / cb_push_back / get_write_ptr). It reads only, on its own NOC; it writes nothing to the NOC. One barrier a batch.
//   norm  (unit b * RT + rt): the gamma rows [1, 4, 32, 640] fp32, the 20 tiles of branch b, when b changes (the compute keeps them
//         until then); the 4 chips' RMS statistics [1, 4, rows, 128] fp32 (tiles (b, rt, 0..3)); the residual's 20 tiles (b, rt, ct)
//         in pairs.
//   mid   (unit rt): the gathered partial [4, 1, rows, 384] fp32: for t in 0..10 the 4 chips' tile t (chip order 0..3). Tile 11 (zero
//         columns) is never read.
//   gate  (unit g * RT + rt): when g changes the gamma tiles (b, g * 5 + j) for b in 0..3, j in 0..4 (the compute keeps them until
//         then); the 4 1 / rms tiles (b, rt) of norm's [1, 4, rows, 32] fp32; then per j for b in 0..3 the up tile (rt, b * 20 + ct)
//         of the flat [rows, 2560] row and the residual tile (b, rt, ct), ct = g * 5 + j.
//   write (unit b * RT + rt): mid's injection tile rt of [1, 1, rows, 32] fp32 (column b the branch's coefficient), with column b
//         copied into column 0 in L1 (the compute broadcasts column 0); then per ct the residual tile (b, rt, ct) and the block tile
//         (rt, ct).
// Layout 1 (named arg "layout"; norm as layout 0):
//   mid   (unit rt * 11 + t): the 4 chips' tile t of row tile rt, one batch.
//   gate  (unit ct * RT + rt): when ct changes the 4 gamma tiles (b, ct); then in one batch the 4 branches' compact 1 / rms pages
//         (b * RT + rt, 128 bytes each, into the stage page), the 4 up tiles (rt, b * 20 + ct) and the 4 residual tiles (b, rt, ct);
//         each 1 / rms page is then copied into column 0 of its own CB tile (the compute broadcasts column 0; the other columns are
//         never read).
//   write (unit b * RT + rt): the injection as in layout 0, then the residual and block tiles kBatch at a time, one barrier each.
// Layout 2 (as layout 1 but the write):
//   write (unit rt * 4 + g): when rt changes the injection tile rt, staged once, column b copied into column 0 of the branch's own CB
//         tile for b = 0..3; then per hidden tile ct = g * 5 + j the 4 branches' residual tiles (b, rt, ct) and the block tile (rt, ct),
//         one barrier: the block tile is read once for the 4 branches.
// Named compile-time args: mode, RT (row tiles), probe (timing only; 0 in serving; bit 1: no NOC reads, the CB pages are reserved and
// pushed as they are), layout, summed (mid, layouts 1 and 2: the partials' sum [1, 1, rows, 384], one tile a unit; gr.py PARTIALS).
// Common runtime args: the input tensors' addresses (per mode: norm r, stats, gamma;
// mid partial; gate up, r, 1 / rms, gamma; write r, block, injection). Runtime args: 0 the unit count, then the units.
#include "api/dataflow/dataflow_api.h"
#include "gr_cbs.hpp"

using namespace slab::gr;

constexpr uint32_t mode = get_named_compile_time_arg_val("mode");
constexpr uint32_t RT = get_named_compile_time_arg_val("RT");
constexpr bool kReads = (get_named_compile_time_arg_val("probe") & 1) == 0;
constexpr uint32_t layout = get_named_compile_time_arg_val("layout");
constexpr bool kSummed = get_named_compile_time_arg_val("summed") == 1;     // mid: the chips' partials already summed (PARTIALS)

FORCE_INLINE void read_tiles(uint32_t cb, const InterleavedAddrGen<true>& src, uint32_t first, uint32_t count, uint32_t step,
                             uint32_t tile_bytes) {
    cb_reserve_back(cb, count);
    if constexpr (kReads) {
        uint32_t dst = get_write_ptr(cb);
        for (uint32_t i = 0; i < count; ++i) {
            noc_async_read(src.get_noc_addr(first + i * step), dst, tile_bytes);
            dst += tile_bytes;
        }
        noc_async_read_barrier();
    }
    cb_push_back(cb, count);
}

// the injection tile with column b moved into column 0: an fp32 tile is 4 faces of 16 x 16 row-major words; columns 0..15 of rows 0..15
// are face 0, of rows 16..31 face 2, so column b < 16 and column 0 share a face row
FORCE_INLINE void read_injection(const InterleavedAddrGen<true>& src, uint32_t rt, uint32_t b) {
    cb_reserve_back(cb_c, 1);
    const uint32_t dst = get_write_ptr(cb_c);
    if constexpr (kReads) {
        noc_async_read(src.get_noc_addr(rt), dst, kFp32Tile);
        noc_async_read_barrier();
    }
    if (b != 0) {
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
        for (uint32_t face = 0; face < 4; face += 2) {
            for (uint32_t row = 0; row < 16; ++row) {
                w[face * 256 + row * 16] = w[face * 256 + row * 16 + b];
            }
        }
    }
    cb_push_back(cb_c, 1);
}

void kernel_main() {
    const uint32_t units = get_arg_val<uint32_t>(0);
    if constexpr (mode == kNorm) {
        const InterleavedAddrGen<true> r{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kBf16Tile};
        const InterleavedAddrGen<true> stats{.bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = kFp32Tile};
        const InterleavedAddrGen<true> gamma{.bank_base_address = get_common_arg_val<uint32_t>(2), .page_size = kFp32Tile};
        uint32_t last_b = kB;
        for (uint32_t i = 0; i < units; ++i) {
            const uint32_t u = get_arg_val<uint32_t>(1 + i);
            const uint32_t b = u / RT;
            if (b != last_b) {
                read_tiles(cb_c, gamma, b * kHL, kHL, 1, kFp32Tile);
                last_b = b;
            }
            read_tiles(cb_b, stats, u * 4, 4, 1, kFp32Tile);
            for (uint32_t ct = 0; ct < kHL; ct += 2) {
                read_tiles(cb_a, r, u * kHL + ct, 2, 1, kBf16Tile);
            }
        }
    } else if constexpr (mode == kMid) {
        const InterleavedAddrGen<true> partial{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kFp32Tile};
        for (uint32_t i = 0; i < units; ++i) {
            const uint32_t u = get_arg_val<uint32_t>(1 + i);
            if constexpr (layout == 0) {
                for (uint32_t t = 0; t <= kInjT; ++t) {
                    read_tiles(cb_a, partial, u * kPw + t, 4, RT * kPw, kFp32Tile);     // chip c's tile: (c * RT + rt) * 12 + t
                }
            } else if constexpr (kSummed) {
                read_tiles(cb_a, partial, (u / kMidT) * kPw + u % kMidT, 1, 1, kFp32Tile);   // the sum [1, 1, rows, 384]: tile (rt, t)
            } else {
                read_tiles(cb_a, partial, (u / kMidT) * kPw + u % kMidT, 4, RT * kPw, kFp32Tile);
            }
        }
    } else if constexpr (mode == kGate && layout >= 1) {
        const InterleavedAddrGen<true> up{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kBf16Tile};
        const InterleavedAddrGen<true> r{.bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = kBf16Tile};
        const InterleavedAddrGen<true> inv{.bank_base_address = get_common_arg_val<uint32_t>(2), .page_size = kInvPage};
        const InterleavedAddrGen<true> gamma{.bank_base_address = get_common_arg_val<uint32_t>(3), .page_size = kFp32Tile};
        cb_reserve_back(cb_stage, 1);                                                   // the reader's own: never pushed
        const uint32_t stage = get_write_ptr(cb_stage);
        uint32_t last_ct = kHL;
        for (uint32_t i = 0; i < units; ++i) {
            const uint32_t u = get_arg_val<uint32_t>(1 + i);
            const uint32_t ct = u / RT, rt = u % RT;
            if (ct != last_ct) {
                read_tiles(cb_c, gamma, ct, kB, kHL, kFp32Tile);                        // (b, ct) at b * 20 + ct
                last_ct = ct;
            }
            cb_reserve_back(cb_d, kB);
            cb_reserve_back(cb_a, kB);
            cb_reserve_back(cb_b, kB);
            const uint32_t d = get_write_ptr(cb_d), a = get_write_ptr(cb_a), bb = get_write_ptr(cb_b);
            if constexpr (kReads) {
                for (uint32_t b = 0; b < kB; ++b) {
                    noc_async_read(inv.get_noc_addr(b * RT + rt), stage + b * kInvPage, kInvPage);
                    noc_async_read(up.get_noc_addr(rt * kFlat + b * kHL + ct), a + b * kBf16Tile, kBf16Tile);
                    noc_async_read(r.get_noc_addr((b * RT + rt) * kHL + ct), bb + b * kBf16Tile, kBf16Tile);
                }
                noc_async_read_barrier();
            }
            for (uint32_t b = 0; b < kB; ++b) {                                         // 1 / rms of (b, rt) into column 0
                volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d + b * kFp32Tile);
                volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + b * kInvPage);
                for (uint32_t row = 0; row < 32; ++row) {
                    w[col0_word(row)] = s[row];
                }
            }
            cb_push_back(cb_d, kB);
            cb_push_back(cb_a, kB);
            cb_push_back(cb_b, kB);
        }
    } else if constexpr (mode == kGate) {
        const InterleavedAddrGen<true> up{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kBf16Tile};
        const InterleavedAddrGen<true> r{.bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = kBf16Tile};
        const InterleavedAddrGen<true> inv{.bank_base_address = get_common_arg_val<uint32_t>(2), .page_size = kFp32Tile};
        const InterleavedAddrGen<true> gamma{.bank_base_address = get_common_arg_val<uint32_t>(3), .page_size = kFp32Tile};
        uint32_t last_g = kGroups;
        for (uint32_t i = 0; i < units; ++i) {
            const uint32_t u = get_arg_val<uint32_t>(1 + i);
            const uint32_t g = u / RT, rt = u % RT;
            if (g != last_g) {
                cb_reserve_back(cb_c, kB * kGroupT);
                uint32_t dst = get_write_ptr(cb_c);
                for (uint32_t b = 0; b < kB && kReads; ++b) {                           // (b, g * 5 + j) at b * 20 + g * 5 + j
                    for (uint32_t j = 0; j < kGroupT; ++j) {
                        noc_async_read(gamma.get_noc_addr(b * kHL + g * kGroupT + j), dst, kFp32Tile);
                        dst += kFp32Tile;
                    }
                }
                if constexpr (kReads) {
                    noc_async_read_barrier();
                }
                cb_push_back(cb_c, kB * kGroupT);
                last_g = g;
            }
            read_tiles(cb_d, inv, rt, kB, RT, kFp32Tile);                             // (b, rt) at b * RT + rt
            for (uint32_t j = 0; j < kGroupT; ++j) {
                const uint32_t ct = g * kGroupT + j;
                read_tiles(cb_a, up, rt * kFlat + ct, kB, kHL, kBf16Tile);          // (rt, b * 20 + ct), b = 0..3
                read_tiles(cb_b, r, rt * kHL + ct, kB, RT * kHL, kBf16Tile);        // (b, rt, ct) at (b * RT + rt) * 20 + ct
            }
        }
    } else if constexpr (layout == 2) {
        const InterleavedAddrGen<true> r{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kBf16Tile};
        const InterleavedAddrGen<true> y{.bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = kBf16Tile};
        const InterleavedAddrGen<true> inj{.bank_base_address = get_common_arg_val<uint32_t>(2), .page_size = kFp32Tile};
        cb_reserve_back(cb_stage, 1);                                                   // the reader's own: never pushed
        const uint32_t stage = get_write_ptr(cb_stage);
        uint32_t last_rt = RT;
        for (uint32_t i = 0; i < units; ++i) {
            const uint32_t u = get_arg_val<uint32_t>(1 + i);
            const uint32_t rt = u / kGroups, g = u % kGroups;
            if (rt != last_rt) {                                                        // the 4 branches' injection tiles of rt
                if constexpr (kReads) {
                    noc_async_read(inj.get_noc_addr(rt), stage, kFp32Tile);
                    noc_async_read_barrier();
                }
                cb_reserve_back(cb_c, kB);
                const uint32_t c = get_write_ptr(cb_c);
                volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
                for (uint32_t b = 0; b < kB; ++b) {                                     // column b (b < 16: faces 0 and 2) into column 0
                    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c + b * kFp32Tile);
                    for (uint32_t row = 0; row < 32; ++row) {
                        w[col0_word(row)] = s[col0_word(row) + b];
                    }
                }
                cb_push_back(cb_c, kB);
                last_rt = rt;
            }
            for (uint32_t j = 0; j < kGroupT; ++j) {
                const uint32_t ct = g * kGroupT + j;
                cb_reserve_back(cb_a, kB);
                cb_reserve_back(cb_b, 1);
                const uint32_t a = get_write_ptr(cb_a), yb = get_write_ptr(cb_b);
                if constexpr (kReads) {
                    for (uint32_t b = 0; b < kB; ++b) {
                        noc_async_read(r.get_noc_addr((b * RT + rt) * kHL + ct), a + b * kBf16Tile, kBf16Tile);
                    }
                    noc_async_read(y.get_noc_addr(rt * kHL + ct), yb, kBf16Tile);
                    noc_async_read_barrier();
                }
                cb_push_back(cb_a, kB);
                cb_push_back(cb_b, 1);
            }
        }
    } else {
        const InterleavedAddrGen<true> r{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kBf16Tile};
        const InterleavedAddrGen<true> y{.bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = kBf16Tile};
        const InterleavedAddrGen<true> inj{.bank_base_address = get_common_arg_val<uint32_t>(2), .page_size = kFp32Tile};
        for (uint32_t i = 0; i < units; ++i) {
            const uint32_t u = get_arg_val<uint32_t>(1 + i);
            const uint32_t b = u / RT, rt = u % RT;
            read_injection(inj, rt, b);
            if constexpr (layout == 0) {
                for (uint32_t ct = 0; ct < kHL; ++ct) {
                    read_tiles(cb_a, r, u * kHL + ct, 1, 1, kBf16Tile);
                    read_tiles(cb_b, y, rt * kHL + ct, 1, 1, kBf16Tile);
                }
            } else {
                for (uint32_t ct = 0; ct < kHL; ct += kBatch) {
                    cb_reserve_back(cb_a, kBatch);
                    cb_reserve_back(cb_b, kBatch);
                    const uint32_t a = get_write_ptr(cb_a), bb = get_write_ptr(cb_b);
                    for (uint32_t j = 0; j < kBatch && kReads; ++j) {
                        noc_async_read(r.get_noc_addr(u * kHL + ct + j), a + j * kBf16Tile, kBf16Tile);
                        noc_async_read(y.get_noc_addr(rt * kHL + ct + j), bb + j * kBf16Tile, kBf16Tile);
                    }
                    if constexpr (kReads) {
                        noc_async_read_barrier();
                    }
                    cb_push_back(cb_a, kBatch);
                    cb_push_back(cb_b, kBatch);
                }
            }
        }
    }
}
