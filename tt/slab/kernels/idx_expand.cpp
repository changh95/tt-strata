// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP3b step (b), the slab indexer's expansion (docs/tt/prefill-rp3b-indexer.md §7): the slab's [rows, 2080] UINT32 token
// rows from the gathered top-k block ids [>= rows, 512] and the slab's position P, row by row: slot i < lo takes 4 ids[i / 4] + i % 4,
// lo <= i < hi the row's own incomplete block 4 complete + (i - lo), the rest the sentinel 0xFFFFFFFF, where for row j at p = P + j
// complete = (p + 1) >> 2, lo = 4 min(complete, 512), hi = lo + ((p + 1) & 3). That is the demo's chain (keep / fill rows,
// qsa.py:1626-1655; shift, repeat_interleave, offsets, sentinel, and, or, qsa.py:5800-5811) in closed form: tt/slab/indexer_stats.py
// closed_form, equal to the chain at every position (tt/tests/test_slab_indexer.py) and to the demo's own host form emulate_sparse_row
// (tt/tests/test_ttnn_real.py). Data movement only; the same kernel runs on both RISCs of a core, each on its own rows.
// Runtime args: 0 the ids (UINT32 ROW_MAJOR, a 2048-byte page per row), 1 the output (UINT32 ROW_MAJOR, an 8320-byte page per row),
// 2 the slab's kv_block_start (UINT32 ROW_MAJOR [1, 1, 1, 1], = P: P % 128 == 0 for a slab), 3 the first row, 4 the row count.
// Named compile-time arg scratch_cb: this RISC's CB (one page, reserved once, never pushed): the position word, then two id rows and
// two output rows.
// APIs (tt-metal pinned tree): InterleavedAddrGen::get_noc_addr, tt_metal/hw/inc/internal/dataflow/dataflow_api_addrgen.h:281-303;
// noc_async_read / noc_async_write / noc_async_read_barrier / noc_async_writes_flushed / noc_async_write_barrier,
// tt_metal/hw/inc/api/dataflow/dataflow_api.h; get_arg_val / get_named_compile_time_arg_val.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t kTopk = 512, kCap = 2080, kRatio = 4;
constexpr uint32_t kIdsRowBytes = kTopk * 4, kOutRowBytes = kCap * 4;
constexpr uint32_t kPosBytes = 64;                    // the DRAM read grain: a [1, 1, 1, 1] page is read whole at its aligned size
constexpr uint32_t kScratchCb = get_named_compile_time_arg_val("scratch_cb");
constexpr uint32_t kMasked = 0xFFFFFFFFu;

inline void expand_row(volatile tt_l1_ptr const uint32_t* ids, volatile tt_l1_ptr uint32_t* out, uint32_t pos) {
    const uint32_t context = pos + 1;
    const uint32_t complete = context >> 2;
    const uint32_t lo = (complete < kTopk ? complete : kTopk) * kRatio;
    const uint32_t hi = lo + (context & (kRatio - 1));
    for (uint32_t k = 0; k < lo / kRatio; ++k) {
        const uint32_t base = ids[k] << 2;
        out[kRatio * k] = base;
        out[kRatio * k + 1] = base + 1;
        out[kRatio * k + 2] = base + 2;
        out[kRatio * k + 3] = base + 3;
    }
    const uint32_t own = complete * kRatio;
    for (uint32_t i = lo; i < hi; ++i) {
        out[i] = own + (i - lo);
    }
    for (uint32_t i = hi; i < kCap; ++i) {
        out[i] = kMasked;
    }
}

void kernel_main() {
    const InterleavedAddrGen<true> ids{.bank_base_address = get_arg_val<uint32_t>(0), .page_size = kIdsRowBytes};
    const InterleavedAddrGen<true> out{.bank_base_address = get_arg_val<uint32_t>(1), .page_size = kOutRowBytes};
    const InterleavedAddrGen<true> pos{.bank_base_address = get_arg_val<uint32_t>(2), .page_size = kPosBytes};
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t count = get_arg_val<uint32_t>(4);
    if (count == 0) {
        return;
    }
    cb_reserve_back(kScratchCb, 1);
    const uint32_t scratch = get_write_ptr(kScratchCb);
    const uint32_t pos_l1 = scratch;
    const uint32_t ids_l1[2] = {scratch + kPosBytes, scratch + kPosBytes + kIdsRowBytes};
    const uint32_t out_l1[2] = {scratch + kPosBytes + 2 * kIdsRowBytes, scratch + kPosBytes + 2 * kIdsRowBytes + kOutRowBytes};
    noc_async_read(pos.get_noc_addr(0), pos_l1, kPosBytes);
    noc_async_read(ids.get_noc_addr(first), ids_l1[0], kIdsRowBytes);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t P = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pos_l1)[0];
    for (uint32_t n = 0; n < count; ++n) {
        const uint32_t row = first + n;
        const uint32_t b = n & 1;
        if (n + 1 < count) {                          // the next id row lands while this one is expanded
            noc_async_read(ids.get_noc_addr(row + 1), ids_l1[b ^ 1], kIdsRowBytes);
        }
        if (n >= 2) {                                 // this output buffer's write (row - 2) has left L1
            noc_async_writes_flushed();
        }
        expand_row(reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(ids_l1[b]),
                   reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1[b]), P + row);
        noc_async_write(out_l1[b], out.get_noc_addr(row), kOutRowBytes);
        noc_async_read_barrier();
        invalidate_l1_cache();
    }
    noc_async_write_barrier();
}
