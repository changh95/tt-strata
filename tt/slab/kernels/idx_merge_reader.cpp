// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP3b step (b), the slab indexer's merge reader (docs/tt/prefill-rp3b-indexer.md §7): for each (row, chunk) unit of this
// core, row-major unit order as the demo's many-row merge takes them (ttnn/fused/qsa_block/kernels/score_merge_units_reader.cpp), the
// four index heads' 2 KB chunks of this chip's score rows into CB 0 (page h = head h, which is device h in the demo's gathered pages:
// the same four values in the same order for its compute), and the chunk's causal block mask into CB 2, written here from the row's
// complete-block count (this chip's rows of chunk.complete_blocks_col, UINT32 TILE [rows, 1]): blocks at or past it take kHidden, the
// bf16 of INDEXER_MASK_VALUE (-3.3895e38), the others `valid_bits` (the demo mask's own bits for a valid block, slab_check indexer's
// mask_bits); CB 1 the zero tile the compute adds into. The compute is the demo's score_merge_compute.cpp and the writer its
// score_merge_units_writer.cpp, both unchanged (tt/slab/indexer.py merge_rows).
// Named compile-time args: chunks (1024-block chunks a row), head_row_bytes (a score row's page: (blocks [+ 32]) x 2), valid_bits.
// Runtime args: 0..3 the four heads' score rows (bf16 ROW_MAJOR [512, W]), 4 the complete column, 5 first unit, 6 units. CB 4 (one
// page, reserved once, never pushed): the column tile in use.
// APIs (tt-metal pinned tree): InterleavedAddrGen::get_noc_addr (page, offset), tt_metal/hw/inc/internal/dataflow/dataflow_api_addrgen.h:
// 281-305; noc_async_read / noc_async_read_barrier, tt_metal/hw/inc/api/dataflow/dataflow_api.h:547; cb_reserve_back / cb_push_back /
// get_write_ptr; get_arg_val / get_named_compile_time_arg_val.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t chunks = get_named_compile_time_arg_val("chunks");
constexpr uint32_t head_row_bytes = get_named_compile_time_arg_val("head_row_bytes");
constexpr uint32_t valid_bits = get_named_compile_time_arg_val("valid_bits");
constexpr uint32_t kHeads = 4, kChunk = 1024, kChunkBytes = kChunk * 2, kColTileBytes = 4096;
constexpr uint32_t cb_in = 0, cb_zero = 1, cb_mask = 2, cb_col = 4;
constexpr uint32_t kHidden = 0xFF7Fu;

// row r's word in a UINT32 tile [32, 32] of four 16 x 16 faces (face 0: rows 0..15, columns 0..15; face 2: rows 16..31): column 0
inline uint32_t column_word(uint32_t tile_l1, uint32_t r) {
    const uint32_t face = (r / 16) * 2;
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_l1)[face * 256 + (r % 16) * 16];
}

// blocks b0 .. b0 + 1023 of a row with `complete` complete blocks, two bf16 a 32-bit store
inline void fill_mask(uint32_t mask_l1, uint32_t b0, uint32_t complete) {
    volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mask_l1);
    const uint32_t cut = complete <= b0 ? 0 : (complete - b0 >= kChunk ? kChunk : complete - b0);    // valid blocks [0, cut)
    for (uint32_t i = 0; i < kChunk / 2; ++i) {                  // element 2i in the low half (little-endian)
        const uint32_t lo = 2 * i < cut ? valid_bits : kHidden;
        const uint32_t hi = 2 * i + 1 < cut ? valid_bits : kHidden;
        m[i] = lo | (hi << 16);
    }
}

void kernel_main() {
    const InterleavedAddrGen<true> heads[kHeads] = {
        {.bank_base_address = get_arg_val<uint32_t>(0), .page_size = head_row_bytes},
        {.bank_base_address = get_arg_val<uint32_t>(1), .page_size = head_row_bytes},
        {.bank_base_address = get_arg_val<uint32_t>(2), .page_size = head_row_bytes},
        {.bank_base_address = get_arg_val<uint32_t>(3), .page_size = head_row_bytes}};
    const InterleavedAddrGen<true> col{.bank_base_address = get_arg_val<uint32_t>(4), .page_size = kColTileBytes};
    const uint32_t first = get_arg_val<uint32_t>(5);
    const uint32_t units = get_arg_val<uint32_t>(6);

    cb_reserve_back(cb_zero, 1);
    volatile tt_l1_ptr uint32_t* zero = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_zero));
    for (uint32_t i = 0; i < kChunkBytes / 4; ++i) {
        zero[i] = 0;
    }
    cb_push_back(cb_zero, 1);
    cb_reserve_back(cb_col, 1);
    const uint32_t col_l1 = get_write_ptr(cb_col);
    uint32_t col_tile = 0xFFFFFFFFu;

    for (uint32_t u = first; u < first + units; ++u) {
        const uint32_t r = u / chunks, c = u % chunks;
        if (r / 32 != col_tile) {                     // the row's complete-block count: its column tile, once per 32 rows
            col_tile = r / 32;
            noc_async_read(col.get_noc_addr(col_tile), col_l1, kColTileBytes);
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        const uint32_t complete = column_word(col_l1, r % 32);
        cb_reserve_back(cb_in, kHeads);
        const uint32_t in_l1 = get_write_ptr(cb_in);
        for (uint32_t h = 0; h < kHeads; ++h) {      // head h's row r, chunk c
            noc_async_read(heads[h].get_noc_addr(r, c * kChunkBytes), in_l1 + h * kChunkBytes, kChunkBytes);
        }
        cb_reserve_back(cb_mask, 1);
        fill_mask(get_write_ptr(cb_mask), c * kChunk, complete);
        noc_async_read_barrier();
        cb_push_back(cb_in, kHeads);
        cb_push_back(cb_mask, 1);
    }
}
