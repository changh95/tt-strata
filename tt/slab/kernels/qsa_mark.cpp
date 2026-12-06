// SPDX-License-Identifier: Apache-2.0
// tt-strata qsa.slab option 2, the split's mark program (docs/tt/prefill-rp3-qsa.md §9): per 32-row query tile its union of selected
// tokens as a key list, chunk by chunk, and its key count, for the attend program (qsa_split_reader.cpp), which spreads the layer's
// chunks over every core (qsa_split.hpp). The marking is the slab reader's (qsa_reader.cpp: the tile's rows into the block words, from
// index rows or, idx_blocks 1, from block ids and the slab's position; the next row read while the current one is marked), the chunks
// next_chunk's (qsa_union.hpp): chunk c of tile t is page t x cmax + c of the list, its Skt x 32 keys then their columns (bit r: row r
// takes the key; the slots past the chunk's keys are left as they are: the attend reader derives each chunk's key count from the tile's).
// The tile's key count goes to word 0 of its 64-byte counts page. One data-movement kernel: plain reads with the barrier, writes
// flushed before a page buffer is reused, every write landed before it ends.
// APIs (tt-metal pinned tree): InterleavedAddrGen::get_noc_addr, tt_metal/hw/inc/internal/dataflow/dataflow_api_addrgen.h:281-303;
// noc_async_read / noc_async_read_barrier / noc_async_write / noc_async_writes_flushed / noc_async_write_barrier,
// tt_metal/hw/inc/api/dataflow/dataflow_api.h; cb_reserve_back / get_write_ptr; get_arg_val / get_common_arg_val.
// Named compile-time args: rows, idx_cap, idx_blocks, blocks (the allocated context / 4), Skt, idx_dram, cmax (list pages a tile).
// Common runtime args: 0 the indices (or block ids), 1 the list, 2 the counts, 3 (idx_blocks only) the position. Runtime args: 0 the tile
// count, then the tiles.
#include "api/dataflow/dataflow_api.h"
#include "qsa_cbs.hpp"
#include "qsa_union.hpp"

using namespace slab::qsa;

constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
constexpr uint32_t idx_cap = get_named_compile_time_arg_val("idx_cap");
constexpr bool kBlocks = get_named_compile_time_arg_val("idx_blocks") != 0;
constexpr uint32_t blocks = get_named_compile_time_arg_val("blocks");
constexpr uint32_t Skt = get_named_compile_time_arg_val("Skt");
constexpr bool idx_dram = get_named_compile_time_arg_val("idx_dram") != 0;
constexpr uint32_t cmax = get_named_compile_time_arg_val("cmax");
constexpr uint32_t kChunk = Skt * 32;
constexpr uint32_t kTopk = 512;
constexpr uint32_t row_ids = kBlocks ? kTopk : idx_cap;
constexpr uint32_t kDramAlign = 64;
constexpr uint32_t kPageBytes = 2 * kChunk * 4;              // a list page: the chunk's keys, then their columns
constexpr uint32_t kPosBytes = kBlocks ? kDramAlign : 0;
// the scratch CB (tt/slab/qsa.py SplitShape.cb_pages sizes it the same): the block words (64-byte aligned end), two index rows, the
// position's DRAM unit, the tile rows' largest ids, two list pages, the counts page; every DRAM transfer's L1 end 64-byte aligned
constexpr uint32_t S_WORDS = 0, S_ROW = (blocks * 4 + kDramAlign - 1) / kDramAlign * kDramAlign, S_POS = S_ROW + 2 * row_ids * 4,
                   S_TOPS = S_POS + kPosBytes, S_PAGE = S_TOPS + kDramAlign * 2, S_COUNT = S_PAGE + 2 * kPageBytes,
                   S_END = S_COUNT + kDramAlign;
static_assert((row_ids * 4) % kDramAlign == 0 && kPageBytes % kDramAlign == 0, "DRAM pages are whole 64-byte units");
static_assert(32 * 4 <= kDramAlign * 2, "the tops fit their slot");

void kernel_main() {
    const InterleavedAddrGen<idx_dram> idx{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = row_ids * 4};
    const InterleavedAddrGen<true> list{.bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = kPageBytes};
    const InterleavedAddrGen<true> counts{.bank_base_address = get_common_arg_val<uint32_t>(2), .page_size = kDramAlign};
    const uint32_t items = get_arg_val<uint32_t>(0);

    cb_reserve_back(cb_scratch, 1);
    const uint32_t base_l1 = get_write_ptr(cb_scratch);
    uint32_t* words = reinterpret_cast<uint32_t*>(base_l1 + S_WORDS);
    const uint32_t row_l1[2] = {base_l1 + S_ROW, base_l1 + S_ROW + row_ids * 4};
    uint32_t* tops = reinterpret_cast<uint32_t*>(base_l1 + S_TOPS);
    const uint32_t page_l1[2] = {base_l1 + S_PAGE, base_l1 + S_PAGE + kPageBytes};
    volatile tt_l1_ptr uint32_t* count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base_l1 + S_COUNT);
    for (uint32_t b = 0; b < blocks; b++) {
        words[b] = 0;
    }
    uint32_t P = 0;                                           // the slab's position (idx_blocks): row j is at P + j
    if constexpr (kBlocks) {
        const InterleavedAddrGen<true> pos{.bank_base_address = get_common_arg_val<uint32_t>(3), .page_size = kDramAlign};
        noc_async_read(pos.get_noc_addr(0), base_l1 + S_POS, kDramAlign);
        noc_async_read_barrier();
        P = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base_l1 + S_POS)[0];
    }

    uint32_t pages = 0;                                       // list pages written so far (the page buffers alternate)
    for (uint32_t i = 0; i < items; i++) {
        const uint32_t t = get_arg_val<uint32_t>(1 + i);
        // the union (qsa_reader.cpp's loop)
        Range rg{0xFFFFFFFFu, 0};
        noc_async_read(idx.get_noc_addr(t * 32), row_l1[0], row_ids * 4);
        noc_async_read_barrier();
        for (uint32_t r = 0; r < 32; r++) {
            if (r + 1 < 32) {
                noc_async_read(idx.get_noc_addr(t * 32 + r + 1), row_l1[(r + 1) & 1], row_ids * 4);
            }
            if constexpr (kBlocks) {
                mark_blocks(reinterpret_cast<const uint32_t*>(row_l1[r & 1]), kTopk, P + t * 32 + r, blocks * kCompress, r, words, rg,
                            tops[r]);
            } else {
                mark_row(reinterpret_cast<const uint32_t*>(row_l1[r & 1]), idx_cap, blocks * kCompress, r, words, rg, tops[r]);
            }
            noc_async_read_barrier();
        }
        const uint32_t base = tile_base(tops, 32);
        const uint32_t nkeys = count_keys(words, rg, base);
        const uint32_t nchunks = chunk_count(nkeys, kChunk);

        // the key list, a page a chunk (a page buffer is rewritten only once its write two pages back has left L1)
        Cursor cur{0, 0};
        for (uint32_t c = 0; c < nchunks && c < cmax; c++, pages++) {
            if (pages >= 2) {
                noc_async_writes_flushed();
            }
            uint32_t* page = reinterpret_cast<uint32_t*>(page_l1[pages & 1]);
            next_chunk(words, rg, base, cur, page, page + kChunk, kChunk);
            noc_async_write(page_l1[pages & 1], list.get_noc_addr(t * cmax + c), kPageBytes);
        }
        noc_async_writes_flushed();
        count[0] = nkeys;
        noc_async_write(base_l1 + S_COUNT, counts.get_noc_addr(t), kDramAlign);
        noc_async_writes_flushed();
        clear_words(words, rg);
    }
    noc_async_write_barrier();
}
