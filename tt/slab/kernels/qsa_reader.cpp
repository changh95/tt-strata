// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP3a slab QSA attention, reader (docs/tt/prefill-rp3-qsa.md §4, §7). Per work item (query tile t, head group g): the
// tile's 32 index rows into the block words (qsa_union.hpp; the next row read while the current one is marked), the tile's base
// position from them, the key chunk count (at least one, cb_ctrl: the compute's loop bound), the item's Q tiles (cb_q), then per chunk
// of Skt x 32 union keys: the gathered cache rows (cb_kv_rm, one 1 KB [V | K] page per key; the chunk's padding repeats its last key),
// each 32-row group under its own transaction id and pushed as soon as it has landed, so the compute's tilize starts on the first
// group while the others are in flight; and the chunk's key columns to the writer (cb_cols), which fills the mask tiles. Ids past the
// allocated context are passed over (mark_row), so the reader only ever reads cache rows inside the tensor. It reads only, never
// writes to the NOC (the writer writes): the index rows and Q on its own NOC with the plain barrier, the K/V gather over both NOCs on
// transaction ids (qsa_read.hpp: a wait on the other NOC is per id, docs/tt/prefill-rp1-slab-moe.md §17).
// APIs (tt-metal pinned tree): InterleavedAddrGen::get_noc_addr, tt_metal/hw/inc/internal/dataflow/dataflow_api_addrgen.h:281-303;
// noc_async_read / noc_async_read_barrier, tt_metal/hw/inc/api/dataflow/dataflow_api.h:547 / :1921; noc_async_read_set_trid :2558
// (it waits for the command buffer, noc_nonblocking_api.h:1408-1414); noc_async_read_barrier_with_trid :2602;
// reset_noc_trid_barrier_counter :2811; cb_reserve_back / cb_push_back / get_write_ptr, :406 / :208 / :325; get_arg_val /
// get_common_arg_val, :148 / :168.
// probe (timing only, slab_check qsa-synthetic --qsa-probes; 0 everywhere else): bit 1 no K/V gather, bit 8 one chunk per item after
// the whole union build, bit 16 no marking (the index rows read, the union left empty: one masked chunk). The writer's bit 2 and the
// compute's bit 4 are in qsa_writer.cpp and qsa_compute.cpp. The values are then wrong.
// idx_blocks 1 (the `blocks` select, docs/tt/prefill-rp3-qsa.md §8): the rows come as the selection's top-k block ids ([>= rows, 512]
// UINT32, a 2 KB page a row; tt/slab/indexer.py hands them over unexpanded) with the slab's position P (chunk.kv_block_start, UINT32
// [1, 1, 1, 1] in DRAM, read once): row r of tile t, at position P + 32 t + r, is marked by mark_blocks, the same words and tops
// mark_row takes from the row's expanded 2,080 ids, so everything after the marking is unchanged.
// Named compile-time args: QH, DHt, groups (6 / QH), rows (the slab's), idx_cap (the index row's ids), idx_blocks (0: index rows; 1:
// block ids and the position), blocks (the allocated context / 4), Skt, probe, q_dram and idx_dram (1: the query / the index rows are
// DRAM interleaved; 0: L1 interleaved, as the demo hands the query over for slabs up to 2048 rows:
// models/demos/blackhole/qwen36/tt/attention/rope_tp.py:351-359, tp_common.py:46-51). Common runtime args: 0 the query, 1 the indices
// (or the block ids), 2 the cache, 3 (idx_blocks only) the position. Runtime args: 0 the item count, then the items (t * groups + g).
#include "api/dataflow/dataflow_api.h"
#include "qsa_cbs.hpp"
#include "qsa_read.hpp"
#include "qsa_union.hpp"

using namespace slab::qsa;

constexpr uint32_t QH = get_named_compile_time_arg_val("QH");
constexpr uint32_t DHt = get_named_compile_time_arg_val("DHt");
constexpr uint32_t groups = get_named_compile_time_arg_val("groups");
constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
constexpr uint32_t idx_cap = get_named_compile_time_arg_val("idx_cap");
constexpr uint32_t blocks = get_named_compile_time_arg_val("blocks");
constexpr uint32_t Skt = get_named_compile_time_arg_val("Skt");
constexpr uint32_t probe = get_named_compile_time_arg_val("probe");
constexpr bool q_dram = get_named_compile_time_arg_val("q_dram") != 0;
constexpr bool idx_dram = get_named_compile_time_arg_val("idx_dram") != 0;
constexpr bool kBlocks = get_named_compile_time_arg_val("idx_blocks") != 0;
constexpr bool kGather = (probe & 1) == 0, kOneChunk = (probe & 8) != 0, kMark = (probe & 16) == 0;
constexpr uint32_t kChunk = Skt * 32;
constexpr uint32_t kRowBytes = 1024;                          // a cache row: [V(256) | K(256)] bf16
constexpr uint32_t kTileBytes = 2048;
constexpr uint32_t row_tiles = rows / 32;
constexpr uint32_t kTopk = 512;                               // a block-id row's ids (tt/slab/indexer.py TOPK, the demo's BLOCK_TOPK)
constexpr uint32_t row_ids = kBlocks ? kTopk : idx_cap;       // the ids of one row as read: block ids or index rows
// the scratch CB: the block words, two index rows (the next one is read while the current one is marked; block-id rows for
// idx_blocks), the position's 64-byte DRAM unit (idx_blocks only), the tile rows' largest ids, the chunk's keys and columns. The index
// rows and the position are DRAM reads' destinations: 64-byte aligned
// (NOC_DRAM_READ_ALIGNMENT_BYTES, tt_metal/hw/inc/internal/tt-1xx/blackhole/noc/noc_parameters.h:379; the CB itself is,
// tt_metal/impl/program/program.cpp:2471-2477 allocating CBs at the DRAM alignment). tt/slab/qsa.py sizes it the same.
constexpr uint32_t kDramAlign = 64;
constexpr uint32_t kPosBytes = kBlocks ? kDramAlign : 0;      // a [1, 1, 1, 1] page is read whole at the DRAM grain (idx_expand.cpp)
constexpr uint32_t S_WORDS = 0, S_ROW = (S_WORDS + blocks * 4 + kDramAlign - 1) / kDramAlign * kDramAlign,
                   S_POS = S_ROW + 2 * row_ids * 4, S_TOPS = S_POS + kPosBytes, S_KEYS = S_TOPS + 32 * 4,
                   S_COLS = S_KEYS + kChunk * 4, S_END = S_COLS + kChunk * 4;
static_assert((row_ids * 4) % kDramAlign == 0, "an index row is a whole number of 64-byte units (its DRAM page)");
using G = GroupReads<Skt>;

void kernel_main() {
    // DRAM or L1 interleaved pages (InterleavedAddrGen<DRAM>, tt_metal/hw/inc/internal/dataflow/dataflow_api_addrgen.h:281-303)
    const InterleavedAddrGen<q_dram> q{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kTileBytes};
    const InterleavedAddrGen<idx_dram> idx{.bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = row_ids * 4};
    const InterleavedAddrGen<true> kv{.bank_base_address = get_common_arg_val<uint32_t>(2), .page_size = kRowBytes};
    const uint32_t items = get_arg_val<uint32_t>(0);

    cb_reserve_back(cb_scratch, 1);
    const uint32_t base_l1 = get_write_ptr(cb_scratch);
    uint32_t* words = reinterpret_cast<uint32_t*>(base_l1 + S_WORDS);
    const uint32_t row_l1[2] = {base_l1 + S_ROW, base_l1 + S_ROW + row_ids * 4};
    uint32_t* tops = reinterpret_cast<uint32_t*>(base_l1 + S_TOPS);
    uint32_t* keys = reinterpret_cast<uint32_t*>(base_l1 + S_KEYS);
    uint32_t* cols = reinterpret_cast<uint32_t*>(base_l1 + S_COLS);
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
    G::begin();

    for (uint32_t i = 0; i < items; i++) {
        const uint32_t item = get_arg_val<uint32_t>(1 + i);
        const uint32_t t = item / groups, g = item % groups;

        // the union: the tile's rows into the block words, row r + 1 in flight while row r is marked (one read outstanding: the
        // plain barrier on the reader's own NOC, which also refreshes the RISC-V's view of L1, dataflow_api.h:1921-1932)
        Range rg{0xFFFFFFFFu, 0};
        noc_async_read(idx.get_noc_addr(t * 32), row_l1[0], row_ids * 4);
        noc_async_read_barrier();
        for (uint32_t r = 0; r < 32; r++) {
            if (r + 1 < 32) {
                noc_async_read(idx.get_noc_addr(t * 32 + r + 1), row_l1[(r + 1) & 1], row_ids * 4);
            }
            if constexpr (kMark && kBlocks) {
                mark_blocks(reinterpret_cast<const uint32_t*>(row_l1[r & 1]), kTopk, P + t * 32 + r, blocks * kCompress, r, words, rg,
                            tops[r]);
            } else if constexpr (kMark) {
                mark_row(reinterpret_cast<const uint32_t*>(row_l1[r & 1]), idx_cap, blocks * kCompress, r, words, rg, tops[r]);
            } else {
                tops[r] = 0;
            }
            noc_async_read_barrier();
        }
        const uint32_t base = tile_base(tops, 32);
        const uint32_t nkeys = count_keys(words, rg, base);
        const uint32_t nchunks = kOneChunk ? 1u : chunk_count(nkeys, kChunk);

        cb_reserve_back(cb_ctrl, 1);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl))[0] = nchunks;
        cb_push_back(cb_ctrl, 1);

        // Q: heads g * QH .. g * QH + QH - 1 of row tile t, [QH x DHt] head-major
        cb_reserve_back(cb_q, QH * DHt);
        const uint32_t q_l1 = get_write_ptr(cb_q);
        for (uint32_t h = 0; h < QH; h++) {
            for (uint32_t c = 0; c < DHt; c++) {
                noc_async_read(q.get_noc_addr(((g * QH + h) * row_tiles + t) * DHt + c), q_l1 + (h * DHt + c) * kTileBytes, kTileBytes);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_q, QH * DHt);

        Cursor cur{0, 0};
        for (uint32_t c = 0; c < nchunks; c++) {
            const uint32_t n = next_chunk(words, rg, base, cur, keys, cols, kChunk);
            cb_reserve_back(cb_kv_rm, kChunk);
            const uint32_t kv_l1 = get_write_ptr(cb_kv_rm);
            if constexpr (kGather) {
                for (uint32_t grp = 0; grp < Skt; grp++) {                    // group grp under its own id, both NOCs
                    G::group(grp);
                    for (uint32_t k = grp * 32; k < grp * 32 + 32; k++) {
                        const uint8_t noc = G::noc(k);
                        G::read(kv.get_noc_addr(chunk_key(keys, n, k), 0, noc), kv_l1 + k * kRowBytes, kRowBytes, noc);
                    }
                }
                G::issued();
            }
            // the chunk's columns to the writer (it fills the Skt mask tiles from them)
            cb_reserve_back(cb_cols, 1);
            volatile tt_l1_ptr uint32_t* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_cols));
            page[0] = n;
            page[1] = c + 1 == nchunks ? 1u : 0u;
            for (uint32_t k = 0; k < kChunk; k++) {
                page[COLS_HEAD + k] = k < n ? cols[k] : 0u;
            }
            cb_push_back(cb_cols, 1);
            // each 32-row group to the compute once it has landed (a wait on either NOC is per id)
            for (uint32_t grp = 0; grp < Skt; grp++) {
                if constexpr (kGather) {
                    G::wait(grp);
                }
                cb_push_back(cb_kv_rm, 32);
            }
        }
        clear_words(words, rg);
    }
}
