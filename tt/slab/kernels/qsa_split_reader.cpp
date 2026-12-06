// SPDX-License-Identifier: Apache-2.0
// tt-strata qsa.slab option 2, the split's attend program, reader (docs/tt/prefill-rp3-qsa.md §9): this core's share of the layer's union
// chunks (qsa_split.hpp, from the tiles' key counts the mark program wrote; every core and every RISC-V derives the same partition). Per
// segment (tile t, chunks c0 .. c1 - 1): a control page (the chunk count; 1 when the tile is not held whole: the compute then hands its
// unnormalized state to the writer instead of the normalized rows), the tile's Q tiles, then per chunk the list page (qsa_mark.cpp: its
// keys and columns) and, as the slab reader (qsa_reader.cpp), the gathered cache rows of its keys (cb_kv_rm, the padding repeating the
// last key; each 32-row group under its own transaction id, pushed as soon as it has landed) and its columns to the writer (cb_cols, with
// the segment's tile, slot and partial flag in the header). The first control page and the first cb_cols page carry the core's segment
// count. It reads only (qsa_read.hpp's gather; the plain reads on its own NOC with the plain barrier).
// APIs (tt-metal pinned tree): as qsa_reader.cpp.
// Named compile-time args: QH, DHt, rows, Skt, cmax, tiles, cores, q_dram. Common runtime args: 0 the query, 1 the list, 2 the counts,
// 3 the cache. Runtime args: 0 this core's index among the program's cores.
#include "api/dataflow/dataflow_api.h"
#include "qsa_cbs.hpp"
#include "qsa_read.hpp"
#include "qsa_split.hpp"
#include "qsa_union.hpp"

using namespace slab::qsa;

constexpr uint32_t QH = get_named_compile_time_arg_val("QH");
constexpr uint32_t DHt = get_named_compile_time_arg_val("DHt");
constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
constexpr uint32_t Skt = get_named_compile_time_arg_val("Skt");
constexpr uint32_t cmax = get_named_compile_time_arg_val("cmax");
constexpr uint32_t tiles = get_named_compile_time_arg_val("tiles");
constexpr uint32_t cores = get_named_compile_time_arg_val("cores");
constexpr bool q_dram = get_named_compile_time_arg_val("q_dram") != 0;
constexpr uint32_t kChunk = Skt * 32;
constexpr uint32_t kRowBytes = 1024;                          // a cache row: [V(256) | K(256)] bf16
constexpr uint32_t kTileBytes = 2048;
constexpr uint32_t kDramAlign = 64;
constexpr uint32_t kPageBytes = 2 * kChunk * 4;
constexpr uint32_t row_tiles = rows / 32;
// the scratch CB (tt/slab/qsa.py SplitShape.cb_pages): the tiles' counts pages, then the key counts, chunk counts, prefix sums and
// segments, then the chunk's list page
constexpr uint32_t S_COUNTS = 0, S_K = S_COUNTS + tiles * kDramAlign, S_N = S_K + tiles * 4, S_P = S_N + tiles * 4,
                   S_SEG = (S_P + tiles * 4 + 15) / 16 * 16, S_PAGE = (S_SEG + tiles * sizeof(Seg) + kDramAlign - 1) / kDramAlign * kDramAlign,
                   S_END = S_PAGE + kPageBytes;
using G = GroupReads<Skt>;

void kernel_main() {
    const InterleavedAddrGen<q_dram> q{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = kTileBytes};
    const InterleavedAddrGen<true> list{.bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = kPageBytes};
    const InterleavedAddrGen<true> counts{.bank_base_address = get_common_arg_val<uint32_t>(2), .page_size = kDramAlign};
    const InterleavedAddrGen<true> kv{.bank_base_address = get_common_arg_val<uint32_t>(3), .page_size = kRowBytes};
    const uint32_t core = get_arg_val<uint32_t>(0);

    cb_reserve_back(cb_scratch, 1);
    const uint32_t base_l1 = get_write_ptr(cb_scratch);
    uint32_t* K = reinterpret_cast<uint32_t*>(base_l1 + S_K);
    uint32_t* n = reinterpret_cast<uint32_t*>(base_l1 + S_N);
    uint32_t* P = reinterpret_cast<uint32_t*>(base_l1 + S_P);
    Seg* seg = reinterpret_cast<Seg*>(base_l1 + S_SEG);
    const uint32_t page_l1 = base_l1 + S_PAGE;
    const uint32_t* keys = reinterpret_cast<const uint32_t*>(page_l1);
    const uint32_t* colw = keys + kChunk;

    // the partition: every tile's key count (word 0 of its counts page), the same on every core
    for (uint32_t t = 0; t < tiles; t++) {
        noc_async_read(counts.get_noc_addr(t), base_l1 + S_COUNTS + t * kDramAlign, kDramAlign);
    }
    noc_async_read_barrier();
    for (uint32_t t = 0; t < tiles; t++) {
        K[t] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base_l1 + S_COUNTS + t * kDramAlign)[0];
    }
    const uint32_t total = tile_chunks(K, tiles, kChunk, n, P);
    const uint32_t segs = core_segments(n, P, tiles, total, cores, core, seg);

    // the segment count: to the compute (its item count) and to the writer (its segment count)
    cb_reserve_back(cb_ctrl, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl))[0] = segs;
    cb_push_back(cb_ctrl, 1);
    cb_reserve_back(cb_cols, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_cols))[0] = segs;
    cb_push_back(cb_cols, 1);
    G::begin();

    for (uint32_t s = 0; s < segs; s++) {
        const Seg sg = seg[s];
        const uint32_t t = sg.tile;
        cb_reserve_back(cb_ctrl, 1);
        volatile tt_l1_ptr uint32_t* ctrl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl));
        ctrl[0] = sg.c1 - sg.c0;
        ctrl[1] = sg.whole ? 0u : 1u;
        ctrl[2] = t;                                              // (the compute reads words 0 and 1; the tile and first chunk are for
        ctrl[3] = sg.c0;                                          //  tt/tests/slab_qsa_split_walk.cpp's compute model)
        cb_push_back(cb_ctrl, 1);

        // Q: the tile's QH heads (one head group: the split takes QH = 6), [QH x DHt] head-major
        cb_reserve_back(cb_q, QH * DHt);
        const uint32_t q_l1 = get_write_ptr(cb_q);
        for (uint32_t h = 0; h < QH; h++) {
            for (uint32_t c = 0; c < DHt; c++) {
                noc_async_read(q.get_noc_addr((h * row_tiles + t) * DHt + c), q_l1 + (h * DHt + c) * kTileBytes, kTileBytes);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_q, QH * DHt);

        for (uint32_t c = sg.c0; c < sg.c1; c++) {
            // the chunk's keys and columns (the tile's key count says how many of the page's slots are keys)
            noc_async_read(list.get_noc_addr(t * cmax + c), page_l1, kPageBytes);
            noc_async_read_barrier();
            const uint32_t done = c * kChunk;
            const uint32_t nk = K[t] > done ? (K[t] - done < kChunk ? K[t] - done : kChunk) : 0u;
            cb_reserve_back(cb_kv_rm, kChunk);
            const uint32_t kv_l1 = get_write_ptr(cb_kv_rm);
            for (uint32_t grp = 0; grp < Skt; grp++) {                    // group grp under its own id, both NOCs
                G::group(grp);
                for (uint32_t k = grp * 32; k < grp * 32 + 32; k++) {
                    const uint8_t noc = G::noc(k);
                    G::read(kv.get_noc_addr(chunk_key(keys, nk, k), 0, noc), kv_l1 + k * kRowBytes, kRowBytes, noc);
                }
            }
            G::issued();
            cb_reserve_back(cb_cols, 1);
            volatile tt_l1_ptr uint32_t* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_cols));
            page[0] = nk;
            page[1] = c + 1 == sg.c1 ? 1u : 0u;
            page[2] = t;
            page[3] = sg.slot;
            page[4] = sg.whole ? 0u : 1u;
            for (uint32_t k = 0; k < kChunk; k++) {
                page[COLS_HEAD + k] = k < nk ? colw[k] : 0u;
            }
            cb_push_back(cb_cols, 1);
            for (uint32_t grp = 0; grp < Skt; grp++) {
                G::wait(grp);
                cb_push_back(cb_kv_rm, 32);
            }
        }
    }
}
