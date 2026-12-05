// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Attention worker reader. Reads the users' positions from the token state; per attention layer a (copy
// c = a % copies) and user u (its own KV cache):
//   chunk worker: reads its chunk of copy c's KV cache (complete position tiles; see attn_common.hpp) in
//     blocks of chunk_max tiles;
//   tail core: prefetches copy c's k | v row of the position tile holding the position and the
//     layer's k norm weight, waits for the streamers' projection row and places k and v into row 0 of
//     cb_kraw / cb_vraw;
// then releases the leader's multicast q and global row max, and a group head's children's partials,
// to compute.
//
// Runtime args: 0 role (1 chunk worker, 2 tail core), 1 chunk worker index, 2 k cache address,
// 3 v cache address, 4 per-copy stride (bytes per bank), 5 children, 6 optional timeline buffer
// (0 = off; per layer 4 wall-clock words: [0] KV read, [1] q arrived, [2] M arrived), 7 token state
// address, 8 rope offset in it, then (tail core) 9 row buffer address, 10 k norm weight address (DRAM,
// [copies][Dt] bf16 tiles), then (paged KV, attn_paged.hpp; arg 9 on a chunk worker, 11 on the tail core) the
// page table address. Paged: 2 / 3 are the K / V pools and 4 is 0.
// Rows mode (active_rows.hpp): only the active users run (iteration i = layer * n + k for the k-th of the n);
// the active mask goes to the writer and compute in word `batch` of the cb_ntiles page.
// R4.1b (kQsa, attn_common.hpp): 2 = 3 = the [V | K] row tensor (a kQsaRow page per row), 4 = the rows per layer copy; position
// tile t of copy c is rows c * (4) + 32 t ..; its rows' halves go row-major into cb_vrm / cb_krm, which compute tilizes.
// R4.1b-2 (kQsa, the tail core): 11 the raw-key ring ([copies * 32, 128] bf16 tiles), 12 the compressed cache ([copies * T * 32, 128]
// bf16 tiles), 13 T (its tile rows per copy), 14 the (1 + w_ik) tiles ([copies * kIt], rows replicated); per layer the ring, the
// compressed tile row of block P / 4 and the weight, then (with k / v) the raw index key's row into cb_ikraw.
// R4.2a (kQsa, a chunk worker): 9 the compressed cache, 10 T; after q its share of the compressed tile rows 0 .. (P / 4) / 32 - 1
// (contiguous, in order) into cb_comp for the scores (the tail core scores row (P / 4) / 32 from its updated copy).

#include "api/dataflow/dataflow_api.h"
#include "attn_common.hpp"
#include "qsa_xchg.hpp"
#include "attn_paged.hpp"
#include "active_rows.hpp"
#include "attn_rows.hpp"
#include "r7_trace.hpp"  // (R7.1 incident 2: the watcher hang probe)

using namespace resident_attn;

static_assert(!kQsa || !kv_paged, "R4.1b: the demo's contiguous rows");

namespace {

FORCE_INLINE uint32_t cb_base(uint32_t cb) {
    auto& iface = get_local_cb_interface(cb);
    return iface.fifo_limit - iface.fifo_size;
}

FORCE_INLINE void push_resident(uint32_t cb, uint32_t n) {
    cb_reserve_back(cb, n);
    cb_push_back(cb, n);
}

// (row groups: the tail core reads its k / v rows from the leader's row buffer, which it has no copy of)
uint32_t rows_x = 0, rows_y = 0;
FORCE_INLINE uint64_t row_noc(uint32_t addr) {
    return groups > 1 ? get_noc_addr(rows_x, rows_y, addr) : get_noc_addr(addr);
}

// copy a user's face rows of a batch x 32 tile (src: its face 0 row) into row `row` of a 32x32 bf16 tile
FORCE_INLINE void place_row(uint32_t src, uint32_t tile, uint32_t row) {
    noc_async_read(row_noc(src), tile + row_offset(row), kFaceRow);
    noc_async_read(row_noc(src + batch * kFaceRow), tile + kFace + row_offset(row), kFaceRow);
}

FORCE_INLINE void place_row0(uint32_t src, uint32_t tile) { place_row(src, tile, 0); }

// a bf16 32x32 tile with `on` where one(row, col) holds and `off` elsewhere
FORCE_INLINE void fill_bf16(uint32_t addr, bool (*one)(uint32_t, uint32_t), uint16_t on, uint16_t off) {
    volatile tt_l1_ptr uint16_t* m = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr);
    for (uint32_t row = 0; row < 32; row++) {
        for (uint32_t col = 0; col < 32; col++) {
            m[((row / 16) * 2 + col / 16) * 256 + (row % 16) * 16 + col % 16] = one(row, col) ? on : off;
        }
    }
}

// R4.3e: a bf16 tile whose 32 rows are all alike — column c on (c >> col_bits) & 1 — as word stores (fill_bf16 takes ~1,000 calls)
FORCE_INLINE void fill_cols_bf16(uint32_t addr, uint32_t col_bits, uint16_t on, uint16_t off) {
    uint32_t row[16];
    for (uint32_t c = 0; c < 16; c++) {
        row[c] = uint32_t((col_bits >> (2 * c)) & 1 ? on : off) | (uint32_t((col_bits >> (2 * c + 1)) & 1 ? on : off) << 16);
    }
    volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t f = 0; f < 4; f++) {  // (faces: rows 0-15 / 16-31 by f / 2, columns 0-15 / 16-31 by f % 2; 16 rows of 8 words)
        for (uint32_t r = 0; r < 16; r++) {
            for (uint32_t c = 0; c < 8; c++) {
                m[f * 128 + r * 8 + c] = row[(f & 1) * 8 + c];
            }
        }
    }
}

uint32_t tail_r;
uint32_t tail_u;  // (kTailBatched: the user whose placement matrix is being filled)
uint32_t qsa_r;   // (R4.1b-2: the ring's / the compressed tile's row being filled)

}  // namespace

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t w = get_arg_val<uint32_t>(1);
    const uint32_t k_cache = get_arg_val<uint32_t>(2);
    const uint32_t v_cache = get_arg_val<uint32_t>(3);
    const uint32_t copy_stride = get_arg_val<uint32_t>(4);
    const uint32_t children = get_arg_val<uint32_t>(5);
    const uint32_t ts_addr = get_arg_val<uint32_t>(6);
    const uint32_t tok_addr = get_arg_val<uint32_t>(7);
    const uint32_t rope_off = get_arg_val<uint32_t>(8);
    volatile tt_l1_ptr uint32_t* q_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_q));
    volatile tt_l1_ptr uint32_t* M_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_M));
    volatile tt_l1_ptr uint32_t* part_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_part));
    volatile tt_l1_ptr uint32_t* part_sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_part1));
    volatile tt_l1_ptr uint32_t* rows_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rows));
    volatile tt_l1_ptr uint32_t* ts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ts_addr);
    volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    auto mark = [&](uint32_t l, uint32_t i) {
        R7_TRACE(8, l, i);
        if (ts_addr) {
            ts[l * kTsW + i] = *clk;
        }
    };
    push_resident(cb_one, 1);

    // positions -> this core's KV rows per user
    const InterleavedAddrGen<true> tok{
        .bank_base_address = tok_addr, .page_size = rope_off + 3 * batch * groups * kTile};
    cb_reserve_back(cb_ntiles, 1);
    const uint32_t scratch = get_write_ptr(cb_ntiles);
    noc_async_read(tok.get_noc_addr(0), scratch, rows_mode ? kTokHeadBytes : 4 * (1 + batch));
    // (row groups: the users' positions are the token state's positions region, staged past the -inf rows)
    // (verify rows: past the -inf rows of a 24-row pass, kMRows0 = 512)
    constexpr uint32_t kPosScratch = kVRows ? 768 : 512;
    if constexpr (groups > 1) {
        noc_async_read(tok.get_noc_addr(0, tok_pos_off), scratch + kPosScratch, (4 * kRows + 31) & ~31u);
    }
    noc_async_read_barrier();
    // (verify rows: a bit per pass, attn_common.hpp)
    const uint32_t mask =
        pass_mask(rows_mode ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[kTokActive] : ~0u);
    const ActiveRows<kUsers> act(mask);
    Chunk chs[kRows];
    uint32_t tail_rs[kRows], tps[kRows];
    // (kTails: whether this tail core takes row u — by its active index)
    bool takes[kRows];
    for (uint32_t u = 0; u < kRows; u++) {
        takes[u] = kTails == 1;
    }
    for (uint32_t k = 0; kTails > 1 && role >= 2 && k < act.n; k++) {
        takes[act.row[k]] = tail_takes(role, k);
    }
    for (uint32_t u = 0; u < kRows; u++) {
        const uint32_t pos = groups == 1 ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[1 + u]
                                         : reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + kPosScratch)[u];
        const uint32_t tp = pos / 32;
        tps[u] = tp;
        tail_rs[u] = pos % 32;
        chs[u] = role >= 2 ? (takes[u] ? Chunk{tp, 1, 1} : Chunk{0, 1, 0}) : chunk_of(w, tp);
    }
    // packed: every pass takes the tiles below its user's row 0's; the tail core that tile and the next one if a row
    // of the user reaches it
    // (user v's rows v kVR .. v kVR + kVR - 1; pass u is user u / kPPU's)
    auto n_tail_of = [&](uint32_t v) -> uint32_t { return packed && tps[v * kVR + kVR - 1] != tps[v * kVR] ? 2 : 1; };
    for (uint32_t u = 0; packed && u < kUsers; u++) {
        const uint32_t r0 = (u / kPPU) * kVR;
        chs[u] = role == 2 ? Chunk{tps[r0], 1, n_tail_of(u / kPPU)} : chunk_of(w, tps[r0]);
    }
    if constexpr (kv_paged) {
        // the pages of this core's tiles (the writer's tail pages too: it reads them after the cb_ntiles push)
        const uint32_t pt_addr = get_arg_val<uint32_t>(role >= 2 ? 11 : 9);
        for (uint32_t k = 0; k < act.n; k++) {
            const uint32_t u = act.row[k];
            translate_chunk(pt_addr, kVRows ? (u / kPPU) * kVR : (verify ? 0 : u), u, chs[u], chs[u].n);
        }
    }
    for (uint32_t u = 0; u < kUsers; u++) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[u] = chs[u].n;
    }
    // (R4.2a: this core's compressed tile rows — chunk worker w: its share of rows 0 .. Rw - 1, Rw = (P / 4) / 32; the tail: row Rw
    // when it holds complete blocks — for compute and the writer)
    uint32_t qsa_r0 = 0, qsa_n = 0, qsa_prev = 0;
    bool qsa_sp = false;
    // (P1 2b step 1, a verify's tail: the pops of cb_ringout so far, the tail writer's — one per row, each after that row's ring and
    // compressed tile row are written back (attn_worker_writer.cpp qsa_ring_comp). A stream register kept across launches: counted from
    // its value now, before this kernel's first cb_ring push, so before any pop of this launch)
    volatile uint32_t* const ring_acked = get_cb_tiles_acked_ptr(cb_ringout);
    const uint32_t ring_acked0 = kQsa && verify ? *ring_acked : 0;
    if constexpr (kQsa) {
        // (R7.1(b2), a verify of 2 rows: the step's switch from its last row, p + 1; (ii) the tile rows' split from row 0's, p: the
        // chunk workers score the same rows for both, the tail row 0's tile row — row 1's, when it opens the next one, holds no complete
        // block — attn_common.hpp kQsaPrevWord)
        const uint32_t P = tps[batch - 1] * 32 + tail_rs[batch - 1], Rw = ((tps[0] * 32 + tail_rs[0]) / 4) / 32, complete = (P + 1) / 4;
        const bool sp = qsa_sparse(complete);  // (R4.2c: scores and the selection only for a sparse step)
        // (R4.3d: chip-split — chip c's chunk workers take its quarter of the rows 0 .. Rw - 1, the tail row goes to the last chip; the
        // chip index: a chunk worker's arg 12, the tail's 16)
        const bool cs = kQsaCs && complete > qsa_xchg::kCsMinBlocks;
        const uint32_t cs_chip = cs ? get_arg_val<uint32_t>(role >= 2 ? 16 : 12) : 0;
        const uint32_t lo = cs ? cs_chip * Rw / qsa_xchg::kChips : 0;
        const uint32_t cnt = cs ? (cs_chip + 1) * Rw / qsa_xchg::kChips - lo : Rw;
        if (role >= 2) {
            qsa_r0 = Rw;
            qsa_n = sp && complete > 32 * Rw && (!cs || cs_chip + 1 == qsa_xchg::kChips) ? 1 : 0;
        } else {
            qsa_r0 = lo + w * cnt / kChunkWorkers;
            qsa_n = sp ? lo + (w + 1) * cnt / kChunkWorkers - qsa_r0 : 0;
            if (sp) {
                // (R4.2c: its listed blocks instead of a dense chunk — at least 15 a layer: a KV chunk for the writer)
                chs[0] = Chunk{0, 1, 1};
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[0] = 1;
            }
        }
        qsa_sp = sp;
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[kQsaRow0Word] = qsa_r0;
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[kQsaRowsWord] = qsa_n;
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[kQsaCompleteWord] = complete;
        if constexpr (verify) {
            for (uint32_t u = 1; role >= 2 && u < batch; u++) {
                qsa_prev |= (qsa_n > 0 && ((tps[u] * 32 + tail_rs[u]) / 4) / 32 != Rw ? 1u : 0u) << u;
            }
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[kQsaPrevWord] = qsa_prev;
            for (uint32_t u = 0; u < batch; u++) {
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[kQsaRowCompleteWord + u] = (tps[u] * 32 + tail_rs[u] + 1) / 4;
            }
        }
    }
    // (kSkipZeroParts, a group head: per active user the children with KV tiles — chunk worker c: its chunk; a tail:
    // one tile when it takes the user — children are the next workers w + 1 .. w + children)
    static_assert(!kSkipZeroParts || kChildMaskOff + 4 * kUsers <= (groups == 1 ? 640 : 1088), "cb_ntiles page");
    static_assert(groups == 1 || kNegInfOff + kMRows0 <= kPosScratch, "-inf rows overlap the positions");
    for (uint32_t k = 0; kSkipZeroParts && children > 0 && k < act.n; k++) {
        const uint32_t u = act.row[k];
        uint32_t cm = 0;
        for (uint32_t c = 0; c < children; c++) {
            const uint32_t cw = w + 1 + c;
            const bool tiles = cw < kChunkWorkers ? chunk_of(cw, tps[u]).n > 0 : tail_takes(2 + (workers - 1 - cw), k);
            cm |= (tiles ? 1u : 0u) << c;
        }
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + kChildMaskOff)[u] = cm;
    }
    static_assert((kMaskWord + 1) * 4 <= kNegInfOff, "the active mask overlaps the -inf rows");
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[kMaskWord] = mask;
    cb_push_back(cb_ntiles, 1);

    uint32_t rows = 0;
    const InterleavedAddrGenFast<true> kw_dram{
        .bank_base_address = role >= 2 ? get_arg_val<uint32_t>(10) : 0,
        .page_size = kTile,
        .data_format = DataFormat::Float16_b};
    if (role >= 2) {
        rows = get_arg_val<uint32_t>(9);
        if constexpr (groups > 1) {
            // row groups: the leader's row buffer (its address from the leader, its NOC coordinates the last args)
            rows_x = get_arg_val<uint32_t>(12);
            rows_y = get_arg_val<uint32_t>(13);
            volatile tt_l1_ptr uint32_t* raddr =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_raddr));
            while (*raddr == 0) {
                invalidate_l1_cache();
            }
            rows = *raddr;
        }
        for (uint32_t cb : {cb_kraw, cb_vraw}) {
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_base(cb));
            for (uint32_t i = 0; i < Dt * kTile / 4; i++) {
                p[i] = 0;
            }
        }
        if constexpr (packed) {
            // per pass and tail tile j: row (r, h) sees column c up to its row's position; per tail tile j: the
            // placement matrix of the new rows on it (row pos % 32 <- row r) and the rows it keeps
            // (verify rows: masks 2 ug + j per pass ug, placement / keep 4 v + 2 j (+ 1) per user v)
            cb_reserve_back(cb_mask, 2 * kUsers);
            cb_reserve_back(cb_rowsel, 4 * kVUsers);
            volatile tt_l1_ptr uint16_t* m = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_mask));
            volatile tt_l1_ptr uint16_t* sel = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_rowsel));
            for (uint32_t row = 0; row < 32; row++) {
                for (uint32_t col = 0; col < 32; col++) {
                    const uint32_t at = ((row / 16) * 2 + col / 16) * 256 + (row % 16) * 16 + col % 16;
                    for (uint32_t j = 0; j < 2; j++) {
                        for (uint32_t ug = 0; ug < kUsers; ug++) {
                            const uint32_t r0 = (ug / kPPU) * kVR, r = r0 + (ug % kPPU) * group_rows + row / heads;
                            const bool seen = row >= qrows || (tps[r0] + j) * 32 + col <= tps[r] * 32 + tail_rs[r];
                            m[(2 * ug + j) * 1024 + at] = seen ? 0 : 0xff80;
                        }
                        for (uint32_t v = 0; v < kVUsers; v++) {
                            const uint32_t r0 = v * kVR;
                            bool placed = false, kept = true;
                            for (uint32_t r = 0; r < kVR; r++) {
                                const bool here = tps[r0 + r] == tps[r0] + j && tail_rs[r0 + r] == row;
                                placed |= here && col == r;
                                kept &= !here;
                            }
                            sel[(4 * v + 2 * j) * 1024 + at] = placed ? 0x3f80 : 0;
                            sel[(4 * v + 2 * j + 1) * 1024 + at] = kept ? 0x3f80 : 0;
                        }
                    }
                }
            }
            cb_push_back(cb_mask, 2 * kUsers);
            cb_push_back(cb_rowsel, 4 * kVUsers);
            cb_reserve_back(cb_rope, kRopePages);
            noc_async_read(tok.get_noc_addr(0, rope_off), get_write_ptr(cb_rope), 3 * batch * groups * kTile);
            noc_async_read_barrier();
            build_packed_rope(get_write_ptr(cb_rope));
            cb_push_back(cb_rope, kRopePages);
        }
        // per user: causal mask over the tail columns (0 up to r, -inf after); R = ones in row r, 1 - R
        // (R4.2c: a sparse step's tail mask is built per layer from the list)
        const bool resident_mask = !packed && !(kQsa && qsa_sp);
        cb_reserve_back(cb_mask, resident_mask ? kRows : 0);
        cb_reserve_back(cb_rowsel, packed ? 0 : 2 * kRows + (kQsa ? 4 * kRows : 0));
        for (uint32_t u = 0; !packed && u < kRows; u++) {
            tail_r = tail_rs[u];
            if (resident_mask) {
                fill_bf16(
                    get_write_ptr(cb_mask) + u * kTile, [](uint32_t, uint32_t col) { return col <= tail_r; }, 0, 0xff80);
            }
            const uint32_t sel = get_write_ptr(cb_rowsel) + 2 * u * kTile;
            if constexpr (kTailBatched) {
                // P_u: row u of the batched new rows into row r of the tail tile; keep: every other row
                tail_u = u;
                fill_bf16(sel, [](uint32_t row, uint32_t col) { return row == tail_r && col == tail_u; }, 0x3f80, 0);
            } else {
                fill_bf16(sel, [](uint32_t row, uint32_t) { return row == tail_r; }, 0x3f80, 0);
            }
            fill_bf16(sel + kTile, [](uint32_t row, uint32_t) { return row == tail_r; }, 0, 0x3f80);
        }
        if constexpr (kQsa) {
            // (R4.1b-2: R, 1 - R of the ring row P % 4 and of the compressed row (P / 4) % 32, after the users' two; R7.1(b2): per row —
            // the batch-1 form kept as it was, so that its code stays byte for byte)
            if constexpr (kRows == 1) {
                const uint32_t P = tps[0] * 32 + tail_rs[0];
                const uint32_t sel = get_write_ptr(cb_rowsel) + kQsaSel * kTile;
                for (uint32_t j = 0; j < 2; j++) {
                    qsa_r = j == 0 ? P % 4 : (P / 4) % 32;
                    fill_bf16(sel + 2 * j * kTile, [](uint32_t row, uint32_t) { return row == qsa_r; }, 0x3f80, 0);
                    fill_bf16(sel + (2 * j + 1) * kTile, [](uint32_t row, uint32_t) { return row == qsa_r; }, 0, 0x3f80);
                }
            } else {
                for (uint32_t u = 0; u < kRows; u++) {
                    const uint32_t P = tps[u] * 32 + tail_rs[u];
                    const uint32_t sel = get_write_ptr(cb_rowsel) + (kQsaSel + 4 * u) * kTile;
                    for (uint32_t j = 0; j < 2; j++) {
                        qsa_r = j == 0 ? P % 4 : (P / 4) % 32;
                        fill_bf16(sel + 2 * j * kTile, [](uint32_t row, uint32_t) { return row == qsa_r; }, 0x3f80, 0);
                        fill_bf16(sel + (2 * j + 1) * kTile, [](uint32_t row, uint32_t) { return row == qsa_r; }, 0, 0x3f80);
                    }
                }
            }
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_base(cb_ikraw));
            for (uint32_t i = 0; i < kIt * kTile / 4; i++) {
                p[i] = 0;
            }
        }
        if constexpr (!packed) {
            if (resident_mask) {
                cb_push_back(cb_mask, kRows);
            }
            cb_push_back(cb_rowsel, 2 * kRows + (kQsa ? 4 * kRows : 0));
            cb_reserve_back(cb_rope, kRopeTail);
            noc_async_read(
                tok.get_noc_addr(0, rope_off), get_write_ptr(cb_rope), (3 * batch * groups + (kQsa ? 3 * batch : 0)) * kTile);
            noc_async_read_barrier();
            if constexpr (kTailBatched) {
                build_rows_rope(get_write_ptr(cb_rope));
            }
            cb_push_back(cb_rope, kRopeTail);
        }
        push_resident(cb_mean, 1);
        if constexpr (kKRot) {
            push_resident(cb_had, 1);  // (S0-8: HAD's tiles, resident)
        }
    }

    if constexpr (kQsa) {
        // (R4.1b: the staging rows a step never reads — the tail's r .. 31; R4.2c: a chunk worker's past its blocks' rows — zero in
        // every slot: masked rows must be finite, 0 x inf would poison the sums)
        for (uint32_t cb : {role >= 2 ? cb_krm : cb_kvrm, role >= 2 ? cb_vrm : cb_kvrm}) {  // (R4.3b: a chunk worker's cb_kvrm)
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_base(cb));
            for (uint32_t i = 0; i < get_local_cb_interface(cb).fifo_size / 4; i++) {
                p[i] = 0;
            }
        }
    }
    if constexpr (kQsa) {
        // (R4.1b-2 / R4.2a: the scalers — 0.25 (pooling), 1 / 128 (the norm's mean), the score scale 1 / sqrt(128) (bf16 0x3db5))
        cb_reserve_back(cb_qsc, 4);
        fill_bf16(get_write_ptr(cb_qsc), [](uint32_t, uint32_t) { return true; }, 0x3e80, 0x3e80);
        fill_bf16(get_write_ptr(cb_qsc) + kTile, [](uint32_t, uint32_t) { return true; }, 0x3c00, 0x3c00);
        fill_bf16(get_write_ptr(cb_qsc) + 2 * kTile, [](uint32_t, uint32_t) { return true; }, 0x3db5, 0x3db5);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_qsc) + 3 * kTile)[0] = qsa_sp ? 1 : 0;
        cb_push_back(cb_qsc, 4);
    }
    // two_nocs: a chunk worker's KV reads alternate between the NOCs (the other one's counters start here)
    const bool dual = two_nocs && role == 1;
    const uint8_t other_noc = 1 - noc_index;
    if (dual) {
        noc_local_state_init(other_noc);
    }
    // R4.1b-2 (kQsa, the tail core): the ring, the compressed cache, the (1 + w_ik) tiles (bf16 tiles, interleaved)
    const bool qsa_tail = kQsa && role >= 2;
    InterleavedAddrGenFast<true> qsa_ring{
        .bank_base_address = qsa_tail ? get_arg_val<uint32_t>(11) : 0, .page_size = kTile, .data_format = DataFormat::Float16_b};
    // (R4.2a: a chunk worker's compressed cache and T at args 9, 10)
    InterleavedAddrGenFast<true> qsa_comp{
        .bank_base_address = kQsa ? get_arg_val<uint32_t>(qsa_tail ? 12 : 9) : 0,
        .page_size = kTile,
        .data_format = DataFormat::Float16_b};
    const uint32_t qsa_T = kQsa ? get_arg_val<uint32_t>(qsa_tail ? 13 : 10) : 0;
    // (R6, kQsaExt: the copy multiplier of the compressed / ring pages is 0 — each copy its own tensor, bound per layer by qsa_bind)
    const uint32_t qsa_Tc = kQsaExt ? 0 : qsa_T, qsa_kc = kQsaExt ? 0 : kIt;
    const InterleavedAddrGenFast<true> qsa_ikw{
        .bank_base_address = qsa_tail ? get_arg_val<uint32_t>(14) : 0, .page_size = kTile, .data_format = DataFormat::Float16_b};
    // R4.2c: the workers' receive buffer (the leader's broadcasts; list at kSelWList) and its semaphore; arg: 11 a chunk worker's, 15
    // the tail's
    volatile tt_l1_ptr uint32_t* qsa_list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        kQsa ? get_arg_val<uint32_t>(role >= 2 ? 15 : 11) + 4 * kSelWList : 0);
    volatile tt_l1_ptr uint32_t* selw_sem_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_selw));
    // R4.1b (kQsa): rows row0 .. row0 + n - 1 of the [V | K] rows (a kQsaRow page each, interleaved): V halves into a position
    // tile's cb_vrm pages, K halves into its cb_krm pages, row-major (kQsaHalf a row); pushed once read
    InterleavedAddrGen<true> qsa_kv{.bank_base_address = k_cache, .page_size = kQsaRow};
    // (R6, kQsaExt: layer copy c's own tensors from the tables; the host passes copy_stride 0)
    auto qsa_bind = [&](uint32_t c) {
        if constexpr (kQsaExt) {
            qsa_kv.bank_base_address = qsa_ext_kv(c);
            qsa_comp.bank_base_address = qsa_ext_comp(c);
            qsa_ring.bank_base_address = qsa_ext_ring(c);
        }
    };
    auto qsa_rows = [&](uint32_t row0, uint32_t n) {
        cb_reserve_back(cb_krm, Dt);
        cb_reserve_back(cb_vrm, Dt);
        const uint32_t kl = get_write_ptr(cb_krm), vl = get_write_ptr(cb_vrm);
        for (uint32_t r = 0; r < n; r++) {
            const uint8_t noc = dual && (r & 1) ? other_noc : noc_index;
            noc_async_read(qsa_kv.get_noc_addr(row0 + r, 0, noc), vl + r * kQsaHalf, kQsaHalf, noc);
            noc_async_read(qsa_kv.get_noc_addr(row0 + r, kQsaHalf, noc), kl + r * kQsaHalf, kQsaHalf, noc);
        }
    };
    auto qsa_push = [&]() {
        noc_async_read_barrier();
        if (dual) {
            noc_async_read_barrier(other_noc);
        }
        cb_push_back(cb_krm, Dt);
        cb_push_back(cb_vrm, Dt);
    };
    // R4.3b: a chunk worker's position tile — rows row0 + r (r < n) at slots slot(r) — whole [V | K] rows, one read each, into cb_kvrm
    auto kv_tile = [&](uint32_t n, auto row_of) {
        cb_reserve_back(cb_kvrm, 2 * Dt);
        const uint32_t l1 = get_write_ptr(cb_kvrm);
        for (uint32_t r = 0; r < n; r++) {
            const uint8_t noc = dual && (r & 1) ? other_noc : noc_index;
            noc_async_read(qsa_kv.get_noc_addr(row_of(r), 0, noc), l1 + r * kQsaRow, kQsaRow, noc);
        }
        noc_async_read_barrier();
        if (dual) {
            noc_async_read_barrier(other_noc);
        }
        cb_push_back(cb_kvrm, 2 * Dt);
    };
    // (a chunk's tiles from, from + 1, ... of layer copy c: whole position tiles, one at a time)
    auto qsa_tiles = [&](const Chunk& ch, uint32_t c, uint32_t from, uint32_t n) {
        for (uint32_t k = from; k < from + n; k++) {
            const uint32_t row0 = c * copy_stride + (ch.t0 + k * ch.dt) * 32;
            kv_tile(32, [&](uint32_t r) { return row0 + r; });
        }
    };
    // tiles from, from + 1, ... of chunk ch (tile t: row t / banks of bank t % banks; paged: page copy_page +
    // pages[k] of the pool at addr, attn_paged.hpp), one row (kKvRow for K, kVRow for V) each
    auto read_rows = [&](const Chunk& ch,
                         uint32_t addr,
                         uint32_t from,
                         uint32_t n,
                         uint32_t l1,
                         volatile tt_l1_ptr uint32_t* pages,
                         uint32_t copy_page,
                         uint32_t row) {
        for (uint32_t k = from; k < from + n; k++, l1 += row) {
            const uint8_t noc = dual && (k & 1) ? other_noc : noc_index;
            uint64_t src;
            if constexpr (kv_paged) {
                src = page_noc_addr(addr, copy_page + pages[k], noc, row);
            } else {
                const uint32_t t = ch.t0 + k * ch.dt;
                src = get_noc_addr_from_bank_id<true>(t % banks, addr + (t / banks) * row, noc);
            }
            noc_async_read(src, l1, row, noc);
        }
    };

    constexpr uint32_t k0 = 2 * heads * Dt, v0 = k0 + Dt;
    constexpr uint32_t kEarly = (kQsa ? 1 : 2) * chunk_max;  // (a chunk worker's tiles read before q)
    const uint32_t user_stride = verify ? 0 : copies * copy_stride;
    // verify: rows from `cross` on (the first row past row 0's tile) have that tile among their complete tiles;
    // whether this worker's chunk of theirs holds it
    uint32_t cross = batch;
    bool waits_tail = false;
    if constexpr (verify) {
        for (uint32_t u = batch - 1; u > 0; u--) {
            cross = tps[u] != tps[0] ? u : cross;
        }
        waits_tail = !packed && role == 1 && cross < batch && holds(chs[cross], tps[0]);
    }
    const uint32_t n_act = act.n;
    // stage 1 of iteration i: its tail / KV reads and q (role 1: its KV blocks after q); stage 2: M and the children's
    // partials. O-2 runs stage 1 of the layer's next user before stage 2 of this one (the compute's order)
    uint32_t vraw_base = 0;  // (S0-9 plain rows: the tail's cb_vraw tile set of the user / layer, for bfp2_encode_row)
    // R4.3c: this worker's compressed tile rows of layer l's copy, the next ones up to row `upto` of its share (rows qsa_r0 ..), in
    // batches that never cross cb_comp's end (comp_at: the CB position in rows, comp_done: the share's rows read this layer)
    uint32_t comp_at = 0, comp_done = 0, comp_layer = ~0u;
    auto comp_rows = [&](uint32_t l, uint32_t upto) {
        if (comp_layer != l) {
            comp_layer = l;
            comp_done = 0;
        }
        while (comp_done < upto) {
            uint32_t b = upto - comp_done;
            b = b < kCompBatch ? b : kCompBatch;
            b = b < kCompRows - comp_at ? b : kCompRows - comp_at;
            cb_reserve_back(cb_comp, b * kIt);
            const uint32_t l1 = get_write_ptr(cb_comp);
            for (uint32_t r = 0; r < b; r++) {
                const uint32_t row = (l % copies) * qsa_Tc + qsa_r0 + comp_done + r;
                for (uint32_t t = 0; t < kIt; t++) {
                    const uint8_t noc = dual && (t & 1) ? other_noc : noc_index;
                    noc_async_read_page(row * kIt + t, qsa_comp, l1 + (r * kIt + t) * kTile, 0, noc);
                }
            }
            noc_async_read_barrier();
            if (dual) {
                noc_async_read_barrier(other_noc);
            }
            cb_push_back(cb_comp, b * kIt);
            comp_done += b;
            comp_at = (comp_at + b) % kCompRows;
        }
    };
    auto stage1 = [&](uint32_t i, bool rest) {
        if constexpr (kQsaExt) {
            qsa_bind((i / n_act) % copies);
        }
        if (rest) {
            if (kQsa && qsa_sp) {
                // (R4.2c: the layer's block list, the leader's round-3 multicast)
                const uint32_t l = i / n_act;
                // (R7.1(b2)(ii): a verify's row u = act.row[i % n_act] has its own selection, the i-th, and its own position)
                const uint32_t it = verify ? i : l, ur = verify ? act.row[i % n_act] : 0;
                noc_semaphore_wait_min(selw_sem_r, kSelCasts * it + kSelCasts);
                invalidate_l1_cache();
                mark(l, 8);  // (R4.3f: the list in)
                const uint32_t P = tps[ur] * 32 + tail_rs[ur], tail0 = 32 * tps[ur], complete = (P + 1) / 4;
                if (role == 1) {
                    // its listed blocks below the tail tile: eligible entry e to worker e % 31 — the list ascending, the eligible
                    // entries are its first E (R4.3e: worker w's are entries w, w + 31, ..., not a scan of all 512 with a remainder each)
                    uint32_t ids[kTopK / kChunkWorkers + 1], m = 0, E = kTopK;
                    while (E > 0 && 4 * qsa_list[E - 1] >= tail0) {
                        E--;
                    }
                    for (uint32_t e = w; e < E; e += kChunkWorkers) {
                        ids[m++] = qsa_list[e];
                    }
                    const uint32_t nt = (4 * m + 31) / 32;
                    // (R4.3e: the mask — the last tile's valid columns, the tile count — made while the KV reads are in flight)
                    auto mask = [&]() {
                        cb_reserve_back(cb_mask, 2);
                        const uint32_t cols = 4 * m - 32 * (nt - 1);
                        fill_cols_bf16(get_write_ptr(cb_mask), cols >= 32 ? 0xffffffffu : (1u << cols) - 1, 0, 0xff80);
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_mask) + kTile)[0] = nt;
                        cb_push_back(cb_mask, 2);
                    };
                    // (R4.3f: all of its position tiles — at most 3, cb_kvrm holds 3 — read at once, tile t under transaction id t + 1
                    // on both NOCs, and pushed as its reads land: one DRAM latency a layer, not one a tile; 8 blocks a position tile:
                    // row 4 j + r <- row r of block ids[8 t + j])
                    static_assert(kTopK / kChunkWorkers + 1 <= 3 * 8, "R4.3f: a chunk worker's listed blocks fit 3 position tiles");
                    const uint32_t base = (l % copies) * copy_stride, tile_b = 32 * kQsaRow;
                    cb_reserve_back(cb_kvrm, nt * 2 * Dt);
                    const uint32_t lim = get_local_cb_interface(cb_kvrm).fifo_limit, sz = get_local_cb_interface(cb_kvrm).fifo_size;
                    for (uint32_t t = 0; t < nt; t++) {
                        noc_async_read_set_trid(t + 1, noc_index);
                        if (dual) {
                            noc_async_read_set_trid(t + 1, other_noc);
                        }
                        uint32_t l1 = get_write_ptr(cb_kvrm) + t * tile_b;
                        l1 = l1 >= lim ? l1 - sz : l1;
                        const uint32_t rows = 4 * m - 32 * t < 32 ? 4 * m - 32 * t : 32;
                        for (uint32_t r = 0; r < rows; r++) {
                            const uint8_t noc = dual && (r & 1) ? other_noc : noc_index;
                            noc_async_read(
                                qsa_kv.get_noc_addr(base + 4 * ids[8 * t + r / 4] + r % 4, 0, noc), l1 + r * kQsaRow, kQsaRow, noc);
                        }
                    }
                    mask();
                    for (uint32_t t = 0; t < nt; t++) {
                        noc_async_read_barrier_with_trid(t + 1, noc_index);
                        if (dual) {
                            noc_async_read_barrier_with_trid(t + 1, other_noc);
                        }
                        cb_push_back(cb_kvrm, 2 * Dt);
                        if (t == 0) {
                            mark(l, 9);
                        }
                    }
                    noc_async_read_set_trid(0, noc_index);
                    if (dual) {
                        noc_async_read_set_trid(0, other_noc);
                    }
                    mark(l, 7);
                } else {
                    // the tail: its tile's listed blocks — the list's last entries (ascending) — and the open rows 4 complete .. P
                    uint32_t bits = 0;
                    for (uint32_t k = kTopK; k-- > 0 && 4 * qsa_list[k] >= tail0;) {
                        bits |= 0xFu << (4 * qsa_list[k] - tail0);
                    }
                    for (uint32_t p = 4 * complete; p <= P; p++) {
                        bits |= 1u << (p - tail0);
                    }
                    cb_reserve_back(cb_mask, 1);
                    fill_cols_bf16(get_write_ptr(cb_mask), bits, 0, 0xff80);
                    cb_push_back(cb_mask, 1);
                }
                return;
            }
            // (role 1: the user's remaining KV blocks — under O-2 after the previous user's M, as the compute may
            // finish that user before starting this one)
            if (role == 1) {
                const uint32_t l = i / n_act, u = act.row[i % n_act];
                const Chunk& ch = chs[u];
                const uint32_t k_addr = k_cache + u * user_stride + (l % copies) * copy_stride;
                const uint32_t v_addr = v_cache + u * user_stride + (l % copies) * copy_stride;
                volatile tt_l1_ptr uint32_t* pages = kv_paged ? page_list(u) : nullptr;
                const uint32_t copy_page = (l % copies) * kv_copy_pages;
                const uint32_t early = ch.n < kEarly ? ch.n : kEarly;
                for (uint32_t b0 = early; b0 < ch.n; b0 += chunk_max) {
                    const uint32_t nb = ch.n - b0 < chunk_max ? ch.n - b0 : chunk_max;
                    if constexpr (kQsa) {
                        qsa_tiles(ch, l % copies, b0, nb);
                        continue;
                    }
                    cb_reserve_back(cb_k, chunk_max * Dt);
                    cb_reserve_back(cb_v, chunk_max * Dt);
                    read_rows(ch, k_addr, b0, nb, get_write_ptr(cb_k), pages, copy_page, kKvRow);
                    read_rows(ch, v_addr, b0, nb, get_write_ptr(cb_v), pages, copy_page, kVRow);
                    noc_async_read_barrier();
                    if (dual) {
                        noc_async_read_barrier(other_noc);
                    }
                    cb_push_back(cb_k, chunk_max * Dt);
                    cb_push_back(cb_v, chunk_max * Dt);
                }
            }
            return;
        }
        const uint32_t l = i / n_act, ka = i % n_act, u = act.row[ka];
        const Chunk& ch = chs[u];
        const uint32_t k_addr = k_cache + u * user_stride + (l % copies) * copy_stride;
        const uint32_t v_addr = v_cache + u * user_stride + (l % copies) * copy_stride;
        volatile tt_l1_ptr uint32_t* pages = kv_paged ? page_list(u) : nullptr;
        const uint32_t copy_page = (l % copies) * kv_copy_pages;
        // blocks of chunk_max rows; the ring holds two, so a block is read while the previous one is used
        auto read_blocks = [&](uint32_t from, uint32_t to) {
            for (uint32_t b0 = from; b0 < to; b0 += chunk_max) {
                const uint32_t nb = ch.n - b0 < chunk_max ? ch.n - b0 : chunk_max;
                if constexpr (kQsa) {
                    qsa_tiles(ch, l % copies, b0, nb);
                    continue;
                }
                cb_reserve_back(cb_k, chunk_max * Dt);
                cb_reserve_back(cb_v, chunk_max * Dt);
                read_rows(ch, k_addr, b0, nb, get_write_ptr(cb_k), pages, copy_page, kKvRow);
                read_rows(ch, v_addr, b0, nb, get_write_ptr(cb_v), pages, copy_page, kVRow);
                noc_async_read_barrier();
                if (dual) {
                    noc_async_read_barrier(other_noc);
                }
                cb_push_back(cb_k, chunk_max * Dt);
                cb_push_back(cb_v, chunk_max * Dt);
            }
        };
        // the blocks that fit the ring are prefetched before q; the rest need compute to free slots
        // (kQsa: one block — compute tilizes it before it waits for q; cb_k / cb_v hold that one block; R4.2c: none in a sparse step)
        const uint32_t early = kQsa && qsa_sp ? 0 : (ch.n < kEarly ? ch.n : kEarly);
        volatile tt_l1_ptr uint32_t* tail_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_tail));
        if (role == 1) {
            if (waits_tail && u == cross) {
                noc_semaphore_wait_min(tail_sem, l + 1);
            }
            read_blocks(0, early);
        } else if (packed) {
            // once per layer: the tail tiles, the k norm weight and every row's k / v (rows 0 .. batch - 1)
            // (verify rows: per user, at its first pass; its rows in its group's block of the row buffer)
            const uint32_t n_tail = n_tail_of(u / kPPU);
            if (u % kPPU == 0) {
                cb_reserve_back(cb_tail8, tail_pages(n_tail) * Dt);
                cb_reserve_back(cb_tail8v, tail_pages(n_tail) * Dt);
                read_rows(ch, k_addr, 0, n_tail, get_write_ptr(cb_tail8), pages, copy_page, kKvRow);
                read_rows(ch, v_addr, 0, n_tail, get_write_ptr(cb_tail8v), pages, copy_page, kVRow);
                cb_reserve_back(cb_kw, Dt);
                for (uint32_t d = 0; d < Dt; d++) {
                    noc_async_read_page((l % copies) * Dt + d, kw_dram, get_write_ptr(cb_kw) + d * kTile);
                }
                noc_async_read_barrier();
                cb_push_back(cb_tail8, tail_pages(n_tail) * Dt);
                cb_push_back(cb_tail8v, tail_pages(n_tail) * Dt);
                cb_push_back(cb_kw, Dt);
                noc_semaphore_wait_min(rows_sem, num_streamers * (l + 1));
                cb_reserve_back(cb_kraw, Dt);
                cb_reserve_back(cb_vraw, Dt);
                const uint32_t k = get_write_ptr(cb_kraw), v = get_write_ptr(cb_vraw);
                // (user u / kPPU's kVR rows: in group (its first row) / batch, from row (its first row) % batch)
                const uint32_t vr0 = (u / kPPU) * kVR;
                const uint32_t grows = rows + (vr0 / batch) * row_tiles * kRowTile;
                for (uint32_t r = 0; r < kVR; r++) {
                    for (uint32_t d = 0; d < Dt; d++) {
                        place_row(grows + (k0 + d) * kRowTile + user_offset(vr0 % batch + r), k + d * kTile, r);
                        place_row(grows + (v0 + d) * kRowTile + user_offset(vr0 % batch + r), v + d * kTile, r);
                    }
                }
                noc_async_read_barrier();
                if constexpr (kVBfp2) {
                    // (S0-9: the new v rows onto the Bfp2_b grid, attn_common.hpp rtn_bfp2_tile_row; NOC-written, so
                    // Blackhole's RISC-V L1 cache is invalidated first)
                    invalidate_l1_cache();
                    for (uint32_t r = 0; r < kVR; r++) {
                        for (uint32_t d = 0; d < Dt; d++) {
                            rtn_bfp2_tile_row(v + d * kTile, r);
                        }
                    }
                }
                cb_push_back(cb_kraw, Dt);
                cb_push_back(cb_vraw, Dt);
            }
        } else {
            // (kTails: only for the users this tail takes; the others run as a chunk worker without a chunk)
            const bool mine = takes[u];
            // (R4.1b-2: the ring, the compressed tile row of block P / 4, the (1 + w_ik) tiles of the copy — read; pushed below, after
            // the barrier, or here for a verify's later row)
            auto index_reads = [&]() {
                const uint32_t c = l % copies, P = ch.t0 * 32 + tail_rs[u];
                cb_reserve_back(cb_ring, kIt);
                cb_reserve_back(cb_comp, kIt);
                cb_reserve_back(cb_ikw, kIt);
                for (uint32_t j = 0; j < kIt; j++) {
                    noc_async_read_page(c * qsa_kc + j, qsa_ring, get_write_ptr(cb_ring) + j * kTile);
                    noc_async_read_page((c * qsa_Tc + (P / 4) / 32) * kIt + j, qsa_comp, get_write_ptr(cb_comp) + j * kTile);
                    noc_async_read_page(c * kIt + j, qsa_ikw, get_write_ptr(cb_ikw) + j * kTile);
                }
            };
            auto index_push = [&]() {
                cb_push_back(cb_ring, kIt);
                cb_push_back(cb_comp, kIt);
                cb_push_back(cb_ikw, kIt);
                if constexpr (verify) {
                    if ((qsa_prev >> u) & 1) {
                        // (R7.1(b2)(ii): this row opens the next tile row — it scores row 0's, final in DRAM since row 0's
                        // write-back, in a second cb_comp set after the upkeep's)
                        cb_reserve_back(cb_comp, kIt);
                        for (uint32_t j = 0; j < kIt; j++) {
                            noc_async_read_page(((l % copies) * qsa_Tc + qsa_r0) * kIt + j, qsa_comp, get_write_ptr(cb_comp) + j * kTile);
                        }
                        noc_async_read_barrier();
                        cb_push_back(cb_comp, kIt);
                    }
                }
            };
            bool index_early = false;
            // the user's tail of this copy was written back by its previous use (verify: by row u - 1, same tile)
            if (!mine) {
            } else if (verify && u > 0 && (kQsa || tps[u] == tps[u - 1])) {
                if constexpr (kQsa) {
                    // (R7.1(b2): with the indexer, row u needs row u - 1's ring and compressed row in DRAM — in the next tile too. P1 2b
                    // step 1: those first, once written back — qsa_ring_comp's barrier, then its pop of cb_ringout: i of them, kIt pages
                    // each, before this row — while row u - 1's attention runs; the tail rows, with row u - 1's new row, below after its
                    // whole write-back as before. The same DRAM bytes as reading them after it)
                    while (static_cast<uint16_t>(*ring_acked - ring_acked0 - kIt * i) >= 0x8000) {
                    }
                    index_reads();
                    noc_async_read_barrier();
                    index_push();
                    index_early = true;
                }
                noc_semaphore_wait_min(tail_sem, i);
            } else if (l >= copies) {
                noc_semaphore_wait_min(tail_sem, i - copies * n_act + 1);
            }
            if (mine && kQsa) {
                // (R4.1b: the tail tile's rows below the position; its staging rows r .. 31 stay zero)
                qsa_rows((l % copies) * copy_stride + ch.t0 * 32, tail_rs[u]);
                if (!index_early) {
                    index_reads();
                }
            } else if (mine) {
                cb_reserve_back(cb_tail8, Dt);
                cb_reserve_back(cb_tail8v, Dt);
                read_rows(ch, k_addr, 0, 1, get_write_ptr(cb_tail8), pages, copy_page, kKvRow);
                read_rows(ch, v_addr, 0, 1, get_write_ptr(cb_tail8v), pages, copy_page, kVRow);
            }
            // (kTailBatched: the k norm weight and every user's new rows once per layer)
            const bool per_user = !kTailBatched || ka == 0;
            if (per_user) {
                cb_reserve_back(cb_kw, Dt);
                for (uint32_t d = 0; d < Dt; d++) {
                    noc_async_read_page((l % copies) * Dt + d, kw_dram, get_write_ptr(cb_kw) + d * kTile);
                }
            }
            noc_async_read_barrier();
            if (mine && kQsa) {
                qsa_push();
                if (!index_early) {
                    index_push();
                }
            } else if (mine) {
                cb_push_back(cb_tail8, Dt);
                cb_push_back(cb_tail8v, Dt);
            }
            if (per_user) {
                cb_push_back(cb_kw, Dt);
            }
            if (ka == 0) {
                noc_semaphore_wait_min(rows_sem, num_streamers * (l + 1));
            }
            if constexpr (kTailBatched) {
                if (ka == 0) {
                    // every active user's k / v row into row uu (its global row) of one tile set
                    cb_reserve_back(cb_kraw, Dt);
                    cb_reserve_back(cb_vraw, Dt);
                    const uint32_t k = get_write_ptr(cb_kraw), v = get_write_ptr(cb_vraw);
                    for (uint32_t a2 = 0; a2 < n_act; a2++) {
                        const uint32_t uu = act.row[a2];
                        const uint32_t grows = rows + (uu / batch) * row_tiles * kRowTile;
                        for (uint32_t d = 0; d < Dt; d++) {
                            place_row(grows + (k0 + d) * kRowTile + user_offset(uu % batch), k + d * kTile, uu);
                            place_row(grows + (v0 + d) * kRowTile + user_offset(uu % batch), v + d * kTile, uu);
                        }
                    }
                    noc_async_read_barrier();
                    vraw_base = v;
                    cb_push_back(cb_kraw, Dt);
                    cb_push_back(cb_vraw, Dt);
                }
            } else {
                cb_reserve_back(cb_kraw, Dt);
                cb_reserve_back(cb_vraw, Dt);
                const uint32_t k = get_write_ptr(cb_kraw), v = get_write_ptr(cb_vraw);
                // (row groups: user u's rows in block u / batch of the row buffer, row u % batch)
                const uint32_t grows = rows + (u / batch) * row_tiles * kRowTile;
                for (uint32_t d = 0; d < Dt; d++) {
                    place_row0(grows + (k0 + d) * kRowTile + user_offset(u % batch), k + d * kTile);
                    place_row0(grows + (v0 + d) * kRowTile + user_offset(u % batch), v + d * kTile);
                }
                if constexpr (kQsa) {
                    // (R4.1b-2: the raw index key, the projection row's tiles v0 + Dt + kIqT .. (after the 4 index query heads))
                    cb_reserve_back(cb_ikraw, kIt);
                    for (uint32_t d = 0; d < kIt; d++) {
                        place_row0(grows + (v0 + Dt + kIqT + d) * kRowTile + user_offset(u % batch), get_write_ptr(cb_ikraw) + d * kTile);
                    }
                }
                noc_async_read_barrier();
                vraw_base = v;
                if constexpr (kQsa) {
                    cb_push_back(cb_ikraw, kIt);
                }
                if constexpr (kVBfp2 && verify) {
                    invalidate_l1_cache();
                    for (uint32_t d = 0; d < Dt; d++) {
                        rtn_bfp2_tile_row(v + d * kTile, 0);
                    }
                }
                cb_push_back(cb_kraw, Dt);
                cb_push_back(cb_vraw, Dt);
            }
        }
        if constexpr (kVBfp2 && !packed && !verify) {
            if (role >= 2) {
                // (S0-9 plain rows: the user's new v row encoded for the writer's write-back, before the wait for q;
                // the row stays in cb_vraw until this reader's next reservation; NOC-written, the cache invalidated)
                cb_reserve_back(cb_venc, 1);
                invalidate_l1_cache();
                bfp2_encode_row(vraw_base, kTailBatched ? u : 0, get_write_ptr(cb_venc));
                cb_push_back(cb_venc, 1);
            }
        }
        mark(l, 0);
        if (kQsa && role == 1) {
            comp_rows(l, qsa_n < kCompRows ? qsa_n : kCompRows);  // (R4.3c: while q is made)
        }
        noc_semaphore_wait_min(q_sem, i + 1);
        mark(l, 1);
        push_resident(cb_q, kQT);
        if (kQsa && role == 1) {
            comp_rows(l, qsa_n);  // (R4.3c: the rest of the layer's compressed rows)
            mark(l, 4);
        }
    };
    auto stage2 = [&](uint32_t i) {
        const uint32_t l = i / n_act;
        noc_semaphore_wait_min(M_sem, i + 1);
        mark(l, 2);
        push_resident(cb_M, 1);
        if (children > 0) {
            if constexpr (kAttnPipe) {
                noc_semaphore_wait_min((i & 1) ? part_sem1 : part_sem, children * parity_count(i));
            } else {
                noc_semaphore_wait_min(part_sem, children * (i + 1));
            }
            push_resident(cb_parts, fanin * kPart);
        }
    };
    if constexpr (kAttnPipe) {
        // (stage1(k) up to q, stage2(k - 1), then k's remaining blocks: the compute may finish k - 1 before starting k;
        // one call site per stage)
        for (uint32_t l = 0; l < layers && n_act > 0; l++) {
            for (uint32_t k = 0; k <= n_act; k++) {
                for (uint32_t step = 0; step < 3; step++) {
                    if (k < n_act && step != 1) {
                        stage1(l * n_act + k, step == 2);
                    }
                    if (k > 0 && step == 1) {
                        stage2(l * n_act + k - 1);
                    }
                }
            }
        }
    } else {
        for (uint32_t i = 0; i < layers * n_act; i++) {
            if constexpr (kQsa && verify) {
                comp_layer = ~0u;  // (R7.1(b2)(ii): each row of a verify scores this worker's compressed tile rows again)
            }
            for (uint32_t step = 0; step < 3; step++) {
                if (step < 2) {
                    stage1(i, step == 1);
                } else {
                    stage2(i);
                }
            }
        }
    }
}
