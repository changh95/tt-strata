// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Attention worker writer: per layer and user, sends this core's row max (rows 0..heads-1 of column 0) to the
// leader, then its partial (a group head: its partial plus its children's) to slot `slot` of its
// parent's cb_parts (the leader or a group head), top two faces of each tile only. A parent's cb_parts
// address arrives in this core's sem_addr; a group head sends its own to its children at start. The
// tail core then writes the updated tail k | v tiles back to the set's DRAM cache (off the critical path).
//
// A worker without a chunk sends -inf as its row max, once q of the layer has arrived, and its zero
// partial once M has: its compute makes the zero partial on the math and pack threads alone, so nothing
// else orders it after the layer's q and M.
//
// Runtime args: 0 role (1 chunk worker, 2 tail core), 1 row-max slot index w, 2 leader x, 3 leader y
// (NOC coordinates), 4 leader row-max slots address, 5 parent x, 6 parent y, 7 slot at the parent,
// 8 children, then children x (x, y), then an optional timeline buffer (0 = off; word [3] of the
// reader's: partial sent), then (tail core) k cache address, v cache address, per-copy stride, token
// state address, then workers - 1 x (x, y) of the chunk workers (verify: see attn_common.hpp). Paged KV
// (attn_paged.hpp): the k / v addresses are the pools, the stride is 0, and the tail tiles' pages come from the
// reader's page lists (ready once cb_ntiles is). Rows mode (active_rows.hpp): only the active users run (the
// reader's mask, word kMaskWord of the cb_ntiles page; row groups: the kUsers users of every group).
// R4.1b (kQsa, attn_common.hpp): the k / v addresses are both the [V | K] row tensor, the stride is the rows per layer copy; the
// tail writes only the new row: row r of the updated tail tiles, [V | K], one kQsaRow page at row (copy) * stride + position.
// R4.1b-2: then the indexer's updated ring (pages c kIt ..) and compressed tile row (pages (c T + (P / 4) / 32) kIt ..), from the
// tail args after the chunk workers' coordinates: the ring, the compressed cache, T.

#include "api/dataflow/dataflow_api.h"
#include "attn_common.hpp"
#include "attn_paged.hpp"
#include "active_rows.hpp"

using namespace resident_attn;

static_assert(!kQsa || !kv_paged, "R4.1b: the demo's contiguous rows");

// R4.1b: row r of Dt bf16 32 x 32 tiles at `tiles` (L1, packer-written) into `row` (Dt x 32 bf16, row-major): per tile its two face
// rows of 16 (faces 0 / 1 for rows < 16, 2 / 3 above)
FORCE_INLINE void qsa_tile_row(uint32_t tiles, uint32_t r, uint32_t row) {
    for (uint32_t d = 0; d < Dt; d++) {
        volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tiles + d * kTile);
        volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row + d * 64);
        const uint32_t base = (r < 16 ? 0 : 256) + (r & 15) * 8;  // (words: a face is 128, a face row 8)
        for (uint32_t i = 0; i < 8; i++) {
            o[i] = t[base + i];
            o[8 + i] = t[base + 128 + i];
        }
    }
}

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t w = get_arg_val<uint32_t>(1);
    const uint32_t lx = get_arg_val<uint32_t>(2);
    const uint32_t ly = get_arg_val<uint32_t>(3);
    const uint64_t m_dst = get_noc_addr(lx, ly, get_arg_val<uint32_t>(4) + w * kMSlot);
    const uint32_t px = get_arg_val<uint32_t>(5);
    const uint32_t py = get_arg_val<uint32_t>(6);
    const uint32_t slot = get_arg_val<uint32_t>(7);
    const uint32_t children = get_arg_val<uint32_t>(8);
    const uint32_t ts_addr = get_arg_val<uint32_t>(9 + 2 * children);
    const uint32_t tail_args = 10 + 2 * children;
    volatile tt_l1_ptr uint32_t* ts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ts_addr);
    volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    {
        auto& parts_iface = get_local_cb_interface(cb_parts);
        const uint32_t parts = parts_iface.fifo_limit - parts_iface.fifo_size;
        for (uint32_t c = 0; c < children; c++) {
            const uint32_t cx = get_arg_val<uint32_t>(9 + 2 * c);
            const uint32_t cy = get_arg_val<uint32_t>(10 + 2 * c);
            noc_inline_dw_write(get_noc_addr(cx, cy, get_semaphore(sem_addr)), parts);
        }
    }
    volatile tt_l1_ptr uint32_t* addr_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_addr));
    while (*addr_sem == 0) {
    }
    const uint32_t part_dst = *addr_sem + slot * kPart * kTile;
    const uint64_t m_sem = get_noc_addr(lx, ly, get_semaphore(sem_m));
    const uint64_t part_sem = get_noc_addr(px, py, get_semaphore(sem_part));
    const uint64_t m_sem1 = get_noc_addr(lx, ly, get_semaphore(sem_m1));        // (O-2: odd iterations)
    const uint64_t part_sem1 = get_noc_addr(px, py, get_semaphore(sem_part1));  // (O-2: odd iterations)
    const uint32_t out_cb = children > 0 ? cb_osum : cb_o;
    volatile tt_l1_ptr uint32_t* q_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_q));
    volatile tt_l1_ptr uint32_t* M_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_M));
    cb_wait_front(cb_ntiles, 1);
    const ActiveRows<kUsers> act(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_ntiles))[kMaskWord]);
    const uint32_t n_act = act.n;
    bool chunk_of_user[kUsers];
    bool multi_block[kUsers];  // (O-2: a chunk worker's user of more than one KV block, see the pipelined loop)
    bool any_chunkless = false;
    for (uint32_t u = 0; u < kUsers; u++) {
        const uint32_t n_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_ntiles))[u];
        chunk_of_user[u] = n_u > 0;
        multi_block[u] = role == 1 && n_u > chunk_max;
        any_chunkless |= !chunk_of_user[u];
    }
    // -inf rows (column 0 of rows 0..heads-1) for a user this worker has no chunk of, next to the counts
    const uint32_t neg_inf = get_read_ptr(cb_ntiles) + kNegInfOff;
    if (any_chunkless) {
        volatile tt_l1_ptr uint16_t* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(neg_inf);
        for (uint32_t i = 0; i < kMRows0 / 2; i++) {
            p[i] = 0xff80;
        }
    }
    uint32_t tail_bank[kRows], tail_row[kRows], tail_pos[kRows];  // (tail_pos: the new row in its tail tile, S0-8)
    uint64_t owner_sem = 0;  // verify: the tail-semaphore of the chunk worker reading row 0's tile for later rows
    uint32_t last = batch;   // verify: the last row on row 0's tile, if a later row starts the next one
    if (role >= 2) {
        const InterleavedAddrGen<true> tok{
            .bank_base_address = get_arg_val<uint32_t>(tail_args + 3), .page_size = 4 * (1 + batch)};
        // (row groups: the users' positions are the token state's positions region)
        if constexpr (groups == 1) {
            noc_async_read(tok.get_noc_addr(0), get_write_ptr(cb_flush), 4 * (1 + batch));
        } else {
            noc_async_read(tok.get_noc_addr(0, tok_pos_off), get_write_ptr(cb_flush), (4 * kRows + 31) & ~31u);
        }
        noc_async_read_barrier();
        for (uint32_t u = 0; u < kRows; u++) {
            const uint32_t pw =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_flush))[(groups == 1 ? 1 : 0) + u];
            const uint32_t tp = pw / 32;
            tail_bank[u] = tp % banks;
            tail_row[u] = tp / banks;
            tail_pos[u] = pw % 32;
        }
        if constexpr (verify && !packed) {
            const uint32_t tp0 = tail_row[0] * banks + tail_bank[0];
            for (uint32_t u = 1; u < batch && last == batch; u++) {
                const uint32_t tp = tail_row[u] * banks + tail_bank[u];
                if (tp != tp0) {
                    // chunk_of's worker for row 0's tile among the complete tiles of row u (and the rows after it)
                    const uint32_t owner = owner_of(tp0, tp);
                    owner_sem = get_noc_addr(
                        get_arg_val<uint32_t>(tail_args + 4 + 2 * owner),
                        get_arg_val<uint32_t>(tail_args + 5 + 2 * owner),
                        get_semaphore(sem_tail));
                    last = u - 1;
                }
            }
        }
    }
    // packed: the tail tiles (row 0's tile, and the next one if a row reaches it; verify rows: per user gr, its rows
    // gr * batch ..)
    auto tile_of = [&](uint32_t r) { return tail_row[r] * banks + tail_bank[r]; };
    auto n_tail_of = [&](uint32_t v) -> uint32_t {  // (user v's rows v kVR ..)
        return packed && role == 2 && tile_of(v * kVR + kVR - 1) != tile_of(v * kVR) ? 2 : 1;
    };
    // per iteration: the row max (and the S0-8 hop), then the partial and the tail's write-back; O-2 sends the next
    // user's row max before this user's partial (the compute takes them in that order)
    // (O-2's plain write-back: the tail tiles go out over the other NOC — the tail reader issues no writes, so this
    // writer owns that NOC's write counters — and their completion (barrier, pops, sem_tail) waits for the next user's
    // write-back of the same layer instead of stalling this one; the layer's last user completes at once, so nothing
    // pending crosses a layer, where the reader waits for the copies' earlier write-backs. cb_flush / cb_flushv hold
    // two users' tiles then.)
    constexpr bool kDeferWb = kAttnPipe;
    constexpr uint8_t wb_noc = kDeferWb ? 1 - noc_index : noc_index;
    if (kDeferWb && role >= 2) {
        noc_local_state_init(wb_noc);
    }
    uint32_t wb_pending = 0;  // (i + 1 of the write-back in flight, 0: none)
    bool wb_owner = false;
    auto finish_wb = [&]() {
        noc_async_write_barrier(wb_noc);
        cb_pop_front(cb_flush, Dt);
        cb_pop_front(cb_flushv, Dt);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_tail)) = wb_pending;
        if (wb_owner) {
            noc_semaphore_inc(owner_sem, 1);
        }
        wb_pending = 0;
    };
    // R4.1b-2 / R4.2a (kQsa), before the row max: the tail writes back the ring and the compressed tile row its compute updated
    // (whole, before q — the open block's row is final in DRAM before the next layer of the copy reads it); every core then writes its
    // block-score tiles to the debug buffer (0: none): tile row j of copy c at page c T + j. Args: a chunk worker tail_args + 0 / 1 =
    // the debug buffer, T; the tail after the ring, the compressed cache and T: the debug buffer.
    const uint32_t qsa_ia = tail_args + 4 + 2 * (workers - 1);
    const uint32_t qsa_r0 = kQsa ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_ntiles))[kQsaRow0Word] : 0;
    const uint32_t qsa_n = kQsa ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_ntiles))[kQsaRowsWord] : 0;
    // R4.2b (kQsa, attn_common.hpp kTopK): a participant of the selection — slot w (a chunk worker) or kSelSlots - 1 (the tail);
    // args after the debug buffer (and T): the leader's selection buffer, the workers' receive buffer
    const uint32_t qsa_complete = kQsa ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_ntiles))[kQsaCompleteWord] : 0;
    const uint32_t sel_slot = role >= 2 ? kSelSlots - 1 : w;
    const uint32_t sel_a = role >= 2 ? qsa_ia + 4 : tail_args + 2;
    const uint32_t sel_lead = kQsa ? get_arg_val<uint32_t>(sel_a) : 0;
    volatile tt_l1_ptr uint32_t* sel_msg =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kQsa ? get_arg_val<uint32_t>(sel_a + 1) : 0);
    volatile tt_l1_ptr uint32_t* sel_hist = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        kQsa ? get_local_cb_interface(cb_selbuf).fifo_limit - get_local_cb_interface(cb_selbuf).fifo_size : 0);
    volatile tt_l1_ptr uint16_t* sel_sc = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sel_hist + kSelBufScores);
    volatile tt_l1_ptr uint32_t* selw_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_selw));
    // (P1 R7 (c): this slot's own sem_sel — on a worker it counts the 32 pieces of the slots' round-2 counts it sums, attn_common.hpp)
    volatile tt_l1_ptr uint32_t* own_sel_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_sel));
    uint32_t sel_it = 0;
    // R4.3e (attn_common.hpp kSelBufH2 ..): the scratch's histograms, chains, touched bins and bitmap; zero (and no chains) at the
    // start, each kept so after a layer by resetting only what it touched
    uint32_t* const h1 = const_cast<uint32_t*>(sel_hist);
    uint32_t* const h2 = h1 + kSelBufH2;
    uint16_t* const sel_last = reinterpret_cast<uint16_t*>(h1 + kSelBufLast);
    uint8_t* const t1 = reinterpret_cast<uint8_t*>(h1 + kSelBufT1);
    uint8_t* const t2 = reinterpret_cast<uint8_t*>(h1 + kSelBufT2);
    uint16_t* const nx = const_cast<uint16_t*>(sel_sc) + 32 * qsa_n;
    uint32_t* const bits = h1 + kSelBufScores + 32 * qsa_n;
    uint32_t n1 = 0, n2 = 0;
    if constexpr (kQsa) {
        for (uint32_t b = 0; b < kBins; b++) {
            h1[b] = 0;
            h2[b] = 0;
            sel_last[b] = kSelNone;
        }
        for (uint32_t j = 0; j < qsa_n; j++) {
            bits[j] = 0;
        }
    }
    // (score k of this participant, its bf16 bits s: into the round-1 histogram and its bin's chain)
    auto sel_add = [&](uint32_t k, uint32_t s) {
        const uint32_t b = s >> 8, c = h1[b];
        if (c == 0) {
            t1[n1++] = b;
        }
        h1[b] = c + 1;
        nx[k] = sel_last[b];
        sel_last[b] = k;
    };
#ifdef RESIDENT_QSA_SEL_TS
    // (P1 R7 (c), a debug build — model.py RESIDENT_QSA_SEL_TS=1: the selection rounds' marks of layer sel_l, [11] B1 in, [12] this
    // slot's round-2 counts sent, [13] T in; [14] its bins' totals sent; r2_check qsa_timeline)
    uint32_t sel_l = 0;
#define QSA_SEL_MARK(i)                        \
    if (ts_addr) {                             \
        ts[sel_l * kTsW + (i)] = *clk;         \
    }
#else
#define QSA_SEL_MARK(i)
#endif
    auto qsa_select = [&](uint32_t it, uint32_t block0, uint32_t valid) {
        const uint64_t lead_sem = get_noc_addr(lx, ly, get_semaphore(sem_sel));
        const uint64_t lead_slot = get_noc_addr(lx, ly, sel_lead + 4 * (kSelHist + sel_slot * kSlotW));
        // (R4.3a: this RISC's own scratch, read and written plainly — only the leader's message is NOC-written)
        uint32_t* out = h1 + kSelBufIds;  // (the sparse message, kSlotW words)
        const uint16_t* sc = const_cast<const uint16_t*>(sel_sc);
        // (the touched bins' counts — in touch order; the leader's sums do not depend on it — after `at` header words; to the leader)
        auto post = [&](uint32_t words) {
            noc_async_write(reinterpret_cast<uint32_t>(out), lead_slot, (4 * words + 15) & ~15u);
            noc_async_write_barrier();
            noc_semaphore_inc(lead_sem, 1);
        };
        auto send = [&](const uint8_t* t, uint32_t n, const uint32_t* h, uint32_t at) {
            for (uint32_t i = 0; i < n; i++) {
                out[at + i] = (uint32_t(t[i]) << 16) | h[t[i]];
            }
            out[0] = n;
            post(at + n);
        };
        // round 1: the high bytes (the histogram is already built)
        send(t1, n1, h1, 1);
        noc_semaphore_wait_min(selw_sem, kSelCasts * it + 1);
        invalidate_l1_cache();
        const uint32_t B1 = sel_msg[kMsgB1];
        QSA_SEL_MARK(11)
        // round 2: the count above B1 (from the histogram), the low bytes of bin B1's chain
        uint32_t gt1 = 0;
        for (uint32_t i = 0; i < n1; i++) {
            gt1 += t1[i] > B1 ? h1[t1[i]] : 0;
        }
        for (uint32_t k = sel_last[B1]; k != kSelNone; k = nx[k]) {
            const uint32_t lo = sc[k] & 0xff, c = h2[lo];
            if (c == 0) {
                t2[n2++] = lo;
            }
            h2[lo] = c + 1;
        }
        // (P1 R7 (c): dense — the slot's suffix counts S(b), its blocks of bin B1 with a low byte >= b, as 16-bit pairs from word
        // kSelSuf: S(2 i) | S(2 i + 1) << 16; a slot holds at most 32 x 67 blocks (262,144 positions over 31 chunk workers), so a
        // count fits 16 bits)
        out[1] = gt1;
        uint32_t s_ = 0;
        for (uint32_t i = kBins / 2; i-- > 0;) {
            const uint32_t hi = s_ + h2[2 * i + 1];
            s_ = hi + h2[2 * i];
            out[kSelSuf + i] = s_ | (hi << 16);
        }
        post(kSelSuf + kBins / 2);
        QSA_SEL_MARK(12)
        // (R7 (c): the slots' sums by bin, in parallel — piece w of these counts, words kSelSuf + 4 w .. + 3 (bins 8 w .. 8 w + 7), to
        // slot w at 16 B x this slot in its receive area (NOC writes; args sel_a + 2 + w: slot w's NOC x | y << 16), all of them, then a
        // count on each slot's own sem_sel; this slot, its 32 pieces in, adds them up and writes the 8 totals into the leader's kSelTot.
        // No NOC reads on this RISC: two_nocs, attn_common.hpp)
        volatile tt_l1_ptr uint32_t* const rd = out + kSelBufRd;  // (NOC-written: read as volatile)
        for (uint32_t w = 0; w < kSelSlots; w++) {
            const uint32_t xy = get_arg_val<uint32_t>(sel_a + 2 + w);
            noc_async_write(reinterpret_cast<uint32_t>(out + kSelSuf + 4 * w),
                            get_noc_addr(xy & 0xffff, xy >> 16, reinterpret_cast<uint32_t>(rd + 4 * sel_slot)), 16);
        }
        noc_async_write_barrier();
        for (uint32_t w = 0; w < kSelSlots; w++) {
            const uint32_t xy = get_arg_val<uint32_t>(sel_a + 2 + w);
            noc_semaphore_inc(get_noc_addr(xy & 0xffff, xy >> 16, get_semaphore(sem_sel)), 1);
        }
        noc_semaphore_wait_min(own_sel_sem, kSelSlots * (it + 1));
        invalidate_l1_cache();
        uint32_t acc[8] = {};
        for (uint32_t v = 0; v < kSelSlots; v++) {
            for (uint32_t j = 0; j < 4; j++) {
                const uint32_t wd = rd[4 * v + j];
                acc[2 * j] += wd & 0xffff;
                acc[2 * j + 1] += wd >> 16;
            }
        }
        uint32_t* const tot8 = out + kSelBufTot;
        for (uint32_t j = 0; j < 8; j++) {
            tot8[j] = acc[j];
        }
        noc_async_write(reinterpret_cast<uint32_t>(tot8), get_noc_addr(lx, ly, sel_lead + 4 * (kSelTot + 8 * sel_slot)), 32);
        noc_async_write_barrier();
        noc_semaphore_inc(lead_sem, 1);
        QSA_SEL_MARK(14)
        noc_semaphore_wait_min(selw_sem, kSelCasts * it + 2);
        invalidate_l1_cache();
        QSA_SEL_MARK(13)
        // round 3: the blocks above T — the bins above B1, bin B1's low bytes above B2 — and the first `quota` at T (the chains run
        // from the highest index down: the slot's other ties at T, the highest ones, are skipped first) into the bitmap; then the
        // bitmap's indices, ascending, into the leader's list at this slot's offset
        const uint32_t T = sel_msg[kMsgT], B2 = T & 0xff;
        const uint32_t quota = sel_msg[kMsgQuota + sel_slot];
        const uint32_t off = sel_msg[kMsgOff + sel_slot];
        for (uint32_t i = 0; i < n1; i++) {
            if (t1[i] > B1) {
                for (uint32_t k = sel_last[t1[i]]; k != kSelNone; k = nx[k]) {
                    bits[k >> 5] |= 1u << (k & 31);
                }
            }
        }
        uint32_t skip = h2[B2] - quota;
        for (uint32_t k = sel_last[B1]; k != kSelNone; k = nx[k]) {
            const uint32_t lo = sc[k] & 0xff;
            if (lo == B2 && skip > 0) {
                skip--;
            } else if (lo >= B2) {
                bits[k >> 5] |= 1u << (k & 31);
            }
        }
        uint32_t m = 0;
        for (uint32_t j = 0; j < (valid + 31) / 32; j++) {
            uint32_t wd = bits[j];
            if (wd == 0) {
                continue;
            }
            bits[j] = 0;
            do {
                const uint32_t e = __builtin_ctz(wd);  // (Zbb ctz on tt-bh)
                noc_inline_dw_write(get_noc_addr(lx, ly, sel_lead + 4 * (kSelList + off + m)), block0 + 32 * j + e);
                m++;
                wd &= wd - 1;
            } while (wd);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(lead_sem, 1);
        // (the next layer's: the touched bins zero again, their chains ended)
        for (uint32_t i = 0; i < n1; i++) {
            h1[t1[i]] = 0;
            sel_last[t1[i]] = kSelNone;
        }
        for (uint32_t i = 0; i < n2; i++) {
            h2[t2[i]] = 0;
        }
        n1 = n2 = 0;
    };
    // the tail: the ring and the compressed tile row its compute updated, written back whole
    auto qsa_ring_comp = [&](uint32_t l, uint32_t u) {
        // (R6, kQsaExt: copy c's own ring and compressed tensors from the table, the copy offsets 0)
        const uint32_t c = kQsaExt ? 0 : l % copies, T = get_arg_val<uint32_t>(qsa_ia + 2);
        const InterleavedAddrGen<true> ring_g{
            .bank_base_address = kQsaExt ? qsa_ext_ring(l % copies) : get_arg_val<uint32_t>(qsa_ia), .page_size = kTile};
        const InterleavedAddrGen<true> comp_g{
            .bank_base_address = kQsaExt ? qsa_ext_comp(l % copies) : get_arg_val<uint32_t>(qsa_ia + 1), .page_size = kTile};
        const uint32_t P = tile_of(u) * 32 + tail_pos[u];
        const uint32_t trow = c * T + (P / 4) / 32;
        cb_wait_front(cb_ringout, kIt);
        cb_wait_front(cb_compout, kIt);
        for (uint32_t j = 0; j < kIt; j++) {
            noc_async_write(get_read_ptr(cb_ringout) + j * kTile, ring_g.get_noc_addr(c * kIt + j), kTile);
            noc_async_write(get_read_ptr(cb_compout) + j * kTile, comp_g.get_noc_addr(trow * kIt + j), kTile);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_ringout, kIt);
        cb_pop_front(cb_compout, kIt);
    };
    auto qsa_head = [&](uint32_t l, uint32_t u) {
        const uint32_t c = l % copies;
        uint32_t dbg = 0, T = 0;
        if (role >= 2) {
            T = get_arg_val<uint32_t>(qsa_ia + 2);
            dbg = get_arg_val<uint32_t>(qsa_ia + 3);
            if (qsa_sparse(qsa_complete)) {
                qsa_ring_comp(l, u);  // (R4.2c: a sparse step's upkeep runs before q; a dense step's after the partial, in rest)
            }
        } else {
            dbg = get_arg_val<uint32_t>(tail_args);
            T = get_arg_val<uint32_t>(tail_args + 1);
        }
        const InterleavedAddrGen<true> dbg_g{.bank_base_address = dbg, .page_size = kTile};
        // (R4.2b: this participant's first block and how many of its blocks are complete)
        const uint32_t block0 = 32 * qsa_r0;
        uint32_t valid = role >= 2 ? (qsa_n ? qsa_complete - block0 : 0) : 32 * qsa_n;
        if constexpr (verify) {
            // (R7.1(b2)(ii): a verify's tail counts row u's own, (p + u + 1) / 4 — the step's word is the last row's)
            if (role >= 2 && qsa_n) {
                valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_ntiles))[kQsaRowCompleteWord + u] - block0;
            }
        }
        for (uint32_t j = qsa_r0; j < qsa_r0 + qsa_n; j++) {
            cb_wait_front(cb_scores, 1);
            // (R4.2b: the tile row's 32 scores — row 0: faces 0 / 1, row 0 — kept for the selection; packer-written; R4.3e: each
            // complete block's also into the histogram and its bin's chain)
            invalidate_l1_cache();
            volatile tt_l1_ptr uint16_t* t = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_read_ptr(cb_scores));
            for (uint32_t e = 0; e < 32; e++) {
                const uint32_t k = (j - qsa_r0) * 32 + e, s_ = t[e < 16 ? e : 256 + e - 16];
                sel_sc[k] = s_;
                if (k < valid) {
                    sel_add(k, s_);
                }
            }
            if (dbg) {
                noc_async_write(get_read_ptr(cb_scores), dbg_g.get_noc_addr(c * T + j), kTile);
                noc_async_write_barrier();
            }
            cb_pop_front(cb_scores, 1);
        }
        if (ts_addr) {
            ts[l * kTsW + 5] = *clk;
        }
        if (qsa_complete > kTopK) {
            // (R4.2b: this participant's part of the top-512 of the layer)
#ifdef RESIDENT_QSA_SEL_TS
            sel_l = l;
#endif
            qsa_select(sel_it++, block0, valid);
            if (ts_addr) {
                ts[l * kTsW + 6] = *clk;
            }
        }
    };
    auto head = [&](uint32_t i) {
        const uint32_t l = i / n_act, u = act.row[i % n_act];
        const bool has_chunk = chunk_of_user[u];
        (void)l;
        if constexpr (kQsa) {
            qsa_head(l, u);
        }
        // (O-2: odd iterations into the leader's second set of m slots, counted by its sem_m1)
        const uint64_t m_dst_i = m_dst + (kAttnPipe ? (i & 1) * workers * kMSlot : 0);
        if constexpr (kKRtn) {
            // (S0-8: the passes whose compute produced new k rows — packed: a user's first pass; batched: the layer's
            // first pass, every active user's row; otherwise every pass, row 0 — copied into cb_knew, which compute
            // waits for before it places them; the stored rows are re-encoded to nearest at the write-back)
            const bool makes_k = role >= 2 && (packed ? u % kPPU == 0 : (kTailBatched ? i % n_act == 0 : true));
            if (makes_k) {
                cb_wait_front(cb_knr, Dt);
                cb_reserve_back(cb_knew, Dt);
                const uint32_t from = get_read_ptr(cb_knr), to = get_write_ptr(cb_knew);
                noc_async_read(get_noc_addr(my_x[noc_index], my_y[noc_index], from), to, Dt * kTile);
                noc_async_read_barrier();
                if constexpr (verify && !packed) {
                    // (a single-user verify — contiguous KV, which S0-8 does not take: chunk workers read row 0's tile
                    // back from DRAM within the step, so its rows are rounded here, before compute places them)
                    for (uint32_t d = 0; d < Dt; d++) {
                        for (uint32_t r = 0; r < kVR; r++) {
                            rtn_bfp4_tile_row(to + d * kTile, r);
                        }
                    }
                }
                cb_push_back(cb_knew, Dt);
                if constexpr (verify && !packed) {
                    cb_pop_front(cb_knr, Dt);
                }
                // (otherwise compute goes on with the unrounded rows at once; cb_knr is kept until the write-back,
                // which re-encodes the stored rows to nearest: patch_bfp4_row)
            }
        }
        // the row max: face 0's rows, then (more than 16 rows) face 2's at 512 in the slot
        if (has_chunk) {
            cb_wait_front(cb_m, 1);
            noc_async_write(get_read_ptr(cb_m), m_dst_i, kMRows0);
            if constexpr (kMRows2 > 0) {
                noc_async_write(get_read_ptr(cb_m) + 2 * kFace, m_dst_i + 512, kMRows2);
            }
        } else {
            noc_semaphore_wait_min(q_sem, i + 1);
            noc_async_write(neg_inf, m_dst_i, kMRows0);
            if constexpr (kMRows2 > 0) {
                noc_async_write(neg_inf, m_dst_i + 512, kMRows2);
            }
        }
        noc_async_write_barrier();
        noc_semaphore_inc(kAttnPipe && (i & 1) ? m_sem1 : m_sem, 1);
        if (kQsa && ts_addr) {
            ts[l * kTsW + 10] = *clk;  // (R4.3f: the row max sent)
        }
        if (has_chunk) {
            cb_pop_front(cb_m, 1);
        }
    };
    auto rest = [&](uint32_t i) {
        const uint32_t l = i / n_act, u = act.row[i % n_act];
        const bool has_chunk = chunk_of_user[u];
        if (!has_chunk) {
            noc_semaphore_wait_min(M_sem, i + 1);
        }
        cb_wait_front(out_cb, kPart);
        const uint32_t src = get_read_ptr(out_cb);
        // (kLeadPipelined: a group head writes iteration i's partial into half i & 1 of the leader's slots; O-2: every
        // node into half i & 1 of its parent's, counted by the parent's sem_part / sem_part1)
        const bool halves = kAttnPipe || (kLeadPipelined && px == lx && py == ly);
        const uint32_t dst0 = part_dst + (halves ? (i & 1) * fanin * kPart * kTile : 0);
        for (uint32_t d = 0; d < kPart; d++) {
            noc_async_write(src + d * kTile, get_noc_addr(px, py, dst0 + d * kTile), kPartBytes);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(kAttnPipe && (i & 1) ? part_sem1 : part_sem, 1);
        cb_pop_front(out_cb, kPart);
        if (ts_addr) {
            ts[l * kTsW + 3] = *clk;
        }
        if (packed && role == 2 && u % kPPU == kPPU - 1) {
            // the layer's tail tiles, once all passes have used them: k of each tile, then v (verify rows: the user's,
            // through its last pass's page list)
            const uint32_t copy_stride = get_arg_val<uint32_t>(tail_args + 2);
            const uint32_t tp0 = tile_of((u / kPPU) * kVR), n_tail = n_tail_of(u / kPPU);
            cb_wait_front(cb_flush, tail_pages(n_tail) * Dt);
            cb_wait_front(cb_flushv, tail_pages(n_tail) * Dt);
            if constexpr (kKRtn) {
                // (S0-8: the user's kVR new k rows — rows 0 .. kVR - 1 of its kept cb_knr copy — re-encoded to nearest
                // in the packed tail tiles, off the critical path, as the plain rows below)
                const uint32_t knr = get_read_ptr(cb_knr), flush = get_read_ptr(cb_flush);
                if constexpr (kKPatch != 0) {
                    invalidate_l1_cache();
                    for (uint32_t r = 0; r < kVR; r++) {
                        const uint32_t R = (u / kPPU) * kVR + r, t = flush + (tile_of(R) - tp0) * kKvRow;
                        for (uint32_t d = 0; d < Dt; d++) {
                            patch_bfp4_row(t + d * kKvTile, tail_pos[R], knr + d * kTile, r, kKPatch == 1);
                        }
                    }
                }
                cb_pop_front(cb_knr, Dt);
            }
            for (uint32_t kv = 0; kv < 2; kv++) {
                // (k from cb_flush in bf8 rows, v from cb_flushv in V's rows: kVRow)
                const uint32_t row = kv == 0 ? kKvRow : kVRow, from = get_read_ptr(kv == 0 ? cb_flush : cb_flushv);
                for (uint32_t j = 0; j < n_tail; j++) {
                    const uint32_t t = tp0 + j;
                    uint64_t dst;
                    if constexpr (kv_paged) {
                        const uint32_t page = (l % copies) * kv_copy_pages + page_list(kVRows ? u : 0)[j];
                        dst = page_noc_addr(get_arg_val<uint32_t>(tail_args + kv), page, noc_index, row);
                    } else {
                        const uint32_t addr =
                            get_arg_val<uint32_t>(tail_args + kv) + (l % copies) * copy_stride + (t / banks) * row;
                        dst = get_noc_addr_from_bank_id<true>(t % banks, addr);
                    }
                    noc_async_write(from + j * row, dst, row);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(cb_flush, tail_pages(n_tail) * Dt);
            cb_pop_front(cb_flushv, tail_pages(n_tail) * Dt);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_tail)) = l + 1;
        }
        if (!packed && role >= 2 && !has_chunk) {
            // (kTails: the other tail's user, nothing to write back)
            if (kDeferWb && wb_pending) {
                finish_wb();
            }
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_tail)) = i + 1;
        }
        if (!packed && role >= 2 && has_chunk) {
            const uint32_t copy_stride = get_arg_val<uint32_t>(tail_args + 2);
            if (kDeferWb && wb_pending) {
                finish_wb();  // (the previous user's tiles: their slots are reused next)
            }
            cb_wait_front(cb_flush, Dt);
            cb_wait_front(cb_flushv, Dt);
            // k from cb_flush in K's rows, v from cb_flushv in V's rows (kVRow), each right after its re-encoding
            auto write_kv = [&](uint32_t kv) {
                const uint32_t row = kv == 0 ? kKvRow : kVRow;
                const uint32_t copy_off = ((verify ? 0 : u) * copies + l % copies) * copy_stride + tail_row[u] * row;
                const uint32_t addr = get_arg_val<uint32_t>(tail_args + kv) + copy_off;
                uint64_t dst;
                if constexpr (kv_paged) {
                    const uint32_t page = (l % copies) * kv_copy_pages + page_list(u)[0];
                    dst = page_noc_addr(get_arg_val<uint32_t>(tail_args + kv), page, wb_noc, row);
                } else {
                    dst = get_noc_addr_from_bank_id<true>(tail_bank[u], addr, wb_noc);
                }
                noc_async_write(get_read_ptr(kv == 0 ? cb_flush : cb_flushv), dst, row, wb_noc);
            };
            if constexpr (kKRtn && kKPatch && !verify) {
                // (S0-8: the new k row re-encoded to nearest in the packed tail tile, from the unrounded copy — off
                // the critical path, the step's attention used the unrounded row; the packer / compute wrote both, so
                // Blackhole's write-through RISC-V L1 cache is invalidated before reading them, tt-1xx/cache.h)
                invalidate_l1_cache();
                const uint32_t knr = get_read_ptr(cb_knr), flush = get_read_ptr(cb_flush);
                for (uint32_t d = 0; d < Dt; d++) {
                    patch_bfp4_row(
                        flush + d * kKvTile, tail_pos[u], knr + d * kTile, kTailBatched ? u : 0, kKPatch == 1);
                }
            }
            if constexpr (kQsa) {
                // (the new row [V | K] from row r of the updated tail tiles — packer-written: Blackhole's RISC-V L1 cache
                // invalidated first — staged in cb_qsarow, one write; finish_wb's barrier covers it before the next use)
                invalidate_l1_cache();
                const uint32_t row = get_write_ptr(cb_qsarow);
                qsa_tile_row(get_read_ptr(cb_flushv), tail_pos[u], row);
                qsa_tile_row(get_read_ptr(cb_flush), tail_pos[u], row + kQsaHalf);
                const InterleavedAddrGen<true> qsa_kv{
                    .bank_base_address = kQsaExt ? qsa_ext_kv(l % copies) : get_arg_val<uint32_t>(tail_args), .page_size = kQsaRow};
                const uint32_t P = tile_of(u) * 32 + tail_pos[u];
                noc_async_write(row, qsa_kv.get_noc_addr((l % copies) * copy_stride + P, 0, wb_noc), kQsaRow, wb_noc);
                if (!qsa_sparse(qsa_complete)) {
                    qsa_ring_comp(l, u);  // (R4.2c: a dense step's indexer upkeep, after the partial)
                }
            } else {
                write_kv(0);
            }
            if constexpr (kVBfp2 && !verify) {
                // (S0-9: the new v row, encoded to nearest by the reader, into the packed Bfp2_b tail tile — the
                // step's attention used it unrounded)
                cb_wait_front(cb_venc, 1);
                invalidate_l1_cache();
                bfp2_place_row(get_read_ptr(cb_venc), get_read_ptr(cb_flushv), tail_pos[u]);
            }
            if constexpr (!kQsa) {
                write_kv(1);
            }
            wb_pending = i + 1;
            wb_owner = owner_sem && u == last;
            if (!kDeferWb || i % n_act + 1 == n_act) {
                finish_wb();
            }
        }
        if constexpr (kKRtn && !packed && !verify) {
            // (the unrounded copy is done with: single — this pass's row; batched — the layer's rows)
            if (role >= 2 && (kTailBatched ? i % n_act == n_act - 1 : true)) {
                cb_pop_front(cb_knr, Dt);
            }
        }
        if constexpr (kVBfp2 && !packed && !verify) {
            // (S0-9: the reader's encoded row, one a user)
            if (role >= 2) {
                cb_wait_front(cb_venc, 1);
                cb_pop_front(cb_venc, 1);
            }
        }
    };
    if constexpr (kAttnPipe) {
        // (head(k) then rest(k - 1), in the compute's order: a chunk worker's user k of more than one block is started
        // after k - 1 finished (attn_worker_compute.cpp first_finish), so k - 1's partial goes first — after m(k) it
        // waited for all of k's blocks, which at long contexts made O-2 slower than no overlap; one call site per
        // stage)
        for (uint32_t l = 0; l < layers && n_act > 0; l++) {
            for (uint32_t k = 0; k <= n_act; k++) {
                const bool rest_first = k > 0 && k < n_act && multi_block[act.row[k]];
                for (uint32_t step = 0; step < 2; step++) {
                    if (k < n_act && step == (rest_first ? 1u : 0u)) {
                        head(l * n_act + k);
                    }
                    if (k > 0 && step == (rest_first ? 0u : 1u)) {
                        rest(l * n_act + k - 1);
                    }
                }
            }
        }
    } else {
        for (uint32_t i = 0; i < layers * n_act; i++) {
            head(i);
            rest(i);
        }
    }
    if (wb_pending) {
        finish_wb();
    }
    noc_async_atomic_barrier();
}
