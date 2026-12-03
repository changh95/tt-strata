// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Attention leader writer. Per layer and user u:
//   multicasts q to the workers;
//   takes the row max over the active workers' (bf16 compared as sign-magnitude keys) and multicasts
//   it as the global row max M;
//   stages rows 0..heads-1 of the gated output into row u of batch x 32 tiles;
// after the last user writes the staged tiles into every streamer's attention-output buffer and bumps
// their head semaphore.
//
// Runtime args: 0 workers' q buffer address, 1 M buffer address (same on the workers), 2 row-max
// slots address, 3 row-max senders (active workers incl. the tail core), 4..7 worker rectangle NOC
// x0 y0 x1 y1, 8 streamers' o buffer address, then num_streamers x (x, y), then children (group heads),
// children x (x, y), then an optional timeline buffer (0 = off; per layer words [4] q sent, [6] M sent,
// [7] output sent, next to the reader's), then the token state address.
// Rows mode (active_rows.hpp): only the active users run; the stage starts zeroed, so inactive users' output rows
// are 0. With none active the leader still releases every layer's (zero) output, once the layer's rows are in.

#include "api/dataflow/dataflow_api.h"
#include "attn_common.hpp"
#include "qsa_xchg.hpp"
#include "active_rows.hpp"
#include "r7_trace.hpp"  // (R7.1 incident 2: the watcher hang probe)

using namespace resident_attn;

namespace {

FORCE_INLINE uint32_t key(uint16_t v) { return (v & 0x8000) ? (~v & 0xffff) : (v | 0x8000); }

}  // namespace

void kernel_main() {
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t M_addr = get_arg_val<uint32_t>(1);
    const uint32_t m_slots = get_arg_val<uint32_t>(2);
    const uint32_t active = get_arg_val<uint32_t>(3);
    const uint32_t x0 = get_arg_val<uint32_t>(4), y0 = get_arg_val<uint32_t>(5);
    const uint32_t x1 = get_arg_val<uint32_t>(6), y1 = get_arg_val<uint32_t>(7);
    uint32_t o_in = get_arg_val<uint32_t>(8);  // (row groups: from streamer 0, read after the rows publish below)
    constexpr uint32_t peers_base = 9;
    const uint64_t mc_q = get_noc_multicast_addr(x0, y0, x1, y1, q_addr);
    const uint64_t mc_M = get_noc_multicast_addr(x0, y0, x1, y1, M_addr);
    const uint64_t mc_q_sem = get_noc_multicast_addr(x0, y0, x1, y1, get_semaphore(sem_q));
    const uint64_t mc_M_sem = get_noc_multicast_addr(x0, y0, x1, y1, get_semaphore(sem_M));
    volatile tt_l1_ptr uint32_t* q_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_q));
    volatile tt_l1_ptr uint32_t* M_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_M));
    volatile tt_l1_ptr uint32_t* m_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_m));
    // (O-2: the odd iterations' row maxes count here, into the second set of m slots)
    volatile tt_l1_ptr uint32_t* m_sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_m1));
    const uint32_t heads_sem = get_semaphore(sem_heads);
    const uint32_t mc_dests = (x1 - x0 + 1) * (y1 - y0 + 1);
    auto& stage_iface = get_local_cb_interface(cb_stage);
    const uint32_t stage = stage_iface.fifo_limit - stage_iface.fifo_size;
    if constexpr (groups > 1) {
        // row groups: the mixers' row buffer (CB kCbRows, the same address on every mixer core) to every streamer
        auto& rows_iface = get_local_cb_interface(kCbRows);
        const uint32_t rows = rows_iface.fifo_limit - rows_iface.fifo_size;
        for (uint32_t s = 0; s < num_streamers; s++) {
            noc_inline_dw_write(
                get_noc_addr(
                    get_arg_val<uint32_t>(peers_base + 2 * s),
                    get_arg_val<uint32_t>(peers_base + 2 * s + 1),
                    get_semaphore(sem_raddr)),
                rows);
        }
        // and to the tail core, which reads its k / v rows from here (args 6, 7: its coordinates)
        noc_inline_dw_write(
            get_noc_addr(get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7), get_semaphore(sem_raddr)), rows);
        if constexpr (kTails > 1) {
            // (the second tail core: the last two args)
            const uint32_t tb =
                peers_base + 2 * num_streamers + 1 + 2 * get_arg_val<uint32_t>(peers_base + 2 * num_streamers) + 2;
            noc_inline_dw_write(
                get_noc_addr(get_arg_val<uint32_t>(tb), get_arg_val<uint32_t>(tb + 1), get_semaphore(sem_raddr)), rows);
        }
        noc_async_write_barrier();
        // the streamers' o memory (their activation CB), from streamer 0 (which publishes before it waits for ours)
        volatile tt_l1_ptr uint32_t* oaddr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_raddr));
        while (*oaddr == 0) {
            invalidate_l1_cache();
        }
        o_in = *oaddr;
    }
    constexpr uint32_t children_base = peers_base + 2 * num_streamers;
    const uint32_t children = get_arg_val<uint32_t>(children_base);
    const uint32_t ts_addr = get_arg_val<uint32_t>(children_base + 1 + 2 * children);
    volatile tt_l1_ptr uint32_t* ts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ts_addr);
    volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    // (row groups: the timeline is per iteration instead, mark_it: 8 words per (layer, user) iteration)
    auto mark_it = [&](uint32_t it, uint32_t k) {
        R7_TRACE(6, it, 0x80 | k);
        if (groups > 1 && ts_addr) {
            ts[it * 8 + k] = *clk;
        }
    };
    auto mark = [&](uint32_t l, uint32_t i) {
        R7_TRACE(6, l, i);
        if (groups == 1 && ts_addr) {
            ts[l * 8 + i] = *clk;
        }
    };
    {
        // the group heads write their partial sums straight into cb_parts
        auto& parts_iface = get_local_cb_interface(cb_parts);
        const uint32_t parts = parts_iface.fifo_limit - parts_iface.fifo_size;
        for (uint32_t w = 0; w < children; w++) {
            const uint32_t wx = get_arg_val<uint32_t>(children_base + 1 + 2 * w);
            const uint32_t wy = get_arg_val<uint32_t>(children_base + 2 + 2 * w);
            noc_inline_dw_write(get_noc_addr(wx, wy, get_semaphore(sem_addr)), parts);
        }
    }

    uint32_t mask = ~0u;
    uint32_t tp_of[kUsers];  // (kLeadPipelined: the users' complete KV tiles, for the row-max senders below)
    if constexpr (rows_mode) {
        const uint32_t tok_addr = get_arg_val<uint32_t>(children_base + 2 + 2 * children);
        noc_async_read(get_noc_addr_from_bank_id<true>(0, tok_addr), stage, kTokHeadBytes);
        if constexpr (kLeadPipelined) {
            noc_async_read(
                get_noc_addr_from_bank_id<true>(0, tok_addr + tok_pos_off), stage + 64, (4 * kUsers + 31) & ~31u);
        }
        noc_async_read_barrier();
        mask = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage)[kTokActive];
        for (uint32_t u = 0; kLeadPipelined && u < kUsers; u++) {
            tp_of[u] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + 64)[u] / 32;
        }
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
        for (uint32_t w = 0; w < groups * heads * Dt * kRowTile / 4; w++) {
            p[w] = 0;
        }
    }
    // (row groups: global rows; the stage holds one heads x Dt block per group, written to o_in block g)
    const ActiveRows<kUsers> act(pass_mask(mask));  // (verify rows: a bit per pass)
    const uint32_t n_act = act.n;
    // (kLeadPipelined: per active user the workers with KV tiles — the chunk workers with a chunk, the tail taking it;
    // the others send -inf, which the row max leaves out)
    uint32_t senders[kUsers];
    for (uint32_t k = 0; kLeadPipelined && k < n_act; k++) {
        const uint32_t u = act.row[k];
        uint32_t m = 0;
        for (uint32_t w = 0; w < kChunkWorkers; w++) {
            m |= (chunk_of(w, tp_of[u]).n > 0 ? 1u : 0u) << w;
        }
        for (uint32_t t = 0; t < kTails; t++) {
            m |= (tail_takes(2 + t, k) ? 1u : 0u) << (workers - 1 - t);
        }
        senders[u] = m;
    }
    static_assert(!kLeadPipelined || workers <= 32, "a sender bit per worker");
    // row groups: only the groups with an active row go out (the streamers skip the others' out-projection)
    const ActiveGroups ag(rows_mode ? mask : 0, batch);

    // the staged output rows into every streamer's attention-output buffer, and their head semaphore bumped
    auto layer_out = [&](uint32_t l) {
        for (uint32_t s = 0; s < num_streamers; s++) {
            const uint32_t px = get_arg_val<uint32_t>(peers_base + 2 * s);
            const uint32_t py = get_arg_val<uint32_t>(peers_base + 2 * s + 1);
            for (uint32_t gr = 0; gr < groups; gr++) {
                if (!ag.has(gr)) {
                    continue;
                }
                noc_async_write(
                    stage + gr * heads * Dt * kRowTile,
                    get_noc_addr(px, py, o_in + gr * o_tiles * kRowTile),
                    heads * Dt * kRowTile);
            }
        }
        noc_async_write_barrier();
        for (uint32_t s = 0; s < num_streamers; s++) {
            const uint32_t px = get_arg_val<uint32_t>(peers_base + 2 * s);
            const uint32_t py = get_arg_val<uint32_t>(peers_base + 2 * s + 1);
            noc_semaphore_inc(get_noc_addr(px, py, heads_sem), 1);
        }
        mark(l, 7);
    };

    // kLeadBatched: cb_q_mc holds a pass of kQPerPass users (user j in rows j * heads + h); the user's rows go into
    // the staging q (rows 0 .. heads - 1, the rest zero) and the pass is popped after its last user
    uint32_t qstage = 0;
    if constexpr (kLeadBatched) {
        auto& qs = get_local_cb_interface(cb_qstage);
        qstage = qs.fifo_limit - qs.fifo_size;
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(qstage);
        for (uint32_t w = 0; w < Dt * kTile / 4; w++) {
            z[w] = 0;
        }
    }
    auto send_q = [&](uint32_t i) __attribute__((noinline)) {
        cb_wait_front(cb_q_mc, kQT);  // (R4.2a kQsa: q, then q')
        uint32_t src = get_read_ptr(cb_q_mc);
        const uint32_t ka = i % n_act;
        if constexpr (kLeadBatched) {
            const uint32_t j = ka % kQPerPass;
            for (uint32_t h = 0; h < heads; h++) {
                for (uint32_t d = 0; d < Dt; d++) {
                    const uint32_t from = src + d * kTile + row_offset(j * heads + h);
                    const uint32_t to = qstage + d * kTile + row_offset(h);
                    noc_async_read(get_noc_addr(from), to, kFaceRow);
                    noc_async_read(get_noc_addr(from + kFace), to + kFace, kFaceRow);
                }
            }
            noc_async_read_barrier();
            src = qstage;
        }
        // (O-2: user i's q into the workers' slot i & 1)
        const uint64_t q_dst = kAttnPipe ? get_noc_multicast_addr(x0, y0, x1, y1, q_addr + (i & 1) * Dt * kTile) : mc_q;
        noc_async_write_multicast(src, q_dst, kQT * kTile, mc_dests);
        noc_async_write_barrier();
        *q_sem = i + 1;
        noc_semaphore_set_multicast(get_semaphore(sem_q), mc_q_sem, mc_dests);
        if (!kLeadBatched || ka % kQPerPass == kQPerPass - 1 || ka + 1 == n_act) {
            cb_pop_front(cb_q_mc, kQT);
        }
    };
    // (S0-9 2d: pending passes in cb_out — first users, oldest first — and the next user of the oldest to stage)
    uint32_t vp_q[2] = {0, 0}, vp_n = 0, vp_j = 0;
    bool vp_ready = false;
    auto stage_pass_user = [&]() {
        const uint32_t k0 = vp_q[0], ka = k0 + vp_j, uj = act.row[ka];
        cb_wait_front(cb_out, Dt);
        const uint32_t out = get_read_ptr(cb_out);
        for (uint32_t h = 0; h < heads; h++) {
            for (uint32_t d = 0; d < Dt; d++) {
                const uint32_t src = out + d * kTile + row_offset(vp_j * heads + h);
                const uint32_t dst =
                    stage + ((uj / users) * heads * Dt + h * Dt + d) * kRowTile + user_offset(uj % users);
                noc_async_read(get_noc_addr(src), dst, kFaceRow);
                noc_async_read(get_noc_addr(src + kFace), dst + batch * kFaceRow, kFaceRow);
            }
        }
        noc_async_read_barrier();
        vp_j++;
        if (vp_j == kQPerPass || ka + 1 == n_act) {
            cb_pop_front(cb_out, Dt);
            vp_q[0] = vp_q[1];
            vp_n--;
            vp_j = 0;
        }
    };
    // rows 0..heads-1 of user (active index) k's output into row u of the staged tiles, then (the layer's last
    // user) the layer's output to the streamers
    auto stage_out = [&](uint32_t it) {
        const uint32_t k = it % n_act, u = act.row[k];
        if constexpr (kVRotPass) {
            // (S0-9 2d: a pass's output — user j of the pass in rows j * heads .. — staged one user an iteration
            // during the next pass, so the writer never waits for a pass's rotation at its end; cb_out holds two
            // passes. The layer's last user stages everything left, then the layer goes out.)
            const bool last = k + 1 == n_act;
            cb_wait_front(cb_vdone, 1);  // (user k's partials summed — before the caller's next M, attn_common.hpp)
            cb_pop_front(cb_vdone, 1);
            if (vp_n > 0 && (vp_ready || last)) {
                stage_pass_user();
            }
            if (k % kQPerPass == kQPerPass - 1 || last) {
                vp_q[vp_n++] = k - k % kQPerPass;  // (this pass's first user: staged from the next iteration on)
            }
            vp_ready = vp_n > 0;
            if (last) {
                while (vp_n > 0) {
                    stage_pass_user();
                }
                vp_ready = false;
                layer_out(it / n_act);
            }
            return;
        }
        cb_wait_front(cb_out, Dt);
        mark_it(it, 3);
        const uint32_t out = get_read_ptr(cb_out);
        for (uint32_t h = 0; h < heads; h++) {
            for (uint32_t d = 0; d < Dt; d++) {
                const uint32_t src = out + d * kTile + row_offset(h);
                const uint32_t dst =
                    stage + ((u / users) * heads * Dt + h * Dt + d) * kRowTile + user_offset(u % users);
                noc_async_read(get_noc_addr(src), dst, kFaceRow);
                noc_async_read(get_noc_addr(src + kFace), dst + batch * kFaceRow, kFaceRow);
            }
        }
        noc_async_read_barrier();
        mark_it(it, 4);
        cb_pop_front(cb_out, Dt);
        if (k + 1 == n_act) {
            layer_out(it / n_act);
        }
    };
    for (uint32_t i = 0; kLeadPipelined && i < layers * n_act; i++) {
        const uint32_t k = i % n_act;
        mark_it(i, 0);
        if (k == 0) {
            send_q(i);
            if (kAttnPipe && n_act > 1) {
                send_q(i + 1);  // (O-2: the workers take the layer's second user while M of its first is on its way)
            }
        }
        // (O-2: odd iterations count in m_sem1 and sit in the second set of slots)
        if (kAttnPipe) {
            noc_semaphore_wait_min((i & 1) ? m_sem1 : m_sem, active * parity_count(i));
        } else {
            noc_semaphore_wait_min(m_sem, active * (i + 1));
        }
        const uint32_t m_slots_i = m_slots + (kAttnPipe ? (i & 1) * workers * kMSlot : 0);
        mark_it(i, 1);
        invalidate_l1_cache();  // the slots are written by other cores
        {
            // (over this user's senders only; the tail always is one)
            const uint32_t sm = senders[act.row[k]];
            uint32_t w0 = 0;
            while (!((sm >> w0) & 1)) {
                w0++;
            }
            volatile tt_l1_ptr uint16_t* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(M_addr);
            for (uint32_t h = 0; h < qrows; h++) {
                const uint32_t at = h < 16 ? h * 16 : 256 + (h - 16) * 16;
                uint16_t best = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(m_slots_i + w0 * kMSlot)[at];
                for (uint32_t w = w0 + 1; w < active; w++) {
                    if (!((sm >> w) & 1)) {
                        continue;
                    }
                    const uint16_t v = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(m_slots_i + w * kMSlot)[at];
                    if (key(v) > key(best)) {
                        best = v;
                    }
                }
                out[h < 16 ? h * 16 : 512 + (h - 16) * 16] = best;
            }
        }
        // (O-2: M(i) into the workers' slot i & 1)
        const uint64_t M_dst = kAttnPipe ? get_noc_multicast_addr(x0, y0, x1, y1, M_addr + (i & 1) * kTile) : mc_M;
        noc_async_write_multicast(M_addr, M_dst, top_faces ? heads * kFaceRow : kTile, mc_dests);
        noc_async_write_barrier();
        *M_sem = i + 1;
        noc_semaphore_set_multicast(get_semaphore(sem_M), mc_M_sem, mc_dests);
        mark_it(i, 2);
        if constexpr (kAttnPipe) {
            // (q(i + 2) into slot i & 1: every worker sent m(i), so it is done with q(i))
            if (k + 2 < n_act) {
                send_q(i + 2);
            }
        } else if (k + 1 < n_act) {
            send_q(i + 1);
        }
        // the previous user's output (its reduction ran while this user scored), and the layer's last user's own
        if (k > 0) {
            stage_out(i - 1);
        }
        if (k + 1 == n_act) {
            stage_out(i);
        }
    }
    // R4.2b (kQsa, attn_common.hpp kTopK): the selection's coordinator — args after the timeline and the token state: this core's
    // selection buffer, the workers' receive buffer, the block list's debug buffer (DRAM, a 512-word page per layer copy; 0: none)
    const uint32_t qsa_a = children_base + 3 + 2 * children;
    volatile tt_l1_ptr uint32_t* sel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kQsa ? get_arg_val<uint32_t>(qsa_a) : 0);
    const uint32_t sel_w = kQsa ? get_arg_val<uint32_t>(qsa_a + 1) : 0;
    const uint32_t list_dbg = kQsa ? get_arg_val<uint32_t>(qsa_a + 2) : 0;
    uint32_t qsa_complete = 0;
    if constexpr (kQsa) {
        // (the position: token state word 1, batch 1)
        const uint32_t tok_addr = get_arg_val<uint32_t>(children_base + 2 + 2 * children);
        // (a 64 B-aligned slot in the message area, written later: Blackhole's DRAM reads keep the source's offset modulo 64,
        // noc_parameters.h:379 NOC_DRAM_READ_ALIGNMENT_BYTES — the selection buffer's base need not be 64 B-aligned)
        const uint32_t tok_l1 = (reinterpret_cast<uint32_t>(sel + kSelMsg) + 63) & ~63u;
        static_assert(kMsgWords >= 2 * 16 - 1, "the aligned 64 B read stays inside the message area");
        noc_async_read(get_noc_addr_from_bank_id<true>(0, tok_addr), tok_l1, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        qsa_complete = (reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tok_l1)[batch] + 1) / 4;  // (R7.1(b2): the last row's)
    }
    volatile tt_l1_ptr uint32_t* sel_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_sel));
    volatile tt_l1_ptr uint32_t* selw_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_selw));
    const uint64_t mc_selw = get_noc_multicast_addr(x0, y0, x1, y1, sel_w);
    const uint64_t mc_selw_sem = get_noc_multicast_addr(x0, y0, x1, y1, get_semaphore(sem_selw));
    // R4.3d: the chip-split exchange (more than kCsMinBlocks complete blocks; args qsa_a + 3 .. 6: this chip, its hub's NOC x, y and
    // exchange buffer): this chip's entry of round k to the hub, the four chips' entries back into kSelX
    bool cs = kQsaCs && qsa_complete > qsa_xchg::kCsMinBlocks;  // (the hang probe drops it for the launch after a failed wait)
    constexpr bool kCsProbe = kQsaCs && get_named_compile_time_arg_val("qsa_cs_probe") != 0;
    uint32_t* const cs_st = const_cast<uint32_t*>(sel) + kSelLeadWords;  // (the probe's status words, qsa_xchg.hpp)
    if constexpr (kCsProbe) {
        cs_st[0] += cs;
        cs_st[7] = qsa_complete;
    }
    const uint32_t cs_chip = cs ? get_arg_val<uint32_t>(qsa_a + 3) : 0;
    const uint32_t hub_x = cs ? get_arg_val<uint32_t>(qsa_a + 4) : 0, hub_y = cs ? get_arg_val<uint32_t>(qsa_a + 5) : 0;
    const uint32_t hub_xbuf = cs ? get_arg_val<uint32_t>(qsa_a + 6) : 0;
    volatile tt_l1_ptr uint32_t* selx_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_selx));
    // (R4.3e: kSelTot zero once at the start, then reset bin by bin; its touched bins, kSelTouch)
    uint8_t* const touch = reinterpret_cast<uint8_t*>(const_cast<uint32_t*>(sel + kSelTouch));
    uint32_t n_touch = 0, b_hi = 0;
    if constexpr (kQsa) {
        for (uint32_t b = 0; b < kBins; b++) {
            const_cast<uint32_t*>(sel)[kSelTot + b] = 0;
        }
    }
    auto qsa_select = [&](uint32_t it, uint32_t l) __attribute__((noinline)) {
        using namespace qsa_xchg;
        volatile tt_l1_ptr uint32_t* msg = sel + kSelMsg;
        uint32_t* xe = const_cast<uint32_t*>(sel + kSelX);
        uint32_t* ent = const_cast<uint32_t*>(sel + kSelEnt);
        auto xchg = [&](uint32_t k, uint32_t words) -> bool {
            noc_async_write(reinterpret_cast<uint32_t>(ent), get_noc_addr(hub_x, hub_y, hub_xbuf + (k * kChips + cs_chip) * kXE * 4),
                            (4 * words + 15) & ~15u);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(hub_x, hub_y, hub_xbuf + (kXCnt + kChips) * 4), 1);
            if (!probe_wait<kCsProbe>(selx_sem, kRounds * it + k + 1)) {
                if (cs_st[2] == 0) {  // (the run's first failure kept)
                    cs_st[2] = k + 1;
                    cs_st[3] = *selx_sem;
                    cs_st[4] = kRounds * it + k + 1;
                    cs_st[5] = it;
                    cs_st[6] = cs_st[0];
                }
                cs = false;
                return false;
            }
            invalidate_l1_cache();
            if constexpr (kCsProbe) {
                cs_st[1]++;
            }
            return true;
        };
        auto bcast = [&](uint32_t round) {
            noc_async_write_multicast(reinterpret_cast<uint32_t>(msg), mc_selw, 4 * kMsgWords, mc_dests);
            noc_async_write_barrier();
            *selw_sem = kSelSteps * it + round;
            noc_semaphore_set_multicast(get_semaphore(sem_selw), mc_selw_sem, mc_dests);
        };
        // (R4.3a: the slots' sparse histograms — [n, (gt1,) n x (bin << 16 | count)] — added into tot; read plainly after the
        // invalidate, nothing writes them until the next round)
        uint32_t* tot = const_cast<uint32_t*>(sel + kSelTot);
        auto slot = [&](uint32_t w) { return const_cast<const uint32_t*>(sel + kSelHist + w * kSlotW); };
        // (R4.3e: tot is zero but for its touched bins; a sum resets those first and notes the ones it touches and the highest)
        auto bin_add = [&](uint32_t p) {
            const uint32_t b = p >> 16;
            if (tot[b] == 0) {
                touch[n_touch++] = b;
                b_hi = b > b_hi ? b : b_hi;
            }
            tot[b] += p & 0xffff;
        };
        auto reset = [&]() {
            for (uint32_t i = 0; i < n_touch; i++) {
                tot[touch[i]] = 0;
            }
            n_touch = b_hi = 0;
        };
        auto add = [&](uint32_t at) {
            reset();
            for (uint32_t w = 0; w < kSelSlots; w++) {
                const uint32_t* m = slot(w);
                for (uint32_t i = 0; i < m[0]; i++) {
                    bin_add(m[at + i]);
                }
            }
        };
        // (R4.3d, round 1) tot's nonzero bins into this chip's entry from word `at`; the four chips' entries' bins added into tot
        auto pack = [&](uint32_t at) {
            for (uint32_t i = 0; i < n_touch; i++) {
                ent[at + i] = (uint32_t(touch[i]) << 16) | tot[touch[i]];
            }
            ent[0] = n_touch;
            return n_touch;
        };
        auto add_x = [&](uint32_t at) {
            reset();
            for (uint32_t c = 0; c < kChips; c++) {
                const uint32_t* e = xe + c * kXE;
                for (uint32_t i = 0; i < e[0]; i++) {
                    bin_add(e[at + i]);
                }
            }
        };
        // round 1: the bin B1 of the high bytes where the count from the top reaches kTopK (chip-split: over the four chips)
        noc_semaphore_wait_min(sel_sem, kSelSlots * (kSelSteps * it + 1));
        invalidate_l1_cache();
        add(1);
        if (cs && xchg(0, pack(1) + 1)) {
            add_x(1);
        }
        uint32_t cum = 0, B1 = 0;
        for (uint32_t b = b_hi + 1; b-- > 0;) {
            if (cum + tot[b] >= kTopK) {
                B1 = b;
                break;
            }
            cum += tot[b];
        }
        const uint32_t above1 = cum;
        msg[kMsgB1] = B1;
        bcast(1);
        // round 2 (P1 R7 (c), dense): every slot's suffix counts S_w(b) — its blocks of bin B1 with a low byte >= b, 16-bit pairs from
        // word kSelSuf — in; then the slots add them up by bin, 8 bins each in parallel (attn_worker_writer.cpp), into tot: T(b), the
        // blocks of B1 with a low byte >= b (R4.3d: this chip's; the four chips' summed after the exchange). B2 = the highest b with
        // above1 + T(b) >= kTopK; T = B1 B2. A slot's count above T: its count above B1 and S_w(B2 + 1); its ties at T: S_w(B2) -
        // S_w(B2 + 1), to the lowest slots (the lowest indices) first; the offsets follow. (R4.3a's sparse sums here cost ~83 us a layer
        // per row at 32K on this one core, r7cs-sel-32k-r1: the serial part grew with the distinct low bytes)
        noc_semaphore_wait_min(sel_sem, kSelSlots * (kSelSteps * it + 2));
        *selw_sem = kSelSteps * it + 2;
        noc_semaphore_set_multicast(get_semaphore(sem_selw), mc_selw_sem, mc_dests);
        noc_semaphore_wait_min(sel_sem, kSelSlots * (kSelSteps * it + 3));
        invalidate_l1_cache();
        auto suf = [](const uint32_t* m, uint32_t b) -> uint32_t {  // (S(b) of a message's pairs; S(kBins) = 0)
            return b < kBins ? (m[kSelSuf + b / 2] >> (16 * (b & 1))) & 0xffff : 0;
        };
        volatile tt_l1_ptr uint32_t* const tv = sel + kSelTot;  // (tot as the slots wrote it: NOC-written, read as volatile)
        uint32_t chip_off[kChips] = {}, chip_m[kChips] = {};
        if (cs) {
            // (this chip's T into its entry, 16-bit pairs as the slots' — a chip holds at most a quarter of 65,536 blocks and the tail row;
            // the four entries summed into tot, wide)
            uint32_t gt1 = 0;
            for (uint32_t w = 0; w < kSelSlots; w++) {
                gt1 += slot(w)[1];
            }
            ent[0] = 0;
            ent[1] = gt1;
            for (uint32_t i = 0; i < kBins / 2; i++) {
                ent[kSelSuf + i] = tv[2 * i] | (tv[2 * i + 1] << 16);
            }
            if (xchg(1, kSelSuf + kBins / 2)) {
                for (uint32_t i = 0; i < kBins / 2; i++) {
                    uint32_t lo = 0, hi = 0;
                    for (uint32_t c = 0; c < kChips; c++) {
                        const uint32_t wd = xe[c * kXE + kSelSuf + i];
                        lo += wd & 0xffff;
                        hi += wd >> 16;
                    }
                    tot[2 * i] = lo;
                    tot[2 * i + 1] = hi;
                }
            }
        }
        // (T falls with b and T(0) — all of bin B1 — reaches kTopK - above1: the highest b that does, by bisection)
        uint32_t B2 = 0;
        for (uint32_t hi = kBins - 1; B2 < hi;) {
            const uint32_t mid = (B2 + hi + 1) / 2;
            if (above1 + tv[mid] >= kTopK) {
                B2 = mid;
            } else {
                hi = mid - 1;
            }
        }
        const uint32_t gtT = above1 + (B2 + 1 < kBins ? tv[B2 + 1] : 0);
        uint32_t need = gtT < kTopK ? kTopK - gtT : 0, off = 0;
        if (cs) {
            // (the ties at T to the chips in order — chip c's blocks are the c-th quarter — then to this chip's slots; each chip's
            // count and its offset in the list)
            uint32_t go = 0, mine = 0;
            for (uint32_t c = 0; c < kChips; c++) {
                const uint32_t* e = xe + c * kXE;
                const uint32_t g = e[1] + suf(e, B2 + 1), ties = suf(e, B2) - suf(e, B2 + 1);
                const uint32_t q = ties < need ? ties : need;
                need -= q;
                chip_off[c] = go;
                chip_m[c] = g + q;
                go += g + q;
                mine = c == cs_chip ? q : mine;
            }
            need = mine;
        }
        for (uint32_t w = 0; w < kSelSlots; w++) {
            const uint32_t* m = slot(w);
            const uint32_t g = m[1] + suf(m, B2 + 1), ties = suf(m, B2) - suf(m, B2 + 1);
            const uint32_t q = ties < need ? ties : need;
            need -= q;
            msg[kMsgQuota + w] = q;
            msg[kMsgOff + w] = off;
            off += g + q;
        }
        // (tot zero again for the next selection's round 1, no bins touched)
        for (uint32_t b = 0; b < kBins; b++) {
            tot[b] = 0;
        }
        n_touch = b_hi = 0;
        msg[kMsgT] = (B1 << 8) | B2;
        bcast(3);
        // round 3: the list, written by the slots (ascending block ids: the slots are in block order); R4.2c: to every worker
        // (R4.3d: this chip's part — its slots' offsets start at 0 — exchanged; the four parts at their chips' offsets in kSelFull)
        noc_semaphore_wait_min(sel_sem, kSelSlots * (kSelSteps * it + 4));
        uint32_t list = reinterpret_cast<uint32_t>(sel + kSelList);
        if (cs) {
            invalidate_l1_cache();
            ent[0] = off;
            for (uint32_t i = 0; i < off; i++) {
                ent[1 + i] = sel[kSelList + i];
            }
            uint32_t* full = const_cast<uint32_t*>(sel + kSelFull);
            if (xchg(2, off + 1)) {
                for (uint32_t c = 0; c < kChips; c++) {
                    const uint32_t* e = xe + c * kXE;
                    for (uint32_t i = 0; i < e[0] && i < chip_m[c]; i++) {
                        full[chip_off[c] + i] = e[1 + i];
                    }
                }
            } else {
                // (the probe's fallback: this chip's part, the rest block 0 — valid ids, the step completes, its output is wrong)
                for (uint32_t i = 0; i < kTopK; i++) {
                    full[i] = i < off ? sel[kSelList + i] : 0;
                }
            }
            list = reinterpret_cast<uint32_t>(full);
        }
        noc_async_write_multicast(
            list,
            get_noc_multicast_addr(x0, y0, x1, y1, sel_w + 4 * kSelWList),
            4 * kTopK,
            mc_dests);
        noc_async_write_barrier();
        *selw_sem = kSelSteps * it + 4;
        noc_semaphore_set_multicast(get_semaphore(sem_selw), mc_selw_sem, mc_dests);
        if (list_dbg) {
            const InterleavedAddrGen<true> dbg{.bank_base_address = list_dbg, .page_size = 4 * kTopK};
            noc_async_write(list, dbg.get_noc_addr(verify ? l : l % copies), 4 * kTopK);  // (R7.1(b2)(ii): a verify's page per row)
            noc_async_write_barrier();
        }
    };
    uint32_t sel_it = 0;
    for (uint32_t i = 0; !kLeadPipelined && i < layers * n_act; i++) {
        const uint32_t l = i / n_act, k = i % n_act, u = act.row[k];
        mark_it(i, 0);
        // q to the workers (a later user's q goes out as soon as the workers have this user's scores)
        if (k == 0) {
            send_q(i);
        }
        if (kQsa && qsa_complete > kTopK) {
            qsa_select(sel_it++, verify ? (l % copies) * batch + u : l);  // (R4.2b; R7.1(b2)(ii): a verify's every row, the last row's switch)
        }
        mark(l, 4);

        // global row max
        noc_semaphore_wait_min(m_sem, active * (i + 1));
        mark_it(i, 1);
        invalidate_l1_cache();  // the slots are written by other cores
        {
            // row h's column 0: slot (face 0 rows, then face 2 rows at 512 B) -> tile (face 2 at 1024 B)
            volatile tt_l1_ptr uint16_t* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(M_addr);
            for (uint32_t h = 0; h < qrows; h++) {
                const uint32_t at = h < 16 ? h * 16 : 256 + (h - 16) * 16;
                uint16_t best = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(m_slots)[at];
                for (uint32_t w = 1; w < active; w++) {
                    const uint16_t v = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(m_slots + w * kMSlot)[at];
                    if (key(v) > key(best)) {
                        best = v;
                    }
                }
                out[h < 16 ? h * 16 : 512 + (h - 16) * 16] = best;
            }
        }
        noc_async_write_multicast(M_addr, mc_M, top_faces ? heads * kFaceRow : kTile, mc_dests);
        noc_async_write_barrier();
        *M_sem = i + 1;
        noc_semaphore_set_multicast(get_semaphore(sem_M), mc_M_sem, mc_dests);
        mark(l, 6);
        mark_it(i, 2);
        // every worker sent its row max, so none reads q any more: the next user's q can go
        if (k + 1 < n_act) {
            send_q(i + 1);
        }

        // rows 0..heads-1 of the output into row u of the staged tiles
        cb_wait_front(cb_out, Dt);
        mark_it(i, 3);
        const uint32_t out = get_read_ptr(cb_out);
        // (row (r, h) of a pass is head h of row u * group_rows + r)
        for (uint32_t r = 0; r < group_rows; r++) {
            for (uint32_t h = 0; h < heads; h++) {
                for (uint32_t d = 0; d < Dt; d++) {
                    const uint32_t src = out + d * kTile + row_offset(r * heads + h);
                    const uint32_t dst = stage + ((u / users) * heads * Dt + h * Dt + d) * kRowTile +
                                         user_offset((u % users) * group_rows + r);
                    noc_async_read(get_noc_addr(src), dst, kFaceRow);
                    noc_async_read(get_noc_addr(src + kFace), dst + batch * kFaceRow, kFaceRow);
                }
            }
        }
        noc_async_read_barrier();
        mark_it(i, 4);
        cb_pop_front(cb_out, Dt);
        if (k + 1 < n_act) {
            continue;
        }
        layer_out(l);
    }
    if (n_act == 0) {
        volatile tt_l1_ptr uint32_t* rows_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rows));
        for (uint32_t l = 0; l < layers; l++) {
            noc_semaphore_wait_min(rows_sem, num_streamers * (l + 1));  // the streamers are done with o of l - 1
            layer_out(l);
        }
    }
    noc_async_atomic_barrier();
}
