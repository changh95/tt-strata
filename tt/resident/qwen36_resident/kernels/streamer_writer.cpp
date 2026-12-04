// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Resident streamer writer (BRISC): the activation plumbing of one streamer core. Per layer:
//   mixer half: release the hub's partial slots; send this core's projection columns to every mixer
//     core of the layer (GDN: the head cores; attention: the leader and the tail core) and write a GDN
//     layer's newest conv input back to its history slot (the oldest one, see conv_step); release o once the
//     mixer cores have written it; send the out-proj columns to the hub.
//   mlp half: release the slots; exchange silu(g) * u slices with every streamer; send the down
//     columns to the hub.
// Every buffer is rewritten only after a dependency chain through this core's use of it, so none is
// double-buffered (e.g. a head's next o needs this core's next projection row, which needs the mlp
// slots, which need this core's down output, which comes after its out-proj used the current o).
//
// Runtime args: 0 ng, 1 act_off, 2 nd, 3 pout_off, 4 hub_x, 5 hub_y, 6 publish (this core tells the hub the
// streamers' slots address, which is the same on every streamer), 7 unused,
// 8 GDN projection tiles, 9 their tile offset in the GDN row, 10 attention projection tiles, 11 their
// offset in the attention row, 12 mixer row buffer address (same on every mixer core), 13 n_conv,
// 14 conv history address, 15 this core's history rows base, 16 GDN copies, 17 unused,
// then gdn_heads x (x, y) of the head cores, then 2 x (x, y) of the attention leader and tail core,
// then num_streamers x (x, y) of the streamers, then an optional timeline buffer (0 = off): per layer 8
// wall-clock words at the phase boundaries (slots, row ready, mixer done, attn partial sent, slots,
// act slice ready, act complete, mlp partial sent), after the reader's 8 words; then (lm_head) the
// argmax record address on the hub (0 = off), this core's valid logit columns and the vocab index of
// its first column, this core's index, then the GDN row runs: count, then per run (first tile of this
// core's projection block, tiles, first head core, head cores) — each head core gets only the tiles it
// reads (its key head's q | k, its value head's v | z, every head's a | b).
//
// The hub's slots address arrives in sem_addr before the first partial (the slots are a hub CB).
//
// Rows mode (active_rows.hpp): a GDN layer writes its whole shifted history (h1, h2, y) back to slots 0..2;
// with the preserve word, only the active rows' face rows of its q|k|v tiles.
//
// With the lm_head the writer scans this core's logits for their maximum (the first one on ties) and
// writes (order key, vocab index) to record slot [core] on the hub, so the host reads num_streamers
// candidates per chip instead of the logits. With sample it writes this core's top sampling::kTopK instead, for
// the hub's on-device sampling (sampling.hpp): batch 1, or (rows mode) one list per row, the active rows' filled,
// laid out [row][streamer] on the hub.
//
// tt-strata P1 R6.1 (named arg cand_stage, model.py cand_lists: host sampling): the lm_head writes this core's top sampling::kTopK
// list (SAMPLING_TOP_K) instead of its largest while the host has set the flag word of its staging area — common runtime arg 0, an L1
// area of 2 kTopK + 16 words, the flag at word 2 kTopK, set per request (model.set_candidates); there is no device feed. The list is
// built there and written to page `core` of a DRAM tensor (common runtime arg 1, one kListBytes page per streamer): the host reads a
// chip's lists in one DRAM read (no hub record: the hub's L1 would hold S lists, on every bank — the L1 allocator is lockstep).
// cb_pout's tiny pages are too small for a list at batch 1.
//
// tt-strata P1 R3 (named arg moe): the mlp half exchanges the MoE cores' activation tiles and sends their outputs instead
// (streamer_common.hpp; runtime args after the runs, see moe_args).

// (verify rows; RESIDENT_SIZE_OS, R2 with hc: built for size — the streamer core's kernels sit at the kernel config buffer's
// limit; model.py)
#if defined(RESIDENT_DM_OS) || defined(RESIDENT_SIZE_OS)
#pragma GCC optimize("Os")
#endif
#include "api/dataflow/dataflow_api.h"
#include "sampling.hpp"
#include "streamer_common.hpp"
#include "active_rows.hpp"
#include "r7_trace.hpp"  // (R7.1 incident 2: the watcher hang probe)

using namespace resident;

void kernel_main() {
    const uint32_t ng = get_arg_val<uint32_t>(0);
    const uint32_t act_off = get_arg_val<uint32_t>(1);
    const uint32_t nd = get_arg_val<uint32_t>(2);
    const uint32_t pout_off = get_arg_val<uint32_t>(3);
    const uint32_t hub_x = get_arg_val<uint32_t>(4);
    const uint32_t hub_y = get_arg_val<uint32_t>(5);
    const bool publish = get_arg_val<uint32_t>(6) != 0;
    const uint32_t nq_gdn = get_arg_val<uint32_t>(8);
    const uint32_t q_off_gdn = get_arg_val<uint32_t>(9);
    const uint32_t nq_attn = get_arg_val<uint32_t>(10);
    const uint32_t q_off_attn = get_arg_val<uint32_t>(11);
    uint32_t mixer_rows = get_arg_val<uint32_t>(12);  // (row groups: from the leader, read after the publishes below)
    const uint32_t n_conv = get_arg_val<uint32_t>(13);
    const uint32_t hist_addr = get_arg_val<uint32_t>(14);
    const uint32_t first_row = get_arg_val<uint32_t>(15);
    const uint32_t gdn_copies = get_arg_val<uint32_t>(16);
    constexpr uint32_t heads_base = 18;
    constexpr uint32_t attn_base = heads_base + 2 * gdn_heads;
    // (the attention leader and its tail core(s): named arg attn_tails, attn_common.hpp kTails)
    constexpr uint32_t attn_tails = get_named_compile_time_arg_val("attn_tails");
    constexpr uint32_t peers_base = attn_base + 2 + 2 * attn_tails;
    const uint32_t ts_addr = kTs ? get_arg_val<uint32_t>(peers_base + 2 * num_streamers) : 0;  // (kTs: streamer_common.hpp)
    const uint32_t argmax_addr = get_arg_val<uint32_t>(peers_base + 2 * num_streamers + 1);
    const uint32_t valid_cols = get_arg_val<uint32_t>(peers_base + 2 * num_streamers + 2);
    const uint32_t first_index = get_arg_val<uint32_t>(peers_base + 2 * num_streamers + 3);
    const uint32_t core = get_arg_val<uint32_t>(peers_base + 2 * num_streamers + 4);
    volatile tt_l1_ptr uint32_t* ts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ts_addr);
    volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    auto mark = [&](uint32_t l, uint32_t i) {
        R7_TRACE(2, l, i);
        if (ts_addr) {
            ts[l * kTsWords + 8 + i] = *clk;
        }
    };

    auto cb_base = [](uint32_t cb) {
        auto& iface = get_local_cb_interface(cb);
        return iface.fifo_limit - iface.fifo_size;
    };
    if (publish) {
        noc_inline_dw_write(get_noc_addr(hub_x, hub_y, get_semaphore(sem_addr)), cb_base(cb_x));
        if constexpr (kOinInAct) {
            // row groups: the o / activation memory (the same address on every streamer) to the mixer cores (a
            // compact loop: the streamer core's kernels sit close to the kernel config buffer's size)
            const uint32_t act_base = cb_base(cb_act);
#pragma GCC unroll 1
            for (uint32_t c = 0; c < gdn_heads; c++) {
                noc_inline_dw_write(
                    get_noc_addr(
                        get_arg_val<uint32_t>(heads_base + 2 * c),
                        get_arg_val<uint32_t>(heads_base + 2 * c + 1),
                        get_semaphore(sem_raddr)),
                    act_base);
            }
            noc_inline_dw_write(
                get_noc_addr(
                    get_arg_val<uint32_t>(attn_base), get_arg_val<uint32_t>(attn_base + 1), get_semaphore(sem_raddr)),
                act_base);
        }
    }
    if constexpr (groups > 1) {
        // row groups: the mixers' row buffer address, from the attention leader (active_rows.hpp kCbRows) — only after
        // this core's own publishes: the leader waits for streamer 0's before it publishes the rows
        volatile tt_l1_ptr uint32_t* raddr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_raddr));
        while (*raddr == 0) {
            invalidate_l1_cache();
        }
        mixer_rows = *raddr;
    }
    volatile tt_l1_ptr uint32_t* hub_addr_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_addr));
    uint32_t hub_slots = 0;
    const uint32_t act_addr = cb_base(cb_act);  // the same CB address on every streamer
    volatile tt_l1_ptr uint32_t* slots_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_slots));
    volatile tt_l1_ptr uint32_t* act_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_act));
    volatile tt_l1_ptr uint32_t* heads_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_heads));
    const uint32_t act_sem_addr = get_semaphore(sem_act);
    const uint32_t rows_sem_addr = get_semaphore(sem_rows);
    const uint64_t hub_gather_sem = get_noc_addr(hub_x, hub_y, get_semaphore(sem_gather));
    // (O-1d, mlp_hub.cpp kSlots: four slots — parities 2 / 3 counted in the hub's second gather word)
    constexpr uint32_t kSlots = get_named_compile_time_arg_val("hub_slots");
    const uint64_t hub_gather_sem2 = get_noc_addr(
        hub_x, hub_y, get_semaphore(kSlots > 2 ? get_named_compile_time_arg_val("sem_gather2") : sem_gather));
    const InterleavedAddrGen<true> hist{.bank_base_address = hist_addr, .page_size = kHistSlots * kBlkBytes};
    // the ring step (it picks the history slot to overwrite) comes from the reader: this RISC reads nothing,
    // as the reader's NOC1 weight reads share the read counters of NOC1
    volatile tt_l1_ptr uint32_t* ring_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_ring));
    while (*ring_sem == 0) {
        invalidate_l1_cache();
    }
    // (rows mode: the active rows and the preserve word, see the reader)
    const uint32_t ring = rows_mode ? 0 : *ring_sem - 1;
    // (row groups: the active word has a bit per global row g * batch + u, more than the semaphore's 16; it is read
    // from the reader's copy of the token state head in cb_dout, which compute first writes after this core's first
    // o_in release below)
    invalidate_l1_cache();
    const uint32_t active_mask = groups == 1
                                     ? (*ring_sem & 0xffff)
                                     : reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_base(cb_dout))[kTokActive];
    // verify rows: each user's ring step (user k of group gr: row gr * batch + k * kVR), from the reader's copy
    uint32_t vring[groups * kUPG];
    for (uint32_t i = 0; i < groups * kUPG; i++) {
        vring[i] =
            kVRows ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_base(cb_dout) + kVRingCopy)[i * kVR] : ring;
    }
    // (row groups: group gr's conv history rows follow the num_streamers x gdn_copies rows of the groups before it)
    const uint32_t hist_group_rows = num_streamers * gdn_copies;
    // row groups: only the groups with an active row run (active_rows.hpp): their sub-rounds, rows, histories,
    // activation slices and records; an inactive group's CB pages are popped unsent
    const ActiveGroups ag(rows_mode ? active_mask : 0, batch);
    const bool preserve = rows_mode && ((*ring_sem >> 16) & 1);

    // x of round 0 (x0) is seeded and released by the reader; the hub multicasts x of the later rounds
    // (row groups: the hub runs `groups` sub-rounds per round and counts the slots semaphore per sub-round; x of
    // every group is in before the round's compute starts, group g at tile offset g * Ht)
    // (row groups: x goes to compute group by group as the hub multicasts it — sub-round (round - 1) * n + k for the
    // k-th active group — so compute's rmsnorm of a group overlaps the later sub-rounds; an inactive group's pages go
    // through at once)
    auto take_slots = [&](uint32_t round) {
        if (round > 0) {
            for (uint32_t g = 0, k = 0; g < groups; g++) {
                if (ag.has(g)) {
                    noc_semaphore_wait_min(slots_sem, (round - 1) * ag.n + ++k);
                }
                cb_reserve_back(cb_x, Ht);
                cb_push_back(cb_x, Ht);
            }
        }
    };
    // group g's partial goes to the hub's slot of sub-round s = round * groups + g (parity s & 1). Two parities keep
    // a slot free for up to 2 groups: a group's slot is summed before the round's last multicast, which the next
    // round's partials wait for. More groups need a slot-free signal from the hub (static_assert below).
    // More groups (G > 2) reuse a slot inside one round: group k + 2's partial waits until the hub has multicast
    // sub-round sr - 2's x (it summed that slot first; the hub sets the slots semaphore to s + 1 after sub-round s).
    // Against the peer hubs two slots suffice for any G: a hub's send of sub-round t follows its wait for the peers'
    // t - 1, which they send after finishing t - 2.
    static_assert(groups == 1 || o_tiles == Ot, "the mixers' o block per group is the out projection's K");
    auto send_partial = [&](uint32_t round) {
        for (uint32_t g = 0, k = 0; g < groups; g++) {
            cb_wait_front(cb_part, nd_max);
            if (!ag.has(g)) {
                cb_pop_front(cb_part, nd_max);
                continue;
            }
            while (hub_slots == 0) {
                invalidate_l1_cache();
                hub_slots = *hub_addr_sem;
            }
            const uint32_t sr = round * ag.n + k++;  // the hub's sub-round: the k-th active group of the round
            const uint32_t par = sr % kSlots;
            if constexpr (groups > kSlots) {
                if (sr >= kSlots) {
                    noc_semaphore_wait_min(slots_sem, sr - kSlots + 1);
                }
            }
            if constexpr (kHubBfp8) {
                // (O-1c: four consecutive bfp8 batch x 32 tiles [16 B exponents | 256 B mantissas] are, byte for byte,
                // one bfp8 32x32 tile [64 B exponents | 1024 B mantissas] when their sections are gathered — the hub
                // sums those 32x32 views as fast as its bf16 ones; the elements map as in the bf16 views)
                static_assert(!kHubBfp8 || (kTileBytes == 512 && Ht % 4 == 0), "bfp8 views: batch 8, whole views");  // tt-strata: checked in the discarded branch too on v0.83's toolchain
                const uint32_t base = hub_slots + (par * num_chips + chip) * (Ht / 4) * 1088;
                const uint32_t src = get_read_ptr(cb_part);
                for (uint32_t i = 0; i < nd; i++) {
                    const uint32_t t = pout_off + i, view = base + (t / 4) * 1088, at = src + i * kPartTileBytes;
                    noc_async_write(at, get_noc_addr(hub_x, hub_y, view + (t % 4) * 16), 16);
                    noc_async_write(at + kPartExpPad, get_noc_addr(hub_x, hub_y, view + 64 + (t % 4) * 256), 256);
                }
            } else {
                const uint32_t dst = hub_slots + ((par * num_chips + chip) * Ht + pout_off) * kTileBytes;
                noc_async_write(get_read_ptr(cb_part), get_noc_addr(hub_x, hub_y, dst), nd * kTileBytes);
            }
            noc_async_write_barrier();
            // (row groups: parity-0 sub-rounds count in the gather word's low half, parity 1 in its high half; parities
            // 2 / 3 likewise in the second word)
            noc_semaphore_inc(par < 2 ? hub_gather_sem : hub_gather_sem2, groups == 1 ? 1 : 1u << (16 * (par & 1)));
            cb_pop_front(cb_part, nd_max);
        }
    };
    // (row groups: group gr's projection block at gr * kBlk tiles of cb_qkvz_out goes to block gr of the mixers' row
    // buffer, row_tiles tiles per group; one rows semaphore increment per layer once every group is written)
    // (row groups: the attention row goes to the leader only — the tail core reads its k / v rows there — but both
    // get the rows semaphore increment)
    auto send_row = [&](uint32_t first, uint32_t count, uint32_t nq, uint32_t q_off) {
        const uint32_t writes = groups > 1 ? 1 : count;
        for (uint32_t gr = 0; gr < groups; gr++) {
            if (!ag.has(gr)) {
                continue;
            }
            const uint32_t row = get_read_ptr(cb_qkvz_out) + gr * kBlk * kTileBytes;
            for (uint32_t i = 0; i < writes; i++) {
                const uint32_t hx = get_arg_val<uint32_t>(first + 2 * i);
                const uint32_t hy = get_arg_val<uint32_t>(first + 2 * i + 1);
                noc_async_write(
                    row, get_noc_addr(hx, hy, mixer_rows + (gr * row_tiles + q_off) * kTileBytes), nq * kTileBytes);
            }
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < count; i++) {
            const uint32_t hx = get_arg_val<uint32_t>(first + 2 * i);
            const uint32_t hy = get_arg_val<uint32_t>(first + 2 * i + 1);
            noc_semaphore_inc(get_noc_addr(hx, hy, rows_sem_addr), 1);
        }
    };

    constexpr uint32_t runs_base = peers_base + 2 * num_streamers + 5;
    const uint32_t n_runs = get_arg_val<uint32_t>(runs_base);
    auto send_runs = [&](uint32_t q_off) {
        for (uint32_t gr = 0; gr < groups; gr++) {
            if (!ag.has(gr)) {
                continue;
            }
            const uint32_t row = get_read_ptr(cb_qkvz_out) + gr * kBlk * kTileBytes;
            for (uint32_t r = 0; r < n_runs; r++) {
                const uint32_t start = get_arg_val<uint32_t>(runs_base + 1 + 4 * r);
                const uint32_t count = get_arg_val<uint32_t>(runs_base + 2 + 4 * r);
                const uint32_t first = get_arg_val<uint32_t>(runs_base + 3 + 4 * r);
                const uint32_t dests = get_arg_val<uint32_t>(runs_base + 4 + 4 * r);
                for (uint32_t c = first; c < first + dests; c++) {
                    const uint32_t hx = get_arg_val<uint32_t>(heads_base + 2 * c);
                    const uint32_t hy = get_arg_val<uint32_t>(heads_base + 2 * c + 1);
                    noc_async_write(
                        row + start * kTileBytes,
                        get_noc_addr(hx, hy, mixer_rows + (gr * row_tiles + q_off + start) * kTileBytes),
                        count * kTileBytes);
                }
            }
        }
        noc_async_write_barrier();
        for (uint32_t r = 0; r < n_runs; r++) {
            const uint32_t first = get_arg_val<uint32_t>(runs_base + 3 + 4 * r);
            const uint32_t dests = get_arg_val<uint32_t>(runs_base + 4 + 4 * r);
            for (uint32_t c = first; c < first + dests; c++) {
                const uint32_t hx = get_arg_val<uint32_t>(heads_base + 2 * c);
                const uint32_t hy = get_arg_val<uint32_t>(heads_base + 2 * c + 1);
                noc_semaphore_inc(get_noc_addr(hx, hy, rows_sem_addr), 1);
            }
        }
    };

    // tt-strata P1 R3 (kMoe, streamer_common.hpp): runtime args after the runs: MoE core (0 / 1), its ring role, its first pad tile
    // (the bank's core j = 3: 80 + 2 bank, 2 zero tiles; else 0 = none), its first output tile (10 role), then per ring role r' the MoE
    // core's (x, y) and where this role's activation tiles go in r''s rotated K order (fn_moe.act_offset)
    const uint32_t moe_args = runs_base + 1 + 4 * n_runs;
    bool moe_core = false, shared_core = false;
    uint32_t moe_role = 0, moe_pad = 0, moe_x_off = 0, moe_seen = 0, moe_zero = 0;
    volatile tt_l1_ptr uint32_t* moe_rec = nullptr;
    volatile tt_l1_ptr uint32_t* moe_sem_ptr = nullptr;
    if constexpr (kMoe) {
        moe_core = get_arg_val<uint32_t>(moe_args) == 1;
        shared_core = kMoeShared && get_arg_val<uint32_t>(moe_args) == 2;  // (slice 2: shared column = moe_role)
        moe_role = get_arg_val<uint32_t>(moe_args + 1);
        moe_pad = get_arg_val<uint32_t>(moe_args + 2);
        moe_x_off = get_arg_val<uint32_t>(moe_args + 3);
        moe_zero = cb_base(cb_moe_zero);
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(moe_zero);
        for (uint32_t i = 0; i < kMoeOut * kTileBytes / 4; i++) {
            z[i] = 0;
        }
        if constexpr (kMoeRows == 2) {
            // (R7.1(b): the row masks after the zero tiles, for the compute's per-row scale: mask r = 1.0 in row r of both faces —
            // a [2 x 32] tile is face 0's rows, then face 1's, 32 B a row — 0 elsewhere)
            volatile tt_l1_ptr uint32_t* m = z + kMoeMaskTile * kTileBytes / 4;
            for (uint32_t r = 0; r < 2; r++) {
                for (uint32_t i = 0; i < kTileBytes / 4; i++) {
                    const uint32_t row = (i * 4 / 32) % 2;  // (32 B rows: face f row q at (2 f + q) 32)
                    m[r * kTileBytes / 4 + i] = row == r ? 0x3F803F80u : 0u;
                }
            }
        }
        moe_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_moe));
        if (moe_core || shared_core) {
            if constexpr (!kMoeRouter) {
                cb_wait_front(cb_moe_rec, layers);  // (the reader's; read in place, never popped)
            }
            moe_rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_moe_rec));
        }
    }
    // slice 3 (kMoeRouter): runtime args after the MoE cores': this core's router role (kRouterNone / Owner / Partner / Gate), its
    // value (an owner: its column t; a partner: its quarter q), the hub's route lists address, the column owner's NoC x, y (a partner)
    uint32_t router_kind = kRouterNone, router_val = 0, route_lists = 0, owner_x = 0, owner_y = 0;
    if constexpr (kMoeRouter) {
        router_kind = get_arg_val<uint32_t>(moe_args + 4 + 3 * kMoeRing);
        router_val = get_arg_val<uint32_t>(moe_args + 5 + 3 * kMoeRing);
        route_lists = get_arg_val<uint32_t>(moe_args + 6 + 3 * kMoeRing);
        owner_x = get_arg_val<uint32_t>(moe_args + 7 + 3 * kMoeRing);
        owner_y = get_arg_val<uint32_t>(moe_args + 8 + 3 * kMoeRing);
    }
    volatile tt_l1_ptr uint32_t* rpart_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rpart));
    volatile tt_l1_ptr uint32_t* route_w_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_route_w));
    // (slice 3, a MoE / shared core) the record's phase 2 (weights, gate) in: one cb_moe_recw page for its compute
    auto recw_in = [&](uint32_t l) {
        noc_semaphore_wait_min(route_w_sem, l + 1);
        cb_reserve_back(cb_moe_recw, 1);
        cb_push_back(cb_moe_recw, 1);
        if (ts_addr) {  // (timeline word 27 on a MoE / shared core: the weights in)
            ts[l * kTsWords + 27] = *clk;
        }
    };
    volatile tt_l1_ptr uint32_t* route_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_route));
    static_assert(!kMoe || (kSlots == 2 && !kHubBfp8), "R3 slice 1: the two bf16 slots of a batch-1 hub");

    // tt-strata P1 R2 (kHc, streamer_common.hpp): runtime args after the MoE (and router) ones: the DJ unit ids (a byte each), their
    // count, an ss streamer's branch + 1 (else 0), the up streamer's hidden tile (0xFFFFFFFF: none), the zero streamer (the zeros),
    // the R dump (DRAM, 0: off; per half-layer the 4 fp32 views, 16 KB, after its write)
    const uint32_t hc_args = kMoe ? moe_args + 4 + 3 * kMoeRing + (kMoeRouter ? 5 : 0) : moe_args;
    uint32_t hc_units = 0, hc_n_units = 0, hc_up_j = 0xFFFFFFFF, hc_dump = 0;
    uint32_t hc_ss_b1 = 0;  // (an ss streamer: its branch + 1)
    bool hc_zero = false;
    if constexpr (kHc) {
        hc_units = get_arg_val<uint32_t>(hc_args);
        hc_n_units = get_arg_val<uint32_t>(hc_args + 1);
        hc_ss_b1 = get_arg_val<uint32_t>(hc_args + 2);
        hc_up_j = get_arg_val<uint32_t>(hc_args + 3);
        hc_zero = get_arg_val<uint32_t>(hc_args + 4) != 0;
        hc_dump = get_arg_val<uint32_t>(hc_args + 5);
    }
    // (R2 D3, kPle: runtime args after the HC ones: the PLE conv ring (DRAM, bf16 32 x 32 views, view slot * 4 + b), this streamer's
    // segment of the PLE round (its byte offset in the slot: tile kPleSeg0 + i % 8, 16 (i / 8)); the position from the reader's copy of
    // the token state head (cb_dout, before compute first writes it): the ring slot t mod 9 the zero streamer stores Nc in)
    uint32_t ple_ring = 0, ple_seg = 0, ple_slot = 0, ple_pos0 = 0;
    if constexpr (kPle) {
        ple_ring = get_arg_val<uint32_t>(hc_args + 6);
        ple_seg = get_arg_val<uint32_t>(hc_args + 7);
        invalidate_l1_cache();
        ple_pos0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_base(cb_dout))[1];  // (R7.1(a): row u's position ple_pos0 + u)
        ple_slot = ple_pos0 % kPleRing;
    }
    static_assert(!kHc || (kSlots == 2 && !kHubBfp8 && groups == 1), "R2: the two bf16 slots of a batch-1 hub");
    uint32_t hc_half = 0;  // (half-layers so far: the R dump's page)
    // the hub slot of round `round` (this chip's), once the hub has published its slots
    auto hc_slot = [&](uint32_t round) -> uint32_t {
        while (hub_slots == 0) {
            invalidate_l1_cache();
            hub_slots = *hub_addr_sem;
        }
        return hub_slots + ((round % kSlots) * num_chips + chip) * Ht * kTileBytes;
    };
    // y's chip slice (the hub's last multicast: tiles [20 c, 20 c + 20) of cb_x) into the y view (cb_hc_r16 page kHcYView), then one
    // cb_hc_tok page: compute's write may read it
    auto hc_ycopy = [&]() {
        noc_async_write(
            cb_base(cb_x) + kHcSlice * chip * kTileBytes,
            get_noc_addr(cb_base(cb_hc_r16) + kHcYView * 2048),
            kHcSlice * kTileBytes);
        noc_async_write_barrier();
        cb_reserve_back(cb_hc_tok, 1);
        cb_push_back(cb_hc_tok, 1);
    };
    // the R dump (triage): the 4 fp32 views after compute's latest write (it has produced its next pages)
    auto hc_dump_r = [&]() {
        if (hc_dump) {
            const InterleavedAddrGen<true> dump{.bank_base_address = hc_dump, .page_size = 4 * kHcRV * 4096};
            noc_async_write(cb_base(cb_hc_r32), dump.get_noc_addr(hc_half), 4 * kHcRV * 4096);
            noc_async_write_barrier();
        }
        hc_half++;
    };
    // the DJ round: the units' pages to their slot tiles (the bytes of hc_units); an ss streamer's page (ss_b at element 0) as element b
    // of slot tile kHcSs0 + b
    auto hc_send_dj = [&](uint32_t round) {
        const uint32_t pages = hc_n_units + (hc_ss_b1 ? 1 : 0);
        cb_wait_front(cb_hc_out, pages > 0 ? pages : 1);
        const uint32_t slot = hc_slot(round), src = get_read_ptr(cb_hc_out);
        for (uint32_t k = 0; k < hc_n_units; k++) {
            const uint32_t u = (hc_units >> (8 * k)) & 0xff;
            noc_async_write(src + k * kTileBytes, get_noc_addr(hub_x, hub_y, slot + u * kTileBytes), kTileBytes);
        }
        if (hc_ss_b1) {
            // (a bf16 1 x 32 tile: element m < 16 at byte 2 m; the page's element 0 is ss_b, the rest 0)
            const uint32_t b = hc_ss_b1 - 1, ss = src + hc_n_units * kTileBytes;
            volatile tt_l1_ptr uint16_t* t0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ss);
            for (uint32_t u = 0; b > 0 && u < kNR; u++) {  // (row u: face 0's elements at 16 u; R7.1(a): every row)
                t0[16 * u + b] = t0[16 * u];
                t0[16 * u] = 0;
            }
            noc_async_write(ss, get_noc_addr(hub_x, hub_y, slot + (kHcSs0 + b) * kTileBytes), kTileBytes);
        }
        if (hc_zero) {
            // (the rows layout's unwritten chunks of the T views' faces (NR = 1: chunks 6, 7, rows 12..15 of every face of tiles 0, 1;
            // fn_hcb: a half block holds min(per face, 6 - its first k) units): zeros, the post-op's S . T multiplies them by 0 and
            // stale L1 may hold NaN; from the y view's zero tail)
            const uint32_t zeros = cb_base(cb_hc_r16) + kHcYView * 2048 + kHcSlice * kTileBytes;
            for (uint32_t blk = 0; blk < 2 * kHcTViews; blk++) {
                const uint32_t ib = blk % kHcHalves, used = blk < 4 * kHcHalves ? (6 - ib * kHcPerFace < kHcPerFace ? 6 - ib * kHcPerFace : kHcPerFace) : 0;
                for (uint32_t f = 2 * (blk % 2); f < 2 * (blk % 2) + 2; f++) {
                    for (uint32_t q = used; q < kHcPerFace; q++) {
                        noc_async_write(
                            zeros, get_noc_addr(hub_x, hub_y, slot + ((blk / 2) * kHcTpv + f * kHcPerFace + q) * kTileBytes), kTileBytes);
                    }
                }
            }
        }
        noc_async_write_barrier();
        noc_semaphore_inc(hub_gather_sem, 1);
        cb_pop_front(cb_hc_out, pages > 0 ? pages : 1);
    };
    // the gather round: an up streamer's x_in tile to slot tile 20 c + j; the zero streamer zeros every other tile of the slot
    // (from the y view's zero tail, 12 tiles), so that the 4 chips' sum is the gather
    auto hc_send_x = [&](uint32_t round) {
        cb_wait_front(cb_hc_out, 1);
        hc_dump_r();  // (P1 R7 speed: after the post-op — compute writes its other branches after its DJ pages, streamer_compute.cpp hc_read)
        const uint32_t slot = hc_slot(round);
        if (hc_up_j != 0xFFFFFFFF) {
            noc_async_write(
                get_read_ptr(cb_hc_out),
                get_noc_addr(hub_x, hub_y, slot + (kHcSlice * chip + hc_up_j) * kTileBytes),
                kTileBytes);
        }
        if (hc_zero) {
            constexpr uint32_t kZ = 32 - kHcSlice;
            const uint32_t zeros = cb_base(cb_hc_r16) + kHcYView * 2048 + kHcSlice * kTileBytes;
            for (uint32_t t = 0; t < Ht;) {
                if (t == kHcSlice * chip) {
                    t += kHcSlice;
                    continue;
                }
                const uint32_t end = t < kHcSlice * chip ? kHcSlice * chip : Ht;
                const uint32_t n = end - t < kZ ? end - t : kZ;
                noc_async_write(zeros, get_noc_addr(hub_x, hub_y, slot + t * kTileBytes), n * kTileBytes);
                t += n;
            }
        }
        noc_async_write_barrier();
        noc_semaphore_inc(hub_gather_sem, 1);
        cb_pop_front(cb_hc_out, 1);
    };
    // R2 D3 (kPle): the PLE round. Compute's pages [V (an up streamer)], kk, kr, [vv (an up streamer)], [rr_b (an ss streamer)]: V to
    // slot tile 20 c + j; kk, kr, vv as bf16 elements 0..2 of this streamer's 16 B segment (built over the kk page, whose elements 1..
    // are 0); rr_b as element b of tile kPleRr0 + b; the zero streamer zeros the other chips' V tiles
    auto ple_send = [&](uint32_t round) {
        const bool v = hc_up_j != 0xFFFFFFFF;
        const uint32_t pages = (v ? 2 : 0) + 2 + (hc_ss_b1 ? 1 : 0);
        cb_wait_front(cb_ple_out, pages);
        const uint32_t slot = hc_slot(round), src = get_read_ptr(cb_ple_out);
        uint32_t p = 0;
        if (v) {
            noc_async_write(src, get_noc_addr(hub_x, hub_y, slot + (kHcSlice * chip + hc_up_j) * kTileBytes), kTileBytes);
            p = 1;
        }
        // (per row u, R7.1(a): its kk, kr, vv at elements 0..2 of row u's 16 B segment — the kk page's row u, face 0 at 32 u; the segment
        // (host ple_seg: byte 16 s of the batch-1 1 x 32 tile, s = i / 8) at row u: face 0 (s < 2) 32 u + 16 s, face 1 32 (NR + u) + 16 (s - 2))
        for (uint32_t u = 0; u < kNR; u++) {
            volatile tt_l1_ptr uint16_t* seg = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src + p * kTileBytes + 32 * u);
            seg[1] = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src + (p + 1) * kTileBytes + 32 * u)[0];
            seg[2] = v ? reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src + (p + 2) * kTileBytes + 32 * u)[0] : 0;
            const uint32_t s16 = ple_seg % 64, tile = ple_seg - s16;
            const uint32_t at = s16 < 32 ? 32 * u + s16 : 32 * (kNR + u) + s16 - 32;
            noc_async_write(src + p * kTileBytes + 32 * u, get_noc_addr(hub_x, hub_y, slot + tile * kNR + at), 16);
        }
        if (hc_ss_b1) {
            const uint32_t b = hc_ss_b1 - 1, ss = src + (pages - 1) * kTileBytes;
            volatile tt_l1_ptr uint16_t* t0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ss);
            for (uint32_t u = 0; b > 0 && u < kNR; u++) {
                t0[16 * u + b] = t0[16 * u];
                t0[16 * u] = 0;
            }
            noc_async_write(ss, get_noc_addr(hub_x, hub_y, slot + (kPleRr0 + b) * kTileBytes), kTileBytes);
        }
        if (hc_zero) {
            constexpr uint32_t kZ = 32 - kHcSlice;
            const uint32_t zeros = cb_base(cb_hc_r16) + kHcYView * 2048 + kHcSlice * kTileBytes;
            for (uint32_t t = 0; t < kPleSeg0;) {
                if (t == kHcSlice * chip) {
                    t += kHcSlice;
                    continue;
                }
                const uint32_t end = t < kHcSlice * chip ? kHcSlice * chip : kPleSeg0;
                const uint32_t n = end - t < kZ ? end - t : kZ;
                noc_async_write(zeros, get_noc_addr(hub_x, hub_y, slot + t * kTileBytes), n * kTileBytes);
                t += n;
            }
        }
        noc_async_write_barrier();
        noc_semaphore_inc(hub_gather_sem, 1);
        cb_pop_front(cb_ple_out, pages);
    };
    // (D3: the zero streamer stores the step's conv rows Nc_b (compute's cb_ple_nc pages) in the ring at slot t mod 9, after the DJ round
    // that follows the PLE: every streamer of the chip has then finished the PLE, i.e. read the slot's old row h(t - 9). Every streamer
    // then releases the pages: they alias cb_hc_S, which compute's next post-op packs once they are free)
    auto ple_store = [&]() {
        cb_wait_front(cb_ple_nc, 4 * kHcRV);
        if (hc_zero && !kPleDebug) {
            const InterleavedAddrGen<true> hring{.bank_base_address = ple_ring, .page_size = 2048};
            if constexpr (kNR == 1) {
                for (uint32_t b = 0; b < 4; b++) {
                    noc_async_write(get_read_ptr(cb_ple_nc) + b * 2048, hring.get_noc_addr(ple_slot * 4 + b), 2048);
                }
            } else {
                // (R7.1(a): row u's Nc to its position's slot, as the batch-1 ring rows: 1 x 32 tile j from row u of NR-row tiny tile
                // j % tpv of page b kHcRV + j / tpv, 32 B halves)
                for (uint32_t u = 0; u < kNR; u++) {
                    for (uint32_t b = 0; b < 4; b++) {
                        const uint64_t dst = hring.get_noc_addr(((ple_pos0 + u) % kPleRing) * 4 + b);
                        for (uint32_t j = 0; j < kHcSlice; j++) {
                            const uint32_t src = get_read_ptr(cb_ple_nc) + (b * kHcRV + j / kHcTpv) * 2048 + (j % kHcTpv) * kTileBytes;
                            noc_async_write(src + 32 * u, dst + 64 * j, 32);
                            noc_async_write(src + 32 * (kNR + u), dst + 64 * j + 32, 32);
                        }
                    }
                }
            }
            noc_async_write_barrier();
        }
        cb_pop_front(cb_ple_nc, 4 * kHcRV);
    };
    // one GR read's rounds (the DJ round, the gather round) after the block input's predecessor: the write's y (or x0) is in cb_x
    // (its chip slice into the y view for compute's write); then h = x_in into cb_h. (D3, ple: the PLE's round r0 - 1 first: the y view
    // gets y, then the PLE round's V; the conv rows stored after the DJ round)
    auto hc_rounds = [&](uint32_t r0, bool first, bool ple = false) {
        if (first) {
            cb_wait_front(cb_x, Ht);  // (x0, the reader's; compute pops it only after the token below)
        }
        hc_ycopy();
        if (ple) {
            ple_send(r0 - 1);
            take_slots(r0);
            hc_ycopy();
        }
        hc_send_dj(r0);
        take_slots(r0 + 1);
        if (ple) {
            ple_store();
        }
        hc_send_x(r0 + 1);
        take_slots(r0 + 2);
        // h = x_in: the gather round's vector into cb_h for the block (as rmsnorm's output was)
        cb_reserve_back(cb_h, Ht);
        noc_async_write(cb_base(cb_x), get_noc_addr(get_write_ptr(cb_h)), Ht * kTileBytes);
        noc_async_write_barrier();
        cb_push_back(cb_h, Ht);
    };
    // the partial of a MoE half: nt tiles from src to tiles t0 .. of this chip's slot, then this core's gather count (groups == 1)
    auto send_tiles = [&](uint32_t round, uint32_t src, uint32_t t0, uint32_t nt) {
        while (hub_slots == 0) {
            invalidate_l1_cache();
            hub_slots = *hub_addr_sem;
        }
        const uint32_t par = round % kSlots;
        if (nt > 0) {
            noc_async_write(
                src, get_noc_addr(hub_x, hub_y, hub_slots + ((par * num_chips + chip) * Ht + t0) * kTileBytes), nt * kTileBytes);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(hub_gather_sem, 1);
    };
    // (slice 3, fn_moe.py "slice 3") a router core's part of layer l's routing, from its fp32 output tile (row 0: face 0 row 0 = words
    // 0..15, face 1 row 0 = words 256..271). A partner: that row into its owner's cb_moe_rpart page q - 1, one count on the owner's
    // sem_rpart. An owner: its partners' rows first (handed to its compute, which adds them), then the column's list: the top kRouteK
    // packed keys (fn_moe.packed_key: the fp32 order key, its low 5 bits 31 - c) kept in registers, a branchless max / min bubble per key
    // above the tenth (owner_bubble_words), then the ids 32 (kRouterCols chip + t) + 31 - (key & 31), built in the tile's face 2 (words
    // 512..) and written to the hub's local slot t. The gate core: its partial (word 0) to slot kRouterCols. Then one count on the hub's
    // route semaphore. Timeline: 31 the owner's partner rows in, 27 the tile seen, 28 sent (and acked).
    auto router_send = [&](uint32_t l) {
        if (router_kind == kRouterOwner) {
            noc_semaphore_wait_min(rpart_sem, 3 * (l + 1));
            cb_reserve_back(cb_moe_rpart, 3);  // (3 pages: the FIFO is back at its base every layer, where the partners write)
            cb_push_back(cb_moe_rpart, 3);
            if (ts_addr) {
                ts[l * kTsWords + 31] = *clk;
            }
        }
        cb_wait_front(cb_moe_rout, 1);
        if (ts_addr) {
            ts[l * kTsWords + 27] = *clk;
        }
        const uint32_t tile = get_read_ptr(cb_moe_rout);
        volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
        if (router_kind == kRouterPartner) {
            // (rows 0 .. kMoeRows - 1 of faces 0 and 1: a face row is 64 B; R7.1(b) a verify of 2 rows sends both)
            const uint32_t dst = cb_base(cb_moe_rpart) + (router_val - 1) * 4096;
            noc_async_write(tile, get_noc_addr(owner_x, owner_y, dst), 64 * kMoeRows);
            noc_async_write(tile + 1024, get_noc_addr(owner_x, owner_y, dst + 1024), 64 * kMoeRows);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(owner_x, owner_y, get_semaphore(sem_rpart)), 1);
        } else {
            volatile tt_l1_ptr uint32_t* list = t + 512;
            uint32_t slot = kRouterCols;
            if (router_kind == kRouterGate) {
                for (uint32_t q = 0; q < kMoeRows; q++) {  // (row q's partial: face 0 row q, word 0)
                    list[q] = t[16 * q];
                }
            } else {
                slot = router_val;
                // (R7.1(b): a list per row, row q's logits in face 0 / 1 row q: words 16 q .., 256 + 16 q ..)
                for (uint32_t q = 0; q < kMoeRows; q++) {
                    uint32_t r[kRouteK];
                    for (uint32_t i = 0; i < kRouteK; i++) {
                        r[i] = 0;
                    }
#pragma GCC unroll 1
                    for (uint32_t c = 0; c < 32; c++) {
                        const uint32_t b = c < 16 ? t[16 * q + c] : t[240 + 16 * q + c];
                        const uint32_t key = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
                        uint32_t x = (key & 0xFFFFFFE0u) | (31 - c);
                        if (x > r[kRouteK - 1]) {
#pragma GCC unroll 10
                            for (uint32_t i = 0; i < kRouteK; i++) {
                                const uint32_t hi = r[i] > x ? r[i] : x;
                                x = r[i] > x ? x : r[i];
                                r[i] = hi;
                            }
                        }
                    }
                    const uint32_t id0 = 32 * (kRouterCols * chip + router_val) + 31;
                    for (uint32_t i = 0; i < kRouteK; i++) {
                        list[q * kRouteListWords + i] = r[i];
                        list[q * kRouteListWords + kRouteK + i] = id0 - (r[i] & 31);
                    }
                }
            }
            noc_async_write(
                reinterpret_cast<uint32_t>(list), get_noc_addr(hub_x, hub_y, route_lists + slot * kRouteSlotWords * 4),
                kRouteSlotWords * 4);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(hub_x, hub_y, route_lists + (kRouteCnt + slot) * 4), 1);  // (the slot's own count)
        }
        cb_pop_front(cb_moe_rout, 1);
        if (ts_addr) {
            ts[l * kTsWords + 28] = *clk;
        }
    };
    auto moe_half = [&](uint32_t l) {
        const uint32_t round = kHc ? hc_r0(l) + 5 : 2 * l + 1 + kRound0;
        if (kMoeRouter && router_kind != kRouterNone) {
            router_send(l);
        }
        if (shared_core) {
            if constexpr (kMoeRouter) {
                recw_in(l);  // (its compute scales by the gate, phase 2 of the record)
            }
            // (slice 2) the shared column's activation tile to every MoE core, at kMoeSharedAct + column
            cb_wait_front(cb_moe_aslice, 1);
            const uint32_t src = get_read_ptr(cb_moe_aslice), dst = cb_base(cb_moe_act) + (kMoeSharedAct + moe_role) * kTileBytes;
#pragma GCC unroll 1
            for (uint32_t r = 0; r < kMoeRing; r++) {
                const uint32_t a = moe_args + 4 + 3 * r;
                noc_async_write(src, get_noc_addr(get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), dst), kTileBytes);
            }
            noc_async_write_barrier();
#pragma GCC unroll 1
            for (uint32_t r = 0; r < kMoeRing; r++) {
                const uint32_t a = moe_args + 4 + 3 * r;
                noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), get_semaphore(sem_moe)), 1);
            }
            cb_pop_front(cb_moe_aslice, 1);
        }
        if (!moe_core) {
            send_tiles(round, moe_zero, moe_pad, moe_pad ? 2 : 0);
            if (kMoeRouter && ts_addr && router_kind != kRouterNone) {  // (word 29: the router core's gather sent)
                ts[l * kTsWords + 29] = *clk;
            }
            return;
        }
        if constexpr (kMoeRouter) {  // (the hub's record of this layer)
            noc_semaphore_wait_min(route_sem, l + 1);
            invalidate_l1_cache();
        }
        const uint32_t n = moe_rec[l * kMoeRecWords];
        if constexpr (kMoeRouter) {
            recw_in(l);  // (its compute scales each expert by its weight, phase 2 of the record)
        }
        if (n == 0 && !kMoeShared) {
            // (no expert of this chip: the partial is x on chip 0, else zeros)
            send_tiles(round, chip == 0 && !kHc ? cb_base(cb_x) + moe_x_off * kTileBytes : moe_zero, moe_x_off, kMoeOut);
            return;
        }
        const uint32_t cols = (moe_role & 1) ? 2 : 3;
        const uint32_t act_base = cb_base(cb_moe_act);
        const uint32_t sem_addr_ = get_semaphore(sem_moe);
#pragma GCC unroll 1
        for (uint32_t k = 0; k < n; k++) {
            cb_wait_front(cb_moe_aslice, cols);
            const uint32_t src = get_read_ptr(cb_moe_aslice);
#pragma GCC unroll 1
            for (uint32_t r = 0; r < kMoeRing; r++) {
                const uint32_t a = moe_args + 4 + 3 * r;
                noc_async_write(
                    src,
                    get_noc_addr(
                        get_arg_val<uint32_t>(a),
                        get_arg_val<uint32_t>(a + 1),
                        act_base + (k * kMoeK + get_arg_val<uint32_t>(a + 2)) * kTileBytes),
                    cols * kTileBytes);
            }
            noc_async_write_barrier();
#pragma GCC unroll 1
            for (uint32_t r = 0; r < kMoeRing; r++) {
                const uint32_t a = moe_args + 4 + 3 * r;
                noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), sem_addr_), 1);
            }
            cb_pop_front(cb_moe_aslice, cols);
        }
        mark(l, 5);
        // every role's tiles of every expert in (and the shared columns' tiles, slice 2): hand the whole activation buffer to compute
        // (kMoeActPages, so the FIFO returns to its base every layer and the peers' offsets hold)
        moe_seen += kMoeRing * n + (kMoeShared ? kMoeSharedCols : 0);
        noc_semaphore_wait_min(moe_sem_ptr, moe_seen);
        cb_reserve_back(cb_moe_act, kMoeActPages);
        cb_push_back(cb_moe_act, kMoeActPages);
        mark(l, 6);
        cb_wait_front(cb_moe_out, kMoeOut);
        send_tiles(round, get_read_ptr(cb_moe_out), moe_x_off, kMoeOut);
        cb_pop_front(cb_moe_out, kMoeOut);
    };

    if constexpr (fc_in) {
        send_partial(0);
    }
    if constexpr (kHcFuse) {
        // (R7.2 (1): runtime arg after the HC ones — this streamer's fusion units, streamer_common.hpp; all of it in this block: a
        // lambda defined outside it changed the other builds' code)
        const uint32_t fuse_word = get_arg_val<uint32_t>(hc_args + 6);
        // R7.2 (1) (kHcFuse): fusion round b. Compute's pages (cb_fuse_out): the units' tiles to their slot tiles (fuse_word), then (round 3)
        // an ss streamer's ss page to slot tile kFuseSs0 + its branch; then the round's sum: its chip slice P_b into cb_hc_r0's pages b kHcRV
        // (2560 B of tiny tiles, the views' tails stay zero) before the next round's partial (the hub's next sum lands in cb_x after it)
        auto hc_fuse = [&](uint32_t b) {
            const uint32_t n = fuse_word >> 24, ss = b == 3 ? hc_ss_b1 : 0, pages = n + (ss ? 1 : 0);
            cb_wait_front(cb_fuse_out, pages);
            const uint32_t slot = hc_slot(b), src = get_read_ptr(cb_fuse_out);
            for (uint32_t k = 0; k < n; k++) {
                const uint32_t j = (fuse_word >> (8 * k)) & 0xff;
                noc_async_write(src + k * kTileBytes, get_noc_addr(hub_x, hub_y, slot + j * kTileBytes), kTileBytes);
            }
            if (ss) {
                noc_async_write(src + n * kTileBytes, get_noc_addr(hub_x, hub_y, slot + (kFuseSs0 + ss - 1) * kTileBytes), kTileBytes);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(hub_gather_sem, 1);
            cb_pop_front(cb_fuse_out, pages);
            noc_semaphore_wait_min(slots_sem, b + 1);
            noc_async_write(
                cb_base(cb_x) + kHcSlice * chip * kTileBytes,
                get_noc_addr(cb_base(cb_hc_r0) + b * kHcRV * 2048),
                kHcSlice * kTileBytes);
            noc_async_write_barrier();
        };
        for (uint32_t b = 0; b < 4; b++) {
            hc_fuse(b);  // (the fusion's rounds 0..3; layer 0's first write follows hc_rounds' token)
        }
    }
    uint32_t g = 0;
    uint32_t o_expected = 0;  // o writes so far: o_heads per GDN layer, the leader per attention layer
    for (uint32_t l = 0; l < layers; l++) {
        const bool attn = is_attn(l);
        // mixer half
        if constexpr (kHc) {
            if (l > 0) {
                take_slots(hc_r0(l - 1) + 6);  // (the previous layer's y; D3: before the PLE's round)
            }
            hc_rounds(hc_r0(l), l == 0, kPle && l == kPleLayer);
        } else {
            take_slots(2 * l + kRound0);
        }
        mark(l, 0);
        cb_wait_front(cb_qkvz_out, groups * kBlk);
        mark(l, 1);
        if (attn) {
            send_row(attn_base, 1 + attn_tails, nq_attn, q_off_attn);
            o_expected += 1;
        } else {
            send_runs(q_off_gdn);
            o_expected += o_heads;
            // verify: T(k + 2), T(k + 3), T(k + 4); rows mode: (h1, h2, y)
            constexpr uint32_t outs = verify_rows ? 1 : (verify_pair || rows_mode ? 3 : 1);
            // (row groups: group gr's outs slots at gr * outs * kBlkViews, its history rows hist_group_rows further)
            cb_wait_front(cb_hist_out, groups * outs * kBlkViews);
            if (verify_rows && n_conv > 0) {
                // input row r -> ring slot ring + 3 + r: rows 0 .. n1 - 1 to block b from row o, the rest to block
                // b + 1 from row 0, per tile and face (see streamer_common.hpp; verify rows: per active group, its
                // ring step, its history rows and y block)
                for (uint32_t gr = 0; gr < groups; gr++) {
                    if (kVRows && !ag.has(gr)) {
                        continue;
                    }
                    const uint32_t page = gr * hist_group_rows + first_row + g % gdn_copies;
                    const uint32_t src = get_read_ptr(cb_hist_out) + gr * kBlkViews * 2048;
                    // (per user k of the group: its rows k kVR .. of y into its slots, rows k kVR + slot % kVR)
                    for (uint32_t k = 0; k < kUPG; k++) {
                        const uint32_t s0 = (vring[gr * kUPG + k] + 3) % kRingSlots;
                        const uint32_t b = s0 / kVR, o = s0 % kVR, n1 = kVR - o, base = k * kVR * 32;
                        for (uint32_t t = 0; t < views_of(n_conv) * 32 / batch; t++) {
                            for (uint32_t f = 0; f < 2; f++) {
                                const uint32_t at = t * kTileBytes + f * batch * 32;
                                noc_async_write(
                                    src + at + base,
                                    hist.get_noc_addr(page, b * kBlkBytes + at + base + o * 32),
                                    n1 * 32);
                                if (o > 0) {
                                    noc_async_write(
                                        src + at + base + n1 * 32,
                                        hist.get_noc_addr(page, ((b + 1) % kHistSlots) * kBlkBytes + at + base),
                                        o * 32);
                                }
                            }
                        }
                    }
                }
                noc_async_write_barrier();
            } else if (rows_mode && preserve && n_conv > 0) {
                // the active rows' two face rows of each q|k|v tile of the 3 slots
                for (uint32_t ug = 0; ug < groups * batch; ug++) {
                    if (!((active_mask >> ug) & 1)) {
                        continue;
                    }
                    const uint32_t gr = ug / batch, u = ug % batch;
                    const uint32_t row = gr * hist_group_rows + first_row + g % gdn_copies;
                    for (uint32_t j = 0; j < outs; j++) {
                        for (uint32_t t = 0; t < n_conv; t++) {
                            for (uint32_t f = 0; f < 2; f++) {
                                const uint32_t off = t * kTileBytes + (f * batch + u) * 32;
                                noc_async_write(
                                    get_read_ptr(cb_hist_out) + (gr * outs + j) * kBlkViews * 2048 + off,
                                    hist.get_noc_addr(row, j * kBlkBytes + off),
                                    32);
                            }
                        }
                    }
                }
                noc_async_write_barrier();
            } else if (n_conv > 0) {
                // the 32x32 views holding the q|k|v tiles
                const uint32_t step = conv_step(ring, g, gdn_copies);
                for (uint32_t gr = 0; gr < groups; gr++) {
                    for (uint32_t j = 0; ag.has(gr) && j < outs; j++) {
                        noc_async_write(
                            get_read_ptr(cb_hist_out) + (gr * outs + j) * kBlkViews * 2048,
                            hist.get_noc_addr(
                                gr * hist_group_rows + first_row + g % gdn_copies,
                                (rows_mode ? j : (step + (verify_pair ? 2 + j : 0)) % kHistSlots) * kBlkBytes),
                            views_of(n_conv) * 2048);
                    }
                }
                noc_async_write_barrier();
            }
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_local)) = g + 1;
            cb_pop_front(cb_hist_out, groups * outs * kBlkViews);
            g++;
        }
        cb_pop_front(cb_qkvz_out, groups * kBlk);
        noc_semaphore_wait_min(heads_sem, o_expected);
        mark(l, 2);
        // (row groups: the mixers wrote group gr's o at gr * Ot tiles; o_tiles == Ot, see static_assert)
        cb_reserve_back(cb_o_in, kOinPages);
        cb_push_back(cb_o_in, kOinPages);
        send_partial(kHc ? hc_r0(l) + 2 : 2 * l + kRound0);
        mark(l, 3);

        // mlp half
        if constexpr (kHc) {
            take_slots(hc_r0(l) + 3);
            hc_rounds(hc_r0(l) + 3, false);
        } else {
            take_slots(2 * l + 1 + kRound0);
        }
        mark(l, 4);
        if constexpr (kMoe) {
            moe_half(l);
            mark(l, 7);
            continue;
        }
        cb_wait_front(cb_aslice, groups * kBlk);
        mark(l, 5);
        // (row groups: group gr's slice at gr * kBlk tiles, to block gr of every streamer's act, It tiles per group)
        for (uint32_t gr = 0; gr < groups; gr++) {
            if (!ag.has(gr)) {
                continue;
            }
            const uint32_t slice = get_read_ptr(cb_aslice) + gr * kBlk * kTileBytes;
            for (uint32_t s = 0; s < num_streamers; s++) {
                const uint32_t px = get_arg_val<uint32_t>(peers_base + 2 * s);
                const uint32_t py = get_arg_val<uint32_t>(peers_base + 2 * s + 1);
                noc_async_write(
                    slice, get_noc_addr(px, py, act_addr + (gr * It + act_off) * kTileBytes), ng * kTileBytes);
            }
        }
        noc_async_write_barrier();
        for (uint32_t s = 0; s < num_streamers; s++) {
            const uint32_t px = get_arg_val<uint32_t>(peers_base + 2 * s);
            const uint32_t py = get_arg_val<uint32_t>(peers_base + 2 * s + 1);
            noc_semaphore_inc(get_noc_addr(px, py, act_sem_addr), 1);
        }
        cb_pop_front(cb_aslice, groups * kBlk);
        noc_semaphore_wait_min(act_sem, num_streamers * (l + 1));
        mark(l, 6);
        cb_reserve_back(cb_act, groups * It);
        cb_push_back(cb_act, groups * It);
        send_partial(kHc ? hc_r0(l) + 5 : 2 * l + 1 + kRound0);
        mark(l, 7);
    }
    if constexpr (kHc) {
        take_slots(hc_r0(layers));
        if constexpr (lm_head) {
            hc_rounds(hc_r0(layers), false);  // (R2 D2: the final mixer's rounds; x_in into cb_h, the LM head's input; the R dump in them)
            if constexpr (kFeedH) {
                // (R7.2 (1)(B): R after the last layer — the state views of the final mixer's write, done before its DJ pages — into the
                // draft model's token state, this chip's slice of h_b; runtime arg after the HC, PLE and fusion ones)
                const uint32_t feed_h = get_arg_val<uint32_t>(hc_args + 6 + (kPle ? 2 : 0));
                if (feed_h) {
                    const InterleavedAddrGen<true> peer{.bank_base_address = feed_h, .page_size = 64};
                    for (uint32_t b = 0; b < 4; b++) {
                        noc_async_write(
                            cb_base(cb_hc_r16) + b * kHcRV * 2048,
                            peer.get_noc_addr(0, kTokX0 + (b * Ht + kHcSlice * chip) * kTileBytes),
                            kHcSlice * kTileBytes);
                    }
                    noc_async_write_barrier();
                }
            }
        } else {
            // the last block's y into R (compute's final write; its token page after it: the R dump)
            hc_ycopy();
            cb_wait_front(cb_hc_out, 1);
            hc_dump_r();
            cb_pop_front(cb_hc_out, 1);
        }
    }
    if constexpr (lm_head) {
        if constexpr (!kHc) {
            take_slots(2 * layers + kRound0);
        }
        // (row groups: the records go to the hub's parity-0 slots, free once every sub-round is summed; argmax_addr is
        // then only the on / off flag)
        uint32_t rec_addr = argmax_addr;
        if constexpr (groups > 1) {
            while (hub_slots == 0) {
                invalidate_l1_cache();
                hub_slots = *hub_addr_sem;
            }
            rec_addr = hub_slots;
        }
        if (argmax_addr) {
            // bf16 bits -> unsigned key in the order of the values; per row, record slot core * kRecRows + row.
            // Column c of user u: tile c / 32, face (c % 32) / 16, face row u (row groups: group gr's logits at
            // gr * nv_max tiles; its user u is global row gr * batch + u)
            constexpr uint32_t kRecRows = groups * batch;  // the hub's kFeedRows
            cb_wait_front(cb_logits, groups * nv_max);
            const uint32_t base = get_read_ptr(cb_logits);
            auto key = [](uint32_t b) { return sampling::key_of(b); };
            auto word = [&](uint32_t gr, uint32_t u, uint32_t i) {
                const uint32_t c = i % 32;
                return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    base + (gr * nv_max + i / 32) * kTileBytes + ((c / 16) * batch + u) * 32)[(c % 16) / 2];
            };
            volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_pout));
            constexpr bool kCandStage = get_named_compile_time_arg_val("cand_stage") != 0;  // (R6.1, see the top)
            bool lists = sample;
            uint32_t stage = get_write_ptr(cb_pout);
            if constexpr (kCandStage) {
                stage = get_common_arg_val<uint32_t>(0);  // (dataflow_api.h:168)
                invalidate_l1_cache();  // (the host's write of the flag)
                lists = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage)[2 * sampling::kTopK] != 0;
            }
            if (lists) {
                // per row its list (rows mode: the active rows'; the others stay cleared), staged one group at a time;
                // row r's lists of every streamer back to back on the hub: [row][streamer]
                static_assert(!sample || nd_max * kTileBytes >= batch * sampling::kListBytes, "the lists are staged in cb_pout");  // tt-strata: discarded-branch check; Flash-Next at batch 1 needs a larger staging area for device sampling (R5)
                for (uint32_t gr = 0; gr < groups; gr++) {
                    if (!ag.has(gr)) {
                        continue;  // (an inactive group's rows: the hub feeds none of them)
                    }
                    noc_async_write_barrier();  // the previous group's lists have left cb_pout
                    for (uint32_t u = 0; u < batch; u++) {
                        volatile tt_l1_ptr uint32_t* list =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage) + u * 2 * sampling::kTopK;
                        sampling::clear(list);
                        if (rows_mode && !((active_mask >> (gr * batch + u)) & 1)) {
                            continue;
                        }
                        for (uint32_t i = 0; i < valid_cols; i += 2) {
                            const uint32_t w = word(gr, u, i);
                            sampling::insert(list, key(w & 0xffff), first_index + i);
                            if (i + 1 < valid_cols) {
                                sampling::insert(list, key(w >> 16), first_index + i + 1);
                            }
                        }
                    }
                    if constexpr (kCandStage) {
                        // (R6.1: the list at offset `core` of the chip's one page of the DRAM list tensor, common runtime arg 1 — the
                        // host reads a chip's lists as one contiguous page; 32 pages a chip, or the 32 streamers' L1 staging areas,
                        // cost ms a token, smoke-resident-b / -c)
                        const InterleavedAddrGen<true> cand_dram{
                            .bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = num_streamers * sampling::kListBytes};
                        noc_async_write(stage, cand_dram.get_noc_addr(0, core * sampling::kListBytes), sampling::kListBytes);
                    }
                    for (uint32_t u = 0; !kCandStage && u < batch; u++) {
                        const uint32_t r = gr * batch + u;
                        noc_async_write(
                            stage + u * sampling::kListBytes,
                            get_noc_addr(hub_x, hub_y, rec_addr + (r * num_streamers + core) * sampling::kListBytes),
                            sampling::kListBytes);
                    }
                }
            } else {
                static_assert(nd_max * kTileBytes >= kRecRows * 16, "the records are staged in cb_pout");
                for (uint32_t r = 0; r < kRecRows; r++) {
                    const uint32_t gr = r / batch, u = r % batch;
                    uint32_t best = 0, best_i = 0;
                    for (uint32_t i = 0; ag.has(gr) && i < valid_cols; i += 2) {
                        const uint32_t w = word(gr, u, i);
                        const uint32_t k0 = key(w & 0xffff);
                        if (k0 > best) {
                            best = k0;
                            best_i = i;
                        }
                        if (i + 1 < valid_cols) {
                            const uint32_t k1 = key(w >> 16);
                            if (k1 > best) {
                                best = k1;
                                best_i = i + 1;
                            }
                        }
                    }
                    rec[4 * r] = best;
                    rec[4 * r + 1] = first_index + best_i;
                }
                noc_async_write(
                    get_write_ptr(cb_pout), get_noc_addr(hub_x, hub_y, rec_addr + core * kRecRows * 16), kRecRows * 16);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(hub_gather_sem, 1);  // the record is on the hub (a feeding hub waits for it)
        }
    }
    noc_async_atomic_barrier();
}
