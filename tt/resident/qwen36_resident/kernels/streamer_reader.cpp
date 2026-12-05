// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Resident streamer reader (NCRISC): seeds x with x0 of the token state, then streams this core's columns of every
// layer's weights from its DRAM bank into the shared weight ring, running ahead of compute by up to the ring size
// (across the mixer phases and the all-reduces). A GDN layer also brings its conv taps and conv history (oldest first).
// A bank's cores interleave their blocks in the bank (slot r * cores_per_bank + j is block r of the
// bank's core j), and each block's pages alternate between NOC0 and NOC1: one NOC's reads cap at
// ~47 GB/s per bank, both reach the bank's ~64 GB/s.
//
// Runtime args: 0 bank_id, 1 vc, 2 slot j of this core in its bank, 3 cores_per_bank, then per entry e:
// 4 + 4e n_tiles, base address, per-copy stride (bytes per bank), copies; then 28 conv taps address
// (DRAM rows of 4 x kBlk 1x32 tiles), 29 conv history address (rows of kHistSlots x kBlk), 30 this core's first
// row (core index x GDN copies), 31 GDN copies, 32 token state address, 33 optional timeline buffer
// (0 = off): per layer, the wall clock at the end of each entry's stream and the cycles each entry
// spent waiting for ring room, 34 n_conv (q|k|v tiles of this core: only the 32x32 views holding them of
// the taps and history are read).
// Rows mode (active_rows.hpp): the history slots are read in canonical order, and the writer gets the active
// rows and the preserve word instead of the ring step.
// tt-strata P1 R3 (named arg moe): the mlp half streams the layer's routed expert blocks instead (runtime args 35.., see below);
// with moe_shared also the shared expert's (runtime arg 35: 1 the bank's MoE core, 2 a shared core, 0 neither).

// (verify rows; RESIDENT_SIZE_OS, R2 with hc: built for size — the streamer core's kernels sit at the kernel config buffer's
// limit; model.py)
#if defined(RESIDENT_DM_OS) || defined(RESIDENT_SIZE_OS)
#pragma GCC optimize("Os")
#endif
#include "api/dataflow/dataflow_api.h"
#include "streamer_common.hpp"
#include "active_rows.hpp"
#include "r7_trace.hpp"  // (R7.1 incident 2: the watcher hang probe)

using namespace resident;

namespace {

constexpr uint32_t kInFlight = 2;

uint32_t ring_base;
volatile uint32_t* consumed;
RingCursor cursor;

volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
uint32_t stall_cycles;
// (kMoeBankPriority, a core j1..j3: the layer its stream is at, its route semaphore and its bank's MoE-core count; null elsewhere)
uint32_t prio_layer;
volatile tt_l1_ptr uint32_t* prio_route = nullptr;
volatile tt_l1_ptr uint32_t* prio_bank = nullptr;

FORCE_INLINE void wait_for_room() {
    if constexpr (kMoeRouter && kMoeBankPriority) {
        // (no block of layer l while the bank's MoE core streams layer l - 1's experts: its record in, its count not yet l)
        if (prio_bank != nullptr) {
            while (*prio_route >= prio_layer && *prio_bank < prio_layer) {
                invalidate_l1_cache();
            }
        }
    }
    constexpr uint32_t ring_units = ring_bytes / kUnit;
    if (((cursor.units - *consumed) & 0xffff) > ring_units) {
        const uint32_t t0 = *clk;
        while (((cursor.units - *consumed) & 0xffff) > ring_units) {
        }
        stall_cycles += *clk - t0;
    }
}

// copy k (of this entry's kind) of the weights
// (arg0: the entry's 4 runtime args (column count, address, copy stride, copies); default 4 + 4 E, the R2 entries' come later)
template <uint32_t E>
FORCE_INLINE void stream_entry(uint32_t bank_id, uint32_t vc, uint32_t slot, uint32_t slots, uint32_t k, uint32_t arg0 = 4 + 4 * E) {
    using En = Entry<E>;
    const uint32_t n_tiles = get_arg_val<uint32_t>(arg0);
    const uint32_t copies = get_arg_val<uint32_t>(arg0 + 3);
    const uint32_t weight_addr = get_arg_val<uint32_t>(arg0 + 1) + (k % copies) * get_arg_val<uint32_t>(arg0 + 2);
    const uint32_t num_blocks = n_tiles * En::nkb;
    const uint64_t base0 = get_noc_addr_from_bank_id<true>(bank_id, weight_addr, 0);
    const uint64_t base1 = get_noc_addr_from_bank_id<true>(bank_id, weight_addr, 1);
    noc_async_read_one_packet_set_state<true>(base0, En::page_size, vc, 0);
    noc_async_read_one_packet_set_state<true>(base1, En::page_size, vc, 1);

    const uint32_t stride = slots * En::block_bytes;
    uint32_t src = slot * En::block_bytes;
    uint32_t issued = 0;
    uint32_t next_trid = 1;
    uint32_t wait_trid = 1;
    auto retire = [&]() {
        noc_async_read_barrier_with_trid(wait_trid, 0);
        noc_async_read_barrier_with_trid(wait_trid, 1);
        cb_push_back(En::cb, En::sb);
        wait_trid = wait_trid == kInFlight + 1 ? 1 : wait_trid + 1;
        issued--;
    };
    for (uint32_t b = 0; b < num_blocks; b++) {
        const uint32_t l1 = ring_base + cursor.place<E>();
        wait_for_room();
        noc_async_read_set_trid(next_trid, 0);
        noc_async_read_set_trid(next_trid, 1);
        for (uint32_t p = 0; p < En::pages; p++) {
            const uint32_t off = p * En::page_size;
            const uint8_t noc = (b * En::pages + p) & 1;
            noc_async_read_one_packet_with_state_with_trid(noc ? base1 : base0, src + off, l1 + off, next_trid, noc);
        }
        src += stride;
        next_trid = next_trid == kInFlight + 1 ? 1 : next_trid + 1;
        if (++issued == kInFlight + 1) {
            retire();
        }
    }
    while (issued > 0) {
        retire();
    }
}

// (R2 D3, kPle: stream_entry<kQkvz> not inlined, one copy for the GDN layers' projection and the PLE's columns: code size)
__attribute__((noinline, noclone)) void stream_qkvz(uint32_t bank_id, uint32_t vc, uint32_t slot, uint32_t slots, uint32_t k, uint32_t arg0) {
    stream_entry<kQkvz>(bank_id, vc, slot, slots, k, arg0);
}

// tt-strata P1 R3 (kMoe, streamer_common.hpp): a MoE core's expert blocks, read in place from the demo's BF4 tensors: local expert e's
// W0/W1 piece in a bank at w01 + e kMoeW01Bytes, block b at + b kMoeBlock (W2 likewise; docs/tt/resident-r3-moe.md 1.5), into the
// weight ring through the bf4 entry kMoeEntry's CB, kInFlight + 1 blocks in flight on transaction ids as stream_entry does.
struct MoeStream {
    uint32_t vc = 0, issued = 0, next_trid = 1, wait_trid = 1;

    FORCE_INLINE void retire() {
        noc_async_read_barrier_with_trid(wait_trid, 0);
        noc_async_read_barrier_with_trid(wait_trid, 1);
        cb_push_back(Entry<kMoeEntry>::cb, kMoeBlockTiles);
        wait_trid = wait_trid == kMoeInFlight + 1 ? 1 : wait_trid + 1;
        issued--;
    }

    __attribute__((noinline)) void block(uint32_t bank, uint32_t addr) {
        const uint32_t l1 = ring_base + cursor.place_raw<kMoeBlock>();
        wait_for_room();
        const uint64_t base0 = get_noc_addr_from_bank_id<true>(bank, addr, 0);
        const uint64_t base1 = get_noc_addr_from_bank_id<true>(bank, addr, 1);
        noc_async_read_one_packet_set_state<true>(base0, kMoePage, vc, 0);
        noc_async_read_one_packet_set_state<true>(base1, kMoePage, vc, 1);
        noc_async_read_set_trid(next_trid, 0);
        noc_async_read_set_trid(next_trid, 1);
        for (uint32_t p = 0; p < kMoePages; p++) {
            const uint32_t off = p * kMoePage;
            const uint8_t noc = p & 1;
            noc_async_read_one_packet_with_state_with_trid(noc ? base1 : base0, off, l1 + off, next_trid, noc);
        }
        next_trid = next_trid == kMoeInFlight + 1 ? 1 : next_trid + 1;
        if (++issued == kMoeInFlight + 1) {
            retire();
        }
    }

    FORCE_INLINE void drain() {
        while (issued > 0) {
            retire();
        }
    }

    // (slice 2: a bf8 block of the shared expert, `bytes` = whole kMoePage8 packets, through the bf8 entry's CB; drains the bf4
    // pipeline first so every transaction id retires into its own CB)
    __attribute__((noinline)) void block8(uint32_t bank, uint32_t addr, uint32_t bytes) {
        drain();
        const uint32_t l1 = ring_base + cursor.place_bytes(bytes);
        wait_for_room();
        const uint64_t base0 = get_noc_addr_from_bank_id<true>(bank, addr, 0);
        const uint64_t base1 = get_noc_addr_from_bank_id<true>(bank, addr, 1);
        noc_async_read_one_packet_set_state<true>(base0, kMoePage8, vc, 0);
        noc_async_read_one_packet_set_state<true>(base1, kMoePage8, vc, 1);
        noc_async_read_set_trid(next_trid, 0);
        noc_async_read_set_trid(next_trid, 1);
        for (uint32_t off = 0, p = 0; off < bytes; off += kMoePage8, p++) {
            const uint8_t noc = p & 1;
            noc_async_read_one_packet_with_state_with_trid(noc ? base1 : base0, off, l1 + off, next_trid, noc);
        }
        noc_async_read_barrier_with_trid(next_trid, 0);
        noc_async_read_barrier_with_trid(next_trid, 1);
        cb_push_back(Entry<kMoeEntry8>::cb, bytes / kMoeTile8);
    }
};

}  // namespace

void kernel_main() {
    const uint32_t bank_id = get_arg_val<uint32_t>(0);
    const uint32_t vc = get_arg_val<uint32_t>(1);
    const uint32_t slot = get_arg_val<uint32_t>(2);
    const uint32_t slots = get_arg_val<uint32_t>(3);
    const uint32_t conv_w_addr = get_arg_val<uint32_t>(28);
    const uint32_t hist_addr = get_arg_val<uint32_t>(29);
    const uint32_t first_row = get_arg_val<uint32_t>(30);
    const uint32_t gdn_copies = get_arg_val<uint32_t>(31);
    const uint32_t tok_addr = get_arg_val<uint32_t>(32);
    const uint32_t ts_addr = kTs ? get_arg_val<uint32_t>(33) : 0;  // (kTs: streamer_common.hpp)
    const uint32_t conv_bytes = views_of(get_arg_val<uint32_t>(34)) * 2048;
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, 0);
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, 1);
    {
        auto& w = get_local_cb_interface(cb_w0);
        ring_base = w.fifo_limit - w.fifo_size;
        consumed = get_cb_tiles_acked_ptr(cb_consumed);
        *consumed = 0;
    }
    const InterleavedAddrGen<true> tok{.bank_base_address = tok_addr, .page_size = kTokBytes};
    const InterleavedAddrGen<true> taps{.bank_base_address = conv_w_addr, .page_size = 4 * kBlkBytes};
    const InterleavedAddrGen<true> hist{.bank_base_address = hist_addr, .page_size = kHistSlots * kBlkBytes};

    // x of round 0 = x0; the ring step (for the conv slot order) lands in cb_dout, unused until compute runs
    // (fc: this chip's half of the fc input instead, see streamer_common.hpp)
    // (row groups: x0 of every group, group gr at kTokX0 + gr * Ht tiles of the token state, gr * Ht of cb_x)
    cb_reserve_back(cb_x, groups * Ht);
    noc_async_read(
        tok.get_noc_addr(0, kTokX0 + (fc_in && chip >= num_chips / 2 ? Ht * kTileBytes : 0)),
        get_write_ptr(cb_x),
        groups * Ht * kTileBytes);
    noc_async_read(tok.get_noc_addr(0), get_write_ptr(cb_dout), kTokHeadBytes);
    if constexpr (kVRows) {  // the rows' ring steps (a word per row), for this RISC and the writer
        noc_async_read(tok.get_noc_addr(0, tok_ver_off + kTokVerRing), get_write_ptr(cb_dout) + kVRingCopy, 128);
    }
    if constexpr (kPle) {  // (R2 D3: the PLE's e row, the token state's second vector, for the PLE's K / V columns)
        cb_reserve_back(cb_ple_e, Ht);
        if constexpr (kPleExt) {
            // (R7.2 (1)(B): from its own DRAM buffer, the runtime arg after the PLE ones — hc_args below, + 12 + 8)
            const uint32_t mc = kMoe ? get_arg_val<uint32_t>(39) : 1;
            const uint32_t pe_arg = 35 + (kMoe ? 5 + 2 * mc + (kMoeShared ? 1 : 0) + (kMoeRouter ? 8 : 0) : 0) + 12 + 8;
            const InterleavedAddrGen<true> pe{.bank_base_address = get_arg_val<uint32_t>(pe_arg), .page_size = Ht * kTileBytes};
            noc_async_read(pe.get_noc_addr(0), get_write_ptr(cb_ple_e), Ht * kTileBytes);
        } else {
            noc_async_read(tok.get_noc_addr(0, kTokX0 + Ht * kTileBytes), get_write_ptr(cb_ple_e), Ht * kTileBytes);
        }
    }
    // (R7.2 (1), kHcFuse: the vectors h_0..h_3 and E, 5 of them)
    constexpr uint32_t kR0Vectors = kHcFuse ? 5 : 4;
    if constexpr (kHcR0) {
        // (R7.2: the draft model's starting residual, branch b's chip slice — tiles [kHcSlice c, + kHcSlice) of vector b — into its
        // kHcRV pages of cb_hc_r0, the rest of the pages zero as the y view's tail; source offsets multiples of 64 B, noc_parameters.h:379)
        cb_reserve_back(cb_hc_r0, kR0Vectors * kHcRV);
        const uint32_t r0 = get_write_ptr(cb_hc_r0);
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(r0);
        for (uint32_t i = 0; i < kR0Vectors * kHcRV * 2048 / 4; i++) {
            z[i] = 0;
        }
        for (uint32_t b = 0; b < kR0Vectors; b++) {
            noc_async_read(tok.get_noc_addr(0, kTokX0 + (b * Ht + kHcSlice * chip) * kTileBytes), r0 + b * kHcRV * 2048,
                           kHcSlice * kTileBytes);
        }
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* head = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_dout));
    const uint32_t ring = rows_mode ? 0 : head[0];
    const uint32_t ple_pos = kPle ? head[1] : 0;  // (R2 D3: the position, the PLE ring's slot rule; batch 1)
    if constexpr (kPle) {
        cb_push_back(cb_ple_e, Ht);
    }
    if constexpr (kHcR0) {
        cb_push_back(cb_hc_r0, kR0Vectors * kHcRV);
    }
    // for the writer: the ring step + 1, or (rows mode) the active rows and the preserve word (high bit set)
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_ring)) =
        rows_mode ? 0x80000000u | ((head[kTokPreserve] & 1) << 16) | (head[kTokActive] & 0xffff) : ring + 1;
    cb_push_back(cb_x, groups * Ht);
    // row groups: the groups with an active row (active_rows.hpp), for compute (cb_groups) and the history reads
    const ActiveGroups ag(rows_mode ? head[kTokActive] : 0, batch);
    if constexpr (groups > 1) {
        cb_reserve_back(cb_groups, 1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_groups)) = ag.mask;
        cb_push_back(cb_groups, 1);
    }
    if constexpr (batch > 1 && !kHc) {
        // rmsnorm constants: ones, the fold matrix (1 where row = column mod batch), the identity, bf16 32x32
        // (not with kHc: no rmsnorm there, and ids 32, 33, 38 are its PLE CBs (cb_ple_c over the ring, cb_ple_kv, cb_ple_out), which
        // a 2 KB tile per id would overrun and miscount; model.py defines these CBs only without hc)
        cb_reserve_back(cb_ones_full, 1);
        cb_reserve_back(cb_fold, 1);
        cb_reserve_back(cb_eye, 1);
        volatile tt_l1_ptr uint16_t* ones = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_ones_full));
        volatile tt_l1_ptr uint16_t* fold = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_fold));
        volatile tt_l1_ptr uint16_t* eye = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_eye));
        for (uint32_t i = 0; i < 1024; i++) {
            const uint32_t face = i / 256, row = (face / 2) * 16 + (i % 256) / 16, col = (face % 2) * 16 + i % 16;
            ones[i] = 0x3f80;
            fold[i] = row % batch == col % batch ? 0x3f80 : 0;
            eye[i] = row == col ? 0x3f80 : 0;
        }
        cb_push_back(cb_ones_full, 1);
        cb_push_back(cb_fold, 1);
        cb_push_back(cb_eye, 1);
    }
    // verify rows: group gr's ring step (row gr * batch's word; rows mode leaves `ring` 0), kept here (compute writes
    // cb_dout once the layers run)
    // (verify rows: per user, user k of group gr = row gr * batch + k * kVR)
    uint32_t vring[groups * kUPG];
    for (uint32_t i = 0; i < groups * kUPG; i++) {
        vring[i] = kVRows ? head[kVRingCopy / 4 + i * kVR] : ring;
    }
    auto ring_of = [&](uint32_t gr) -> uint32_t { return vring[gr]; };
    if constexpr (verify_rows) {
        // the conv's row selections (see streamer_common.hpp), bf16 32x32 over view rows (row R is verify row
        // R % batch): S_j takes y row r - 3 + j; H_j,b takes history row r + j from block b of the two read
        // (verify rows: H_j,b per group, from its ring step). Zeroed, then the ones set: element (row, col) at
        // face (row / 16) * 2 + col / 16, (row % 16) * 16 + col % 16.
        cb_reserve_back(cb_shift, kShiftTiles);
        volatile tt_l1_ptr uint16_t* sel = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_shift));
        volatile tt_l1_ptr uint32_t* sel32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_shift));
        for (uint32_t w = 0; w < kShiftTiles * 512; w++) {
            sel32[w] = 0;
        }
        auto one = [&](uint32_t tile, uint32_t row, uint32_t col) {
            sel[tile * 1024 + ((row / 16) * 2 + col / 16) * 256 + (row % 16) * 16 + col % 16] = 0x3f80;
        };
        for (uint32_t blk = 0; blk < 32 / batch; blk++) {
            for (uint32_t r = 0; r < batch; r++) {
                const uint32_t row = blk * batch + r, k = r / kVR, rk = r % kVR;  // (user k's row rk)
                for (uint32_t j = 0; j < 3; j++) {
                    if (rk + j >= 3) {
                        one(j, row, row + j - 3);
                        continue;
                    }
                    if constexpr (kVRows) {
                        // the user's history row rk + j: ring slot s, block s / kVR (absolute), row k kVR + s % kVR
                        for (uint32_t gr = 0; gr < groups; gr++) {
                            const uint32_t s = (vring[gr * kUPG + k] + rk + j) % kRingSlots;
                            one(3 + 3 * (gr * kHistSlots + s / kVR) + j, row, blk * batch + k * kVR + s % kVR);
                        }
                    } else {
                        const uint32_t h = ring_of(0) % batch + r + j;  // history row r + j in the two blocks read
                        one(3 + 2 * j + (h >= batch ? 1 : 0), row, blk * batch + h % batch);
                    }
                }
            }
        }
        cb_push_back(cb_shift, kShiftTiles);
    }
    if constexpr (verify_pair) {
        // the conv's row selections (see streamer_common.hpp), bf16 32x32: [0] keeps the even rows, [1] moves
        // row R - 1 to odd row R, [2] moves row R + 1 to even row R
        cb_reserve_back(cb_shift, 3);
        volatile tt_l1_ptr uint16_t* sel = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_shift));
        for (uint32_t i = 0; i < 1024; i++) {
            const uint32_t face = i / 256, row = (face / 2) * 16 + (i % 256) / 16, col = (face % 2) * 16 + i % 16;
            sel[i] = row % 2 == 0 && col == row ? 0x3f80 : 0;
            sel[1024 + i] = row % 2 == 1 && col + 1 == row ? 0x3f80 : 0;
            sel[2048 + i] = row % 2 == 0 && col == row + 1 ? 0x3f80 : 0;
        }
        cb_push_back(cb_shift, 3);
    }

    volatile tt_l1_ptr uint32_t* ts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ts_addr);
    auto mark = [&](uint32_t l, uint32_t e) {
        R7_TRACE(3, l, e);
        if (ts_addr) {
            ts[l * kTsWords + e] = *clk;
            ts[l * kTsWords + 4 + e] = stall_cycles;
        }
        stall_cycles = 0;
    };
    stall_cycles = 0;
    // tt-strata P1 R3 (kMoe): runtime args 35 MoE core (0 / 1), 36 its ring role, 37 the bank of role + 1 (an even role's last half
    // blocks), 38 the routing records (DRAM, layers x kMoeRecWords words), 39 MoE weight copies, then per copy the W0/W1 and W2 tensor
    // addresses (layer l uses copy l % copies). The records go to cb_moe_rec for this RISC, the writer and compute.
    bool moe_core = false;
    uint32_t moe_role = 0, moe_next = 0, moe_copies = 1;
    volatile tt_l1_ptr uint32_t* moe_rec = nullptr;
    MoeStream moe;
    if constexpr (kMoe) {
        moe_core = get_arg_val<uint32_t>(35) == 1;
        moe_role = get_arg_val<uint32_t>(36);
        moe_next = get_arg_val<uint32_t>(37);
        moe_copies = get_arg_val<uint32_t>(39);
        moe.vc = vc;
        if (get_arg_val<uint32_t>(35) != 0 && get_arg_val<uint32_t>(35) != 3 && !kMoeRouter) {  // (the MoE and shared cores)
            cb_reserve_back(cb_moe_rec, layers);
            const InterleavedAddrGen<true> recs{.bank_base_address = get_arg_val<uint32_t>(38), .page_size = layers * kMoeRecBytes};
            noc_async_read(recs.get_noc_addr(0), get_write_ptr(cb_moe_rec), layers * kMoeRecBytes);
            noc_async_read_barrier();
            moe_rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_moe_rec));
            cb_push_back(cb_moe_rec, layers);
        }
    }
    // slice 3 (kMoeRouter): records from the hub (page l of cb_moe_rec, after the route semaphore); a router core's unit (runtime
    // args after the shared stream's address: the router stream's address, the core's slot 0 / 1 / 2) prefetched into ring 2
    const uint32_t moe_code = kMoe ? get_arg_val<uint32_t>(35) : 0;
    uint32_t router_addr = 0, router_slot = 0;
    if constexpr (kMoeRouter) {
        moe_rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_moe_rec));
        const uint32_t ra = 40 + 2 * moe_copies + 1;
        router_addr = get_arg_val<uint32_t>(ra);
        router_slot = get_arg_val<uint32_t>(ra + 1);
        if (kMoeBankPriority && moe_code != 1) {  // (j1..j3: hold the stream while the bank's MoE core streams its experts)
            prio_route = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_route));
            prio_bank = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_moe));
        }
    }
    volatile tt_l1_ptr uint32_t* route_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_route));
    // tt-strata P1 R2 (kHc, streamer_common.hpp): runtime args after the MoE ones: the DJ entry's 4 (its column count = this
    // streamer's units), the up entry's 4 (its 4 one-block columns through the DJ entry's geometry: count 2 on an up streamer, else
    // 0), the gamma tensor (DRAM: per GR copy and hidden tile j of the chip, its 4 branches' g as bf16 1 x 32 tiles, 256 B), the up
    // streamer's hidden tile (0xFFFFFFFF: none)
    const uint32_t hc_args =
        35 + (kMoe ? 5 + 2 * moe_copies + (kMoeShared ? 1 : 0) + (kMoeRouter ? 8 : 0) : 0);
    uint32_t hc_gamma = 0, hc_up_j = 0xFFFFFFFF, hc_layer_copies = 1, hc_final_copy = 0;
    if constexpr (kHc) {
        hc_gamma = get_arg_val<uint32_t>(hc_args + 8);
        hc_up_j = get_arg_val<uint32_t>(hc_args + 9);
        hc_layer_copies = get_arg_val<uint32_t>(hc_args + 10);  // (the layers' GR copies; GR g uses g % them)
        hc_final_copy = get_arg_val<uint32_t>(hc_args + 11);    // (R2 D2: the final mixer's copy, after them)
        // the views' zero tails (tiles 20..31 of every branch view, fp32 and bf16, and of the y view; the y view's tail is also the
        // gather round's zero source), E0 (ones in column 0), the ones row (tiny tile 0 of page 6), the post-op's Ea, Eb (fp32 32 x 32:
        // ones at (t, t) and (t, 16 + t), t <= 10)
        if constexpr (kNR > 1) {
            // (R7.1(a): the NR-row state zeroed, then the constants of streamer_common.hpp's page map: E0, the user selector, U_u, e_u,
            // Ind_h,u, E_i (fn_hcb: S_i's selection, row NR t + u from T view i's row of (b, t, u)))
            cb_reserve_back(cb_hc_r32, 4 * kHcRV);
            cb_reserve_back(cb_hc_r16, kHcR16Pages);
            volatile tt_l1_ptr uint32_t* r32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_hc_r32));
            for (uint32_t w = 0; w < 4 * kHcRV * 1024; w++) {
                r32[w] = 0;
            }
            // (all but the y view's data, kHcSlice tiny tiles from page kHcYView: the writer copies x0's slice there (hc_ycopy) as soon
            // as x0 is pushed above, without waiting for these pages, so its copy may land before this loop; zeroing it wiped R's start
            // (r71w2: R = 0 at the step start). NR = 1 zeroes the views' tails only, below)
            volatile tt_l1_ptr uint32_t* r16w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_hc_r16));
            constexpr uint32_t kY0 = kHcYView * 512, kY1 = kY0 + kHcSlice * kTileBytes / 4;
            for (uint32_t w = 0; w < kY0; w++) {
                r16w[w] = 0;
            }
            for (uint32_t w = kY1; w < kHcR16Pages * 512; w++) {
                r16w[w] = 0;
            }
            volatile tt_l1_ptr uint16_t* r16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_hc_r16));
            auto at = [](uint32_t row, uint32_t col) { return ((row / 16) * 2 + col / 16) * 256 + (row % 16) * 16 + col % 16; };
            auto tiny_at = [](uint32_t row, uint32_t col) { return (col / 16) * kNR * 16 + row * 16 + col % 16; };  // (an NR x 32 tile)
            for (uint32_t row = 0; row < 32; row++) {
                r16[kHcE0 * 1024 + at(row, 0)] = 0x3f80;
                for (uint32_t col = 0; col < 32; col++) {
                    r16[(kHcUPage + row % kNR) * 1024 + at(row, col)] = 0x3f80;
                }
            }
            for (uint32_t u = 0; u < kNR; u++) {
                for (uint32_t col = 0; col < 32; col++) {
                    if (col % kNR == u) {
                        r16[kHcOnesPage * 1024 + tiny_at(u, col)] = 0x3f80;
                        // (Ind_h,u: tiny tile 2 u + h, row 0 at the columns R of half h with R = u mod NR)
                        r16[kHcIndPage * 1024 + (2 * u + col / 16) * 32 * kNR + tiny_at(0, col)] = 0x3f80;
                    }
                    r16[kHcEuPage * 1024 + u * 32 * kNR + tiny_at(u, col)] = 0x3f80;
                }
            }
            for (uint32_t i = 0; i < kHcTViews; i++) {
                for (uint32_t R = 0; R < 32; R++) {
                    const uint32_t blk = 2 * i + R / 16, fr = R % 16;
                    if (blk >= 4 * kHcHalves) {
                        continue;
                    }
                    const uint32_t u = fr % kNR, par = (fr / kNR) % 2, k = (blk % kHcHalves) * kHcPerFace + fr / (2 * kNR);
                    const uint32_t t = 2 * k + par;
                    if (t <= 10) {
                        r16[(kHcEPage + i) * 1024 + at(kNR * t + u, R)] = 0x3f80;
                    }
                }
            }
            cb_push_back(cb_hc_r32, 4 * kHcRV);
            cb_push_back(cb_hc_r16, kHcR16Pages);
        }
    }
    if constexpr (kHc && kNR == 1) {
        cb_reserve_back(cb_hc_r32, 4);
        cb_reserve_back(cb_hc_r16, 7);
        cb_reserve_back(cb_hc_m, 2);
        volatile tt_l1_ptr uint32_t* r32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_hc_r32));
        volatile tt_l1_ptr uint32_t* r16 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_hc_r16));
        volatile tt_l1_ptr uint32_t* eab = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_hc_m));
        for (uint32_t v = 0; v < 4; v++) {
            for (uint32_t w = kHcSlice * 32; w < 1024; w++) {  // (fp32: a tiny tile is 32 words)
                r32[v * 1024 + w] = 0;
            }
        }
        for (uint32_t v = 0; v < 7; v++) {
            for (uint32_t w = (v == kHcE0 || v == 6) ? 0 : kHcSlice * 16; w < 512; w++) {  // (bf16: a tiny tile is 16 words)
                r16[v * 512 + w] = 0;
            }
        }
        volatile tt_l1_ptr uint16_t* e0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_hc_r16) + kHcE0 * 2048);
        for (uint32_t row = 0; row < 32; row++) {  // (element (row, 0): face (row / 16) * 2, its row row % 16, column 0)
            e0[((row / 16) * 2) * 256 + (row % 16) * 16] = 0x3f80;
        }
        volatile tt_l1_ptr uint16_t* ones = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_hc_r16) + 6 * 2048);
        for (uint32_t i = 0; i < 32; i++) {
            ones[i] = 0x3f80;
        }
        for (uint32_t w = 0; w < 2 * 1024; w++) {
            eab[w] = 0;
        }
        for (uint32_t t = 0; t <= 10; t++) {  // (fp32 (t, t): face 0, its row and column t; (t, 16 + t): page 1, face 1)
            eab[t * 16 + t] = 0x3f800000;
            eab[1024 + 256 + t * 16 + t] = 0x3f800000;
        }
        cb_push_back(cb_hc_r32, 4);
        cb_push_back(cb_hc_r16, 7);
        cb_push_back(cb_hc_m, 2);
    }
    // tt-strata P1 R2 D3 (kPle, streamer_common.hpp): runtime args after the HC ones: the PLE columns' entry args (count, address,
    // stride 0, 1 copy; the kQkvz entry's geometry), the w table (per streamer 4 bf16 1 x 32 tiles), the constants (bf16 32 x 32 views:
    // 0..2 the selection matrices, 3 + 5 b + 0..4 branch b's g, taps t0..t3), the conv ring (view slot * 4 + b), this streamer's index.
    // Layer kPleLayer's PLE inputs in compute's order: w (cb_ple_w), the PLE columns, then kPleC's blocks: 0 the selection views, 1 + b
    // branch b's g, t0..t3 and the conv rows h(t-9), h(t-6), h(t-3) (ring slots t, t + 3, t + 6 mod 9: fn_ple.ring_slots)
    const uint32_t ple_args = hc_args + 12;
    auto ple_stream = [&]() {
        const InterleavedAddrGen<true> wt{.bank_base_address = get_arg_val<uint32_t>(ple_args + 4), .page_size = 4 * kTileBytes};
        const InterleavedAddrGen<true> cst{.bank_base_address = get_arg_val<uint32_t>(ple_args + 5), .page_size = 2048};
        const InterleavedAddrGen<true> hring{.bank_base_address = get_arg_val<uint32_t>(ple_args + 6), .page_size = 2048};
        cb_reserve_back(cb_ple_w, 4);
        noc_async_read(wt.get_noc_addr(get_arg_val<uint32_t>(ple_args + 7)), get_write_ptr(cb_ple_w), 4 * kTileBytes);
        noc_async_read_barrier();
        cb_push_back(cb_ple_w, 4);
        stream_qkvz(bank_id, vc, slot, slots, 0, ple_args);
        const uint32_t t = ple_pos % kPleRing;
        for (uint32_t blk = 0; blk < 5; blk++) {
            const uint32_t l1 = ring_base + cursor.place<kPleC>();
            wait_for_room();
            if constexpr (kNR == 1) {
                const uint32_t n_const = blk == 0 ? 3 : 5, v0 = blk == 0 ? 0 : 3 + 5 * (blk - 1);
                for (uint32_t v = 0; v < n_const; v++) {
                    noc_async_read(cst.get_noc_addr(v0 + v), l1 + v * 2048, 2048);
                }
                for (uint32_t k = 0; blk > 0 && k < 3; k++) {
                    noc_async_read(hring.get_noc_addr(((t + 3 * k) % kPleRing) * 4 + blk - 1), l1 + (5 + k) * 2048, 2048);
                }
            } else if (blk == 0) {
                for (uint32_t v = 0; v < 3; v++) {
                    noc_async_read(cst.get_noc_addr(v), l1 + v * 2048, 2048);
                }
            } else {
                // (R7.1(a): the constants t0..t3, g_w (host pages 3 + (4 + kHcRV)(b) ..); the conv rows of row u at position ple_pos + u - 9,
                // - 6, - 3 (ring slots mod 16; one 1 x 32 tile j per 64 B there) into row u of view w's NR-row tiny tiles; the views' tails
                // (tiny tiles 20 ..) zero. A DRAM read keeps its source's offset mod NOC_DRAM_READ_ALIGNMENT_BYTES = 64 (noc_parameters.h:379;
                // the watcher's check, sanitize.h:746; the R4.3d hang): row u's 64 B tile lands whole at byte 64 u of its tiny tile, its
                // halves are put in place below, after the barrier)
                const uint32_t b = blk - 1;
                for (uint32_t w = 0; w < kHcRV; w++) {
                    // (the host's constants: 3 + 5 (kHcRV b + w) + 0..4 = g_w, t0_w..t3_w; NR = 1 the batch-1 pages)
                    const uint32_t v0 = 3 + 5 * (kHcRV * b + w);
                    for (uint32_t k = 0; k < 5; k++) {
                        noc_async_read(cst.get_noc_addr(v0 + k), l1 + (ple_vg(w) + k) * 2048, 2048);
                    }
                    for (uint32_t d = 0; d < 3; d++) {
                        const uint32_t view = l1 + ple_vh(d, w) * 2048;
                        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(view);
                        for (uint32_t q = ple_used(w) * kTileBytes / 4; q < 512; q++) {  // (the tail only: the reads fill the rest)
                            z[q] = 0;
                        }
                        for (uint32_t u = 0; u < kNR; u++) {
                            const uint32_t slot = (ple_pos + u + kPleRing - 9 + 3 * d) % kPleRing;
                            const uint64_t src = hring.get_noc_addr(slot * 4 + b);
                            for (uint32_t jj = 0; jj < ple_used(w); jj++) {
                                noc_async_read(src + (w * kHcTpv + jj) * 64, view + jj * kTileBytes + u * 64, 64);
                            }
                        }
                    }
                }
            }
            noc_async_read_barrier();
            if constexpr (kNR > 1) {
                if (blk > 0) {
                    // (the conv rows read above: in each used tiny tile 32 B chunk 2 u + h holds row u's half h, which belongs at chunk
                    // h NR + u (face h, row u); the reads were by NoC: invalidate first, cache.h:12)
                    invalidate_l1_cache();
                    for (uint32_t w = 0; w < kHcRV; w++) {
                        for (uint32_t d = 0; d < 3; d++) {
                            for (uint32_t jj = 0; jj < ple_used(w); jj++) {
                                volatile tt_l1_ptr uint32_t* p =
                                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + ple_vh(d, w) * 2048 + jj * kTileBytes);
                                uint32_t c[16 * kNR];
                                for (uint32_t i = 0; i < 16 * kNR; i++) {
                                    c[i] = p[i];
                                }
                                for (uint32_t u = 0; u < kNR; u++) {
                                    for (uint32_t h = 0; h < 2; h++) {
                                        for (uint32_t q = 0; q < 8; q++) {
                                            p[(h * kNR + u) * 8 + q] = c[(2 * u + h) * 8 + q];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            cb_push_back(cb_ple_c, Entry<kPleC>::sb);
        }
    };
    // one GR's weights (its copy) in consumption order: its DJ units, then an up streamer's 4 up columns and its gamma tiles
    auto hc_stream = [&](uint32_t copy) {
        stream_entry<kHcDJ>(bank_id, vc, slot, slots, copy, hc_args);
        if (hc_up_j != 0xFFFFFFFF) {
            // (the up entry's 4 one-block columns (K = sb tiles) in the DJ entry's geometry: as 2 columns of nkb = 2 blocks, the same
            // block slots j, j + 4, j + 8, j + 12 of its bank; one stream_entry instance for both)
            stream_entry<kHcDJ>(bank_id, vc, slot, slots, copy, hc_args + 4);
            const InterleavedAddrGen<true> gamma{.bank_base_address = hc_gamma, .page_size = 4 * kTileBytes};
            cb_reserve_back(cb_hc_g, 4);
            noc_async_read(gamma.get_noc_addr(copy * kHcSlice + hc_up_j), get_write_ptr(cb_hc_g), 4 * kTileBytes);
            noc_async_read_barrier();
            cb_push_back(cb_hc_g, 4);
        }
    };
    auto router_issue = [&](uint32_t l) {  // (the unit of layer copy l % copies: kRouterKt tiles, contiguous in this bank)
        cb_reserve_back(cb_moe_ring2, kRouterKt);
        const uint32_t l1 = get_write_ptr(cb_moe_ring2);
        const uint32_t addr = router_addr + ((l % moe_copies) * kRouterCopyTiles + router_slot * kRouterKt) * kRouterTile;
        const uint64_t base0 = get_noc_addr_from_bank_id<true>(bank_id, addr, 0);
        const uint64_t base1 = get_noc_addr_from_bank_id<true>(bank_id, addr, 1);
        noc_async_read_one_packet_set_state<true>(base0, kRouterPage, vc, 0);
        noc_async_read_one_packet_set_state<true>(base1, kRouterPage, vc, 1);
        noc_async_read_set_trid(kRouterTrid, 0);
        noc_async_read_set_trid(kRouterTrid, 1);
        for (uint32_t off = 0, p = 0; off < kRouterKt * kRouterTile; off += kRouterPage, p++) {
            const uint8_t noc = p & 1;
            noc_async_read_one_packet_with_state_with_trid(noc ? base1 : base0, off, l1 + off, kRouterTrid, noc);
        }
    };
    if constexpr (fc_in) {
        stream_entry<kQkvz>(bank_id, vc, slot, slots, 0);
    }
    if constexpr (kHcFuse) {
        // (R7.2 (1): the fusion units' columns, rounds 0..3 in order, through the DJ entry; runtime args after the HC ones: count,
        // address, stride 0, 1 copy)
        stream_entry<kHcDJ>(bank_id, vc, slot, slots, 0, hc_args + 12);
    }
    uint32_t g = 0, a = 0;  // GDN / attention layers so far
    for (uint32_t l = 0; l < layers; l++) {
        prio_layer = l;
        if constexpr (kHc) {
            if (kPle && l == kPleLayer) {
                ple_stream();  // (R2 D3: the PLE, before the layer's mixer GR read)
            }
            hc_stream((2 * l) % hc_layer_copies);  // (the mixer's GR)
        }
        if (is_attn(l)) {
            stream_entry<kQkvg>(bank_id, vc, slot, slots, a++);
        } else {
            if constexpr (kPle) {
                stream_qkvz(bank_id, vc, slot, slots, g, 4);  // (R2 D3: the one copy the PLE's columns share)
            } else {
                stream_entry<kQkvz>(bank_id, vc, slot, slots, g);
            }
            // this layer's taps and history, oldest first (see conv_step); a copy used again within the step
            // waits for the writer's write-back of its previous use
            const uint32_t row = first_row + g % gdn_copies;
            const uint32_t step = conv_step(ring, g, gdn_copies);
            if (g >= gdn_copies) {
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_local)), g - gdn_copies + 1);
            }
            cb_reserve_back(cb_conv_w, 4 * kBlk);
            // (row groups: one set of taps; group gr's history at gr * 3 * kBlk tiles, from its rows
            // gr * num_streamers * gdn_copies further, see the writer)
            cb_reserve_back(cb_conv_hist, groups * kHPG * kBlk);
            if (conv_bytes > 0) {
                for (uint32_t j = 0; j < 4; j++) {
                    noc_async_read(
                        taps.get_noc_addr(row, j * kBlkBytes), get_write_ptr(cb_conv_w) + j * kBlkBytes, conv_bytes);
                }
                // verify_rows: the two blocks holding ring slots step .. step + 2 (verify rows: per active group,
                // from its ring step, at its 3 slots of cb_conv_hist)
                for (uint32_t gr = 0; verify_rows && gr < groups; gr++) {
                    if (kVRows && !ag.has(gr)) {
                        continue;
                    }
                    // (verify rows: every block of the group's rings, in block order)
                    const uint32_t b0 = kVRows ? 0 : (conv_step(ring_of(gr), g, gdn_copies) % kRingSlots) / batch;
                    for (uint32_t j = 0; j < (kVRows ? kHistSlots : 2); j++) {
                        noc_async_read(
                            hist.get_noc_addr(
                                gr * num_streamers * gdn_copies + row, ((b0 + j) % kHistSlots) * kBlkBytes),
                            get_write_ptr(cb_conv_hist) + (gr * kHPG + j) * kBlkBytes,
                            conv_bytes);
                    }
                }
                for (uint32_t gr = 0; !verify_rows && gr < groups; gr++) {
                    if (!ag.has(gr)) {
                        continue;  // (an inactive group's history is neither read nor used)
                    }
                    for (uint32_t j = 0; j < 3; j++) {
                        noc_async_read(
                            hist.get_noc_addr(
                                gr * num_streamers * gdn_copies + row,
                                (rows_mode ? j : (step + j) % kHistSlots) * kBlkBytes),
                            get_write_ptr(cb_conv_hist) + (gr * kHPG + j) * kBlkBytes,
                            conv_bytes);
                    }
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_conv_w, 4 * kBlk);
            cb_push_back(cb_conv_hist, groups * kHPG * kBlk);
            g++;
        }
        mark(l, 0);
        if (kMoeRouter && moe_code == 3) {
            router_issue(l);  // (after the conv reads' barrier: the column arrives during the out-projection's stream)
        }
        stream_entry<kOut>(bank_id, vc, slot, slots, l);
        if constexpr (kHc) {
            hc_stream((2 * l + 1) % hc_layer_copies);  // (the MLP's GR)
        }
        mark(l, 1);
        if constexpr (kMoeRouter) {
            if (moe_code == 3) {
                noc_async_read_barrier_with_trid(kRouterTrid, 0);
                noc_async_read_barrier_with_trid(kRouterTrid, 1);
                cb_push_back(cb_moe_ring2, kRouterKt);
                if (ts_addr) {  // (timeline word 30: the router column in ring 2)
                    ts[l * kTsWords + 30] = *clk;
                }
            }
            // (the shared cores' gate|up blocks are static: streamed first, the record waited for after them, below)
            if (moe_code == 1) {
                noc_semaphore_wait_min(route_sem, l + 1);
                if (ts_addr) {  // (timeline word 26: the record of this layer seen by the MoE core)
                    ts[l * kTsWords + 26] = *clk;
                }
                cb_reserve_back(cb_moe_rec, 1);
                cb_push_back(cb_moe_rec, 1);
            }
        }
        if constexpr (kMoe) {
            // this role's blocks of the layer's experts (in the order compute takes them: every expert's W0/W1, then W2 iteration by
            // iteration over the experts)
            const uint32_t n = moe_core ? moe_rec[l * kMoeRecWords] : 0;
            const uint32_t copy = l % moe_copies;
            const uint32_t w01 = get_arg_val<uint32_t>(40 + 2 * copy), w2 = get_arg_val<uint32_t>(41 + 2 * copy);
            // (slice 2: this bank's shared-expert stream, layer copy `copy`; runtime arg 40 + 2 copies)
            const uint32_t shared = kMoeShared ? get_arg_val<uint32_t>(40 + 2 * moe_copies) + copy * kMoeSharedCopyTiles * kMoeTile8 : 0;
            if (kMoeShared && get_arg_val<uint32_t>(35) == 2) {
                for (uint32_t q = 0; q < 4; q++) {  // column role's gate | up, K quarter q
                    moe.block8(bank_id, shared + q * kMoeBlockTiles * kMoeTile8, kMoeBlockTiles * kMoeTile8);
                }
                if constexpr (kMoeRouter) {  // (its record page, read for the gate only after the writer's phase-2 token: no wait here)
                    cb_reserve_back(cb_moe_rec, 1);
                    cb_push_back(cb_moe_rec, 1);
                }
            }
            for (uint32_t k = 0; k < n; k++) {
                const uint32_t base = w01 + moe_rec[l * kMoeRecWords + kRecIds + k] * kMoeW01Bytes;
                if constexpr (kMoeSlice) {  // (the probe: an even role 3 blocks, the third from the odd bank on odd entries; odd 2)
                    const bool even = !(moe_role & 1), far = even && (k & 1);
                    for (uint32_t b = even ? 0 : 2; b < (even ? (far ? 2 : 3) : 4); b++) {
                        moe.block(bank_id, base + b * kMoeBlock);
                    }
                    if (far) {
                        moe.block(moe_next, base);
                    }
                    continue;
                }
                for (uint32_t b = (moe_role & 1) ? 2 : 0; b < 10; b++) {
                    moe.block(bank_id, base + b * kMoeBlock);
                }
                for (uint32_t b = 0; !(moe_role & 1) && b < 2; b++) {
                    moe.block(moe_next, base + b * kMoeBlock);
                }
            }
            mark(l, 2);
            for (uint32_t it = 0; it < 3; it++) {
                for (uint32_t k = 0; k < n; k++) {
                    const uint32_t base = w2 + moe_rec[l * kMoeRecWords + kRecIds + k] * kMoeW2Bytes;
                    if constexpr (kMoeSlice) {  // (the probe: one W2 block an entry, in the first iteration)
                        if (it == 0) {
                            moe.block(bank_id, base);
                        }
                        continue;
                    }
                    for (uint32_t b = 2 * it; b < (it < 2 ? 2 * it + 2 : 5); b++) {
                        moe.block(bank_id, base + b * kMoeBlock);
                    }
                }
                if (kMoeShared && moe_core) {  // the iteration's shared down block: [5 K x 4] (iterations 0, 1) or [5 K x 2]
                    moe.block8(bank_id, shared + (kMoeSharedDown + 20 * it) * kMoeTile8, (it < 2 ? 20 : 10) * kMoeTile8);
                }
            }
            moe.drain();
            mark(l, 3);
            if (kMoeRouter && moe_core) {  // (slice 3: this layer's expert blocks in; the bank's other cores may stream again)
                const uint32_t pa = 40 + 2 * moe_copies + 3;
                for (uint32_t p = 0; p < 3; p++) {
                    noc_semaphore_inc(
                        get_noc_addr(get_arg_val<uint32_t>(pa + 2 * p), get_arg_val<uint32_t>(pa + 2 * p + 1), get_semaphore(sem_moe)), 1);
                }
            }
        } else {
            stream_entry<kGateUp>(bank_id, vc, slot, slots, l);
            mark(l, 2);
            stream_entry<kDown>(bank_id, vc, slot, slots, l);
            mark(l, 3);
        }
    }
    if constexpr (lm_head) {
        if constexpr (kHc) {
            hc_stream(hc_final_copy);  // (R2 D2: the final mixer)
        }
        stream_entry<kHead>(bank_id, vc, slot, slots, 0);
    }
    // (every stream above is retired; the read buffer's transaction id back to 0 on both NOCs, so the core's next kernels read untagged:
    // docs/tt/prefill-rp1-slab-moe.md, the two-NOC wait principle; tt-metal checks it in dynamic-NOC mode, brisc.cc:700)
    noc_async_read_set_trid(0, 0);
    noc_async_read_set_trid(0, 1);
}
