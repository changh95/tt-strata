// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Resident MLP hub (BRISC, one core per chip): pure data movement between the streamers and the fabric.
// Per layer l (slot parity p = l & 1):
//   1. wait until every streamer has written its down columns into slot[p][chip] (gather semaphore),
//   2. line-multicast slot[p][chip] over fabric into slot[p][chip] of every peer hub (fused increment
//      of the peers' CCL semaphore of parity p), wait for the peers' slots. A peer that already has
//      layer l's slots runs ahead and sends layer l + 1's while a slower peer's layer l packets are still
//      in flight, so the two parities count on separate semaphores (a peer cannot get two layers ahead:
//      layer l + 2 needs this chip's layer l + 1 slot, sent after its layer l wait),
//   3. multicast slot[p][0 .. num_chips) to the streamers' partial slots and bump their slots semaphore,
//      one multicast per rectangle of a cover of exactly the streamer cores: the slots are allocated on the
//      streamers only, so any other core under a multicast could hold a CB at that address.
// The last layer's slots stay on the hub for the host to read back (and are also multicast when
// mcast_last is set, for a stage that runs after the last layer).
//
// Compile-time args: 0 num_chips, 1 chip, 2 vector_bytes, 3 packet_bytes, 4 layers, 5 num_streamers,
//   6 sem_gather id, 7 sem_slots id, 8 sem_flag id (local word holding the value multicast into the
//   streamers' slots semaphore), 9 mcast_last, 10 header CB (holds the packet headers when they exceed the
//   per-RISC header pool), 11 published, 12 sem_addr
// Runtime args: 0 slots_addr, 1, 2 ccl semaphore addresses of parity 0, 1 (global semaphores), 3 streamer
// slots addr, 4 rectangles, then per rectangle noc x0, y0, x1, y1, cores, then FabricConnectionManager
// args (fwd, bwd).
// published: the slots are this core's CB 0 (the same address on every chip); a streamer sends the
// streamers' x address into sem_addr and the hub multicasts its slots address into the streamers'
// sem_addr. The hub's compute sums each round's slots into CB 2 and only x is multicast. Arg 0 is then a
// DRAM buffer (0 = none) that gets the last layer's x, arg 3 is unused.
//
// feed (batch 1, with the lm_head): after the last layer the hub writes the next step's token state, so
// steps can run back to back with no host in between. It waits for the streamers' argmax records (one
// more gather count each), reduces them to (order key, vocab id), exchanges that 16 B record with every
// peer hub over fabric and picks the same token on every chip (largest key, then smallest id, the host's
// rule). Then into tok (DRAM): ring + 1 and pos + 1, the token's embedding row as x0 and the rope tiles of
// pos + 1 (expanded from the rope table's compact entry, see expand_rope); into out: (token, pos + 1).
// Counts on the global semaphores are monotonic: a peer can start the next step and count into this chip
// before this hub ends, so nothing is reset here. A per-hub launch counter gives each launch its base; the
// host zeroes all of them while the device is idle.
// Compile-time args 13 feed, 14 max_pos, 15 tok page bytes, 16 rope offset in tok, 17 rope bytes, 18 feed
// kind, 19 rope offset in the peer's tok, 20 embedding row bytes.
// Runtime args (feed), after the rectangles: argmax records, candidate slots (L1, num_chips x 16 B, same
// address on every chip), candidate semaphore, launch counter, tok, embedding table, rope table (a page per
// position: cos then sin of its ROT / 2 rotation angles as bf16, kRopeEntry bytes), out, sampling
// parameters, then the peer's tok (verify kinds).
//
// Taps (DFlash2 drafter context, compile-time args 22 n_taps <= 5, 23 .. 27 the tap rounds, 28 hidden tiles): after a
// tap round
// (round 2 l + 1 holds x after decoder layer l) the hub writes this chip's hidden columns [chip H / n, (chip + 1) H /
// n) of every row of x into the tap's DRAM tensor (runtime args after the feed's: n_taps addresses), a [rows, H / n]
// bf16 TILE tensor padded to 32 rows: row u of the batch x 32 tile t goes to row u of 32x32 tile t (rows >= batch
// are never written). Published mode only; the writes go out after the round's multicast.
//
// Runtime arg after the taps' (before the fabric's): an optional L1 timeline (0 = off), kHubTs words per round.
// Compile-time arg 29 links (1 / 2): with 2 the fabric args hold a second set (fwd, bwd) on the neighbours' second
// link, and each vector's odd packets go over it (the peers count all packets on the same semaphores).
// Compile-time arg 30 mc_nocs (1 / 2): with 2, x goes to the streamers half over NOC 0 and half over NOC 1.
//
// Compile-time arg 21 sample (feed kind 0): the records are the streamers' top-k lists and the candidate slots
// the chips' (sampling::kListBytes each); the token is drawn from them with the sampling parameters (DRAM, 16 words,
// the first 4 used, see sampling.hpp) instead of taken as the argmax.
//
// Feed kinds 1 and 2 run MTP speculative decode with no host between steps: the main model's verify step
// (kind 1, rows t at p and draft d at p + 1) and the draft model's (kind 2, see mtp.py) alternate, each
// writing the other's token state (words: 0 ring, 1 / 2 positions, 4 GDN state slot, 5 draft (main) or
// accept (draft), 6 t (main) or a0 (draft), 7 a1, 8 / 9 the main model's ring and slot, 10 base: the
// draft model's positions are the main model's minus base, so its KV cache starts where its entries do).
// Both rows' greedy tokens are reduced (the 16 B candidate record holds both).
//   kind 1: accept = a0 == d; the draft model's entries are (a0, x row 0) at p and (a1, x row 1) at p + 1
//     (x0 = both embedding rows, then this step's x); out = (accept, a0, a1, p).
//   kind 2: d' = its row-accept token; the main model continues at p' = p + 1 + accept with rows
//     (accept ? a1 : a0, d'), ring + 1 + accept and slot ^ accept; out = (d', t', p').
//
// Rows mode (feed kind 0, kernels/active_rows.hpp): every row of the batch is a user. Each active row (token state
// word kTokActive) gets its own token: the argmax, or a draw with its own parameters (16 words per row). The records
// and candidate slots hold one entry per row ([row][streamer] lists when sampling). Into tok: each active row's
// position + 1, its embedding row as its row of x0 and the rope tiles of its new position; inactive rows and the
// other head words are kept. Into out: per row (token, position + 1, 1) for an active row, (0, position, 0) for an
// inactive one, 16 B each.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "cpp/ttnn/operations/ccl/common/kernels/minimal_ccl_common.hpp"
#include "sampling.hpp"
#include "qsa_xchg.hpp"
#include "active_rows.hpp"
#include "r7_trace.hpp"  // (R7.1 incident 2: the watcher hang probe)

constexpr uint32_t num_chips = get_compile_time_arg_val(0);
constexpr uint32_t chip = get_compile_time_arg_val(1);
constexpr uint32_t vector_bytes = get_compile_time_arg_val(2);
constexpr uint32_t packet_bytes = get_compile_time_arg_val(3);
constexpr uint32_t layers = get_compile_time_arg_val(4);
constexpr uint32_t num_streamers = get_compile_time_arg_val(5);
constexpr uint32_t sem_gather = get_compile_time_arg_val(6);
constexpr uint32_t sem_slots = get_compile_time_arg_val(7);
constexpr bool mcast_last = get_compile_time_arg_val(9) != 0;
constexpr uint32_t sem_flag = get_compile_time_arg_val(8);
constexpr uint32_t cb_headers = get_compile_time_arg_val(10);
constexpr bool published = get_compile_time_arg_val(11) != 0;
constexpr uint32_t sem_addr = get_compile_time_arg_val(12);
constexpr bool feed = get_compile_time_arg_val(13) != 0;
constexpr uint32_t max_pos = get_compile_time_arg_val(14);
constexpr uint32_t tok_bytes = get_compile_time_arg_val(15);
constexpr uint32_t rope_off = get_compile_time_arg_val(16);
constexpr uint32_t rope_bytes = get_compile_time_arg_val(17);
constexpr uint32_t feed_kind = get_compile_time_arg_val(18);
constexpr uint32_t peer_rope_off = get_compile_time_arg_val(19);
constexpr uint32_t row_bytes = get_compile_time_arg_val(20);
constexpr uint32_t kBatch = vector_bytes / row_bytes;  // rows of the launch (row_bytes: one embedding row)
constexpr uint32_t rows = feed_kind > 0 ? 2 : (rows_mode ? kBatch : 1);  // tokens per launch (per row group)
// row groups (rows mode): the feed draws the rows of every group (global row g * rows + u); its records, candidates and
// outputs cover them all, its staging takes one group at a time
constexpr uint32_t kFeedRows = rows_mode ? rows * groups : rows;
constexpr bool sample = get_compile_time_arg_val(21) != 0;
static_assert(!sample || (feed && feed_kind == 0), "sampling feeds batch 1 or the rows of a rows-mode batch");
constexpr uint32_t kListWords = 2 * sampling::kTopK;
// a chip's candidate slot: per row a list (sampling) or (key, index) (at least 16 B)
constexpr uint32_t kCandWords = sample ? kFeedRows * kListWords : (2 * kFeedRows > 4 ? 2 * kFeedRows : 4);
constexpr uint32_t cand_bytes = 4 * kCandWords;
// the candidates go to the other hubs in fabric packets of packet_bytes (32 sampled rows' lists: two)
constexpr uint32_t cand_packets = (cand_bytes + packet_bytes - 1) / packet_bytes;
static_assert(
    groups == 1 || (feed && cand_bytes >= 64), "row groups run with the feed (their active groups, CCL bases)");
constexpr uint32_t n_taps = get_compile_time_arg_val(22);
static_assert(n_taps <= 5 && (n_taps == 0 || published), "taps are written from the summed x");
constexpr uint32_t tap_rounds[5] = {
    get_compile_time_arg_val(23),
    get_compile_time_arg_val(24),
    get_compile_time_arg_val(25),
    get_compile_time_arg_val(26),
    get_compile_time_arg_val(27)};
constexpr uint32_t hidden_tiles = get_compile_time_arg_val(28);
constexpr uint32_t kHubTs = 8;  // timeline words per round (sub-round with groups)
// (row groups: the taps of verify rows, DB1 — group g's rows at rows g * kBatch .. of the tap tiles)
static_assert(
    groups == 1 || n_taps == 0 || (groups * kBatch <= 32 && 16 % kBatch == 0), "taps: a group's rows in a face");
// fabric links to each neighbour: with 2, the odd packets of a vector go over the second link
constexpr uint32_t links = get_compile_time_arg_val(29);
static_assert(links == 1 || links == 2, "one or two fabric links");
// NOCs x is multicast to the streamers over (2: half on each; this core runs nothing else on NOC 1)
constexpr uint32_t mc_nocs = get_compile_time_arg_val(30);
constexpr uint32_t kTapTile = 2048;                          // a bf16 32x32 tile of a tap tensor
constexpr uint32_t kRowsTile = vector_bytes / hidden_tiles;  // a batch x 32 bf16 tile of x
// O-1c (named arg hub_bfp8): the partial slots hold bfp8 (17 / 32 of bf16's bytes: half the fabric traffic of the
// all-reduce); the compute sums them into bf16 x
constexpr bool kHubBfp8 = get_named_compile_time_arg_val("hub_bfp8") != 0;
// (the streamers write each tile's exponent / mantissa sections into bfp8 32x32 views of four tiles: the compute sums
// 32x32 views either way, x stays bf16 32x32 views)
constexpr uint32_t slot_bytes = kHubBfp8 ? vector_bytes / 2048 * 1088 : vector_bytes;
constexpr uint32_t slot_pages = vector_bytes / 2048;  // CB 0 pages (32x32 views) of one chip's slot
constexpr uint32_t x_pages = vector_bytes / 2048;     // CB 2 pages of x
static_assert(!kHubBfp8 || published, "bfp8 slots: the compute sums them");
// O-1c accuracy (named arg hub_res): the residual is added here, in fp32 DEST, not folded into chip 0's bfp8 partial
// — x (CB 2) holds an entry per active group (the k-th active group's: entry k), each round's x written over the
// previous one, which the compute reads as the residual; x0 of the token state there first (named arg tok_x0, group g
// at tok_x0 + g vector_bytes)
constexpr bool kHubRes = get_named_compile_time_arg_val("hub_res") != 0;
// O-1d (named arg hub_slots: 2 or 4): sub-round s all-reduces through slot s % kSlots. With bfp8 slots four fit L1, so
// a round's groups (G <= 4) are all sent before the first is finished — none waits for a slot to be summed. Four
// slots: the streamers count parities 2 / 3 in a second gather word (named arg sem_gather2)
constexpr uint32_t kSlots = get_named_compile_time_arg_val("hub_slots");
constexpr uint32_t sem_gather2 = get_named_compile_time_arg_val("sem_gather2");
// O-1f (named arg fabric_ring, RESIDENT_FABRIC_RING with FABRIC_1D_RING): the four chips are a ring (each one's two
// neighbours), so a packet reaches its peers both ways — packets alternate between n / 2 hops forward + (n - 1) / 2
// backward and the reverse, each peer still getting every packet once: a link direction carries 1.5 slots a sub-round
// instead of the line's 3 at its end links. (Line: forward to the chips after this one, backward to those before.)
constexpr bool kRing = get_named_compile_time_arg_val("fabric_ring") != 0;
constexpr bool kEarly = get_named_compile_time_arg_val("hub_early") != 0;  // (O-1g, RESIDENT_HUB_EARLY)
// (the hop scheme of data packet p: with two link sets alternating on p & 1, on p >> 1 so each set carries both)
FORCE_INLINE uint32_t alt_of(uint32_t p) { return links > 1 ? (p >> 1) & 1 : p & 1; }
FORCE_INLINE uint8_t hops_of(uint32_t dir, uint32_t alt) {
    if constexpr (kRing) {
        return static_cast<uint8_t>((dir == 0) == (alt == 0) ? num_chips / 2 : (num_chips - 1) / 2);
    } else {
        return static_cast<uint8_t>(dir == 0 ? num_chips - 1 - chip : chip);
    }
}
constexpr uint32_t kTokX0 = get_named_compile_time_arg_val("tok_x0");
static_assert(!kHubRes || (kHubBfp8 && groups > 1), "the hub residual: row groups with bfp8 partials");
static_assert(kSlots == 2 || (kSlots == 4 && groups > 1), "two slots, or four with row groups");
// (row groups: the records go to the slots once every sub-round of the step is summed — the streamers wait for the
// last slots semaphore first — so both parities' slots hold them; bf16 slots fit them in parity 0 alone)
static_assert(
    groups == 1 || num_streamers * kFeedRows * (sample ? sampling::kListBytes : 16) <= 2 * num_chips * slot_bytes,
    "row groups: the records fit the slots");
constexpr uint32_t kTapTiles = hidden_tiles / num_chips;     // this chip's hidden tiles

// this chip's columns of x (batch x 32 tiles at `x`) into the tap tensor at `addr` (rows of 32x32 tiles; row group g
// into rows g * batch ..)
void write_tap(uint32_t x, uint32_t addr, uint32_t g) {
    const InterleavedAddrGen<true> tap{.bank_base_address = addr, .page_size = kTapTile};
    constexpr uint32_t face_rows = kRowsTile / 2;  // one face of a batch x 32 tile: batch rows of 32 B
    const uint32_t r0 = g * (face_rows / 32), at = (r0 / 16) * 1024 + (r0 % 16) * 32;
    for (uint32_t t = 0; t < kTapTiles; t++) {
        const uint32_t src = x + (chip * kTapTiles + t) * kRowsTile;
        noc_async_write(src, tap.get_noc_addr(t, at), face_rows);
        noc_async_write(src + face_rows, tap.get_noc_addr(t, at + 512), face_rows);
    }
}
constexpr uint32_t packets_per_vector = (slot_bytes + packet_bytes - 1) / packet_bytes;
constexpr uint32_t kRopeEntry = 128;  // compact rope table page: cos[32] | sin[32] bf16
static_assert(rope_bytes == 3 * 2048, "the token state's rope tiles: cos, sin, -sin");
// tt-strata P1 R3 slice 3 (named arg moe_router; tt/resident/fn_moe.py "slice 3", hub_chip_entry / hub_tp_record are this phase's
// integer mirror): the TP router. After the mixer round of layer l the hub takes its kRouteLocal local slots as they come (each counted
// in a word of its own: its 4 column owners' lists of kRouteK packed keys and ids, merged one by one; the gate core's partial) into this
// chip's exchange entry (keys, ids, the gate partial in Q16), sends it to every other hub over the fabric (a fused write + count into
// the receiver's word for this chip, one packet each way, like the feed's candidates) and merges the other chips' entries one by one as
// they come (larger packed key, then smaller id). Then the record in two phases: first n and the local ids (words 0..11, multicast
// into every streamer's record page l, their route semaphore set to l + 1: the MoE readers start streaming), then the weights and the
// gate in Q16 (sampling.hpp exp_q16; the data-movement cores have no FPU) with the whole record and their route_w semaphore.
// Runtime args after the timeline's: the streamers' record buffer address, the route lists address (this core's L1 tensor of 512
// words: the local slots at word 0, their counts at kRouteCnt, the exchange at kXchOff (2 parities x num_chips entries of kXchWords),
// the counts per sending chip at kXchCnt, the route flag at 352, the phase-1 record staged at 384, the whole record at 416).
constexpr bool kMoeRouter = get_named_compile_time_arg_val("moe_router") != 0;
// tt-strata P1 R2 (named arg hc): 3 rounds per half-layer (the GR read's DJ and gather rounds, then the block's), so the MoE routing
// phase follows the MLP half's gather round (6 l + 4) and its marks sit in rounds 6 l + 4 / 6 l + 5
constexpr bool kHc = get_named_compile_time_arg_val("hc") != 0;
// (R2 D3, named arg ple: the PLE's round 6 before layer 1's; the later layers' rounds one later, streamer_common.hpp hc_r0)
constexpr bool kPle = get_named_compile_time_arg_val("ple") != 0;
// (R7.2 (1), named arg hc_fuse: the MTP draft model's input fusion in rounds 0..3, the layers' rounds 4 later; streamer_common.hpp)
constexpr uint32_t kHcFuseRounds = get_named_compile_time_arg_val("hc_fuse") != 0 ? 4 : 0;
constexpr uint32_t hc_r0(uint32_t l) { return kHcFuseRounds + 6 * l + (kPle && l >= 1 ? 1 : 0); }
constexpr uint32_t kRouteK = 10, kRouteListWords = 2 * kRouteK, kRouterCols = 4, kRouteLocal = kRouterCols + 1;
// (tt-strata P1 R7.1(b), named arg moe_rows: a verify of 2 rows routes each row on its own — per local slot a list per row (row r at
// + r kRouteListWords), an exchange entry of a row entry each (row r at + r kXchRowWords, one packet), the record of the rows' union
// (fn_moe.hub_tp_record_rows); one row: the layout above, word for word)
constexpr uint32_t kMoeRows = kMoeRouter ? get_named_compile_time_arg_val("moe_rows") : 1;
constexpr uint32_t kPerChip = 128, kXchRowWords = 24, kXchWords = kXchRowWords * kMoeRows, kRouteSlotWords = kRouteListWords * kMoeRows;
constexpr uint32_t kRecWords = kMoeRows == 1 ? 32 : 96, kRecMax = 10 * kMoeRows, kRecGate = 1, kRecIds = 1 + kMoeRows;
constexpr uint32_t kRecGid = kRecIds + kRecMax * (1 + kMoeRows), kRecPhase1Bytes = ((kRecIds + kRecMax) * 4 + 15) & ~15u;
constexpr uint32_t kRouteCnt = kMoeRows == 1 ? 120 : 208, kXchOff = kMoeRows == 1 ? 128 : 224;
constexpr uint32_t kXchCnt = kMoeRows == 1 ? 336 : kXchOff + 2 * 4 * kXchWords, kRflag = kMoeRows == 1 ? 352 : kXchCnt + 16;
constexpr uint32_t kRec1 = kMoeRows == 1 ? 384 : kRflag + 16, kRec2 = kMoeRows == 1 ? 416 : kRec1 + kRecWords;
static_assert(!kMoeRouter || num_chips == 4, "the TP router: 4 chips of 128 experts");
static_assert(kMoeRows == 1 || kMoeRows == 2, "one row, or a verify of 2");
static_assert(kRouteLocal * kRouteSlotWords <= kRouteCnt && kRouteCnt + kRouteLocal <= kXchOff, "the local slots, then their counts");
static_assert(kXchOff + 2 * 4 * kXchWords <= kXchCnt, "the exchange slots below their counts");
static_assert(kRec2 + kRecWords <= (kMoeRows == 1 ? 512 : 1024) && (kMoeRows > 1 || kRecPhase1Bytes == 48), "model.py moe_lists_t");
// tt-strata P1 R4.3d (named args qsa, qsa_cs, attn_interval; qsa_xchg.hpp): the chip-split selection's exchange — per QSA layer of a
// step with more than kCsMinBlocks complete blocks, after the layer's x_in round (the attention mixer runs; this hub only waits for its
// output), three rounds relaying the leader's entry to the other hubs and their entries back. Runtime args after the router's: this
// hub's exchange buffer (L1, qsa_xchg::kXWords words, the same address on every chip), the leader's NOC x, y, its receive area, the
// token state (the position decides the switch, as on every attention core). Timeline words 6, 7 of the x_in round (the leader's
// round-1 entry in, round 1 relayed) and of the next round (rounds 2, 3 relayed).
constexpr bool kQsaCs = get_named_compile_time_arg_val("qsa") != 0 && get_named_compile_time_arg_val("qsa_cs") != 0;
constexpr uint32_t kAttnInterval = get_named_compile_time_arg_val("attn_interval");
constexpr bool kCsProbe = kQsaCs && get_named_compile_time_arg_val("qsa_cs_probe") != 0;  // (qsa_xchg.hpp probe_wait)
static_assert(!kQsaCs || num_chips == qsa_xchg::kChips, "R4.3d: four chips");
constexpr uint32_t num_headers = 2 * packets_per_vector * 2 + (feed ? 2 * cand_packets : 0) + (groups > 1 ? 4 : 0) +
                                 (kMoeRouter ? 4 : 0) + (kQsaCs ? 2 * qsa_xchg::kRounds : 0);
constexpr bool pooled = num_headers <= NUM_PACKET_HEADERS / MaxDMProcessorsPerCoreType;

// row `row` (row_bytes, in L1) as row u of the R x 32 tiles at `dst` (face rows of 32 B)
template <uint32_t R = 2>
void scatter_row(uint32_t row, uint32_t dst, uint32_t u) {
    volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    for (uint32_t t = 0; t < row_bytes / 64; t++) {
        for (uint32_t f = 0; f < 2; f++) {
            for (uint32_t w = 0; w < 8; w++) {
                out[t * 16 * R + (f * R + u) * 8 + w] = src[t * 16 + f * 8 + w];
            }
        }
    }
}

// the compact rope entry at `src` (cos[32] | sin[32] bf16) as the token state's cos, sin and -sin tiles at `dst`:
// bf16 32x32 tiles whose rows all equal the vector (faces 0 and 2 hold its first 16 values, faces 1 and 3 the
// rest; model.py tile_bytes_rows_replicated). -sin flips the sign bits, which is exact
void expand_rope(uint32_t src, uint32_t dst) {
    volatile tt_l1_ptr uint32_t* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    uint32_t v[16];
    for (uint32_t t = 0; t < 3; t++) {
        const uint32_t flip = t == 2 ? 0x80008000u : 0;
        for (uint32_t w = 0; w < 16; w++) {
            v[w] = in[(t == 0 ? 0 : 16) + w] ^ flip;
        }
        for (uint32_t f = 0; f < 4; f++) {
            const uint32_t* half = v + (f & 1) * 8;
            for (uint32_t r = 0; r < 16; r++) {
                for (uint32_t w = 0; w < 8; w++) {
                    out[t * 512 + f * 128 + r * 8 + w] = half[w];
                }
            }
        }
    }
}

// feed kinds 1 and 2 (see above); h: this launch's token state head (64 B, in L1 at `stage`); rope_c: L1 scratch
// for the two compact rope entries
void feed_verify(
    volatile tt_l1_ptr uint32_t* h,
    const uint32_t* best,
    uint32_t stage,
    uint32_t embed_addr,
    uint32_t rope_addr,
    uint32_t peer_tok_addr,
    uint32_t out_addr,
    uint32_t x_addr,
    uint32_t rope_c) {
    // stage: head | peer head | x0 (kind 1: 2 vectors) | rope (2 rows) | 2 embedding rows
    const uint32_t ph = stage + 64, x0 = stage + 128;
    const uint32_t x0_bytes = (feed_kind == 1 ? 2 : 1) * vector_bytes;
    const uint32_t rope = x0 + x0_bytes, rows_l1 = rope + 2 * rope_bytes;
    volatile tt_l1_ptr uint32_t* g = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ph);
    const uint32_t a0 = best[0], a1 = best[1];
    uint32_t p, toks[2];
    for (uint32_t i = 0; i < 16; i++) {
        g[i] = 0;
    }
    uint32_t rope_p;  // the peer's position of row 0
    if constexpr (feed_kind == 1) {
        p = h[1];
        rope_p = p - h[10];
        const uint32_t accept = a0 == h[5];
        toks[0] = a0;
        toks[1] = a1;
        g[1] = rope_p;
        g[2] = rope_p + 1;
        g[10] = h[10];
        g[5] = accept;
        g[6] = a0;
        g[7] = a1;
        g[8] = h[0];
        g[9] = h[4];
        // out: (accept, a0, a1, p), written below from the head block
        h[0] = accept;
        h[1] = a0;
        h[2] = a1;
        h[3] = p;
    } else {
        const uint32_t accept = h[5];
        p = h[1] + h[10] + 1 + accept;
        rope_p = p;
        g[10] = h[10];
        const uint32_t d = accept ? a1 : a0, t = accept ? h[7] : h[6];
        toks[0] = t;
        toks[1] = d;
        g[0] = h[8] + 1 + accept;
        g[1] = p;
        g[2] = p + 1;
        g[4] = h[9] ^ accept;
        g[5] = d;
        g[6] = t;
        h[0] = d;
        h[1] = t;
        h[2] = p;
        h[3] = 0;
    }
    const uint32_t r0 = rope_p < max_pos ? rope_p : max_pos - 1;
    const uint32_t r1 = rope_p + 1 < max_pos ? rope_p + 1 : max_pos - 1;
    const InterleavedAddrGen<true> emb{.bank_base_address = embed_addr, .page_size = row_bytes};
    const InterleavedAddrGen<true> rtab{.bank_base_address = rope_addr, .page_size = kRopeEntry};
    noc_async_read(emb.get_noc_addr(toks[0]), rows_l1, row_bytes);
    noc_async_read(emb.get_noc_addr(toks[1]), rows_l1 + row_bytes, row_bytes);
    noc_async_read(rtab.get_noc_addr(r0), rope_c, kRopeEntry);
    noc_async_read(rtab.get_noc_addr(r1), rope_c + kRopeEntry, kRopeEntry);
    if constexpr (feed_kind == 1) {
        noc_async_read(get_noc_addr(x_addr), x0 + vector_bytes, vector_bytes);  // this step's x (row 0, 1)
    }
    noc_async_read_barrier();
    expand_rope(rope_c, rope);
    expand_rope(rope_c + kRopeEntry, rope + rope_bytes);
    scatter_row(rows_l1, x0, 0);
    scatter_row(rows_l1 + row_bytes, x0, 1);
    const InterleavedAddrGen<true> peer{.bank_base_address = peer_tok_addr, .page_size = 64};
    noc_async_write(ph, peer.get_noc_addr(0), 64);
    noc_async_write(x0, peer.get_noc_addr(0, 64), x0_bytes);
    noc_async_write(rope, peer.get_noc_addr(0, peer_rope_off), 2 * rope_bytes);
    const InterleavedAddrGen<true> out{.bank_base_address = out_addr, .page_size = 64};
    noc_async_write(stage, out.get_noc_addr(0), 64);
    noc_async_write_barrier();
}

// tt-strata P1 R7.2 (1)(B) (named arg feed_hc, with hc: Flash-Next's MTP two-model loop, tt/resident/fn_mtp.py; r2_check verify3 --fed):
// feed kinds 1 / 2 as feed_verify's head words, but every chip writes only its own slice of the peer's vector (hidden tiles [20 c,
// 20 c + 20), kQTiles 2-row tiles) from a column-quarter table in DRAM (row t: this chip's 640 bf16 columns, kQRowBytes a page):
//   kind 1 (the main model): rows T_E[a0], T_E[a1] (fn_mtp.te_table: the fusion's embedding half by token; a teacher-forced pair — head
//     word 11 set — T_E of words 12, 13) into the draft's vector 4,
//     the draft's positions p - base, p + 1 - base; the draft's vectors 0..3 (the main's residual h) are the main streamers' (feed_h);
//   kind 2 (the draft model): the embedding rows of t' and d' into the main's x0 (vector 0; its PLE e row comes from the host: model.py
//     ple_ext), and the main's word 14 (prev, the chunked GDN's) = accept.
// Both: the rope tiles of the rows' positions, then with QSA in place (named arg qsa) those of their open blocks' starts (q - q % 4),
// at the peer's rope offset (compile arg 19).
constexpr bool kFeedHc = get_named_compile_time_arg_val("feed_hc") != 0;
constexpr bool kFeedQsa = get_named_compile_time_arg_val("qsa") != 0;
constexpr uint32_t kQTiles = 20, kQRowBytes = kQTiles * 64, kQsaRatio = 4;
static_assert(!kFeedHc || (feed_kind > 0 && kBatch == 2), "the HC feed: the 2-row verify kinds");
static void feed_hc(
    volatile tt_l1_ptr uint32_t* h,
    const uint32_t* best,
    uint32_t stage,
    uint32_t table_addr,
    uint32_t rope_addr,
    uint32_t peer_tok_addr,
    uint32_t out_addr) {
    // stage: head | peer head | the slice (kQTiles 2-row tiles) | rope (2 rows, then their 2 block starts) | 2 quarter rows | 4 compact
    // rope entries
    constexpr uint32_t kRowTile = vector_bytes / hidden_tiles;  // (a 2 x 32 bf16 tile)
    const uint32_t ph = stage + 64, sl = stage + 128;
    const uint32_t rope = sl + kQTiles * kRowTile, rows_l1 = rope + 4 * rope_bytes, ent = rows_l1 + 2 * kQRowBytes;
    volatile tt_l1_ptr uint32_t* g = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ph);
    const uint32_t a0 = best[0], a1 = best[1];
    uint32_t p, toks[2], vec;
    for (uint32_t i = 0; i < 16; i++) {
        g[i] = 0;
    }
    uint32_t rope_p;  // the peer's position of row 0
    if constexpr (feed_kind == 1) {
        p = h[1];
        rope_p = p - h[10];
        const uint32_t accept = a0 == h[5];
        // (R7 engine: words 11..13 of a teacher-forced pair's head — 1, then the tokens after its rows: the draft's E rows of the forced
        // tokens instead of the argmaxes; r7_engine.py)
        const bool forced = h[11] != 0;
        toks[0] = forced ? h[12] : a0;
        toks[1] = forced ? h[13] : a1;
        vec = 4;
        g[0] = rope_p;
        g[1] = rope_p;
        g[2] = rope_p + 1;
        g[10] = h[10];
        g[5] = accept;
        g[6] = a0;
        g[7] = a1;
        g[8] = h[0];
        g[9] = h[4];
        h[0] = accept;
        h[1] = a0;
        h[2] = a1;
        h[3] = p;
    } else {
        const uint32_t accept = h[5];
        p = h[1] + h[10] + 1 + accept;
        rope_p = p;
        const uint32_t d = accept ? a1 : a0, t = accept ? h[7] : h[6];
        toks[0] = t;
        toks[1] = d;
        vec = 0;
        g[0] = h[8] + 1 + accept;
        g[1] = p;
        g[2] = p + 1;
        g[4] = h[9] ^ accept;
        g[5] = d;
        g[6] = t;
        g[10] = h[10];
        g[14] = accept;
        h[0] = d;
        h[1] = t;
        h[2] = p;
        h[3] = 0;
    }
    uint32_t q[4];
    q[0] = rope_p < max_pos ? rope_p : max_pos - 1;
    q[1] = rope_p + 1 < max_pos ? rope_p + 1 : max_pos - 1;
    q[2] = q[0] - q[0] % kQsaRatio;
    q[3] = q[1] - q[1] % kQsaRatio;
    constexpr uint32_t n_rope = kFeedQsa ? 4 : 2;
    const InterleavedAddrGen<true> tab{.bank_base_address = table_addr, .page_size = kQRowBytes};
    const InterleavedAddrGen<true> rtab{.bank_base_address = rope_addr, .page_size = kRopeEntry};
    noc_async_read(tab.get_noc_addr(toks[0]), rows_l1, kQRowBytes);
    noc_async_read(tab.get_noc_addr(toks[1]), rows_l1 + kQRowBytes, kQRowBytes);
    for (uint32_t k = 0; k < n_rope; k++) {
        noc_async_read(rtab.get_noc_addr(q[k]), ent + k * kRopeEntry, kRopeEntry);
    }
    noc_async_read_barrier();
    for (uint32_t k = 0; k < n_rope; k++) {
        expand_rope(ent + k * kRopeEntry, rope + k * rope_bytes);
    }
    // (quarter row u as row u of the slice's 2-row tiles: face f's 16 values (32 B) at (2 f + u) 32 of tile t, as scatter_row)
    volatile tt_l1_ptr uint32_t* out_t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sl);
    for (uint32_t u = 0; u < 2; u++) {
        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows_l1 + u * kQRowBytes);
        for (uint32_t t = 0; t < kQTiles; t++) {
            for (uint32_t f = 0; f < 2; f++) {
                for (uint32_t w = 0; w < 8; w++) {
                    out_t[t * 32 + (f * 2 + u) * 8 + w] = src[t * 16 + f * 8 + w];
                }
            }
        }
    }
    const InterleavedAddrGen<true> peer{.bank_base_address = peer_tok_addr, .page_size = 64};
    noc_async_write(ph, peer.get_noc_addr(0), 64);
    noc_async_write(sl, peer.get_noc_addr(0, kTokX0 + (vec * hidden_tiles + kQTiles * chip) * kRowTile), kQTiles * kRowTile);
    noc_async_write(rope, peer.get_noc_addr(0, peer_rope_off), n_rope * rope_bytes);
    const InterleavedAddrGen<true> out{.bank_base_address = out_addr, .page_size = 64};
    noc_async_write(stage, out.get_noc_addr(0), 64);
    noc_async_write_barrier();
}

// row groups: wait until half `shift` / 16 of a semaphore word (two 16-bit counters) reaches n
FORCE_INLINE void wait_half(volatile tt_l1_ptr uint32_t* sem, uint32_t shift, uint32_t n) {
    while (((*sem >> shift) & 0xffff) < n) {
        invalidate_l1_cache();
    }
}


namespace route {
inline int32_t q16_f32(uint32_t b) {  // fp32 bits -> Q16.16, truncated (fn_moe.q16_f32)
    const int32_t e = (b >> 23) & 0xff;
    if (e == 0) {
        return 0;
    }
    const uint32_t m = (b & 0x7fffff) | 0x800000;
    const int32_t shift = e - 134;
    const uint32_t v = shift >= 0 ? (m << (shift > 7 ? 7 : shift)) : (shift < -31 ? 0 : (m >> -shift));
    return (b & 0x80000000u) ? -static_cast<int32_t>(v) : static_cast<int32_t>(v);
}
inline uint64_t udiv(uint64_t n, uint32_t d) { return n / d; }  // (libgcc's 64 / 64 division on the core's 32-bit divide, rv32im)
inline uint32_t u_to_f32_bits(uint64_t v, int32_t frac) {  // v / 2^frac as fp32, significand truncated (fn_moe.u_to_f32_bits)
    if (v == 0) {
        return 0;
    }
    const int32_t msb = 63 - __builtin_clzll(v);
    const uint64_t mant = msb > 23 ? (v >> (msb - 23)) : (v << (23 - msb));
    return (static_cast<uint32_t>(msb - frac + 127) << 23) | static_cast<uint32_t>(mant & 0x7fffff);
}
inline uint32_t f32_of_key(uint32_t k) { return (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k; }
}  // namespace route

void kernel_main() {
    size_t arg_idx = 0;
    const uint32_t arg0 = get_arg_val<uint32_t>(arg_idx++);
    uint32_t ccl_sem_addr[kSlots];
    for (uint32_t p = 0; p < kSlots; p++) {
        ccl_sem_addr[p] = get_arg_val<uint32_t>(arg_idx++);
    }
    const uint32_t arg3 = get_arg_val<uint32_t>(arg_idx++);
    auto cb_base = [](uint32_t cb) {
        auto& iface = get_local_cb_interface(cb);
        return iface.fifo_limit - iface.fifo_size;
    };
    const uint32_t slots = published ? cb_base(0) : arg0;
    const uint32_t rects = get_arg_val<uint32_t>(arg_idx++);
    const size_t rect_args = arg_idx;
    arg_idx += 5 * rects;
    uint32_t argmax_addr = 0, cand_addr = 0, cand_sem_addr = 0, launch_addr = 0, ccl_base_addr[kSlots] = {};
    uint32_t free_sem_addr[kSlots] = {};
    uint32_t tok_addr = 0, embed_addr = 0, rope_addr = 0, out_addr = 0, params_addr = 0, peer_tok_addr = 0;
    if constexpr (feed) {
        argmax_addr = get_arg_val<uint32_t>(arg_idx++);
        cand_addr = get_arg_val<uint32_t>(arg_idx++);
        cand_sem_addr = get_arg_val<uint32_t>(arg_idx++);
        launch_addr = get_arg_val<uint32_t>(arg_idx++);
        if constexpr (groups > 1) {
            // row groups: the launch's sub-rounds vary with its active groups, so each parity's expected CCL count
            // carries over from the previous launch in a word of its own (zeroed with the launch counter)
            for (uint32_t p = 0; p < kSlots; p++) {
                ccl_base_addr[p] = get_arg_val<uint32_t>(arg_idx++);
            }
            // and each parity's slot-free count (the peers' sums done, see the sub-round loop)
            for (uint32_t p = 0; p < kSlots; p++) {
                free_sem_addr[p] = get_arg_val<uint32_t>(arg_idx++);
            }
        }
        tok_addr = get_arg_val<uint32_t>(arg_idx++);
        embed_addr = get_arg_val<uint32_t>(arg_idx++);
        rope_addr = get_arg_val<uint32_t>(arg_idx++);
        out_addr = get_arg_val<uint32_t>(arg_idx++);
        params_addr = get_arg_val<uint32_t>(arg_idx++);
        if constexpr (feed_kind > 0) {
            peer_tok_addr = get_arg_val<uint32_t>(arg_idx++);
        }
    }
    uint32_t tap_addr[n_taps > 0 ? n_taps : 1] = {};
    for (uint32_t i = 0; i < n_taps; i++) {
        tap_addr[i] = get_arg_val<uint32_t>(arg_idx++);
    }
    // optional timeline (0 = off): per round kHubTs wall-clock words (partials gathered, fabric sends issued, peers'
    // slots in, x summed, x multicast, round done)
    volatile tt_l1_ptr uint32_t* ts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(arg_idx++));
    uint32_t rec_addr = 0, lists_addr = 0;
    if constexpr (kMoeRouter) {
        rec_addr = get_arg_val<uint32_t>(arg_idx++);
        lists_addr = get_arg_val<uint32_t>(arg_idx++);
    }
    uint32_t qx_addr = 0, qx_lx = 0, qx_ly = 0, qx_lead = 0, qx_tok = 0;
    if constexpr (kQsaCs) {
        qx_addr = get_arg_val<uint32_t>(arg_idx++);
        qx_lx = get_arg_val<uint32_t>(arg_idx++);
        qx_ly = get_arg_val<uint32_t>(arg_idx++);
        qx_lead = get_arg_val<uint32_t>(arg_idx++);
        qx_tok = get_arg_val<uint32_t>(arg_idx++);
    }
    volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    auto mark = [&](uint32_t l, uint32_t i) {
        R7_TRACE(1, l, i);
        if (ts != nullptr) {
            ts[l * kHubTs + i] = *clk;
        }
    };
    if constexpr (kHcFuseRounds > 0) {
        mark(0, 6);  // (R7.2 (3): the fused draft's start — round 0 is the fusion's, words 6, 7 no phase's; r2_check draft_timeline)
    }
    const uint32_t flag_addr = get_semaphore(sem_flag);
    auto fabric =
        FabricConnectionManager::build_from_args<FabricConnectionManager::BUILD_AND_OPEN_CONNECTION_START_ONLY>(
            arg_idx);
    // (links == 2: the second link's connections, from the args after the first's)
    auto fabric1 =
        links > 1
            ? FabricConnectionManager::build_from_args<FabricConnectionManager::BUILD_AND_OPEN_CONNECTION_START_ONLY>(
                  arg_idx)
            : FabricConnectionManager{};

    // one header per (parity, packet, direction), built once: the header writes to the routers are
    // non-blocking, so a header is never rewritten while a send of it may still be reading it
    PacketHeaderPool::reset();
    uint32_t next_hdr = cb_base(cb_headers);
    auto allocate = [&]() -> volatile PACKET_HEADER_TYPE* {
        if constexpr (pooled) {
            return PacketHeaderPool::allocate_header();
        }
        auto* h = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(next_hdr);
        next_hdr += (sizeof(PACKET_HEADER_TYPE) + 15) & ~15u;
        return h;
    };
    volatile PACKET_HEADER_TYPE* hdr[kSlots][packets_per_vector][2];
    for (uint32_t par = 0; par < kSlots; par++) {
        for (uint32_t p = 0; p < packets_per_vector; p++) {
            const uint32_t off = p * packet_bytes;
            const uint32_t bytes = off + packet_bytes <= slot_bytes ? packet_bytes : slot_bytes - off;
            const uint64_t dst = get_noc_addr(my_x[0], my_y[0], slots + (par * num_chips + chip) * slot_bytes + off);
            const uint64_t sem = get_noc_addr(my_x[0], my_y[0], ccl_sem_addr[par]);
            for (uint32_t dir = 0; dir < 2; dir++) {
                volatile PACKET_HEADER_TYPE* h = allocate();
                h->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, hops_of(dir, alt_of(p))});
                h->to_noc_fused_unicast_write_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst, sem, 1, true}, bytes);
                hdr[par][p][dir] = h;
            }
        }
    }
    volatile PACKET_HEADER_TYPE* cand_hdr[cand_packets][2] = {};
    if constexpr (feed) {
        const uint64_t sem = get_noc_addr(my_x[0], my_y[0], cand_sem_addr);
        for (uint32_t p = 0; p < cand_packets; p++) {
            const uint32_t off = p * packet_bytes;
            const uint32_t bytes = off + packet_bytes <= cand_bytes ? packet_bytes : cand_bytes - off;
            const uint64_t dst = get_noc_addr(my_x[0], my_y[0], cand_addr + chip * cand_bytes + off);
            for (uint32_t dir = 0; dir < 2; dir++) {
                volatile PACKET_HEADER_TYPE* h = allocate();
                h->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, hops_of(dir, p & 1)});
                h->to_noc_fused_unicast_write_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst, sem, 1, true}, bytes);
                cand_hdr[p][dir] = h;
            }
        }
    }
    // row groups: per parity a header-only atomic increment of the peers' slot-free count (pipelined sub-rounds)
    volatile PACKET_HEADER_TYPE* free_hdr[kSlots][2] = {};
    if constexpr (groups > 1) {
        for (uint32_t par = 0; par < kSlots; par++) {
            const uint64_t sem = get_noc_addr(my_x[0], my_y[0], free_sem_addr[par]);
            for (uint32_t dir = 0; dir < 2; dir++) {
                volatile PACKET_HEADER_TYPE* h = allocate();
                h->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, hops_of(dir, 0)});
                h->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{sem, 1, true});
                free_hdr[par][dir] = h;
            }
        }
    }
    // (slice 3) per parity the exchange entry's header each way: this chip's entry into the other hubs' slot, one count on their
    // exchange word (built once, like the candidates')
    volatile PACKET_HEADER_TYPE* route_hdr[2][2] = {};
    if constexpr (kMoeRouter && num_chips > 1) {
        const uint64_t cnt = get_noc_addr(my_x[0], my_y[0], lists_addr + (kXchCnt + chip) * 4);  // (the receiver's word for this chip)
        for (uint32_t par = 0; par < 2; par++) {
            const uint64_t dst = get_noc_addr(my_x[0], my_y[0], lists_addr + (kXchOff + (par * num_chips + chip) * kXchWords) * 4);
            for (uint32_t dir = 0; dir < 2; dir++) {
                volatile PACKET_HEADER_TYPE* h = allocate();
                h->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, hops_of(dir, 0)});
                h->to_noc_fused_unicast_write_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst, cnt, 1, true}, kXchWords * 4);
                route_hdr[par][dir] = h;
            }
        }
    }
    // (R4.3d) per round the exchange entry's header each way: this chip's entry into the other hubs' slot of the round, a count on their
    // word for this chip; this launch's counts zeroed (the peers' first entries follow rounds that need this hub); the switch
    volatile PACKET_HEADER_TYPE* qx_hdr[qsa_xchg::kRounds][2] = {};
    bool qx_on = false;
    if constexpr (kQsaCs) {
        using namespace qsa_xchg;
        const uint64_t cnt = get_noc_addr(my_x[0], my_y[0], qx_addr + (kXCnt + chip) * 4);
        for (uint32_t k = 0; k < kRounds; k++) {
            const uint64_t dst = get_noc_addr(my_x[0], my_y[0], qx_addr + (k * kChips + chip) * kXE * 4);
            for (uint32_t dir = 0; dir < 2; dir++) {
                volatile PACKET_HEADER_TYPE* h = allocate();
                h->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, hops_of(dir, 0)});
                h->to_noc_fused_unicast_write_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst, cnt, 1, true}, kXE * 4);
                qx_hdr[k][dir] = h;
            }
        }
        volatile tt_l1_ptr uint32_t* xw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(qx_addr);
        for (uint32_t c = 0; c <= kChips; c++) {
            xw[kXCnt + c] = 0;
        }
        // (the position: token state word 1, batch 1; read into the buffer's spare words)
        const uint32_t tok_l1 = (qx_addr + kXTok * 4 + 63) & ~63u;  // (64 B-aligned: qsa_xchg.hpp kXTok)
        noc_async_read(get_noc_addr_from_bank_id<true>(0, qx_tok), tok_l1, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t complete = (reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tok_l1)[1] + 1) / 4;
        qx_on = complete > kCsMinBlocks;
        if constexpr (kCsProbe) {
            xw[kXStat] += qx_on;
            xw[kXStat + 13] = complete;
        }
    }
    if constexpr (kMoeRouter) {
        // (this launch's counts: zero before any router core or peer hub can count — theirs follow this hub's first round)
        volatile tt_l1_ptr uint32_t* lw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lists_addr);
        for (uint32_t i = 0; i < kRouteLocal; i++) {
            lw[kRouteCnt + i] = 0;
        }
        static_assert(kRecGate == 1 && (kMoeRows > 1 || (kRecIds == 2 && kRecGid == 22)), "record()'s words for one row");
        for (uint32_t c = 0; c < num_chips; c++) {
            lw[kXchCnt + c] = 0;
        }
    }
    if (fabric.is_logically_connected()) {
        fabric.open_finish();
    }
    if constexpr (mc_nocs > 1) {
        noc_local_state_init(1);
    }
    if (links > 1 && fabric1.is_logically_connected()) {
        fabric1.open_finish();
    }

    volatile tt_l1_ptr uint32_t* gather = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_gather));
    // (parities 2 / 3: the second gather word)
    volatile tt_l1_ptr uint32_t* gather2 =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(kSlots > 2 ? sem_gather2 : sem_gather));
    volatile tt_l1_ptr uint32_t* ccl_sem[kSlots];
    for (uint32_t p = 0; p < kSlots; p++) {
        ccl_sem[p] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ccl_sem_addr[p]);
    }
    volatile tt_l1_ptr uint32_t* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag_addr);
    auto rect = [&](uint32_t r, uint32_t i) { return get_arg_val<uint32_t>(rect_args + 5 * r + i); };

    uint32_t streamer_slots = arg3;
    if constexpr (published) {
        // our slots address to the streamers (from a word past the headers), theirs from a streamer
        volatile tt_l1_ptr uint32_t* word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(next_hdr);
        *word = slots;
        for (uint32_t r = 0; r < rects; r++) {
            noc_semaphore_set_multicast(
                next_hdr,
                get_noc_multicast_addr(rect(r, 0), rect(r, 1), rect(r, 2), rect(r, 3), get_semaphore(sem_addr)),
                rect(r, 4));
        }
        volatile tt_l1_ptr uint32_t* addr_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_addr));
        while (*addr_sem == 0) {
            invalidate_l1_cache();
        }
        streamer_slots = *addr_sem;
        noc_async_write_barrier();
    }

    uint32_t expected[kSlots] = {};
    uint32_t launch = 0;
    if constexpr (feed) {
        volatile tt_l1_ptr uint32_t* launch_word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(launch_addr);
        invalidate_l1_cache();
        launch = *launch_word;
        // (an odd round count puts the extra round on parity 0)
        if constexpr (groups == 1) {
            expected[0] = launch * ((layers + 1) / 2) * (num_chips - 1) * packets_per_vector;
            expected[1] = launch * (layers / 2) * (num_chips - 1) * packets_per_vector;
        } else {
            for (uint32_t p = 0; p < kSlots; p++) {
                expected[p] = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ccl_base_addr[p]);
            }
        }
    }
    // row groups: the groups with an active row (active_rows.hpp ActiveGroups), from the token state's active word,
    // read into this chip's own candidate slot (nothing else touches it before the records)
    uint32_t active_word = 0;
    if constexpr (groups > 1) {
        const uint32_t scratch = cand_addr + chip * cand_bytes;
        const InterleavedAddrGen<true> tok0{.bank_base_address = tok_addr, .page_size = tok_bytes};
        noc_async_read(tok0.get_noc_addr(0), scratch, 64);
        noc_async_read_barrier();
        active_word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[kTokActive];
    }
    const ActiveGroups ag(active_word, kBatch);
    if constexpr (groups > 1) {
        // the hub compute's sub-round count
        cb_reserve_back(3, 1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(3)) = ag.n;
        cb_push_back(3, 1);
    }
    if constexpr (kHubRes) {
        // x0 of every active group into its residual entry, then the compute may start (CB 5)
        const InterleavedAddrGen<true> tok0{.bank_base_address = tok_addr, .page_size = tok_bytes};
        for (uint32_t k = 0; k < ag.n; k++) {
            noc_async_read(
                tok0.get_noc_addr(0, kTokX0 + ag.g[k] * vector_bytes), cb_base(2) + k * vector_bytes, vector_bytes);
        }
        noc_async_read_barrier();
        cb_reserve_back(5, 1);
        cb_push_back(5, 1);
    }
    if constexpr (groups > 1) {
    }
    // sub-round s = round l, k-th active row group g (groups == 1: s == l): group g's partials all-reduced through
    // slot[s & 1], its x multicast to the streamers' x at group offset g
    // sub-round s: gather + send (the fabric part) and finish (the peers' slots in, sum, multicast). Row groups with
    // more than one active group pipeline the groups of a round: sub-round s's send goes out before s - 1 finishes
    // (a round's first partials need the previous round's multicasts, so only within a round), once every peer has
    // freed its slot s & 1 (finished s - 2; each hub signals the others after each sum, free_sem[par])
    constexpr uint32_t kPerSub = num_chips > 1 ? (num_chips - 1) * packets_per_vector : 1;
    uint32_t free_base[kSlots];
    for (uint32_t p = 0; p < kSlots; p++) {
        free_base[p] = expected[p] / kPerSub;
    }
    auto send_sub = [&](uint32_t s) {
        const uint32_t l = s / ag.n, g = ag.g[s % ag.n];
        const uint32_t par = s % kSlots;
        const uint32_t base = slots + par * num_chips * slot_bytes;
        if constexpr (groups == 1) {
            noc_semaphore_wait_min(gather, num_streamers * (s + 1));
        } else {
            // (row groups: a fast streamer sends group g + 1's partial before a slow one sends group g's, so a plain
            // count would start group g's sum early; the streamers count parity-0 sub-rounds in the low half of the
            // gather word and parity-1 ones in the high half. A parity's next partial needs this round's multicasts
            // of every group first (groups <= 2), so a half never runs ahead of its sub-round.)
            wait_half(par < 2 ? gather : gather2, 16 * (par & 1), num_streamers * (s / kSlots + 1));
        }
        mark(s, 0);
        if constexpr (num_chips > 1) {
            if constexpr (groups > 1) {
                if (ag.n > 1 && s >= kSlots) {
                    noc_semaphore_wait_min(
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(free_sem_addr[par]),
                        (num_chips - 1) * (free_base[par] + s / kSlots));
                }
            }
            for (uint32_t p = 0; p < packets_per_vector; p++) {
                const uint32_t src = base + chip * slot_bytes + p * packet_bytes;
                const uint32_t bytes =
                    (p + 1) * packet_bytes <= slot_bytes ? packet_bytes : slot_bytes - p * packet_bytes;
                auto& f = links > 1 && (p & 1) ? fabric1 : fabric;
                if (f.has_forward_connection() && hops_of(0, alt_of(p)) > 0) {
                    perform_payload_send(f.get_forward_connection(), src, bytes, hdr[par][p][0]);
                }
                if (f.has_backward_connection() && hops_of(1, alt_of(p)) > 0) {
                    perform_payload_send(f.get_backward_connection(), src, bytes, hdr[par][p][1]);
                }
            }
            mark(s, 1);
            expected[par] += (num_chips - 1) * packets_per_vector;
        }
    };
    // O-1g (four slots, published): a sub-round's slots go to the compute as soon as the peers' are in — the next one's
    // before this one's multicast when they already are, so the compute sums sub-round s + 1 while x of s goes out
    // (the hub's sum and multicast ran back to back per group, ~10 us)
    uint32_t handed = 0;  // (sub-rounds handed to the compute so far)
    auto hand_in = [&](uint32_t s) {
        const uint32_t par = s % kSlots;
        if constexpr (num_chips > 1) {
            noc_semaphore_wait_min(ccl_sem[par], expected[par]);
        }
        mark(s, 2);
        if constexpr (published) {
            cb_reserve_back(0, num_chips * slot_pages);
            cb_push_back(0, num_chips * slot_pages);
        }
        handed = s + 1;
    };
    auto peers_in = [&](uint32_t s) -> bool {
        if constexpr (num_chips == 1) {
            return true;
        }
        invalidate_l1_cache();
        return *ccl_sem[s % kSlots] >= expected[s % kSlots];
    };
    auto finish_sub = [&](uint32_t s) {
        const uint32_t l = s / ag.n, g = ag.g[s % ag.n];
        const uint32_t par = s % kSlots;
        const uint32_t base = slots + par * num_chips * slot_bytes;
        if (handed <= s) {
            hand_in(s);
        }
        // (O-1g: the round's next sub-round, its peers' slots in already: to the compute before this one's multicast)
        auto early = [&]() {
            if constexpr (published && kSlots > 2 && kEarly) {
                if (s + 1 < (l + 1) * ag.n && handed == s + 1 && peers_in(s + 1)) {
                    hand_in(s + 1);
                }
            }
        };
        early();
        // published: the compute sums the slots into x
        uint32_t src = base, bytes = num_chips * slot_bytes;
        if constexpr (published) {
            cb_wait_front(2, x_pages);
            early();
            mark(s, 3);
            if constexpr (groups > 1 && num_chips > 1) {
                // the slots of parity par are summed: tell the peers (their pipelined send of s + 2 waits for it).
                // Every sub-round signals, pipelined or not, so the counts keep pace with the CCL counts the bases
                // are derived from (launches with one active group run unpipelined)
                if (fabric.has_forward_connection()) {
                    fabric.get_forward_connection().wait_for_empty_write_slot();
                    fabric.get_forward_connection().send_payload_flush_blocking_from_address(
                        (uint32_t)free_hdr[par][0], sizeof(PACKET_HEADER_TYPE));
                }
                if (fabric.has_backward_connection()) {
                    fabric.get_backward_connection().wait_for_empty_write_slot();
                    fabric.get_backward_connection().send_payload_flush_blocking_from_address(
                        (uint32_t)free_hdr[par][1], sizeof(PACKET_HEADER_TYPE));
                }
            }
            src = kHubRes ? cb_base(2) + (s % ag.n) * vector_bytes : get_read_ptr(2);  // (kHubRes: entry k)
            bytes = vector_bytes;
            if (l + 1 == layers && arg0 != 0) {
                const InterleavedAddrGen<true> dump{.bank_base_address = arg0, .page_size = vector_bytes};
                noc_async_write(src, dump.get_noc_addr(g), vector_bytes);
            }
        }
        if (l + 1 < layers || mcast_last) {
            // (mc_nocs == 2: the second half of x over NOC 1, whose rectangles run corner to corner the other way)
            const uint32_t half = mc_nocs > 1 ? (bytes / 2 + 31) & ~31u : bytes;
            const uint32_t x_dst = streamer_slots + g * vector_bytes;  // the streamers' x of group g
            for (uint32_t r = 0; r < rects; r++) {
                noc_async_write_multicast(
                    src,
                    get_noc_multicast_addr(rect(r, 0), rect(r, 1), rect(r, 2), rect(r, 3), x_dst),
                    half,
                    rect(r, 4));
                if constexpr (mc_nocs > 1) {
                    noc_async_write_multicast(
                        src + half,
                        get_noc_multicast_addr(rect(r, 2), rect(r, 3), rect(r, 0), rect(r, 1), x_dst + half, 1),
                        bytes - half,
                        rect(r, 4),
                        false,
                        1);
                }
            }
            noc_async_write_barrier();
            if constexpr (mc_nocs > 1) {
                noc_async_write_barrier(1);
            }
            *flag = s + 1;
            for (uint32_t r = 0; r < rects; r++) {
                noc_semaphore_set_multicast(
                    flag_addr,
                    get_noc_multicast_addr(rect(r, 0), rect(r, 1), rect(r, 2), rect(r, 3), get_semaphore(sem_slots)),
                    rect(r, 4));
            }
            noc_async_write_barrier();
        }
        mark(s, 4);
        if constexpr (published) {
            for (uint32_t i = 0; i < n_taps; i++) {
                if (l == tap_rounds[i]) {
                    write_tap(src, tap_addr[i], g);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(2, x_pages);
        }
        mark(s, 5);
    };
    // (slice 3) the routing phase of decoder layer l, between its mixer round 2 l and its MoE round 2 l + 1
    // the top kRouteK of 4 lists of kRouteK (packed key, id) at base + s * stride (keys, then the ids at + kRouteK): larger key, then
    // smaller id; each list's head kept locally, only the advanced list's next entry read from L1
    auto merge4 = [&](volatile tt_l1_ptr uint32_t* base, uint32_t stride, uint32_t* keys, uint32_t* ids) {
        uint32_t head[4], hk[4], hi[4];
        for (uint32_t s = 0; s < 4; s++) {
            head[s] = 0;
            hk[s] = base[s * stride];
            hi[s] = base[s * stride + kRouteK];
        }
        for (uint32_t r = 0; r < kRouteK; r++) {
            uint32_t best = 0, bk = hk[0], bi = hi[0];
            for (uint32_t s = 1; s < 4; s++) {
                if (hk[s] > bk || (hk[s] == bk && hi[s] < bi)) {
                    best = s;
                    bk = hk[s];
                    bi = hi[s];
                }
            }
            keys[r] = bk;
            ids[r] = bi;
            const uint32_t h = ++head[best];
            hk[best] = h < kRouteK ? base[best * stride + h] : 0;  // (an exhausted list: key 0, below every entry)
            hi[best] = h < kRouteK ? base[best * stride + kRouteK + h] : 0xFFFFFFFFu;
        }
    };
    // keys / ids (kRouteK, descending) := the top kRouteK of them and the list at base (keys, then ids at + kRouteK): larger key, then
    // smaller id (an empty entry: key 0, id ~0)
    auto merge2 = [&](uint32_t* keys, uint32_t* ids, volatile tt_l1_ptr uint32_t* base) {
        uint32_t nk[kRouteK], ni[kRouteK];
        uint32_t i = 0, j = 0, bk = base[0], bi = base[kRouteK];
        for (uint32_t r = 0; r < kRouteK; r++) {
            if (keys[i] > bk || (keys[i] == bk && ids[i] < bi)) {
                nk[r] = keys[i];
                ni[r] = ids[i];
                i++;
            } else {
                nk[r] = bk;
                ni[r] = bi;
                j++;
                bk = j < kRouteK ? base[j] : 0;
                bi = j < kRouteK ? base[kRouteK + j] : 0xFFFFFFFFu;
            }
        }
        for (uint32_t r = 0; r < kRouteK; r++) {
            keys[r] = nk[r];
            ids[r] = ni[r];
        }
    };
    // the record to every streamer's page l (bytes from src) and then `sem` = l + 1 (rflag), per rectangle as one linked chain: the
    // record's multicast linked, the semaphore's unlinked one closing it. Linked commands to the same destination complete in order
    // (tt-1xx/blackhole/noc/noc.h:23-28; both on the multicast write VC, dataflow_api.h:946-956 and 1773-1779), so no barrier between;
    // the pinned tree relies on the same pair (layernorm reader_unary_interleaved_ln_large_tensor_welford.cpp:195-222)
    auto send_record = [&](uint32_t l, uint32_t src, uint32_t bytes, uint32_t rflag_addr, uint32_t sem) {
        for (uint32_t r = 0; r < rects; r++) {
            noc_async_write_multicast(
                src,
                get_noc_multicast_addr(rect(r, 0), rect(r, 1), rect(r, 2), rect(r, 3), rec_addr + l * kRecWords * 4),
                bytes,
                rect(r, 4),
                true);
            noc_semaphore_set_multicast(
                rflag_addr, get_noc_multicast_addr(rect(r, 0), rect(r, 1), rect(r, 2), rect(r, 3), sem), rect(r, 4), false);
        }
    };
    auto route_phase = [&](uint32_t l) {
        const uint32_t m0 = kHc ? hc_r0(l) + 4 : 2 * l, m1 = kHc ? hc_r0(l) + 5 : 2 * l + 1;  // (its timeline rounds)
        volatile tt_l1_ptr uint32_t* lists = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lists_addr);
        volatile tt_l1_ptr uint32_t* rec = lists + kRec1;
        volatile tt_l1_ptr uint32_t* rec2 = lists + kRec2;
        volatile tt_l1_ptr uint32_t* rflag = lists + kRflag;
        // 1. the local slots (each counted in its own word; they come within ~0.4 us, merged at once: one by one was 0.3 us slower)
        for (uint32_t s = 0; s < kRouteLocal; s++) {
            noc_semaphore_wait_min(lists + kRouteCnt + s, l + 1);
        }
        mark(m0, 6);  // (hub timeline word 6 of the mixer round: the local slots in)
        invalidate_l1_cache();
        uint32_t keys_[kMoeRows][kRouteK], ids_[kMoeRows][kRouteK];
        // 2. this chip's entry to the other hubs (per row: its owners' lists merged, the gate core's partial of the row in Q16)
        const uint32_t par = l & 1;
        volatile tt_l1_ptr uint32_t* xch = lists + kXchOff + par * num_chips * kXchWords;
        volatile tt_l1_ptr uint32_t* own = xch + chip * kXchWords;
        for (uint32_t q = 0; q < kMoeRows; q++) {
            uint32_t* keys = keys_[q];
            uint32_t* ids = ids_[q];
            merge4(lists + q * kRouteListWords, kRouteSlotWords, keys, ids);
            for (uint32_t r = 0; r < kRouteK; r++) {
                own[q * kXchRowWords + r] = keys[r];
                own[q * kXchRowWords + kRouteK + r] = ids[r];
            }
            own[q * kXchRowWords + 2 * kRouteK] = static_cast<uint32_t>(route::q16_f32(lists[kRouterCols * kRouteSlotWords + q]));
        }
        if constexpr (num_chips > 1) {
            const uint32_t src = lists_addr + (kXchOff + (par * num_chips + chip) * kXchWords) * 4;
            if (fabric.has_forward_connection() && hops_of(0, 0) > 0) {
                perform_payload_send(fabric.get_forward_connection(), src, kXchWords * 4, route_hdr[par][0]);
            }
            if (fabric.has_backward_connection() && hops_of(1, 0) > 0) {
                perform_payload_send(fabric.get_backward_connection(), src, kXchWords * 4, route_hdr[par][1]);
            }
        }
        mark(m1, 6);  // (words 6, 7 of the MoE round, unused by its sub-round marks: the entry sent, the others' merged)
        // 3. the other chips' entries as they come (each sender's count in its own word), merged one by one
        uint32_t pending = ((1u << num_chips) - 1) & ~(1u << chip);
        while (pending != 0) {
            invalidate_l1_cache();
            for (uint32_t c = 0; c < num_chips; c++) {
                if (((pending >> c) & 1) && lists[kXchCnt + c] >= l + 1) {
                    pending &= ~(1u << c);
                    for (uint32_t q = 0; q < kMoeRows; q++) {
                        merge2(keys_[q], ids_[q], xch + c * kXchWords + q * kXchRowWords);
                    }
                }
            }
        }
        mark(m1, 7);
        // 4. phase 1: n and this chip's local ids (words 0..11; rows: the union — row 0's in its order, then each later row's new ones),
        // the route semaphore: the MoE readers start streaming
        uint32_t n = 0, uid[kRecMax];
        for (uint32_t q = 0; q < kMoeRows; q++) {
            for (uint32_t r = 0; r < kRouteK; r++) {
                const uint32_t id = ids_[q][r];
                bool seen = false;
                for (uint32_t k = 0; kMoeRows > 1 && k < n; k++) {
                    seen = seen || uid[k] == id;
                }
                if (id / kPerChip == chip && !seen) {
                    uid[n] = id;
                    rec[kRecIds + n] = id - kPerChip * chip;
                    n++;
                }
            }
        }
        rec[0] = n;
        *rflag = l + 1;
        send_record(l, reinterpret_cast<uint32_t>(rec), kRecPhase1Bytes, reinterpret_cast<uint32_t>(rflag),
                    get_semaphore(get_named_compile_time_arg_val("sem_route")));
        mark(m0, 7);  // (word 7: phase 1 issued)
        // 5. phase 2: the weights e_k = exp_q16(max(-64, q16(l_k) - q16(l_0))) of the keys' fp32 values, w_k (Q30) =
        // (e_k floor(2^62 / total)) >> 32 (one division, fn_moe.hub_weight_bits); the gate: sigmoid of the chips' summed partials (Q16)
        uint32_t rl[kRecWords];  // (built locally, written to L1 once)
        for (uint32_t w = 0; w < kRecWords; w++) {
            rl[w] = 0;
        }
        for (uint32_t k = 0; k < n; k++) {
            rl[kRecIds + k] = uid[k] - kPerChip * chip;
            rl[kRecGid + k] = uid[k];
        }
        rl[0] = n;
        for (uint32_t q = 0; q < kMoeRows; q++) {
            const uint32_t* keys = keys_[q];
            const uint32_t* ids = ids_[q];
            int32_t g = 0;
            for (uint32_t c = 0; c < num_chips; c++) {
                g += static_cast<int32_t>(xch[c * kXchWords + q * kXchRowWords + 2 * kRouteK]);
            }
            uint32_t e[kRouteK], total = 0;
            const int32_t q0 = route::q16_f32(route::f32_of_key(keys[0]));
            for (uint32_t r = 0; r < kRouteK; r++) {
                int32_t d = route::q16_f32(route::f32_of_key(keys[r])) - q0;
                d = d < -(64 << 16) ? -(64 << 16) : d;
                e[r] = sampling::exp_q16(d);
                total += e[r];
            }
            const int32_t ga = g < 0 ? -g : g;
            const uint32_t ge = sampling::exp_q16(-(ga > (64 << 16) ? (64 << 16) : ga));
            const uint64_t sg =
                g >= 0 ? route::udiv(1ull << 32, 65536 + ge) : route::udiv(static_cast<uint64_t>(ge) << 16, 65536 + ge);
            const uint64_t inv = route::udiv(1ull << 62, total);
            rl[kRecGate + q] = route::u_to_f32_bits(sg, 16);
            // (row q's weight of every union expert it picked; the union's order: rows before q's new ones come after its own)
            for (uint32_t r = 0; r < kRouteK; r++) {
                if (ids[r] / kPerChip == chip) {
                    uint32_t k = 0;
                    while (uid[k] != ids[r]) {
                        k++;
                    }
                    rl[kRecIds + kRecMax * (1 + q) + k] = route::u_to_f32_bits((static_cast<uint64_t>(e[r]) * inv) >> 32, 30);
                }
            }
        }
        for (uint32_t w = 0; w < kRecWords; w++) {
            rec2[w] = rl[w];
        }
        send_record(l, reinterpret_cast<uint32_t>(rec2), kRecWords * 4, reinterpret_cast<uint32_t>(rflag),
                    get_semaphore(get_named_compile_time_arg_val("sem_route_w")));
        noc_async_write_barrier();  // (rec, rec2 and rflag are rewritten by the next layer)
    };
    // R4.3d: the chip-split selection's three rounds of QSA layer l (the it-th of the launch): the leader's entry in, out to the other
    // hubs, theirs in, the round's four entries to the leader
    auto qsa_phase = [&](uint32_t l, uint32_t it) {
        using namespace qsa_xchg;
        const uint32_t r1 = hc_r0(l) + 1;
        volatile tt_l1_ptr uint32_t* xw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(qx_addr);
        const uint64_t lead_sem = get_noc_addr(qx_lx, qx_ly, get_semaphore(get_named_compile_time_arg_val("sem_selx")));
        if constexpr (kCsProbe) {
            xw[kXStat + 1]++;
        }
        auto fail = [&](uint32_t code, uint32_t seen, uint32_t want) {
            if (xw[kXStat + 3] == 0) {  // (the run's first failure kept)
                xw[kXStat + 3] = code;
                xw[kXStat + 4] = seen;
                xw[kXStat + 5] = want;
                for (uint32_t c = 0; c <= kChips; c++) {
                    xw[kXStat + 6 + c] = xw[kXCnt + c];
                }
                xw[kXStat + 11] = xw[kXStat];
                xw[kXStat + 12] = it;
            }
            qx_on = false;
        };
        for (uint32_t k = 0; k < kRounds; k++) {
            const uint32_t want = kRounds * it + k + 1;
            if (!probe_wait<kCsProbe>(xw + kXCnt + kChips, want)) {
                fail(1 + 16 * k, xw[kXCnt + kChips], want);
                return;
            }
            if (k == 0) {
                mark(r1, 6);
            }
            const uint32_t src = qx_addr + (k * kChips + chip) * kXE * 4;
            if (fabric.has_forward_connection() && hops_of(0, 0) > 0) {
                if (!probe_slot<kCsProbe>(fabric.get_forward_connection())) {
                    fail(1 + 16 * k + 8, fabric.get_forward_connection().get_num_free_write_slots(), 1);
                    return;
                }
                perform_payload_send(fabric.get_forward_connection(), src, kXE * 4, qx_hdr[k][0]);
            }
            if (fabric.has_backward_connection() && hops_of(1, 0) > 0) {
                if (!probe_slot<kCsProbe>(fabric.get_backward_connection())) {
                    fail(1 + 16 * k + 9, fabric.get_backward_connection().get_num_free_write_slots(), 1);
                    return;
                }
                perform_payload_send(fabric.get_backward_connection(), src, kXE * 4, qx_hdr[k][1]);
            }
            for (uint32_t c = 0; c < kChips; c++) {
                if (c != chip && !probe_wait<kCsProbe>(xw + kXCnt + c, want)) {
                    fail(1 + 16 * k + 1 + c, xw[kXCnt + c], want);
                    return;
                }
            }
            noc_async_write(qx_addr + k * kChips * kXE * 4, get_noc_addr(qx_lx, qx_ly, qx_lead), kChips * kXE * 4);
            noc_async_write_barrier();
            noc_semaphore_inc(lead_sem, 1);
            if constexpr (kCsProbe) {
                xw[kXStat + 2]++;
            }
            mark(k == 0 ? r1 : r1 + 1, k == 0 ? 7 : 5 + k);
        }
    };
    uint32_t qx_it = 0;
    if (groups == 1 || ag.n == 1) {
        for (uint32_t s = 0; s < layers * ag.n; s++) {
            send_sub(s);
            finish_sub(s);
            // (R7.2 (1): the fusion's rounds are no layer's)
            const uint32_t sf = s - kHcFuseRounds;
            if constexpr (kQsaCs && kHc) {
                const uint32_t sp = kPle && sf > 6 ? sf - 1 : sf;  // (D3: the PLE's round 6 is no layer's)
                if (s >= kHcFuseRounds && qx_on && !(kPle && sf == 6) && sp % 6 == 1 && (sp / 6 + 1) % kAttnInterval == 0) {
                    qsa_phase(sp / 6, qx_it++);  // (after a QSA layer's x_in round)
                }
            }
            if constexpr (kMoeRouter) {
                const uint32_t sp = kPle && sf > 6 ? sf - 1 : sf;  // (D3: the PLE's round 6 is no layer's)
                if (s >= kHcFuseRounds && (kHc ? sp % 6 == 4 : s % 2 == 0)) {
                    route_phase(kHc ? sp / 6 : s / 2);
                }
            }
        }
    } else {
        for (uint32_t r = 0; r < layers; r++) {
            // (two slots: a group's send before the previous one's finish; four: the round's sends first)
            for (uint32_t k = 0; k < ag.n; k++) {
                send_sub(r * ag.n + k);
                if (kSlots == 2 && k > 0) {
                    finish_sub(r * ag.n + k - 1);
                }
            }
            for (uint32_t k = kSlots == 2 ? ag.n - 1 : 0; k < ag.n; k++) {
                finish_sub(r * ag.n + k);
            }
        }
    }
    noc_async_write_barrier();
    if constexpr (feed) {
        // this step's records: one more gather count per streamer after its argmax write
        if constexpr (groups == 1) {
            noc_semaphore_wait_min(gather, num_streamers * (layers * groups + 1));
        } else {
            // (the records: the low half — parity 0's count)
            wait_half(gather, 0, num_streamers * ((layers * ag.n + kSlots - 1) / kSlots + 1));
        }
        invalidate_l1_cache();
        // (row groups: the records are in the parity-0 slots; a peer starts the next launch, whose round 0 writes
        // there, only after this hub has sent its candidates, i.e. read its records)
        volatile tt_l1_ptr uint32_t* rec =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(groups > 1 ? slots : argmax_addr);
        volatile tt_l1_ptr uint32_t* cand = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cand_addr);
        auto better = [](uint32_t k, uint32_t i, uint32_t bk, uint32_t bi) { return k > bk || (k == bk && i < bi); };
        // per row u: record of streamer s at rec[4 (s rows + u)]; candidate words 2u, 2u + 1 (sampling: the row's
        // lists, [row][streamer], merged into the chip's list of the row)
        uint32_t best_ks[kFeedRows] = {}, best_is[kFeedRows] = {};
        if constexpr (sample) {
            for (uint32_t u = 0; u < kFeedRows; u++) {
                sampling::merge(
                    rec + u * num_streamers * kListWords, num_streamers, cand + chip * kCandWords + u * kListWords);
            }
        }
        for (uint32_t u = 0; !sample && u < kFeedRows; u++) {
            uint32_t bk = rec[4 * u], bi = rec[4 * u + 1];
            for (uint32_t s = 1; s < num_streamers; s++) {
                if (better(rec[4 * (s * kFeedRows + u)], rec[4 * (s * kFeedRows + u) + 1], bk, bi)) {
                    bk = rec[4 * (s * kFeedRows + u)];
                    bi = rec[4 * (s * kFeedRows + u) + 1];
                }
            }
            best_ks[u] = bk;
            best_is[u] = bi;
            cand[kCandWords * chip + 2 * u] = bk;
            cand[kCandWords * chip + 2 * u + 1] = bi;
        }
        if constexpr (num_chips > 1) {
            for (uint32_t p = 0; p < cand_packets; p++) {
                const uint32_t off = p * packet_bytes;
                const uint32_t bytes = off + packet_bytes <= cand_bytes ? packet_bytes : cand_bytes - off;
                const uint32_t src = cand_addr + chip * cand_bytes + off;
                if (fabric.has_forward_connection() && hops_of(0, p & 1) > 0) {
                    perform_payload_send(fabric.get_forward_connection(), src, bytes, cand_hdr[p][0]);
                }
                if (fabric.has_backward_connection() && hops_of(1, p & 1) > 0) {
                    perform_payload_send(fabric.get_backward_connection(), src, bytes, cand_hdr[p][1]);
                }
            }
            noc_semaphore_wait_min(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cand_sem_addr),
                (launch + 1) * (num_chips - 1) * cand_packets);
            invalidate_l1_cache();
        }
        for (uint32_t u = 0; !sample && u < kFeedRows; u++) {
            for (uint32_t c = 0; c < num_chips; c++) {
                if (better(cand[kCandWords * c + 2 * u], cand[kCandWords * c + 2 * u + 1], best_ks[u], best_is[u])) {
                    best_ks[u] = cand[kCandWords * c + 2 * u];
                    best_is[u] = cand[kCandWords * c + 2 * u + 1];
                }
            }
        }
        uint32_t best_i = best_is[0];

        // staging in the parity-1 slots: a peer writes there only after this chip's next round 0
        const uint32_t stage = (slots + num_chips * vector_bytes + 63) & ~63u;
        const uint32_t head = stage, x0 = stage + 64, rope = x0 + vector_bytes;
        const InterleavedAddrGen<true> tok{.bank_base_address = tok_addr, .page_size = tok_bytes};
        noc_async_read(tok.get_noc_addr(0), head, 64);
        // sample: the parameters, the global list and the draw's weights after the rope tiles
        const uint32_t params = rope + rope_bytes, list = params + 64, weights = list + sampling::kListBytes;
        // the compact rope entries, at the end of the parity-1 slots (after everything staged above, in either kind)
        const uint32_t rope_c = (slots + 2 * num_chips * vector_bytes - 2 * kRopeEntry) & ~63u;
        // (staged bytes, plus the two 64 B alignments and the entries themselves)
        static_assert(
            feed_kind > 0 ||
                128 + vector_bytes + rope_bytes + 64 + 3 * sampling::kListBytes / 2 + 128 + 2 * kRopeEntry <=
                    num_chips * vector_bytes,
            "kind 0 staging overlaps the compact rope entries");
        static_assert(
            feed_kind == 0 || kFeedHc || 128 + 2 * vector_bytes + 2 * rope_bytes + 2 * row_bytes + 128 + 2 * kRopeEntry <=
                                  num_chips * vector_bytes,
            "verify staging overlaps the compact rope entries");
        static_assert(
            !kFeedHc || 128 + kQTiles * vector_bytes / hidden_tiles + 4 * rope_bytes + 2 * kQRowBytes + 4 * kRopeEntry + 64 <=
                            num_chips * vector_bytes,
            "R7.2 (1)(B): the HC feed's staging within the parity-1 slots");
        if constexpr (sample && !rows_mode) {
            const InterleavedAddrGen<true> par{.bank_base_address = params_addr, .page_size = 64};
            noc_async_read(par.get_noc_addr(0), params, 64);
        }
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(head);
        if constexpr (sample && !rows_mode) {
            volatile tt_l1_ptr uint32_t* l = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(list);
            sampling::merge(cand, num_chips, l);
            best_i = sampling::draw(
                l,
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(params),
                h[1],
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(weights));
        }
        if constexpr (feed_kind > 0 && kFeedHc) {
            feed_hc(h, best_is, stage, embed_addr, rope_addr, peer_tok_addr, out_addr);  // (R7.2 (1)(B): embed_addr the quarter table)
        } else if constexpr (feed_kind > 0) {
            feed_verify(h, best_is, stage, embed_addr, rope_addr, peer_tok_addr, out_addr, cb_base(2), rope_c);
        } else if constexpr (rows_mode && groups > 1) {
            // row groups: the same staging, one group at a time (x0 / rope / params / outputs of group gr at its offset
            // in the token state / params / out buffers); the rows' positions are words of the token state's
            // positions region (tok_pos_off), read once and written back after the last group
            constexpr uint32_t kRopeOff = 64 + vector_bytes, kEmbOff = kRopeOff + rows * rope_bytes;
            constexpr uint32_t kEntryOff = kEmbOff + row_bytes, kOutOff = kEntryOff + kRopeEntry;
            constexpr uint32_t kParOff = kOutOff + rows * 16, kListsOff = kParOff + rows * 64;
            constexpr uint32_t kGlobalOff = kListsOff + num_chips * sampling::kListBytes;
            constexpr uint32_t kWeightsOff = kGlobalOff + sampling::kListBytes;
            constexpr uint32_t kPosOff = (kWeightsOff + sampling::kListBytes + 63) & ~63u;
            constexpr uint32_t kPosBytes = (4 * kFeedRows + 31) & ~31u;
            static_assert(kPosOff + kPosBytes + 64 <= num_chips * vector_bytes, "rows feed staging (groups)");
            const uint32_t xr = stage + 64, roper = stage + kRopeOff, emb_l1 = stage + kEmbOff;
            const uint32_t entry = stage + kEntryOff, outr = stage + kOutOff, par = stage + kParOff;
            volatile tt_l1_ptr uint32_t* posw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + kPosOff);
            noc_async_read(tok.get_noc_addr(0, tok_pos_off), stage + kPosOff, kPosBytes);
            noc_async_read_barrier();
            const InterleavedAddrGen<true> emb{.bank_base_address = embed_addr, .page_size = row_bytes};
            const InterleavedAddrGen<true> rtab{.bank_base_address = rope_addr, .page_size = kRopeEntry};
            const InterleavedAddrGen<true> out{.bank_base_address = out_addr, .page_size = kFeedRows * 16};
            volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(outr);
            const uint32_t mask = h[kTokActive];
            for (uint32_t gr = 0; gr < groups; gr++) {
                // (an inactive group: only its out words, every row inactive)
                const bool on = ag.has(gr);
                if (on) {
                    noc_async_read(tok.get_noc_addr(0, 64 + gr * vector_bytes), xr, vector_bytes);
                    noc_async_read(tok.get_noc_addr(0, rope_off + gr * rows * rope_bytes), roper, rows * rope_bytes);
                }
                if constexpr (sample) {
                    const InterleavedAddrGen<true> pg{.bank_base_address = params_addr, .page_size = kFeedRows * 64};
                    noc_async_read(pg.get_noc_addr(0, gr * rows * 64), par, rows * 64);
                }
                noc_async_read_barrier();
                for (uint32_t u = 0; u < rows; u++) {
                    const uint32_t r = gr * rows + u;
                    if (!((mask >> r) & 1)) {
                        o[4 * u] = 0;
                        o[4 * u + 1] = posw[r];
                        o[4 * u + 2] = 0;
                        o[4 * u + 3] = 0;
                        continue;
                    }
                    uint32_t token = best_is[r];
                    if constexpr (sample) {
                        volatile tt_l1_ptr uint32_t* lists =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + kListsOff);
                        for (uint32_t c = 0; c < num_chips; c++) {
                            for (uint32_t w = 0; w < kListWords; w++) {
                                lists[c * kListWords + w] = cand[c * kCandWords + r * kListWords + w];
                            }
                        }
                        volatile tt_l1_ptr uint32_t* gl =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + kGlobalOff);
                        sampling::merge(lists, num_chips, gl);
                        token = sampling::draw(
                            gl,
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(par + u * 64),
                            posw[r],
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + kWeightsOff));
                    }
                    const uint32_t pos = posw[r] + 1 < max_pos ? posw[r] + 1 : max_pos - 1;
                    noc_async_read(emb.get_noc_addr(token), emb_l1, row_bytes);
                    noc_async_read(rtab.get_noc_addr(pos), entry, kRopeEntry);
                    noc_async_read_barrier();
                    scatter_row<rows>(emb_l1, xr, u);
                    expand_rope(entry, roper + u * rope_bytes);
                    posw[r] = pos;
                    o[4 * u] = token;
                    o[4 * u + 1] = pos;
                    o[4 * u + 2] = 1;
                    o[4 * u + 3] = 0;
                }
                if (on) {
                    noc_async_write(xr, tok.get_noc_addr(0, 64 + gr * vector_bytes), vector_bytes);
                    noc_async_write(roper, tok.get_noc_addr(0, rope_off + gr * rows * rope_bytes), rows * rope_bytes);
                }
                noc_async_write(outr, out.get_noc_addr(0, gr * rows * 16), rows * 16);
                noc_async_write_barrier();
            }
            noc_async_write(head, tok.get_noc_addr(0), 64);
            noc_async_write(stage + kPosOff, tok.get_noc_addr(0, tok_pos_off), kPosBytes);
            noc_async_write_barrier();
        } else if constexpr (rows_mode) {
            // stage: head | x0 | rope (rows x rope_bytes) | embedding row | rope entry | out (rows x 16 B) |
            // (sampling) params (rows x 64 B) | the chips' lists of a row | its global list | the draw's weights
            constexpr uint32_t kRopeOff = 64 + vector_bytes, kEmbOff = kRopeOff + rows * rope_bytes;
            constexpr uint32_t kEntryOff = kEmbOff + row_bytes, kOutOff = kEntryOff + kRopeEntry;
            constexpr uint32_t kParOff = kOutOff + rows * 16, kListsOff = kParOff + rows * 64;
            constexpr uint32_t kGlobalOff = kListsOff + num_chips * sampling::kListBytes;
            constexpr uint32_t kWeightsOff = kGlobalOff + sampling::kListBytes;
            static_assert(kWeightsOff + sampling::kListBytes + 64 <= num_chips * vector_bytes, "rows feed staging");
            const uint32_t xr = stage + 64, roper = stage + kRopeOff, emb_l1 = stage + kEmbOff;
            const uint32_t entry = stage + kEntryOff, outr = stage + kOutOff, par = stage + kParOff;
            noc_async_read(tok.get_noc_addr(0, 64), xr, vector_bytes);
            noc_async_read(tok.get_noc_addr(0, rope_off), roper, rows * rope_bytes);
            if constexpr (sample) {
                const InterleavedAddrGen<true> pg{.bank_base_address = params_addr, .page_size = rows * 64};
                noc_async_read(pg.get_noc_addr(0), par, rows * 64);
            }
            noc_async_read_barrier();
            const InterleavedAddrGen<true> emb{.bank_base_address = embed_addr, .page_size = row_bytes};
            const InterleavedAddrGen<true> rtab{.bank_base_address = rope_addr, .page_size = kRopeEntry};
            volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(outr);
            const uint32_t mask = h[kTokActive];
            for (uint32_t u = 0; u < rows; u++) {
                if (!((mask >> u) & 1)) {
                    o[4 * u] = 0;
                    o[4 * u + 1] = h[1 + u];
                    o[4 * u + 2] = 0;
                    o[4 * u + 3] = 0;
                    continue;
                }
                uint32_t token = best_is[u];
                if constexpr (sample) {
                    // the chips' lists of row u side by side, merged and drawn from with the row's parameters
                    volatile tt_l1_ptr uint32_t* lists =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + kListsOff);
                    for (uint32_t c = 0; c < num_chips; c++) {
                        for (uint32_t w = 0; w < kListWords; w++) {
                            lists[c * kListWords + w] = cand[c * kCandWords + u * kListWords + w];
                        }
                    }
                    volatile tt_l1_ptr uint32_t* gl =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + kGlobalOff);
                    sampling::merge(lists, num_chips, gl);
                    token = sampling::draw(
                        gl,
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(par + u * 64),
                        h[1 + u],
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + kWeightsOff));
                }
                const uint32_t pos = h[1 + u] + 1 < max_pos ? h[1 + u] + 1 : max_pos - 1;
                noc_async_read(emb.get_noc_addr(token), emb_l1, row_bytes);
                noc_async_read(rtab.get_noc_addr(pos), entry, kRopeEntry);
                noc_async_read_barrier();
                scatter_row<rows>(emb_l1, xr, u);
                expand_rope(entry, roper + u * rope_bytes);
                h[1 + u] = pos;
                o[4 * u] = token;
                o[4 * u + 1] = pos;
                o[4 * u + 2] = 1;
                o[4 * u + 3] = 0;
            }
            noc_async_write(head, tok.get_noc_addr(0), 64);
            noc_async_write(xr, tok.get_noc_addr(0, 64), vector_bytes);
            noc_async_write(roper, tok.get_noc_addr(0, rope_off), rows * rope_bytes);
            const InterleavedAddrGen<true> out{.bank_base_address = out_addr, .page_size = rows * 16};
            noc_async_write(outr, out.get_noc_addr(0), rows * 16);
            noc_async_write_barrier();
        } else {
            const uint32_t pos = h[1] + 1 < max_pos ? h[1] + 1 : max_pos - 1;
            const InterleavedAddrGen<true> emb{.bank_base_address = embed_addr, .page_size = vector_bytes};
            const InterleavedAddrGen<true> rtab{.bank_base_address = rope_addr, .page_size = kRopeEntry};
            noc_async_read(emb.get_noc_addr(best_i), x0, vector_bytes);
            noc_async_read(rtab.get_noc_addr(pos), rope_c, kRopeEntry);
            noc_async_read_barrier();
            expand_rope(rope_c, rope);
            h[0] = h[0] + 1;
            h[1] = pos;
            noc_async_write(head, tok.get_noc_addr(0), 64);
            noc_async_write(x0, tok.get_noc_addr(0, 64), vector_bytes);
            noc_async_write(rope, tok.get_noc_addr(0, rope_off), rope_bytes);
            noc_async_write_barrier();
            // out: (token, pos + 1), from the head block once its write to tok has left
            h[0] = best_i;
            h[1] = pos;
            const InterleavedAddrGen<true> out{.bank_base_address = out_addr, .page_size = 64};
            noc_async_write(head, out.get_noc_addr(0), 64);
            noc_async_write_barrier();
        }
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(launch_addr) = launch + 1;
        if constexpr (groups > 1) {
            for (uint32_t p = 0; p < kSlots; p++) {
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ccl_base_addr[p]) = expected[p];
            }
        }
    } else {
        noc_semaphore_set(ccl_sem[0], 0);
        noc_semaphore_set(ccl_sem[1], 0);
    }
    if (fabric.is_logically_connected()) {
        fabric.close();
    }
    if (links > 1 && fabric1.is_logically_connected()) {
        fabric1.close();
    }
}
