// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Resident Qwen3.6 decode: shared compile-time schedule of the streamer cores. One launch runs one
// decode step through `layers` decoder layers (layer l is a full-attention layer when
// attn_interval > 0 and (l + 1) % attn_interval == 0, else a linear-attention (Gated DeltaNet) layer)
// and, optionally, the lm_head. Every layer is two residual halves:
//   mixer: h = rmsnorm(x) (the norm weight is folded into the weights);  y = h @ W_proj (this core's
//          columns; GDN: qkvzab, conv1d(4 taps) + silu on the q|k|v columns, the conv history kept in
//          DRAM; attention: q | gate | k | v);  y goes to the layer's mixer cores (GDN head cores or
//          the attention leader + tail core), which return o;  partial = o @ W_out
//   mlp:   h = rmsnorm(x);  partial = down(silu(h @ G) * (h @ U))
// After each half the hub all-reduces the chips' partials (chip 0 folds x in), sums them and multicasts
// the new x to every streamer. The lm_head computes
// this core's logit columns of rmsnorm(x) @ W_head into an L1 buffer read by the host.
//
// Weights: one DRAM tensor per entry holding `distinct` layers of that kind at a fixed per-bank stride;
// the k-th layer of a kind uses copy k % distinct (benchmarks run many layers over few copies).
//
// Compile-time args (identical on the three RISCs of a streamer):
//   0 layers, 1 attn_interval, 2 num_chips, 3 num_streamers, 4 Ht, 5 It, 6 chip, 7 ring_bytes,
//   8 rms eps bits, 9 1/sqrt(hidden) bits, 10 sem_slots, 11 sem_act, 12 sem_gather, 13 sem_heads,
//   14 sem_rows, 15 ng_max, 16 nd_max, 17 nq_max (projection tiles per core, <= kBlk), 18 nv_max
//   (lm_head tiles per core), 19 conv_tiles (q|k|v tiles per chip), 20 Ot (out-proj K tiles),
//   21 gdn_heads (GDN head cores), 22 lm_head (0 / 1), then per entry e (see kEntries): 23 + 5e Kt, sb, pages,
//   page_size, block_bytes, then 53 sem_local (conv history write-backs done, for the reader), 54 batch
//   (users per step, 1 / 2 / 4 / 8), 55 sem_addr (CB addresses exchanged with the hub), 56 o_heads (GDN
//   head cores that write o, one per value head), 57 column block tiles (kBlk), 58 sem_ring (local: the
//   ring step + 1, from the reader to the writer), 59 verify (0 / 1), 60 fc (0 / 1), 61 sample (0 / 1: the
//   lm_head writes this core's top sampling::kTopK logits instead of its largest, see sampling.hpp)
//
// fc (the MTP draft layer, no GDN layers): x of layer 0 is fc([norm_e(e) | norm_h(h)]) for the token state's
// two vectors per row (embedding e, then the main model's last x as h). Chip c's K slice of the fc is slice
// c % (chips / 2) of rmsnorm(e) (first half of the chips) or rmsnorm(h) (second half), the norm weights folded
// into the fc rows; its weights stream through entry kQkvz and the partials make an extra hub round 0, so the
// layers' rounds start at 1.
//
// Verify: the batch is two rows of one user at positions p and p + 1 (a token and its draft), so row 1's
// conv window holds row 0's input of the same step. The history of a GDN layer is then a ring of 4 pair
// slots: T(j) holds (v_j, v_j+1) as rows (0, 1) of every 32x32 view, for the layer's inputs v. At ring
// step k (token state word 0) the window is T(k), T(k + 1) and T(k + 2) with row 1 of T(k + 2) masked off
// and replaced by row 0 of this step's input y (a 0/1 matmul moves view row R - 1 to odd row R); the
// step writes T(k + 2) = (v_k+2, y0), T(k + 3) = y and T(k + 4) = (y1, -). The next step starts at ring
// step k + 1 (row 0 kept) or k + 2 (both rows kept); only row 0 of the third slot is ever read.
//
// Verify of R > 2 rows (DFlash2: rows t, d_1 .. d_R-1 at p .. p + R - 1): the history of a GDN layer is a ring
// of kRingSlots single-row slots, stored as kRingSlots / R blocks of R-row tiles (block b holds slots
// b R .. b R + R - 1 as rows 0 .. R - 1). At ring step k the history rows h_0 .. h_2 (inputs at p - 3 .. p - 1)
// are slots k .. k + 2 (mod kRingSlots), which lie in the two blocks from k's; the step writes its input row r
// to slot k + 3 + r. The window of tap j (0 = oldest) of row r is the input at p + r - 3 + j: row r - 3 + j of y,
// or history row r + j, both picked by 0/1 matrices (cb_shift: S_j, then per tap the two blocks' H_j,b, built
// by the reader for k). After accepting a drafts the next step starts at ring step k + 1 + a.
//
// Batch: every activation tile is a batch x 32 tile, row u for user u (face 0 holds columns 0..15 of
// all rows, face 1 columns 16..31). The weights stream once per step for all users.
#pragma once

#include <stdint.h>
#include "active_rows.hpp"  // groups (row groups) for the constants below

namespace resident {

constexpr uint32_t kEntries = 6;
constexpr uint32_t kQkvz = 0, kQkvg = 1, kOut = 2, kGateUp = 3, kDown = 4, kHead = 5;

// streamer CBs
constexpr uint32_t cb_w0 = 1;  // weight ring, entry e -> cb_w0 + e (1..6)
constexpr uint32_t cb_consumed = 7;
constexpr uint32_t cb_act = 8;    // mlp intermediate activation (It)
constexpr uint32_t cb_dout = 9;   // out-proj / down columns before the chip-0 residual fold
constexpr uint32_t cb_pout = 10;  // partial sent to the hub
constexpr uint32_t cb_x = 11;
constexpr uint32_t cb_x_full = 12;
constexpr uint32_t cb_h = 13;
constexpr uint32_t cb_h_full = 14;
constexpr uint32_t cb_g = 15;  // gate columns of this core (one full-tile block of 1x32 tiles)
constexpr uint32_t cb_aslice = 16;
constexpr uint32_t cb_qkvz = 17;       // projection columns of this core
constexpr uint32_t cb_qkvz_out = 18;   // after conv1d + silu (q|k|v columns) / passthrough
constexpr uint32_t cb_conv_w = 19;     // this GDN layer's 4 taps x kBlk (streamed)
constexpr uint32_t cb_conv_hist = 20;  // this GDN layer's 3 previous inputs x kBlk, oldest first (streamed)
constexpr uint32_t cb_o_in = 21;       // mixer output (Ot), written by the mixer cores
constexpr uint32_t cb_u = 26;          // up columns of this core
constexpr uint32_t cb_hist_out = 30;   // this step's input to the conv (the newest history entry)
constexpr uint32_t cb_logits = 31;     // lm_head columns of this core (read by the host)
// The per-core column blocks of the elementwise phases (conv1d + silu, silu(g) * u) hold kBlk batch x 32
// tiles (CT 57: a whole number of 32x32 views, 32 / batch tiles each), so the SFPU math runs on the 32x32
// views below instead of once per small tile (an SFPU op covers a full 32x32 tile).
constexpr uint32_t kBlk = get_compile_time_arg_val(57);
constexpr uint32_t kBlkViews = kBlk * get_compile_time_arg_val(54) / 32;
static_assert(kBlkViews * 32 == kBlk * get_compile_time_arg_val(54), "a column block is whole 32x32 views");
constexpr uint32_t cb_qkvz_full = 22;
constexpr uint32_t cb_qkvz_out_full = 23;
constexpr uint32_t cb_conv_w_full = 24;     // [tap] full tiles
constexpr uint32_t cb_conv_hist_full = 25;  // [slot] full tiles, oldest first
constexpr uint32_t cb_g_full = 27;
constexpr uint32_t cb_u_full = 28;
constexpr uint32_t cb_aslice_full = 29;
constexpr uint32_t kUnit = 64;
constexpr uint32_t batch = get_compile_time_arg_val(54);
static_assert(batch == 1 || batch == 2 || batch == 4 || batch == 8, "custom_mm takes 1, 2, 4 or 8 rows");
constexpr uint32_t kTileBytes = 64 * batch;        // a batch x 32 bf16 tile
// O-1c (named arg hub_bfp8): the partial for the hub packed as bfp8 batch x 32 tiles (17 / 32 of bf16's bytes: half the
// all-reduce's fabric traffic) into CB 47; cb_pout stays as the writer's staging for the feed's records / lists
constexpr bool kHubBfp8 = get_named_compile_time_arg_val("hub_bfp8") != 0;
constexpr uint32_t cb_part = kHubBfp8 ? 47 : 10;
// (packed from an fp32 DST, a bfp8 batch x 32 tile comes out as its 2 * batch exponents padded to 32 B, then the 32 *
// batch mantissa bytes: 288 B at batch 8, not the 272 B tt-metal sizes it as — tests/bfp8_tiny_probe.py; ttnn's own
// typecast config pads the exponents to 64 B)
constexpr uint32_t kPartExpPad = 32;
// O-1c accuracy (named arg hub_res): the hub adds the residual (mlp_hub.cpp), chip 0 sends its partial without it
constexpr bool kHubRes = get_named_compile_time_arg_val("hub_res") != 0;
constexpr uint32_t kPartTileBytes = kHubBfp8 ? kPartExpPad + kTileBytes / 2 : kTileBytes;
constexpr uint32_t kBlkBytes = kBlk * kTileBytes;  // kBlkViews 32x32 bf16 tiles
// 32x32 views of a column block that hold its first n tiles
constexpr uint32_t views_of(uint32_t n) { return (n * batch + 31) / 32; }
// rmsnorm of a batch > 1: ones and the row-fold matrix (see rmsnorm_rows)
constexpr uint32_t cb_ones_full = 32;
constexpr uint32_t cb_fold = 33;
constexpr uint32_t cb_sumsq = 34;  // fp32 scratch, 2 tiles
constexpr uint32_t cb_rinv = 35;   // fp32, per-row 1 / rms on the view rows
constexpr uint32_t cb_eye = 38;    // rmsnorm of a batch > 1: the identity (bf16 32x32)
constexpr uint32_t cb_groups = 37;  // row groups: the step's active-group mask (one word, reader -> compute)
// row groups: h is written over x (cb_x / cb_h one aliased memory, E4.1: a group's x less L1); chip 0 keeps its
// residual columns of x per group aside first (groups x nd_max tiles)
constexpr bool kHInPlace = groups > 1;
constexpr uint32_t cb_xres = 39;
constexpr uint32_t cb_shift = 36;  // verify: even-row identity, row R - 1 -> odd R, row R + 1 -> even R
                                   // (R > 2 rows: S_0..2, then H_j,0 | H_j,1 per tap j, see above)

// token state (DRAM, uint32 words): [0] conv ring step (advances once per step), [1 + u] position of
// user u; x0 (hidden bf16 as batch x 32 tiles) at kTokX0; per user the rope cos, sin, -sin tiles of its
// position (32x32 bf16, rows replicated) at kTokRope
constexpr uint32_t kTokX0 = 64;

// optional timeline: per layer kTsWords words, reader [0, 8), writer [8, 16), compute [16, 26); MoE (slice 3): 26 the MoE reader's
// record seen, 27 / 28 / 29 the router writer's tile seen / row or list sent / gather sent, 30 the router reader's ring 2 push, 31 a
// column owner's partner rows in
constexpr uint32_t kTsWords = 32;
// (P1 R7, the kernel config buffer: the timeline is a build option, named arg ts = ResidentModel(timeline=); without it the streamer
// kernels read no timeline address and carry no mark code — ~1 KB of the streamer core's text at the KCB 40 limit)
constexpr bool kTs = get_named_compile_time_arg_val("ts") != 0;

constexpr uint32_t layers = get_compile_time_arg_val(0);
constexpr uint32_t attn_interval = get_compile_time_arg_val(1);
constexpr uint32_t num_chips = get_compile_time_arg_val(2);
constexpr uint32_t num_streamers = get_compile_time_arg_val(3);
constexpr uint32_t Ht = get_compile_time_arg_val(4);
constexpr uint32_t It = get_compile_time_arg_val(5);
constexpr uint32_t chip = get_compile_time_arg_val(6);
constexpr uint32_t ring_bytes = get_compile_time_arg_val(7);
constexpr uint32_t eps_bits = get_compile_time_arg_val(8);
constexpr uint32_t inv_sqrt_hidden_bits = get_compile_time_arg_val(9);
constexpr uint32_t sem_slots = get_compile_time_arg_val(10);
constexpr uint32_t sem_act = get_compile_time_arg_val(11);
constexpr uint32_t sem_gather = get_compile_time_arg_val(12);
constexpr uint32_t sem_heads = get_compile_time_arg_val(13);
constexpr uint32_t sem_rows = get_compile_time_arg_val(14);
constexpr uint32_t ng_max = get_compile_time_arg_val(15);
constexpr uint32_t nd_max = get_compile_time_arg_val(16);
constexpr uint32_t nq_max = get_compile_time_arg_val(17);
constexpr uint32_t nv_max = get_compile_time_arg_val(18);
constexpr uint32_t conv_tiles = get_compile_time_arg_val(19);
constexpr uint32_t Ot = get_compile_time_arg_val(20);
// row groups: the mixers' output o (cb_o_in) and the mlp activation (cb_act) share one memory (o is consumed by the
// out-projection before any peer's activation slice of the layer arrives; the activation by the down projection
// before any mixer writes the next o); its address goes to the mixers at launch (SEM_RADDR on the mixer cores).
// cb_o_in then moves groups x It pages per layer (its first groups x Ot hold o) so both FIFOs wrap every layer.
constexpr bool kOinInAct = groups > 1;
static_assert(!kOinInAct || It >= Ot, "o shares the activation's memory");
constexpr uint32_t kOinPages = kOinInAct ? groups * It : groups * Ot;
constexpr uint32_t gdn_heads = get_compile_time_arg_val(21);
constexpr bool lm_head = get_compile_time_arg_val(22) != 0;
constexpr uint32_t Hf = Ht / 32;
// (fc: the token state's second vector; tt-strata P1 R2 D3 (named arg ple): the PLE's e row, after x0)
constexpr uint32_t kTokRope =
    kTokX0 + ((get_compile_time_arg_val(60) || get_named_compile_time_arg_val("ple") != 0) ? 2 : 1) * Ht * kTileBytes;
constexpr uint32_t kTokBytes = kTokRope + 3 * 2048 * batch;
static_assert(
    get_compile_time_arg_val(15) <= 32 && get_compile_time_arg_val(17) <= 32, "column blocks exceed one full tile");

constexpr uint32_t sem_local = get_compile_time_arg_val(53);
constexpr uint32_t sem_addr = get_compile_time_arg_val(55);
constexpr uint32_t o_heads = get_compile_time_arg_val(56);
constexpr uint32_t sem_ring = get_compile_time_arg_val(58);
constexpr bool verify = get_compile_time_arg_val(59) != 0;
static_assert(!verify || batch >= 2, "verify runs two or more rows of one user");
constexpr bool verify_pair = verify && batch == 2;  // MTP: pair slots
constexpr bool verify_rows = verify && batch > 2;   // DFlash2: a ring of single-row slots
constexpr uint32_t kRingSlots = 16;

// conv history slots per (streamer, GDN copy) row (verify_rows: blocks of batch single-row slots)
// rows per user of a verify of R > 2 rows: the batch (one user), or with verify rows vrows_r (8 / R users per group's
// tiles, user k in rows k R ..; active_rows.hpp)
constexpr uint32_t kVR = verify_rows && groups > 1 ? vrows_r : batch;
constexpr uint32_t kUPG = batch / kVR;  // users per group
static_assert(!verify_rows || (kRingSlots % kVR == 0 && kVR + 3 <= kRingSlots && batch % kVR == 0), "ring of slots");
constexpr uint32_t kHistSlots = verify_rows ? kRingSlots / kVR : (verify ? 4 : 3);
// verify rows (DB1, row groups; active_rows.hpp): group gr's batch rows are kUPG users of kVR rows (user k in rows
// k kVR ..), each with its own ring step (token-state word, read by the reader; the writer takes it from the reader's
// copy at cb_dout + kVRingCopy); the group's history rows at gr * num_streamers * gdn_copies further; a group reads all
// kHistSlots blocks of its users' rings (block order, kHPG slots of cb_conv_hist per group), its row selections H_b,j
// (both users' rows, block b absolute) at cb_shift tiles 3 + 3 (gr kHistSlots + b) + j (the S_j at 0 .. 2 are shared)
constexpr bool kVRows = verify_rows && groups > 1;
constexpr uint32_t kShiftTiles = kVRows ? 3 + 3 * kHistSlots * groups : 9;
constexpr uint32_t kHPG = kVRows && kHistSlots > 3 ? kHistSlots : 3;  // cb_conv_hist slots per group
constexpr uint32_t kVRingCopy = 64;
constexpr uint32_t gdn_layers = layers - (attn_interval > 0 ? layers / attn_interval : 0);
constexpr bool fc_in = get_compile_time_arg_val(60) != 0;
constexpr bool sample = get_compile_time_arg_val(61) != 0;
// (sampling serves batch 1, or every row of a rows-mode batch: see streamer_writer.cpp)
static_assert(!fc_in || gdn_layers == 0, "fc streams through the GDN projection entry");
constexpr uint32_t kRound0 = fc_in ? 1 : 0;  // hub round of layer 0's mixer half

FORCE_INLINE bool is_attn(uint32_t l) { return attn_interval > 0 && (l + 1) % attn_interval == 0; }

// tt-strata P1 R3 (named arg moe, tt/resident/fn_moe.py, docs/tt/resident-r3-moe.md): every layer's mlp half is Flash-Next's routed
// MoE instead of the SwiGLU. Slice 1: no router (the layers' routing records come from DRAM), no shared expert. One MoE core per DRAM
// bank (the bank's core j = 0) runs ring role r = the bank's position in the demo's BF4 ring for this chip's experts of the layer
// (record: n, then local expert index and weight per expert):
//   W0/W1 of its role's intermediate columns (3 for even r, 2 for odd), straight from the demo's tensors in its bank (an even role also
//   reads its odd column's last two half blocks from the next role's bank): 8 pair blocks [10 K x 4] (ct 4) and 4 half blocks
//   [20 K x 2] (ct 2) into one DEST, then silu(g) * u * w_e on the SFPU and its activation tiles to every role, at that role's rotated
//   offset (fn_moe.act_offset);
//   W2 one iteration at a time (outputs 10 r .. 10 r + 3, + 4 .. + 7, + 8 .. + 9) over all its experts in one DEST, chip 0 adding the
//   residual x (hub_res is off at batch 1), to the hub slot at tile 10 r. The bank's core j = 3 writes the pad tiles 80 + 2 b, 81 + 2 b
//   as zeros; every streamer still counts once in the hub's gather per round.
constexpr bool kMoe = get_named_compile_time_arg_val("moe") != 0;
constexpr uint32_t sem_moe = get_named_compile_time_arg_val("sem_moe");  // activation arrivals (all 8 roles, per expert)
constexpr uint32_t cb_moe_act = 0;      // the routed activations: kMoeMax experts x kMoeK tiles, this role's rotated K order
constexpr uint32_t cb_moe_rec = 51;     // the routing records, one kMoeRecBytes page per layer (reader; the writer and compute read)
constexpr uint32_t cb_moe_aslice = 52;  // this role's activation tiles of each expert (compute -> writer)
constexpr uint32_t cb_moe_out = 53;     // this role's kMoeOut output tiles (compute -> writer)
constexpr uint32_t cb_moe_tmp = 54;     // chip 0: the output before the residual
constexpr uint32_t cb_moe_zero = 55;    // zero tiles (the writer's); R7.1(b) rows: + the 0 / 1 row masks at kMoeMaskTile, kMoeMaskTile + 1
constexpr uint32_t kMoeMaskTile = 10;   // (= kMoeOut: the zero tiles before them)
constexpr uint32_t kMoeEntry = kGateUp;  // the ring CB (bfloat4_b pages) the expert blocks are unpacked through
constexpr uint32_t kMoeBlockTiles = 40, kMoeBlock = kMoeBlockTiles * 576;  // a block: 23,040 B
constexpr uint32_t kMoePage = 5760, kMoePages = kMoeBlock / kMoePage;    // read packets (10 tiles)
constexpr uint32_t kMoeW01Bytes = 10 * kMoeBlock, kMoeW2Bytes = 5 * kMoeBlock;  // one expert's piece in a bank
// tt-strata P1 R7.1(b) (named arg moe_rows): the MoE of a verify of 2 rows (verify_pair: the token at p, the draft at p + 1). Each row
// routes on its own; a record holds the union of the rows' experts of this chip (kMoeMax: 10 a row), a gate per row and a weight per
// (row, expert), 0 where the row did not pick the expert (fn_moe.rec_layout / record_rows; one row: record()'s words 1, 2, 12, 22)
constexpr uint32_t kMoeRows = get_named_compile_time_arg_val("moe_rows");
constexpr uint32_t kMoeMax = 10 * kMoeRows, kMoeK = 20, kMoeOut = 10, kMoeRing = 8;
constexpr uint32_t kMoeRecWords = kMoeRows == 1 ? 32 : 96, kMoeRecBytes = 4 * kMoeRecWords;
constexpr uint32_t kRecGate = 1, kRecIds = 1 + kMoeRows, kRecGid = kRecIds + kMoeMax * (1 + kMoeRows);
constexpr uint32_t rec_w(uint32_t r) { return kRecIds + kMoeMax * (1 + r); }  // (row r's weights)
static_assert(kRecGid + kMoeMax <= kMoeRecWords && (kMoeRows == 1 || rec_w(0) == 23), "fn_moe.rec_layout");
static_assert(!kMoe || ((batch == 1 || (verify_pair && kMoeRows == 2)) && batch == kMoeRows && groups == 1 && (!verify || verify_pair) &&
                        !fc_in && !rows_mode && Ht >= 80),
              "R3 slice 1: batch 1 decode; R7.1(b): or a verify of 2 rows");
// Slice 2 (named arg moe_shared): + the shared expert, this chip's TP/4 slice (5 intermediate columns, bf8, fn_moe.shared_bank_stream):
// the bank's core j = 1 of roles 0..4 runs column i = its role (gate | up over K: 4 blocks [20 K x 2] through the bf8 entry's CB),
// a = silu(g) * u * gate (record word 1), one tile to every MoE core at cb_moe_act tile kMoeSharedAct + i; each MoE core's W2 then
// ends every iteration with the shared down block of its outputs ([5 K x 4] or [5 K x 2]), finalized there, so W2 always runs (also
// with no routed expert on this chip). Per bank and layer copy kMoeSharedCopyTiles bf8 tiles: column role's 160 gate|up tiles (zeros
// for roles 5..7), the 20 + 20 + 10 down tiles, 2 pad tiles. Core codes (runtime args): 1 MoE core, 2 shared core, 0 other.
constexpr bool kMoeShared = get_named_compile_time_arg_val("moe_shared") != 0;
constexpr uint32_t kMoeEntry8 = kDown;  // the ring CB (bfloat8_b pages) the shared expert's blocks are unpacked through
constexpr uint32_t kMoeTile8 = 1088, kMoePage8 = 10 * kMoeTile8;
constexpr uint32_t kMoeSharedCols = 5, kMoeSharedAct = kMoeMax * kMoeK, kMoeSharedCopyTiles = 212, kMoeSharedDown = 160;
constexpr uint32_t kMoeActPages = kMoeSharedAct + (kMoeShared ? kMoeSharedCols : 0);
static_assert(!kMoeShared || kMoe, "the shared expert rides on the MoE half");
// Slice 3 (named arg moe_router; fn_moe.py "slice 3" for the word layouts, emulate_routing for the arithmetic): the router on device,
// split over the chips (each chip its own 128 experts: 4 column tiles, and a K quarter of the shared gate's column). Router cores
// (code 3): j2 / j3 of role r = unit u = 2 r + j - 2 of column tile kRouterCols chip + u / 4, K quarter u % 4 (its kRouterKt bf16
// tiles prefetched into ring 2 during the mixer half from the router's bank stream: per bank and layer copy kRouterCopyTiles, slot 0 /
// 1 / 2 = j2 / j3 / the gate) through the matmul at kRouterFid with cb_h's 1 x 32 tiles (K offset: compute arg) as in0 -> one fp32
// tile. A column's quarter-0 unit (role 2 t, j2) owns it: the other three units' writers send their row 0 into its cb_moe_rpart pages
// and count on its sem_rpart, its compute adds them in fp32 on the SFPU and its writer builds the column's list (kRouteK packed keys,
// then the ids) into the hub's local slot t; j1 of kGateRole sends its gate partial to slot kRouterCols. The hubs merge, exchange and
// merge again over the fabric, compute the weights and the gate and multicast each layer's record of this chip into every streamer's
// record page (cb_moe_rec, backed by an L1 tensor), then set the streamers' route semaphore to l + 1; the MoE / shared cores wait for it.
constexpr bool kMoeRouter = get_named_compile_time_arg_val("moe_router") != 0;
constexpr uint32_t sem_route = get_named_compile_time_arg_val("sem_route");          // streamers: records in (the hub sets it)
constexpr uint32_t sem_route_hub = get_named_compile_time_arg_val("sem_route_hub");  // hub: router lists in
constexpr uint32_t sem_rpart = get_named_compile_time_arg_val("sem_rpart");          // a column owner: its partners' rows in
constexpr uint32_t sem_route_w = get_named_compile_time_arg_val("sem_route_w");      // streamers: the record's weights / gate in
constexpr uint32_t cb_moe_ring2 = 56;   // a router unit's kRouterKt bf16 K tiles (prefetched)
constexpr uint32_t cb_moe_rout = 57;    // the router unit's fp32 32 x 32 output tile
constexpr uint32_t cb_moe_rpart = 58;   // a column owner's 3 partner rows (fp32 32 x 32 pages, row 0 written; UnpackToDestFp32)
// (a MoE / shared core: one page per layer once the record's phase 2 is in, writer -> compute: the weights / gate may be read)
constexpr uint32_t cb_moe_recw = 59;
constexpr uint32_t kRouteK = 10, kRouteListWords = 2 * kRouteK, kRouterCols = 4, kRouteLocal = kRouterCols + 1, kGateRole = 5;
constexpr uint32_t kRouterKt = 20, kRouterCopyTiles = 3 * kRouterKt, kRouterTile = 2048, kRouterPage = 4 * kRouterTile;
constexpr uint32_t kRouterTrid = 8;
// (the hub's route lists tensor, mlp_hub.cpp: per local slot kMoeRows lists of kRouteListWords, then their count words at kRouteCnt)
constexpr uint32_t kRouteSlotWords = kRouteListWords * kMoeRows, kRouteCnt = kMoeRows == 1 ? 120 : 208;
// (named arg moe_inflight, RESIDENT_MOE_INFLIGHT) expert blocks a MoE core's reader keeps in flight beyond the one it retires (the
// static stream keeps 2): the expert stream starts only once the record is in, so its latency is not hidden by prefetch
constexpr uint32_t kMoeInFlight = get_named_compile_time_arg_val("moe_inflight");
// (P1 MoE-balance probe, timing only; named arg moe_slice, RESIDENT_MOE_SLICE, default 0) each record entry is one chip's quarter of an
// expert (5 of its 20 intermediate tiles, the column-split layout): a bank streams 2.5 W0/W1 blocks on average (an even role 3 and an
// odd role 2, the even role's third from the odd bank every other entry: the banks alike) and 1 W2 block an entry, through the same
// stages as a whole expert (record, W0/W1, the activation exchange, W2 in DEST). Zero weights: the values mean nothing; the times are
// the slices' cost (r2_check timing --loads slice:n)
constexpr bool kMoeSlice = get_named_compile_time_arg_val("moe_slice") != 0;
static_assert(kMoeInFlight >= 1 && kMoeInFlight + 1 < kRouterTrid, "the expert stream's transaction ids below the router's");
// (named arg moe_bank_priority, RESIDENT_MOE_BANK_PRIORITY; slice 3) bank priority for the routed experts: from the record of layer
// l - 1 until the bank's MoE core has issued that layer's expert blocks (it counts on the other three cores' sem_moe, unused there),
// cores j1..j3 issue no weight block of their (static, prefetched) stream of layer l
constexpr bool kMoeBankPriority = get_named_compile_time_arg_val("moe_bank_priority") != 0;
// router roles of a core (writer runtime arg): its column's owner, a partner (quarter 1..3), the gate core
constexpr uint32_t kRouterNone = 0, kRouterOwner = 1, kRouterPartner = 2, kRouterGate = 3;
static_assert(!kMoeRouter || kMoeShared, "the router rides on the shared-expert slice (the gate)");

// The conv history of a GDN copy is a ring of 3 slots advanced once per use: GDN layer g (use g / copies
// of copy g % copies within the step) at ring step s (token state word 0) is the ring's step
// s * uses + g / copies; slot (step + j) % 3 holds the j-th oldest input and the step's input replaces slot
// step % 3. All users share the ring order, so it follows the step count, not a position.
FORCE_INLINE uint32_t conv_step(uint32_t s, uint32_t g, uint32_t copies) {
    const uint32_t c = g % copies;
    const uint32_t uses = (gdn_layers - c + copies - 1) / copies;
    return s * uses + g / copies;
}

// (named arg proj_fidelity, RESIDENT_PROJ_FIDELITY; 0 = off, else a MathFidelity value) the weight entries in the named arg
// proj_entries mask (model.py: the bf8 ones) — and, with kDown's bit, the MoE shared expert's bf8 blocks — through the regular matmul
// (llk_math_matmul at that fidelity, one [1 x 32] x [32 x 32] tile at a time) instead of custom_mm, whose SrcA keeps only 5 significand
// bits (LoFi): r3_probe2, bf8 weights rel 1.34% -> 0.28% at HiFi2. Batch 1 and one row group only (else custom_mm as before).
constexpr uint32_t kProjFidelity = get_named_compile_time_arg_val("proj_fidelity");
constexpr uint32_t kProjEntries = get_named_compile_time_arg_val("proj_entries");
constexpr bool kProjHiFi = kProjFidelity != 0 && batch == 1 && groups == 1;
template <uint32_t E>
constexpr bool proj_hifi() {
    return kProjHiFi && ((kProjEntries >> E) & 1) != 0;
}

// tt-strata P1 R2 (named arg hc; docs/tt/resident-r2-hc.md 4.3 layout A, tt/resident/fn_hc.py hc_read_device / HcRef the arithmetic):
// the hyper-connections. Every streamer of chip c keeps the chip's slice of the 4-branch residual R (hidden tiles [20 c, 20 c + 20) of
// every branch) as 4 fp32 32x32 views (cb_hc_r32; tiny tile j of view b = R_b's hidden tile 20 c + j, tiles 20..31 zero) and their bf16
// copies (cb_hc_r16, pages 0..3). Each half-layer (a GR: the mixer's, then the MLP's) runs 3 hub rounds instead of 1:
//   write  R_b += a_b y (y: the hub's previous round, its chip slice copied by the writer into the y view, cb_hc_r16 page 5)
//   DJ     the units of this streamer (48 per chip, unit u on streamer u % 32): a unit is one 1 x 32 chunk of the DJ round's rows
//          layout (fn_hc.dj_units / unit_columns): the hub vector's 32 x 32 tiles 0, 1 hold P_b,t as row t + 16 (b % 2) of tile b / 2,
//          and chunk q of a tile = face q / 8, rows 2 (q % 8), 2 (q % 8) + 1; the unit's 32 dj columns are those positions, so its
//          1 x 32 product bf16(R_b) . dj (HiFi2, entry kHcDJ, K = 20 tiles) goes to its slot tile as is; an ss streamer (one per branch):
//          ss_b = sum R16_b^2 -> slot tile kHcSs0 + b, element b  (round 1: summed over chips)
//   post   every streamer: r_b = rsqrt(ss_b / 2560 + eps); S0 = r_0 Ea + r_1 Eb, S1 = r_2 Ea + r_3 Eb (Ea, Eb: ones at (t, t), (t, 16 + t),
//          t <= 10); O = S0 . T0 + S1 . T1 (HiFi4, 32 x 32: D_t at row t < 10, J at row 10); a = 2 sigmoid(J); an up streamer (hidden
//          tile j): L = O sigmoid(O) (one bf16 32 x 32 tile, rows 0..9), G_b = sigmoid(L . up column 4 j + b) (K = 10 tiles: L's chunks
//          0..4, 8..12, the up rows host-permuted to them; one block of the DJ entry's geometry), x_in tile = bf16(sum_b (G_b g_b,j)
//          (R_b,j r_b)) -> slot tile 20 c + j  (round 2: a gather)
//   block  h = x_in (no rmsnorm; the writer copies the gather round's vector into cb_h) through the block as before; its partial
//          without the chip-0 residual  (round 3: y)
// The model sets the define RESIDENT_SIZE_OS with hc: the MoE compute functions and the data-movement kernels are built for size (the
// streamer kernels' text must fit the 70688 B kernel config buffer); the HC compute functions always are.
constexpr bool kHc = get_named_compile_time_arg_val("hc") != 0;
constexpr uint32_t kHcDJ = 6;  // the HC ring entry (Entry<6>; geometry from named args; the up columns stream through it too)
constexpr uint32_t cb_hc_r32 = 40, cb_hc_cs = 41, cb_hc_r16 = 42, cb_hc_r16t = 43, cb_hc_out = 44, cb_hc_s = 45;
constexpr uint32_t cb_hc_m = 46, cb_hc_d = 48, cb_hc_Lf = 49, cb_hc_g = 50, cb_hc_dj = 60, cb_hc_tok = 62;
// (the post-op's S0, S1: fp32 32 x 32; L as one bf16 32 x 32 tile (cb_hc_Lf) and its 1 x 32 view (cb_hc_L, G's in0 chunks))
constexpr uint32_t cb_hc_S = 61, cb_hc_L = 47;
constexpr uint32_t cb_hc_sync = 63;  // (a compute-internal pack -> unpack token: the state views written by pack, read by unpack)
constexpr uint32_t kHcUnits = 48, kHcRank = 10, kHcSlice = 20, kHcMaxUnits = 2;
// P1 R7.1(a) (tt/resident/fn_hcb.py, layout A for NR rows): a verify step's NR = batch rows (one user's token and its drafts at
// positions p .. p + NR - 1) through the same hyper-connections, every HC buffer in the step's NR x 32 tile format (tiny tiles of NR
// rows, row u = user u; a 32 x 32 view's row R holds user R % NR). NR = 1 is the batch-1 layout above exactly. Per NR: a branch's 20
// tiny tiles take kHcRV views; the DJ round's units (the same 48 products, NR rows each) fill kHcTViews T views (kHcPerFace units a
// face, kHcHalves half blocks a branch), the ss tiles follow at kHcSs0; the post-op's O rows rho(t, u) = NR t + u (kHcOTiles tiles).
constexpr uint32_t kNR = kHc ? batch : 1;
constexpr uint32_t kHcTpv = 32 / kNR;                                     // tiny tiles a 32 x 32 view
constexpr uint32_t kHcRV = (kHcSlice * kNR + 31) / 32;                   // views a branch (R32, R16, the y view)
constexpr uint32_t kHcPerFace = 8 / kNR;
constexpr uint32_t kHcHalves = (6 + kHcPerFace - 1) / kHcPerFace;
constexpr uint32_t kHcTViews = (4 * kHcHalves + 1) / 2;
constexpr uint32_t kHcSs0 = kHcTViews * kHcTpv;
constexpr uint32_t kHcOTiles = (11 * kNR + 31) / 32;
// (P1 R7 speed) the last view's tiny tiles of the slice; when they lie in its faces 0, 1 (half the view: NR = 2 or 4), ops on that view
// may run on faces 0, 1 only (hc_write)
constexpr uint32_t kHcLastTiles = kHcSlice - (kHcRV - 1) * kHcTpv;
constexpr bool kHcLastHalf = kHcRV > 1 && 2 * kHcLastTiles <= kHcTpv;
// a DJ unit's branch from its slot tile (fn_hcb.unit_place; NR = 1: fn_hc.dj_units' 32 (b / 2) + 8 (2 (b % 2) + fl) + k)
constexpr uint32_t hc_unit_branch(uint32_t slot) {
    return (2 * (slot / kHcTpv) + ((slot % kHcTpv) / kHcPerFace) / 2) / kHcHalves;
}
// cb_hc_r16 pages (bf16 32x32): 0 .. 4 kHcRV - 1 the branches' bf16 R (branch b from page b kHcRV), then E0 (ones in column 0), the y
// view(s) (kHcRV pages), a page whose tiny tile 0 is ones (NR = 1) / the user selector (row u: ones at columns = u mod NR), then for
// NR > 1 the row constants: U_u (32 x 32, rows = u mod NR ones; kNR pages), e_u (tiny tile u of one page: row u ones), Ind_h,u (one page:
// tiny tile 2 u + h row 0 ones at the columns R of half h, R = u mod NR), E_i (kHcOTiles kHcTViews pages: S_i's 0 / 1 selection)
constexpr uint32_t kHcE0 = 4 * kHcRV, kHcYView = kHcE0 + 1, kHcOnesPage = kHcYView + kHcRV, kHcOnesTiny = kHcOnesPage * kHcTpv;
constexpr uint32_t kHcUPage = kHcOnesPage + 1, kHcEuPage = kHcUPage + kNR, kHcIndPage = kHcEuPage + 1, kHcEPage = kHcIndPage + 1;
constexpr uint32_t kHcR16Pages = kNR == 1 ? kHcOnesPage + 1 : kHcEPage + kHcOTiles * kHcTViews;
// the tiny tile (in cb_hc_r16t's NR-row tiles) of branch b's hidden tile j
constexpr uint32_t hc_r16_tiny(uint32_t b, uint32_t j) { return b * kHcRV * kHcTpv + j; }
static_assert(
    !kHc || (groups == 1 && !fc_in && !rows_mode && Ht == 96 && (batch == 1 || (verify && batch <= 4))),
    "R2 / R7.1(a): batch-1 Flash-Next decode, or a verify of 2 or 4 rows");

template <uint32_t E, bool hc = (E >= kEntries)>
struct EntryGeo {
    static constexpr uint32_t Kt = get_compile_time_arg_val(23 + 5 * E + 0);
    static constexpr uint32_t sb = get_compile_time_arg_val(23 + 5 * E + 1);
    static constexpr uint32_t pages = get_compile_time_arg_val(23 + 5 * E + 2);
    static constexpr uint32_t page_size = get_compile_time_arg_val(23 + 5 * E + 3);
    static constexpr uint32_t block_bytes = get_compile_time_arg_val(23 + 5 * E + 4);
    static constexpr uint32_t cb = cb_w0 + E;
};
template <>
struct EntryGeo<kHcDJ, true> {
    static constexpr uint32_t Kt = get_named_compile_time_arg_val("hc_dj_kt");
    static constexpr uint32_t sb = get_named_compile_time_arg_val("hc_dj_sb");
    static constexpr uint32_t pages = get_named_compile_time_arg_val("hc_dj_pages");
    static constexpr uint32_t page_size = get_named_compile_time_arg_val("hc_dj_page");
    static constexpr uint32_t block_bytes = get_named_compile_time_arg_val("hc_dj_block");
    static constexpr uint32_t cb = cb_hc_dj;
};

template <uint32_t E>
struct Entry : EntryGeo<E> {
    static constexpr uint32_t nkb = EntryGeo<E>::Kt / EntryGeo<E>::sb;
};
static_assert(!kHc || Entry<kHcDJ>::sb == kHcRank, "R2: an up column (K = the rank, 10 tiles) is one block of the DJ entry");

// tt-strata P1 R2 D3 (named arg ple; tt/resident/fn_ple.py ple_step the arithmetic): the PLE of 0-based layer kPleLayer, between the
// write of the previous layer's last y and the layer's mixer GR read, in one more hub round (hc_r0: the PLE's round is 6 kPleLayer, the
// later layers' rounds one later). On streamer i of chip c:
//   P0  K and V columns of e (the token state's second vector, cb_ple_e) through the kQkvz entry's geometry (e padded to Ht tiles):
//       branch b = i / 8's hidden tiles [j0, j0 + nk) of the chip slice (fn_ple.k_split), then on the up streamers (12..31) V's hidden
//       tile i - 12 (v_split) -> cb_ple_kv
//   P1  per element sum_k K^2, sum_k (K w) R16_b (w = bf16((1 + nk)(1 + nq)), cb_ple_w) and V^2, packed bf16 (cb_ple_p), each summed
//       over its 32 elements (. E0) -> pages kk, kr (, vv) of cb_hc_out, which the writer packs as bf16 elements 0..2 of its 16 B segment
//       (tile kPleSeg0 + i % 8, bytes 16 (i / 8)); before them an up streamer's V tile (-> slot tile 20 c + i - 12), after them an ss
//       streamer's rr_b = ss(R16_b) (-> element b of tile kPleRr0 + b)
//   P2  after the round, every streamer: kk_b, kr_b, vv at element b of rows (selection matmuls of tiles 80..87 with kPleC block 0's
//       views), rr_b (tiles 88..91); s = kr rsqrt(kk / H + eps) rsqrt(rr / H + eps) / sqrt(H), s rsqrt(max(|s|, 1e-6)), sg = sigmoid,
//       n = rsqrt(sg^2 vv / H + eps) (scalars); per branch (kPleC block 1 + b: g, taps t0..t3, the conv rows h(t-9), h(t-6), h(t-3) as
//       32 x 32 views): GV = sg V (V: the writer's copy of the round's chip slice in the y view), Nc = bf16(GV n g) (cb_ple_nc page b:
//       streamer 0's writer stores it in the DRAM ring at slot t mod 9 after the next round, when every streamer of the chip has read
//       the slot's old row), C = silu(((t0 h9 + t1 h6) + t2 h3) + t3 Nc), R_b += GV + C (both views).
// The CB indices are the batch > 1 / verify / row-group ones (free in a kHc build).
constexpr bool kPle = get_named_compile_time_arg_val("ple") != 0;
constexpr uint32_t kPleLayer = 1;
constexpr uint32_t kPleC = 7;  // the PLE constants' ring entry: blocks of kPleViews bf16 32 x 32 views, cb_ple_c over the ring
// (R7.1(a): cb_ple_nc on 39 — 36 is verify's cb_shift; 39 is the row groups' only)
constexpr uint32_t cb_ple_c = 32, cb_ple_kv = 33, cb_ple_w = 34, cb_ple_p = 35, cb_ple_nc = 39, cb_ple_e = 37;
// (the PLE round's pages: their own CB, not cb_hc_out, whose 6 pages take the GR rounds' pushes of 1 or 2: a 4- or 5-page push there
// could cross its end (the packer and the writer address a reservation as one block))
constexpr uint32_t cb_ple_out = 38, kPleOutPages = 5;
// (debug, named arg ple_debug: 1 = the PLE's R update computed but not stored, its conv rows not stored)
constexpr bool kPleDebug = get_named_compile_time_arg_val("ple_debug") != 0;
// (R7.1 triage, NR > 1 only; model.py HC_PROBE) named arg hc_probe: 0 only since P1 R7 (b), which computes the 2-row x_in in one
// acquire (streamer_compute.cpp hc_post_rows asserts it). Mode 1, each up streamer's post-op stage j % 6 of branch 0 instead of its
// x_in tile (0 x_in, 1 Rs_0, 2 g_0 R16_0,j, 3 W_0, 4 W_0 after cb_hc_S, 5 G_0), is in tt-strata cfb50b40; mode 2, the L / O / S_i dump
// from L1 that found r71lo's stale unpack geometry, in deb11602.
constexpr uint32_t kHcProbe = get_named_compile_time_arg_val("hc_probe");
// (P1 R7.2, named arg hc_r0: the MTP draft model) the step starts from a residual of its own per branch — the MTP's input fusion —
// instead of x0 on every branch: the token state holds R0 as 4 vectors (branch b at kTokX0 + b Ht tiles, x0's layout); the reader puts
// each branch's chip slice into cb_hc_r0 (kHcRV pages a branch, the y view's layout: kHcSlice tiles, then zeros) and the first write takes
// R_b from there (streamer_compute.cpp hc_write). CB 37: the PLE's e (no PLE in the draft model) / the row groups' (one group)
constexpr bool kHcR0 = kHc && get_named_compile_time_arg_val("hc_r0") != 0;
constexpr uint32_t cb_hc_r0 = 37;
static_assert(!kHcR0 || (!kPle && groups == 1 && kNR > 1), "R7.2: the draft model — no PLE, one group, a verify of 2 rows");
// (P1 R7.2 (1), named arg hc_fuse, with hc_r0: the MTP's input fusion on device, fn_mtp.fusion) the token state holds the main model's
// residual h after its last layer (4 vectors, branch b at kTokX0 + b Ht tiles) and E = fc_embedding(norm_e(e)) of the rows' tokens
// (vector 4: a host table by token id), not R0; R0_b = rs fc_hidden((1 + nh_b) h_b) + E with rs = rsqrt(sum_b |h_b|^2 / 10240 + eps)
// per row. Chip c's K slice in four hub rounds 0..3 before layer 0's (hc_r0 shifted by kHcFuseRounds): round b the partials of
// branch b, a fusion unit (b, j) the [K = 20 tiles] product bf16(h_b) . W_b of hidden tile j (W_b = diag(1 + nh_b) fh^T, chip c's rows;
// the DJ entry's geometry, its own tensor streamed before layer 0's GR), to slot tile j; streamer i's tiles j = i, i + 32 (, i + 64
// < 80) in a runtime word (bytes 0..2, byte 3 the count); round 3 also the ss streamers' ss_b of h_b (slot tile kFuseSs0 + b, element 0
// of each row). The writer copies each round's chip slice P_b into cb_hc_r0's pages b kHcRV (h_b there was copied to cb_hc_r16 first,
// the units' in0); the step's first write sets R_b = rs_u P_b + E (row u). cb_fuse_out: the units' pages, all rounds' without a wrap.
constexpr bool kHcFuse = kHcR0 && get_named_compile_time_arg_val("hc_fuse") != 0;
constexpr uint32_t kHcFuseRounds = kHcFuse ? 4 : 0, kFuseSs0 = 80, cb_fuse_out = 38, kFuseOutPages = 16;
static_assert(!kHcFuse || (kNR == 2 && Ht >= kFuseSs0 + 4 && 4 * 3 + 1 <= kFuseOutPages), "R7.2 (1): 2 rows, the ss tiles after x");
// (P1 R7.2 (1)(B), the main model of the MTP loop) named arg feed_h: one streamer per chip (a writer runtime arg after the HC / PLE /
// fusion ones: the draft model's token state, 0 elsewhere) copies the chip slice of the residual after the last layer — the bf16 state
// views of the final mixer's write, branch b's kHcSlice tiny tiles — into the draft's vectors 0..3 (kHcFuse's h, at kTokX0 + (b Ht +
// kHcSlice c) tiles); named arg ple_ext: the PLE's e row from a DRAM buffer of its own (a reader runtime arg after the PLE ones: the host
// writes it each step, the hubs write the rest of the token state) instead of the token state's second vector
constexpr bool kFeedH = kHc && get_named_compile_time_arg_val("feed_h") != 0;
constexpr bool kPleExt = kPle && get_named_compile_time_arg_val("ple_ext") != 0;
// (R7.1(a): a verify step's conv ring has 16 slots, position mod 16 — rejected rows never overwrite a slot the next step reads;
// fn_hcb.PLE_RING)
constexpr uint32_t kPleSeg0 = 80, kPleRr0 = 88, kPleRing = verify ? 16 : 9;
// kPleC's blocks: 0 the selection views; 1 + b branch b's, per view w of its kHcRV: [g, t0..t3, h(t-9), h(t-6), h(t-3)] (R7.1(a): the
// NR-row view layout, row u = user u: g and the taps replicated over the rows, the conv rows of row u's position)
constexpr uint32_t kPleViews = 8 * kHcRV;
constexpr uint32_t ple_vg(uint32_t w) { return 8 * w; }
constexpr uint32_t ple_vt(uint32_t k, uint32_t w) { return 8 * w + 1 + k; }
constexpr uint32_t ple_vh(uint32_t d, uint32_t w) { return 8 * w + 5 + d; }
// (the tiny tiles of view w that hold hidden tiles: kHcSlice of them over a branch's kHcRV views, the rest a zero tail)
constexpr uint32_t ple_used(uint32_t w) { return kHcSlice - w * kHcTpv < kHcTpv ? kHcSlice - w * kHcTpv : kHcTpv; }
static_assert(!kPle || kHc, "R2 D3: the PLE runs on the hyper-connections' state");
// (cb_ple_c's pages are 64 B, the ring's unit: a view is 32 pages, a block kPleViews x 32)
template <>
struct EntryGeo<kPleC, true> {
    static constexpr uint32_t Kt = kPleViews * 32;
    static constexpr uint32_t sb = kPleViews * 32;
    static constexpr uint32_t pages = kPleViews;
    static constexpr uint32_t page_size = 2048;
    static constexpr uint32_t block_bytes = kPleViews * 2048;
    static constexpr uint32_t cb = cb_ple_c;
};
// the hub round of layer l's first round (the mixer's DJ round), and of the final mixer's (l = layers); R7.2 (1): after the fusion's
constexpr uint32_t hc_r0(uint32_t l) { return kHcFuseRounds + 6 * l + (kPle && l >= kPleLayer ? 1 : 0); }

struct RingCursor {
    uint32_t pos = 0;
    uint32_t units = 0;

    // (P1 R3, slice 2: the same placement for a size known only at run time)
    uint32_t place_bytes(uint32_t block) {
        if (pos + block > ring_bytes) {
            units += (ring_bytes - pos) / kUnit;
            pos = 0;
        }
        const uint32_t at = pos;
        pos += block;
        units += block / kUnit;
        return at;
    }

    // (P1 R3: a block of `block` bytes outside the entries, the MoE expert blocks; the same placement as place<E>)
    template <uint32_t block>
    uint32_t place_raw() {
        if (pos + block > ring_bytes) {
            units += (ring_bytes - pos) / kUnit;
            pos = 0;
        }
        const uint32_t at = pos;
        pos += block;
        units += block / kUnit;
        return at;
    }

    template <uint32_t E>
    uint32_t place() {
        constexpr uint32_t block = Entry<E>::block_bytes;
        if (pos + block > ring_bytes) {
            units += (ring_bytes - pos) / kUnit;
            pos = 0;
        }
        const uint32_t at = pos;
        pos += block;
        units += block / kUnit;
        return at;
    }
};

}  // namespace resident
