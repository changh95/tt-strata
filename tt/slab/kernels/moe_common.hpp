// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP1, the slab MoE (docs/tt/prefill-rp1-slab-moe.md; host side tt/slab/moe.py, work lists tt/slab/moe_work.py).
// Shared constants and the BF4 expert maps of tt/slab/bf4_layout.py (checked there against the demo's packer,
// ttnn/ttnn/_experimental/moe_compute_utils.py:589-815). Included by the data-movement and the compute kernels: plain C++ only.
#pragma once

#include <stdint.h>

namespace slab {

constexpr uint32_t kHt = 80;                   // hidden tiles (2560 / 32)
constexpr uint32_t kNt = 20;                   // intermediate tiles (640 / 32)
constexpr uint32_t kRing = 8;                  // DRAM banks = ring roles = shards of the packed experts
constexpr uint32_t kBf4Tile = 576;             // bfloat4_b 32 x 32
constexpr uint32_t kBf16Tile = 2048;
constexpr uint32_t kBlockTiles = 40;           // a packed block: 10 tile rows x 4 tiles, row-major
constexpr uint32_t kBlockBytes = kBlockTiles * kBf4Tile;          // 23,040
constexpr uint32_t kW01BankBytes = 10 * kBlockBytes;              // one expert's w0_w1 run in one bank: 230,400
constexpr uint32_t kW2BankBytes = 5 * kBlockBytes;                // w2: 115,200
constexpr uint32_t kW01StripTiles = 12 * kBlockTiles;             // the strip slot: an even role's 12 blocks (an odd role uses 8)
constexpr uint32_t kW2StripTiles = 5 * kBlockTiles;               // 200
constexpr uint32_t kW2RoleTiles = 10;                             // output tiles per role
constexpr uint32_t kPad = 0xFFFFFFFFu;                            // a padding row's token id
constexpr uint32_t kRowEntryWords = 4;                            // rows table: per gathered row [token, score bf16 bits, 0, 0]
constexpr uint32_t kRowsWords = 32 * kRowEntryWords;              // rows-table page: one gathered row tile, 512 B
constexpr uint32_t kTokWords = 16;                                // token-table words per token: count, then gathered rows
constexpr uint32_t kUnitWords = 6;                                // gate/up and down units: expert, g0, mt, role_lo, role_hi, nvalid
constexpr uint32_t kCombineWords = 3;                             // combine units: row tile, chunk, planes
constexpr uint32_t kXRowBytes = kHt * 32 * 2;                     // one ROW_MAJOR bf16 x row: 5,120
constexpr uint32_t kXQuarterTiles = 20;                           // gate/up gathers and tilizes x a quarter row (640 columns) at a time
constexpr uint32_t kXQuarterBytes = kXQuarterTiles * 32 * 2;      // 1,280 per row
constexpr uint32_t kRoleOutBytes = kW2RoleTiles * 32 * 2;         // a role's 320 output values of one row: 640
// The contribution buffer in (row tile, role) blocks (docs/tt/prefill-rp1-slab-moe.md §16): block (g, role) holds the 32 gathered rows
// of row tile g for the role's 320 output columns, row-major [32, 320] bf16, 20,480 B, one DRAM page: phase B writes a slot with one
// write and phase C reads a row's 640 B from it. Its page is g * 8 + (role + g) mod 8, so a role's blocks sit in all 8 banks.
constexpr uint32_t kContribBlockBytes = 32 * kRoleOutBytes;       // 20,480
inline uint32_t contrib_page(uint32_t g, uint32_t role) { return g * kRing + ((role + g) & (kRing - 1)); }
constexpr uint32_t kCombineTiles = kW2RoleTiles;                  // combine chunk: one role's 320 columns (10 tiles)
constexpr uint32_t kCombineRowBytes = kCombineTiles * 32 * 2;     // 640
constexpr uint32_t kMaxPlanes = 10;                               // top-10: at most 10 local slots per token

// The kernels' probes (named compile-time arg "probe", 0 in normal runs; tt/tools/slab_check.py times them to find a phase's bound):
// kProbeNoMath: the compute does no FPU or SFPU work (no tilize, matmul, silu, products), only the circular-buffer handshakes and
// the packs; kProbeNoReads: the reader issues no DRAM reads of weights or activations (it reserves and pushes the same slots).
// kProbeNoWReads (phases A and B): no weight reads only; kProbeNoXReads: no activation reads only (x in A, the a tiles in B).
constexpr uint32_t kProbeNoMath = 1;
constexpr uint32_t kProbeNoReads = 2;
constexpr uint32_t kProbeNoXReads = 4;
constexpr uint32_t kProbeNoWReads = 8;
// kProbeNoWrites (phases A and B): the writer pops its slots without writing them (timing only).
constexpr uint32_t kProbeNoWrites = 16;

// The column-split expert layout (tt/slab/moe_cs.py; docs/tt/moe-balance-plan.md §3), stored as the demo stores today's (two tensors per
// layer and chip, the demo's shapes, HEIGHT_SHARDED over the 8 banks in ring order): per expert and bank position b one contiguous W01
// piece at w01 + e * 57,600 (10 K rows x [G c0, U c0, ..., G c4, U c4], 100 tiles) and one W2 piece at w2 + e * 28,800 (5 rows, the
// chip's intermediate tiles, x the output tiles 10 b .. 10 b + 9, 50 tiles).
constexpr uint32_t kCsCols = 5;                                   // intermediate tiles per chip
constexpr uint32_t kCsW01RowTiles = 2 * kCsCols;                  // 10
constexpr uint32_t kCsW01PieceTiles = (kHt / kRing) * kCsW01RowTiles;   // 100
constexpr uint32_t kCsW2PieceTiles = kCsCols * kW2RoleTiles;      // 50
constexpr uint32_t kCsW01PieceBytes = kCsW01PieceTiles * kBf4Tile;      // 57,600
constexpr uint32_t kCsW2PieceBytes = kCsW2PieceTiles * kBf4Tile;  // 28,800
constexpr uint32_t kCsW01Tiles = kRing * kCsW01PieceTiles;        // 800: an expert's W01 on one chip, tile (k, j) at 10 k + j

// The i-th role a unit's three kernels run, of its run [lo, hi), and the core's rotation. Role r's weights sit in DRAM bank ring_order[r]
// for every expert, so if every core walked its roles from lo, all cores would read one bank at a time (on real routing every phase A
// unit is the full run [0, 8): all 110 cores on one bank, step after step). With the rotation on (named compile-time arg "role_rot") a
// core starts at lo + rotation mod (hi - lo). slot + slot / 8 rather than the slot: the longest-first assignment puts an expert block's
// role runs ([0, 4), [4, 8), ...) on neighbouring slots, so the slot alone would tie a run's start to the slot's parity
// (tt/tests/test_slab_rp1_fixes.py measures the bank spread on the synthetic and the real routing). The reader, the compute and the
// writer use the same order.
inline uint32_t role_rotation(uint32_t slot) { return slot + (slot >> 3); }
inline uint32_t unit_role(uint32_t lo, uint32_t hi, uint32_t i, uint32_t rot) { return lo + (i + rot) % (hi - lo); }

// gate/up intermediate tiles of a ring role: [3, 2, 3, 2, 3, 2, 3, 2] starting at [0, 3, 5, 8, 10, 13, 15, 18]
inline constexpr uint32_t role_tiles(uint32_t r) { return (r & 1) ? 2 : 3; }
inline constexpr uint32_t role_col0(uint32_t r) { return 5 * (r >> 1) + ((r & 1) ? 3 : 0); }

// a role's gate/up strip: an even role 2m reads shard 2m blocks 0-9 (its pair, then half blocks 0, 1 of its third column) and shard
// 2m+1 blocks 0, 1 (half blocks 2, 3); an odd role 2m+1 reads shard 2m+1 blocks 2-9 (its pair)
inline constexpr uint32_t w01_strip_blocks(uint32_t r) { return (r & 1) ? 8 : 12; }
inline void w01_strip_block(uint32_t r, uint32_t i, uint32_t& shard, uint32_t& block) {
    if (r & 1) {
        shard = r;
        block = 2 + i;
    } else if (i < 10) {
        shard = r;
        block = i;
    } else {
        shard = r + 1;
        block = i - 10;
    }
}

// the intermediate tiles of a role's w2 strip in stored order: the chunks of roles r, r-1, ..., r-7 (mod 8)
inline void w2_rot(uint32_t r, uint32_t* rot) {
    uint32_t q = 0;
    for (uint32_t j = 0; j < kRing; j++) {
        const uint32_t src = (r + kRing - j) & (kRing - 1);
        for (uint32_t t = 0; t < role_tiles(src); t++) {
            rot[q++] = role_col0(src) + t;
        }
    }
}

}  // namespace slab
