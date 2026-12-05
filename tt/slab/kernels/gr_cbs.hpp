// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP2a slab gated residual (docs/tt/prefill-rp2-gr.md §4): the circular buffers and the modes the reader, compute and
// writer kernels share (tt/slab/gr.py builds them with these indices and modes; tt/tests/test_slab_gr.py checks the two agree). Plain
// C++.
#pragma once

#include <stdint.h>

namespace slab {
namespace gr {

// one program per mode (named compile-time arg "mode"); named arg "layout": 0 RP2a-1's units and batches, 1 RP2a-2's (the same fp32
// operations in the same order for every output element; tt/slab/gr.py LAYOUTS)
constexpr uint32_t kNorm = 0;     // unit (branch, row tile): 1 / rms and the residual normalized and scaled into the flat [rows, 2560] row
constexpr uint32_t kMid = 1;      // unit (row tile) / layout 1 (row tile, partial tile): the 4 chips' partials summed; silu -> low
                                  // [rows, 384]; 2 sigmoid -> injection
constexpr uint32_t kGate = 2;     // unit (hidden group, row tile) / layout 1 (hidden tile, row tile): the branch sum of sigmoid(up) * n,
                                  // n made again in fp32 -> the block
constexpr uint32_t kWrite = 3;    // unit (branch, row tile) / layout 2 (row tile, hidden group): residual + injection * block -> the written
                                  // residual [4, rows, 640]

constexpr uint32_t cb_a = 0;      // reader -> compute: the residual (norm, write), the partials (mid), up (gate)
constexpr uint32_t cb_b = 1;      // reader -> compute: the RMS statistics (norm), the residual (gate), the block (write)
constexpr uint32_t cb_c = 2;      // reader -> compute: gamma rows (norm: a branch's 20 tiles; gate: a group's 4 x 5), injection (write)
constexpr uint32_t cb_d = 3;      // reader -> compute (gate): the unit's 4 1 / rms tiles (b, rt)
constexpr uint32_t cb_tmp = 4;    // compute -> compute (norm): 1 / rms of the unit
constexpr uint32_t cb_zero = 5;   // writer: a zero tile (mid: low's tiles 10, 11)
constexpr uint32_t cb_stage = 5;  // layouts 1, 2, a dataflow kernel's scratch (never pushed): norm's writer gathers a 1 / rms tile's
                                  // column 0 into its compact page; gate's reader reads the 4 branches' compact pages before expanding
                                  // them; layout 2's write reader stages the injection tile
constexpr uint32_t cb_acc = 6;    // compute -> compute (gate): the branch sum so far, fp32
constexpr uint32_t cb_out = 16;   // compute -> writer: the BF16 outputs (n / low / block / residual)
constexpr uint32_t cb_out2 = 17;  // compute -> writer: the fp32 outputs (norm 1 / rms, mid injection)

constexpr uint32_t kB = 4;        // branches
constexpr uint32_t kHL = 20;      // a chip's hidden tiles (640 / 32)
constexpr uint32_t kFlat = 80;    // the flat row's tiles (4 x 20)
constexpr uint32_t kPw = 12;      // the partial row's tiles (384 / 32): 10 rank, the injection tile, a zero tile
constexpr uint32_t kRankT = 10;   // the rank tiles (320 / 32)
constexpr uint32_t kInjT = 10;    // the tile holding the 4 injection logits (columns 320..323 of the partial row: its columns 0..3)
constexpr uint32_t kGroups = 4;   // gate (layout 0): the hidden tiles in 4 groups
constexpr uint32_t kGroupT = 5;   //   of 5 tiles
constexpr uint32_t kMidT = 11;    // mid: the partial tiles read per row tile (10 rank, the injection's; tile 11 is never read)
constexpr uint32_t kBatch = 4;    // write (layout 1): residual and block tiles per read barrier, output tiles per write flush
constexpr uint32_t kInvPage = 128;  // layout 1: compact 1 / rms, a branch's 32 rows of one row tile, fp32, row-major
constexpr uint32_t kBf16Tile = 2048, kFp32Tile = 4096;

// the word of an fp32 tile (4 faces of 16 x 16, row-major) that holds row r, column 0: face 0 for rows 0..15, face 2 for 16..31
constexpr uint32_t col0_word(uint32_t r) { return (r / 16) * 512 + (r % 16) * 16; }

}  // namespace gr
}  // namespace slab
