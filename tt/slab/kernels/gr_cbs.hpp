// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP2a slab gated residual (docs/tt/prefill-rp2-gr.md §4): the circular buffers and the modes the reader, compute and
// writer kernels share (tt/slab/gr.py builds them with these indices and modes; tt/tests/test_slab_gr.py checks the two agree). Plain
// C++.
#pragma once

#include <stdint.h>

namespace slab {
namespace gr {

// one program per mode (named compile-time arg "mode")
constexpr uint32_t kNorm = 0;     // unit (branch, row tile): 1 / rms and the residual normalized and scaled into the flat [rows, 2560] row
constexpr uint32_t kMid = 1;      // unit (row tile): the 4 chips' partials summed; silu -> low [rows, 384]; 2 sigmoid -> injection
constexpr uint32_t kGate = 2;     // unit (hidden group, row tile): the branch sum of sigmoid(up) * n, n made again in fp32 -> the block
constexpr uint32_t kWrite = 3;    // unit (branch, row tile): residual + injection * block -> the written residual [4, rows, 640]

constexpr uint32_t cb_a = 0;      // reader -> compute: the residual (norm, write), the partials (mid), up (gate)
constexpr uint32_t cb_b = 1;      // reader -> compute: the RMS statistics (norm), the residual (gate), the block (write)
constexpr uint32_t cb_c = 2;      // reader -> compute: gamma rows (norm: a branch's 20 tiles; gate: a group's 4 x 5), injection (write)
constexpr uint32_t cb_d = 3;      // reader -> compute (gate): the unit's 4 1 / rms tiles (b, rt)
constexpr uint32_t cb_tmp = 4;    // compute -> compute (norm): 1 / rms of the unit
constexpr uint32_t cb_zero = 5;   // writer: a zero tile (mid: low's tiles 10, 11)
constexpr uint32_t cb_acc = 6;    // compute -> compute (gate): the branch sum so far, fp32
constexpr uint32_t cb_out = 16;   // compute -> writer: the BF16 outputs (n / low / block / residual)
constexpr uint32_t cb_out2 = 17;  // compute -> writer: the fp32 outputs (norm 1 / rms, mid injection)

constexpr uint32_t kB = 4;        // branches
constexpr uint32_t kHL = 20;      // a chip's hidden tiles (640 / 32)
constexpr uint32_t kFlat = 80;    // the flat row's tiles (4 x 20)
constexpr uint32_t kPw = 12;      // the partial row's tiles (384 / 32): 10 rank, the injection tile, a zero tile
constexpr uint32_t kRankT = 10;   // the rank tiles (320 / 32)
constexpr uint32_t kInjT = 10;    // the tile holding the 4 injection logits (columns 320..323 of the partial row: its columns 0..3)
constexpr uint32_t kGroups = 4;   // gate: the hidden tiles in 4 groups
constexpr uint32_t kGroupT = 5;   //   of 5 tiles
constexpr uint32_t kBf16Tile = 2048, kFp32Tile = 4096;

}  // namespace gr
}  // namespace slab
