// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP3a slab QSA attention: the circular buffers the reader, compute and writer kernels share (tt/slab/qsa.py builds them
// with these indices; tt/tests/test_slab_qsa_program.py checks the two agree). Plain C++.
#pragma once

#include <stdint.h>

namespace slab {
namespace qsa {

constexpr uint32_t cb_ctrl = 0;          // reader -> compute: one page per item, word 0 the key chunk count
constexpr uint32_t cb_q = 1;             // reader -> compute: the item's Q tiles [QH x DHt], head-major
constexpr uint32_t cb_kv_rm = 2;         // reader -> compute: gathered cache rows [V | K], one 1 KB page per key, Skt x 32 per chunk
constexpr uint32_t cb_k = 3;             // compute: the chunk's K tiles [Skt x DHt]
constexpr uint32_t cb_v = 4;             // compute: the chunk's V tiles [Skt x vDHt]
constexpr uint32_t cb_mask = 5;          // writer -> compute: the chunk's Skt mask tiles (0 / -1e9), from cb_cols
constexpr uint32_t cb_scale = 6;         // writer -> compute, persistent: the reduce scaler (1.0)
constexpr uint32_t cb_col_identity = 7;  // writer -> compute, persistent: column 0 = 1.0
constexpr uint32_t cb_recip = 8;         // compute scratch: 1 / row sum
constexpr uint32_t cb_qk = 9;            // compute: the scores [QH x Skt]
constexpr uint32_t cb_max_a = 10, cb_max_b = 11, cb_sum_a = 12, cb_sum_b = 13;   // compute: running max and sum, ping-pong [QH]
constexpr uint32_t cb_out_a = 14, cb_out_b = 15;                                 // compute: running output, ping-pong [QH x vDHt]
constexpr uint32_t cb_corr = 16;         // compute: the correction exp((m_prev - m) * scale) [qsb]
constexpr uint32_t cb_out = 17;          // compute -> writer: the normalized output [QH x vDHt]
constexpr uint32_t cb_scratch = 18;      // reader: the block words, the index rows, the tile rows' largest ids, the chunk's keys
constexpr uint32_t cb_cols = 19;         // reader -> writer: per chunk its key count, a last-chunk flag and its keys' columns (COLS_*)
constexpr uint32_t cb_wscratch = 20;     // writer: a key tile's row words

// a cb_cols page: word 0 the chunk's key count, word 1 1 on the item's last chunk, words COLS_HEAD .. COLS_HEAD + Skt x 32 the columns
// (bit r: row r takes the key)
constexpr uint32_t COLS_HEAD = 16;

}  // namespace qsa
}  // namespace slab
