// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Attention chunk math shared by the leader and worker compute kernels (32x32 tiles, head h in row h):
//   scores   s[j] = sum_d q[d] k[j Dt + d]^T                  (cb_s, fp32)
//   row max  m = max_j rowmax(s[j])                          (cb_m)
//   probs    p[j] = exp(s[j] - M)  (M: the global row max)    (cb_p)
//   partial  o[d] = sum_j p[j] v[j Dt + d],  l = sum_j rowsum(p[j])   (cb_o: Dt tiles, then l)
// and the q / k preparation (row rmsnorm, weight, rope) and the tail-tile update.
#pragma once

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/tilize.h"
#include "api/compute/eltwise_unary/relu.h"
#include "attn_common.hpp"

namespace resident_attn {

// the SFPU exp over a pass's rows: the top faces, or the whole tile when the rows reach the bottom faces
constexpr auto kExpMode = top_faces ? VectorMode::R : VectorMode::RC;

// pages of a scores block in cb_s / cb_p: chunk_max on a chunk worker; the tail core (its own binary, ATTN_TAIL_CORE)
// scores one tail tile (packed: up to two), so its cb_s holds blocks of that size (model.py: O-2 holds two)
#ifdef ATTN_TAIL_CORE
constexpr uint32_t kSBlk = packed ? 2 : 1;
#else
constexpr uint32_t kSBlk = chunk_max;
#endif

// s[j] for j < n_tiles; with mask, tile mask_tile of cb_mask is added to the last tile (tail columns
// past the position; packed: tile mask_tile + j to every tile, the tail tiles under per-row masks)
FORCE_INLINE void scores(
    uint32_t q_cb, uint32_t k_cb, uint32_t k_base, uint32_t n_tiles, bool mask, uint32_t mask_tile = 0, uint32_t stride = Dt) {
    cb_reserve_back(cb_s, kSBlk);
    reconfig_data_format(k_cb, q_cb);
    pack_reconfig_data_format(cb_s);
    matmul_init(q_cb, k_cb, 1 /* transpose k */);
    for (uint32_t j = 0; j < n_tiles; j++) {
        tile_regs_acquire();
        for (uint32_t d = 0; d < Dt; d++) {
            matmul_tiles(q_cb, k_cb, d, k_base + j * stride + d, 0);
        }
        if (mask && (packed || j + 1 == n_tiles)) {
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_mask);
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_mask, mask_tile + (packed ? j : 0), 0);
            matmul_init(q_cb, k_cb, 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_s, j);
        tile_regs_release();
    }
    cb_push_back(cb_s, kSBlk);
}

// (s_base: the block of cb_s to take — O-2's tail scores user i + 1 while user i's block still waits for M(i))
FORCE_INLINE void row_max(uint32_t n_tiles, uint32_t s_base = 0) {
    cb_wait_front(cb_s, s_base + kSBlk);
    cb_reserve_back(cb_m, 1);
    reconfig_data_format(cb_s, cb_one);
    pack_reconfig_data_format(cb_m);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_one, cb_m);
    tile_regs_acquire();
    for (uint32_t j = 0; j < n_tiles; j++) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_one, s_base + j, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_m);
    tile_regs_release();
    reduce_uninit();
    cb_push_back(cb_m, 1);
}

// p = exp(s - M), o = p v, l = rowsum(p); consumes cb_s and cb_p
FORCE_INLINE void probs_and_partial(uint32_t v_cb, uint32_t v_base, uint32_t n_tiles) {
    cb_wait_front(cb_M, 1);
    cb_reserve_back(cb_p, kSBlk);
    reconfig_data_format(cb_s, cb_M);
    pack_reconfig_data_format(cb_p);
    sub_bcast_cols_init(cb_s, cb_M);
    exp_tile_init();
    for (uint32_t j = 0; j < n_tiles; j++) {
        tile_regs_acquire();
        sub_tiles_bcast_cols(cb_s, cb_M, j, 0, 0);
        exp_tile(0, kExpMode);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_p, j);
        tile_regs_release();
    }
    cb_push_back(cb_p, kSBlk);
    cb_pop_front(cb_s, kSBlk);
    cb_pop_front(cb_M, 1);

    cb_wait_front(cb_p, kSBlk);
    cb_reserve_back(cb_o, kPart);
    reconfig_data_format(v_cb, cb_p);
    pack_reconfig_data_format(cb_o);
    matmul_init(cb_p, v_cb, 0);
    for (uint32_t d = 0; d < Dt; d++) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < n_tiles; j++) {
            matmul_tiles(cb_p, v_cb, j, v_base + j * Dt + d, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_o, d);
        tile_regs_release();
    }
    reconfig_data_format(cb_one, cb_p);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_one, cb_o);
    tile_regs_acquire();
    for (uint32_t j = 0; j < n_tiles; j++) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_one, j, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0, cb_o, Dt);
    tile_regs_release();
    reduce_uninit();
    cb_push_back(cb_o, kPart);
    cb_pop_front(cb_p, kSBlk);
}

// cb_osum = own partial (cb_o; the leader has none) + the first `children` partials of cb_parts, those with their bit
// in `mask` (kSkipZeroParts: the children with KV tiles for the user)
template <bool own>
FORCE_INLINE void sum_partials(uint32_t children, uint32_t mask = ~0u) {
    if constexpr (own) {
        cb_wait_front(cb_o, kPart);
    }
    cb_wait_front(cb_parts, fanin * kPart);
    cb_reserve_back(cb_osum, kPart);
    reconfig_data_format(cb_parts, cb_parts);
    pack_reconfig_data_format(cb_osum);
    for (uint32_t d = 0; d < kPart; d++) {
        tile_regs_acquire();
        copy_init(own ? cb_o : cb_parts);
        copy_tile(own ? cb_o : cb_parts, d, 0);
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_parts);
        for (uint32_t c = own ? 0 : 1; c < children; c++) {
            if ((mask >> c) & 1) {
                add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_parts, c * kPart + d, 0);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_osum);
        tile_regs_release();
    }
    cb_push_back(cb_osum, kPart);
    cb_pop_front(cb_parts, fanin * kPart);
    if constexpr (own) {
        cb_pop_front(cb_o, kPart);
    }
}

// cb_rs = 1 / sqrt(mean over the row of in^2 + eps)
FORCE_INLINE void row_rsqrt(uint32_t in_cb) {
    cb_reserve_back(cb_sq, Dt);
    reconfig_data_format(in_cb, in_cb);
    pack_reconfig_data_format(cb_sq);
    mul_init(in_cb, in_cb, false);
    for (uint32_t d = 0; d < Dt; d++) {
        tile_regs_acquire();
        mul_tiles(in_cb, in_cb, d, d, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
    }
    cb_push_back(cb_sq, Dt);

    cb_wait_front(cb_sq, Dt);
    cb_reserve_back(cb_rs, 1);
    reconfig_data_format(cb_mean, cb_sq);
    pack_reconfig_data_format(cb_rs);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_mean, cb_rs);
    tile_regs_acquire();
    for (uint32_t d = 0; d < Dt; d++) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_mean, d, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rs);
    tile_regs_release();
    reduce_uninit();
    cb_push_back(cb_rs, 1);
    cb_pop_front(cb_sq, Dt);

    cb_wait_front(cb_rs, 1);
    cb_reserve_back(cb_rs, 1);
    reconfig_data_format(cb_rs, cb_rs);
    copy_init(cb_rs);
    tile_regs_acquire();
    copy_tile(cb_rs, 0, 0);
    binop_with_scalar_tile_init();
    add_unary_tile(0, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rs);
    tile_regs_release();
    cb_pop_front(cb_rs, 1);
    cb_push_back(cb_rs, 1);
}

// norm_rope's stages (O-2b: the leader runs a q pass's stages spread over the previous pass's users):
// norm_stage: cb_sq = in * rs * w[w_base ..]; pops in_cb
FORCE_INLINE void norm_stage(uint32_t in_cb, uint32_t w_cb, uint32_t w_base) {
    cb_wait_front(in_cb, Dt);
    row_rsqrt(in_cb);
    cb_wait_front(cb_rs, 1);
    cb_reserve_back(cb_sq, Dt);
    reconfig_data_format(in_cb, cb_rs);
    pack_reconfig_data_format(cb_sq);
    for (uint32_t d = 0; d < Dt; d++) {
        tile_regs_acquire();
        mul_bcast_cols_init(in_cb, cb_rs);
        mul_tiles_bcast_cols(in_cb, cb_rs, d, 0, 0);
        mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(w_cb);
        mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(w_cb, w_base + d, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
    }
    cb_push_back(cb_sq, Dt);
    cb_pop_front(cb_rs, 1);
    cb_pop_front(in_cb, Dt);
}

// rope_stage: rope(cb_sq) into out_a (and out_b) — S0-8 kKRot: into cb_rotx for the rotation stages; pops cb_sq
FORCE_INLINE void rope_stage(uint32_t out_a, uint32_t out_b, uint32_t rope) {
    // rotate_half on the first 64 dims: t0' = t0 cos - t1 sin, t1' = t1 cos + t0 sin
    // (S0-8 kKRot: into cb_rotx, then rotated by HAD into out_a / out_b below)
    const uint32_t rope_a = kKRot ? cb_rotx : out_a, rope_b = kKRot ? cb_rotx : out_b;
    cb_wait_front(cb_sq, Dt);
    cb_reserve_back(rope_a, Dt);
    if (rope_b != rope_a) {
        cb_reserve_back(rope_b, Dt);
    }
    reconfig_data_format(cb_sq, cb_sq);
    pack_reconfig_data_format(rope_a);
    auto pack_both = [&](uint32_t dst) {
        pack_tile(dst, rope_a);
        if (rope_b != rope_a) {
            pack_tile(dst, rope_b);
        }
    };
    tile_regs_acquire();
    copy_init(cb_sq);
    copy_tile(cb_sq, 0, 0);
    copy_tile(cb_sq, 1, 1);
    copy_tile(cb_rope, rope, 2);
    copy_tile(cb_rope, rope + 1, 3);
    copy_tile(cb_rope, rope + 2, 4);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 5);
    mul_binary_tile(1, 4, 6);
    add_binary_tile_init();
    add_binary_tile(5, 6, 5);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 6);
    mul_binary_tile(0, 3, 7);
    add_binary_tile_init();
    add_binary_tile(6, 7, 6);
    tile_regs_commit();
    tile_regs_wait();
    pack_both(5);
    pack_both(6);
    tile_regs_release();
    copy_init(cb_sq);
    for (uint32_t d = rot_tiles; d < Dt; d++) {
        tile_regs_acquire();
        copy_tile(cb_sq, d, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_both(0);
        tile_regs_release();
    }
    cb_push_back(rope_a, Dt);
    if (rope_b != rope_a) {
        cb_push_back(rope_b, Dt);
    }
    cb_pop_front(cb_sq, Dt);
}

// S0-8 kKRot: HAD = (H8 x H32) / 16 (tile index x column in tile): y_i = x_i @ (H32 / 16) (cb_had, one tile), then H8's
// +-1 across the Dt tiles as three butterfly stages (stride s: tile j <- y_j + y_j+s, tile j + s <- y_j - y_j+s),
// ping-ponging cb_rotx -> cb_rot2 -> cb_rotx -> cb_rot2 -> out_a / out_b (8 tile matmuls instead of 64)
// had_mm_stage: b = a @ (H32 / 16) (q / k: cb_rotx -> cb_rot2; S0-9's output: cb_vr1 -> cb_vr2)
FORCE_INLINE void had_mm_stage(uint32_t a = cb_rotx, uint32_t b = cb_rot2) {
    if constexpr (kKRot) {
        cb_wait_front(a, Dt);
        cb_reserve_back(b, Dt);
        reconfig_data_format(cb_had, a);
        pack_reconfig_data_format(b);
        matmul_init(a, cb_had, 0);
        for (uint32_t i = 0; i < Dt; i++) {
            tile_regs_acquire();
            matmul_tiles(a, cb_had, i, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, b);
            tile_regs_release();
        }
        cb_push_back(b, Dt);
        cb_pop_front(a, Dt);
    }
}

// had_bfly_stage: H8's butterflies, b -> a -> b -> out_a (and out_b) (q / k: b = cb_rot2, a = cb_rotx)
FORCE_INLINE void had_bfly_stage(uint32_t out_a, uint32_t out_b, uint32_t b = cb_rot2, uint32_t a = cb_rotx) {
    if constexpr (kKRot) {
        uint32_t src = b, dst = a;
        for (uint32_t s = 1; s < Dt; s <<= 1) {
            const bool last = (s << 1) >= Dt;
            const uint32_t o_a = last ? out_a : dst, o_b = last ? out_b : dst;
            cb_wait_front(src, Dt);
            cb_reserve_back(o_a, Dt);
            if (o_b != o_a) {
                cb_reserve_back(o_b, Dt);
            }
            reconfig_data_format(src, src);
            pack_reconfig_data_format(o_a);
            for (uint32_t pass = 0; pass < 2; pass++) {  // (the sums, then the differences)
                if (pass == 0) {
                    add_init(src, src);
                } else {
                    sub_init(src, src);
                }
                for (uint32_t j = 0; j < Dt; j++) {
                    if (((j & s) != 0) != (pass == 1)) {
                        continue;
                    }
                    const uint32_t lo = pass == 0 ? j : j - s;
                    tile_regs_acquire();
                    if (pass == 0) {
                        add_tiles(src, src, lo, lo + s, 0);
                    } else {
                        sub_tiles(src, src, lo, lo + s, 0);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile<true>(0, o_a, j);
                    if (o_b != o_a) {
                        pack_tile<true>(0, o_b, j);
                    }
                    tile_regs_release();
                }
            }
            cb_push_back(o_a, Dt);
            if (o_b != o_a) {
                cb_push_back(o_b, Dt);
            }
            cb_pop_front(src, Dt);
            const uint32_t t = src;
            src = dst;
            dst = t;
        }
        reconfig_data_format(cb_sq, cb_sq);  // (the unpack formats norm_rope leaves without the rotation)
    }
}

// out = rope(in * rs * w[w_base ..]) into out_a (and out_b if given), rope tables at tile rope of cb_rope (S0-8: then
// rotated by HAD); pops in_cb
FORCE_INLINE void norm_rope(
    uint32_t in_cb, uint32_t w_cb, uint32_t w_base, uint32_t out_a, uint32_t out_b, uint32_t rope = 0) {
    norm_stage(in_cb, w_cb, w_base);
    rope_stage(out_a, out_b, rope);
    had_mm_stage();
    had_bfly_stage(out_a, out_b);
}

// row r of the tail tiles <- the new k / v row (row 0 of cb_knew / cb_vraw), kBatch tiles per DST pass;
// R, 1 - R at tiles sel, sel + 1 of cb_rowsel
constexpr uint32_t kBatch = 4;
static_assert(Dt % kBatch == 0, "tail tiles go in DST batches");

// (the tail's k tiles come in cb_tail8 (bf8), its v tiles in cb_tail8v (V's format: bf8, or bfp4 with S0): each
// unpack is reconfigured to its CB's format, and the pack to cb_tailk / cb_tailv's)
FORCE_INLINE void update_tail(uint32_t sel = 0) {
    cb_wait_front(cb_tail8, Dt);
    cb_wait_front(cb_tail8v, Dt);
    cb_wait_front(cb_knew, Dt);
    cb_wait_front(cb_vraw, Dt);
    cb_reserve_back(cb_tailk, Dt);
    cb_reserve_back(cb_tailv, Dt);
    for (uint32_t i0 = 0; i0 < 2 * Dt; i0 += kBatch) {
        const uint32_t row_cb = i0 < Dt ? cb_knew : cb_vraw;
        const uint32_t src = i0 < Dt ? cb_tail8 : cb_tail8v;
        if (i0 % Dt == 0) {
            pack_reconfig_data_format(i0 < Dt ? cb_tailk : cb_tailv);
        }
        tile_regs_acquire();
        reconfig_data_format(src, cb_rowsel);
        mul_init(src, cb_rowsel, false);
        for (uint32_t i = 0; i < kBatch; i++) {
            mul_tiles(src, cb_rowsel, (i0 + i) % Dt, sel + 1, i);
        }
        reconfig_data_format(cb_rowsel, row_cb);
        mul_bcast_rows_init(cb_rowsel, row_cb);
        for (uint32_t i = 0; i < kBatch; i++) {
            mul_tiles_bcast_rows(cb_rowsel, row_cb, sel, (i0 + i) % Dt, kBatch + i);
        }
        add_binary_tile_init();
        for (uint32_t i = 0; i < kBatch; i++) {
            add_binary_tile(i, kBatch + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < kBatch; i++) {
            pack_tile(i, i0 < Dt ? cb_tailk : cb_tailv);
        }
        tile_regs_release();
    }
    cb_push_back(cb_tailk, Dt);
    cb_push_back(cb_tailv, Dt);
    cb_pop_front(cb_tail8, Dt);
    cb_pop_front(cb_tail8v, Dt);
    cb_pop_front(cb_knew, Dt);
    cb_pop_front(cb_vraw, Dt);
}

// R4.1b (kQsa): n position tiles of the demo's rows, row-major in cb_krm / cb_vrm (Dt pages each, attn_worker_reader.cpp), into
// tiles j * Dt .. of k_cb / v_cb (bf16, exact): a block of `pages` reserved and pushed. K and V alternate per position tile, as the
// reader reads them (tt-metal api/compute/tilize.h: tilize_init :51, tilize_block :163 — out-of-order packs at output_tile_index,
// managing DEST itself — tilize_uninit :235). Every CB here is bf16 (attn_common.hpp kQsa)
FORCE_INLINE void qsa_tilize(uint32_t n, uint32_t k_cb, uint32_t v_cb, uint32_t pages) {
    cb_reserve_back(k_cb, pages);
    cb_reserve_back(v_cb, pages);
    reconfig_data_format_srca(cb_krm);
    pack_reconfig_data_format(k_cb);
    for (uint32_t j = 0; j < n; j++) {
        for (uint32_t kv = 0; kv < 2; kv++) {
            const uint32_t in = kv == 0 ? cb_krm : cb_vrm, out = kv == 0 ? k_cb : v_cb;
            tilize_init(in, Dt, out);
            cb_wait_front(in, Dt);
            tilize_block(in, Dt, out, 0, j * Dt);
            cb_pop_front(in, Dt);
        }
    }
    tilize_uninit(cb_vrm, v_cb);
    cb_push_back(k_cb, pages);
    cb_push_back(v_cb, pages);
}

// R4.3b (kQsa, a chunk worker): n position tiles of whole [V | K] rows, row-major in cb_kvrm (2 Dt pages each), into tiles j 2 Dt ..
// of kv_cb, 2 Dt wide (V tiles, then K tiles); a block of `pages` reserved and pushed
FORCE_INLINE void qsa_tilize_kv(uint32_t n, uint32_t kv_cb, uint32_t pages) {
    cb_reserve_back(kv_cb, pages);
    reconfig_data_format_srca(cb_kvrm);
    pack_reconfig_data_format(kv_cb);
    tilize_init(cb_kvrm, 2 * Dt, kv_cb);
    for (uint32_t j = 0; j < n; j++) {
        cb_wait_front(cb_kvrm, 2 * Dt);
        tilize_block(cb_kvrm, 2 * Dt, kv_cb, 0, j * 2 * Dt);
        cb_pop_front(cb_kvrm, 2 * Dt);
    }
    tilize_uninit(cb_kvrm, kv_cb);
    cb_push_back(kv_cb, pages);
}

// R4.1b-2 (kQsa): kIt tiles of out (and out2) = src x (1 - R) + R x row (row 0 of row_cb, broadcast down the rows): R, 1 - R at
// tiles sel, sel + 1 of cb_rowsel (exact: 0/1 products, as update_tail)
FORCE_INLINE void qsa_place(uint32_t src, uint32_t row_cb, uint32_t sel, uint32_t out, uint32_t out2) {
    cb_reserve_back(out, kIt);
    if (out2 != out) {
        cb_reserve_back(out2, kIt);
    }
    tile_regs_acquire();
    reconfig_data_format(src, cb_rowsel);
    mul_init(src, cb_rowsel, false);
    for (uint32_t i = 0; i < kIt; i++) {
        mul_tiles(src, cb_rowsel, i, sel + 1, i);
    }
    reconfig_data_format(cb_rowsel, row_cb);
    mul_bcast_rows_init(cb_rowsel, row_cb);
    for (uint32_t i = 0; i < kIt; i++) {
        mul_tiles_bcast_rows(cb_rowsel, row_cb, sel, i, kIt + i);
    }
    add_binary_tile_init();
    for (uint32_t i = 0; i < kIt; i++) {
        add_binary_tile(i, kIt + i, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(out);
    for (uint32_t i = 0; i < kIt; i++) {
        pack_tile(i, out);
    }
    if (out2 != out) {
        pack_reconfig_data_format(out2);
        for (uint32_t i = 0; i < kIt; i++) {
            pack_tile(i, out2);
        }
    }
    tile_regs_release();
    cb_push_back(out, kIt);
    if (out2 != out) {
        cb_push_back(out2, kIt);
    }
}

// R4.1b-2 / R4.2a (kQsa): kIt tiles of in_cb, every row on its own: x rsqrt(mean_row x^2 + eps) (w rows replicated, kIt tiles of
// w_cb), then the partial rope with cb_rope pages rope .. rope + 2 (cos, sin, -sin; as rope_stage) into out_cb (kIt tiles; may be
// in_cb). Pops in_cb and w_cb; cb_qx and cb_rs are its scratch, cb_qsc tile 1 the mean's 1 / 128
FORCE_INLINE void qsa_norm_rope4(uint32_t in_cb, uint32_t w_cb, uint32_t rope, uint32_t out_cb) {
    // 1 / rms of each row: x^2 -> cb_qx, the mean (scaler 1 / 128) + eps, rsqrt -> cb_rs
    cb_wait_front(in_cb, kIt);
    cb_reserve_back(cb_qx, kIt);
    reconfig_data_format(in_cb, in_cb);
    pack_reconfig_data_format(cb_qx);
    mul_init(in_cb, in_cb, false);
    for (uint32_t i = 0; i < kIt; i++) {
        tile_regs_acquire();
        mul_tiles(in_cb, in_cb, i, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_qx);
        tile_regs_release();
    }
    cb_push_back(cb_qx, kIt);
    cb_wait_front(cb_qx, kIt);
    cb_reserve_back(cb_rs, 1);
    reconfig_data_format(cb_qsc, cb_qx);
    pack_reconfig_data_format(cb_rs);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_qx, cb_qsc, cb_rs);
    tile_regs_acquire();
    for (uint32_t i = 0; i < kIt; i++) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_qx, cb_qsc, i, 1, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rs);
    tile_regs_release();
    reduce_uninit();
    cb_push_back(cb_rs, 1);
    cb_pop_front(cb_qx, kIt);
    cb_wait_front(cb_rs, 1);
    cb_reserve_back(cb_rs, 1);
    reconfig_data_format(cb_rs, cb_rs);
    copy_init(cb_rs);
    tile_regs_acquire();
    copy_tile(cb_rs, 0, 0);
    binop_with_scalar_tile_init();
    add_unary_tile(0, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rs);
    tile_regs_release();
    cb_pop_front(cb_rs, 1);
    cb_push_back(cb_rs, 1);
    // x rs w -> cb_qx
    cb_wait_front(cb_rs, 1);
    cb_wait_front(w_cb, kIt);
    cb_reserve_back(cb_qx, kIt);
    reconfig_data_format(in_cb, cb_rs);
    pack_reconfig_data_format(cb_qx);
    for (uint32_t i = 0; i < kIt; i++) {
        tile_regs_acquire();
        mul_bcast_cols_init(in_cb, cb_rs);
        mul_tiles_bcast_cols(in_cb, cb_rs, i, 0, 0);
        mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(w_cb);
        mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(w_cb, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_qx);
        tile_regs_release();
    }
    cb_push_back(cb_qx, kIt);
    cb_pop_front(cb_rs, 1);
    cb_pop_front(w_cb, kIt);
    cb_pop_front(in_cb, kIt);
    // the partial rope -> out_cb
    cb_wait_front(cb_qx, kIt);
    cb_reserve_back(out_cb, kIt);
    reconfig_data_format(cb_qx, cb_qx);
    pack_reconfig_data_format(out_cb);
    tile_regs_acquire();
    copy_init(cb_qx);
    copy_tile(cb_qx, 0, 0);
    copy_tile(cb_qx, 1, 1);
    copy_tile(cb_rope, rope, 2);
    copy_tile(cb_rope, rope + 1, 3);
    copy_tile(cb_rope, rope + 2, 4);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 5);
    mul_binary_tile(1, 4, 6);
    add_binary_tile_init();
    add_binary_tile(5, 6, 5);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 6);
    mul_binary_tile(0, 3, 7);
    add_binary_tile_init();
    add_binary_tile(6, 7, 6);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(5, out_cb);
    pack_tile(6, out_cb);
    tile_regs_release();
    copy_init(cb_qx);
    for (uint32_t i = rot_tiles; i < kIt; i++) {
        tile_regs_acquire();
        copy_tile(cb_qx, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_cb);
        tile_regs_release();
    }
    cb_push_back(out_cb, kIt);
    cb_pop_front(cb_qx, kIt);
}

// R4.1b-2 (kQsa): the indexer's upkeep of the layer (attn_common.hpp kIt): the ring row, the compressed key of the open block
// (0.25 x column sums -> x rsqrt(mean x^2 + eps) (1 + w_ik) -> partial rope at the block start), its row in the compressed tile row;
// the updated ring and tile row go to the writer, the tile row also into cb_qx (R4.2a: the tail scores it, then pops it). Inputs: cb_ring,
// cb_comp, cb_ikraw, cb_ikw (kIt each), cb_rope's block-start pages. R7.1(b2): user u's (a verify's row u: its rowsel and rope pages)
FORCE_INLINE void qsa_index_upkeep(uint32_t u) {
    cb_wait_front(cb_ring, kIt);
    cb_wait_front(cb_ikraw, kIt);
    qsa_place(cb_ring, cb_ikraw, kQsaSel + 4 * u, cb_ringout, cb_qx);  // (the ring for the writer, and a copy to pool)
    cb_pop_front(cb_ring, kIt);
    cb_pop_front(cb_ikraw, kIt);
    // pooled = 0.25 x the column sums (row 0; ring rows 4 .. 31 are zero) -> cb_qy
    cb_wait_front(cb_qx, kIt);
    cb_reserve_back(cb_qy, kIt);
    reconfig_data_format(cb_qx, cb_qsc);
    pack_reconfig_data_format(cb_qy);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL>(cb_qx, cb_qsc, cb_qy);
    for (uint32_t i = 0; i < kIt; i++) {
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL>(cb_qx, cb_qsc, i, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_qy);
        tile_regs_release();
    }
    reduce_uninit();
    cb_push_back(cb_qy, kIt);
    cb_pop_front(cb_qx, kIt);
    // norm with (1 + w_ik), rope at the block start (cb_rope's last 3 pages) -> cb_qy
    qsa_norm_rope4(cb_qy, cb_ikw, kRopeTail - 3 * batch + 3 * u, cb_qy);
    // the compressed row into the tile row (row (P / 4) % 32): for the writer, and a copy in cb_qx for the tail's scores
    cb_wait_front(cb_qy, kIt);
    cb_wait_front(cb_comp, kIt);
    qsa_place(cb_comp, cb_qy, kQsaSel + 4 * u + 2, cb_compout, cb_qx);
    cb_pop_front(cb_comp, kIt);
    cb_pop_front(cb_qy, kIt);
}

// R4.2a (kQsa): one tile row's block scores (32 blocks: the kIt tiles of comp_cb at its front) into cb_scores, row 0, bf16:
// ReLU(q' comp^T) per index head (q' = cb_q tiles Dt .., rows 0 .. 3; bf16 as the demo's per-chip scores), the head sum x the
// scale (cb_qsc tile 2)
FORCE_INLINE void qsa_score_row(uint32_t comp_cb) {
    cb_reserve_back(cb_sraw, 1);
    reconfig_data_format(comp_cb, cb_q);
    pack_reconfig_data_format(cb_sraw);
    matmul_init(cb_q, comp_cb, 1 /* transpose */);
    tile_regs_acquire();
    for (uint32_t d = 0; d < kIt; d++) {
        matmul_tiles(cb_q, comp_cb, Dt + d, d, 0);
    }
    relu_tile_init();
    relu_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_sraw);
    tile_regs_release();
    cb_push_back(cb_sraw, 1);
    cb_wait_front(cb_sraw, 1);
    cb_reserve_back(cb_scores, 1);
    reconfig_data_format(cb_sraw, cb_qsc);
    pack_reconfig_data_format(cb_scores);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL>(cb_sraw, cb_qsc, cb_scores);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL>(cb_sraw, cb_qsc, 0, 2, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_scores);
    tile_regs_release();
    reduce_uninit();
    cb_push_back(cb_scores, 1);
    cb_pop_front(cb_sraw, 1);
}

// packed: the n_tail tail tiles (cb_tail8: k of each tile, then v of each) with every row's new k / v row (rows
// 0 .. batch - 1 of cb_knew / cb_vraw) at its position: tail (x) keep + P @ new, per tile the keep mask and the
// placement matrix P at tiles 2 j + 1, 2 j of cb_rowsel (exact: 0/1 products)
// (verify rows: the user's placement / keep tiles from sel0 of cb_rowsel)
FORCE_INLINE void update_tail_rows(uint32_t n_tail, uint32_t sel0 = 0) {
    const uint32_t tp = tail_pages(n_tail);
    cb_wait_front(cb_tail8, tp * Dt);
    cb_wait_front(cb_tail8v, tp * Dt);
    cb_wait_front(cb_knew, Dt);
    cb_wait_front(cb_vraw, Dt);
    cb_reserve_back(cb_tailk, tp * Dt);
    cb_reserve_back(cb_tailv, tp * Dt);
    for (uint32_t kv = 0; kv < 2; kv++) {
        const uint32_t row_cb = kv == 0 ? cb_knew : cb_vraw;
        const uint32_t src = kv == 0 ? cb_tail8 : cb_tail8v;
        pack_reconfig_data_format(kv == 0 ? cb_tailk : cb_tailv);
        for (uint32_t j = 0; j < n_tail; j++) {
            for (uint32_t d0 = 0; d0 < Dt; d0 += kBatch) {
                tile_regs_acquire();
                reconfig_data_format(src, cb_rowsel);
                mul_init(src, cb_rowsel, false);
                for (uint32_t i = 0; i < kBatch; i++) {
                    mul_tiles(src, cb_rowsel, j * Dt + d0 + i, sel0 + 2 * j + 1, i);
                }
                reconfig_data_format(row_cb, cb_rowsel);
                matmul_init(cb_rowsel, row_cb, 0);
                for (uint32_t i = 0; i < kBatch; i++) {
                    matmul_tiles(cb_rowsel, row_cb, sel0 + 2 * j, d0 + i, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < kBatch; i++) {
                    pack_tile(i, kv == 0 ? cb_tailk : cb_tailv);
                }
                tile_regs_release();
            }
        }
    }
    cb_push_back(cb_tailk, tp * Dt);
    cb_push_back(cb_tailv, tp * Dt);
    cb_pop_front(cb_tail8, tp * Dt);
    cb_pop_front(cb_tail8v, tp * Dt);
    cb_pop_front(cb_knew, Dt);
    cb_pop_front(cb_vraw, Dt);
}

// kTailBatched: the user's tail tile (cb_tail8, k then v) with its new row placed from the layer's batched new rows
// (cb_knew / cb_vraw, user u in row u; waited for by the caller, kept for the layer's other users): tail (x) keep +
// P_u @ new, P_u / keep at tiles sel / sel + 1 of cb_rowsel (exact: 0/1 products)
FORCE_INLINE void update_tail_user(uint32_t sel) {
    cb_wait_front(cb_tail8, Dt);
    cb_wait_front(cb_tail8v, Dt);
    cb_reserve_back(cb_tailk, Dt);
    cb_reserve_back(cb_tailv, Dt);
    for (uint32_t kv = 0; kv < 2; kv++) {
        const uint32_t row_cb = kv == 0 ? cb_knew : cb_vraw;
        const uint32_t src = kv == 0 ? cb_tail8 : cb_tail8v;
        pack_reconfig_data_format(kv == 0 ? cb_tailk : cb_tailv);
        for (uint32_t d0 = 0; d0 < Dt; d0 += kBatch) {
            tile_regs_acquire();
            reconfig_data_format(src, cb_rowsel);
            mul_init(src, cb_rowsel, false);
            for (uint32_t i = 0; i < kBatch; i++) {
                mul_tiles(src, cb_rowsel, d0 + i, sel + 1, i);
            }
            reconfig_data_format(row_cb, cb_rowsel);
            matmul_init(cb_rowsel, row_cb, 0);
            for (uint32_t i = 0; i < kBatch; i++) {
                matmul_tiles(cb_rowsel, row_cb, sel, d0 + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < kBatch; i++) {
                pack_tile(i, kv == 0 ? cb_tailk : cb_tailv);
            }
            tile_regs_release();
        }
    }
    cb_push_back(cb_tailk, Dt);
    cb_push_back(cb_tailv, Dt);
    cb_pop_front(cb_tail8, Dt);
    cb_pop_front(cb_tail8v, Dt);
}

// the updated tail tiles (n_tail of them) for the DRAM write-back: k as bf8 into cb_flush, v in V's format (bf8, or
// bfp4 with S0) into cb_flushv; pops them
FORCE_INLINE void pack_tail_bf8(uint32_t n_tail = 1) {
    const uint32_t tp = tail_pages(n_tail);  // (verify rows: a fixed 2 tiles' pages)
    cb_reserve_back(cb_flush, tp * Dt);
    cb_reserve_back(cb_flushv, tp * Dt);
    for (uint32_t kv = 0; kv < 2; kv++) {
        const uint32_t src = kv == 0 ? cb_tailk : cb_tailv, dst = kv == 0 ? cb_flush : cb_flushv;
        reconfig_data_format(src, src);
        pack_reconfig_data_format(dst);
        copy_init(src);
        for (uint32_t i = 0; i < n_tail * Dt; i++) {
            tile_regs_acquire();
            copy_tile(src, i, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, dst);
            tile_regs_release();
        }
    }
    cb_push_back(cb_flush, tp * Dt);
    cb_push_back(cb_flushv, tp * Dt);
    cb_pop_front(cb_tailk, tp * Dt);
    cb_pop_front(cb_tailv, tp * Dt);
}

}  // namespace resident_attn
