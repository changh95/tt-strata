// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Resident streamer compute (TRISC), see streamer_common.hpp. Per layer:
//   mixer half:
//     h = rmsnorm(x) (x: from the hub)
//     GDN: y = h @ W_qkvzab (this core's columns);  q|k|v columns: y = silu(conv1d_4(y)) over the
//          history streamed in (oldest first), y itself goes out as the newest history entry;
//          z, a, b columns pass through
//     attention: y = h @ W_qkvg, passed through
//     d = o @ W_out (this core's columns, o = the mixer cores' output);  pout = d (+ x on chip 0)
//   mlp half:
//     h = rmsnorm(x);  a = silu(h @ G) * (h @ U)
//     d = act @ D;  pout = d (+ x on chip 0)
// then optionally logits = rmsnorm(x) @ W_head (this core's columns).
//
// Runtime args: 0 ng, 1 nd, 2 pout_off, 3 GDN projection tiles, 4 attention projection tiles, 5 n_conv
// (leading q|k|v columns among this core's GDN projection tiles), 6 lm_head tiles
// tt-strata P1 R3 (named arg moe): the mlp half runs the routed experts on the MoE cores instead (streamer_common.hpp; args 8..10).

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/experimental/custom_mm.h"
#include "api/compute/experimental/pack_block.h"
#include "api/compute/experimental/mul_reduce_scalar.h"
#include "api/compute/experimental/add_rsqrt.h"
#include "api/compute/experimental/rmsnorm.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/bcast.h"
#include "streamer_common.hpp"
#include "active_rows.hpp"
#include "r7_trace.hpp"  // (R7.1 incident 2: the watcher hang probe)

using namespace resident;

namespace {

constexpr uint32_t kDst = 8;  // tiles per DST chunk for the eltwise phases

RingCursor cursor;
uint32_t ring_base;
uint32_t consumed_addr_word;
// row groups: the step's active-group mask (the reader's cb_groups word); an inactive group's math is skipped, its
// CB pages still pushed and popped (the writer sends nothing of it)
// CB pages still pushed and popped (the writer sends nothing of it). The loops run over the list of active groups
// (one copy of each inlined body, not one per group: the streamer core's kernels must fit the kernel config buffer)
uint32_t gmask = 1;
uint32_t n_on = 1;
uint32_t g_on[groups] = {0};
FORCE_INLINE bool group_on(uint32_t g) { return groups == 1 || ((gmask >> g) & 1); }
FORCE_INLINE uint32_t groups_on() { return groups == 1 ? 1 : n_on; }
FORCE_INLINE uint32_t group_at(uint32_t k) { return groups == 1 ? 0 : g_on[k]; }

template <uint32_t E, typename F>
FORCE_INLINE void with_block(F fn) {
    using En = Entry<E>;
    const uint32_t at = cursor.place<E>();
    UNPACK((get_local_cb_interface(En::cb).fifo_rd_ptr = ring_base + (at >> cb_addr_shift)));
    cb_wait_front(En::cb, En::sb);
    fn();
    cb_pop_front(En::cb, En::sb);
    UNPACK((TT_SETDMAREG(0, cursor.units & 0xffff, 0, LO_16(4))));
    UNPACK((TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::UNPACK)));
    UNPACK((TT_STOREREG(4, consumed_addr_word)));
}

// out[n] = in0[1, K] @ W[K, n] for n_tiles columns streamed through ring entry E; columns from
// `split` on go to out_b (gate | up), each output CB takes one block of block_tiles.
template <uint32_t E>
FORCE_INLINE void matmul_groups(
    uint32_t in0_cb, uint32_t out_cb, uint32_t n_tiles, uint32_t block_tiles, uint32_t out_b, uint32_t split);

template <uint32_t E>
__attribute__((noinline)) void matmul_fid(
    uint32_t in0_cb, uint32_t out_cb, uint32_t n_tiles, uint32_t block_tiles, uint32_t out_b, uint32_t split);

template <uint32_t E>
FORCE_INLINE void matmul(
    uint32_t in0_cb, uint32_t out_cb, uint32_t n_tiles, uint32_t block_tiles, uint32_t out_b = 0, uint32_t split = 0) {
    if constexpr (groups > 1) {
        matmul_groups<E>(in0_cb, out_cb, n_tiles, block_tiles, out_b, split);
        return;
    }
    if constexpr (proj_hifi<E>()) {
        matmul_fid<E>(in0_cb, out_cb, n_tiles, block_tiles, out_b, split);
        return;
    }
    using En = Entry<E>;
    const bool two = split > 0;
    cb_wait_front(in0_cb, En::Kt);
    reconfig_full_operand<SrcOrder::Reverse>(in0_cb, En::cb);
    custom_mm_block_init_short<false, CustomMmDestLayout::DefaultSplitAcc>(in0_cb, En::cb, out_cb);
    pack_reconfig_data_format<true>(out_cb);
    pack_block_contiguous_init(out_cb);
    cb_reserve_back(out_cb, block_tiles);
    if (two) {
        cb_reserve_back(out_b, block_tiles);
    }
    for (uint32_t n = 0; n < n_tiles; n++) {
        tile_regs_acquire();
        for (uint32_t kb = 0; kb + 1 < En::nkb; kb++) {
            with_block<E>([&] { custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, false>(in0_cb, En::cb, kb * En::sb, 0, 0, En::sb); });
        }
        with_block<E>([&] { custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, true>(in0_cb, En::cb, (En::nkb - 1) * En::sb, 0, 0, En::sb); });
        tile_regs_commit();
        tile_regs_wait();
        pack_block_contiguous(0, two && n >= split ? out_b : out_cb, 1);
        tile_regs_release();
    }
    cb_push_back(out_cb, block_tiles);
    if (two) {
        cb_push_back(out_b, block_tiles);
    }
    custom_mm_block_uninit<CustomMmDestLayout::DefaultSplitAcc>(out_cb);
}

// (kProjHiFi) the regular matmul at kProjFid on a row-major [kt x ct] weight block of w_cb (tile k ct + c): DST dst0 + c +=
// in0 tile in0_off + k . block tile k ct + c, one tile at a time (matmul.h:166-179's llk calls at the projections' fidelity, as
// rmsnorm_rows_body does for kNormFid). Not inlined: one copy for every caller
constexpr auto kProjFid = static_cast<MathFidelity>(kProjFidelity == 0 ? 2 : kProjFidelity);
__attribute__((noinline)) void mm_tiles_fid(uint32_t in0_cb, uint32_t w_cb, uint32_t in0_off, uint32_t kt, uint32_t ct, uint32_t dst0) {
    for (uint32_t k = 0; k < kt; k++) {
        for (uint32_t c = 0; c < ct; c++) {
            UNPACK((llk_unpack_AB_matmul(in0_cb, w_cb, in0_off + k, k * ct + c)));
            MATH((llk_math_matmul<kProjFid, MM_THROTTLE>(dst0 + c)));
        }
    }
}
// (the init of mm_tiles_fid: matmul_init's llk calls, matmul.h:107-121, without the sentinel's state_configure)
FORCE_INLINE void mm_fid_init(uint32_t in0_cb, uint32_t w_cb) {
    reconfig_full_operand<SrcOrder::Reverse>(in0_cb, w_cb);
    MATH((llk_math_matmul_init<kProjFid, MM_THROTTLE>(in0_cb, w_cb, 0)));
    UNPACK((llk_unpack_AB_matmul_init(in0_cb, w_cb, 0)));
}

// matmul<E> through the regular matmul (kProjHiFi, proj_hifi<E>): per column its nkb blocks of sb K tiles into DST 0 (its output row
// at DST rows 0 / 16, where custom_mm's Default layout has it too), packed into the 1 x 32 output tile by pack_tile (pack_init, as
// matmul_groups packs custom_mm's DST into the batch x 32 tiles)
template <uint32_t E>
__attribute__((noinline)) void matmul_fid(
    uint32_t in0_cb, uint32_t out_cb, uint32_t n_tiles, uint32_t block_tiles, uint32_t out_b, uint32_t split) {
    using En = Entry<E>;
    const bool two = split > 0;
    cb_wait_front(in0_cb, En::Kt);
    mm_fid_init(in0_cb, En::cb);
    pack_reconfig_data_format<true>(out_cb);
    pack_init(out_cb);
    cb_reserve_back(out_cb, block_tiles);
    if (two) {
        cb_reserve_back(out_b, block_tiles);
    }
    for (uint32_t n = 0; n < n_tiles; n++) {
        tile_regs_acquire();
        for (uint32_t kb = 0; kb < En::nkb; kb++) {
            with_block<E>([&] { mm_tiles_fid(in0_cb, En::cb, kb * En::sb, En::sb, 1, 0); });
        }
        tile_regs_commit();
        tile_regs_wait();
        const bool to_b = two && n >= split;
        pack_tile<true>(0, to_b ? out_b : out_cb, to_b ? n - split : n);
        tile_regs_release();
    }
    cb_push_back(out_cb, block_tiles);
    if (two) {
        cb_push_back(out_b, block_tiles);
    }
}

// one weight block (in0 offset off within each group's Kt tiles) into every active group's DST tile g; not inlined:
// one copy serves every entry's matmul (the streamer core's kernels must fit the kernel config buffer)
template <bool last>
__attribute__((noinline)) void mm_groups_step(uint32_t in0_cb, uint32_t w_cb, uint32_t kt, uint32_t off, uint32_t sb) {
    for (uint32_t k = 0; k < groups_on(); k++) {
        const uint32_t g = group_at(k);
        custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, last>(in0_cb, w_cb, g * kt + off, 0, g, sb);
    }
}

// Row groups (active_rows.hpp groups > 1): in0 holds `groups` blocks of En::Kt tiles, group g at g * Kt. Every
// weight block is taken from the ring once and multiplied into each group's own DST tile (dst g; the split
// accumulation partials stay inside that tile's rows), so the weights stream once for all groups. Group g's column
// n goes to tile g * block_tiles + n of its output CB (group-major, as one group would write it).
template <uint32_t E>
FORCE_INLINE void matmul_groups(
    uint32_t in0_cb, uint32_t out_cb, uint32_t n_tiles, uint32_t block_tiles, uint32_t out_b, uint32_t split) {
    using En = Entry<E>;
    static_assert(groups <= 4, "one DST tile per group");
    const bool two = split > 0;
    cb_wait_front(in0_cb, groups * En::Kt);
    reconfig_full_operand<SrcOrder::Reverse>(in0_cb, En::cb);
    custom_mm_block_init_short<false, CustomMmDestLayout::DefaultSplitAcc>(in0_cb, En::cb, out_cb);
    pack_reconfig_data_format<true>(out_cb);
    pack_init(out_cb);
    cb_reserve_back(out_cb, groups * block_tiles);
    if (two) {
        cb_reserve_back(out_b, groups * block_tiles);
    }
    for (uint32_t n = 0; n < n_tiles; n++) {
        tile_regs_acquire();
        for (uint32_t kb = 0; kb + 1 < En::nkb; kb++) {
            with_block<E>([&] { mm_groups_step<false>(in0_cb, En::cb, En::Kt, kb * En::sb, En::sb); });
        }
        with_block<E>([&] { mm_groups_step<true>(in0_cb, En::cb, En::Kt, (En::nkb - 1) * En::sb, En::sb); });
        tile_regs_commit();
        tile_regs_wait();
        const bool to_b = two && n >= split;
        const uint32_t ocb = to_b ? out_b : out_cb, col = to_b ? n - split : n;
        for (uint32_t k = 0; k < groups_on(); k++) {
            const uint32_t g = group_at(k);
            pack_tile<true>(g, ocb, g * block_tiles + col);
        }
        tile_regs_release();
    }
    cb_push_back(out_cb, groups * block_tiles);
    if (two) {
        cb_push_back(out_b, groups * block_tiles);
    }
    custom_mm_block_uninit<CustomMmDestLayout::DefaultSplitAcc>(out_cb);
}

// cb_h = x / rms(x) per user row, batch > 1, on the FPU. Row R of every 32x32 view of x holds elements of
// user R % batch only (a batch x 32 tile's face rows are 16 elements of one user, and 16 / batch face rows
// repeat the users in order), so: D = sum over the views of x x^T (exact bf16 products, fp32 sums) has the
// view rows' sums of squares on its diagonal; masked by the identity, times ones, and folded by F (ones
// where R = R' mod batch) every element of row R holds the sum of squares of user R % batch; then
// h = x * rsqrt(sum / hidden + eps).
// O-1h (named arg norm_fidelity, RESIDENT_NORM_FIDELITY, default HiFi2): the sums of squares (x x^T) and h = x * r at
// that fidelity instead of the kernel's HiFi4 — after every all-reduce each group's norm follows its multicast, and at
// HiFi4 its 2 x 40 tile ops were the hub round's tail (32 rows: step -1.2 ms; acc_agree 8K NLL +0.014%). The
// projections' matmuls keep HiFi4.
constexpr auto kNormFid = static_cast<MathFidelity>(get_named_compile_time_arg_val("norm_fidelity"));
// R3 slice 3 (named arg router_fidelity, RESIDENT_ROUTER_FIDELITY, default HiFi4): the router matmul's fidelity
constexpr auto kRouterFid = static_cast<MathFidelity>(get_named_compile_time_arg_val("router_fidelity"));

// one group's rows (views o .. o + V of x and h): the sums of squares, 1 / rms and h = x * r
__attribute__((noinline)) void rmsnorm_rows_body(uint32_t o) {
    constexpr uint32_t V = Hf * batch;  // 32x32 views of x
    cb_reserve_back(cb_sumsq, 2);
    reconfig_full_operand<SrcOrder::Reverse>(cb_x_full, cb_x_full);
    MATH((llk_math_matmul_init<kNormFid, MM_THROTTLE>(cb_x_full, cb_x_full, 1 /* transpose */)));
    UNPACK((llk_unpack_AB_matmul_init(cb_x_full, cb_x_full, 1)));
    pack_reconfig_data_format(cb_sumsq);
    pack_init(cb_sumsq);
    tile_regs_acquire();
    for (uint32_t v = 0; v < V; v++) {
        UNPACK((llk_unpack_AB_matmul(cb_x_full, cb_x_full, o + v, o + v)));
        MATH((llk_math_matmul<kNormFid, MM_THROTTLE>(0)));
    }
    reconfig_full_operand_srca(cb_eye);
    copy_init(cb_eye);
    copy_tile(cb_eye, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_sumsq);
    tile_regs_release();
    cb_push_back(cb_sumsq, 1);

    cb_wait_front(cb_sumsq, 1);
    reconfig_full_operand<SrcOrder::Reverse>(cb_sumsq, cb_ones_full);
    matmul_init(cb_sumsq, cb_ones_full);
    tile_regs_acquire();
    matmul_tiles(cb_sumsq, cb_ones_full, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_sumsq);
    tile_regs_release();
    cb_push_back(cb_sumsq, 1);
    cb_wait_front(cb_sumsq, 2);
    cb_reserve_back(cb_rinv, 1);
    reconfig_full_operand<SrcOrder::Reverse>(cb_fold, cb_sumsq);
    matmul_init(cb_fold, cb_sumsq);
    pack_reconfig_data_format(cb_rinv);
    tile_regs_acquire();
    matmul_tiles(cb_fold, cb_sumsq, 0, 1, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(
        0,
        __builtin_bit_cast(
            uint32_t,
            __builtin_bit_cast(float, inv_sqrt_hidden_bits) * __builtin_bit_cast(float, inv_sqrt_hidden_bits)));
    add_unary_tile(0, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rinv);
    tile_regs_release();
    cb_push_back(cb_rinv, 1);
    cb_pop_front(cb_sumsq, 2);

    // h = x * r, the same 1 / rms tile for every view
    cb_wait_front(cb_rinv, 1);
    reconfig_full_operand(cb_x_full, cb_rinv);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, kNormFid>(
        cb_x_full, cb_rinv, true)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(cb_x_full, cb_rinv, Transpose::None)));
    pack_reconfig_data_format<true>(cb_h_full);
    pack_init(cb_h_full);
    for (uint32_t v0 = 0; v0 < V; v0 += kDst) {
        const uint32_t n = v0 + kDst <= V ? kDst : V - v0;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; i++) {
            UNPACK((llk_unpack_AB(cb_x_full, cb_rinv, o + v0 + i, 0)));
            MATH((llk_math_eltwise_binary<
                  EltwiseBinaryType::ELWMUL,
                  BroadcastType::NONE,
                  DST_ACCUM_MODE,
                  kNormFid,
                  EltwiseBinaryReuseDestType::NONE>(cb_x_full, cb_rinv, i, true)));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; i++) {
            pack_tile<true>(i, cb_h_full, o + v0 + i);
        }
        tile_regs_release();
    }
    cb_pop_front(cb_rinv, 1);
}

// (chip 0, kHInPlace) group gr's residual columns x[pout_off : pout_off + nd] into cb_xres (reserved by the
// caller), before rmsnorm overwrites the group's x with h
__attribute__((noinline)) void save_residual_group(uint32_t gr, uint32_t nd, uint32_t pout_off) {
    reconfig_full_operand(cb_x, cb_x);
    pack_reconfig_data_format<true>(cb_xres);
    pack_init(cb_xres);
    copy_init(cb_x);
    for (uint32_t t = 0; t < nd; t++) {
        tile_regs_acquire();
        copy_tile(cb_x, gr * Ht + pout_off + t, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_xres, gr * nd_max + t);
        tile_regs_release();
    }
}

// (res: chip 0's residual columns of each group first, kHInPlace) group by group as its x comes in (the writer pushes
// a round's x per group as the hub multicasts it)
FORCE_INLINE void rmsnorm_rows(uint32_t nd, uint32_t pout_off, bool res) {
    constexpr uint32_t V = Hf * batch;  // 32x32 views of x (per group)
    if (res) {
        cb_reserve_back(cb_xres, groups * nd_max);
    }
    cb_reserve_back(cb_h, groups * Ht);
    for (uint32_t k = 0; k < groups_on(); k++) {
        const uint32_t gr = group_at(k);
        cb_wait_front(cb_x, (gr + 1) * Ht);
        if (res) {
            save_residual_group(gr, nd, pout_off);
        }
        rmsnorm_rows_body(gr * V);
    }
    if (res) {
        cb_push_back(cb_xres, groups * nd_max);
    }
    cb_wait_front(cb_x, groups * Ht);     // (inactive groups' pages: pushed at once)
    cb_push_back(cb_h_full, groups * V);  // only wraps the view's write pointer back to the base
    cb_push_back(cb_h, groups * Ht);
    pack_reconfig_data_format<true>(cb_h);
}

// cb_h = x / rms(x), computed on the 32x32 views of x and h (the norm weight is folded into the weights)
// (not inlined, like the residual helpers: several call sites, one copy per TRISC — the streamer core's kernels
// sit at the kernel config buffer's size)
// (res: kHInPlace, chip 0 — the residual columns nd at pout_off of every group are saved first, see rmsnorm_rows)
__attribute__((noinline)) void rmsnorm(uint32_t nd = 0, uint32_t pout_off = 0, bool res = false) {
    static_assert(Hf >= 1 && Hf <= 8 && Hf * 32 == Ht, "hidden must be 1..8 full tiles");
    static_assert(!kHInPlace || batch > 1, "h over x is a rows-mode layout");
    if constexpr (batch > 1) {
        rmsnorm_rows(nd, pout_off, res);
        return;
    }
    cb_wait_front(cb_x, Ht);
    cb_reserve_back(cb_h, Ht);
    reconfig_full_operand(cb_x_full, cb_x_full);
    pack_reconfig_data_format<true>(cb_h_full);
    pack_block_contiguous_init(cb_h_full);
    mul_reduce_scalar_init(cb_x_full, cb_x_full);
    add_rsqrt_tile_init();
    tile_regs_acquire();
    mul_reduce_scalar_tile<PoolType::SUM>(
        cb_x_full, cb_x_full, cb_h_full, Hf, __builtin_bit_cast(float, inv_sqrt_hidden_bits));
    mul_reduce_scalar_uninit();
    add_rsqrt_tile<false, VectorMode::RC_custom, 1>(0, eps_bits);
    rmsnorm_mul_bcast_scalar_reuse_tiles_init<Hf>(cb_x_full);
    rmsnorm_mul_bcast_scalar_reuse_tiles<Hf, true>(cb_x_full, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_block_contiguous(0, cb_h_full, Hf);
    tile_regs_release();
    cb_push_back(cb_h_full, Hf);  // only wraps the view's write pointer back to the base
    cb_push_back(cb_h, Ht);
    pack_reconfig_data_format<true>(cb_h);
}

// cb_aslice[i] = silu(g[i]) * u[i] for the ng gate | up tiles of this core
FORCE_INLINE void silu_mul(uint32_t ng) {
    cb_wait_front(cb_g, groups * kBlk);
    cb_wait_front(cb_u, groups * kBlk);
    cb_reserve_back(cb_aslice, groups * kBlk);
    reconfig_full_operand(cb_g_full, cb_u_full);
    pack_reconfig_data_format<true>(cb_aslice_full);
    pack_init(cb_aslice_full);
    // up to 4 views per DST pass (g in slots 0..3, u in 4..7), one init per op; row group gr at view offset o
    const uint32_t views = views_of(ng);
    for (uint32_t k = 0; k < groups_on(); k++) {
        const uint32_t o = group_at(k) * kBlkViews;
        for (uint32_t v0 = 0; v0 < views; v0 += 4) {
            const uint32_t W = views - v0 < 4 ? views - v0 : 4;
            tile_regs_acquire();
            copy_init(cb_g_full);
            for (uint32_t i = 0; i < W; i++) {
                copy_tile(cb_g_full, o + v0 + i, i);
                copy_tile(cb_u_full, o + v0 + i, 4 + i);
            }
            silu_tile_init();
            for (uint32_t i = 0; i < W; i++) {
                silu_tile(i);
            }
            mul_binary_tile_init();
            for (uint32_t i = 0; i < W; i++) {
                mul_binary_tile(i, 4 + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < W; i++) {
                pack_tile<true>(i, cb_aslice_full, o + v0 + i);
            }
            tile_regs_release();
        }
    }
    cb_push_back(cb_aslice_full, groups * kBlkViews);  // wraps the view's write pointer back to the base
    cb_push_back(cb_aslice, groups * kBlk);
    cb_pop_front(cb_g, groups * kBlk);
    cb_pop_front(cb_u, groups * kBlk);
}

// cb_part (cb_pout, or bfp8 CB 47: O-1c) = cb_dout + x[pout_off : pout_off + nd] (kHInPlace: from cb_xres)
__attribute__((noinline)) void add_residual(uint32_t nd, uint32_t pout_off) {
    constexpr uint32_t xcb = kHInPlace ? cb_xres : cb_x;
    cb_wait_front(cb_dout, groups * nd_max);
    if constexpr (kHInPlace) {
        cb_wait_front(cb_xres, groups * nd_max);
    }
    reconfig_full_operand(cb_dout, xcb);
    add_init(cb_dout, xcb);
    pack_reconfig_data_format(cb_part);  // (the tile dims: batch x 32 already, from cb_dout's pack)
    pack_init(cb_part);
    for (uint32_t gr = 0; gr < groups; gr++) {
        cb_reserve_back(cb_part, nd_max);
        const uint32_t din = gr * nd_max, xin = kHInPlace ? gr * nd_max : gr * Ht + pout_off;
        for (uint32_t t0 = 0; group_on(gr) && t0 < nd; t0 += kDst) {
            const uint32_t n = t0 + kDst <= nd ? kDst : nd - t0;
            tile_regs_acquire();
            for (uint32_t d = 0; d < n; d++) {
                add_tiles(cb_dout, xcb, din + t0 + d, xin + t0 + d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < n; d++) {
                pack_tile(d, cb_part);
            }
            tile_regs_release();
        }
        cb_push_back(cb_part, nd_max);
    }
    cb_pop_front(cb_dout, groups * nd_max);
    if constexpr (kHInPlace) {
        cb_pop_front(cb_xres, groups * nd_max);
    }
}

// q|k|v columns: cb_qkvz_out = silu(w0 * y[t-3] + w1 * y[t-2] + w2 * y[t-1] + w3 * y[t]) over the
// streamed-in history (cb_conv_hist, oldest first) and taps; y[t] goes to cb_hist_out; the first n_conv
// of this core's columns are q|k|v, the rest (z, a, b) are copied through (attention: all of them).
// The conv runs once on the 32x32 views of the column block. Verify of R > 2 rows: the windows of the older taps
// are picked from y and the two history blocks by 0/1 matmuls (see streamer_common.hpp). Rows mode: the shifted
// history (h1, h2, y) goes to cb_hist_out (the history operands are still intact in DST after the conv).
FORCE_INLINE void conv_pass(uint32_t nq, uint32_t n_conv, bool gdn) {
    // row groups: q|k|v|z, its output and the history slots per group (block gr at gr * kBlk tiny tiles / gr *
    // kBlkViews views; history and the shifted history 3 slots per group); the conv taps are the layer's, shared
    // (verify rows: per group its S_j y, H_j,b and history blocks, streamer_common.hpp kVRows; y alone goes out)
    static_assert(groups == 1 || ((!verify_rows || kVRows) && !verify_pair), "verify of row groups: verify rows");
    constexpr uint32_t hist_slots = verify_rows ? 1 : (verify_pair || rows_mode ? 3 : 1);
    cb_wait_front(cb_qkvz, groups * kBlk);
    cb_reserve_back(cb_qkvz_out, groups * kBlk);
    if (gdn) {
        cb_wait_front(cb_conv_w, 4 * kBlk);
        cb_wait_front(cb_conv_hist, groups * kHPG * kBlk);
        cb_reserve_back(cb_hist_out, groups * hist_slots * kBlkViews);
    }
    if (n_conv > 0) {
        reconfig_full_operand(cb_qkvz_full, cb_qkvz_full);
        pack_reconfig_data_format<true>(cb_qkvz_out_full);
        pack_init(cb_qkvz_out_full);
        // view v of the block: taps and history slots j hold their own view v at j * kBlkViews + v; all eight
        // operands of a view go to DST first (slot 0 keeps y for the history), one init per op
        for (uint32_t k = 0; k < groups_on(); k++) {
            const uint32_t gr = group_at(k);
            const uint32_t oq = gr * kBlkViews, oh = gr * kHPG * kBlkViews, oo = gr * hist_slots * kBlkViews;
            for (uint32_t v = 0; v < views_of(n_conv); v++) {
                tile_regs_acquire();
                if constexpr (verify_rows) {
                    // the windows of taps 0..2: S_j y + H_j,0 block 0 + H_j,1 block 1 (exact 0/1 products, fp32)
                    reconfig_full_operand<SrcOrder::Reverse>(cb_shift, cb_qkvz_full);
                    matmul_init(cb_shift, cb_qkvz_full);
                    for (uint32_t j = 0; j < 3; j++) {
                        matmul_tiles(cb_shift, cb_qkvz_full, j, oq + v, 2 + 2 * j);
                    }
                    reconfig_full_operand<SrcOrder::Reverse>(cb_shift, cb_conv_hist_full);
                    matmul_init(cb_shift, cb_conv_hist_full);
                    // (verify rows: every block of the group's rings, H_b,j at 3 + 3 (gr kHistSlots + b) + j; a single
                    // user: the two blocks read, H_j,b at 3 + 2 j + b)
                    for (uint32_t b = 0; b < (kVRows ? kHistSlots : 2); b++) {
                        for (uint32_t j = 0; j < 3; j++) {
                            const uint32_t sel = kVRows ? 3 + 3 * (gr * kHistSlots + b) + j : 3 + 2 * j + b;
                            matmul_tiles(cb_shift, cb_conv_hist_full, sel, oh + b * kBlkViews + v, 2 + 2 * j);
                        }
                    }
                    reconfig_full_operand(cb_qkvz_full, cb_qkvz_full);
                }
                if constexpr (verify_pair) {
                    // newest history slot: its row 0, and row 0 of y as row 1 (exact 0/1 products)
                    reconfig_full_operand<SrcOrder::Reverse>(cb_shift, cb_conv_hist_full);
                    matmul_init(cb_shift, cb_conv_hist_full);
                    matmul_tiles(cb_shift, cb_conv_hist_full, 0, 2 * kBlkViews + v, 6);
                    matmul_tiles(cb_shift, cb_qkvz_full, 1, v, 6);
                    reconfig_full_operand(cb_qkvz_full, cb_qkvz_full);
                }
                copy_init(cb_qkvz_full);
                copy_tile(cb_qkvz_full, oq + v, 0);
                copy_tile(cb_conv_w_full, 3 * kBlkViews + v, 1);
                for (uint32_t j = 0; j < 3; j++) {
                    if (!verify_rows && (!verify_pair || j < 2)) {
                        copy_tile(cb_conv_hist_full, oh + j * kBlkViews + v, 2 + 2 * j);
                    }
                    copy_tile(cb_conv_w_full, j * kBlkViews + v, 3 + 2 * j);
                }
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 1);
                for (uint32_t j = 0; j < 3; j++) {
                    mul_binary_tile(2 + 2 * j, 3 + 2 * j, 3 + 2 * j);
                }
                add_binary_tile_init();
                for (uint32_t j = 0; j < 3; j++) {
                    add_binary_tile(1, 3 + 2 * j, 1);
                }
                silu_tile_init();
                silu_tile(1);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(1, cb_qkvz_out_full, oq + v);
                if constexpr (verify_pair) {
                    pack_tile<true>(6, cb_hist_out, v);
                    pack_tile<true>(0, cb_hist_out, kBlkViews + v);
                } else if constexpr (rows_mode && !verify_rows) {
                    pack_tile<true>(4, cb_hist_out, oo + v);
                    pack_tile<true>(6, cb_hist_out, oo + kBlkViews + v);
                    pack_tile<true>(0, cb_hist_out, oo + 2 * kBlkViews + v);
                } else {
                    pack_tile<true>(0, cb_hist_out, oo + v);
                }
                tile_regs_release();
                if constexpr (verify_pair) {
                    // (y1, -) for the slot after y
                    tile_regs_acquire();
                    reconfig_full_operand<SrcOrder::Reverse>(cb_shift, cb_qkvz_full);
                    matmul_init(cb_shift, cb_qkvz_full);
                    matmul_tiles(cb_shift, cb_qkvz_full, 2, v, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile<true>(0, cb_hist_out, 2 * kBlkViews + v);
                    tile_regs_release();
                    reconfig_full_operand(cb_qkvz_full, cb_qkvz_full);
                }
            }
        }
        cb_push_back(cb_qkvz_out_full, groups * kBlkViews);  // wraps the view's write pointer back to the base
    }
    if (n_conv < nq) {
        reconfig_full_operand(cb_qkvz, cb_qkvz);
        pack_reconfig_data_format<true>(cb_qkvz_out);
        pack_init(cb_qkvz_out);
        copy_init(cb_qkvz);
        for (uint32_t k = 0; k < groups_on(); k++) {
            const uint32_t gr = group_at(k);
            for (uint32_t i = n_conv; i < nq; i++) {
                tile_regs_acquire();
                copy_tile(cb_qkvz, gr * kBlk + i, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(0, cb_qkvz_out, gr * kBlk + i);
                tile_regs_release();
            }
        }
    }
    pack_reconfig_data_format<true>(cb_qkvz_out);
    cb_push_back(cb_qkvz_out, groups * kBlk);
    cb_pop_front(cb_qkvz, groups * kBlk);
    if (gdn) {
        // with no q|k|v columns the writer skips it
        cb_push_back(cb_hist_out, groups * hist_slots * kBlkViews);
        cb_pop_front(cb_conv_w, 4 * kBlk);
        cb_pop_front(cb_conv_hist, groups * kHPG * kBlk);
    }
}

// d = in0 @ W_E over this core's down-type columns; pout = d (+ x on chip 0)
template <uint32_t E>
// (in0_pages: the pages in0 moves per layer, groups x in0_tiles or, for o sharing the activation's memory, more)
FORCE_INLINE void project_to_partial(uint32_t in0_cb, uint32_t in0_pages, uint32_t nd, uint32_t pout_off) {
    if constexpr (chip == 0 && !kHubRes && !kHc) {  // (kHc: no residual fold, the write adds y to R)
        matmul<E>(in0_cb, cb_dout, nd, nd_max);
        cb_pop_front(in0_cb, in0_pages);
        add_residual(nd, pout_off);
    } else {
        matmul<E>(in0_cb, cb_part, nd, nd_max);
        cb_pop_front(in0_cb, in0_pages);
    }
}

}  // namespace
// (tt-strata P1 R2, RESIDENT_SIZE_OS: the model's define with hc: the MoE functions built for size, the streamer kernels' text must
// fit the kernel config buffer, 70688 B on Blackhole)
#ifdef RESIDENT_SIZE_OS
#pragma GCC push_options
#pragma GCC optimize("Os")
#endif
namespace {
// ---- tt-strata P1 R3 (kMoe, streamer_common.hpp): the routed experts on a MoE core

// one expert block from the ring (placed as the reader placed it), through the bf4 entry's CB; then the ring room it took is released
template <typename F>
FORCE_INLINE void with_moe_block(F fn) {
    constexpr uint32_t cbw = Entry<kMoeEntry>::cb;
    const uint32_t at = cursor.place_raw<kMoeBlock>();
    UNPACK((get_local_cb_interface(cbw).fifo_rd_ptr = ring_base + (at >> cb_addr_shift)));
    cb_wait_front(cbw, kMoeBlockTiles);
    fn();
    cb_pop_front(cbw, kMoeBlockTiles);
    UNPACK((TT_SETDMAREG(0, cursor.units & 0xffff, 0, LO_16(4))));
    UNPACK((TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::UNPACK)));
    UNPACK((TT_STOREREG(4, consumed_addr_word)));
}

// (slice 2) one bf8 block of the shared expert (bytes, tiles) from the ring, as with_moe_block
template <uint32_t bytes, typename F>
FORCE_INLINE void with_block8(F fn) {
    constexpr uint32_t cb8 = Entry<kMoeEntry8>::cb;
    const uint32_t at = cursor.place_bytes(bytes);
    UNPACK((get_local_cb_interface(cb8).fifo_rd_ptr = ring_base + (at >> cb_addr_shift)));
    cb_wait_front(cb8, bytes / kMoeTile8);
    fn();
    cb_pop_front(cb8, bytes / kMoeTile8);
    UNPACK((TT_SETDMAREG(0, cursor.units & 0xffff, 0, LO_16(4))));
    UNPACK((TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::UNPACK)));
    UNPACK((TT_STOREREG(4, consumed_addr_word)));
}

// (R7.1(b), a verify of 2 rows) DEST m := the row scale tile, row 0 s0, row 1 s1 (fp32 bits), 0 elsewhere: the 0 / 1 row masks of
// cb_moe_zero (tiles kMoeMaskTile, + 1; the writer's, never pushed: read in place) copied to DEST m, m + 1, times s0, s1 on the SFPU
// (binop_with_scalar.h mul_unary_tile), summed — x 1, x 0 and + 0 are exact, so row u holds s_u exactly. Then a tile's rows are scaled by
// one SFPU multiply (mul_binary_tile a x m: row u = a_u s_u as the one-row path's scalar multiply, eltwise_binary_sfpu.h). (R7.2 speed: the
// scale tile once an expert for its 2 or 3 activation tiles, one multiply each, instead of a copy, two scalings, two masks and a sum
// per tile — the same products; only the sign of a zero in a row that did not pick the expert may differ.) copy_tile
// (tile_move_copy.h), mul / add_binary_tile (eltwise_binary_sfpu.h)
// (R7.2 speed: the MoE core's activation tiles hold their B (1 or 2) rows in DEST rows 0 .. B - 1 of faces 0, 1 — custom_mm's output
// rows, the [2 x 32] masks — so the SFPU passes over 2 of a face's 8 iterations of faces 0, 1 (VectorMode::R: rows 0 .. 3, as the
// post-op's hc_row_*) cover them, 8x fewer than a whole tile, through the functors the tile calls use
// (llk_math_eltwise_unary_sfpu_macros.h:43, llk_math_eltwise_binary_sfpu_macros.h:53; silu.h, binop_with_scalar.h,
// eltwise_binary_sfpu.h): the packed rows (B-row tiles, pack_block_contiguous) the same values. P1 (3): the one-row path too)
constexpr int kMoeRowIt = 2;
FORCE_INLINE void moe_rows_silu(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, kMoeRowIt), d, VectorMode::R));
}
FORCE_INLINE void moe_rows_mul_s(uint32_t d, uint32_t v) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar, (APPROX, MUL_UNARY, kMoeRowIt, DST_ACCUM_MODE), d, VectorMode::R, v));
}
FORCE_INLINE void moe_rows_mul(uint32_t i0, uint32_t i1, uint32_t o) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul, (APPROX, ckernel::BinaryOp::MUL, kMoeRowIt, DST_ACCUM_MODE), i0, i1, o,
        VectorMode::R)));
}
FORCE_INLINE void moe_rows_add(uint32_t i0, uint32_t i1, uint32_t o) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary, (APPROX, ckernel::BinaryOp::ADD, kMoeRowIt, DST_ACCUM_MODE), i0, i1, o,
        VectorMode::R)));
}
FORCE_INLINE void moe_row_weights(uint32_t m, uint32_t s0, uint32_t s1) {
    // (cb_moe_zero's B-row tiles after the matmuls' 32 x 32 srcA: format and geometry, reconfig_data_format.h:270 — the format-only
    // reconfig keeps the previous face geometry, as in the post-op's S_i, r71lo)
    reconfig_full_operand_srca(cb_moe_zero);
    copy_init(cb_moe_zero);
    copy_tile(cb_moe_zero, kMoeMaskTile, m);
    copy_tile(cb_moe_zero, kMoeMaskTile + 1, m + 1);
    binop_with_scalar_tile_init();
    moe_rows_mul_s(m, s0);
    moe_rows_mul_s(m + 1, s1);
    add_binary_tile_init();
    moe_rows_add(m, m + 1, m);
}

// (slice 2, a shared core) this chip's shared column = the core's role: DEST 0, 1 = x [G_i, U_i] over the 4 K quarters ([20 K x 2]
// blocks), a = silu(g) * u * gate (record word 1) on the SFPU, packed (bf16) to cb_moe_aslice: one tile
__attribute__((noinline)) void moe_shared_gu(uint32_t l) {
    constexpr uint32_t cb8 = Entry<kMoeEntry8>::cb;
    constexpr auto L = CustomMmDestLayout::DefaultSplitAcc;
    constexpr uint32_t kQ = kMoeBlockTiles * kMoeTile8;
    constexpr bool hifi = proj_hifi<kMoeEntry8>();  // (the shared expert's bf8 blocks through the regular matmul)
    cb_wait_front(cb_h, Ht);
    cb_reserve_back(cb_moe_aslice, 1);
    if constexpr (hifi) {
        mm_fid_init(cb_h, cb8);
        pack_reconfig_data_format<true>(cb_moe_aslice);
        pack_init(cb_moe_aslice);
    } else {
        reconfig_full_operand<SrcOrder::Reverse>(cb_h, cb8);
        custom_mm_block_init_short<false, L>(cb_h, cb8, cb_moe_aslice, 2);
        pack_reconfig_data_format<true>(cb_moe_aslice);
        pack_block_contiguous_init(cb_moe_aslice);
    }
    tile_regs_acquire();
    if constexpr (hifi) {
        for (uint32_t q = 0; q < 4; q++) {
            with_block8<kQ>([&] { mm_tiles_fid(cb_h, cb8, 20 * q, 20, 2, 0); });
        }
    } else {
        for (uint32_t q = 0; q + 1 < 4; q++) {
            with_block8<kQ>([&] { custom_mm_block<L, false>(cb_h, cb8, 20 * q, 0, 0, 20, 2); });
        }
        with_block8<kQ>([&] { custom_mm_block<L, true>(cb_h, cb8, 60, 0, 0, 20, 2); });
    }
    if constexpr (kMoeRouter) {
        cb_wait_front(cb_moe_rec, l + 1);  // (slice 3: the gate comes with the hub's record, after the column's matmuls)
        cb_wait_front(cb_moe_recw, 1);     // (its phase 2)
    }
    const uint32_t gate = read_tile_value(cb_moe_rec, l, kRecGate);
    silu_tile_init();
    moe_rows_silu(0);
    mul_binary_tile_init();
    moe_rows_mul(0, 1, 0);
    if constexpr (kMoeRows == 1) {
        binop_with_scalar_tile_init();
        moe_rows_mul_s(0, gate);
    } else {
        moe_row_weights(2, gate, read_tile_value(cb_moe_rec, l, kRecGate + 1));  // (R7.1(b): each row its own gate)
        mul_binary_tile_init();
        moe_rows_mul(0, 2, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    if constexpr (hifi) {
        pack_tile(0, cb_moe_aslice);
    } else {
        pack_block_contiguous(0, cb_moe_aslice, 1);
    }
    tile_regs_release();
    if constexpr (!hifi) {
        custom_mm_block_uninit<L>(cb_moe_aslice);
    }
    cb_push_back(cb_moe_aslice, 1);
    if constexpr (kMoeRouter) {
        cb_pop_front(cb_moe_recw, 1);
    }
}

// (slice 3, a router core) its unit's partial logits: h's K tiles k0 .. k0 + kRouterKt (cb_h's 1 x 32 bf16 tiles) . the unit's kRouterKt
// bf16 K tiles (ring 2) at kRouterFid (default HiFi2: the bf16 weights exact, h at 7 bits; fp32 sums in DEST 0). A column's owner then
// adds its three partners' rows (cb_moe_rpart, fp32, unpacked to DEST 1..3) on the SFPU: ((p0 + p1) + p2) + p3 (fn_moe.combine_partials).
// Packed as one fp32 32 x 32 tile (row 0 = the 32 logits)
__attribute__((noinline)) void moe_router(uint32_t k0, bool owner) {
    cb_wait_front(cb_h, Ht);
    cb_wait_front(cb_moe_ring2, kRouterKt);
    reconfig_full_operand<SrcOrder::Reverse>(cb_h, cb_moe_ring2);
    // matmul_init / matmul_tiles (api/compute/matmul.h:107-121, 166-179) at kRouterFid instead of the kernel's MATH_FIDELITY, as
    // rmsnorm_rows_body does for kNormFid (the sentinel's state_configure left out, as there)
    MATH((llk_math_matmul_init<kRouterFid, MM_THROTTLE>(cb_h, cb_moe_ring2, 0)));
    UNPACK((llk_unpack_AB_matmul_init(cb_h, cb_moe_ring2, 0)));
    pack_reconfig_data_format<true>(cb_moe_rout);
    pack_init(cb_moe_rout);
    cb_reserve_back(cb_moe_rout, 1);
    tile_regs_acquire();
    for (uint32_t k = 0; k < kRouterKt; k++) {
        UNPACK((llk_unpack_AB_matmul(cb_h, cb_moe_ring2, k0 + k, k)));
        MATH((llk_math_matmul<kRouterFid, MM_THROTTLE>(0)));
    }
    if (owner) {
        // (the head kernels' fp32 copy + SFPU add, gdn_head_compute.cpp copy_to_dst / gates: reconfig_data_format.h, tile_move_copy.h
        // copy_init / copy_tile, eltwise_binary_sfpu.h:103 add_binary_tile)
        cb_wait_front(cb_moe_rpart, 3);
        reconfig_data_format_srca(cb_moe_rpart);
        copy_init(cb_moe_rpart);
        for (uint32_t i = 0; i < 3; i++) {
            copy_tile(cb_moe_rpart, i, 1 + i);
        }
        add_binary_tile_init();
        for (uint32_t i = 0; i < 3; i++) {
            add_binary_tile(0, 1 + i, 0);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_moe_rout);
    tile_regs_release();
    cb_push_back(cb_moe_rout, 1);
    cb_pop_front(cb_moe_ring2, kRouterKt);
    if (owner) {
        cb_pop_front(cb_moe_rpart, 3);
    }
}

// W0/W1 of the layer's n experts for this role's columns (DEST 0..3 = x [G_c, U_c, G_c+1, U_c+1] from the 8 pair blocks, an even
// role's DEST 4, 5 = x [G_c+2, U_c+2] from the 4 half blocks), then a = silu(g) * u * w_e on the SFPU, packed (bf16) to
// cb_moe_aslice: the role's 3 or 2 activation tiles per expert, in column order
__attribute__((noinline)) void moe_w01(uint32_t l, uint32_t n, bool even) {
    constexpr uint32_t cbw = Entry<kMoeEntry>::cb;
    constexpr auto L = CustomMmDestLayout::DefaultSplitAcc;
    const uint32_t cols = even ? 3 : 2;
    cb_wait_front(cb_h, Ht);
    for (uint32_t k = 0; k < n; k++) {
        cb_reserve_back(cb_moe_aslice, cols);
        reconfig_full_operand<SrcOrder::Reverse>(cb_h, cbw);
        custom_mm_block_init_short<false, L>(cb_h, cbw, cb_moe_aslice, 4);
        pack_reconfig_data_format<true>(cb_moe_aslice);
        pack_block_contiguous_init(cb_moe_aslice);
        tile_regs_acquire();
        if constexpr (kMoeSlice) {  // (the probe, streamer_common.hpp kMoeSlice: 2 pair blocks, an even role's half block)
            with_moe_block([&] { custom_mm_block<L, false>(cb_h, cbw, 0, 0, 0, 10, 4); });
            with_moe_block([&] { custom_mm_block<L, true>(cb_h, cbw, 10, 0, 0, 10, 4); });
            if (even) {
                custom_mm_block_init_short<false, L>(cb_h, cbw, cb_moe_aslice, 2);
                with_moe_block([&] { custom_mm_block<L, true>(cb_h, cbw, 0, 0, 4, 20, 2); });
            }
        } else {
            for (uint32_t kb = 0; kb + 1 < 8; kb++) {
                with_moe_block([&] { custom_mm_block<L, false>(cb_h, cbw, 10 * kb, 0, 0, 10, 4); });
            }
            with_moe_block([&] { custom_mm_block<L, true>(cb_h, cbw, 70, 0, 0, 10, 4); });
            if (even) {
                custom_mm_block_init_short<false, L>(cb_h, cbw, cb_moe_aslice, 2);
                for (uint32_t q = 0; q + 1 < 4; q++) {
                    with_moe_block([&] { custom_mm_block<L, false>(cb_h, cbw, 20 * q, 0, 4, 20, 2); });
                }
                with_moe_block([&] { custom_mm_block<L, true>(cb_h, cbw, 60, 0, 4, 20, 2); });
            }
        }
        silu_tile_init();
        for (uint32_t c = 0; c < cols; c++) {
            moe_rows_silu(2 * c);
        }
        mul_binary_tile_init();
        for (uint32_t c = 0; c < cols; c++) {
            moe_rows_mul(2 * c, 2 * c + 1, 2 * c);
        }
        if constexpr (kMoeRouter) {
            if (k == 0) {
                cb_wait_front(cb_moe_recw, 1);  // (slice 3: the record's weights, its phase 2, after the first expert's matmuls)
            }
        }
        const uint32_t w = read_tile_value(cb_moe_rec, l, rec_w(0) + k);  // the expert's weight (fp32 bits)
        if constexpr (kMoeRows == 1) {
            binop_with_scalar_tile_init();
            for (uint32_t c = 0; c < cols; c++) {
                moe_rows_mul_s(2 * c, w);
            }
        } else {
            // (R7.1(b): each row by its own weight of the expert, 0 where the row did not pick it; DEST 6 the scale tile, 7 its term)
            moe_row_weights(6, w, read_tile_value(cb_moe_rec, l, rec_w(1) + k));
            mul_binary_tile_init();
            for (uint32_t c = 0; c < cols; c++) {
                moe_rows_mul(2 * c, 6, 2 * c);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < cols; c++) {
            pack_block_contiguous(2 * c, cb_moe_aslice, 1);
        }
        tile_regs_release();
        custom_mm_block_uninit<L>(cb_moe_aslice);
        cb_push_back(cb_moe_aslice, cols);
    }
}

// W2: per iteration (4, 4, 2 of the role's output tiles) all n experts accumulate in DEST, in0 = expert k's activation in this role's
// rotated K order (cb_moe_act tiles k kMoeK ..), finalized on the last; packed (bf16) to out_cb, kMoeOut tiles per layer.
// (slice 2: the iteration's shared down block last, in0 = the shared activation at kMoeSharedAct, finalizing instead)
__attribute__((noinline)) void moe_w2(uint32_t n, uint32_t out_cb) {
    constexpr uint32_t cbw = Entry<kMoeEntry>::cb;
    constexpr auto L = CustomMmDestLayout::DefaultSplitAcc;
    // (the shared down block through the regular matmul: the routed blocks finalize their split partials themselves, then the shared
    // block adds into the same DST rows 0 / 16; the pack keeps custom_mm's block-contiguous configuration)
    constexpr bool shared_hifi = kMoeShared && proj_hifi<kMoeEntry8>();
    constexpr bool routed_last = !kMoeShared || shared_hifi;
    cb_wait_front(cb_moe_act, kMoeActPages);
    for (uint32_t it = 0; it < 3; it++) {
        const uint32_t width = it < 2 ? 4 : 2;
        reconfig_full_operand<SrcOrder::Reverse>(cb_moe_act, cbw);
        custom_mm_block_init_short<false, L>(cb_moe_act, cbw, out_cb, width);
        pack_reconfig_data_format<true>(out_cb);
        pack_block_contiguous_init(out_cb);
        cb_reserve_back(out_cb, width);
        tile_regs_acquire();
        for (uint32_t k = 0; k < n; k++) {
            const uint32_t a = k * kMoeK;
            if constexpr (kMoeSlice) {  // (the probe: one block an entry, in the first iteration)
                if (it == 0) {
                    if (k + 1 == n && routed_last) {
                        with_moe_block([&] { custom_mm_block<L, true>(cb_moe_act, cbw, a, 0, 0, 10, 4); });
                    } else {
                        with_moe_block([&] { custom_mm_block<L, false>(cb_moe_act, cbw, a, 0, 0, 10, 4); });
                    }
                }
                continue;
            }
            if (width == 4) {
                with_moe_block([&] { custom_mm_block<L, false>(cb_moe_act, cbw, a, 0, 0, 10, 4); });
                if (k + 1 == n && routed_last) {
                    with_moe_block([&] { custom_mm_block<L, true>(cb_moe_act, cbw, a + 10, 0, 0, 10, 4); });
                } else {
                    with_moe_block([&] { custom_mm_block<L, false>(cb_moe_act, cbw, a + 10, 0, 0, 10, 4); });
                }
            } else if (k + 1 == n && routed_last) {
                with_moe_block([&] { custom_mm_block<L, true>(cb_moe_act, cbw, a, 0, 0, 20, 2); });
            } else {
                with_moe_block([&] { custom_mm_block<L, false>(cb_moe_act, cbw, a, 0, 0, 20, 2); });
            }
        }
        if constexpr (shared_hifi) {
            constexpr uint32_t cb8 = Entry<kMoeEntry8>::cb;
            mm_fid_init(cb_moe_act, cb8);
            if (width == 4) {
                with_block8<20 * kMoeTile8>([&] { mm_tiles_fid(cb_moe_act, cb8, kMoeSharedAct, kMoeSharedCols, 4, 0); });
            } else {
                with_block8<10 * kMoeTile8>([&] { mm_tiles_fid(cb_moe_act, cb8, kMoeSharedAct, kMoeSharedCols, 2, 0); });
            }
        } else if constexpr (kMoeShared) {
            constexpr uint32_t cb8 = Entry<kMoeEntry8>::cb;
            reconfig_full_operand<SrcOrder::Reverse>(cb_moe_act, cb8);
            custom_mm_block_init_short<false, L>(cb_moe_act, cb8, out_cb, width);
            pack_reconfig_data_format<true>(out_cb);
            pack_block_contiguous_init(out_cb);
            if (width == 4) {
                with_block8<20 * kMoeTile8>([&] { custom_mm_block<L, true>(cb_moe_act, cb8, kMoeSharedAct, 0, 0, kMoeSharedCols, 4); });
            } else {
                with_block8<10 * kMoeTile8>([&] { custom_mm_block<L, true>(cb_moe_act, cb8, kMoeSharedAct, 0, 0, kMoeSharedCols, 2); });
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_block_contiguous(0, out_cb, width);
        tile_regs_release();
        custom_mm_block_uninit<L>(out_cb);
        cb_push_back(out_cb, width);
    }
    cb_pop_front(cb_moe_act, kMoeActPages);
}

// chip 0: cb_moe_out = cb_moe_tmp + x[x_off .. x_off + kMoeOut) (as add_residual)
__attribute__((noinline)) void moe_residual(uint32_t x_off) {
    cb_wait_front(cb_moe_tmp, kMoeOut);
    reconfig_full_operand(cb_moe_tmp, cb_x);
    add_init(cb_moe_tmp, cb_x);
    pack_reconfig_data_format(cb_moe_out);
    pack_init(cb_moe_out);
    cb_reserve_back(cb_moe_out, kMoeOut);
    for (uint32_t t0 = 0; t0 < kMoeOut; t0 += kDst) {
        const uint32_t m = t0 + kDst <= kMoeOut ? kDst : kMoeOut - t0;
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; d++) {
            add_tiles(cb_moe_tmp, cb_x, t0 + d, x_off + t0 + d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < m; d++) {
            pack_tile(d, cb_moe_out);
        }
        tile_regs_release();
    }
    cb_push_back(cb_moe_out, kMoeOut);
    cb_pop_front(cb_moe_tmp, kMoeOut);
}

}  // namespace
#ifdef RESIDENT_SIZE_OS
#pragma GCC pop_options
#endif

// (R2 D3, kPle: matmul<kQkvz> not inlined, one copy for the GDN layers' projection and the PLE's K / V columns: code size)
__attribute__((noinline, noclone)) void matmul_qkvz(uint32_t in0_cb, uint32_t out_cb, uint32_t n_tiles, uint32_t block_tiles) {
    matmul<kQkvz>(in0_cb, out_cb, n_tiles, block_tiles);
}

// ---- tt-strata P1 R2 (kHc, streamer_common.hpp): the hyper-connections, layout A ---------------------------------------------------
// (built for size: cold code, a few calls per half-layer; internal linkage: without kHc nothing calls them and the compiler drops them,
// the 27B / R1 / R3 binaries stay as they were)
#pragma GCC push_options
#pragma GCC optimize("Os")
namespace {
// HiFi2 for the weight products (DJ, G: bf8 weights exact, the bf16 operand at 7 bits, fn_hc.act7), HiFi4 for the post-op's (diag(r),
// ss: exact for bf16, fp32 operands as tf32)
constexpr auto kHcLo = MathFidelity::HiFi2;
constexpr auto kHcHi = MathFidelity::HiFi4;
constexpr uint32_t kHcInv2560 =
    __builtin_bit_cast(uint32_t, __builtin_bit_cast(float, inv_sqrt_hidden_bits) * __builtin_bit_cast(float, inv_sqrt_hidden_bits));

// DST dst += sum_k in0 tile in0_off + k . w tile w_off + k (the llk calls of matmul.h:166-179 at fidelity F)
template <MathFidelity F>
__attribute__((noinline)) void hc_mm(uint32_t in0_cb, uint32_t w_cb, uint32_t in0_off, uint32_t w_off, uint32_t kt, uint32_t dst) {
    for (uint32_t k = 0; k < kt; k++) {
        UNPACK((llk_unpack_AB_matmul(in0_cb, w_cb, in0_off + k, w_off + k)));
        MATH((llk_math_matmul<F, MM_THROTTLE>(dst)));
    }
}
template <MathFidelity F>
FORCE_INLINE void hc_mm_init(uint32_t in0_cb, uint32_t w_cb) {
    reconfig_full_operand<SrcOrder::Reverse>(in0_cb, w_cb);
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0_cb, w_cb, 0)));
    UNPACK((llk_unpack_AB_matmul_init(in0_cb, w_cb, 0)));
}
// the state views written by pack, then read by unpack: one token through cb_hc_sync orders them (cb_push_back on the pack thread
// waits for the packer, llk_push_to_brisc)
FORCE_INLINE void hc_sync() {
    cb_reserve_back(cb_hc_sync, 1);
    cb_push_back(cb_hc_sync, 1);
    cb_wait_front(cb_hc_sync, 1);
    cb_pop_front(cb_hc_sync, 1);
}
// (SrcA's format and tile geometry: the HC operands mix 1 x 32 and 32 x 32 tiles; reconfig_data_format.h:270)
FORCE_INLINE void hc_copy_from(uint32_t cb) {
    reconfig_full_operand_srca(cb);
    copy_init(cb);
}

// SFPU passes over the rows a 1 x 32 tile occupies in DEST only (row 0 of faces 0 and 1): VectorMode::R (faces 0, 1) and 2 of a face's 8
// iterations (row 0 spans two of them; tt-metal's own row-vector use, kda/prepare_chunk_recurrence.cpp:606-612), 8x fewer than a whole
// tile. Through the macros the compute API wraps (llk_math_eltwise_unary_sfpu_macros.h:43, llk_math_eltwise_binary_sfpu_macros.h:53),
// with the functors it names (compute_kernel_api.h:159-200, rsqrt.h:45-54, binop_with_scalar.h:36-73, eltwise_binary_sfpu.h:68-125); the
// inits are the API's (sigmoid_tile_init, silu_tile_init, rsqrt_tile_init, binop_with_scalar_tile_init, mul/add_binary_tile_init).
constexpr int kRowIt = 2;
FORCE_INLINE void hc_row_sigmoid(uint32_t d) { sigmoid_tile<VectorMode::R, false, DST_ACCUM_MODE, kRowIt>(d); }
FORCE_INLINE void hc_row_silu(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, kRowIt), d, VectorMode::R));
}
FORCE_INLINE void hc_row_rsqrt(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt, (APPROX, kRowIt, DST_ACCUM_MODE, false), d, VectorMode::R));
}
FORCE_INLINE void hc_row_mul_s(uint32_t d, uint32_t v) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar, (APPROX, MUL_UNARY, kRowIt, DST_ACCUM_MODE), d, VectorMode::R, v));
}
FORCE_INLINE void hc_row_add_s(uint32_t d, uint32_t v) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar, (APPROX, ADD_UNARY, kRowIt, DST_ACCUM_MODE), d, VectorMode::R, v));
}
FORCE_INLINE void hc_row_mul(uint32_t i0, uint32_t i1, uint32_t o) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul, (APPROX, ckernel::BinaryOp::MUL, kRowIt, DST_ACCUM_MODE), i0, i1, o,
        VectorMode::R)));
}
FORCE_INLINE void hc_row_add(uint32_t i0, uint32_t i1, uint32_t o) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary, (APPROX, ckernel::BinaryOp::ADD, kRowIt, DST_ACCUM_MODE), i0, i1, o,
        VectorMode::R)));
}

// (P1 R7: an out-of-line hc_row_mul for the 2-row post-op's branch passes (hc_xin_pass). Inlined there, GCC hoisted one of the functor
// address's lui's away from its addi, which tt-metal's loader rejects — each LO12 pairs with the nearest earlier HI20 of its symbol,
// tt_elffile.cpp:900-955; seen in r2_check timing's 2-row R1 build, trisc1. The same operations.)
__attribute__((noinline)) void hc_row_mul_ool(uint32_t i0, uint32_t i1, uint32_t o) { hc_row_mul(i0, i1, o); }

// the same over faces 0 and 1 whole (rows 0..15: the post-op's 32 x 32 S and O tiles use rows 0..10 of them)
FORCE_INLINE void hc_face_add(uint32_t i0, uint32_t i1, uint32_t o) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary, (APPROX, ckernel::BinaryOp::ADD, 8, DST_ACCUM_MODE), i0, i1, o,
        VectorMode::R)));
}
FORCE_INLINE void hc_face_mul(uint32_t i0, uint32_t i1, uint32_t o) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul, (APPROX, ckernel::BinaryOp::MUL, 8, DST_ACCUM_MODE), i0, i1, o,
        VectorMode::R)));
}

// (the step timeline's HC words, the mixer half's GR read of a shared-expert build: 26 write done, 27 DJ pages done, 28 the DJ round's
// vector in, 29 a known, 30 L done, 31 x_in done; kernel_main sets the layer's row, 0: off. Words 26..31 are the router's otherwise.)
uint32_t hc_ts_row = 0;
FORCE_INLINE void hc_mark(uint32_t w) {
    PACK(({
        R7_TRACE(5, 0, w);
        if (kTs && hc_ts_row) {
            ckernel::tensix_sync();
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hc_ts_row)[26 + w] =
                *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
        }
    }));
}
FORCE_INLINE void hc_mark_in(uint32_t w) {
    UNPACK(({
        if (kTs && hc_ts_row) {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hc_ts_row)[26 + w] =
                *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
        }
    }));
}

// R_b += a_b y (the y view: the writer's copy of y's chip slice, cb_hc_tok); R fp32 and its bf16 copy (the DJ units' in0, ss). first
// (the step start): R_b = y = x0's chip slice (the writer copied x0 into the y view), R not read. (P1 R7 speed) mask: the branches written —
// hc_read writes this streamer's own branch (its DJ units' and ss) before its DJ pages and the other three after them, while the DJ round
// runs (rest: the second part, which neither waits for y nor releases it: the y view stays until the next GR read's copy)
__attribute__((noinline)) void hc_write(const uint32_t* a, bool first, uint32_t mask = 0xF, bool rest = false) {
    if (!rest) {
        cb_wait_front(cb_x, Ht);
        cb_wait_front(cb_hc_tok, 1);
    }
    if constexpr (kNR > 1) {
        // (R7.1(a)) per branch b: Av_b = sum_u a_u,b U_u (DEST 0: row R of the view a_{R % NR, b}; a[4 u + b]), then per view w of its
        // kHcRV: R_b,w += Av_b . Y_w (DEST 1 + w the product, 1 + kHcRV + w R), packed to both state views; first: R_b,w = Y_w.
        // (R7.2 speed: one acquire a branch, Av_b once for its views, the copies and ops grouped by kind — one init each; the same
        // operations on every element in the same order as one view at a time)
        static_assert(kNR <= 8 && 1 + 2 * kHcRV <= 8, "DEST: Av_b's terms, then Av_b, the views' products and R");
        for (uint32_t b = 0; b < 4; b++) {
            if (!((mask >> b) & 1)) {
                continue;
            }
            tile_regs_acquire();
            hc_copy_from(cb_hc_r16);
            if (!first) {
                for (uint32_t u = 0; u < kNR; u++) {
                    copy_tile(cb_hc_r16, kHcUPage + u, u);
                }
                binop_with_scalar_tile_init();
                for (uint32_t u = 0; u < kNR; u++) {
                    mul_unary_tile(u, a[4 * u + b]);
                }
                add_binary_tile_init();
                for (uint32_t u = 1; u < kNR; u++) {
                    add_binary_tile(0, u, 0);
                }
                hc_copy_from(cb_hc_r16);
            }
            for (uint32_t w = 0; w < kHcRV; w++) {
                copy_tile(cb_hc_r16, kHcYView + w, 1 + w);
            }
            if (!first) {
                // (P1 R7 speed: the last view holds the slice's last kHcLastTiles tiny tiles — at NR = 2 / 4 within its faces 0, 1, its
                // faces 2, 3 the zero tail: the ops there on faces 0, 1 only (hc_face_*), the tail packed from the copies, still zero)
                mul_binary_tile_init();
                for (uint32_t w = 0; w < kHcRV; w++) {
                    if (w + 1 < kHcRV || !kHcLastHalf) {
                        mul_binary_tile(1 + w, 0, 1 + w);
                    } else {
                        hc_face_mul(1 + w, 0, 1 + w);
                    }
                }
                hc_copy_from(cb_hc_r32);
                for (uint32_t w = 0; w < kHcRV; w++) {
                    copy_tile(cb_hc_r32, b * kHcRV + w, 1 + kHcRV + w);
                }
                add_binary_tile_init();
                for (uint32_t w = 0; w < kHcRV; w++) {
                    if (w + 1 < kHcRV || !kHcLastHalf) {
                        add_binary_tile(1 + kHcRV + w, 1 + w, 1 + w);
                    } else {
                        hc_face_add(1 + kHcRV + w, 1 + w, 1 + w);
                    }
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_hc_r32);
            pack_init(cb_hc_r32);
            for (uint32_t w = 0; w < kHcRV; w++) {
                pack_tile<true>(1 + w, cb_hc_r32, b * kHcRV + w);
            }
            pack_reconfig_data_format(cb_hc_r16);
            pack_init(cb_hc_r16);
            for (uint32_t w = 0; w < kHcRV; w++) {
                pack_tile<true>(1 + w, cb_hc_r16, b * kHcRV + w);
            }
            tile_regs_release();
        }
        if (!rest) {
            cb_pop_front(cb_hc_tok, 1);
            cb_pop_front(cb_x, Ht);
        }
        hc_sync();
        if (!rest) {
            hc_mark(0);
        }
        return;
    }
    // (one acquire for the branches of mask: y in DEST 4..7, R_b in 0..3; their sums in 4..7)
    tile_regs_acquire();
    hc_copy_from(cb_hc_r16);
    for (uint32_t b = 0; b < 4; b++) {
        if ((mask >> b) & 1) {
            copy_tile(cb_hc_r16, kHcYView, 4 + b);
        }
    }
    if (!first) {
        binop_with_scalar_tile_init();
        for (uint32_t b = 0; b < 4; b++) {
            if ((mask >> b) & 1) {
                mul_unary_tile(4 + b, a[b]);
            }
        }
        hc_copy_from(cb_hc_r32);
        for (uint32_t b = 0; b < 4; b++) {
            if ((mask >> b) & 1) {
                copy_tile(cb_hc_r32, b, b);
            }
        }
        add_binary_tile_init();
        for (uint32_t b = 0; b < 4; b++) {
            if ((mask >> b) & 1) {
                add_binary_tile(b, 4 + b, 4 + b);
            }
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_hc_r32);
    pack_init(cb_hc_r32);
    for (uint32_t b = 0; b < 4; b++) {
        if ((mask >> b) & 1) {
            pack_tile<true>(4 + b, cb_hc_r32, b);
        }
    }
    pack_reconfig_data_format(cb_hc_r16);
    pack_init(cb_hc_r16);
    for (uint32_t b = 0; b < 4; b++) {
        if ((mask >> b) & 1) {
            pack_tile<true>(4 + b, cb_hc_r16, b);
        }
    }
    tile_regs_release();
    if (!rest) {
        cb_pop_front(cb_hc_tok, 1);
        cb_pop_front(cb_x, Ht);
    }
    hc_sync();
    if (!rest) {
        hc_mark(0);
    }
}

// (R7.2, kHcR0: the draft model) the step's first write: R_b = branch b of its starting residual (cb_hc_r0's pages b kHcRV ..), packed
// to both state views — as hc_write(first) with the y view, per branch; its own function, hc_write untouched (r72v3-s5: a branch inside
// hc_write moved a hoisted lui of an SFPU function's address after its addi in the block order, which tt-metal's loader rejects,
// tt_elffile.cpp:955)
__attribute__((noinline)) void hc_start_r0() {
    cb_wait_front(cb_x, Ht);
    cb_wait_front(cb_hc_tok, 1);
    cb_wait_front(cb_hc_r0, 4 * kHcRV);
    for (uint32_t b = 0; b < 4; b++) {
        tile_regs_acquire();
        hc_copy_from(cb_hc_r0);
        for (uint32_t w = 0; w < kHcRV; w++) {
            copy_tile(cb_hc_r0, b * kHcRV + w, w);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_hc_r32);
        pack_init(cb_hc_r32);
        for (uint32_t w = 0; w < kHcRV; w++) {
            pack_tile<true>(w, cb_hc_r32, b * kHcRV + w);
        }
        pack_reconfig_data_format(cb_hc_r16);
        pack_init(cb_hc_r16);
        for (uint32_t w = 0; w < kHcRV; w++) {
            pack_tile<true>(w, cb_hc_r16, b * kHcRV + w);
        }
        tile_regs_release();
    }
    cb_pop_front(cb_hc_r0, 4 * kHcRV);
    cb_pop_front(cb_hc_tok, 1);
    cb_pop_front(cb_x, Ht);
    hc_sync();
    hc_mark(0);
}

// an ss streamer (branch b): ss_b = sum of bf16(R_b)^2 (squares on the SFPU into an fp32 32 x 32 page, its column sums = ones . squares
// as a bf16 1 x 32 tile (cb_hc_cs), their sum = sums . E0: element 0), one bf16 page into cb_hc_out (the writer moves it to element b of
// slot tile kHcSs0 + b). fn_hc.ss_device mirrors it.
__attribute__((noinline)) void hc_ss(uint32_t b, uint32_t out_cb = cb_hc_out) {
    if constexpr (kNR > 1) {
        // (R7.1(a)) the branch's kHcRV views squared (cb_hc_d pages), the selector's products summed over them (row u: user u's column
        // sums), packed bf16 (cb_hc_cs), then . E0 (column 0 of row u: ss_u,b)
        cb_reserve_back(cb_hc_d, kHcRV);
        tile_regs_acquire();  // (R7.2 speed: the views in one acquire)
        hc_copy_from(cb_hc_r16);
        for (uint32_t w = 0; w < kHcRV; w++) {
            copy_tile(cb_hc_r16, b * kHcRV + w, w);
        }
        mul_binary_tile_init();
        for (uint32_t w = 0; w < kHcRV; w++) {
            mul_binary_tile(w, w, w);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_hc_d);
        pack_init(cb_hc_d);
        for (uint32_t w = 0; w < kHcRV; w++) {
            pack_tile<true>(w, cb_hc_d, w);
        }
        tile_regs_release();
        cb_push_back(cb_hc_d, kHcRV);
        cb_wait_front(cb_hc_d, kHcRV);
        cb_reserve_back(cb_hc_cs, 1);
        hc_mm_init<kHcHi>(cb_hc_r16t, cb_hc_d);
        tile_regs_acquire();
        for (uint32_t w = 0; w < kHcRV; w++) {
            hc_mm<kHcHi>(cb_hc_r16t, cb_hc_d, kHcOnesTiny, w, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_hc_cs);
        pack_init(cb_hc_cs);
        pack_tile(0, cb_hc_cs);
        tile_regs_release();
        cb_push_back(cb_hc_cs, 1);
        cb_pop_front(cb_hc_d, kHcRV);
        cb_wait_front(cb_hc_cs, 1);
        hc_mm_init<kHcHi>(cb_hc_cs, cb_hc_r16);
        tile_regs_acquire();
        hc_mm<kHcHi>(cb_hc_cs, cb_hc_r16, 0, kHcE0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(out_cb);
        pack_init(out_cb);
        pack_tile(0, out_cb);
        tile_regs_release();
        cb_pop_front(cb_hc_cs, 1);
        return;
    }
    {
        cb_reserve_back(cb_hc_d, 1);
        tile_regs_acquire();
        hc_copy_from(cb_hc_r16);
        copy_tile(cb_hc_r16, b, 0);
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_hc_d);
        pack_init(cb_hc_d);
        pack_tile(0, cb_hc_d);
        tile_regs_release();
        cb_push_back(cb_hc_d, 1);
        cb_wait_front(cb_hc_d, 1);
        cb_reserve_back(cb_hc_cs, 1);
        hc_mm_init<kHcHi>(cb_hc_r16t, cb_hc_d);
        tile_regs_acquire();
        hc_mm<kHcHi>(cb_hc_r16t, cb_hc_d, kHcOnesTiny, 0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_hc_cs);
        pack_init(cb_hc_cs);
        pack_tile(0, cb_hc_cs);
        tile_regs_release();
        cb_push_back(cb_hc_cs, 1);
        cb_pop_front(cb_hc_d, 1);
        cb_wait_front(cb_hc_cs, 1);
        hc_mm_init<kHcHi>(cb_hc_cs, cb_hc_r16);
        tile_regs_acquire();
        hc_mm<kHcHi>(cb_hc_cs, cb_hc_r16, 0, kHcE0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(out_cb);
        pack_init(out_cb);
        pack_tile(0, out_cb);
        tile_regs_release();
        cb_pop_front(cb_hc_cs, 1);
    }
}

// the DJ round's pages: this streamer's units (their slot tiles in the bytes of units_word): bf16(R_b) . the unit's dj columns (one page
// each, bf16), then an ss streamer's ss page (ss_b1 = b + 1)
__attribute__((noinline)) void hc_dj(uint32_t units_word, uint32_t n_units, uint32_t ss_b1) {
    constexpr uint32_t sb = Entry<kHcDJ>::sb;
    const uint32_t pages = n_units + (ss_b1 ? 1 : 0);
    cb_reserve_back(cb_hc_out, pages > 0 ? pages : 1);
    if (n_units > 0) {
        hc_mm_init<kHcLo>(cb_hc_r16t, Entry<kHcDJ>::cb);
        pack_reconfig_data_format(cb_hc_out);
        pack_init(cb_hc_out);
        for (uint32_t i = 0; i < n_units; i++) {
            const uint32_t b = hc_unit_branch((units_word >> (8 * i)) & 0xff);
            tile_regs_acquire();
            for (uint32_t kb = 0; kb < Entry<kHcDJ>::nkb; kb++) {
                with_block<kHcDJ>([&] { hc_mm<kHcLo>(cb_hc_r16t, Entry<kHcDJ>::cb, hc_r16_tiny(b, 0) + kb * sb, 0, sb, 0); });
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_hc_out);
            tile_regs_release();
        }
    }
    if (ss_b1) {
        hc_ss(ss_b1 - 1);
    }
    hc_mark(1);
    cb_push_back(cb_hc_out, pages > 0 ? pages : 1);
}

// R7.1(a) (fn_hcb.post_rows; NR > 1 rows, one O tile: NR <= 2). r_u,b from the ss tiles' rows; S_i = E_i . bcast_row(rv_i) (rv_i: row 0
// = r of each T view row's user and branch, written by the pack thread; cb_hc_m its pages, Ea / Eb unused at NR > 1), O = sum_i S_i . T_i
// (HiFi4), a_u,b = 2 sigmoid(J) from O row NR 10 + u; an up streamer: G_b = sigmoid(L chunks . up) (in0: L's NR-row chunks kHcIn0 in
// the up weights' K order), x_in = sum_b (G_b g_b) (R16_b,j Rs_b) (Rs_b = sum_u r_u,b U_u: row u r_u,b)
constexpr uint32_t hc_in0_chunk(uint32_t i) {
    const uint32_t fl = i / 5, k = i % 5, row = kNR * 2 * k;
    return (row / 32) * kHcTpv + (2 * ((row % 32) / 16) + fl) * kHcPerFace + (row % 16) / (2 * kNR);
}
// (an element's index in an fp32 32 x 32 tile: faces of 16 x 16)
constexpr uint32_t hc_fidx(uint32_t row, uint32_t col) { return ((row / 16) * 2 + col / 16) * 256 + (row % 16) * 16 + col % 16; }
// (hc_post_rows' x_in, branches b0, b0 + 1 in DEST 4 .. 7: Rs_b (row R: r_{R mod NR, b}) at 4 + 2 k, R16_b,j at 5 + 2 k, their product
// into G_b g_b at b0 + k. P1 R7 lever 3: Rs_b's rows 0 .. 3 written by the pack thread as fp32 words into cb_hc_s, which is copied to
// DEST in fp32 (UnpackToDestFp32, model.py; cb_hc_s is otherwise only packed and read by read_tile_value): the bits of r, as the
// scaled U_u rows summed before (r 1.0 + r' 0 = r, r > 0), from 2 copies instead of 4 copies, 4 scalar muls and 2 adds a pass. Out of line, P1 R7 (b): inlined in hc_post_rows' loop of two passes, GCC put the lui of add_binary_tile_init's
// address for the sum after the loop above the loop, before the loop's own lui of it; tt-metal's loader pairs each LO12 with the nearest
// earlier HI20 of its symbol (tt_elffile.cpp:900-955) and rejected the first (r2_check timing's 2-row R1 build, trisc1, d11-hc-r2))
__attribute__((noinline)) void hc_xin_pass(uint32_t b0, uint32_t j, const uint32_t* r) {
    cb_reserve_back(cb_hc_s, 2);
    PACK(({
        const auto& f = get_local_cb_interface(cb_hc_s);
        for (uint32_t k = 0; k < 2; k++) {
            uint32_t at = f.fifo_wr_ptr + k * f.fifo_page_size;
            at = at >= f.fifo_limit ? at - f.fifo_size : at;
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at << 4);
            for (uint32_t R = 0; R < 4; R++) {
                const uint32_t v = r[4 * (R % kNR) + b0 + k];
                for (uint32_t c = 0; c < 32; c++) {
                    p[hc_fidx(R, c)] = v;
                }
            }
        }
    }));
    cb_push_back(cb_hc_s, 2);
    cb_wait_front(cb_hc_s, 2);
    hc_copy_from(cb_hc_s);
    for (uint32_t k = 0; k < 2; k++) {
        copy_tile(cb_hc_s, k, 4 + 2 * k);
    }
    hc_copy_from(cb_hc_r16t);
    for (uint32_t k = 0; k < 2; k++) {
        copy_tile(cb_hc_r16t, hc_r16_tiny(b0 + k, j), 5 + 2 * k);
    }
    mul_binary_tile_init();
    for (uint32_t k = 0; k < 2; k++) {
        hc_row_mul_ool(5 + 2 * k, 4 + 2 * k, 5 + 2 * k);
        hc_row_mul_ool(b0 + k, 5 + 2 * k, b0 + k);
    }
    cb_pop_front(cb_hc_s, 2);
}
__attribute__((noinline)) void hc_post_rows(bool up, uint32_t j, uint32_t* a, uint32_t* r) {
    static_assert(kHcOTiles == 1, "R7.1(a): NR <= 2 (one O tile)");
    cb_wait_front(cb_x, Ht);
    hc_mark_in(2);
    cb_reserve_back(cb_hc_s, 1);
    tile_regs_acquire();
    hc_copy_from(cb_x);
    for (uint32_t b = 0; b < 4; b++) {
        copy_tile(cb_x, kHcSs0 + b, b);
    }
    add_binary_tile_init();
    for (uint32_t b = 1; b < 4; b++) {
        hc_row_add(0, b, 0);
    }
    binop_with_scalar_tile_init();
    hc_row_mul_s(0, kHcInv2560);
    hc_row_add_s(0, eps_bits);
    rsqrt_tile_init();
    hc_row_rsqrt(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_hc_s);
    pack_init(cb_hc_s);
    pack_tile(0, cb_hc_s);
    tile_regs_release();
    cb_push_back(cb_hc_s, 1);
    cb_wait_front(cb_hc_s, 1);
    for (uint32_t u = 0; u < kNR; u++) {
        for (uint32_t b = 0; b < 4; b++) {
            r[4 * u + b] = read_tile_value(cb_hc_s, 0, hc_fidx(u, b));
        }
    }
    cb_pop_front(cb_hc_s, 1);
    // S_i = E_i . bcast_row(rv_i), two views a pass (cb_hc_m holds two pages). P1 R7 speed: rv_i written by the pack thread. The SFPU
    // path it replaces (the Ind_{h,u} tiny tiles — 2 u + h: ones at row 0's columns R of half h with R mod NR = u, streamer_reader.cpp —
    // scaled by r_u,b and summed, packed in fp32) left at row 0, column R of view i's page exactly r[4 (R mod NR) + b], b = (2 i + R / 16)
    // / kHcHalves, and 0 past the half blocks: one indicator per column, and 1.0 x r, r + 0 are exact (r > 0). Only that row is read:
    // mul_tiles_bcast_rows re-reads B's first row of faces 0, 1 (llk_unpack_AB.h:103-110). So the pack thread writes those 32 fp32 words
    // a page into the reserved pages, and the unpacker sees the bits the packer wrote. (The pages are free: in the pack thread the previous
    // pass's bcast product was waited for, tile_regs_wait, so the unpacker had read them.)
    constexpr uint32_t kSPass = 2;
    static_assert(kHcTViews % kSPass == 0, "a pass's views");
    cb_reserve_back(cb_hc_S, kHcTViews);
    for (uint32_t i0 = 0; i0 < kHcTViews; i0 += kSPass) {
        cb_reserve_back(cb_hc_m, kSPass);
        PACK(({
            const auto& f = get_local_cb_interface(cb_hc_m);
            for (uint32_t k = 0; k < kSPass; k++) {
                uint32_t at = f.fifo_wr_ptr + k * f.fifo_page_size;
                at = at >= f.fifo_limit ? at - f.fifo_size : at;
                volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at << 4);
                for (uint32_t R = 0; R < 32; R++) {
                    const uint32_t blk = 2 * (i0 + k) + R / 16;
                    p[(R / 16) * 256 + R % 16] = blk < 4 * kHcHalves ? r[4 * (R % kNR) + blk / kHcHalves] : 0u;
                }
            }
        }));
        cb_push_back(cb_hc_m, kSPass);
        cb_wait_front(cb_hc_m, kSPass);
        // (the formats and the tile geometry: srcA's last operand may be a tile of other geometry — the format-only reconfig_data_format
        // once left the NR-row tiles' face geometry, and E_i's faces 2, 3 were unpacked from 128 B in: S_i rows 16 .. wrong, so O's D_8,
        // D_9 and J (r71lo). reconfig_full_operand: reconfig_data_format.h:240)
        reconfig_full_operand(cb_hc_r16, cb_hc_m);
        mul_bcast_rows_init(cb_hc_r16, cb_hc_m);
        tile_regs_acquire();
        for (uint32_t k = 0; k < kSPass; k++) {
            mul_tiles_bcast_rows(cb_hc_r16, cb_hc_m, kHcEPage + i0 + k, k, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_hc_S);
        pack_init(cb_hc_S);
        for (uint32_t k = 0; k < kSPass; k++) {
            pack_tile<true>(k, cb_hc_S, i0 + k);
        }
        tile_regs_release();
        cb_pop_front(cb_hc_m, kSPass);
    }
    cb_push_back(cb_hc_S, kHcTViews);
    cb_wait_front(cb_hc_S, kHcTViews);
    // O (DEST 0), sigmoid(O) (DEST 1): a from row NR 10 + u, L = O sigmoid(O) over the whole tile
    cb_reserve_back(cb_hc_s, 1);
    if (up) {
        cb_reserve_back(cb_hc_Lf, 1);
    }
    hc_mm_init<kHcHi>(cb_hc_S, cb_x_full);
    tile_regs_acquire();
    for (uint32_t i = 0; i < kHcTViews; i++) {
        hc_mm<kHcHi>(cb_hc_S, cb_x_full, i, i, 1, 0);
    }
    copy_dest_values_init();
    copy_dest_values<DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b>(0, 1);
    sigmoid_tile_init();
    sigmoid_tile(1);
    if (up) {
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_hc_s);
    pack_init(cb_hc_s);
    pack_tile(1, cb_hc_s);
    if (up) {
        pack_reconfig_data_format(cb_hc_Lf);
        pack_init(cb_hc_Lf);
        pack_tile(0, cb_hc_Lf);
    }
    tile_regs_release();
    cb_push_back(cb_hc_s, 1);
    if (up) {
        cb_push_back(cb_hc_Lf, 1);
    }
    cb_pop_front(cb_hc_S, kHcTViews);
    cb_wait_front(cb_hc_s, 1);
    for (uint32_t u = 0; u < kNR; u++) {
        for (uint32_t b = 0; b < 4; b++) {
            a[4 * u + b] = read_tile_value(cb_hc_s, 0, hc_fidx(10 * kNR + u, b)) + (1u << 23);
        }
    }
    cb_pop_front(cb_hc_s, 1);
    hc_mark(3);
    cb_reserve_back(cb_hc_out, 1);
    if (up) {
        hc_mark(4);
        // x_in = sum_b (G_b g_b) (R16_b,j Rs_b) in one acquire, as at NR = 1 (hc_post) and in fn_hcb.post_rows: G_b = sigmoid(L chunks .
        // up) in DEST b, times g_b; then two branches a pass in DEST 4 .. 7 (branch k at 4 + 2 k): Rs_b = sum_u r_u,b U_u (32 x 32, row
        // R: r_{R mod NR, b}, as hc_write builds Av_b), R16_b,j next to it, their product into G_b g_b. P1 R7 (b): W_b no longer goes
        // through cb_hc_S, whose fp32 pages copy_tile read back as TF32 (no UnpackToDestFp32 there): the products stay fp32 up to x_in's
        // bf16 pack. The ops on the rows only (hc_row_*: rows 0..3 of faces 0, 1; the consumers read NR rows of tiny tiles)
        static_assert(kNR <= 2, "DEST: G_b in 0..3, two branches' Rs_b terms and R16_b,j in 4..7");
        static_assert(kHcProbe == 0, "hc_probe: the 2-row post-op's stage taps (mode 1) are in tt-strata cfb50b40, before P1 R7 (b)");
        cb_wait_front(cb_hc_g, 4);
        cb_wait_front(cb_hc_Lf, 1);
        hc_mm_init<kHcLo>(cb_hc_L, Entry<kHcDJ>::cb);
        tile_regs_acquire();
        for (uint32_t b = 0; b < 4; b++) {
            with_block<kHcDJ>([&] {
                // (runs of consecutive in0 chunks in one call — 4, 1, 4, 1 at NR = 2: the same llk calls in the same order)
                for (uint32_t i = 0; i < 2 * 5;) {
                    uint32_t n = 1;
                    while (i + n < 2 * 5 && hc_in0_chunk(i + n) == hc_in0_chunk(i) + n) {
                        n++;
                    }
                    hc_mm<kHcLo>(cb_hc_L, Entry<kHcDJ>::cb, hc_in0_chunk(i), i, n, b);
                    i += n;
                }
            });
        }
        sigmoid_tile_init();
        for (uint32_t b = 0; b < 4; b++) {
            hc_row_sigmoid(b);
        }
        hc_copy_from(cb_hc_g);
        for (uint32_t b = 0; b < 4; b++) {
            copy_tile(cb_hc_g, b, 4 + b);
        }
        mul_binary_tile_init();
        for (uint32_t b = 0; b < 4; b++) {
            hc_row_mul(b, 4 + b, b);
        }
        hc_xin_pass(0, j, r);
        hc_xin_pass(2, j, r);
        add_binary_tile_init();
        for (uint32_t b = 1; b < 4; b++) {
            hc_row_add(0, b, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_hc_out);
        pack_init(cb_hc_out);
        pack_tile(0, cb_hc_out);
        tile_regs_release();
        cb_pop_front(cb_hc_Lf, 1);
        cb_pop_front(cb_hc_g, 4);
        hc_mark(5);
    }
    cb_push_back(cb_hc_out, 1);
    cb_pop_front(cb_x, Ht);
}

// after the DJ round (cb_x: P as rows of its 32 x 32 tiles 0, 1 (cb_x_full), ss_b at element b of tile kHcSs0 + b): r_b, a = 2 sigmoid(J);
// an up streamer (hidden tile j): L = bf16(silu(D)), G_b = sigmoid(L . up column 4 j + b), x_in tile = bf16(sum_b (G_b g_b,j) (R_b,j r_b))
// -> one page of cb_hc_out (the others: a token page). SFPU ops on 1 x 32 data run on its DEST rows only (hc_row_*), on S / O on faces
// 0, 1 (VectorMode::R).
__attribute__((noinline)) void hc_post(bool up, uint32_t j, uint32_t* a, uint32_t* r) {
    if constexpr (kNR > 1) {
        hc_post_rows(up, j, a, r);
        return;
    }
    cb_wait_front(cb_x, Ht);
    hc_mark_in(2);
    // r: the 4 ss tiles summed into row 0 of DEST 0 (ss_b at column b)
    cb_reserve_back(cb_hc_s, 1);
    tile_regs_acquire();
    hc_copy_from(cb_x);
    for (uint32_t b = 0; b < 4; b++) {
        copy_tile(cb_x, kHcSs0 + b, b);
    }
    add_binary_tile_init();
    for (uint32_t b = 1; b < 4; b++) {
        hc_row_add(0, b, 0);
    }
    binop_with_scalar_tile_init();
    hc_row_mul_s(0, kHcInv2560);
    hc_row_add_s(0, eps_bits);
    rsqrt_tile_init();
    hc_row_rsqrt(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_hc_s);
    pack_init(cb_hc_s);
    pack_tile(0, cb_hc_s);
    tile_regs_release();
    cb_push_back(cb_hc_s, 1);
    cb_wait_front(cb_hc_s, 1);
    for (uint32_t b = 0; b < 4; b++) {
        r[b] = read_tile_value(cb_hc_s, 0, b);
    }
    cb_pop_front(cb_hc_s, 1);
    // S0 = r_0 Ea + r_1 Eb, S1 = r_2 Ea + r_3 Eb (cb_hc_m pages 0, 1: Ea, Eb; their ones in faces 0, 1)
    cb_reserve_back(cb_hc_S, 2);
    tile_regs_acquire();
    hc_copy_from(cb_hc_m);
    for (uint32_t b = 0; b < 4; b++) {
        copy_tile(cb_hc_m, b & 1, b);
    }
    binop_with_scalar_tile_init();
    for (uint32_t b = 0; b < 4; b++) {
        mul_unary_tile(b, r[b], VectorMode::R);
    }
    add_binary_tile_init();
    hc_face_add(0, 1, 0);
    hc_face_add(2, 3, 2);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_hc_S);
    pack_init(cb_hc_S);
    pack_tile(0, cb_hc_S);
    pack_tile(2, cb_hc_S);
    tile_regs_release();
    cb_push_back(cb_hc_S, 2);
    cb_wait_front(cb_hc_S, 2);
    // O = S0 . T0 + S1 . T1 (DEST 0), sigmoid(O) (DEST 1): a = 2 sigmoid(J) (row 10; the doubling on the exponent), L = O sigmoid(O)
    cb_reserve_back(cb_hc_s, 1);
    if (up) {
        cb_reserve_back(cb_hc_Lf, 1);
    }
    hc_mm_init<kHcHi>(cb_hc_S, cb_x_full);
    tile_regs_acquire();
    hc_mm<kHcHi>(cb_hc_S, cb_x_full, 0, 0, 1, 0);
    hc_mm<kHcHi>(cb_hc_S, cb_x_full, 1, 1, 1, 0);
    copy_dest_values_init();
    copy_dest_values<DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b>(0, 1);
    sigmoid_tile_init();
    sigmoid_tile<VectorMode::R, false, DST_ACCUM_MODE, 8>(1);
    if (up) {
        mul_binary_tile_init();
        hc_face_mul(0, 1, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_hc_s);
    pack_init(cb_hc_s);
    pack_tile(1, cb_hc_s);
    if (up) {
        pack_reconfig_data_format(cb_hc_Lf);
        pack_init(cb_hc_Lf);
        pack_tile(0, cb_hc_Lf);
    }
    tile_regs_release();
    cb_push_back(cb_hc_s, 1);
    if (up) {
        cb_push_back(cb_hc_Lf, 1);
    }
    cb_pop_front(cb_hc_S, 2);
    cb_wait_front(cb_hc_s, 1);
    for (uint32_t b = 0; b < 4; b++) {
        a[b] = read_tile_value(cb_hc_s, 0, 10 * 16 + b) + (1u << 23);  // (fp32 face 0 row 10, column b; x 2)
    }
    cb_pop_front(cb_hc_s, 1);
    hc_mark(3);
    cb_reserve_back(cb_hc_out, 1);
    if (up) {
        hc_mark(4);
        // G_b = sigmoid(L . up column 4 j + b) in DST b (in0: L's 1 x 32 chunks 0..4, 8..12 = rows 0..9; one block per column)
        cb_wait_front(cb_hc_Lf, 1);
        cb_wait_front(cb_hc_g, 4);
        hc_mm_init<kHcLo>(cb_hc_L, Entry<kHcDJ>::cb);
        tile_regs_acquire();
        for (uint32_t b = 0; b < 4; b++) {
            // (an up column is one block of the DJ entry's geometry: K = 10 tiles = sb, streamer_reader.cpp hc_stream)
            with_block<kHcDJ>([&] {
                hc_mm<kHcLo>(cb_hc_L, Entry<kHcDJ>::cb, 0, 0, 5, b);
                hc_mm<kHcLo>(cb_hc_L, Entry<kHcDJ>::cb, 8, 5, 5, b);
            });
        }
        sigmoid_tile_init();
        for (uint32_t b = 0; b < 4; b++) {
            hc_row_sigmoid(b);
        }
        // x_in = sum_b (G_b g_b) (bf16(R_b,j) r_b) (fn_hc.post_device), the copies grouped by source (one init each)
        hc_copy_from(cb_hc_g);
        for (uint32_t b = 0; b < 4; b++) {
            copy_tile(cb_hc_g, b, 4 + b);
        }
        mul_binary_tile_init();
        for (uint32_t b = 0; b < 4; b++) {
            hc_row_mul(b, 4 + b, b);
        }
        hc_copy_from(cb_hc_r16t);
        for (uint32_t b = 0; b < 4; b++) {
            copy_tile(cb_hc_r16t, 32 * b + j, 4 + b);
        }
        binop_with_scalar_tile_init();
        for (uint32_t b = 0; b < 4; b++) {
            hc_row_mul_s(4 + b, r[b]);
        }
        mul_binary_tile_init();
        for (uint32_t b = 0; b < 4; b++) {
            hc_row_mul(b, 4 + b, b);
        }
        add_binary_tile_init();
        for (uint32_t b = 1; b < 4; b++) {
            hc_row_add(0, b, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_hc_out);
        pack_init(cb_hc_out);
        pack_tile(0, cb_hc_out);
        tile_regs_release();
        cb_pop_front(cb_hc_Lf, 1);
        cb_pop_front(cb_hc_g, 4);
        hc_mark(5);
    }
    cb_push_back(cb_hc_out, 1);
    cb_pop_front(cb_x, Ht);
}

// ---- tt-strata P1 R2 D3 (kPle, streamer_common.hpp): the PLE of layer kPleLayer (fn_ple.ple_step) ----------------------------------
constexpr uint32_t kPleSMin = 0x358637BD;  // (1e-6 in fp32: s rsqrt(max(|s|, 1e-6)), the demo's sign(s) sqrt(max(|s|, 1e-6)))

// P0, P1: K, V = e . this streamer's PLE columns (ple_word = b | j0 << 8 | nk << 16: branch b's hidden tiles j0 .. j0 + nk - 1; v: an up
// streamer, V's tile its last column), then its pages of the PLE round in cb_hc_out: [V], kk, kr, [vv], [rr_b (an ss streamer, hc_ss)].
// kk = sum of bf16(sum_k K_k^2) (per element, fp32 in DEST), kr likewise of (K_k w_k) R16_b,j0+k, vv of V^2: each a bf16 1 x 32 page
// (cb_ple_p) summed over its elements by . E0 (HiFi4: exact products, fp32 sum; element 0 of the page, the rest 0)
__attribute__((noinline)) void ple_partials(uint32_t ple_word, bool v, uint32_t ss_b1) {
    const uint32_t b = ple_word & 0xff, j0 = (ple_word >> 8) & 0xff, nk = ple_word >> 16;
    const uint32_t ncols = nk + (v ? 1 : 0);
    matmul_qkvz(cb_ple_e, cb_ple_kv, ncols, ncols);
    cb_pop_front(cb_ple_e, Ht);
    cb_wait_front(cb_ple_kv, ncols);
    cb_wait_front(cb_ple_w, 4);
    // (DEST 0 kk, 1 kr, 2 vv; 3 K_k, 4 w_k, 5 R16_b,j0+k, 6 K_k^2: the 1 x 32 rows of row-mode ops; one copy init, the CBs are all bf16
    // 1 x 32 tiles)
    cb_reserve_back(cb_ple_p, 3);
    tile_regs_acquire();
    hc_copy_from(cb_ple_kv);
    for (uint32_t k = 0; k < nk; k++) {
        copy_tile(cb_ple_kv, k, 3);
        copy_tile(cb_ple_w, k, 4);
        copy_tile(cb_hc_r16t, hc_r16_tiny(b, j0 + k), 5);
        mul_binary_tile_init();
        hc_row_mul(3, 3, k == 0 ? 0 : 6);
        hc_row_mul(3, 4, 4);
        hc_row_mul(4, 5, k == 0 ? 1 : 4);
        if (k > 0) {
            add_binary_tile_init();
            hc_row_add(0, 6, 0);
            hc_row_add(1, 4, 1);
        }
        if (k + 1 < nk) {
            hc_copy_from(cb_ple_kv);
        }
    }
    if (v) {
        hc_copy_from(cb_ple_kv);
        copy_tile(cb_ple_kv, nk, 2);
        mul_binary_tile_init();
        hc_row_mul(2, 2, 2);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_ple_p);
    pack_init(cb_ple_p);
    pack_tile(0, cb_ple_p);
    pack_tile(1, cb_ple_p);
    pack_tile(2, cb_ple_p);
    tile_regs_release();
    cb_push_back(cb_ple_p, 3);
    cb_pop_front(cb_ple_w, 4);
    // the round's pages (cb_ple_out): V (as is), the sums . E0, rr_b
    const uint32_t pages = (v ? 2 : 0) + 2 + (ss_b1 ? 1 : 0);
    cb_reserve_back(cb_ple_out, pages);
    pack_reconfig_data_format(cb_ple_out);
    pack_init(cb_ple_out);
    if (v) {
        tile_regs_acquire();
        hc_copy_from(cb_ple_kv);
        copy_tile(cb_ple_kv, nk, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_ple_out);
        tile_regs_release();
    }
    cb_pop_front(cb_ple_kv, ncols);
    cb_wait_front(cb_ple_p, 3);
    hc_mm_init<kHcHi>(cb_ple_p, cb_hc_r16);
    tile_regs_acquire();
    for (uint32_t q = 0; q < (v ? 3u : 2u); q++) {
        hc_mm<kHcHi>(cb_ple_p, cb_hc_r16, q, kHcE0, 1, q);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t q = 0; q < (v ? 3u : 2u); q++) {
        pack_tile(q, cb_ple_out);
    }
    tile_regs_release();
    cb_pop_front(cb_ple_p, 3);
    if (ss_b1) {
        hc_ss(ss_b1 - 1, cb_ple_out);
    }
    cb_push_back(cb_ple_out, pages);
}

// P2 (after the PLE round, cb_x: the round's vector): the scalars sg_b, n_b, then per branch the update of R_b and the conv row Nc_b
// R7.1(a) (NR > 1): the PLE's per-branch update on the NR-row views. Per branch b and view w: GV = V_w . SGv_b (SGv_b = sum_u sg_u,b
// U_u, a row-scalar view; V_w the y view w: the PLE round's V), Nc_w = bf16((GV . Nv_b) . g_w) (Nv_b likewise of n) -> cb_ple_nc page
// 4 w + b... (page b kHcRV + w); C = silu(((t0 h9 + t1 h6) + t2 h3) + t3 Nc); R_b,w += GV + C
// (DEST d0 = sum_u v[4 u + b] U_u into d0, using d0 + 1 as the temporary)
FORCE_INLINE void ple_row_view(uint32_t d0, const uint32_t* v, uint32_t b) {
    for (uint32_t u = 0; u < kNR; u++) {
        hc_copy_from(cb_hc_r16);
        copy_tile(cb_hc_r16, kHcUPage + u, u == 0 ? d0 : d0 + 1);
        binop_with_scalar_tile_init();
        mul_unary_tile(u == 0 ? d0 : d0 + 1, v[4 * u + b]);
        if (u > 0) {
            add_binary_tile_init();
            add_binary_tile(d0, d0 + 1, d0);
        }
    }
}
__attribute__((noinline)) void ple_post_rows(const uint32_t* sg, const uint32_t* nn) {
    cb_wait_front(cb_hc_tok, 1);
    for (uint32_t b = 0; b < 4; b++) {
        with_block<kPleC>([&] {
            for (uint32_t w = 0; w < kHcRV; w++) {
                // Nc_w (DEST 0 SGv -> GV, 2 Nv, 3 V, 4 g)
                cb_reserve_back(cb_ple_nc, 1);
                tile_regs_acquire();
                ple_row_view(0, sg, b);
                ple_row_view(2, nn, b);
                hc_copy_from(cb_hc_r16);
                copy_tile(cb_hc_r16, kHcYView + w, 3);
                hc_copy_from(cb_ple_c);
                copy_tile(cb_ple_c, 32 * ple_vg(w), 4);
                mul_binary_tile_init();
                mul_binary_tile(3, 0, 0);
                mul_binary_tile(0, 2, 2);
                mul_binary_tile(2, 4, 2);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_ple_nc);
                pack_init(cb_ple_nc);
                pack_tile(2, cb_ple_nc);
                tile_regs_release();
                cb_push_back(cb_ple_nc, 1);
                // C and the update (DEST 0 GV, 1 Nc, 2 t3, 3 t0, 4 h9, 5 t1, 6 h6; then 1 t2, 4 h3; 4 R)
                cb_wait_front(cb_ple_nc, b * kHcRV + w + 1);  // (never popped by compute: page b kHcRV + w from the base)
                tile_regs_acquire();
                ple_row_view(0, sg, b);
                hc_copy_from(cb_hc_r16);
                copy_tile(cb_hc_r16, kHcYView + w, 1);
                mul_binary_tile_init();
                mul_binary_tile(1, 0, 0);
                hc_copy_from(cb_ple_nc);
                copy_tile(cb_ple_nc, b * kHcRV + w, 1);
                hc_copy_from(cb_ple_c);
                copy_tile(cb_ple_c, 32 * ple_vt(3, w), 2);
                copy_tile(cb_ple_c, 32 * ple_vt(0, w), 3);
                copy_tile(cb_ple_c, 32 * ple_vh(0, w), 4);
                copy_tile(cb_ple_c, 32 * ple_vt(1, w), 5);
                copy_tile(cb_ple_c, 32 * ple_vh(1, w), 6);
                mul_binary_tile_init();
                mul_binary_tile(2, 1, 2);
                mul_binary_tile(3, 4, 3);
                mul_binary_tile(5, 6, 5);
                hc_copy_from(cb_ple_c);
                copy_tile(cb_ple_c, 32 * ple_vt(2, w), 1);
                copy_tile(cb_ple_c, 32 * ple_vh(2, w), 4);
                mul_binary_tile_init();
                mul_binary_tile(1, 4, 1);
                add_binary_tile_init();
                add_binary_tile(3, 5, 3);
                add_binary_tile(3, 1, 3);
                add_binary_tile(3, 2, 3);
                copy_dest_values_init();
                copy_dest_values<DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b>(3, 5);
                sigmoid_tile_init();
                sigmoid_tile<VectorMode::RC, false, DST_ACCUM_MODE, 8>(5);
                mul_binary_tile_init();
                mul_binary_tile(3, 5, 3);
                add_binary_tile_init();
                add_binary_tile(0, 3, 3);
                hc_copy_from(cb_hc_r32);
                copy_tile(cb_hc_r32, b * kHcRV + w, 4);
                add_binary_tile_init();
                add_binary_tile(4, 3, 4);
                tile_regs_commit();
                tile_regs_wait();
                if constexpr (!kPleDebug) {
                    pack_reconfig_data_format(cb_hc_r32);
                    pack_init(cb_hc_r32);
                    pack_tile<true>(4, cb_hc_r32, b * kHcRV + w);
                    pack_reconfig_data_format(cb_hc_r16);
                    pack_init(cb_hc_r16);
                    pack_tile<true>(4, cb_hc_r16, b * kHcRV + w);
                }
                tile_regs_release();
            }
        });
    }
    cb_pop_front(cb_hc_tok, 1);
}

__attribute__((noinline)) void ple_post() {
    cb_wait_front(cb_x, Ht);
    uint32_t sg[4 * kNR], nn[4 * kNR];
    // rows (element b): DEST 0 kk_b, 1 kr_b, 2 vv (selection matmuls of the segment tiles with kPleC block 0's views 0..2: fn_ple.sel),
    // 3 rr_b (tiles kPleRr0 + b, element b each)
    cb_reserve_back(cb_hc_s, 2);
    with_block<kPleC>([&] {
        hc_mm_init<kHcHi>(cb_x, cb_ple_c);
        tile_regs_acquire();
        for (uint32_t q = 0; q < 3; q++) {
            for (uint32_t k = 0; k < 8; k++) {
                hc_mm<kHcHi>(cb_x, cb_ple_c, kPleSeg0 + k, 32 * q, 1, q);
            }
        }
        hc_copy_from(cb_x);
        for (uint32_t b = 0; b < 4; b++) {
            copy_tile(cb_x, kPleRr0 + b, 3 + b);
        }
        add_binary_tile_init();
        for (uint32_t b = 1; b < 4; b++) {
            hc_row_add(3, 3 + b, 3);
        }
        binop_with_scalar_tile_init();
        hc_row_mul_s(0, kHcInv2560);
        hc_row_add_s(0, eps_bits);
        hc_row_mul_s(3, kHcInv2560);
        hc_row_add_s(3, eps_bits);
        rsqrt_tile_init();
        hc_row_rsqrt(0);
        hc_row_rsqrt(3);
        mul_binary_tile_init();
        hc_row_mul(1, 0, 1);
        hc_row_mul(1, 3, 1);
        binop_with_scalar_tile_init();
        hc_row_mul_s(1, inv_sqrt_hidden_bits);  // (s)
        copy_dest_values_init();
        copy_dest_values<DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b>(1, 4);
        abs_tile_init();
        abs_tile(4);
        unary_max_tile_init();
        unary_max_tile(4, kPleSMin);
        rsqrt_tile_init();
        hc_row_rsqrt(4);
        mul_binary_tile_init();
        hc_row_mul(1, 4, 1);
        sigmoid_tile_init();
        hc_row_sigmoid(1);  // (sg)
        mul_binary_tile_init();
        hc_row_mul(1, 1, 5);
        hc_row_mul(5, 2, 5);
        binop_with_scalar_tile_init();
        hc_row_mul_s(5, kHcInv2560);
        hc_row_add_s(5, eps_bits);
        rsqrt_tile_init();
        hc_row_rsqrt(5);  // (n)
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_hc_s);
        pack_init(cb_hc_s);
        pack_tile(1, cb_hc_s);
        pack_tile(5, cb_hc_s);
        tile_regs_release();
    });
    cb_push_back(cb_hc_s, 2);
    cb_wait_front(cb_hc_s, 2);
    for (uint32_t u = 0; u < kNR; u++) {
        for (uint32_t b = 0; b < 4; b++) {
            sg[4 * u + b] = read_tile_value(cb_hc_s, 0, hc_fidx(u, b));
            nn[4 * u + b] = read_tile_value(cb_hc_s, 1, hc_fidx(u, b));
        }
    }
    cb_pop_front(cb_hc_s, 2);
    if constexpr (kNR > 1) {
        ple_post_rows(sg, nn);
        cb_pop_front(cb_x, Ht);
        hc_sync();
        return;
    }
    // per branch (kPleC block 1 + b: views 0 g, 1..4 t0..t3, 5..7 h(t-9), h(t-6), h(t-3)); V in the y view (the writer's token)
    cb_wait_front(cb_hc_tok, 1);
    for (uint32_t b = 0; b < 4; b++) {
        with_block<kPleC>([&] {
            // Nc_b = bf16(((sg_b V) n_b) g_b) -> cb_ple_nc page b (DEST 1 g, 2 V)
            cb_reserve_back(cb_ple_nc, 1);
            tile_regs_acquire();
            hc_copy_from(cb_hc_r16);
            copy_tile(cb_ple_c, 32 * ple_vg(0), 1);
            copy_tile(cb_hc_r16, kHcYView, 2);
            binop_with_scalar_tile_init();
            mul_unary_tile(2, sg[b]);
            mul_unary_tile(2, nn[b]);
            mul_binary_tile_init();
            mul_binary_tile(2, 1, 2);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_ple_nc);
            pack_init(cb_ple_nc);
            pack_tile(2, cb_ple_nc);
            tile_regs_release();
            cb_push_back(cb_ple_nc, 1);
            // C = silu(((t0 h9 + t1 h6) + t2 h3) + t3 Nc), R_b += GV + C (DEST 0 V -> GV, 1 Nc, 2 t3, 3 t0, 4 h9, 5 t1, 6 h6; then 1 t2, 4 h3)
            cb_wait_front(cb_ple_nc, b + 1);  // (compute never pops it: page b from the CB's base; streamer 0's writer pops)
            tile_regs_acquire();
            hc_copy_from(cb_hc_r16);
            copy_tile(cb_hc_r16, kHcYView, 0);
            copy_tile(cb_ple_nc, b, 1);
            copy_tile(cb_ple_c, 32 * ple_vt(3, 0), 2);
            copy_tile(cb_ple_c, 32 * ple_vt(0, 0), 3);
            copy_tile(cb_ple_c, 32 * ple_vh(0, 0), 4);
            copy_tile(cb_ple_c, 32 * ple_vt(1, 0), 5);
            copy_tile(cb_ple_c, 32 * ple_vh(1, 0), 6);
            mul_binary_tile_init();
            mul_binary_tile(2, 1, 2);
            mul_binary_tile(3, 4, 3);
            mul_binary_tile(5, 6, 5);
            hc_copy_from(cb_ple_c);
            copy_tile(cb_ple_c, 32 * ple_vt(2, 0), 1);
            copy_tile(cb_ple_c, 32 * ple_vh(2, 0), 4);
            mul_binary_tile_init();
            mul_binary_tile(1, 4, 1);
            add_binary_tile_init();
            add_binary_tile(3, 5, 3);
            add_binary_tile(3, 1, 3);
            add_binary_tile(3, 2, 3);
            // (silu(x) = x sigmoid(x): the sigmoid hc_post has, over the whole view)
            copy_dest_values_init();
            copy_dest_values<DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b>(3, 5);
            sigmoid_tile_init();
            sigmoid_tile<VectorMode::RC, false, DST_ACCUM_MODE, 8>(5);
            mul_binary_tile_init();
            mul_binary_tile(3, 5, 3);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, sg[b]);
            add_binary_tile_init();
            add_binary_tile(0, 3, 3);
            hc_copy_from(cb_hc_r32);
            copy_tile(cb_hc_r32, b, 4);
            add_binary_tile_init();
            add_binary_tile(4, 3, 4);
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (!kPleDebug) {
                pack_reconfig_data_format(cb_hc_r32);
                pack_init(cb_hc_r32);
                pack_tile<true>(4, cb_hc_r32, b);
                pack_reconfig_data_format(cb_hc_r16);
                pack_init(cb_hc_r16);
                pack_tile<true>(4, cb_hc_r16, b);
            }
            tile_regs_release();
        });
    }
    cb_pop_front(cb_hc_tok, 1);
    cb_pop_front(cb_x, Ht);
    hc_sync();
}

// (R7.2 (1), kHcFuse: the MTP's input fusion, streamer_common.hpp) the step's h_b (cb_hc_r0's pages b kHcRV) as the bf16 state views:
// the fusion units' in0 (cb_hc_r16t's tiny tiles) and the ss streamers' squares; cb_hc_r0 stays at the front (the writer puts P_b there)
__attribute__((noinline)) void hc_fuse_in() {
    cb_wait_front(cb_hc_r0, 5 * kHcRV);
    for (uint32_t b = 0; b < 4; b++) {
        tile_regs_acquire();
        hc_copy_from(cb_hc_r0);
        for (uint32_t w = 0; w < kHcRV; w++) {
            copy_tile(cb_hc_r0, b * kHcRV + w, w);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_hc_r16);
        pack_init(cb_hc_r16);
        for (uint32_t w = 0; w < kHcRV; w++) {
            pack_tile<true>(w, cb_hc_r16, b * kHcRV + w);
        }
        tile_regs_release();
    }
    hc_sync();
}

// (R7.2 (1)) fusion round b's pages: this streamer's units (fw: hidden tiles in bytes 0..2, their count in byte 3), bf16(h_b) . W_b's
// column of each (two blocks of the DJ entry), then (round 3) an ss streamer's ss page of h_b (ss_b1 = b' + 1), as hc_dj's
__attribute__((noinline)) void hc_fuse_round(uint32_t b, uint32_t fw, uint32_t ss_b1) {
    constexpr uint32_t sb = Entry<kHcDJ>::sb;
    const uint32_t n = fw >> 24, pages = n + (ss_b1 ? 1 : 0);
    cb_reserve_back(cb_fuse_out, pages);
    hc_mm_init<kHcLo>(cb_hc_r16t, Entry<kHcDJ>::cb);
    pack_reconfig_data_format(cb_fuse_out);
    pack_init(cb_fuse_out);
    for (uint32_t i = 0; i < n; i++) {
        tile_regs_acquire();
        for (uint32_t kb = 0; kb < Entry<kHcDJ>::nkb; kb++) {
            with_block<kHcDJ>([&] { hc_mm<kHcLo>(cb_hc_r16t, Entry<kHcDJ>::cb, hc_r16_tiny(b, 0) + kb * sb, 0, sb, 0); });
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_fuse_out);
        tile_regs_release();
    }
    if (ss_b1) {
        hc_ss(ss_b1 - 1, cb_fuse_out);
    }
    cb_push_back(cb_fuse_out, pages);
}

// (R7.2 (1)) the step's first write of the fused draft: rs_u = rsqrt(sum_b ss_b,u / 10240 + eps) from round 3's ss tiles (cb_x, whose
// front is the reader's x0: the hub's rounds land at its base; the writer's token after round 3's copy), then per branch R_b,w = Av . P_b,w
// + E_w (Av: row R of the view rs_{R % NR}; P_b and E bf16 in cb_hc_r0), packed to both state views — hc_write's per-branch scheme
constexpr uint32_t kHcInv10240 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(float, kHcInv2560) * 0.25f);
__attribute__((noinline)) void hc_fuse_r0() {
    cb_wait_front(cb_x, Ht);
    cb_wait_front(cb_hc_tok, 1);
    uint32_t rs[kNR];
    cb_reserve_back(cb_hc_s, 1);
    tile_regs_acquire();
    hc_copy_from(cb_x);
    for (uint32_t b = 0; b < 4; b++) {
        copy_tile(cb_x, kFuseSs0 + b, b);
    }
    add_binary_tile_init();
    for (uint32_t b = 1; b < 4; b++) {
        hc_row_add(0, b, 0);
    }
    binop_with_scalar_tile_init();
    hc_row_mul_s(0, kHcInv10240);
    hc_row_add_s(0, eps_bits);
    rsqrt_tile_init();
    hc_row_rsqrt(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_hc_s);
    pack_init(cb_hc_s);
    pack_tile(0, cb_hc_s);
    tile_regs_release();
    cb_push_back(cb_hc_s, 1);
    cb_wait_front(cb_hc_s, 1);
    for (uint32_t u = 0; u < kNR; u++) {
        rs[u] = read_tile_value(cb_hc_s, 0, hc_fidx(u, 0));
    }
    cb_pop_front(cb_hc_s, 1);
    for (uint32_t b = 0; b < 4; b++) {
        tile_regs_acquire();
        hc_copy_from(cb_hc_r16);
        for (uint32_t u = 0; u < kNR; u++) {
            copy_tile(cb_hc_r16, kHcUPage + u, u);
        }
        binop_with_scalar_tile_init();
        for (uint32_t u = 0; u < kNR; u++) {
            mul_unary_tile(u, rs[u]);
        }
        add_binary_tile_init();
        for (uint32_t u = 1; u < kNR; u++) {
            add_binary_tile(0, u, 0);
        }
        hc_copy_from(cb_hc_r0);
        for (uint32_t w = 0; w < kHcRV; w++) {
            copy_tile(cb_hc_r0, b * kHcRV + w, 1 + w);
            copy_tile(cb_hc_r0, 4 * kHcRV + w, 1 + kHcRV + w);
        }
        mul_binary_tile_init();
        for (uint32_t w = 0; w < kHcRV; w++) {
            mul_binary_tile(1 + w, 0, 1 + w);
        }
        add_binary_tile_init();
        for (uint32_t w = 0; w < kHcRV; w++) {
            add_binary_tile(1 + kHcRV + w, 1 + w, 1 + w);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_hc_r32);
        pack_init(cb_hc_r32);
        for (uint32_t w = 0; w < kHcRV; w++) {
            pack_tile<true>(1 + w, cb_hc_r32, b * kHcRV + w);
        }
        pack_reconfig_data_format(cb_hc_r16);
        pack_init(cb_hc_r16);
        for (uint32_t w = 0; w < kHcRV; w++) {
            pack_tile<true>(1 + w, cb_hc_r16, b * kHcRV + w);
        }
        tile_regs_release();
    }
    cb_pop_front(cb_hc_r0, 5 * kHcRV);
    cb_pop_front(cb_hc_tok, 1);
    cb_pop_front(cb_x, Ht);
    hc_sync();
    hc_mark(0);
}

// one GR read of the half-layer: the write of the previous block's y (or R from x0 at the step start), the DJ round's pages, the
// post-op after it (a for the next write); h = x_in reaches the block through cb_h (the writer's copy of the gather round's vector).
// (D3: the PLE between the write and the DJ round on layer kPleLayer's mixer read, ple_word its columns)
FORCE_INLINE void hc_read(bool first, uint32_t* a, uint32_t units_word, uint32_t n_units, uint32_t ss_b1, bool up, uint32_t up_j,
                          uint32_t wmask, uint32_t ple_word = 0xFFFFFFFF) {
    uint32_t r[4 * kNR];
    const bool ple = kPle && ple_word != 0xFFFFFFFF;
    // (P1 R7 speed: the write of this streamer's own branches — wmask, its DJ units' and ss — before the DJ pages, the rest after them;
    // the step start and the PLE's GR read, whose PLE reads every branch, write all at once)
    const uint32_t own = first || ple ? 0xFu : wmask;
    if constexpr (kHcR0) {
        if (first) {
            if constexpr (kHcFuse) {
                hc_fuse_r0();  // (R7.2 (1): from the fusion's rounds)
            } else {
                hc_start_r0();  // (R7.2: the draft model starts from its own residual per branch)
            }
        } else {
            hc_write(a, first, own);
        }
    } else {
        hc_write(a, first, own);
    }
    if (ple) {
        ple_partials(ple_word, up, ss_b1);
        ple_post();
    }
    hc_dj(units_word, n_units, ss_b1);
    if (own != 0xFu) {
        hc_write(a, false, 0xFu & ~own, true);  // (the other branches, during the DJ round; the post-op reads every branch)
    }
    if (ple) {
        // (the conv rows' pages alias cb_hc_S, which hc_post packs: first the writer's release of them, after its ring store)
        cb_reserve_back(cb_ple_nc, 4 * kHcRV);
    }
    hc_post(up, up_j, a, r);
    cb_wait_front(cb_x, Ht);  // (the gather round's x_in: the writer copied it into cb_h)
    cb_pop_front(cb_x, Ht);
}

}  // namespace
#pragma GCC pop_options

void kernel_main() {
    const uint32_t ng = get_arg_val<uint32_t>(0);
    const uint32_t nd = get_arg_val<uint32_t>(1);
    const uint32_t pout_off = get_arg_val<uint32_t>(2);
    const uint32_t nq_gdn = get_arg_val<uint32_t>(3);
    const uint32_t nq_attn = get_arg_val<uint32_t>(4);
    const uint32_t n_conv = get_arg_val<uint32_t>(5);
    const uint32_t nv = get_arg_val<uint32_t>(6);
    const uint32_t ts_addr = kTs ? get_arg_val<uint32_t>(7) : 0;  // (kTs: streamer_common.hpp)
    // tt-strata P1 R3 (kMoe): runtime args 8 MoE core (0 / 1), 9 its ring role, 10 its first output tile (10 role: also the residual's)
    bool moe_core = false;
    uint32_t moe_role = 0, moe_x_off = 0;
    if constexpr (kMoe) {
        moe_core = get_arg_val<uint32_t>(8) == 1;
        moe_role = get_arg_val<uint32_t>(9);
        moe_x_off = get_arg_val<uint32_t>(10);
    }
    // the pack thread stamps the end of each phase's packing: after tensix_sync (tt_llk_blackhole/common/inc/ckernel.h:224-227, as
    // the firmware's end of kernel, tt-1xx/trisc.cc:225), which blocks until this thread's issued Tensix instructions are done. Without it
    // the stamp is the RISC-V's issue time: pack waits (tile_regs_wait, cb_push_back) are Tensix instructions, so the thread runs ahead
    // of the packer (the router's matmul looked 0.2 us long)
    auto mark = [&](uint32_t l, uint32_t i) {
        PACK(({
            R7_TRACE(4, l, i);
            if (ts_addr) {
                ckernel::tensix_sync();
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ts_addr)[l * kTsWords + 16 + i] =
                    *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
            }
        }));
    };
#ifdef TRISC_UNPACK
    {
        auto& w = get_local_cb_interface(cb_w0);
        ring_base = w.fifo_limit - w.fifo_size;
        consumed_addr_word = static_cast<uint32_t>(
            (reinterpret_cast<std::uintptr_t>(get_cb_tiles_acked_ptr(cb_consumed)) >> 2) & 0x3ffff);
    }
#endif
    custom_mm_block_init<false, CustomMmDestLayout::DefaultSplitAcc>(cb_h, Entry<0>::cb, cb_qkvz);
    custom_mm_block_uninit<CustomMmDestLayout::DefaultSplitAcc>(cb_qkvz);
    if constexpr (groups > 1) {
        cb_wait_front(cb_groups, 1);
        gmask = read_tile_value(cb_groups, 0, 0);
        cb_pop_front(cb_groups, 1);
        n_on = 0;
        for (uint32_t g = 0; g < groups; g++) {
            if ((gmask >> g) & 1) {
                g_on[n_on++] = g;
            }
        }
    }
    if constexpr (batch > 1 && !kHc) {
        // (the rmsnorm constants: kHc has no rmsnorm, and its PLE CBs take ids 32, 33, 38; streamer_reader.cpp)
        cb_wait_front(cb_ones_full, 1);
        cb_wait_front(cb_fold, 1);
        cb_wait_front(cb_eye, 1);
    }
    if constexpr (verify) {
        cb_wait_front(cb_shift, verify_rows ? kShiftTiles : 3);
    }
    const bool shared_core = kMoeShared && get_arg_val<uint32_t>(8) == 2;
    const bool router_core = kMoeRouter && get_arg_val<uint32_t>(8) == 3;
    // (slice 3, a router core: its unit's first K tile of h, and whether it owns its column; runtime args after the MoE ones)
    const uint32_t router_k0 = router_core ? get_arg_val<uint32_t>(11) : 0;
    const bool router_owner = router_core && get_arg_val<uint32_t>(12) != 0;
    // (tt-strata P1 R2, kHc: runtime args after the MoE ones: the DJ units' slots (a byte each), their count, ss branch + 1, the up
    // streamer's hidden tile (0xFFFFFFFF: none))
    constexpr uint32_t hc_args = 8 + (kMoe ? (kMoeRouter ? 5 : 3) : 0);
    uint32_t hc_units = 0, hc_n_units = 0, hc_up_j = 0xFFFFFFFF, a_hc[4 * kNR] = {};
    uint32_t hc_ss_b1 = 0, ple_word = 0xFFFFFFFF, hc_wmask = 0;
    if constexpr (kHc) {
        hc_units = get_arg_val<uint32_t>(hc_args);
        hc_n_units = get_arg_val<uint32_t>(hc_args + 1);
        hc_ss_b1 = get_arg_val<uint32_t>(hc_args + 2);
        hc_up_j = get_arg_val<uint32_t>(hc_args + 3);
        // (P1 R7 speed: the branches this streamer's DJ units and ss read — hc_read writes them first; model.py hc_unit_streamer)
        for (uint32_t k = 0; k < hc_n_units; k++) {
            hc_wmask |= 1u << hc_unit_branch((hc_units >> (8 * k)) & 0xff);
        }
        if (hc_ss_b1) {
            hc_wmask |= 1u << (hc_ss_b1 - 1);
        }
        if (hc_wmask == 0) {
            hc_wmask = 0xF;
        }
        if constexpr (kPle) {
            ple_word = get_arg_val<uint32_t>(hc_args + 4);  // (D3: this streamer's PLE K columns, ple_partials)
        }
        // (the reader's constants, kept to the end: R views zeroed, E0, ones (NR > 1: the row constants, streamer_common.hpp's page
        // map); NR = 1 also Ea, Eb in cb_hc_m, which NR > 1 uses as the post-op's scratch: nothing to wait for (incident 2026-12-03 (2))
        if constexpr (kNR == 1) {
            cb_wait_front(cb_hc_m, 2);
        }
        cb_wait_front(cb_hc_r16, kHcR16Pages);
        cb_wait_front(cb_hc_r32, 4 * kHcRV);
    }
    if constexpr (kMoe && !kMoeRouter) {
        if (moe_core || shared_core) {
            cb_wait_front(cb_moe_rec, layers);  // (kept to the end: read in place, layer l at page l)
        }
    }

    if constexpr (kHcFuse) {
        // (R7.2 (1): the fusion's rounds 0..3, before layer 0's; its first write takes R from them, hc_fuse_r0. Runtime arg after the
        // HC ones: this streamer's fusion units)
        const uint32_t fuse_word = get_arg_val<uint32_t>(hc_args + 4);
        hc_fuse_in();
        for (uint32_t b = 0; b < 4; b++) {
            hc_fuse_round(b, fuse_word, b == 3 ? hc_ss_b1 : 0);
        }
    }
    static_assert(!fc_in || groups == 1, "the MTP draft layer (fc_in) runs one group");
    if constexpr (fc_in) {
        // this chip's K slice of the fc (see streamer_common.hpp); no residual
        constexpr uint32_t skip = (chip % (num_chips / 2)) * (2 * Ht / num_chips);
        rmsnorm();
        if (skip > 0) {
            cb_wait_front(cb_h, Ht);
            cb_pop_front(cb_h, skip);
        }
        matmul<kQkvz>(cb_h, cb_part, nd, nd_max);
        cb_pop_front(cb_h, Ht - skip);
        cb_pop_front(cb_x, groups * Ht);
    }
    for (uint32_t l = 0; l < layers; l++) {
        const bool attn = is_attn(l);
        // mixer half
        mark(l, 0);
        if constexpr (kHc) {
            hc_ts_row = ts_addr && !kMoeRouter ? ts_addr + l * kTsWords * 4 : 0;  // (the mixer's GR read: words 26..31)
            hc_read(l == 0, a_hc, hc_units, hc_n_units, hc_ss_b1, hc_up_j != 0xFFFFFFFF, hc_up_j, hc_wmask,
                    l == kPleLayer ? ple_word : 0xFFFFFFFF);
            hc_ts_row = 0;
        } else {
            rmsnorm(nd, pout_off, kHInPlace && chip == 0 && !kHubRes);
        }
        mark(l, 1);
        if (attn) {
            matmul<kQkvg>(cb_h, cb_qkvz, nq_attn, kBlk);
        } else {
            if constexpr (kPle) {
                matmul_qkvz(cb_h, cb_qkvz, nq_gdn, kBlk);  // (R2 D3: the one copy the PLE's columns share)
            } else {
                matmul<kQkvz>(cb_h, cb_qkvz, nq_gdn, kBlk);
            }
        }
        cb_pop_front(cb_h, groups * Ht);
        mark(l, 2);
        conv_pass(attn ? nq_attn : nq_gdn, attn ? 0 : n_conv, !attn);
        mark(l, 3);
        project_to_partial<kOut>(cb_o_in, kOinPages, nd, pout_off);
        if constexpr (!kHc) {
            cb_pop_front(cb_x, groups * Ht);
        }
        mark(l, 4);
        // mlp half
        mark(l, 5);
        if constexpr (kHc) {
            hc_read(false, a_hc, hc_units, hc_n_units, hc_ss_b1, hc_up_j != 0xFFFFFFFF, hc_up_j, hc_wmask);
        }
        if constexpr (kMoe) {
            // (tt-strata P1 R3: the routed experts on the MoE cores; the others only release x)
            if (moe_core) {
                if constexpr (!kHc) {
                    rmsnorm();
                }
                mark(l, 6);
                if constexpr (kMoeRouter) {
                    cb_wait_front(cb_moe_rec, l + 1);  // (slice 3: the hub's record of this layer; pages kept, read in place)
                }
                const uint32_t n = read_tile_value(cb_moe_rec, l, 0);
                if (n > 0) {
                    moe_w01(l, n, (moe_role & 1) == 0);
                }
                if constexpr (kMoeRouter) {  // (the record's phase-2 page of this layer, consumed whether or not w01 ran)
                    cb_wait_front(cb_moe_recw, 1);
                    cb_pop_front(cb_moe_recw, 1);
                }
                cb_pop_front(cb_h, Ht);
                mark(l, 7);
                if (n > 0 || kMoeShared) {
                    moe_w2(n, chip == 0 && !kHc ? cb_moe_tmp : cb_moe_out);
                    if constexpr (chip == 0 && !kHc) {
                        moe_residual(moe_x_off);
                    }
                }
                mark(l, 8);
            } else if (shared_core) {
                if constexpr (!kHc) {
                    rmsnorm();
                }
                mark(l, 6);
                moe_shared_gu(l);
                cb_pop_front(cb_h, Ht);
                mark(l, 7);
            } else if (router_core) {
                if constexpr (!kHc) {
                    rmsnorm();
                }
                mark(l, 6);
                moe_router(router_k0, router_owner);
                cb_pop_front(cb_h, Ht);
                mark(l, 7);
            } else if constexpr (kHc) {
                cb_wait_front(cb_h, Ht);  // (hc_h's h, unused here)
                cb_pop_front(cb_h, Ht);
            } else {
                cb_wait_front(cb_x, Ht);
            }
            if constexpr (!kHc) {
                cb_pop_front(cb_x, Ht);
            }
            mark(l, 9);
        } else {
            if constexpr (!kHc) {
                rmsnorm(nd, pout_off, kHInPlace && chip == 0 && !kHubRes);
            }
            mark(l, 6);
            matmul<kGateUp>(cb_h, cb_g, 2 * ng, kBlk, cb_u, ng);
            cb_pop_front(cb_h, groups * Ht);
            mark(l, 7);
            silu_mul(ng);
            mark(l, 8);
            project_to_partial<kDown>(cb_act, groups * It, nd, pout_off);
            if constexpr (!kHc) {
                cb_pop_front(cb_x, groups * Ht);
            }
            mark(l, 9);
        }
    }
    if constexpr (kHc) {
        if constexpr (lm_head) {
            // (R2 D2) the final mixer: a GR read (its write: the last block's y; no inject) whose x_in is the LM head's input, no norm
            hc_read(false, a_hc, hc_units, hc_n_units, hc_ss_b1, hc_up_j != 0xFFFFFFFF, hc_up_j, hc_wmask);
        } else {
            // the last block's y into R (the step's final residual; the writer may dump it after this token page)
            hc_write(a_hc, false);
            cb_reserve_back(cb_hc_out, 1);
            cb_push_back(cb_hc_out, 1);
        }
    }
    if constexpr (lm_head) {
        if constexpr (!kHc) {
            rmsnorm();
        }
        matmul<kHead>(cb_h, cb_logits, nv, nv_max);
        cb_pop_front(cb_h, groups * Ht);
        if constexpr (!kHc) {
            cb_pop_front(cb_x, groups * Ht);
        }
    }
}
