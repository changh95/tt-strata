// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP3a slab QSA attention, compute (docs/tt/prefill-rp3-qsa.md §4). Per work item (one 32-row query tile x QH local heads,
// all on the device's one KV head): flash attention over the tile's union of selected tokens, in key chunks of Skt x 32 keys, each with
// the reader's mask tiles (0 where the row takes the key, -1e9 otherwise). The loop is tt-metal's sparse_sdpa compute
// (ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/sparse_sdpa_compute.cpp:246-528, its unscaled-KV path) with three
// changes: the query comes tiled (no Q tilize); K and V are tilized from the two fields of the gathered [V | K] row-major rows into two
// CBs (its tilize_packed_field, :55-90, inlined with one init a chunk); the mask is a full 32 x 32 tile per key tile (the rows
// differ), added element-wise to every head's score tile (sparse_sdpa's is one row broadcast for one token's heads). The output stays
// tiled for the writer (no untilize).
// Its query tile-rows (Sqt) are our heads (the rows of a head are one tile-row), so qsb, the DEST groups and the SALAD combine are the
// same. HiFi4, fp32 DEST, approx off (the demo's QSA compute config, demo ttnn/qsa.py:3218-3224; set by tt/slab/qsa.py).
// tt-metal helpers (pinned tree; all under ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/): compute_streaming.hpp
// cb_push_back_hold_wr_ptr :176, configure_single_tile_pack :337, configure_row_pack_width :339, blocked_matmul_and_pack :429,
// reduce_c_row_group :526, sub_exp_block_bcast_cols :594, sub_exp_first_col_blocks :689, salad_correct_fused :734,
// normalize_row_streaming :825 (it needs EXP_APPROX_MODE declared first, as sdpa.cpp does). tt_metal/hw/inc/api/compute/: add_init
// eltwise_binary.h:87, add_tiles :266, read_tile_value cb_api.h:202, mm_no_mop_init_short experimental/matmul_custom.h:52,
// reconfig_full_operand reconfig_data_format.h:240; compute_kernel_lib::DEST_AUTO_LIMIT ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp.
// Named compile-time args: QH (heads per item), DHt (Q/K head dim in tiles), vDHt, Skt (key tiles per chunk), qsb, scale_fp32 (the
// softmax scale's fp32 bits, applied inside exp as sparse_sdpa does), k_off_16b (the K field's offset in a gathered row, 16 B units).
// probe (timing only; 0 everywhere else): bit 4 passes every page through without math; bit 32 no mask add, bit 64 no tilize (the K
// and V pages pushed as they are), bit 128 no Q K^T and no P V matmuls: what each part of a chunk costs (the reader's and the writer's
// bits are in qsa_reader.cpp and qsa_writer.cpp). The values are then wrong.
// split 1 (qsa.slab option 2's attend program, docs/tt/prefill-rp3-qsa.md §9; qsa_split_reader.cpp): the item count comes in the first
// control page (the core's segment count) and each item's control page says, in word 1, whether the segment is partial: then the
// unnormalized output goes to cb_out and the running max and sum to cb_ml (the writer stores them for the merge program) instead of
// the normalized rows. The loop is the same.
// Runtime args: 0 the item count (split 0).
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
constexpr bool EXP_APPROX_MODE = false;
#include "ttnn/operations/transformer/sdpa/device/kernels/compute/compute_common.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/compute/compute_streaming.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "api/dataflow/circular_buffer.h"
#include "api/tile_constants.h"
#include "qsa_cbs.hpp"
#include "qsa_pass.hpp"

using namespace slab::qsa;

constexpr uint32_t QH = get_named_compile_time_arg_val("QH");
constexpr uint32_t DHt = get_named_compile_time_arg_val("DHt");
constexpr uint32_t vDHt = get_named_compile_time_arg_val("vDHt");
constexpr uint32_t Skt = get_named_compile_time_arg_val("Skt");
constexpr uint32_t qsb = get_named_compile_time_arg_val("qsb");
constexpr uint32_t scale_fp32 = get_named_compile_time_arg_val("scale_fp32");
constexpr uint32_t k_off_16b = get_named_compile_time_arg_val("k_off_16b");
constexpr uint32_t probe = get_named_compile_time_arg_val("probe");
constexpr bool kSplit = get_named_compile_time_arg_val("split") != 0;
constexpr bool kMaskAdd = (probe & 32) == 0, kTilize = (probe & 64) == 0, kMatmuls = (probe & 128) == 0;
constexpr uint32_t row_ct = DHt + vDHt;          // a gathered row's width in tiles: [V | K]
constexpr uint32_t Sqt = QH;                     // query tile-rows: one per head
constexpr uint32_t q_groups = Sqt / qsb;
constexpr uint32_t KT_stride = Skt;
constexpr uint32_t dst_size = compute_kernel_lib::DEST_AUTO_LIMIT;
constexpr uint32_t exp_sbw = (qsb * Skt <= dst_size) ? Skt : 1;
static_assert(Sqt % qsb == 0 && qsb <= dst_size, "qsb divides the heads and fits DEST");

// sparse_sdpa_compute.cpp:42-46: in-place PACK writes to a held CB made visible to the next UNPACK read.
ALWI void pack_to_unpack_sync() {
    PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
    UNPACK((t6_semaphore_wait_on_zero<p_stall::STALL_SYNC>(semaphore::PACK_DONE)));
    UNPACK((t6_semaphore_get<>(semaphore::PACK_DONE)));
}

ALWI void swap_cb(CircularBuffer& a, CircularBuffer& b) {
    const CircularBuffer t = a;
    a = b;
    b = t;
}

void kernel_main() {
    if constexpr ((probe & 4) != 0) {           // timing only: the same pages in and out, no math (qsa_pass.hpp)
        pass_through<CircularBuffer, QH, DHt, vDHt, Skt>(get_arg_val<uint32_t>(0),
                                                         [] { return ckernel::read_tile_value(cb_ctrl, 0, 0); });
        return;
    }
    CircularBuffer q_in_cb(cb_q), kv_cb(cb_kv_rm), k_in_cb(cb_k), v_in_cb(cb_v), mask_cb(cb_mask), qk_cb(cb_qk), scale_cb(cb_scale),
        ctrl_cb(cb_ctrl), corr_cb(cb_corr);
    uint32_t items = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_kv_rm, cb_k);       // the first operation: the K field's tilize
    scale_cb.wait_front(1);                          // the writer's persistent reduce scaler
    if constexpr (kSplit) {                          // the core's segment count (qsa_split_reader.cpp)
        ctrl_cb.wait_front(1);
        items = ckernel::read_tile_value(cb_ctrl, 0, 0);
        ctrl_cb.pop_front(1);
    }

    for (uint32_t item = 0; item < items; ++item) {
        ctrl_cb.wait_front(1);
        const uint32_t num_chunks = ckernel::read_tile_value(cb_ctrl, 0, 0);
        const bool partial = kSplit && ckernel::read_tile_value(cb_ctrl, 0, 1) != 0;
        ctrl_cb.pop_front(1);

        CircularBuffer max_prev(cb_max_a), max_cur(cb_max_b);
        CircularBuffer sum_prev(cb_sum_a), sum_cur(cb_sum_b);
        CircularBuffer out_prev(cb_out_a), out_cur(cb_out_b);

        for (uint32_t chunk = 0; chunk < num_chunks; ++chunk) {
            // K and V of the chunk's Skt x 32 gathered rows: [V(vDHt tiles) | K(DHt tiles)] per row
            for (uint32_t rt = 0; rt < Skt; ++rt) {
                kv_cb.wait_front(tt::constants::TILE_HEIGHT);
                if constexpr (kTilize) {
                    // sparse_sdpa_compute.cpp:55-90 tilize_packed_field, its init and uninit once a chunk (rp3h: the same outputs bit
                    // for bit, 2% faster): the K field (field offset k_off_16b, read through a temporary read pointer) and the V field of
                    // 32 rows row_ct tiles wide; cb_k and cb_v share the format and the tile, so the packer set up for cb_k packs cb_v's
                    // tiles the same (tilize.h:163-185 packs at the given CB's write pointer)
                    if (rt == 0) {
                        reconfig_data_format_srca(cb_kv_rm);
                        pack_reconfig_data_format(cb_k);
                        tilize_init(cb_kv_rm, row_ct, cb_k);
                    }
                    uint32_t saved_rd_ptr = 0;
                    k_in_cb.reserve_back(DHt);
                    UNPACK({
                        auto& iface = get_local_cb_interface(cb_kv_rm);
                        saved_rd_ptr = iface.fifo_rd_ptr;
                        iface.fifo_rd_ptr = saved_rd_ptr + k_off_16b;
                    });
                    tilize_block(cb_kv_rm, DHt, cb_k);
                    UNPACK(get_local_cb_interface(cb_kv_rm).fifo_rd_ptr = saved_rd_ptr;);
                    k_in_cb.push_back(DHt);
                    v_in_cb.reserve_back(vDHt);
                    tilize_block(cb_kv_rm, vDHt, cb_v);
                    v_in_cb.push_back(vDHt);
                    if (rt + 1 == Skt) {
                        tilize_uninit(cb_kv_rm, cb_k);
                    }
                } else {
                    k_in_cb.reserve_back(DHt);
                    k_in_cb.push_back(DHt);
                    v_in_cb.reserve_back(vDHt);
                    v_in_cb.push_back(vDHt);
                }
                kv_cb.pop_front(tt::constants::TILE_HEIGHT);
            }
            reconfig_full_operand(cb_k, cb_q);
            pack_reconfig_data_format(cb_qk);

            const bool is_first = (chunk == 0);
            const bool is_last = (chunk == num_chunks - 1);

            qk_cb.reserve_back(Sqt * KT_stride);
            sum_cur.reserve_back(Sqt);
            out_cur.reserve_back(Sqt * vDHt);
            k_in_cb.wait_front(Skt * DHt);
            v_in_cb.wait_front(Skt * vDHt);
            q_in_cb.wait_front(Sqt * DHt);
            mask_cb.wait_front(Skt);

            for (uint32_t qg = 0; qg < q_groups; ++qg) {
                const uint32_t row_base = qg * qsb;
                exp_packthread_tile_init<true, scale_fp32, InputClamping::None>();

                // ===== scores = Q K^T (sparse_sdpa_compute.cpp:337-355) =====
                mm_no_mop_init_short(cb_q, cb_k, /*transpose=*/true, 1, qsb, DHt);
                configure_row_pack_width(cb_qk, 1);
                for (uint32_t kt = 0; kt < Skt && kMatmuls; ++kt) {
                    blocked_matmul_and_pack<true, /*in1_stride=*/1, /*out_num_cols=*/KT_stride>(
                        cb_q, cb_k, cb_qk, row_base * DHt, kt * DHt, qg, kt, 1, qsb, DHt, DHt, true);
                }
                cb_push_back_hold_wr_ptr(cb_qk, qsb * KT_stride);

                // ===== + mask (the row-dependent tile of each key tile, the same for every head) =====
                reconfig_data_format(cb_qk, cb_mask);
                qk_cb.wait_front((qg + 1) * qsb * KT_stride);
                if constexpr (kMaskAdd) {
                    // up to dst_size score tiles a DEST acquire, each packed back to its own place (pack_tile<true>; rp3h: bit-equal)
                    add_init(cb_qk, cb_mask);
                    configure_single_tile_pack(cb_qk);
                    for (uint32_t i0 = 0; i0 < qsb * Skt; i0 += dst_size) {
                        const uint32_t n = qsb * Skt - i0 < dst_size ? qsb * Skt - i0 : dst_size;
                        tile_regs_acquire();
                        for (uint32_t j = 0; j < n; ++j) {
                            const uint32_t r = (i0 + j) / Skt, t = (i0 + j) % Skt;
                            add_tiles(cb_qk, cb_mask, (row_base + r) * KT_stride + t, t, j);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t j = 0; j < n; ++j) {
                            const uint32_t r = (i0 + j) / Skt, t = (i0 + j) % Skt;
                            pack_tile<true>(j, cb_qk, (row_base + r) * KT_stride + t);
                        }
                        tile_regs_release();
                    }
                    pack_to_unpack_sync();
                }
                reconfig_data_format(cb_qk, cb_scale);

                // ===== running row max, exp, partial row sums (sparse_sdpa_compute.cpp:398-427) =====
                max_cur.reserve_back(qsb);
                configure_single_tile_pack(max_cur.get_cb_id());
                reduce_c_row_group<cb_qk, cb_scale, KT_stride>(max_cur.get_cb_id(), max_prev.get_cb_id(), qg, !is_first, qsb, Skt);
                max_cur.push_back(qsb);
                for (uint32_t kc = 0; kc < Skt; kc += exp_sbw) {
                    sub_exp_block_bcast_cols<false, scale_fp32>(cb_qk, max_cur.get_cb_id(), sum_cur.get_cb_id(), KT_stride, qg, kc,
                                                                qsb, exp_sbw);
                }
                pack_to_unpack_sync();

                // ===== out += P V (sparse_sdpa_compute.cpp:430-455; V in its own CB, row stride vDHt) =====
                qk_cb.wait_front((qg + 1) * qsb * KT_stride);
                reconfig_data_format(cb_v, cb_qk);
                mm_no_mop_init_short(cb_qk, cb_v, /*transpose=*/false, 1, qsb, Skt);
                configure_row_pack_width(out_cur.get_cb_id(), 1);
                for (uint32_t vd = 0; vd < vDHt && kMatmuls; ++vd) {
                    blocked_matmul_and_pack<false, /*in1_stride=*/vDHt, /*out_num_cols=*/vDHt>(
                        cb_qk, cb_v, out_cur.get_cb_id(), row_base * Skt, vd, qg, vd, 1, qsb, Skt, KT_stride, true);
                }
                pack_to_unpack_sync();
                reconfig_data_format_srca(cb_qk);

                // ===== the flash combine with the earlier chunks (sparse_sdpa_compute.cpp:457-484) =====
                if (!is_first) {
                    exp_packthread_tile_init<EXP_APPROX_MODE>();
                    corr_cb.reserve_back(qsb);
                    sub_exp_first_col_blocks<false, scale_fp32>(max_prev.get_cb_id(), max_cur.get_cb_id(), cb_corr, qg, qsb);
                    corr_cb.push_back(qsb);
                    PACK((llk_pack_init<ckernel::PackMode::Default, false, false, false>(out_cur.get_cb_id(), dst_size)));
                    pack_reconfig_l1_acc(1);
                    salad_correct_fused<qsb, vDHt, dst_size>(out_prev.get_cb_id(), sum_prev.get_cb_id(), cb_corr, out_cur.get_cb_id(),
                                                             sum_cur.get_cb_id(), 0, qg, qg);
                    pack_reconfig_l1_acc(0);
                    corr_cb.pop_front(qsb);
                    out_prev.pop_front(qsb * vDHt);
                }
            }

            mask_cb.pop_front(Skt);
            if (!is_first) {
                max_prev.pop_front(Sqt);
                sum_prev.pop_front(Sqt);
            }
            sum_cur.push_back(Sqt);
            out_cur.push_back(Sqt * vDHt);
            if (is_last && partial) {
                // the split's partial segment: its unnormalized output, then its running max and sum, as they are, to the writer
                // (compute_common.hpp move_block: copy_tile and pack_tile, the input popped)
                reconfig_data_format_srca(out_cur.get_cb_id());
                pack_reconfig_data_format(cb_out);
                configure_single_tile_pack(cb_out);
                move_block<true>(out_cur.get_cb_id(), cb_out, Sqt * vDHt);
                pack_reconfig_data_format(cb_ml);
                configure_single_tile_pack(cb_ml);
                move_block<true>(max_cur.get_cb_id(), cb_ml, Sqt);
                move_block<true>(sum_cur.get_cb_id(), cb_ml, Sqt);
            } else if (is_last) {
                // out / sum -> cb_out_im (sparse_sdpa_compute.cpp:499-512), the writer's tiles
                normalize_row_streaming<false, vDHt, dst_size, cb_col_identity, cb_recip, cb_out, scale_fp32>(
                    sum_cur.get_cb_id(), out_cur.get_cb_id(), Sqt, max_cur.get_cb_id());
                max_cur.pop_front(Sqt);
            }
            qk_cb.pop_front(Sqt * KT_stride);
            k_in_cb.pop_front(Skt * DHt);
            v_in_cb.pop_front(Skt * vDHt);
            swap_cb(max_prev, max_cur);
            swap_cb(sum_prev, sum_cur);
            swap_cb(out_prev, out_cur);
        }
        q_in_cb.pop_front(Sqt * DHt);
    }
}
