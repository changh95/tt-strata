// SPDX-License-Identifier: Apache-2.0
// tt-strata qsa.slab option 2, the split's merge program, compute (docs/tt/prefill-rp3-qsa.md §9): one query tile's partial segments
// (the attend program's unnormalized flash states, qsa_compute.cpp split 1) into its attention rows. With m_s, l_s, O_s a segment's
// running max (a first-column vector a head), running sum (the row sums' tile, as the attend compute keeps it) and unnormalized output:
//   m = max_s m_s;  c_s = exp((m_s - m) * scale);  l = sum_s l_s c_s;  O = sum_s O_s c_s;  out = O / rowsum(l)
// the flash combine the attend compute applies between its chunks (sub_exp_first_col_blocks, salad_correct_fused: the corrected
// segments accumulated in the packer, L1 accumulation from the second segment on) and its normalization (normalize_row_streaming),
// with every segment corrected once, against the tile's overall max, in the order of the chunks. The control page (cb_ctrl, word 0)
// is the segment count; 0: the tile was held whole, nothing to do.
// tt-metal helpers (pinned tree; ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/): compute_common.hpp max_block_inplace
// :51, move_block :857; compute_streaming.hpp configure_single_tile_pack :337, sub_exp_first_col_blocks, salad_correct_fused,
// normalize_row_streaming (as qsa_compute.cpp calls them). tt_metal/hw/inc/api/compute/: compute_kernel_hw_startup
// compute_kernel_hw_startup.h:113, read_tile_value cb_api.h:202.
// Named compile-time args: QH, vDHt, qsb, scale_fp32. No runtime args.
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
constexpr bool EXP_APPROX_MODE = false;
#include "ttnn/operations/transformer/sdpa/device/kernels/compute/compute_common.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/compute/compute_streaming.hpp"
#include "api/dataflow/circular_buffer.h"
#include "api/tile_constants.h"
#include "qsa_cbs.hpp"

using namespace slab::qsa;

constexpr uint32_t QH = get_named_compile_time_arg_val("QH");
constexpr uint32_t vDHt = get_named_compile_time_arg_val("vDHt");
constexpr uint32_t qsb = get_named_compile_time_arg_val("qsb");
constexpr uint32_t scale_fp32 = get_named_compile_time_arg_val("scale_fp32");
constexpr uint32_t Sqt = QH;
constexpr uint32_t q_groups = Sqt / qsb;
constexpr uint32_t dst_size = compute_kernel_lib::DEST_AUTO_LIMIT;
static_assert(Sqt % qsb == 0 && qsb <= dst_size, "qsb divides the heads and fits DEST");

void kernel_main() {
    CircularBuffer ctrl_cb(cb_ctrl), m_in(cb_m_in), l_in(cb_l_in), o_in(cb_o_in), m_acc(cb_m_acc), sum_acc(cb_sum_acc),
        out_acc(cb_out_acc), corr_cb(cb_corr);
    compute_kernel_hw_startup(cb_m_in, cb_m_acc);
    ctrl_cb.wait_front(1);
    const uint32_t segs = ckernel::read_tile_value(cb_ctrl, 0, 0);
    ctrl_cb.pop_front(1);
    if (segs == 0) {
        return;
    }

    // pass 1: the tile's max, head by head (cb_m_acc holds exactly QH tiles: max_block_inplace packs over them)
    reconfig_data_format_srca(cb_m_in);
    pack_reconfig_data_format(cb_m_acc);
    configure_single_tile_pack(cb_m_acc);
    move_block<true>(cb_m_in, cb_m_acc, Sqt);
    for (uint32_t s = 1; s < segs; ++s) {
        max_block_inplace<Sqt>(cb_m_acc, cb_m_in);
        m_in.pop_front(Sqt);
    }

    // pass 2: every segment corrected against the tile's max and summed into the accumulators (written in place, pushed at the end)
    out_acc.reserve_back(Sqt * vDHt);
    sum_acc.reserve_back(Sqt);
    for (uint32_t s = 0; s < segs; ++s) {
        for (uint32_t qg = 0; qg < q_groups; ++qg) {
            exp_packthread_tile_init<EXP_APPROX_MODE>();
            corr_cb.reserve_back(qsb);
            sub_exp_first_col_blocks<false, scale_fp32>(cb_m_in, cb_m_acc, cb_corr, qg, qsb);
            corr_cb.push_back(qsb);
            PACK((llk_pack_init<ckernel::PackMode::Default, false, false, false>(cb_out_acc, dst_size)));
            pack_reconfig_l1_acc(s > 0 ? 1 : 0);
            salad_correct_fused<qsb, vDHt, dst_size>(cb_o_in, cb_l_in, cb_corr, cb_out_acc, cb_sum_acc, 0, qg, qg);
            pack_reconfig_l1_acc(0);
            corr_cb.pop_front(qsb);
            o_in.pop_front(qsb * vDHt);
        }
        m_in.pop_front(Sqt);
        l_in.pop_front(Sqt);
    }
    out_acc.push_back(Sqt * vDHt);
    sum_acc.push_back(Sqt);

    // out / rowsum(sum) -> cb_out, the writer's tiles (as the attend compute normalizes a whole tile)
    normalize_row_streaming<false, vDHt, dst_size, cb_col_identity, cb_recip, cb_out, scale_fp32>(cb_sum_acc, cb_out_acc, Sqt, cb_m_acc);
    m_acc.pop_front(Sqt);
}
