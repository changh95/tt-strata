// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP3a slab QSA attention: the compute's probe bit 4 (timing only, kernels/qsa_compute.cpp): every page the reader and the
// writer exchange with the compute, consumed and produced in the full path's counts, without any math. Plain C++ over a circular-buffer
// type (tt-metal's CircularBuffer in the kernel; a counting model in tt/tests/slab_qsa_cb_harness.cpp, which walks every probe's CB
// traffic on the host) and a function reading the item's chunk count from cb_ctrl.
#pragma once

#include <stdint.h>

#include "qsa_cbs.hpp"

namespace slab {
namespace qsa {

// per item: cb_ctrl 1, cb_q QH x DHt, per chunk cb_kv_rm Skt x 32 (32 at a time, as the tilize takes them) and cb_mask Skt; then
// cb_out QH x vDHt to the writer
template <typename CB, uint32_t QH, uint32_t DHt, uint32_t vDHt, uint32_t Skt, typename ReadCtrl>
inline void pass_through(uint32_t items, ReadCtrl read_ctrl) {
    CB q_in_cb(cb_q), kv_cb(cb_kv_rm), mask_cb(cb_mask), ctrl_cb(cb_ctrl), out_cb(cb_out);
    for (uint32_t item = 0; item < items; ++item) {
        ctrl_cb.wait_front(1);
        const uint32_t num_chunks = read_ctrl();
        ctrl_cb.pop_front(1);
        q_in_cb.wait_front(QH * DHt);
        for (uint32_t chunk = 0; chunk < num_chunks; ++chunk) {
            for (uint32_t rt = 0; rt < Skt; ++rt) {
                kv_cb.wait_front(32);
                kv_cb.pop_front(32);
            }
            mask_cb.wait_front(Skt);
            mask_cb.pop_front(Skt);
        }
        out_cb.reserve_back(QH * vDHt);
        out_cb.push_back(QH * vDHt);
        q_in_cb.pop_front(QH * DHt);
    }
}

}  // namespace qsa
}  // namespace slab
