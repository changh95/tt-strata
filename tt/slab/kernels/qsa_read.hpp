// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP3a slab QSA attention: the reader's K/V gather over both NOCs, one transaction id per 32-row group of a chunk, so each
// group can go to the compute as soon as it has landed (kernels/qsa_reader.cpp). Data-movement kernels only. A wait on either NOC is
// per id (a plain barrier on the other NOC never finishes: docs/tt/prefill-rp1-slab-moe.md §17, incident 2026-12-04); plain reads in
// between (the index rows, Q) go with id 0 on the reader's own NOC.
// The ids are kTrid0 .. kTrid0 + Skt - 1 (the MoE kernels use 1, 2 and 3, moe_read.hpp / moe_write.hpp; ids go to 15,
// NOC_MAX_TRANSACTION_ID, tt_metal/hw/inc/internal/tt-1xx/blackhole/noc/noc_parameters.h:15). A group puts 16 reads on each NOC under
// its id, far under the id's 255-deep counter (:16) and tt-metal's own 128 (noc_nonblocking_api.h:1383).
// APIs (tt-metal pinned tree, tt_metal/hw/inc/api/dataflow/dataflow_api.h): noc_async_read (src, dst, size, noc) :547;
// noc_async_read_set_trid :2558 (it waits for the command buffer, noc_nonblocking_api.h:1408-1414); noc_async_read_barrier_with_trid
// :2602; reset_noc_trid_barrier_counter :2811.
#pragma once

#include "api/dataflow/dataflow_api.h"

namespace slab {
namespace qsa {

template <uint32_t Skt>
struct GroupReads {
    static constexpr uint32_t kTrid0 = 4;
    static_assert(kTrid0 + Skt - 1 <= 15, "one transaction id per 32-row group (Skt <= 8; tt/slab/qsa.py refuses more)");

    static FORCE_INLINE uint8_t other() { return noc_index == 0 ? 1 : 0; }

    static FORCE_INLINE void tag(uint32_t trid) {
        noc_async_read_set_trid(trid, noc_index);
        noc_async_read_set_trid(trid, other());
    }

    // the reader's first call: id 0 on the read command buffers, ours with nothing outstanding on either NOC
    static FORCE_INLINE void begin() {
        tag(0);
        reset_noc_trid_barrier_counter(((1u << Skt) - 1) << kTrid0, noc_index);
        reset_noc_trid_barrier_counter(((1u << Skt) - 1) << kTrid0, other());
    }

    // the next reads are group g's
    static FORCE_INLINE void group(uint32_t g) { tag(kTrid0 + g); }

    // the NOC of read k: odd ones on the other NOC
    static FORCE_INLINE uint8_t noc(uint32_t k) { return (k & 1) ? other() : noc_index; }

    static FORCE_INLINE void read(uint64_t src, uint32_t dst, uint32_t bytes, uint8_t n) { noc_async_read(src, dst, bytes, n); }

    // after a chunk's reads are issued: id 0 again, for the plain reads that may follow
    static FORCE_INLINE void issued() { tag(0); }

    // group g has landed, on both NOCs
    static FORCE_INLINE void wait(uint32_t g) {
        noc_async_read_barrier_with_trid(kTrid0 + g, noc_index);
        noc_async_read_barrier_with_trid(kTrid0 + g, other());
    }
};

}  // namespace qsa
}  // namespace slab
