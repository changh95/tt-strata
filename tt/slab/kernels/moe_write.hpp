// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP1 slab MoE: the writers' NOC writes (docs/tt/prefill-rp1-slab-moe.md §17). Data-movement kernels only (moe_common.hpp
// stays plain C++ for the compute kernels). One switch:
//   two = false: noc_async_write on the writer's NOC, waited for with the plain barriers (version 0's path);
//   two = true:  piece i on the other NOC when i is odd, every packet under transaction id kTridWr on both NOCs, waited for with
//                transaction-id waits on both NOCs.
// Never a plain barrier on the other NOC. A plain wait compares the NOC's status counter with this RISC-V's own count of its requests
// (ncrisc_noc_reads_flushed, ncrisc_noc_nonposted_writes_sent / _flushed: tt_metal/hw/inc/internal/tt-1xx/blackhole/
// noc_nonblocking_api.h:599-601, :728-730, :750-752). The status counter is one per NOC and core: it counts both RISC-Vs' requests since
// reset. The firmware sets the RISC-V's count to it only for the kernel's own NOC (noc_local_state_init(NOC_INDEX):
// tt_metal/hw/firmware/src/tt-1xx/brisck.cc:66-68, ncrisck.cc:60-62; BRISC's firmware also only for noc_index, brisc.cc:602-609). On the
// other NOC the count is stale: an NCRISC kernel's counts start at zero (its own copies, ncrisck.cc:32-36), so its plain read barrier on
// NOC 0 never finishes (phase C's hang, incident 2026-12-04); a BRISC kernel's carry what earlier kernels left, so its plain write
// barrier on NOC 1 finishes only while no other RISC-V on the core has written on NOC 1 since the last sync (true in our runs so far,
// not after a demo op whose NCRISC writes on NOC 1).
// A transaction-id wait reads the NOC's outstanding count of that id alone (noc_nonblocking_api.h:754-762; NIU_MST_REQS_OUTSTANDING_ID
// and NIU_MST_WRITE_REQS_OUTGOING_ID, tt_metal/hw/inc/internal/tt-1xx/blackhole/noc/noc_parameters.h:107-108): zero when that id's
// requests are done, whatever happened before. The id must be the core's own: reads and writes share the outstanding counters, the
// readers use 1 and 2 (moe_read.hpp), the writers 3. At the end the write command buffers go back to id 0 (as the deepseek prefill
// combine's writer does, ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/combine/device/kernels/dataflow/writer_untilize.cpp:363).
// APIs (tt-metal pinned tree, tt_metal/hw/inc/api/dataflow/dataflow_api.h): noc_async_write (src, dst, size, noc), :876;
// noc_async_writes_flushed / noc_async_write_barrier, :1980 / :1951; noc_async_write_one_packet_with_trid, :2632-2643 (at most
// NOC_MAX_BURST_SIZE, 16 KB, noc_parameters.h:289-290); noc_async_write_barrier_with_trid, :2752; noc_async_write_flushed_with_trid,
// :2782; noc_async_write_set_trid, :2579; reset_noc_trid_barrier_counter, :2811; write_cmd_buf, tt_metal/hw/inc/internal/dataflow/
// dataflow_cmd_bufs.h:20-30.
#pragma once

#include "api/dataflow/dataflow_api.h"
#include "moe_common.hpp"

namespace slab {

constexpr uint32_t kTridWr = 3;       // the writers' transaction id (the readers': moe_read.hpp kTridW 1, kTridX 2)

template <bool two>
struct Writes {
    static FORCE_INLINE uint8_t other() { return noc_index == 0 ? 1 : 0; }

    // the NOC of piece i
    static FORCE_INLINE uint8_t noc(uint32_t i) {
        if constexpr (two) {
            return (i & 1) ? other() : noc_index;
        } else {
            return noc_index;
        }
    }

    // the writer's first call: our id starts from zero outstanding on both NOCs
    static FORCE_INLINE void begin() {
        if constexpr (two) {
            reset_noc_trid_barrier_counter(1u << kTridWr, noc_index);
            reset_noc_trid_barrier_counter(1u << kTridWr, other());
        }
    }

    // `bytes` from L1 `src` to `dst` (a NOC address made for NOC `n`); not waited for
    static FORCE_INLINE void write(uint32_t src, uint64_t dst, uint32_t bytes, uint8_t n) {
        if constexpr (two) {
            for (uint32_t off = 0; off < bytes; off += NOC_MAX_BURST_SIZE) {
                const uint32_t len = bytes - off < NOC_MAX_BURST_SIZE ? bytes - off : NOC_MAX_BURST_SIZE;
                noc_async_write_one_packet_with_trid(src + off, dst + off, len, kTridWr, write_cmd_buf, n);
            }
        } else {
            noc_async_write(src, dst, bytes, n);
        }
    }

    // the writes have left L1 (their source may be reused)
    static FORCE_INLINE void flushed() {
        if constexpr (two) {
            noc_async_write_flushed_with_trid(kTridWr, noc_index);
            noc_async_write_flushed_with_trid(kTridWr, other());
        } else {
            noc_async_writes_flushed();
        }
    }

    // the writer's last call: the writes have landed; the write command buffers carry no id for the next kernel
    static FORCE_INLINE void end() {
        if constexpr (two) {
            noc_async_write_barrier_with_trid(kTridWr, noc_index);
            noc_async_write_barrier_with_trid(kTridWr, other());
            noc_async_write_set_trid(0, noc_index);
            noc_async_write_set_trid(0, other());
        } else {
            noc_async_write_barrier();
        }
    }
};

}  // namespace slab
