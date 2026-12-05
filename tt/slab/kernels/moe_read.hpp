// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP1 slab MoE: the DRAM read paths of the phase A and B readers (docs/tt/prefill-rp1-slab-moe.md §12). Data-movement
// kernels only (moe_common.hpp stays plain C++ for the compute kernels). Two named compile-time args choose the path:
//   rd_mode 0: noc_async_read per block (tt-metal cuts it into NOC_MAX_BURST_SIZE packets) on the reader's NOC; one barrier per strip,
//              which waits for the activations too (version 0's path);
//   rd_mode 1: one-packet reads of rd_pkt bytes with a preset state on the reader's NOC, the weights under transaction id kTridW and the
//              activations under kTridX, so a unit's first strip stays in flight while its activations are read;
//   rd_mode 2: as 1, the packets alternating between NOC 0 and NOC 1: two DRAM endpoints per bank (the soc descriptor's views,
//              tt_metal/soc_descriptors/blackhole_140_arch.yaml:11-36) and both NOCs' links, as the resident's streamers read
//              (tt/resident/qwen36_resident/kernels/streamer_reader.cpp MoeStream, about 53 GB/s per bank from one core). Then no other
//              kernel on the core may issue NOC reads (incident 2026-12-03 (3): the barriers count per NOC and per core): the A and B
//              writers issue none.
// The transaction ids also keep our barriers apart from anything else: a trid barrier counts only its id's outstanding requests
// (ncrisc_noc_read_with_transaction_id_flushed, tt_metal/hw/inc/internal/tt-1xx/blackhole/noc_nonblocking_api.h:603-605). Reads on the
// other NOC are only ever waited for that way: the plain barrier there never finishes (moe_write.hpp says why; incident 2026-12-04).
// RowReads (below): phase C's row reads, one NOC or both.
// APIs (tt-metal pinned tree, tt_metal/hw/inc/api/dataflow/dataflow_api.h): noc_async_read (src, dst, size, noc), :547;
// noc_async_read_one_packet_set_state, :575-578; noc_async_read_one_packet_with_state_with_trid, :2534; noc_async_read_set_trid, :2558;
// noc_async_read_barrier_with_trid, :2602; noc_async_read_barrier (noc), :1921; reset_noc_trid_barrier_counter, :2811;
// get_noc_addr_from_bank_id<true> (bank, addr, noc), tt_metal/hw/inc/internal/dataflow/dataflow_api_addrgen.h:516; NOC_MAX_BURST_SIZE
// 16 KB, tt_metal/hw/inc/internal/tt-1xx/blackhole/noc/noc_parameters.h:289-290.
#pragma once

#include "api/dataflow/dataflow_api.h"
#include "moe_common.hpp"

namespace slab {

constexpr uint32_t kTridW = 1, kTridX = 2;

// unit: the size every weights() run is a multiple of (the packed layout's 23,040 B block; the column-split layout's 57,600 B W01 piece
// or 28,800 B W2 piece, moe_common.hpp kCs*): one-packet reads cover a run exactly, never past it.
template <uint32_t mode, uint32_t pkt, uint32_t unit = kBlockBytes>
struct Reads {
    static_assert(mode <= 2, "rd_mode is 0, 1 or 2");
    static_assert(mode == 0 || (pkt > 0 && pkt <= NOC_MAX_BURST_SIZE && unit % pkt == 0),
                  "rd_pkt: one NOC packet at most, and a divisor of the weights' run (unit)");

    static FORCE_INLINE uint8_t other() { return noc_index == 0 ? 1 : 0; }

    // the reader's first call: no transaction id on the read command buffers, and ours start from zero outstanding
    static FORCE_INLINE void begin() {
        tag(0);
        if constexpr (mode != 0) {
            reset_noc_trid_barrier_counter((1u << kTridW) | (1u << kTridX), noc_index);
            if constexpr (mode == 2) {
                reset_noc_trid_barrier_counter((1u << kTridW) | (1u << kTridX), other());
            }
        }
    }

    // the read command buffers' transaction id (0 = none, before plain reads and at the end)
    static FORCE_INLINE void tag(uint32_t trid) {
        if constexpr (mode != 0) {
            noc_async_read_set_trid(trid, noc_index);
            if constexpr (mode == 2) {
                noc_async_read_set_trid(trid, other());
            }
        }
    }

    // one contiguous weights run of `bytes` from DRAM bank `bank` at `addr` into L1 `dst`; not waited for
    static FORCE_INLINE void weights(uint32_t bank, uint32_t addr, uint32_t dst, uint32_t bytes) {
        if constexpr (mode == 0) {
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, addr), dst, bytes);
        } else {
            const uint8_t n0 = noc_index;
            const uint64_t b0 = get_noc_addr_from_bank_id<true>(bank, addr, n0);
            noc_async_read_one_packet_set_state(b0, pkt, 0, n0);
            noc_async_read_set_trid(kTridW, n0);
            if constexpr (mode == 1) {
                for (uint32_t off = 0; off < bytes; off += pkt) {
                    noc_async_read_one_packet_with_state_with_trid((uint32_t)b0, off, dst + off, kTridW, n0);
                }
            } else {
                const uint8_t n1 = other();
                const uint64_t b1 = get_noc_addr_from_bank_id<true>(bank, addr, n1);
                noc_async_read_one_packet_set_state(b1, pkt, 0, n1);
                noc_async_read_set_trid(kTridW, n1);
                for (uint32_t off = 0, p = 0; off < bytes; off += pkt, p++) {
                    if (p & 1) {
                        noc_async_read_one_packet_with_state_with_trid((uint32_t)b1, off, dst + off, kTridW, n1);
                    } else {
                        noc_async_read_one_packet_with_state_with_trid((uint32_t)b0, off, dst + off, kTridW, n0);
                    }
                }
            }
        }
    }

    static FORCE_INLINE void weights_wait() {
        if constexpr (mode == 0) {
            noc_async_read_barrier();
        } else {
            noc_async_read_barrier_with_trid(kTridW, noc_index);
            if constexpr (mode == 2) {
                noc_async_read_barrier_with_trid(kTridW, other());
            }
        }
    }

    // activation pieces (x rows in A, a tiles in B): act_begin, then act(i, ...) for piece i (mode 2: even pieces on the reader's NOC,
    // odd ones on the other), then act_wait
    static FORCE_INLINE void act_begin() { tag(kTridX); }

    static FORCE_INLINE uint8_t act_noc(uint32_t i) {
        if constexpr (mode == 2) {
            return (i & 1) ? other() : noc_index;
        } else {
            return noc_index;
        }
    }

    static FORCE_INLINE void act(uint64_t src, uint32_t dst, uint32_t bytes, uint8_t noc) { noc_async_read(src, dst, bytes, noc); }

    static FORCE_INLINE void act_wait() {
        if constexpr (mode == 0) {
            noc_async_read_barrier();
        } else {
            noc_async_read_barrier_with_trid(kTridX, noc_index);
            if constexpr (mode == 2) {
                noc_async_read_barrier_with_trid(kTridX, other());
            }
        }
    }

    // before plain reads (tables, lists) and at the reader's end
    static FORCE_INLINE void end() { tag(0); }
};

// Phase C's row reads. two = false: noc_async_read on the reader's NOC, waited for with the plain barrier (version 0's path). two = true:
// read i on the other NOC when i is odd, all under transaction id kTridX, waited for with transaction-id barriers on both NOCs. Plain
// reads in between (the token table) go on the reader's NOC with id 0 and the plain barrier.
template <bool two>
struct RowReads {
    static FORCE_INLINE uint8_t other() { return noc_index == 0 ? 1 : 0; }

    static FORCE_INLINE void tag(uint32_t trid) {
        if constexpr (two) {
            noc_async_read_set_trid(trid, noc_index);
            noc_async_read_set_trid(trid, other());
        }
    }

    // the reader's first call: no id on the read command buffers, and ours starts from zero outstanding on both NOCs
    static FORCE_INLINE void begin() {
        if constexpr (two) {
            tag(0);
            reset_noc_trid_barrier_counter(1u << kTridX, noc_index);
            reset_noc_trid_barrier_counter(1u << kTridX, other());
        }
    }

    // the NOC of read i
    static FORCE_INLINE uint8_t noc(uint32_t i) {
        if constexpr (two) {
            return (i & 1) ? other() : noc_index;
        } else {
            return noc_index;
        }
    }

    // a batch of reads: start, read (src made for NOC n) ..., wait
    static FORCE_INLINE void start() { tag(kTridX); }

    static FORCE_INLINE void read(uint64_t src, uint32_t dst, uint32_t bytes, uint8_t n) { noc_async_read(src, dst, bytes, n); }

    static FORCE_INLINE void wait() {
        if constexpr (two) {
            noc_async_read_barrier_with_trid(kTridX, noc_index);
            noc_async_read_barrier_with_trid(kTridX, other());
            tag(0);
        } else {
            noc_async_read_barrier();
        }
    }
};

}  // namespace slab
