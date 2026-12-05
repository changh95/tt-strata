// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 slab MoE on the column-split layout: the dispatch D' (docs/tt/prefill-rp1-slab-moe.md §20.4), the tables and work lists of
// tt/slab/moe_cs.py build_cs from the routing on the device; the algorithm in moe_cs_dispatch.hpp, checked word for word against
// build_cs on the host by tt/tests/test_slab_cs_dispatch.py. One data-movement kernel (RISCV_0, NOC 0) on 3 + 8 + K cores of each chip,
// K = R / kS: builders A', B', C (logical cores 0, 1, 2; runtime arg 0 = 0, 2, 3 as the packed dispatch's), the 8 prefix cores (3 .. 10,
// role 4, runtime arg 1 = p) and the K workers (11 .., role 1, runtime arg 1 = k). The core's NOC 0 carries only this kernel's reads and
// writes. Every chip builds the same lists (all pairs are local); the program is the same on every chip.
//   worker k (tokens [kS k, kS k + kS)): reads its routing rows, counts its pairs per expert (count_slice) and writes prefix core p the
//     counts of experts [64 p, 64 p + 64) (256 B, at P_SLICES + k * 256 of its L1), incrementing its slice semaphore. When its 8 base
//     slices are in (W_BASES, the base semaphore), it places its pairs (place_slice): the token-table pages, and the rows-table entries
//     [token, score bits, 0, 0] as one write per run of one expert's consecutive rows (split at a rows-table page, 32 rows).
//   prefix core p: when the K slices are in, prefix_range (its experts' totals, per worker the earlier workers' counts, its range's tiles)
//     and range_sums (its share of the A' / B' targets' sums); its range's tiles to every prefix core (P_TILES + p * 16, the tiles
//     semaphore); when the 8 are in, its first tiles after the earlier ranges' (first_tiles_range); first the builders A' and B' its
//     totals, first tiles and [sums, tiles] (B_TOTAL / B_FIRST + p * 256, B_SUMS + p * 32, the totals semaphore), then each worker k its
//     bases 32 first + earlier (256 B at W_BASES + p * 256, the bases semaphore).
//   builder A' / B': when the 8 ranges are in, the target from their sums, gate_up_units_at / down_units_at, sort_units_qkey (one
//     counting pass on a 256-bucket cost key), lpt_fast and pack_pages (every core's list page, packed, one flush), status [status,
//     gathered row tiles] at word 0 / 4 of the status page; builder C: combine units of 10 planes from R alone (no wait), the counting
//     sort by planes, lpt_fast, pack_pages, status at word 8.
// D'2 (after G2's D' run, 0.44 ms against today's 0.23): the builders were the critical path, each step bound by L1 latency at about 450
// units a phase. LPT's heap, the per-core counts, the pages' fill pointers and the prefix core's totals are RISC-local arrays (static:
// the kernel's .bss links into the core's 8 KB local data memory, tt_metal/hw/toolchain/main.ld DATA_START MEM_LOCAL_BASE, with the
// stack's minimum checked at link; as ttnn's masked_bincount reader keeps its counts, ttnn/cpp/ttnn/operations/experimental/
// deepseek_prefill/masked_bincount/device/kernels/reader_masked_bincount.cpp:138; the firmware's own data is 3.2 KB of the 8).
// Status and overflow as the packed dispatch (moe_dispatch.cpp): 1 done, 2 a phase's units overflowed the builder's buffer, 3 a list
// overflowed its page; on 2 or 3 every page of the phase says 0 units and the sticky count of the errors page grows (word 4 x phase).
// Marks (AICLK ticks of the core's wall clock) to the marks tensor at the end: builders pages 0 .. 2, prefix core p page 3 + p, worker k
// page 11 + k.
// APIs (tt-metal pinned tree): as moe_dispatch.cpp: get_semaphore, tt_metal/hw/inc/api/dataflow/dataflow_api.h:1691; noc_semaphore_wait,
// :2114; noc_semaphore_inc, :2437; noc_async_atomic_barrier, :2034; get_noc_addr(x, y, addr), tt_metal/hw/inc/internal/dataflow/
// dataflow_api_addrgen.h:209; InterleavedAddrGen, :281; noc_async_read / noc_async_write and their barriers, dataflow_api.h:547 / :876 /
// :1921 / :1951 / :1980; get_arg_val / get_common_arg_val, :148 / :168; get_write_ptr, :325; RISCV_DEBUG_REG_WALL_CLOCK_L,
// tt_metal/hw/inc/internal/tt-1xx/blackhole/tensix.h:228.
// Runtime args: 0 role (0, 2, 3 builders A', B', C; 1 a worker; 4 a prefix core), 1 the worker's or prefix core's index. Common runtime
// args: 0 R, 1 K, 2 the errors page, 3 ids, 4 scores (ROW_MAJOR [1, 1, R, 10], one page a row), 5 rows table, 6 token table, 7 8 9 the
// lists A' B' C, 10 status, 11 cores (list pages), 12 marks, then 11 + K pairs (x, y): the NOC coordinates of the dispatch cores in
// logical order (builders, prefix cores, workers).
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "moe_common.hpp"
#include "moe_cs_dispatch.hpp"

using namespace slab;
using namespace slab::cs_dispatch;
using dispatch::combine_units;
using dispatch::kMarkWords;
using dispatch::kMaxCores;
using dispatch::lpt_fast;
using dispatch::sort_combine;

constexpr uint32_t cb_scratch = 0;
constexpr uint32_t kS = get_named_compile_time_arg_val("tokens");       // tokens a worker: 32 or 64 (whole row tiles)
constexpr uint32_t kRouteRead = 32;                                    // bytes read of a routing row (its 20 B in a 64 B-aligned page)
constexpr uint32_t kBuilders = 3, kPrefix = kRanges, kFirstWorker = kBuilders + kPrefix;
constexpr uint32_t kMaxWorkers = 64;
constexpr uint32_t kCap = get_named_compile_time_arg_val("cap");
constexpr uint32_t kScratch = get_named_compile_time_arg_val("scratch_bytes");
constexpr uint32_t kMtB = get_named_compile_time_arg_val("mt_b");
constexpr bool kXL1 = get_named_compile_time_arg_val("x_src") != 0;
constexpr bool kWrValid = get_named_compile_time_arg_val("wr_valid") != 0;
constexpr uint32_t kSplitDen = get_named_compile_time_arg_val("split_den");
constexpr uint32_t list_bytes = get_named_compile_time_arg_val("list_bytes");
constexpr uint32_t sem_slices = 0, sem_tiles = 1, sem_bases = 2, sem_totals = 3;   // the program's semaphores (moe.py SlabMoeCs)
constexpr Rates kRates = {get_named_compile_time_arg_val("chip_bpns"), get_named_compile_time_arg_val("core_bpns"),
                          get_named_compile_time_arg_val("a_tile_ns"), get_named_compile_time_arg_val("b_tile_ns"),
                          get_named_compile_time_arg_val("unit_ns")};
static_assert(kS == 32 || kS == 64, "a worker takes 32 or 64 tokens");

// the scratch circular buffer (same address on every dispatch core): first the regions other cores write into (at the same offset on
// every core), then the role's own
constexpr uint32_t kSlice = kRangeExperts * 4;                         // 256 B: 64 counts, bases, totals or first tiles
constexpr uint32_t P_SLICES = 0;                                       // prefix core: the K workers' count slices
constexpr uint32_t P_TILES = P_SLICES + kMaxWorkers * kSlice;          // prefix core: the 8 ranges' tiles, 16 B each
constexpr uint32_t W_BASES = P_TILES + kPrefix * 16;                   // worker: its 8 base slices (its 512 bases in order)
constexpr uint32_t B_TOTAL = W_BASES + kPrefix * kSlice;               // builders A', B': the 512 totals
constexpr uint32_t B_FIRST = B_TOTAL + kPrefix * kSlice;               //   and the 512 first tiles
constexpr uint32_t B_SUMS = B_FIRST + kPrefix * kSlice;                //   and the 8 ranges' [a cost, a bytes, b cost, b bytes, tiles], 32 B
constexpr uint32_t kSumsBytes = 32;
constexpr uint32_t OWN = B_SUMS + kPrefix * kSumsBytes;
// worker
constexpr uint32_t W_IDX = OWN, W_SC = W_IDX + kS * 64, W_COUNTS = W_SC + kS * 64, W_START = W_COUNTS + kExperts * 4;
constexpr uint32_t W_TOK = W_START + kExperts * 4, W_ENT = W_TOK + kS * 64, W_ROWS = W_ENT + kS * kTopK * 16;
constexpr uint32_t W_MARKS = W_ROWS + kS * kTopK * 12, W_END = W_MARKS + kMarkWords * 4;
// prefix core
constexpr uint32_t Q_TOTALS = OWN, Q_BEFORE = Q_TOTALS + kSlice, Q_FIRST = Q_BEFORE + kMaxWorkers * kSlice;
constexpr uint32_t Q_OUT = Q_FIRST + kSlice, Q_TILE = Q_OUT + kMaxWorkers * kSlice, Q_SUMS = Q_TILE + 16, Q_MARKS = Q_SUMS + kSumsBytes;
constexpr uint32_t Q_END = Q_MARKS + kMarkWords * 4;
// builder
constexpr uint32_t L_PAGES = OWN, L_STATUS = L_PAGES + 2048, L_ERRORS = L_STATUS + 64, L_UNITS = L_ERRORS + 64;
constexpr uint32_t L_ORDER = L_UNITS + (kCap + 1) * sizeof(Unit), L_COREOF = L_ORDER + (kCap + kMaxCores + 256) * 4;
constexpr uint32_t L_SLOT = L_COREOF + (kCap + 256) * 4, L_SMALL = L_SLOT + (kCap + kMaxCores + 256) * 4;
constexpr uint32_t L_HEAP = (L_SMALL + 2 * (kMaxCores + 1) * 4 + 7) / 8 * 8, L_TILEMAX = L_HEAP + kMaxCores * 8;
constexpr uint32_t L_PACK = (L_TILEMAX + 64 * 4 + 63) / 64 * 64, L_MARKS = L_PACK + dispatch::kPackBytes, L_END = L_MARKS + kMarkWords * 4;
static_assert(sizeof(Unit) == 32, "a unit is 8 words");
static_assert(L_END <= kScratch && W_END <= kScratch && Q_END <= kScratch, "the scratch circular buffer is too small for the layouts");
static_assert(L_ERRORS % 64 == 0 && L_STATUS % 16 == 0 && W_BASES % 16 == 0 && B_TOTAL % 16 == 0, "16 B aligned regions");
static_assert(kMaxCores * 16 + kCap * 24 + kMaxCores * 4 <= dispatch::kPackBytes, "the packed region holds a phase's pages");

// steps of the marks (slab_check.py CS_DISPATCH_MARKS names them)
enum : uint32_t { kWStart, kWRouting, kWCounted, kWReported, kWBasesIn, kWPlaced, kWWritten, kWorkerMarks };
enum : uint32_t { kQStart, kQSlicesIn, kQPrefix, kQTilesIn, kQBuilders, kQSent, kPrefixMarks };
enum : uint32_t { kBStart, kBTotalsIn, kBUnits, kBSorted, kBAssigned, kBPages, kBEnd, kBuilderMarks };
static_assert(kWorkerMarks <= kMarkWords && kPrefixMarks <= kMarkWords && kBuilderMarks <= kMarkWords, "a marks page holds the steps");

// The RISC-local arrays (see the header comment): 1,024 + 516 + 512 + 256 B
static uint64_t local_heap[kMaxCores];
static uint32_t local_per_core[kMaxCores + 1];
static uint32_t local_fill[kMaxCores];
static uint32_t local_totals[kRangeExperts];

// The tables are built in L1 through plain pointers; a NOC write then reads them from L1. A compiler memory barrier keeps those stores
// before the NOC command (GCC's empty asm with a memory clobber; not a tt-metal API).
inline void stores_before_noc() { asm volatile("" ::: "memory"); }

inline uint32_t clock_now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

inline uint64_t core_addr(uint32_t c, uint32_t addr) {
    return get_noc_addr(get_common_arg_val<uint32_t>(13 + 2 * c), get_common_arg_val<uint32_t>(14 + 2 * c), addr);
}

inline void signal(uint32_t c, uint32_t sem) { noc_semaphore_inc(core_addr(c, get_semaphore(sem)), 1); }

inline void write_marks(const InterleavedAddrGen<true>& marks, uint32_t l1, uint32_t page) {
    stores_before_noc();
    noc_async_write(l1, marks.get_noc_addr(page), kMarkWords * 4);
    noc_async_write_barrier();
}

void worker(uint32_t k, uint32_t base, const InterleavedAddrGen<true>& marks) {
    const InterleavedAddrGen<true> ids{.bank_base_address = get_common_arg_val<uint32_t>(3), .page_size = kTopK * 2};
    const InterleavedAddrGen<true> scs{.bank_base_address = get_common_arg_val<uint32_t>(4), .page_size = kTopK * 2};
    const InterleavedAddrGen<true> rows{.bank_base_address = get_common_arg_val<uint32_t>(5), .page_size = kRowsWords * 4};
    const InterleavedAddrGen<true> toks{.bank_base_address = get_common_arg_val<uint32_t>(6), .page_size = 32 * kTokWords * 4};
    volatile tt_l1_ptr uint32_t* mk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + W_MARKS);
    for (uint32_t i = 0; i < kMarkWords; i++) {
        mk[i] = 0;
    }
    mk[kWStart] = clock_now();
    const uint32_t t0 = k * kS;
    for (uint32_t t = 0; t < kS; t++) {
        noc_async_read(ids.get_noc_addr(t0 + t), base + W_IDX + t * 64, kRouteRead);
        noc_async_read(scs.get_noc_addr(t0 + t), base + W_SC + t * 64, kRouteRead);
    }
    noc_async_read_barrier();
    mk[kWRouting] = clock_now();
    const uint16_t* idx = reinterpret_cast<const uint16_t*>(base + W_IDX);
    const uint16_t* sbits = reinterpret_cast<const uint16_t*>(base + W_SC);
    uint32_t* counts = reinterpret_cast<uint32_t*>(base + W_COUNTS);
    count_slice(idx, 32, kS, counts);
    mk[kWCounted] = clock_now();
    stores_before_noc();
    for (uint32_t p = 0; p < kPrefix; p++) {                            // prefix core p: experts [64 p, 64 p + 64)
        noc_async_write(base + W_COUNTS + p * kSlice, core_addr(kBuilders + p, base + P_SLICES + k * kSlice), kSlice);
    }
    noc_async_write_barrier();
    for (uint32_t p = 0; p < kPrefix; p++) {
        signal(kBuilders + p, sem_slices);
    }
    noc_async_atomic_barrier();
    mk[kWReported] = clock_now();

    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_bases)), kPrefix);
    mk[kWBasesIn] = clock_now();
    uint32_t* bases = reinterpret_cast<uint32_t*>(base + W_BASES);
    uint32_t* start = reinterpret_cast<uint32_t*>(base + W_START);
    for (uint32_t e = 0; e < kExperts; e++) {
        start[e] = bases[e];                                            // the first row of this worker's run of expert e
    }
    uint32_t* tok = reinterpret_cast<uint32_t*>(base + W_TOK);
    uint32_t* placed = reinterpret_cast<uint32_t*>(base + W_ROWS);
    const uint32_t n = place_slice(idx, sbits, 32, kS, t0, bases, placed, tok);
    // the entries grouped by expert: entry of row p at W_ENT + (offset of its expert's run + p - start[e]) * 16; counts become the
    // runs' offsets
    uint32_t off = 0;
    for (uint32_t e = 0; e < kExperts; e++) {
        const uint32_t c = counts[e];
        counts[e] = off;
        off += c;
    }
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t p = placed[3 * i], e = idx[(i / kTopK) * 32 + i % kTopK];
        volatile tt_l1_ptr uint32_t* ent =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + W_ENT + (counts[e] + p - start[e]) * 16);
        ent[0] = placed[3 * i + 1];
        ent[1] = placed[3 * i + 2];
        ent[2] = 0;
        ent[3] = 0;
    }
    mk[kWPlaced] = clock_now();
    stores_before_noc();
    for (uint32_t j = 0; j < kS / 32; j++) {
        noc_async_write(base + W_TOK + j * 2048, toks.get_noc_addr(t0 / 32 + j), 2048);
    }
    for (uint32_t e = 0; e < kExperts; e++) {                           // one write per run, split at a rows-table page (32 rows)
        uint32_t p = start[e];
        const uint32_t end = bases[e];                                  // (place_slice advanced the base past the run)
        uint32_t src = base + W_ENT + counts[e] * 16;
        while (p < end) {
            const uint32_t in_page = 32 - p % 32, len = end - p < in_page ? end - p : in_page;
            noc_async_write(src, rows.get_noc_addr(p / 32, (p % 32) * 16), len * 16);
            src += len * 16;
            p += len;
        }
    }
    noc_async_write_barrier();
    mk[kWWritten] = clock_now();
    write_marks(marks, base + W_MARKS, kFirstWorker + k);
}

void prefix(uint32_t p, uint32_t K, uint32_t base, const InterleavedAddrGen<true>& marks) {
    volatile tt_l1_ptr uint32_t* mk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + Q_MARKS);
    for (uint32_t i = 0; i < kMarkWords; i++) {
        mk[i] = 0;
    }
    mk[kQStart] = clock_now();
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_slices)), K);
    mk[kQSlicesIn] = clock_now();
    uint32_t* before = reinterpret_cast<uint32_t*>(base + Q_BEFORE);
    uint32_t* tile = reinterpret_cast<uint32_t*>(base + Q_TILE);
    tile[0] = prefix_range(reinterpret_cast<const uint32_t*>(base + P_SLICES), K, local_totals, before);
    tile[1] = tile[2] = tile[3] = 0;
    const Sums sums = range_sums(local_totals, kRangeExperts, kRates, kXL1, kMtB, kWrValid);
    uint32_t* sum_out = reinterpret_cast<uint32_t*>(base + Q_SUMS);
    sum_out[0] = sums.a_cost;
    sum_out[1] = sums.a_bytes;
    sum_out[2] = sums.b_cost;
    sum_out[3] = sums.b_bytes;
    sum_out[4] = tile[0];
    sum_out[5] = sum_out[6] = sum_out[7] = 0;
    uint32_t* totals = reinterpret_cast<uint32_t*>(base + Q_TOTALS);
    for (uint32_t i = 0; i < kRangeExperts; i++) {
        totals[i] = local_totals[i];
    }
    mk[kQPrefix] = clock_now();
    stores_before_noc();
    for (uint32_t q = 0; q < kPrefix; q++) {                            // its range's tiles to every prefix core, itself included
        noc_async_write(base + Q_TILE, core_addr(kBuilders + q, base + P_TILES + p * 16), 16);
    }
    noc_async_write_barrier();
    for (uint32_t q = 0; q < kPrefix; q++) {
        signal(kBuilders + q, sem_tiles);
    }
    noc_async_atomic_barrier();
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_tiles)), kPrefix);
    mk[kQTilesIn] = clock_now();
    uint32_t offset = 0;
    for (uint32_t q = 0; q < p; q++) {
        offset += reinterpret_cast<const uint32_t*>(base + P_TILES + q * 16)[0];
    }
    uint32_t* first = reinterpret_cast<uint32_t*>(base + Q_FIRST);
    first_tiles_range(local_totals, offset, first);
    stores_before_noc();
    for (uint32_t b = 0; b < 2; b++) {                                  // first the builders A' (core 0) and B' (core 1)
        noc_async_write(base + Q_TOTALS, core_addr(b, base + B_TOTAL + p * kSlice), kSlice);
        noc_async_write(base + Q_FIRST, core_addr(b, base + B_FIRST + p * kSlice), kSlice);
        noc_async_write(base + Q_SUMS, core_addr(b, base + B_SUMS + p * kSumsBytes), kSumsBytes);
    }
    noc_async_write_barrier();
    signal(0, sem_totals);
    signal(1, sem_totals);
    noc_async_atomic_barrier();
    mk[kQBuilders] = clock_now();
    uint32_t* out = reinterpret_cast<uint32_t*>(base + Q_OUT);
    for (uint32_t k = 0; k < K; k++) {
        for (uint32_t i = 0; i < kRangeExperts; i++) {
            out[k * kRangeExperts + i] = 32 * first[i] + before[k * kRangeExperts + i];
        }
    }
    stores_before_noc();
    for (uint32_t k = 0; k < K; k++) {
        noc_async_write(base + Q_OUT + k * kSlice, core_addr(kFirstWorker + k, base + W_BASES + p * kSlice), kSlice);
    }
    noc_async_write_barrier();
    for (uint32_t k = 0; k < K; k++) {
        signal(kFirstWorker + k, sem_bases);
    }
    noc_async_atomic_barrier();
    mk[kQSent] = clock_now();
    write_marks(marks, base + Q_MARKS, kBuilders + p);
}

void builder(uint32_t phase, uint32_t R, uint32_t base, const InterleavedAddrGen<true>& marks) {
    const uint32_t cores = get_common_arg_val<uint32_t>(11);
    volatile tt_l1_ptr uint32_t* mk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + L_MARKS);
    for (uint32_t i = 0; i < kMarkWords; i++) {
        mk[i] = 0;
    }
    mk[kBStart] = clock_now();
    const uint32_t* total = reinterpret_cast<const uint32_t*>(base + B_TOTAL);
    const uint32_t* first = reinterpret_cast<const uint32_t*>(base + B_FIRST);
    uint32_t tiles = 0, sum_cost = 0, sum_bytes = 0;
    if (phase < 2) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_totals)), kPrefix);
        for (uint32_t q = 0; q < kPrefix; q++) {                        // the 8 ranges' sums (integer: exact in any order)
            const uint32_t* s = reinterpret_cast<const uint32_t*>(base + B_SUMS + q * kSumsBytes);
            sum_cost += s[2 * phase];
            sum_bytes += s[2 * phase + 1];
            tiles += s[4];
        }
    }
    mk[kBTotalsIn] = clock_now();
    Unit* units = reinterpret_cast<Unit*>(base + L_UNITS);
    uint32_t* order = reinterpret_cast<uint32_t*>(base + L_ORDER);
    uint32_t* core_of = reinterpret_cast<uint32_t*>(base + L_COREOF);
    uint32_t* slot = reinterpret_cast<uint32_t*>(base + L_SLOT);
    uint32_t* at = reinterpret_cast<uint32_t*>(base + L_SMALL);
    uint32_t status = 1;
    uint32_t n;
    if (phase == 0) {
        n = gate_up_units_at(total, first, phase_target(sum_cost, sum_bytes, cores, kRates, kSplitDen), kRates, kXL1, units, kCap);
    } else if (phase == 1) {
        n = down_units_at(total, first, phase_target(sum_cost, sum_bytes, cores, kRates, kSplitDen), kRates, kMtB, kWrValid, units, kCap);
    } else {
        uint32_t* tile_max = reinterpret_cast<uint32_t*>(base + L_TILEMAX);
        for (uint32_t rt = 0; rt < R / 32; rt++) {
            tile_max[rt] = kTopK;                                       // every token has its 10 slots
        }
        n = combine_units(tile_max, R / 32, kRates, units, kCap);
    }
    if (n > kCap) {
        status = 2;
        n = 0;
    }
    mk[kBUnits] = clock_now();
    if (phase == 2) {
        sort_combine(units, n, order, slot);
    } else {
        sort_units_qkey(units, n, order, slot);
    }
    mk[kBSorted] = clock_now();
    lpt_fast(units, order, n, cores, core_of, local_per_core, local_heap);
    mk[kBAssigned] = clock_now();

    const InterleavedAddrGen<true> lists{.bank_base_address = get_common_arg_val<uint32_t>(7 + phase), .page_size = list_bytes};
    uint32_t* pack = reinterpret_cast<uint32_t*>(base + L_PACK);
    if (status == 1 && !pack_pages(units, order, core_of, local_per_core, n, cores, list_bytes / 4, at, local_fill, pack)) {
        status = 3;
    }
    if (status == 1) {
        stores_before_noc();
        for (uint32_t c = 0; c < cores; c++) {
            noc_async_write(base + L_PACK + at[c] * 4, lists.get_noc_addr(c), (at[c + 1] - at[c]) * 4);
        }
        noc_async_write_barrier();
    }
    if (status != 1) {
        uint32_t* zero = reinterpret_cast<uint32_t*>(base + L_PAGES);
        for (uint32_t j = 0; j < 4; j++) {
            zero[j] = 0;
        }
        stores_before_noc();
        for (uint32_t c = 0; c < cores; c++) {
            noc_async_write(base + L_PAGES, lists.get_noc_addr(c), 16);
        }
        noc_async_write_barrier();
    }
    mk[kBPages] = clock_now();
    const InterleavedAddrGen<true> stat{.bank_base_address = get_common_arg_val<uint32_t>(10), .page_size = 64};
    uint32_t* st = reinterpret_cast<uint32_t*>(base + L_STATUS);
    st[0] = status;
    st[1] = tiles;
    st[2] = st[3] = 0;
    stores_before_noc();
    noc_async_write(base + L_STATUS, stat.get_noc_addr(0, phase * 16), 16);
    noc_async_write_barrier();
    if (status != 1) {
        const InterleavedAddrGen<true> errs{.bank_base_address = get_common_arg_val<uint32_t>(2), .page_size = 64};
        noc_async_read(errs.get_noc_addr(0), base + L_ERRORS, 64);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* er = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + L_ERRORS);
        er[4 * phase] = er[4 * phase] + 1;
        er[4 * phase + 1] = status;
        stores_before_noc();
        noc_async_write(base + L_ERRORS + phase * 16, errs.get_noc_addr(0, phase * 16), 16);
        noc_async_write_barrier();
    }
    mk[kBEnd] = clock_now();
    write_marks(marks, base + L_MARKS, phase);
}

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0), index = get_arg_val<uint32_t>(1);
    const uint32_t R = get_common_arg_val<uint32_t>(0), K = get_common_arg_val<uint32_t>(1);
    const InterleavedAddrGen<true> marks{.bank_base_address = get_common_arg_val<uint32_t>(12), .page_size = kMarkWords * 4};
    const uint32_t base = get_write_ptr(cb_scratch);
    if (role == 1) {
        worker(index, base, marks);
    } else if (role == 4) {
        prefix(index, K, base, marks);
    } else {
        builder(role == 0 ? 0 : role - 1, R, base, marks);
    }
}
