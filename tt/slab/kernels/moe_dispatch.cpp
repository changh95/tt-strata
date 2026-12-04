// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP1 slab MoE, phase 0 (dispatch): the tables and work lists of tt/slab/moe_work.py `build`, from the routing on the device
// (the algorithm: moe_dispatch.hpp, checked on the host against moe_work.build by tt/tests/test_slab_dispatch.py). One data-movement
// kernel (RISCV_0, NOC 0) on 3 + K cores of each chip, K = R / 128: three builders (A, B, C: logical cores 0, 1, 2) and K workers; the
// core's NOC 0 carries only this kernel's reads and writes. Version 2 (docs/tt/prefill-rp1-slab-moe.md §15), after the marks of version 1
// put the leader at 644 us of the 0.65 ms, spread over every step:
//   worker k (tokens [128 k, 128 k + 128)): reads its tokens' routing rows (ids, scores), counts its local pairs per expert and the largest
//     local slot count per row tile, and writes that report into every dispatch core's L1 (the same offset on all), incrementing each one's
//     semaphore. When all K reports are in, it takes its own bases (where its rows of each expert start: the experts' first gathered row
//     tiles, from the totals, and the earlier workers' counts) and places its pairs: a 16 B rows-table entry [token, score bits, 0, 0] per
//     pair, written to DRAM at row p, and its 4 token-table pages.
//   builder A, B: when all K reports are in, the totals and first tiles, then its phase's units (phase_units), sorted (radix), assigned
//     (lpt_fast), and every core's list page; builder C: the row tiles' largest slot counts, the combine units, sorted by planes
//     (sort_combine), assigned and written. The three run in parallel; nothing waits for a leader.
// Status: builder A writes [status, gathered row tiles] at word 0 of the status page, B its status at word 4, C at word 8: 1 done; 2 the
// phase's units overflowed the builder's buffer; 3 a core's list overflowed its page. On 2 or 3 that phase's list pages all say 0 units
// (its phase does nothing rather than read a wrong list), and the builder adds 1 to its phase's count in the errors page (word 4 x phase;
// word 4 x phase + 1 the last bad status). Only that builder writes those 16 B and nothing resets them on the device: the counts are sticky
// over every call since the tables were zeroed, so the host can read them once per prefill (tt/slab/moe.py check_overflows; docs §19).
// Speed switches (named compile-time args, 1 by default; 0 = the earlier way, for the variant matrix): dsort, A's and B's units by the
// radix sort instead of heapsort; dcost, phase_units' costs through a table; dpack, a phase's list pages packed into one region and written
// with one flush; dlpt, lpt_fast (packed heap keys, the first `cores` units placed directly) instead of lpt, and C's counting sort by planes
// instead of the radix sort.
// Marks: every core keeps the wall clock (RISCV_DEBUG_REG_WALL_CLOCK_L, tt_metal/hw/inc/internal/tt-1xx/blackhole/tensix.h:228; AICLK
// ticks) at its steps and writes them to its page of the marks tensor at its end: builders A, B, C pages 0, 1, 2 (kBuilderMarks), worker k
// page 3 + k (kWorkerMarks); tt/tools/slab_check.py reports them per step.
// APIs (tt-metal pinned tree): get_semaphore, tt_metal/hw/inc/api/dataflow/dataflow_api.h:1691; noc_semaphore_wait, :2114;
// noc_semaphore_inc, :2437; noc_async_atomic_barrier, :2034; get_noc_addr(x, y, addr), tt_metal/hw/inc/internal/dataflow/
// dataflow_api_addrgen.h:209; InterleavedAddrGen, :281; noc_async_read / noc_async_write and their barriers, dataflow_api.h:547 / :876 /
// :1921 / :1951 / :1980; get_arg_val / get_common_arg_val, :148 / :168; get_write_ptr, :325.
// Runtime args: 0 role (0, 2, 3 the builders A, B, C; 1 a worker), 1 the worker's index. Common runtime args (per chip): 0 chip, 1 R, 2 K,
// 3 errors page, 4 unused, 5 ids, 6 scores (ROW_MAJOR [1, 1, R, 10], one page per row), 7 rows table, 8 token table, 9 10 11 the lists A B C, 12 status,
// 13 cores (list pages), 14 marks, then 3 + K pairs (x, y): the NOC coordinates of every dispatch core, builders first.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "moe_common.hpp"
#include "moe_dispatch.hpp"

using namespace slab;
using namespace slab::dispatch;

constexpr uint32_t cb_scratch = 0;
constexpr uint32_t kS = 128;                                  // tokens per worker (4 row tiles)
constexpr uint32_t kRouteRead = 32;                           // bytes read of a routing row (its 20 B in a 64 B-aligned page)
constexpr uint32_t kBuilders = 3;
constexpr uint32_t kCap = get_named_compile_time_arg_val("cap");
constexpr uint32_t kScratch = get_named_compile_time_arg_val("scratch_bytes");
constexpr bool kRadix = get_named_compile_time_arg_val("dsort") != 0;
constexpr bool kTable = get_named_compile_time_arg_val("dcost") != 0;
constexpr bool kPack = get_named_compile_time_arg_val("dpack") != 0;
constexpr bool kFastLpt = get_named_compile_time_arg_val("dlpt") != 0;
constexpr uint32_t mt_a = get_named_compile_time_arg_val("mt_a");
constexpr uint32_t mt_b = get_named_compile_time_arg_val("mt_b");
constexpr uint32_t list_bytes = get_named_compile_time_arg_val("list_bytes");
constexpr uint32_t sem_reports = get_named_compile_time_arg_val("sem_reports");
constexpr Rates kRates = {get_named_compile_time_arg_val("chip_bpns"), get_named_compile_time_arg_val("core_bpns"),
                          get_named_compile_time_arg_val("a_tile_ns"), get_named_compile_time_arg_val("b_tile_ns"),
                          get_named_compile_time_arg_val("unit_ns")};

// the scratch circular buffer (same address on every dispatch core): the reports at the same offset on every core, then the worker's
// layout or the builder's
constexpr uint32_t R_REPORTS = 0, R_END = kReportsEnd;           // (moe_dispatch.hpp: kMaxWorkers reports of kReportBytes)
constexpr uint32_t W_IDX = R_END, W_SC = W_IDX + kS * 64, W_REPORT = W_SC + kS * 64, W_TOTAL = W_REPORT + kReportBytes;
constexpr uint32_t W_FIRST = W_TOTAL + 512, W_BASES = W_FIRST + 512, W_TOK = W_BASES + 512, W_ENT = W_TOK + kS * 64;
constexpr uint32_t W_ROWS = W_ENT + kS * kTopK * 16, W_MARKS = W_ROWS + kS * kTopK * 12, W_END = W_MARKS + kMarkWords * 4;
using LY = BuilderLayout<kCap>;                                // the builder's regions (moe_dispatch.hpp, shared with the host harness)
constexpr uint32_t L_TOTAL = LY::total, L_FIRST = LY::first, L_TILEMAX = LY::tile_max, L_PAGES = LY::pages, L_STATUS = LY::status;
constexpr uint32_t L_ERRORS = LY::errors, L_UNITS = LY::units, L_ORDER = LY::order, L_COREOF = LY::core_of, L_SLOT = LY::slot;
constexpr uint32_t L_SMALL = LY::small, L_HEAP = LY::heap, L_TABLE = LY::table, L_PACK = LY::pack, L_MARKS = LY::marks, L_END = LY::end;
static_assert(L_END <= kScratch && W_END <= kScratch, "the scratch circular buffer is too small for the layouts");
static_assert(kMaxCores <= 256, "lpt_fast packs the core into a byte");

// steps of the marks (slab_check.py DISPATCH_MARKS names them)
enum : uint32_t { kWStart, kWRouting, kWCounted, kWReported, kWReportsIn, kWBases, kWPlaced, kWWritten, kWorkerMarks };
enum : uint32_t { kBStart, kBReports, kBTotals, kBUnits, kBSorted, kBAssigned, kBPages, kBEnd, kBuilderMarks };
static_assert(kWorkerMarks <= kMarkWords && kBuilderMarks <= kMarkWords, "a marks page holds the steps");

// The tables are built in L1 through plain pointers; a NOC write then reads them from L1. A compiler memory barrier keeps those stores
// before the NOC command (GCC's empty asm with a memory clobber; not a tt-metal API).
inline void stores_before_noc() { asm volatile("" ::: "memory"); }

inline uint32_t clock_now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

// the K reports -> per-expert totals (and, for a worker, the earlier workers' sums: `earlier` counts reports 0 .. upto - 1)
inline void sum_reports(uint32_t base, uint32_t K, uint32_t upto, uint32_t* total, uint32_t* earlier) {
    for (uint32_t e = 0; e < kExperts; e++) {
        total[e] = 0;
    }
    for (uint32_t w = 0; w < K; w++) {
        const uint32_t* rep = reinterpret_cast<const uint32_t*>(base + R_REPORTS + w * kReportBytes);
        if (earlier != nullptr && w == upto) {
            for (uint32_t e = 0; e < kExperts; e++) {
                earlier[e] = total[e];
            }
        }
        for (uint32_t e = 0; e < kExperts; e++) {
            total[e] += rep[e];
        }
    }
}

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0), k = get_arg_val<uint32_t>(1);
    const uint32_t chip = get_common_arg_val<uint32_t>(0), R = get_common_arg_val<uint32_t>(1), K = get_common_arg_val<uint32_t>(2);
    const InterleavedAddrGen<true> ids{.bank_base_address = get_common_arg_val<uint32_t>(5), .page_size = kTopK * 2};
    const InterleavedAddrGen<true> scs{.bank_base_address = get_common_arg_val<uint32_t>(6), .page_size = kTopK * 2};
    const InterleavedAddrGen<true> rows{.bank_base_address = get_common_arg_val<uint32_t>(7), .page_size = kRowsWords * 4};
    const InterleavedAddrGen<true> toks{.bank_base_address = get_common_arg_val<uint32_t>(8), .page_size = 32 * kTokWords * 4};
    const uint32_t cores = get_common_arg_val<uint32_t>(13);
    const InterleavedAddrGen<true> marks{.bank_base_address = get_common_arg_val<uint32_t>(14), .page_size = kMarkWords * 4};
    const uint32_t base = get_write_ptr(cb_scratch);
    volatile tt_l1_ptr uint32_t* sem_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_reports));

    if (role == 1) {
        // ---- worker k ----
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
        uint32_t* report = reinterpret_cast<uint32_t*>(base + W_REPORT);
        count_slice(idx, 32, kS, chip, report, report + kExperts);
        mk[kWCounted] = clock_now();
        // the report into every dispatch core's L1 (builders and workers, this one included), then each one's semaphore
        stores_before_noc();
        const uint32_t all = kBuilders + K;
        for (uint32_t c = 0; c < all; c++) {
            const uint32_t x = get_common_arg_val<uint32_t>(15 + 2 * c), y = get_common_arg_val<uint32_t>(16 + 2 * c);
            noc_async_write(base + W_REPORT, get_noc_addr(x, y, base + R_REPORTS + k * kReportBytes), kReportBytes);
        }
        noc_async_write_barrier();
        for (uint32_t c = 0; c < all; c++) {
            const uint32_t x = get_common_arg_val<uint32_t>(15 + 2 * c), y = get_common_arg_val<uint32_t>(16 + 2 * c);
            noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(sem_reports)), 1);
        }
        noc_async_atomic_barrier();
        mk[kWReported] = clock_now();

        noc_semaphore_wait(sem_r, K);
        mk[kWReportsIn] = clock_now();
        uint32_t* total = reinterpret_cast<uint32_t*>(base + W_TOTAL);
        uint32_t* first = reinterpret_cast<uint32_t*>(base + W_FIRST);
        uint32_t* bases = reinterpret_cast<uint32_t*>(base + W_BASES);
        sum_reports(base, K, k, total, bases);                   // bases holds the earlier workers' counts for now
        first_tiles(total, first);
        worker_base(first, bases, bases);                        // (element by element: base[e] = 32 first[e] + earlier[e])
        mk[kWBases] = clock_now();
        uint32_t* tok = reinterpret_cast<uint32_t*>(base + W_TOK);
        uint32_t* placed = reinterpret_cast<uint32_t*>(base + W_ROWS);
        const uint32_t n = place_slice(idx, sbits, 32, kS, t0, chip, bases, placed, tok);
        mk[kWPlaced] = clock_now();
        stores_before_noc();
        for (uint32_t j = 0; j < kS / 32; j++) {
            noc_async_write(base + W_TOK + j * 2048, toks.get_noc_addr(t0 / 32 + j), 2048);
        }
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t p = placed[3 * i];
            volatile tt_l1_ptr uint32_t* ent = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + W_ENT + i * 16);
            ent[0] = placed[3 * i + 1];
            ent[1] = placed[3 * i + 2];
            ent[2] = 0;
            ent[3] = 0;
            noc_async_write(base + W_ENT + i * 16, rows.get_noc_addr(p / 32, (p % 32) * 16), 16);
        }
        noc_async_write_barrier();
        mk[kWWritten] = clock_now();
        stores_before_noc();
        noc_async_write(base + W_MARKS, marks.get_noc_addr(kBuilders + k), kMarkWords * 4);
        noc_async_write_barrier();
        return;
    }

    // ---- a builder: phase 0 (A, role 0), 1 (B, role 2) or 2 (C, role 3) ----
    const uint32_t phase = role == 0 ? 0 : role - 1;
    volatile tt_l1_ptr uint32_t* mk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + L_MARKS);
    for (uint32_t i = 0; i < kMarkWords; i++) {
        mk[i] = 0;
    }
    mk[kBStart] = clock_now();
    noc_semaphore_wait(sem_r, K);
    mk[kBReports] = clock_now();
    uint32_t* total = reinterpret_cast<uint32_t*>(base + L_TOTAL);
    uint32_t* first = reinterpret_cast<uint32_t*>(base + L_FIRST);
    uint32_t* tile_max = reinterpret_cast<uint32_t*>(base + L_TILEMAX);
    uint32_t tiles = 0;
    if (phase < 2) {
        sum_reports(base, K, 0, total, nullptr);
        tiles = first_tiles(total, first);
    } else {
        for (uint32_t w = 0; w < K; w++) {
            const uint32_t* rep = reinterpret_cast<const uint32_t*>(base + R_REPORTS + w * kReportBytes);
            for (uint32_t j = 0; j < kS / 32; j++) {
                tile_max[w * (kS / 32) + j] = rep[kExperts + j];
            }
        }
    }
    mk[kBTotals] = clock_now();

    Unit* units = reinterpret_cast<Unit*>(base + L_UNITS);
    uint32_t* order = reinterpret_cast<uint32_t*>(base + L_ORDER);
    uint32_t* core_of = reinterpret_cast<uint32_t*>(base + L_COREOF);
    uint32_t* slot = reinterpret_cast<uint32_t*>(base + L_SLOT);
    uint32_t* per_core = reinterpret_cast<uint32_t*>(base + L_SMALL);
    uint32_t* heap = per_core + (kMaxCores + 1);
    uint32_t* load = heap + (kMaxCores + 1);
    uint32_t* start = load + (kMaxCores + 1);
    uint64_t* heap64 = reinterpret_cast<uint64_t*>(base + L_HEAP);
    CostTable* table = kTable ? reinterpret_cast<CostTable*>(base + L_TABLE) : nullptr;
    uint32_t status = 1;
    uint32_t n = 0;
    if (phase < 2) {
        n = phase_units(total, first, phase == 0 ? mt_a : mt_b, phase == 1, cores, kRates, units, kCap, table);
    } else {
        n = combine_units(tile_max, R / 32, kRates, units, kCap);
    }
    if (n > kCap) {                                                     // the phase's units overflow the buffer: every list page says 0
        status = 2;
        n = 0;
    }
    mk[kBUnits] = clock_now();
    if (phase == 2 && kFastLpt) {
        sort_combine(units, n, order, slot);
    } else if (kRadix) {
        sort_units_radix(units, n, order, core_of, slot);              // (core_of and slot are free until the assignment and bucket)
    } else {
        sort_units(units, n, order);
    }
    mk[kBSorted] = clock_now();
    if constexpr (kFastLpt) {
        lpt_fast(units, order, n, cores, core_of, per_core, heap64);
    } else {
        lpt(units, order, n, cores, core_of, per_core, heap, load);
    }
    bucket(core_of, n, per_core, cores, start, slot);
    mk[kBAssigned] = clock_now();

    const InterleavedAddrGen<true> lists{.bank_base_address = get_common_arg_val<uint32_t>(9 + phase), .page_size = list_bytes};
    uint32_t at = base + L_PACK;
    for (uint32_t c = 0; c < cores; c++) {
        uint32_t page_l1;
        if constexpr (kPack) {
            page_l1 = at;
        } else {
            page_l1 = base + L_PAGES + (c & 1) * 2048;
            noc_async_writes_flushed();          // (the page buffer of two cores ago may still be leaving)
        }
        uint32_t* page = reinterpret_cast<uint32_t*>(page_l1);
        uint32_t words = status == 1 ? encode_page(units, order, start, slot, c, page, list_bytes / 4) : 0;
        if (words == 0) {
            if (status == 1) {
                status = 3;
            }
            page[0] = 0;
            words = 1;
        }
        const uint32_t bytes = (words * 4 + 15) / 16 * 16;
        stores_before_noc();
        noc_async_write(page_l1, lists.get_noc_addr(c), bytes);
        at += bytes;
    }
    noc_async_write_barrier();
    if (status != 1) {
        // a page may already hold units from before the overflow: every page of this phase says 0 units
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
    const InterleavedAddrGen<true> stat{.bank_base_address = get_common_arg_val<uint32_t>(12), .page_size = 64};
    uint32_t* st = reinterpret_cast<uint32_t*>(base + L_STATUS);
    st[0] = status;
    st[1] = tiles;
    st[2] = st[3] = 0;
    stores_before_noc();
    noc_async_write(base + L_STATUS, stat.get_noc_addr(0, phase * 16), 16);
    noc_async_write_barrier();
    if (status != 1) {
        // the sticky count: read the errors page, add 1 to this phase's count, write back this phase's 16 B (no other core writes them)
        const InterleavedAddrGen<true> errs{.bank_base_address = get_common_arg_val<uint32_t>(3), .page_size = 64};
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
    stores_before_noc();
    noc_async_write(base + L_MARKS, marks.get_noc_addr(phase), kMarkWords * 4);
    noc_async_write_barrier();
}
