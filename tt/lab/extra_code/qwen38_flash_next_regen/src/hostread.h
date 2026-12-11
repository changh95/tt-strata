// SPDX-FileCopyrightText: 2026 the tt-strata authors
// SPDX-License-Identifier: Apache-2.0

// tt-strata Q-L B0, the device-pull probe: the layout shared by its BRISC firmware (brisc_hostread.cpp) and its host side
// (run_qb2_hostread_bench, hostread_bench.h). A core reads one region of pinned host memory over PCIe with NoC reads to the PCIe tile,
// times it and, when asked, compares every word with the host's pattern. The host pins anonymous memory with the KMD's PIN_PAGES,
// writes one TtHostReadCfg a core *without its `go` word* (a write of `go` starts a run), reads it back, then bumps `go` and reads back
// its TtHostReadResult.
// tt-strata Q-L B3 step 1 (the device-to-host write probe, `bench-hostread --write-bytes N [--exchange M]`): with `mode` 1 the core
// instead WRITES a record of `bytes` (pattern as below) into a host buffer pinned device-writable, then, after its writes are acked and
// a non-posted read of the record's first word has fenced them, a 64-byte trailer whose first word is `go`; the host polls the trailer
// in its own memory. With `mode` 2 it then waits for the host's MMIO partial: `in_bytes` at TT_HW_INBOX_ADDR, then `go` written to
// TT_HW_INBOX_SEQ_ADDR, and checks it (word i = (i + go) ^ salt ^ 0xA5A5A5A5). TtHostWriteResult holds the write mode's timings.
// tt-strata Q-L C2-0 (the bulk device-to-host write probe, `bench-hostread --bulk-mib N`): with `mode` 3 the core WRITES its region of
// `bytes` (a multiple of `read_bytes`) into the device-writable host buffer from `slots` L1 chunk buffers, `slots` non-posted writes in
// flight (slot s under transaction id s + 1). Chunk k carries word 0 = word0 + k, word 1 = ~(word0 + k), and word i >= 2 =
// salt ^ (i * 0x9E3779B1); after every write is acked and a non-posted read has fenced them, the same 64-byte trailer as modes 1/2.
#pragma once

#include <stdint.h>

#define TT_HR_CFG_ADDR 0x10000u     // TtHostReadCfg (the firmware image ends below it: static_assert in tt_backend.cpp)
#define TT_HR_RESULT_ADDR 0x10100u  // TtHostReadResult
#define TT_HR_RING_ADDR 0x20000u    // the read slots, slots x read_bytes
#define TT_HR_RING_BYTES 0x80000u   // 512 KiB
#define TT_HR_MAX_SLOTS 15u         // reads in flight; slot s uses NoC transaction id s + 1
#define TT_HR_MAX_READ_BYTES 16384u // one NoC read, as tt-strata's host_read_bench (16 KiB)

struct TtHostReadCfg {
    uint32_t go;         // a new nonzero sequence starts the read: written alone, after the rest of the block (never with it)
    uint32_t pcie_coord; // NoC coordinate of the PCIe tile
    uint32_t addr_lo;    // NoC address of this core's region: the pin's NoC address plus the region's offset
    uint32_t addr_hi;
    uint32_t bytes;      // region bytes, a multiple of 64
    uint32_t read_bytes; // bytes a NoC read, a multiple of 64 up to TT_HR_MAX_READ_BYTES; the last read may be shorter
    uint32_t slots;      // reads in flight, 1 .. TT_HR_MAX_SLOTS
    uint32_t verify;     // 1: compare every word with (word0 + index) ^ salt
    uint32_t word0;      // the region's first word, counted in the arena
    uint32_t salt;
    uint32_t lo_lo;      // the arena's NoC bounds [lo, hi): the firmware refuses a region outside them, so no read leaves the pin
    uint32_t lo_hi;
    uint32_t hi_lo;
    uint32_t hi_hi;
    uint32_t mode;     // 0 read (B0), 1 write a record, 2 write a record and wait for the host's partial (B3 step 1), 3 bulk write (C2-0)
    uint32_t in_bytes; // mode 2: the partial's bytes, a multiple of 64 up to TT_HW_INBOX_BYTES
};

struct TtHostReadResult {
    uint32_t done;      // = go once finished
    uint32_t cycles_lo; // AICLK cycles from the first read issued to the last one completed (and checked, with verify)
    uint32_t cycles_hi;
    uint32_t errors;    // words that differed from the pattern (verify)
    uint32_t first_bad; // the first such word, counted in the region; 0xFFFFFFFF if none
    uint32_t reads;     // NoC reads issued
    uint32_t start_lo;  // the core's wall clock at its first read: the start skew between the cores of one chip
    uint32_t start_hi;
};

#define TT_HW_RESULT_ADDR 0x10200u    // TtHostWriteResult (modes 1 and 2)
#define TT_HW_INBOX_ADDR 0xA0000u     // mode 2: the host's partial (after the ring)
#define TT_HW_INBOX_BYTES 0x10000u    // 64 KiB
#define TT_HW_INBOX_SEQ_ADDR 0xB0000u // mode 2: the host writes `go` here after the partial
#define TT_HW_TRAILER_BYTES 64u       // the record's trailer: go, ~go, bytes, salt, then zeros

struct TtHostWriteResult {
    uint32_t rec_cycles;   // first record write issued -> trailer write acked
    uint32_t fence_cycles; // the payload's acks + the fence read (part of rec_cycles)
    uint32_t rt_cycles;    // mode 2: first record write issued -> the host's partial seen (go in the inbox sequence word)
    uint32_t in_errors;    // mode 2: partial words that differed
    uint32_t in_first_bad; // mode 2: the first such word; 0xFFFFFFFF if none
    uint32_t writes;       // NoC writes issued (payload chunks + the trailer)
    uint32_t pad[2];
};

static_assert(sizeof(TtHostReadCfg) == 64u, "TtHostReadCfg is one 64-byte block");
static_assert(sizeof(TtHostWriteResult) == 32u, "TtHostWriteResult is 32 bytes");
static_assert(TT_HR_RESULT_ADDR + sizeof(TtHostReadResult) <= TT_HW_RESULT_ADDR, "the two results overlap");
static_assert(TT_HW_RESULT_ADDR + sizeof(TtHostWriteResult) <= TT_HR_RING_ADDR, "the write result and the ring overlap");
static_assert(TT_HR_RING_ADDR + TT_HR_RING_BYTES <= TT_HW_INBOX_ADDR, "the ring and the inbox overlap");
static_assert(TT_HW_INBOX_ADDR + TT_HW_INBOX_BYTES <= TT_HW_INBOX_SEQ_ADDR, "the inbox and its sequence word overlap");
static_assert(sizeof(TtHostReadResult) == 32u, "TtHostReadResult is 32 bytes");
static_assert(TT_HR_CFG_ADDR + sizeof(TtHostReadCfg) <= TT_HR_RESULT_ADDR, "config and result overlap");
static_assert(TT_HR_RESULT_ADDR + sizeof(TtHostReadResult) <= TT_HR_RING_ADDR, "result and ring overlap");
static_assert(TT_HR_MAX_SLOTS * TT_HR_MAX_READ_BYTES <= TT_HR_RING_BYTES, "the largest ring does not fit");
