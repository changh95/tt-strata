// SPDX-FileCopyrightText: 2026 the tt-strata authors
// SPDX-License-Identifier: Apache-2.0

// tt-strata Q-L B0, the device-pull probe: the layout shared by its BRISC firmware (brisc_hostread.cpp) and its host side
// (run_qb2_hostread_bench, hostread_bench.h). A core reads one region of pinned host memory over PCIe with NoC reads to the PCIe tile,
// times it and, when asked, compares every word with the host's pattern. The host pins anonymous memory with the KMD's PIN_PAGES,
// writes one TtHostReadCfg a core *without its `go` word* (a write of `go` starts a run), reads it back, then bumps `go` and reads back
// its TtHostReadResult.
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
    uint32_t pad[2];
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

static_assert(sizeof(TtHostReadCfg) == 64u, "TtHostReadCfg is one 64-byte block");
static_assert(sizeof(TtHostReadResult) == 32u, "TtHostReadResult is 32 bytes");
static_assert(TT_HR_CFG_ADDR + sizeof(TtHostReadCfg) <= TT_HR_RESULT_ADDR, "config and result overlap");
static_assert(TT_HR_RESULT_ADDR + sizeof(TtHostReadResult) <= TT_HR_RING_ADDR, "result and ring overlap");
static_assert(TT_HR_MAX_SLOTS * TT_HR_MAX_READ_BYTES <= TT_HR_RING_BYTES, "the largest ring does not fit");
