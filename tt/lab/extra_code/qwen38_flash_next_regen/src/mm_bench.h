// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared protocol structs and L1 layout for the 3-TRISC + BRISC 2D-multicast matmul benchmark (Bench #2).
// Supports unified 64-row block weights in BF16 (HiFi2), BFP8 (LoFi / HiFi2), and BFP4 (LoFi).
#pragma once

#include <stdint.h>

#define TT_MM_FMT_BF16 0u
#define TT_MM_FMT_BFP8 1u
#define TT_MM_FMT_BFP4 2u

#define TT_MM_MAX_ROWS 10u
#define TT_MM_MAX_COLS 12u
#define TT_MM_DRAM_CHANNELS 8u
#define TT_MM_FACE_BYTES 2048u        // 64 x 16 BF16 face (or 4 x 16x16 BF16 faces)
#define TT_MM_FP32_BLOCK_BYTES 16384u // 64 x 64 FP32 block
#define TT_MM_BF16_BLOCK_BYTES 8192u  // 64 x 64 BF16 block

// TRISC image slots and mailboxes in Tensix L1.
#define TT_MM_TRISC_SLOT_BYTES 0x4000u
#ifdef TT_MM_Q27_LAYOUT
#define TT_MM_TRISC0_ADDR 0x170000u
#define TT_MM_TRISC1_ADDR 0x174000u
#define TT_MM_TRISC2_ADDR 0x178000u
#define TT_MM_TRISC_MAILBOX(i) (TT_MM_TRISC0_ADDR + ((i) + 1u) * TT_MM_TRISC_SLOT_BYTES - 32u)
#define TT_MM_DESC_ADDR 0x17C000u
#define TT_MM_SYNC_ADDR 0x17D000u
#define TT_MM_DATA_ADDR 0x040000u
#else
#define TT_MM_TRISC0_ADDR 0x8000u
#define TT_MM_TRISC1_ADDR 0xC000u
#define TT_MM_TRISC2_ADDR 0x10000u
#define TT_MM_TRISC_MAILBOX(i) (TT_MM_TRISC0_ADDR + ((i) + 1u) * TT_MM_TRISC_SLOT_BYTES - 32u)
#define TT_MM_DESC_ADDR 0x14000u
#define TT_MM_SYNC_ADDR 0x15000u
#define TT_MM_DATA_ADDR 0x18000u
#endif

#define TT_MM_CMD_STOP 0xFFFFFFFFu
#define TT_MM_TRISC_PARK 0xFFFFFFFFu
#define TT_MM_TRISC_SETUP 1u
#define TT_MM_TRISC_RUN 2u
#define TT_MM_TRISC_MOE_INIT 4u
#define TT_MM_TRISC_MOE_GU 5u
#define TT_MM_TRISC_MOE_DN 6u
#define TT_MM_TRISC_QSA_MM 7u
#define TT_MM_TRISC_QSA_ACC 8u
#define TT_MM_TRISC_QSA_SM 9u
#define TT_MM_TRISC_GR_P5 10u
#define TT_MM_TRISC_GR_P1 11u
#define TT_MM_TRISC_GR_P2 12u
#define TT_MM_TRISC_GDN_REC 13u
#define TT_MM_TRISC_MOE_EXT 14u
#define TT_MM_TRISC_MOE_TRX 15u
#define TT_MM_TRISC_QSA_PREP1B 16u
#define TT_MM_TRISC_GDN_INV8 17u
#define TT_MM_TRISC_MOE_TOP10 18u
#define TT_MM_TRISC_QSA_IDX 19u
#define TT_MM_TRISC_QSA_FILT 20u

// Tensix hardware semaphores (one-hot bitmasks for SEMINIT/SEMWAIT/SEMGET/SEMPOST).
#define TT_MM_SEM_EMPTY (1u << 0)
#define TT_MM_SEM_FILLED (1u << 1)
#define TT_MM_SEM_RELOAD (1u << 2)
#define TT_MM_SEM_LOADED (1u << 3)
#define TT_MM_SEM_HALF_FREE (1u << 4)

#define TT_MM_UNPACKED_GPR 2u
#define TT_MM_SEQ_MASK 0x3FFFu

struct TtMmTriscMailbox {
    uint32_t seq;
    uint32_t command;
    uint32_t args[5];
    uint32_t done;
};
static_assert(sizeof(TtMmTriscMailbox) == 32u);

struct alignas(16) TtMmSyncWord {
    uint32_t value;
    uint32_t pad[3];
};

struct TtMmSync {
    TtMmSyncWord a_ready;
    TtMmSyncWord w_ready;
    TtMmSyncWord a_flag[2];
    TtMmSyncWord w_flag[2];
    TtMmSyncWord a_free[TT_MM_MAX_COLS];
    TtMmSyncWord w_free[TT_MM_MAX_ROWS];
    TtMmSyncWord free_scratch[2];
    TtMmSyncWord stages_free;
};
static_assert(sizeof(TtMmSync) <= 0x1000u);

// Per-core static + command descriptor written by host at TT_MM_DESC_ADDR.
struct TtMmDesc {
    // Command handshake (host writes payload, then increments go; BRISC writes done = go and cycles).
    uint32_t go;
    uint32_t done;
    uint32_t cycles;
    uint32_t starved;
    uint32_t iters;        // timed iterations inside one command (1 for verify, >1 for burst)
    uint32_t write_output; // 1 = write BF16 output to DRAM on every iter

    // Grid & role coordinates.
    uint32_t row;
    uint32_t col;
    uint32_t rows;
    uint32_t cols;
    uint32_t self;
    uint32_t a_sender;
    uint32_t w_sender;
    uint32_t a_rects[4]; // NoC 0 multicast rects for A along this row (0 = unused)
    uint32_t w_rect;     // NoC 1 multicast rect for W down this col (0 = unused)
    uint32_t cast_reserve;

    // Matrix shape (all counts in 64-row / 64-col blocks or 16-K faces).
    uint32_t m_blocks;   // total M / 64
    uint32_t n_blocks;   // total N / 64
    uint32_t k_faces;    // total K / 16
    uint32_t step_faces; // K faces per step (e.g. 8 = 128 K)
    uint32_t m_first;    // this row's first M block
    uint32_t m_count;    // this row's M block count
    uint32_t n_first;    // this col's first N block
    uint32_t n_count;    // this col's N block count
    uint32_t mb;         // M blocks per macro block
    uint32_t nb;         // N blocks per macro block
    uint32_t m_macros;
    uint32_t n_macros;

    // Format & fidelity.
    uint32_t w_format;      // TT_MM_FMT_BF16 / BFP8 / BFP4
    uint32_t phases;        // 1 = LoFi, 2 = HiFi2
    uint32_t w_block_bytes; // bytes of one 64N x (16*step_faces)K block (<= 16384)

    // L1 buffer bases.
    uint32_t a_slots;
    uint32_t w_slots;
    uint32_t partials;
    uint32_t stages;

    // DRAM bases (byte offset in every DRAM channel; blocks striped across 8 channels by block_idx % 8).
    uint32_t a_dram_base;
    uint32_t w_dram_base;
    uint32_t o_dram_base;
    uint32_t dram_noc0[TT_MM_DRAM_CHANNELS]; // NoC 0 DRAM endpoints (0 or 2, nearest to this core)
    uint32_t dram_noc1[TT_MM_DRAM_CHANNELS]; // NoC 1 DRAM endpoint 1 (never collides with NoC 0)
    uint32_t out_mode; // 0 = bench-mm (out_idx%8), 1 = row-striped (gm%8), 2 = 4-shard row-striped (gm%8 for RS)
};
static_assert(sizeof(TtMmDesc) <= 0x1000u);

static inline uint32_t mm_k_steps(const TtMmDesc &mm) {
    return mm.k_faces / mm.step_faces;
}

static inline uint32_t mm_split_first(uint32_t total, uint32_t parts, uint32_t part) {
    return (total * part) / parts;
}

struct MmStep {
    uint32_t m0, mc, n0, nc, ks;
    bool last;
};

static inline MmStep mm_step_info(const TtMmDesc &mm, uint32_t t) {
    const uint32_t k_steps = mm_k_steps(mm);
    const uint32_t macro = t / k_steps;
    const uint32_t mi = macro / mm.n_macros;
    const uint32_t n0 = (macro % mm.n_macros) * mm.nb;
    const uint32_t m0 = mm_split_first(mm.m_count, mm.m_macros, mi);
    const uint32_t mc = mm_split_first(mm.m_count, mm.m_macros, mi + 1u) - m0;
    const uint32_t n_left = mm.n_count > n0 ? mm.n_count - n0 : 0u;
    const uint32_t nc = n_left < mm.nb ? n_left : mm.nb;
    const uint32_t ks = t % k_steps;
    return {m0, mc, n0, nc, ks, ks + 1u == k_steps};
}

static inline uint32_t mm_tag(uint32_t seq, uint32_t count) {
    return ((seq & 0xFFFu) << 20) | count;
}

static inline bool mm_reached(uint32_t word, uint32_t seq, uint32_t count) {
    return (word >> 20) == (seq & 0xFFFu) && (word & 0xFFFFFu) >= count;
}

static inline uint32_t mm_w_block_bytes(uint32_t w_format, uint32_t step_faces) {
    if (w_format == TT_MM_FMT_BFP4) {
        return step_faces * 576u; // 4 faces x (16B exp + 128B data)
    }
    if (w_format == TT_MM_FMT_BFP8) {
        return step_faces * 1088u; // 4 faces x (16B exp + 256B data)
    }
    return step_faces * TT_MM_FACE_BYTES; // 4 faces x 512B BF16
}
