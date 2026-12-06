// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stddef.h>
#include <stdint.h>

// Firmware text occupies L1 below this; the control block and check references follow.
#define TT_L1_SENTINEL_ADDR 0x6000u
#define TT_L1_GO_ADDR 0x6004u
#define TT_L1_COMMAND_ADDR 0x6008u
#define TT_L1_CHECK_KIND_ADDR 0x600Cu
#define TT_L1_CHECK_COUNT_ADDR 0x6010u
#define TT_L1_PEER_INDEX_ADDR 0x6024u
#define TT_L1_PEER_COUNT_ADDR 0x6028u
#define TT_PCIE_STAGE_ADDR 0xF0000u
#define TT_PCIE_STAGE_BYTES 16384u
#define TT_PCIE_EXCHANGE_ADDR (TT_PCIE_STAGE_ADDR + TT_PCIE_STAGE_BYTES)

// Courier p sends to chip c+p+1 and receives from c-p-1, modulo chip count.
// Incoming payload is separate from live compute buffers until locally rebroadcast.
struct TtPcieExchange {
    uint32_t send_lo, send_hi;
    uint32_t source_lo, source_hi;
    uint32_t coord, sequence;
    uint32_t reserved[2];
    uint32_t in_offset, in_bytes, in_sequence, ready;
    uint32_t out_offset, out_bytes, out_sequence, out_ready;
};
static_assert(sizeof(TtPcieExchange) == 64u);
static_assert(offsetof(TtPcieExchange, out_offset) - offsetof(TtPcieExchange, in_offset) == 16u);
static_assert(offsetof(TtPcieExchange, out_sequence) - offsetof(TtPcieExchange, in_sequence) == 16u);
static_assert(offsetof(TtPcieExchange, out_ready) - offsetof(TtPcieExchange, ready) == 16u);
static_assert(TT_PCIE_EXCHANGE_ADDR + sizeof(TtPcieExchange) <= 1024u * 1024u);
#define TT_L1_SHARD_INDEX_ADDR 0x6044u
#define TT_L1_WAYPOINT_ADDR 0x6048u
#define TT_L1_SHARD_COUNT_ADDR 0x604Cu
#define TT_MAX_GLOBAL_SHARDS 32u
#define TT_MAX_SHARDS 8u               // Chip-local peers; global shard identity is separate.
#define TT_L1_SHARD_COORD_ADDR 0x6050u // TT_MAX_SHARDS words
#define TT_L1_PROFILE_MARK_ADDR 0x60C8u
#define TT_L1_PROFILE_STAGE_ADDR 0x60CCu
#define TT_PROFILE_STAGES 2u
#define TT_PROFILE_CHECK 0u
#define TT_PROFILE_COMPLETION 1u
#define TT_L1_ATOMIC_RESULT_ADDR 0x614Cu
#define TT_L1_ALLGATHER_ARRIVE_ADDR 0x6160u // TT_MAX_SHARDS words, indexed by sender
#define TT_L1_ALLGATHER_TARGET_ADDR 0x6180u // TT_MAX_SHARDS words, indexed by sender
#define TT_L1_CHECK_REFS_ADDR 0x6300u       // TT_CHECK_REFS coordinate/address pairs
#define TT_CHECK_REFS 4u

#define TT_COMMAND_CHECK 20u

#define TT_SENTINEL_DONE 0x444F4E45u

// Each check runs one firmware primitive on every shard; the host compares the results with its proxy.
#define TT_CHECK_DRAM 1u        // refs: source, destination. count: bytes.
#define TT_CHECK_BARRIER 2u     // count: barrier and cross-chip exchange rounds.
#define TT_CHECK_RMS 3u         // refs: FP32 weight. Input: owned FP32 slice. Output: BF16 vector.
#define TT_CHECK_MATVEC_BF16 4u // refs: BF16 Tensix weight, FP32 bias. count: row blocks.
#define TT_CHECK_MATVEC_BFP8 5u // refs: BFP8 strips, BF16 bias. count: row blocks.
#define TT_CHECK_SWIGLU 6u      // count: row blocks.
#define TT_CHECK_ADD_F32 7u     // count: elements.

// Primitive shapes and buffer names come from the first model, gpt-oss; the checks reuse them as scratch.
#define TT_MVMUL_B_L1_ADDR 0xC000u
#define TT_BF16_MVMUL_OUT_L1_ADDR 0x1E000u
#define TT_SWIGLU_GATE_L1_ADDR 0x20000u
#define TT_SWIGLU_UP_L1_ADDR (TT_SWIGLU_GATE_L1_ADDR + TT_SWIGLU_EXPERT_BYTES)
#define TT_SWIGLU_OUT_L1_ADDR (TT_SWIGLU_UP_L1_ADDR + TT_SWIGLU_EXPERT_BYTES)
#define TT_BFP8_STAGE_L1_ADDR (TT_SWIGLU_OUT_L1_ADDR + TT_SWIGLU_OUTPUT_BYTES)
// BF16 matvecs and DRAM copies stage through the SwiGLU scratch.
#define TT_BF16_STAGE_L1_ADDR TT_SWIGLU_GATE_L1_ADDR
#define TT_MOE_OUT_L1_ADDR 0xA0000u
#define TT_MOE_RESIDUAL_L1_ADDR 0xA3000u
#define TT_RMS_WEIGHT_L1_ADDR 0xA9000u
#define TT_RMS_PARTIAL_L1_ADDR 0xD8000u
#define TT_RMS_SCALAR_L1_ADDR 0xD8100u

#define TT_MVMUL_TILE_DIM 16u
#define TT_MVMUL_A_TILE_BYTES 144u
#define TT_MVMUL_BF16_A_TILE_BYTES 512u
#define TT_MVMUL_B_STRIDE_BYTES (TT_MVMUL_TILE_DIM * sizeof(uint16_t))
#define TT_NOC_MAX_BULK_BYTES 16384u
#define TT_SWIGLU_TILE_BYTES 512u
#define TT_RMS_PARTIALS 64u
#define TT_MOE_BLOCK_ELEMENTS 64u
#define TT_MOE_BLOCKS (TT_GPT_OSS_DIM / TT_MOE_BLOCK_ELEMENTS)

#define TT_GPT_OSS_DIM 2880u
#define TT_GPT_OSS_QUERY_WIDTH 4096u // widest BF16 matvec input
#define TT_MVMUL_K_TILES (TT_GPT_OSS_DIM / TT_MVMUL_TILE_DIM)
#define TT_DIM_ROW_BLOCKS (TT_GPT_OSS_DIM / TT_MVMUL_TILE_DIM)
#define TT_SWIGLU_EXPERT_BYTES (TT_MVMUL_K_TILES * TT_SWIGLU_TILE_BYTES)
#define TT_SWIGLU_OUTPUT_BYTES (TT_MOE_BLOCKS * 128u)
#define TT_MVMUL_BFP8_TILE_EXP_BYTES 16u
#define TT_MVMUL_BFP8_TILE_DATUM_BYTES (TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM)
#define TT_BFP8_STRIP_EXP_BYTES (TT_MVMUL_K_TILES * TT_MVMUL_BFP8_TILE_EXP_BYTES)
#define TT_BFP8_STRIP_DATUM_BYTES (TT_MVMUL_K_TILES * TT_MVMUL_BFP8_TILE_DATUM_BYTES)
#define TT_BFP8_STRIP_BYTES (TT_BFP8_STRIP_EXP_BYTES + TT_BFP8_STRIP_DATUM_BYTES)
#define TT_BF16_MVMUL_OUT_BYTES (TT_SWIGLU_GATE_L1_ADDR - TT_BF16_MVMUL_OUT_L1_ADDR)

// Gate/up use single row blocks (22/23 per shard); SwiGLU handles partial groups.
constexpr uint32_t tt_hidden_block_bound(uint32_t index, uint32_t shard_count) {
    return TT_DIM_ROW_BLOCKS * index / shard_count;
}

// Keep whole SFPU groups on one chip; 32-way stripes need single row blocks for balance.
constexpr uint32_t tt_residual_block_bound(uint32_t index, uint32_t shard_count) {
    if (shard_count > TT_MAX_SHARDS) {
        return tt_hidden_block_bound(index, shard_count);
    }
    return ((TT_DIM_ROW_BLOCKS / 4u) * index / shard_count) * 4u;
}

static_assert(TT_DIM_ROW_BLOCKS % 4u == 0u, "residual must contain whole SFPU groups");
static_assert((TT_GPT_OSS_DIM % TT_MAX_SHARDS) == 0u, "max sharding must evenly divide the model dimension");
static_assert(TT_L1_ALLGATHER_ARRIVE_ADDR + TT_MAX_SHARDS * sizeof(uint32_t) <= TT_L1_ALLGATHER_TARGET_ADDR);
static_assert(TT_L1_ALLGATHER_TARGET_ADDR + TT_MAX_SHARDS * sizeof(uint32_t) <= TT_L1_CHECK_REFS_ADDR);
static_assert(TT_L1_CHECK_REFS_ADDR + TT_CHECK_REFS * 8u <= TT_MVMUL_B_L1_ADDR);
static_assert(TT_RMS_PARTIAL_L1_ADDR + TT_RMS_PARTIALS * sizeof(float) <= TT_RMS_SCALAR_L1_ADDR);
static_assert(TT_RMS_SCALAR_L1_ADDR + TT_MAX_SHARDS * sizeof(float) <= TT_PCIE_STAGE_ADDR);
static_assert(TT_L1_SHARD_COORD_ADDR + TT_MAX_SHARDS * 4u <= TT_L1_PROFILE_MARK_ADDR);
static_assert(TT_L1_PROFILE_MARK_ADDR + sizeof(uint32_t) <= TT_L1_PROFILE_STAGE_ADDR);
static_assert(TT_L1_PROFILE_STAGE_ADDR + TT_PROFILE_STAGES * sizeof(uint32_t) <= TT_L1_ATOMIC_RESULT_ADDR);
static_assert(TT_L1_ATOMIC_RESULT_ADDR + sizeof(uint32_t) <= TT_L1_ALLGATHER_ARRIVE_ADDR);
