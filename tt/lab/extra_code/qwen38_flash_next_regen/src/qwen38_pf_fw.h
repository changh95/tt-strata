// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared L1 memory map, descriptors, commands, and status structs for Track 3 dedicated
// single-copy TP4 prefill firmware (`brisc_qwen38_prefill.cpp` + co-resident `trisc_mm.cpp`
// at `TT_MM_Q27_LAYOUT` 0x170000..0x17E000).
#pragma once

#include <stdint.h>

#ifndef TT_MM_Q27_LAYOUT
#define TT_MM_Q27_LAYOUT 1
#endif
#include "mm_bench.h"
#include "qb2_eth.h"
#include "qwen38_fw.h"

#define TT_PF_MAX_CHIPS 4u
#define TT_PF_MAX_ROWS 10u
#define TT_PF_MAX_COLS 12u
#define TT_PF_MAX_CORES 120u
#define TT_PF_DRAM_CHANNELS 8u
#define TT_PF_MAX_TOKENS 4096u
#define TT_PF_PCIE_COORD (19u | (24u << 6))

// Opcodes for PfCmd::op.
#define TT_PF_OP_PING 1u
#define TT_PF_OP_BENCH_MM 2u
#define TT_PF_OP_BENCH_RS 3u
#define TT_PF_OP_BENCH_MOE 4u
#define TT_PF_OP_GR_TEST 5u
#define TT_PF_OP_GDN_TEST 6u
#define TT_PF_OP_QSA_TEST 7u
#define TT_PF_OP_PLE_TEST 8u
#define TT_PF_OP_MTP_TEST 9u
#define TT_PF_OP_FORWARD_CHUNK 10u
#define TT_PF_OP_STOP 0xFFFFFFFFu

// Flags for PfCmd::flags.
#define TT_PF_FLAG_RELOAD_DESC (1u << 0)
#define TT_PF_FLAG_COMPUTE_HEAD (1u << 1)
#define TT_PF_FLAG_RUN_PLE (1u << 2)
#define TT_PF_FLAG_KV_BFP4 (1u << 3)
#define TT_PF_FLAG_MTP_PREFILL (1u << 4)
#define TT_PF_FLAG_EXACT (1u << 5)      // BF16 activations/RS (highest precision)
#define TT_PF_FLAG_DUMP_LOGITS (1u << 6)
#define TT_PF_FLAG_RESET_STATE (1u << 7)
#define TT_PF_FLAG_MOE_HALF_GU (1u << 8) // Track 2 half-K s=8,9 moe_gu layout (0 = Track 1 bijective full pairs)
#define TT_PF_FLAG_MTP_HAS_NEXT (1u << 9) // Non-final chunk: tokens[valid_len] holds next chunk's token 0 for MTP!
#define TT_PF_FLAG_PLE_ASYNC (1u << 10)   // Host uploads sc.ple_emb_addr concurrently with Layer 0, signals TT_PF_L1_PLE_READY_ADDR!
#define TT_PF_FLAG_PLE_ALT (1u << 11)     // Use sc.ple_emb_addr_alt (pre-uploaded behind prior chunk -> 0 ms PLE stall!)

// L1 Memory Map (strictly < 0x170000; TRISC0/1/2 + TtMmDesc + TtMmSync occupy 0x170000..0x17E000).
#define TT_PF_L1_CODE_END_ADDR 0x028000u  // 160 KB: BRISC code + rodata + bss
#define TT_PF_L1_CONFIG_ADDR 0x028000u    // 4 KB: PfConfig
#define TT_PF_L1_LAYERS_ADDR 0x029000u    // 48 KB: PfLayerDesc[49] + PfGlobalDesc + PfPleDesc + PfScratchDesc
#define TT_PF_L1_CMD_ADDR 0x035000u       // 1 KB: PfCmd
#define TT_PF_L1_STATUS_ADDR 0x035400u    // 1 KB: PfStatus
#define TT_PF_L1_BARRIER_ADDR 0x035800u   // 64 B: atomic barrier counter
#define TT_PF_L1_PHASE_ADDR 0x035840u     // 128 B: phase_flag (+0) + alternating mcast sources (+16/+32/+48)
#define TT_PF_L1_ETH_DONE_ADDR 0x035900u  // 64 B: 4 x 16 B ERISC1 completion slots
#define TT_PF_L1_ETH_TRIG_ADDR 0x035940u  // 256 B: 4 x ERISC1 trigger staging
#define TT_PF_L1_HANDOFF_ADDR 0x035C00u   // 4 KB: 256 x 16 B peer-to-peer handoff flags [0x035C00..0x036C00)
#define TT_PF_L1_PLE_READY_ADDR 0x036C00u // 16 B: Host -> Root PLE DRAM upload ready seq (strictly outside HANDOFF!)
#define TT_PF_L1_SHARED_ADDR 0x037000u    // 36 KB: chip-wide metadata (MoE hist/off/order, PLE/QSA meta)
#define TT_PF_L1_ARENA_ADDR 0x040000u     // 1216 KB [0x040000..0x170000): TRISC MM data OR BRISC scratch!
#define TT_PF_L1_ARENA_BYTES 0x130000u

static_assert(TT_PF_L1_PLE_READY_ADDR >= TT_PF_L1_HANDOFF_ADDR + 0x1000u &&
              TT_PF_L1_PLE_READY_ADDR + 16u <= TT_PF_L1_SHARED_ADDR);
static_assert(TT_PF_L1_ARENA_ADDR == TT_MM_DATA_ADDR);
static_assert(TT_PF_L1_ARENA_ADDR + TT_PF_L1_ARENA_BYTES == TT_MM_TRISC0_ADDR);
static_assert(TT_MM_SYNC_ADDR + 0x1000u <= 0x180000u);

// Prefill GR descriptor (uses seq-sharded T/4 tokens per chip with replicated 64-row BFP8 shadow weights).
struct PfGrDesc {
    uint32_t hc_norm_addr;    // DRAM ch 0..3: stream s holds 2560 BF16 (shared with Track 1/2!)
    uint32_t down_mm_addr;    // DRAM all 8 chs: 64-row BFP8 [384 or 320, 10240] (6 or 5 N-blocks, sf=16)
    uint32_t down_n_blocks;   // 6 (with inject: 320+4 padded to 384) or 5 (terminal: 320)
    uint32_t up_mm_addr;      // DRAM all 8 chs: 64-row BFP8 [10240, 320] (160 N-blocks, sf=4)
};
static_assert(sizeof(PfGrDesc) == 16u);

// Per-layer prefill descriptor (49 layers * 160 B = 7840 B << 48 KB!).
struct PfLayerDesc {
    uint32_t is_qsa;
    uint32_t sub_idx;
    PfGrDesc attn_gr;
    PfGrDesc mlp_gr;

    // Dense 64-row BFP8 shadow weights for trisc_mm (0 extra bytes for routed experts!):
    uint32_t proj_mm_addr;    // GDN: [4160, 2560] (65 blk); QSA: [4224, 2560] (66 blk), BFP8 sf=16
    uint32_t proj_n_blocks;
    uint32_t out_mm_addr;     // GDN/QSA column-sharded [2560, 1536] (40 blk, K=1536, sf=16), BFP8
    uint32_t router_mm_addr;  // MoE router+sh_gate [E + 64, 2560] ((E >> 6) + 1 blk, K=2560, sf=16), BFP8/BF16
    uint32_t router_wfmt;     // TT_MM_FMT_BFP8 / TT_MM_FMT_BF16 / TT_MM_FMT_BFP4
    uint32_t sh_gu_mm_addr;   // Shared expert gate+up [320, 2560] (5 blk, K=2560), BFP4/BFP8
    uint32_t sh_dn_mm_addr;   // Shared expert column-sharded down [2560, 160] (40 blk, K=160, sf=10), BFP4/BFP8
    uint32_t sh_wfmt;         // TT_MM_FMT_BFP4 / TT_MM_FMT_BFP8

    // Exact shared Track 1/2 DRAM buffers (ZERO duplication for routed experts & states!):
    uint32_t param0_addr;     // DRAM ch 0: GDN A_log+dt_bias+norm_w (384 B) / QSA q,k,iq,ik norms (1536 B)
    uint32_t gdn_conv_w_addr; // GDN DRAM all 8 chs: 160 strips x 128 B (ch = s & 7)
    uint32_t state_addr;      // GDN: 12 x 8192 B/ch FP32; QSA: BFP8/BFP4 KV blocks (ch = blk & 7)
    uint32_t aux_state_addr;  // GDN: conv_hist 20 x 192 B/ch; QSA: QsaTail 10240 B on ch 0
    uint32_t idx_k_addr;      // QSA DRAM all 8 chs: 16-blk BF16 pack_bf16_tensix_rows (4096 B/grp)
    uint32_t moe_gu_dram_addr; // Single-copy Track 1/2 BFP4 routed gate_up (29.49 MB/ch!)
    uint32_t moe_gu_half_addr; // Track 2 s=8,9 half-K region (0 when using Track 1 bijective full pairs!)
    uint32_t moe_dn_dram_addr; // Single-copy Track 1/2 BFP4 routed down_proj (14.75 MB/ch, 40 blk/chip, K=640!)
    uint32_t state_slot_stride;// Per-user slot stride in `state_addr` (for packed multi-user T=4096 waves!)
    uint32_t aux_slot_stride;  // Per-user slot stride in `aux_state_addr` (GDN) / `idx_k_addr` (QSA)

    // Expert slot table (qwen38_expert_slots.h): the routed-expert addresses above take slot = row[expert id].
    uint32_t moe_slot_tab_addr;   // DRAM ch 0: generation 0's row of this layer (0 = no table: slot = expert id)
    uint32_t moe_slot_gen_stride; // bytes from generation 0's row to generation 1's
    uint32_t moe_ek;              // expert count | top-k << 16 (q38_moe_n_experts / q38_moe_top_k; 0 = 512, 10)
    uint32_t moe_n_slots;         // slots in this layer's expert region
    uint32_t host_layer_off64;    // Q-L B2: (byte offset from host_arena_base) >> 6; 0xFFFFFFFFu = no host backing
};
static_assert(sizeof(PfLayerDesc) <= 160u);

struct PfPleDesc {
    uint32_t enabled;
    uint32_t norm_key_addr;   // DRAM ch 0..3: 5120 B BF16
    uint32_t norm_query_addr; // DRAM ch 0..3: 5120 B BF16
    uint32_t norm_conv_addr;  // DRAM ch 0..3: 5120 B BF16
    uint32_t conv_w_addr;     // DRAM ch 0..3: [4][2560] BF16 (20480 B)
    uint32_t conv_hist_addr;  // DRAM ch 0..3: [9][2560] BF16 (46080 B)
    uint32_t key_mm_addr;     // DRAM all 8 chs: replicated 64-row BFP8 [10240, 2560] (160 blk)
    uint32_t val_mm_addr;     // DRAM all 8 chs: replicated 64-row BFP8 [2560, 2560] (40 blk)
};

struct PfGlobalDesc {
    PfGrDesc term_gr;
    PfGrDesc mtp_term_gr;
    uint32_t mtp_pre_norm_emb; // DRAM ch 0: 5120 B BF16
    uint32_t mtp_pre_norm_hid; // DRAM ch 0..3: 5120 B BF16
    uint32_t mtp_fc_emb_mm;    // DRAM all 8 chs: replicated 64-row BFP8 [2560, 2560] (40 blk)
    uint32_t mtp_fc_hid_mm;    // DRAM all 8 chs: replicated 64-row BFP8 [2560, 2560] (40 blk)
    uint32_t lm_head_addr;     // Exact Track 1/2 3880 strips/chip BFP8 (ch = s & 7)
    uint32_t lm_head_strips;
    uint32_t rope_addr;        // DRAM ch 0: [max_seq_len][64 F32]
    uint32_t embed_dram_addr;  // DRAM all 8 chs: [248320 x 2560 BF16] striped by tok & 7
    uint32_t logits_dram_addr; // Optional full logits dump
    uint32_t handoff_hres_addr;// DRAM ch 0..3: final token FP32 H_res[4][2560] (10240 B/ch) for Track 2 MTP!
    uint32_t max_seq_len;
    // Q-L B2: per-chip pinned host-RAM expert arena (58-bit direct PCIe IOVA) + Chip 0 prefill histogram export.
    uint32_t host_arena_lo;
    uint32_t host_arena_hi;
    uint32_t host_exp_stride;   // bytes per expert quarter in host arena (691,200 B on TP4)
    uint32_t pf_hist_dram_addr; // DRAM ch 0 (Chip 0): 48 x 1,024 B tot_cnt[512] histogram (0 = off)
};

// Reusable GDDR6 activation scratch arena (all 8 channels, ~300 MB total for T <= 4096!).
struct PfScratchDesc {
    uint32_t tokens_dram_addr; // DRAM ch 0: int32_t[4096] prompt token IDs for current chunk
    uint32_t ple_emb_addr;     // DRAM all 8 chs: seq-sharded [T/4, 2560] BF16 PLE embeddings (slot 0)
    uint32_t ple_emb_addr_alt; // DRAM all 8 chs: double-buffered PLE embeddings (slot 1, uploaded behind prior chunk!)
    uint32_t hres_addr;        // DRAM all 8 chs: seq-sharded [4][T/4][2560] FP32 (5 MB/ch @ T=4096!)
    uint32_t norm_res_addr;    // DRAM all 8 chs: seq-sharded [T/4, 10240] BF16/BFP8 (64-row striped)
    uint32_t gr_ctrl_addr;     // DRAM all 8 chs: seq-sharded [T/4, 384] BF16 (64-row striped)
    uint32_t gr_up_addr;       // DRAM all 8 chs: seq-sharded [T/4, 10240] BF16 (64-row striped)
    uint32_t x_act_addr;       // DRAM all 8 chs: [T, 2560] BF16/BFP8 (64-row striped, 4-chip AG target!)
    uint32_t x_tok_addr;       // DRAM all 8 chs: [T, 2560] BF16 row-major (5120 B/tok on ch = t & 7 for MoE!)
    uint32_t proj_out_addr;    // DRAM all 8 chs: [T, 4224] BF16 (64-row striped)
    uint32_t sub_in_addr;      // DRAM all 8 chs: [T, 1536] BF16/BFP8 (64-row striped, GDN/QSA out_proj input)
    uint32_t rs_src_addr;      // DRAM all 8 chs: [T, 2560] BF16/BFP8 4-shard RS source
    uint32_t rs_dst_addr;      // DRAM all 8 chs: 4 x [T/4, 2560] BF16/BFP8 4-shard RS recv
    uint32_t aux_work_addr;    // DRAM all 8 chs: GDN WY / QSA Q&scores / MoE routes, SwiGLU AG & partials!
    uint32_t aux_work_bytes;   // bytes per channel available at aux_work_addr
    uint32_t pad[2];
};

constexpr uint32_t kPfLayersBytes = TT_Q38_TOTAL_LAYERS * sizeof(PfLayerDesc);
constexpr uint32_t kPfGlobalOff = (kPfLayersBytes + 63u) & ~63u;
constexpr uint32_t kPfPleOff = (kPfGlobalOff + sizeof(PfGlobalDesc) + 63u) & ~63u;
constexpr uint32_t kPfScratchOff = (kPfPleOff + sizeof(PfPleDesc) + 63u) & ~63u;
static_assert(kPfScratchOff + sizeof(PfScratchDesc) <= 0xC000u);

// Boot-time configuration written to TT_PF_L1_CONFIG_ADDR on every core.
struct PfConfig {
    uint32_t chip_idx;    // 0..3
    uint32_t num_chips;   // 1 or 4
    uint32_t core_idx;    // 0..num_cores-1 (row-major: row * cols + col)
    uint32_t num_cores;   // 4/8 (ttsim) or 120 (silicon)
    uint32_t grid_rows;   // 2 (ttsim) or 10 (silicon)
    uint32_t grid_cols;   // 2/4 (ttsim) or 12 (silicon)
    uint32_t row;         // 0..grid_rows-1
    uint32_t col;         // 0..grid_cols-1
    uint32_t is_root;     // 1 iff my_noc0 == root_noc0 (pcie_root_coord!)
    uint32_t is_silicon;  // 0 = ttsim, 1 = silicon
    uint32_t my_noc0;
    uint32_t root_noc0;
    uint32_t a_sender;
    uint32_t w_sender;
    uint32_t a_rects[4];
    uint32_t w_rect;
    uint32_t mcast_rect[2];
    uint32_t mcast_count[2];
    uint32_t gr_rect[2]; // NoC0 rects covering core's 40-core GR M-group (or full grid on ttsim)
    uint32_t cast_reserve;
    uint32_t eth_coords[TT_QB2_ETH_LANES];
    uint32_t dram_noc0[TT_PF_DRAM_CHANNELS]; // nearest NoC0 endpoint for ch 0..7
    uint32_t dram_noc1[TT_PF_DRAM_CHANNELS]; // NoC1 endpoint 1 for ch 0..7
    uint32_t layers_dram_addr;
    uint32_t global_dram_addr;
    uint32_t ple_dram_addr;
    uint32_t scratch_dram_addr;
    uint32_t core_coords[TT_PF_MAX_CORES];
};
static_assert(sizeof(PfConfig) <= 0x1000u);

struct PfCmd {
    uint32_t seq;
    uint32_t op;
    uint32_t pos0;        // starting token position of this chunk
    uint32_t seq_len;     // padded chunk length T (multiple of 64; 2048 or 4096 in production)
    uint32_t valid_len;   // valid tokens in this chunk (<= seq_len)
    uint32_t layer_start; // 0..48
    uint32_t layer_end;   // 1..49
    uint32_t flags;
    uint32_t arg0;
    uint32_t arg1;
    uint32_t arg2;
    uint32_t arg3;
    uint32_t arg4;
    uint32_t arg5;
    uint32_t arg6;
    uint32_t arg7;
    uint32_t n_segs;          // 0 or 1 = solo; 2 = 2x2048 packed; 4 = 4x1024 packed (pos0==0, full seg_len!)
    uint32_t seg_uslot[4];    // Target user slot ID (0..7) for each packed segment
    uint32_t seg_next_tok[4]; // Next prompt token after segment end for Layer-48 MTP prefill
    uint32_t expert_gen;      // expert slot table generation (0 or 1) for the whole chunk
};
static_assert(sizeof(PfCmd) <= 0x400u);

struct PfStatus {
    uint32_t done_seq;
    uint32_t total_cycles;
    uint32_t bench_errors;
    uint32_t stage_cycles[12]; // [0]=gr,[1]=gdn_mm,[2]=gdn_wy,[3]=qsa_mm,[4]=qsa_fl,[5]=moe_rtr,[6]=moe_gu,[7]=moe_dn,[8]=eth,[9]=ple,[10]=head,[11]=mtp
    int32_t top1_tok;
    float top1_logit;
    uint32_t diag0;
    uint32_t diag1;
    Qwen38Top32 top32;
};
static_assert(sizeof(PfStatus) <= 0x400u);
