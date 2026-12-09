// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared L1 layout, commands, and descriptors for the unified TP4 Qwen3.8-Flash-Next (qwen4_exp)
// autonomous 480-core QuietBox 2 firmware (`brisc_qwen38.cpp`).
#pragma once

#include <stdint.h>

#define TT_Q38_MAX_CHIPS 4u
#define TT_Q38_MAX_WORKERS 120u
#define TT_Q38_DRAM_CHANNELS 8u
#define TT_Q38_MAX_ROWS 8u
#define TT_Q38_MAX_BATCH 8u
#define TT_Q38_MAX_TOTAL_ROWS 32u

#define TT_Q38_DIM 2560u
#define TT_Q38_HC 4u
#define TT_Q38_GR_RANK 320u
#define TT_Q38_LAYERS 48u
#define TT_Q38_TOTAL_LAYERS 49u // 48 backbone + layer 48 = MTP layer 0
#define TT_Q38_GDN_LAYERS 36u
#define TT_Q38_QSA_LAYERS 13u // 12 backbone + 1 MTP
#define TT_Q38_VOCAB 248320u
#define TT_Q38_VOCAB_PER_CHIP (TT_Q38_VOCAB / 4u) // 62080

// GDN per chip (TP4): 4 QK heads, 12 V heads, head_dim=128, conv_k=4.
#define TT_Q38_GDN_QK_HEADS 4u
#define TT_Q38_GDN_V_HEADS 12u
#define TT_Q38_GDN_HEAD_DIM 128u
#define TT_Q38_GDN_QKV_DIM 2560u // 4*128 Q + 4*128 K + 12*128 V
#define TT_Q38_GDN_V_DIM 1536u   // 12*128
#define TT_Q38_GDN_SLICES 96u    // 12 V heads * (128 / 16)

// QSA per chip (TP4): 6 Q heads, 1 KV head (KV0 on chips 0/1, KV1 on chips 2/3), head_dim=256, rope_dim=64.
// Sparse indexer replicated per chip: 4 index Q heads + 1 index K head, head_dim=128, compress=4, budget=2048.
#define TT_Q38_QSA_Q_HEADS 6u
#define TT_Q38_QSA_HEAD_DIM 256u
#define TT_Q38_QSA_ROPE_DIM 64u
#define TT_Q38_QSA_Q_DIM (TT_Q38_QSA_Q_HEADS * TT_Q38_QSA_HEAD_DIM) // 1536
#define TT_Q38_IDX_Q_HEADS 4u
#define TT_Q38_IDX_HEAD_DIM 128u
#define TT_Q38_IDX_COMPRESS 4u
#define TT_Q38_IDX_BUDGET 2048u
#define TT_Q38_IDX_TOP_BLOCKS 512u
#define TT_Q38_KV_BLOCK_TOKS 4u
#define TT_Q38_KV_BFP8_BLK_BYTES 2176u // 4 toks x 256 dims K (1088 B) + V (1088 B) BFP8
#define TT_Q38_KV_BFP4_BLK_BYTES 1152u // 4 toks x 256 dims K (576 B) + V (576 B) BFP4
#define TT_Q38_KV_BFP8_HALF_BYTES 1088u
#define TT_Q38_KV_BFP4_HALF_BYTES 576u

// MoE per chip (unified TP4): 512 experts, top-10, moe_inter=640 -> 160/chip, shared_inter=640 -> 160/chip.
#define TT_Q38_NUM_EXPERTS 512u
#define TT_Q38_TOP_K 10u
#define TT_Q38_MOE_INTER_CHIP 160u
#define TT_Q38_MOE_GU_STRIPS 20u    // 320 / 16 (fused gate[160] + up[160])
#define TT_Q38_MOE_DOWN_STRIPS 160u // 2560 / 16
#include "qwen38_expert_slots.h"    // expert -> weight slot tables (Strata Q-L B1)
static_assert(TT_Q38_SLOT_ROW_ENTRIES == TT_Q38_NUM_EXPERTS && TT_Q38_SLOT_ROW_BYTES == 2u * TT_Q38_NUM_EXPERTS);

// PLE at checkpoint layer 1 (stream-sharded: chip c owns stream c [2560]).
#define TT_Q38_PLE_LAYER 1u
#define TT_Q38_PLE_CONV_DILATION 3u
#define TT_Q38_PLE_CONV_SLOTS 9u

// Weight format tags matching TTQ.
#define TT_Q38_WFMT_BF16 1u
#define TT_Q38_WFMT_BFP4 3u
#define TT_Q38_WFMT_BFP8 8u

// Opcodes for Qwen38Cmd::op.
#define TT_Q38_OP_FORWARD_FULL 1u
#define TT_Q38_OP_MATVEC_TEST 2u
#define TT_Q38_OP_GR_TEST 3u
#define TT_Q38_OP_GDN_TEST 4u
#define TT_Q38_OP_QSA_TEST 5u
#define TT_Q38_OP_MOE_TEST 6u
#define TT_Q38_OP_PLE_TEST 7u
#define TT_Q38_OP_HEAD_TEST 8u
#define TT_Q38_OP_MTP_TEST 9u
#define TT_Q38_OP_MTP_DRAFT 10u
#define TT_Q38_OP_ROLLBACK_CKPT 11u
#define TT_Q38_OP_MTP_PREFILL 12u
#define TT_Q38_OP_WRAP_TEST 13u
#define TT_Q38_OP_STOP 0xFFFFFFFFu

// Flags for Qwen38Cmd::flags.
#define TT_Q38_FLAG_COMPUTE_HEAD (1u << 0)
#define TT_Q38_FLAG_DO_ALLGATHER (1u << 1)
#define TT_Q38_FLAG_KV_BFP4 (1u << 2) // default 0 = BFP8 KV
#define TT_Q38_FLAG_RESET_STATE (1u << 3)
#define TT_Q38_FLAG_HOST_EMBED (1u << 4)
#define TT_Q38_FLAG_RUN_PLE (1u << 5)
#define TT_Q38_FLAG_DUMP_LOGITS (1u << 6)
#define TT_Q38_FLAG_TRACE_RMS (1u << 7)
#define TT_Q38_FLAG_RELOAD_DESC (1u << 8)
#define TT_Q38_FLAG_BFP8_LOFI (1u << 9)
#define TT_Q38_FLAG_AG_BF16 (1u << 10)
#define TT_Q38_FLAG_SAVE_CKPT (1u << 11)
#define TT_Q38_FLAG_BATCHED (1u << 12) // rows = B independent sequences using batch_slot[r] & batch_pos[r]

// L1 Memory Map (all 64-byte aligned, strictly < 0x170000; top 64 KB reserved for 3-TRISC prefill).
#define TT_Q38_L1_CODE_END_ADDR 0x038000u // 224 KB: BRISC .text + .rodata + .data + .bss
#define TT_Q38_L1_CONFIG_ADDR 0x038000u   // 1 KB: Qwen38Config (boot-only; aliases REDUCE_ADDR before 1st cmd)
#define TT_Q38_L1_REDUCE_ADDR 0x038000u   // 16 KB: worker partials (120 x 32 F32 = 15360 B + inv_rms)
#define TT_Q38_L1_NORM_W_ADDR 0x03C000u   // 16 KB: current norm BF16 weights + small params
#define TT_Q38_L1_X_ACT_ADDR 0x040000u    // 160 KB: tiled activation X [G<=4][160][8x16] BF16 (40 KB/group)
#define TT_Q38_L1_X_GROUP_STRIDE 0x0A000u // 40 KB per 8-row activation group (160 * 256 B)
#define TT_Q38_L1_H_RES_ADDR 0x068000u    // 40 KB: stream c residual H_RES [160][8x16] BF16 (R<=8; batched in DRAM)
#define TT_Q38_L1_NORM_RES_ADDR 0x072000u // 40 KB: normalized stream c residual kept across GR_READ -> GR_WRITE
#define TT_Q38_L1_PLE_EMB_ADDR 0x07C000u  // 40 KB: host-uploaded PLE n-gram lookup vector [R<=8][2560] BF16
#define TT_Q38_L1_W_STAGE_ADDR 0x086000u  // 144 KB: 3 x 48 KB triple-buffered weight strips (K<=2560 BFP8 = 43.5 KB)
#define TT_Q38_L1_W_SLOT_STRIDE 0x0C000u  // 48 KB per weight staging slot
#define TT_Q38_L1_SCRATCH_ADDR 0x0AA000u  // 376 KB: compute scratch (Y_LOCAL, Y_AUX, GDN state, QSA KV/idx, MoE)
#define TT_Q38_L1_AG_BUF_ADDR 0x108000u   // 320 KB: 4-chip ERISC1 ring AG buffer (4 x 80 KB)
#define TT_Q38_L1_LAYERS_ADDR 0x158000u   // 92 KB: resident LayerDesc[49] + GlobalDesc + PleDesc
#define TT_Q38_L1_CMD_ADDR 0x16F000u      // 1 KB: Qwen38Cmd
#define TT_Q38_L1_STATUS_ADDR 0x16F400u   // 2 KB: Qwen38Status
#define TT_Q38_L1_BARRIER_ADDR 0x16FC00u  // 64 B: barrier_cnt (atomic incr)
#define TT_Q38_L1_PHASE_ADDR 0x16FC40u    // 64 B: phase_flag (mcast)
#define TT_Q38_L1_ETH_DONE_ADDR 0x16FC80u // 64 B: 4 x 16 B ERISC1 completion slots
#define TT_Q38_L1_ETH_TRIG_ADDR 0x16FCC0u // 256 B: 4 x ERISC1 trigger staging
#define TT_Q38_L1_END_ADDR 0x170000u      // Top 64 KB [0x170000..0x180000) reserved for 3-TRISC prefill

static_assert(TT_Q38_L1_X_ACT_ADDR + 4u * TT_Q38_L1_X_GROUP_STRIDE <= TT_Q38_L1_H_RES_ADDR);
static_assert(TT_Q38_L1_H_RES_ADDR + 0x0A000u == TT_Q38_L1_NORM_RES_ADDR);
static_assert(TT_Q38_L1_NORM_RES_ADDR + 0x0A000u == TT_Q38_L1_PLE_EMB_ADDR);
static_assert(TT_Q38_L1_PLE_EMB_ADDR + 0x0A000u == TT_Q38_L1_W_STAGE_ADDR);
static_assert(TT_Q38_L1_W_STAGE_ADDR + 3u * TT_Q38_L1_W_SLOT_STRIDE == TT_Q38_L1_SCRATCH_ADDR);
static_assert(TT_Q38_L1_SCRATCH_ADDR + 0x5E000u == TT_Q38_L1_AG_BUF_ADDR);
static_assert(TT_Q38_L1_AG_BUF_ADDR + 0x50000u == TT_Q38_L1_LAYERS_ADDR);
static_assert(TT_Q38_L1_LAYERS_ADDR + 0x17000u == TT_Q38_L1_CMD_ADDR);
static_assert(TT_Q38_L1_ETH_TRIG_ADDR + 0x100u <= TT_Q38_L1_END_ADDR);

// Sub-allocations inside TT_Q38_L1_SCRATCH_ADDR (376 KB):
#define TT_Q38_SCRATCH_Y_LOCAL (TT_Q38_L1_SCRATCH_ADDR + 0x00000u) // 128 KB: local matmul outputs
#define TT_Q38_SCRATCH_Y_AUX (TT_Q38_L1_SCRATCH_ADDR + 0x20000u)   // 96 KB: secondary outputs / gate / router
#define TT_Q38_SCRATCH_STATE (TT_Q38_L1_SCRATCH_ADDR + 0x38000u)   // 64 KB: GDN FP32 state slice / conv / MoE hidden
#define TT_Q38_SCRATCH_KV_BUF (TT_Q38_L1_SCRATCH_ADDR + 0x48000u)  // 88 KB: QSA KV blocks + indexer top-512
static_assert(TT_Q38_SCRATCH_KV_BUF + 0x16000u == TT_Q38_L1_AG_BUF_ADDR);

// Per-weight-matrix sharded DRAM descriptor (identical offset across all 8 DRAM channels).
struct Qwen38MatDesc {
    uint32_t dram_addr;        // base offset in each of the 8 DRAM channels
    uint32_t cols;             // K (multiple of 16)
    uint32_t total_strips;     // total 16-row strips on THIS chip
    uint32_t wfmt;             // TT_Q38_WFMT_BFP4 / BFP8 / BF16
    uint32_t strip_bytes;      // bytes per 16-row strip
    uint32_t max_strips_per_w; // ceil(total_strips / num_workers)
};
static_assert(sizeof(Qwen38MatDesc) == 24u);

// Gated Residual descriptor for one sublayer (stream-sharded: chip c owns stream c [2560]).
struct Qwen38GrDesc {
    uint32_t hc_norm_addr;   // DRAM ch 0: 2560 BF16 (5120 B)
    uint32_t inject_w_addr;  // DRAM ch 0: [4, 2560] BF16 (20480 B; 0 for terminal GR)
    Qwen38MatDesc down_proj; // [320, 2560] BFP8 (20 strips)
    Qwen38MatDesc up_proj;   // [2560, 320] BFP8 (160 strips)
};
static_assert(sizeof(Qwen38GrDesc) == 56u);

// Per-layer descriptor (48 backbone layers + layer 48 = MTP layer 0).
struct Qwen38LayerDesc {
    uint32_t is_qsa;      // 1 for QSA (layer % 4 == 3 or layer 48 MTP), 0 for GDN
    uint32_t sub_idx;     // 0..12 for QSA, 0..35 for GDN
    Qwen38GrDesc attn_gr; // pre-attention/GDN gated residual
    Qwen38GrDesc mlp_gr;  // pre-MoE gated residual

    // Attention (QSA) OR Linear Attention (GDN) matrices:
    //   GDN: m0=qkv (2560->2560, 160s), m1=z (2560->1536, 96s), m2=ab (2560->32, 2s: 12a+4pad+12b+4pad),
    //        m3=out (1536->2560, 160s)
    //   QSA: m0=q (2560->1536, 96s), m1=gate (2560->1536, 96s), m2=kv (2560->512, 32s: K256+V256),
    //        m3=o (1536->2560, 160s), m4=idx_qk (2560->640, 40s: 4*128 Q + 128 K, replicated)
    Qwen38MatDesc m0;
    Qwen38MatDesc m1;
    Qwen38MatDesc m2;
    Qwen38MatDesc m3;
    Qwen38MatDesc m4;

    // MoE (unified TP4: 512 experts, 160/chip + shared expert 160/chip):
    uint32_t router_w_addr;      // DRAM all 8 chs: [512, 2560] BF16 sharded across workers (32 strips = 640 KB/ch?)
    Qwen38MatDesc router_mat;    // BF16 linear descriptor (512 rows = 32 strips, K=2560)
    uint32_t shared_gate_w_addr; // DRAM ch 0: [1, 2560] BF16 (5120 B)
    Qwen38MatDesc sh_gate_up;    // [320, 2560] BFP8 (20 strips: 10 gate + 10 up)
    Qwen38MatDesc sh_down;       // [2560, 160] BFP8 (160 strips)
    uint32_t moe_gu_dram_addr;   // DRAM all 8 chs: 256 pairs x 5 strips x (2560*9 B) = 29.49 MB/ch (zero pad!)
    uint32_t moe_down_dram_addr; // DRAM all 8 chs: 512 experts x 20 strips x (160*9 B) = 14.75 MB/ch

    // Extra per-layer params & states:
    //   GDN: param0_addr (DRAM ch 0) = conv1d_w [2560 x 4 BF16] + A_log [12 F32] + dt_bias [12 F32] + norm_w [128
    //   BF16];
    //        state_addr (DRAM all 8 chs) = FP32 GDN state [96 slices x 8192 B] striped across 8 chs (96 KB/ch);
    //        aux_state_addr (DRAM ch 0) = conv_hist [3 x 2560 F32 = 30720 B]
    //   QSA: param0_addr (DRAM ch 0) = q_norm[256 BF16] + k_norm[256 BF16] + idx_q_norm[128 BF16] + idx_k_norm[128
    //   BF16];
    //        state_addr (DRAM all 8 chs) = KV cache [max_blocks/8][K_blk + V_blk];
    //        aux_state_addr (DRAM ch 0) = raw index K ring [4 x 128 F32] + compressed block K [max_seq/4][128 BF16]
    uint32_t param0_addr;
    uint32_t state_addr;
    uint32_t aux_state_addr;
    uint32_t idx_k_blocks_addr; // QSA DRAM all 8 chs: [max_blocks/8][256 B BF16] compressed block keys
    uint32_t gdn_conv_w_addr;   // GDN DRAM all 8 chs: conv1d_w striped across workers (16 ch x 4 BF16 = 128 B/strip)
    uint32_t state_ckpt_addr;   // GDN DRAM all 8 chs: 4-slot MTP rollback checkpoints (4 x 12 x 8192 B/ch)
    uint32_t aux_ckpt_addr;     // GDN all 8 chs (4 x conv_hist) / QSA ch0 (4 x 10240 B QsaTailState)
    uint32_t state_slot_stride; // per-batch-slot DRAM stride for state_addr (GDN 96 KB/ch, QSA blks_per_ch*blk_bytes)
    uint32_t idx_slot_stride;   // per-batch-slot DRAM stride for idx_k_blocks_addr (QSA) / conv_hist (GDN)
};
static_assert(sizeof(Qwen38LayerDesc) <= 448u);

// PLE descriptor (checkpoint layer 1, stream-sharded across 4 chips).
struct Qwen38PleDesc {
    uint32_t enabled;
    uint32_t norm_key_addr;   // DRAM ch 0: 2560 BF16
    uint32_t norm_query_addr; // DRAM ch 0: 2560 BF16
    uint32_t norm_conv_addr;  // DRAM ch 0: 2560 BF16
    uint32_t conv_w_addr;     // DRAM ch 0: [2560, 4] BF16
    uint32_t conv_hist_addr;  // DRAM ch 0: [9, 2560] BF16 (46080 B)
    uint32_t ple_ckpt_addr;   // DRAM ch 0: 4-slot MTP rollback checkpoints (4 x 46080 B)
    Qwen38MatDesc key_proj;   // [2560, 2560] BFP8 (stream c slice)
    Qwen38MatDesc value_proj; // [2560, 2560] BFP8 (replicated -> zero cross-chip PLE comm!)
};
static_assert(sizeof(Qwen38PleDesc) <= 128u);

// Global descriptor (resident in coordinator L1 right after LayerDesc[49]).
struct Qwen38GlobalDesc {
    Qwen38GrDesc term_gr;      // Backbone terminal GR mixer
    Qwen38GrDesc mtp_term_gr;  // MTP terminal GR mixer
    uint32_t mtp_pre_norm_emb; // DRAM ch 0: 2560 BF16
    uint32_t mtp_pre_norm_hid; // DRAM ch 0: 2560 BF16 (stream c slice of 10240)
    Qwen38MatDesc mtp_fc_emb;  // [2560, 2560] BFP8
    Qwen38MatDesc mtp_fc_hid;  // [2560, 2560] BFP8
    Qwen38MatDesc lm_head;     // [62080, 2560] BFP8 (3880 strips/chip)
    uint32_t rope_addr;        // DRAM ch 0: [max_seq_len][32 x 2 F32] (256 B/pos)
    uint32_t max_seq_len;
    uint32_t max_batch;
    uint32_t logits_dram_addr; // DRAM all 8 chs: optional full logits dump (0 = disabled)
    uint32_t embed_dram_addr;  // DRAM all 8 chs: embed_tokens [248320 x 2560 BF16] striped by tok & 7 (0 = host upload)
    uint32_t pad[4];
};
static_assert(TT_Q38_TOTAL_LAYERS * sizeof(Qwen38LayerDesc) + sizeof(Qwen38GlobalDesc) + sizeof(Qwen38PleDesc) <=
              0x17000u);

// Boot-time configuration written by host to TT_Q38_L1_CONFIG_ADDR on every worker before BRISC release.
struct Qwen38Config {
    uint32_t chip_idx;           // 0..3
    uint32_t num_chips;          // 1 or 4
    uint32_t worker_idx;         // 0..num_workers-1
    uint32_t num_workers;        // 8 (ttsim) or 120 (QB2 silicon)
    uint32_t is_silicon;         // 0 = ttsim, 1 = silicon
    uint32_t dram_ch;            // 0..7
    uint32_t dram_sub;           // 0..(num_workers/8 - 1)
    uint32_t dram_noc;           // 0 or 1
    uint32_t dram_coord;         // NoC coord of assigned DRAM endpoint on dram_noc
    uint32_t coord_noc;          // NoC 0 coord of worker 0 (chip coordinator)
    uint32_t my_noc;             // NoC 0 coord of this worker
    uint32_t mcast_rect[2];      // packed NoC 0 mcast rects
    uint32_t mcast_count[2];     // worker count in each rect
    uint32_t eth_coords[4];      // NoC 0 coords of 4 local ERISC1 cores (CW0, CW1, CCW0, CCW1)
    uint32_t dram_ch0_coords[8]; // NoC 0 endpoint-0 coords for all 8 DRAM channels
    uint32_t layers_dram_addr;   // DRAM ch 0 address of Qwen38LayerDesc[49]
    uint32_t global_dram_addr;   // DRAM ch 0 address of Qwen38GlobalDesc
    uint32_t ple_dram_addr;      // DRAM ch 0 address of Qwen38PleDesc
    uint32_t cast_reserve;       // 0 on silicon, 0x100u on ttsim (multicast path reservation)
    uint32_t worker_coords[120]; // NoC 0 coord of every worker 0..num_workers-1
};
static_assert(sizeof(Qwen38Config) <= 0x400u);

// Command written by host to coordinator's TT_Q38_L1_CMD_ADDR (seq written last).
struct Qwen38Cmd {
    uint32_t seq;
    uint32_t op;
    uint32_t rows;        // R (1..8)
    uint32_t pos;         // sequence position (0..262143)
    uint32_t layer_start; // 0..48
    uint32_t layer_end;   // 1..49
    uint32_t flags;
    // Component test parameters:
    uint32_t test_cols;
    uint32_t test_strips;
    uint32_t test_wfmt;
    uint32_t test_dram_addr;
    uint32_t test_strip_bytes;
    uint32_t test_max_strips_per_w;
    uint32_t test_pos_override; // for QSA pos=4096 sparse gate test!
    uint32_t batch_size;
    int32_t token_ids[TT_Q38_MAX_TOTAL_ROWS];
    uint32_t batch_pos[TT_Q38_MAX_ROWS];
    uint32_t batch_slot[TT_Q38_MAX_ROWS];
};
static_assert(sizeof(Qwen38Cmd) <= 0x400u);

struct Qwen38Top32 {
    int32_t tokens[32];
    float logits[32];
};

// Status written by coordinator to TT_Q38_L1_STATUS_ADDR (done_seq written last).
struct Qwen38Status {
    uint32_t done_seq;
    uint32_t total_cycles;
    uint32_t stage_cycles[8]; // [0]=gr, [1]=gdn, [2]=qsa, [3]=moe, [4]=ple, [5]=ag, [6]=head, [7]=misc
    int32_t top1_tok[TT_Q38_MAX_TOTAL_ROWS];
    float top1_logit[TT_Q38_MAX_TOTAL_ROWS];
    uint32_t qsa_selected_blocks; // diagnostics: number of blocks selected by QSA indexer
    uint32_t moe_top_experts[TT_Q38_TOP_K];
    float trace_rms[16];
    Qwen38Top32 top32_row0;
};
static_assert(sizeof(Qwen38Status) <= 0x800u);
