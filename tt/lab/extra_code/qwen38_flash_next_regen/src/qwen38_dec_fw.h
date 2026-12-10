// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared L1 memory map, descriptors, commands, and trace structs for the dedicated
// Track 1 B=1 decode firmware (`brisc_qwen38_decode.cpp`): 8 leads + 112 helpers/chip,
// PCIe P2P lean rounds, nearest-endpoint DRAM, L1-resident GDN state, and TT_LAB_TRACE.
#pragma once

#include <stdint.h>

#include "qwen38_fw.h"

#define TT_DEC_MAX_CHIPS 4u
#define TT_DEC_MAX_LEADS 8u
#define TT_DEC_MAX_HELPERS 112u
#define TT_DEC_MAX_CORES 120u
#define TT_DEC_DRAM_CHANNELS 8u
#define TT_DEC_PCIE_COORD (19u | (24u << 6))

// Opcodes for DecCmd::op.
#define TT_DEC_OP_PING 1u
#define TT_DEC_OP_BENCH_ROUND 2u
#define TT_DEC_OP_BENCH_DRAM 3u
#define TT_DEC_OP_GR_TEST 4u
#define TT_DEC_OP_GDN_TEST 5u
#define TT_DEC_OP_QSA_TEST 6u
#define TT_DEC_OP_MOE_TEST 7u
#define TT_DEC_OP_PLE_TEST 8u
#define TT_DEC_OP_HEAD_TEST 9u
#define TT_DEC_OP_FORWARD_FULL 10u
#define TT_DEC_OP_CACHE_COPY 11u
#define TT_DEC_OP_STOP 0xFFFFFFFFu

// Flags for DecCmd::flags.
#define TT_DEC_FLAG_RELOAD_DESC (1u << 0)
#define TT_DEC_FLAG_COMPUTE_HEAD (1u << 1)
#define TT_DEC_FLAG_RUN_PLE (1u << 2)
#define TT_DEC_FLAG_HOST_EMBED (1u << 3)
#define TT_DEC_FLAG_KV_BFP4 (1u << 4)
#define TT_DEC_FLAG_TRACE (1u << 5)
#define TT_DEC_FLAG_RESET_STATE (1u << 6)
#define TT_DEC_FLAG_DUMP_LOGITS (1u << 7)
#define TT_DEC_FLAG_PLE_ASYNC (1u << 8)
#define TT_DEC_FLAG_LOAD_STATE (1u << 9) // Cold-path Track 3 -> Track 1 handoff: load DRAM state into L1!
#define TT_DEC_FLAG_NEED_TOP32 (1u << 10)
#define TT_DEC_FLAG_PEN_PRESENCE (1u << 11)
#define TT_DEC_FLAG_PEN_REPETITION (1u << 12)
#define TT_DEC_FLAG_NEED_LSE (1u << 13)
#define TT_DEC_FLAG_GRAMMAR_MASK (1u << 14)
#define TT_DEC_FLAG_HIFI2 (1u << 15) // tt-strata Q-L A3: opt-in Row1 BFP8 matvecs at HiFi2 (MTP-0 parity)

// L1 Memory Map (all 4 KB aligned, strictly < 0x180000).
#define TT_DEC_L1_CODE_END_ADDR 0x028000u    // 160 KB: BRISC code + rodata + bss
#define TT_DEC_L1_CONFIG_ADDR 0x028000u      // 4 KB: boot-only DecConfig
#define TT_DEC_L1_LAYERS_ADDR 0x029000u      // 24 KB: DecLayerDesc[49] + DecGlobalDesc + DecPleDesc
#define TT_DEC_L1_CMD_ADDR 0x02F000u         // 1 KB: DecCmd
#define TT_DEC_L1_STATUS_ADDR 0x02F400u      // 1 KB: DecStatus
#define TT_DEC_L1_ROUND_FLAG_ADDR 0x02F800u  // 64 B: release flag (+16/+32/+48 alternating sources)
#define TT_DEC_L1_SEQ_SRC_ADDR 0x02F840u     // 64 B: helper post_sequenced source word
#define TT_DEC_L1_HANDOFF_ADDR 0x02F880u     // 1920 B: 120 x 16 B peer-to-peer handoff flags
#define TT_DEC_L1_ROUND_SEQ_ADDR 0x030000u   // 8 KB: 512 x 16 B root round_collect sequence slots
#define TT_DEC_L1_ROUND_STAGE_ADDR 0x032000u // 32 KB: root gather stage + PCIe send source
#define TT_DEC_L1_ROUND_RX_ADDR 0x03A000u    // 64 KB: 2 x 32 KB parity-alternating PCIe RX buffers
#define TT_DEC_ROUND_RX_PARITY 0x008000u     // 32 KB per parity bank

// Multicast-delivered activation buffers (same addr on all cores -> single cast_all dual-NoC mcast).
#define TT_DEC_L1_GR_NORM_ADDR 0x04A000u // 24 KB: 4 x 5120 B BF16 norm_res[0..3]
#define TT_DEC_L1_GR_CTRL_ADDR 0x050000u // 4 KB: 320 BF16 controls + 4 FP32 inject logits
#define TT_DEC_L1_X_ACT_ADDR 0x051000u   // 8 KB: 2560 BF16 sublayer input / output
#define TT_DEC_L1_SUB_BUF_ADDR 0x053000u // 20 KB: GDN/QSA proj/heads, MoE routes/hidden, PLE emb
#define TT_DEC_L1_QSA_PKT_ADDR 0x058000u // 16 KB: QsaAttnPkt

// Core-private buffers (never touched by multicast!).
#define TT_DEC_L1_LEAD_HRES_ADDR 0x05C000u  // 64 KB: leads own FP32 H_res[s]+hc_norm; helpers use as W_PREFETCH
#define TT_DEC_L1_W_PREFETCH_ADDR 0x05C000u // 64 KB: helper async next-phase weight prefetch buffer
#define TT_DEC_L1_W_STAGE_ADDR 0x06C000u    // 128 KB: 2 x 64 KB double-buffered weight staging
#define TT_DEC_W_SLOT_STRIDE 0x010000u      // 64 KB per staging slot
#define TT_DEC_L1_SCRATCH_ADDR 0x08C000u    // 176 KB: private compute scratch
#define TT_DEC_L1_GDN_CONV_ADDR 0x0B8000u   // 16 KB: L1-resident GDN conv1d history (36L)
#define TT_DEC_L1_GDN_STATE_ADDR 0x0BC000u  // 256 KB: L1-resident FP32 GDN state (31 x 8 KB = 248 KB)
#define TT_DEC_L1_GDN_PARAMS_ADDR 0x0FC000u // 16 KB: helper GDN params staging
#define TT_DEC_L1_EXTRA_ADDR 0x100000u      // 256 KB: extra scratch / bench payload
#define TT_DEC_L1_SLOT_ROW_ADDR 0x130000u   // 1 KB on the Root: the MoE layer's expert slot row (above the 12 QSA tails' end)
#define TT_DEC_L1_PLE_EMB_ADDR 0x138000u    // 8 KB on Chip 0 Root: host-uploaded PLE emb (untouched by Layer 0!)
#define TT_DEC_L1_PLE_SEQ_ADDR 0x139400u    // +5120 B: host-written cmd.seq signaling async PLE upload complete!
#define TT_DEC_L1_TRACE_ADDR 0x140000u      // 128 KB: per-core TT_LAB_TRACE event ring
#define TT_DEC_L1_TRACE_BYTES 0x020000u
#define TT_DEC_TRACE_MAX_EVENTS 8190u

static_assert(TT_DEC_L1_HANDOFF_ADDR + 120u * 16u <= TT_DEC_L1_ROUND_SEQ_ADDR);
static_assert(TT_DEC_L1_ROUND_RX_ADDR + 2u * TT_DEC_ROUND_RX_PARITY == TT_DEC_L1_GR_NORM_ADDR);
static_assert(TT_DEC_L1_W_STAGE_ADDR + 2u * TT_DEC_W_SLOT_STRIDE == TT_DEC_L1_SCRATCH_ADDR);
static_assert(TT_DEC_L1_GDN_STATE_ADDR + 31u * 8192u <= TT_DEC_L1_GDN_PARAMS_ADDR);
static_assert(97u * 2560u <= TT_DEC_L1_EXTRA_ADDR - TT_DEC_L1_GDN_CONV_ADDR); // Leads cache 97 BF16 hc_norm halves!
static_assert(TT_DEC_L1_TRACE_ADDR + TT_DEC_L1_TRACE_BYTES <= 0x180000u);
static_assert(TT_DEC_L1_EXTRA_ADDR + 0x10000u + 12u * 10240u <= TT_DEC_L1_SLOT_ROW_ADDR &&
              TT_DEC_L1_EXTRA_ADDR + 4u * 46080u <= TT_DEC_L1_SLOT_ROW_ADDR &&
              TT_DEC_L1_SLOT_ROW_ADDR + TT_Q38_SLOT_ROW_BYTES <= TT_DEC_L1_PLE_EMB_ADDR); // QSA tails, PLE conv history

struct DecTraceEvent {
    uint32_t tag;
    uint32_t arg;
    uint32_t cyc_lo;
    uint32_t cyc_hi;
};
static_assert(sizeof(DecTraceEvent) == 16u);

struct DecTraceHeader {
    uint32_t count;
    uint32_t overflow;
    uint32_t chip_idx;
    uint32_t core_idx;
};
static_assert(sizeof(DecTraceHeader) == 16u);

// Compact B=1 Gated Residual descriptor (replicated 4-stream H_res, 5 K-parts down+inject, 40 blocks/chip up).
struct DecGrDesc {
    uint32_t hc_norm_addr;   // DRAM ch 0..3: stream s holds 2560 BF16 w (5120 B on ch s; 1+w applied in SFPU)
    uint32_t down_dram_addr; // DRAM all 8 chs: down+inject 5 K-parts (part p at ch = p % 8)
    uint32_t down_strips;    // 21 (with inject) or 20 (terminal)
    uint32_t up_dram_addr;   // DRAM all 8 chs: 40 blocks/chip x 4 strips of K=320 BFP8 (ch = blk % 8)
};
static_assert(sizeof(DecGrDesc) == 16u);

// Compact per-layer decode descriptor (49 layers * 224 B = 10,976 B << 24 KB!).
struct DecLayerDesc {
    uint32_t is_qsa;
    uint32_t sub_idx;
    DecGrDesc attn_gr;
    DecGrDesc mlp_gr;

    // Attention / GDN:
    uint32_t proj_dram_addr; // GDN: 258 strips K=2560 BFP8; QSA: 264 strips K=2560 BFP8 (ch = s % 8)
    uint32_t proj_strips;
    uint32_t out_dram_addr;   // GDN/QSA: 40 output blocks/chip x 2 K-halves (K=3072 BFP8, ch = (blk*2+h) % 8)
    uint32_t param0_addr;     // DRAM ch 0: GDN A_log+dt_bias+norm_w (384 B) / QSA q,k,iq,ik norms (1536 B)
    uint32_t gdn_conv_w_addr; // GDN DRAM all 8 chs: conv1d weights for 160 qkv strips (ch = s % 8)
    uint32_t state_addr;      // QSA DRAM all 8 chs: KV cache; GDN fallback DRAM state (ttsim)
    uint32_t aux_state_addr;  // QSA DRAM ch 0: QsaTailState (10240 B); GDN fallback conv_hist (ttsim)
    uint32_t idx_k_addr;      // QSA DRAM all 8 chs: 16-blk BF16 compressed block keys

    // MoE (fused 33-strip router + sh_gate, 10-pair/chip sh_gu, 512 TP4 routed gu, 40-block K=640 down):
    uint32_t router_dram_addr;  // 33 strips x 2 K-halves (K=1280, ch = (s*2+h) % 8)
    uint32_t router_wfmt;       // TT_Q38_WFMT_BF16 / BFP8 / BFP4
    uint32_t router_half_bytes; // bytes per K=1280 half-strip (64B aligned)
    uint32_t sh_gu_dram_addr;   // 20 strips (10 gate + 10 up, K=2560, ch = s % 8)
    uint32_t sh_gu_wfmt;        // TT_Q38_WFMT_BFP8 / BFP4
    uint32_t sh_gu_strip_bytes;
    uint32_t sh_dn_dram_addr; // 40 output blocks/chip, K=640 (ch = blk % 8)
    uint32_t sh_dn_wfmt;      // TT_Q38_WFMT_BFP8 / BFP4
    uint32_t sh_dn_strip_bytes;
    uint32_t moe_gu_dram_addr; // 512 experts x 20 strips/chip (K=2560 BFP4, pair-striped across 8 chs)
    uint32_t moe_dn_dram_addr; // 512 experts x 40 blocks/chip (K=640 BFP4 = 5760 B, ch = blk % 8)
    uint32_t moe_gu_half_addr; // Optional Track 2 single-copy half-K s=8,9 region (0 = Track 1 bijective pairs)
    uint32_t out_is_2seg;      // Optional Track 2 2-segment (96+96 K-tile) out_proj layout (0 = 128+64)

    // Expert slot table (qwen38_expert_slots.h): the routed-expert addresses above take slot = row[expert id].
    uint32_t moe_slot_tab_addr;   // DRAM ch 0: generation 0's row of this layer (0 = no table: slot = expert id)
    uint32_t moe_slot_gen_stride; // bytes from generation 0's row to generation 1's
    uint32_t moe_ek;              // expert count | top-k << 16 (q38_moe_n_experts / q38_moe_top_k; 0 = 512, 10)
    uint32_t moe_n_slots;         // slots in this layer's expert region
    uint32_t host_layer_off64;    // Q-L B2: (byte offset from host_arena_base) >> 6; 0xFFFFFFFFu = no host backing
};
static_assert(sizeof(DecLayerDesc) <= 160u);

struct DecPleDesc {
    uint32_t enabled;
    uint32_t norm_key_addr;   // DRAM ch 0..3: stream s holds 2560 BF16
    uint32_t norm_query_addr; // DRAM ch 0..3: stream s holds 2560 BF16
    uint32_t norm_conv_addr;  // DRAM ch 0..3: stream s holds 2560 BF16
    uint32_t conv_w_addr;     // DRAM ch 0..3: stream s holds [2560, 4] BF16
    uint32_t conv_hist_addr;  // DRAM ch 0..3: stream s holds [9, 2560] BF16
    uint32_t key_proj_addr;   // 640 strips total -> 160 strips/chip K=2560 BFP8 (ch = s % 8)
    uint32_t val_proj_addr;   // 160 strips replicated K=2560 BFP8 (ch = s % 8)
};

struct DecGlobalDesc {
    DecGrDesc term_gr;
    uint32_t lm_head_addr;     // 3880 strips/chip K=2560 BFP8 (ch = s % 8, 485 strips/ch)
    uint32_t lm_head_strips;   // 3880 (or smaller in synthetic checks)
    uint32_t rope_addr;        // DRAM ch 0: [max_seq_len][64 F32]
    uint32_t embed_dram_addr;  // DRAM all 8 chs: [248320 x 2560 BF16] striped by tok & 7
    uint32_t logits_dram_addr; // optional logits dump
    uint32_t max_seq_len;
    uint32_t gen_mask_dram_addr; // all 8 chs: sharded 248K seen-gen bitmask (1,024 B/ch on 4ch = 8 KB/chip!)
    uint32_t ctx_mask_dram_addr; // all 8 chs: sharded 248K seen-ctx bitmask (1,024 B/ch on 4ch = 8 KB/chip!)
    uint32_t grammar_mask_dram_addr; // all 8 chs: sharded 248K grammar allow-mask (1,024 B/ch on 4ch = 8 KB/chip!)
    // Q-L B2: per-chip pinned host-RAM expert arena (58-bit direct PCIe IOVA) + Chip 0 compact routing log.
    uint32_t host_arena_lo;
    uint32_t host_arena_hi;
    uint32_t host_exp_stride;     // bytes per expert quarter in host arena (691,200 B on TP4)
    uint32_t route_log_dram_addr; // DRAM ch 0 (Chip 0): 48 x 128 B packed routing log (0 = off)
};
constexpr uint32_t kDecLayersBytes = TT_Q38_TOTAL_LAYERS * sizeof(DecLayerDesc);
constexpr uint32_t kDecGlobalOff = (kDecLayersBytes + 63u) & ~63u;
constexpr uint32_t kDecPleOff = (kDecGlobalOff + sizeof(DecGlobalDesc) + 63u) & ~63u;
static_assert(kDecPleOff + sizeof(DecPleDesc) <= 0x6000u);

// Boot-time configuration written by host to TT_DEC_L1_CONFIG_ADDR on every core.
struct DecConfig {
    uint32_t chip_idx;    // 0..3
    uint32_t num_chips;   // 1 or 4
    uint32_t core_idx;    // 0..num_cores-1 (0..num_leads-1 = leads, num_leads.. = helpers)
    uint32_t num_cores;   // 8 (ttsim) or 120 (silicon)
    uint32_t num_leads;   // 1 (ttsim) or 8 (silicon)
    uint32_t num_helpers; // 7 (ttsim) or 112 (silicon)
    uint32_t is_lead;     // 1 if core_idx < num_leads
    uint32_t helper_idx;  // 0..num_helpers-1 (valid if !is_lead)
    uint32_t is_silicon;  // 0 = ttsim, 1 = silicon
    uint32_t my_noc0;
    uint32_t root_noc0;     // Lead 0 NoC0 coord (BAR0 window 0 PCIe P2P target!)
    uint32_t cast_reserve;  // 0 on silicon, 0x100u on ttsim
    uint32_t mcast_rect[2]; // NoC0 rects covering ALL num_cores
    uint32_t mcast_count[2];
    uint32_t dram_coord[8];                 // Nearest DRAM NoC0 endpoint for EACH of the 8 channels from this core!
    uint32_t peer_bar_lo[TT_DEC_MAX_CHIPS]; // PCIe P2P BAR0 base of chip c (0 for self)
    uint32_t peer_bar_hi[TT_DEC_MAX_CHIPS];
    uint32_t layers_dram_addr;
    uint32_t global_dram_addr;
    uint32_t ple_dram_addr;
    uint32_t lead_coords[TT_DEC_MAX_LEADS];
    uint32_t helper_coords[TT_DEC_MAX_HELPERS];
};
static_assert(sizeof(DecConfig) <= 0x1000u);

struct DecCmd {
    uint32_t seq;
    uint32_t op;
    uint32_t pos;
    uint32_t layer_start;
    uint32_t layer_end;
    uint32_t flags;
    int32_t token_id;
    // Bench / component test parameters:
    uint32_t arg0;
    uint32_t arg1;
    uint32_t arg2;
    uint32_t arg3;
    uint32_t arg4;
    uint32_t expert_gen; // expert slot table generation (0 or 1) for the whole command
};
static_assert(sizeof(DecCmd) <= 0x400u);

struct DecStatus {
    uint32_t done_seq;
    uint32_t total_cycles;
    uint32_t bench_errors;
    uint32_t stage_cycles[8];
    int32_t top1_tok;
    float top1_logit;
    uint32_t qsa_selected_blocks;
    uint32_t moe_top_experts[TT_Q38_TOP_K];
    Qwen38Top32 top32;
    float lse_m;
    float lse_s;
};
static_assert(sizeof(DecStatus) <= 0x400u);
