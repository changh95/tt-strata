// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared L1 memory map, descriptors, commands, and trace structs for Track 2 dedicated
// multi-row `batch_mtp` firmware (`brisc_qwen38_batch_mtp.cpp`): R = 1..32 rows (B = 1..8),
// 8 leads + 112 helpers/chip, ERISC1 2-VC ring collectives, nearest-endpoint DRAM, and TT_LAB_TRACE.
#pragma once

#include <stdint.h>

#include "qb2_eth.h"
#include "qwen38_fw.h"

#define TT_BM_MAX_CHIPS 4u
#define TT_BM_MAX_LEADS 8u
#define TT_BM_MAX_HELPERS 112u
#define TT_BM_MAX_CORES 120u
#define TT_BM_MAX_ROWS 32u
#define TT_BM_MAX_GROUPS 4u
#define TT_BM_MAX_BATCH 8u
#define TT_BM_MAX_MTP_K 4u
#define TT_BM_DRAM_CHANNELS 8u
#define TT_BM_DRAFT_HOT_LOW 256u
#define TT_BM_DRAFT_HOT 264u
#define TT_BM_DRAFT_COLD 3616u

// Opcodes for BmCmd::op.
#define TT_BM_OP_PING 1u
#define TT_BM_OP_BENCH_ETH 2u
#define TT_BM_OP_BENCH_MVMUL 3u
#define TT_BM_OP_GR_TEST 4u
#define TT_BM_OP_GDN_TEST 5u
#define TT_BM_OP_QSA_TEST 6u
#define TT_BM_OP_MOE_TEST 7u
#define TT_BM_OP_PLE_TEST 8u
#define TT_BM_OP_HEAD_TEST 9u
#define TT_BM_OP_MTP_PREFILL 10u
#define TT_BM_OP_MTP_DRAFT 11u
#define TT_BM_OP_ROLLBACK_CKPT 12u
#define TT_BM_OP_FORWARD_FULL 13u
#define TT_BM_OP_CACHE_COPY 14u
#define TT_BM_OP_IQDEC_TEST 15u // tt-strata Q-D D2-a: IQ decode bench (TT_BM_WITH_IQDEC_TEST builds only)
#define TT_BM_OP_STOP 0xFFFFFFFFu

// Flags for BmCmd::flags.
#define TT_BM_FLAG_RELOAD_DESC (1u << 0)
#define TT_BM_FLAG_COMPUTE_HEAD (1u << 1)
#define TT_BM_FLAG_RUN_PLE (1u << 2)
#define TT_BM_FLAG_HOST_EMBED (1u << 3)
#define TT_BM_FLAG_KV_BFP4 (1u << 4)
#define TT_BM_FLAG_TRACE (1u << 5)
#define TT_BM_FLAG_RESET_STATE (1u << 6)
#define TT_BM_FLAG_SAVE_CKPT (1u << 7)
#define TT_BM_FLAG_PLE_ASYNC (1u << 8)
#define TT_BM_FLAG_NEED_TOP32 (1u << 9)
#define TT_BM_FLAG_L1_GDN (1u << 10)     // B=1 fast path: keep user 0 GDN state L1-resident!
#define TT_BM_FLAG_LOAD_STATE (1u << 11) // Cold-path Track 3 -> Track 2 handoff: load DRAM state + handoff H_res!
#define TT_BM_FLAG_PEN_PRESENCE (1u << 12)
#define TT_BM_FLAG_PEN_REPETITION (1u << 13)
#define TT_BM_FLAG_NEED_LSE (1u << 14)
#define TT_BM_FLAG_BENCH_HIFI2 (1u << 15) // HiFi2 BFP8 mode for TT_BM_OP_BENCH_MVMUL (Unified Vision Tower)
#define TT_BM_FLAG_GRAMMAR_MASK (1u << 16) // Per-row ShardedStripMask allow-mask applied BEFORE top-32 & LSE!
#define TT_BM_FLAG_HIFI2 (1u << 17)        // tt-strata Q-L A3: opt-in BFP8 dense matvecs at HiFi2 (mvmul_strip_lofi -> hifi2)
#define TT_BM_FLAG_P2P_PULL_STRESS (1u << 18) // tt-strata Q-L B0/B2: opt-in concurrent PCIe pull stress on helper 55 during P2P
#define TT_BM_FLAG_CPU_LANE (1u << 19)        // tt-strata Q-L B3: CPU expert lane (layers with lane_pick_addr; serving image only)
// tt-strata Q-L B3: the pull-stress helper behind TT_BM_FLAG_P2P_PULL_STRESS is built only on request
// (`make.py --env TT_BM_PULL_STRESS=1` defines TT_BM_WITH_PULL_STRESS=1 for the firmware AND the host), so the serving
// batch_mtp image keeps its bytes for B3; a host built without it refuses TT_Q38_P2P_PULL_STRESS.
#ifndef TT_BM_WITH_PULL_STRESS
#define TT_BM_WITH_PULL_STRESS 0
#endif

// L1 Memory Map (all aligned, strictly <= 0x180000 = 1536 KB).
#define TT_BM_L1_CODE_END_ADDR 0x028000u   // 160 KB: BRISC code + rodata + bss
#define TT_BM_L1_CONFIG_ADDR 0x028000u     // 4 KB: boot-only BmConfig
#define TT_BM_L1_LAYERS_ADDR 0x029000u     // 24 KB: BmLayerDesc[49] + BmGlobalDesc + BmPleDesc
#define TT_BM_L1_CMD_ADDR 0x02F000u        // 1 KB: BmCmd
#define TT_BM_L1_STATUS_ADDR 0x02F400u     // 1 KB: BmStatus (fast header + top1[32])
#define TT_BM_L1_ROUND_FLAG_ADDR 0x02F800u // 64 B: release flag (+16/+32 alternating ring sources)
#define TT_BM_L1_SEQ_SRC_ADDR 0x02F840u    // 64 B: post_sequenced source words (NOC0/NOC1)
#define TT_BM_L1_ETH_DONE_ADDR 0x02F880u   // 64 B: 4 x 16 B ERISC1 completion slots
#define TT_BM_L1_ETH_TRIG_ADDR 0x02F8C0u   // 256 B: ERISC1 trigger staging
#define TT_BM_L1_HANDOFF_ADDR 0x02FA00u    // 3.5 KB: 224 x 16 B peer-to-peer handoff flags
#define TT_BM_L1_ROUND_SEQ_ADDR 0x030800u  // 6 KB: 384 x 16 B root round_collect sequence slots

// Multicast-delivered activation & collective buffers (same addr on all cores, disjoint from private!).
#define TT_BM_L1_X_ACT_ADDR 0x032000u   // 160 KB: [G<=4][160][8][16] BF16 (40 KB/group)
#define TT_BM_X_GROUP_STRIDE 0x00A000u  // 40 KB per 8-row group
#define TT_BM_L1_SUB_BUF_ADDR 0x05A000u // 460 KB: AG_BUF on Root == SUB_BUF on all cores (fits 451 KB R=32!)

// Core-private buffers (0x0CD000 .. 0x170000 = 652 KB, NEVER touched by multicast!).
// --- Leads 0..7 private map ---
#define TT_BM_PCIE_COORD (19u | (24u << 6))
#define TT_BM_L1_LEAD_HRES_ADDR 0x0CD000u // 160 KB: [G<=4][80][8][16] FP32 H_res half (20 KB on gr64)
#define TT_BM_L1_LEAD_NORM_ADDR 0x0F5000u // 80 KB:  [G<=4][80][8][16] BF16 norm_out half
#define TT_BM_L1_LEAD_HCNW_ADDR 0x109000u // 38.4 KB on gr64 (100 x 384 B) / 244 KB fallback
#define TT_BM_L1_P2P_RX_ADDR 0x112800u    // 26 KB on gr64 Root: 2 x (3 x 4352 B) PCIe P2P parity banks!
#define TT_BM_P2P_SLOT_BYTES 0x001100u // 4,352 B/peer -> supports stride_bytes <= 4,096 B (1x5 GR ctrl, Draft, Head!)
#define TT_BM_P2P_BANK_BYTES (3u * TT_BM_P2P_SLOT_BYTES)
#define TT_BM_P2P_MAX_STRIDE 4096u          // Empirically optimal QB2 crossover: <= 4 KB PCIe P2P, > 4 KB ERISC1 ring!
#define TT_BM_L1_LEAD_GR_TMP_ADDR 0x146000u // 4 KB: dedicated GR SFPU/peer scratch (strictly outside PLE_EMB!)
#define TT_BM_L1_LEAD_EXTRA_ADDR 0x147000u  // 164 KB: Root PLE_EMB (<=160 KB) + PLE_SEQ / QSA meta tmp / PLE work
#define TT_BM_L1_PLE_EMB_ADDR 0x147000u     // 160 KB on Chip 0 Root: untouched by Layer 0 GR/GDN/MoE!
#define TT_BM_L1_PLE_SEQ_ADDR 0x16F000u     // 64 B on Chip 0 Root: async PLE upload sequence word
#define TT_BM_L1_TOP32_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x10000u) // 8 KB on Chip 0 Root: all R<=32 rows top-32!
#define TT_BM_L1_LSE_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x12000u)   // 256 B on Chip 0 Root: optional full-vocab LSE!
// --- Helpers 0..111 private map ---
#define TT_BM_L1_W_STAGE_ADDR 0x0CD000u     // 128 KB: 2 x 64 KB double-buffered weight staging
#define TT_BM_W_SLOT_STRIDE 0x010000u       // 64 KB per staging slot
#define TT_BM_L1_W_PREFETCH_ADDR 0x0ED000u  // 64 KB: async next-phase weight prefetch
#define TT_BM_L1_SCRATCH_ADDR 0x0FD000u     // 460 KB (B>1) or 180 KB (B=1 w/ L1 GDN) private compute scratch
#define TT_BM_L1_GDN_STATE_ADDR 0x12A000u   // 248 KB (B=1): 31 x 8 KB L1-resident FP32 GDN state
#define TT_BM_L1_GDN_CONV_B8_ADDR 0x14D000u // 108 KB (B>1): L1-resident GDN conv1d history (36L x B<=8)
#define TT_BM_L1_GDN_CONV_ADDR 0x168000u    // 16 KB (B=1): L1-resident GDN conv1d history (36L)
#define TT_BM_L1_GDN_CW_ADDR 0x16C000u      // 16 KB: L1-cached GDN conv1d weights (36L x 2 x 128 B = 9 KB)

constexpr uint32_t kQsaTailHandoffSlot = 220u; // Strictly inside 224-slot TT_BM_L1_HANDOFF_ADDR (< 224)!

// Per-core TT_LAB_TRACE event ring (top 64 KB of L1 = 4094 events/core).
#define TT_BM_L1_TRACE_ADDR 0x170000u
#define TT_BM_L1_TRACE_BYTES 0x010000u
#define TT_BM_TRACE_MAX_EVENTS 4094u

static_assert(TT_BM_L1_HANDOFF_ADDR + 224u * 16u == TT_BM_L1_ROUND_SEQ_ADDR);
static_assert(kQsaTailHandoffSlot < (TT_BM_L1_ROUND_SEQ_ADDR - TT_BM_L1_HANDOFF_ADDR) / 16u);
static_assert(TT_BM_L1_ROUND_SEQ_ADDR + 384u * 16u == TT_BM_L1_X_ACT_ADDR);
static_assert(TT_BM_L1_X_ACT_ADDR + TT_BM_MAX_GROUPS * TT_BM_X_GROUP_STRIDE == TT_BM_L1_SUB_BUF_ADDR);
static_assert(TT_BM_L1_SUB_BUF_ADDR + 0x73000u == TT_BM_L1_LEAD_HRES_ADDR);
static_assert(TT_BM_L1_LEAD_HCNW_ADDR + 100u * 384u <= TT_BM_L1_P2P_RX_ADDR);
static_assert(TT_BM_L1_P2P_RX_ADDR + 2u * TT_BM_P2P_BANK_BYTES <= TT_BM_L1_LEAD_GR_TMP_ADDR);
static_assert(TT_BM_P2P_MAX_STRIDE + 16u <= TT_BM_P2P_SLOT_BYTES);
static_assert(TT_BM_L1_LEAD_GR_TMP_ADDR + 0x1000u == TT_BM_L1_LEAD_EXTRA_ADDR);
static_assert(TT_BM_L1_PLE_EMB_ADDR + 32u * 5120u == TT_BM_L1_PLE_SEQ_ADDR);
static_assert(TT_BM_L1_SUB_BUF_ADDR + 4u * 8704u <= TT_BM_L1_TOP32_ADDR);
static_assert(TT_BM_L1_TOP32_ADDR + TT_BM_MAX_ROWS * 256u == TT_BM_L1_LSE_ADDR);
static_assert(TT_BM_L1_LSE_ADDR + TT_BM_MAX_ROWS * 8u <= TT_BM_L1_LEAD_HRES_ADDR);
static_assert(TT_BM_L1_GDN_STATE_ADDR + 31u * 8192u == TT_BM_L1_GDN_CONV_ADDR);
static_assert(TT_BM_L1_SCRATCH_ADDR + 0x1E000u + TT_BM_MAX_ROWS * 1024u <= TT_BM_L1_GDN_STATE_ADDR);
static_assert(TT_BM_L1_GDN_CONV_B8_ADDR >= TT_BM_L1_SCRATCH_ADDR + 0x50000u);
static_assert(TT_BM_L1_GDN_CONV_B8_ADDR + 36u * 8u * 384u <= TT_BM_L1_GDN_CONV_ADDR);
static_assert(TT_BM_L1_GDN_CW_ADDR + 0x4000u == TT_BM_L1_TRACE_ADDR);
static_assert(TT_BM_L1_TRACE_ADDR + TT_BM_L1_TRACE_BYTES == 0x180000u);

// tt-strata Q-L B3 CPU expert lane (TT_BM_FLAG_CPU_LANE, serving batch_mtp image; qwen38_cpu_lane_shared.h, qwen38_cpu_lane.h).
// Per layer with lane_pick_addr != 0, every root drops the same CPU experts from its union. Chip 0's root writes the record
// to the host: X_ACT when the MoE stage starts (every lane layer: it is known before the router), then, once the union shows
// CPU experts, the rows' routes, the CPU ids and the header (last, after a fence read). The record goes into a pinned
// device-writable host buffer (lane_rec_host_*: non-posted NoC writes to the PCIe tile, queue273's probe) or, without one,
// into DRAM ch 0 (lane_rec_dram_addr) for the host to read over BAR. Every root then waits for the host's FP32 partial p3
// (host MMIO into its L1 + sequence word) before the owners' sum; the owners add p3 into the shared-expert part before the
// one BF16 rounding. L1 (inside SUB_BUF, above the SwiGLU all-gather, 4 x (11 R x 320 B) <= 0x37000 at R = 16):
#define TT_BM_LANE_MAX_ROWS 16u                                   // the lane runs only for R <= 16 (verify R = 5)
#define TT_BM_LANE_MAX_CPU 16u                                    // CPU experts a layer at most
#define TT_BM_LANE_ROW_BYTES 128u                                 // pick[64] (misses to pull at n misses) + force mask[64]
#define TT_BM_L1_LANE_P3_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x60000u)  // every core: p3 [40 blk][R][16] FP32 (<= 40 KB at R 16)
#define TT_BM_L1_LANE_ROW_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x72400u) // root: this layer's lane row (128 B)
#define TT_BM_L1_LANE_HDR_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x72480u) // root: record header (64 B) + CPU expert ids (64 B)
#define TT_BM_L1_LANE_SEQ_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x72500u) // root: the host's p3 sequence word (= the record tag)
#define TT_BM_L1_LANE_FLAG_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x72540u) // every core: p3-delivered flag (+16: root's mcast source)
#define TT_BM_L1_LANE_TIME_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x72580u) // root chip 0: this layer's timing words (16 B)
#define TT_BM_L1_LANE_FENCE_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x725C0u) // root chip 0: the fence read's landing (64 B)
static_assert(TT_BM_L1_LANE_P3_ADDR + 40u * TT_BM_LANE_MAX_ROWS * 64u <= TT_BM_L1_SUB_BUF_ADDR + 0x70000u);
static_assert(4u * ((TT_Q38_TOP_K + 1u) * TT_BM_LANE_MAX_ROWS * 320u + 256u) <= TT_BM_L1_LANE_P3_ADDR - TT_BM_L1_SUB_BUF_ADDR);
static_assert(TT_BM_L1_LANE_FENCE_ADDR + 64u <= TT_BM_L1_SUB_BUF_ADDR + 0x73000u);
// The record (host buffer or DRAM copy): header | CPU ids | the rows' BmRowRoute (top-k ids, raw logits) | X_ACT (R = 1:
// 5,120 B row-major; else ng x 40 KB tiled) | per-layer timing words [48][16 B]. The host buffer is pinned 2 MiB.
#define TT_BM_LANE_REC_IDS_OFF 0x40u
#define TT_BM_LANE_REC_ROUTES_OFF 0x80u
#define TT_BM_LANE_REC_X_OFF 0x1000u
#define TT_BM_LANE_REC_TIME_OFF 0x18000u
#define TT_BM_LANE_REC_BYTES 0x18400u
static_assert(TT_BM_LANE_REC_ROUTES_OFF + TT_BM_LANE_MAX_ROWS * 80u <= TT_BM_LANE_REC_X_OFF);
static_assert(TT_BM_LANE_REC_X_OFF + 2u * TT_BM_X_GROUP_STRIDE <= TT_BM_LANE_REC_TIME_OFF);
struct BmLaneHdr {
    uint32_t tag;      // (cmd seq << 6) | layer: written last; the host's p3 sequence word repeats it
    uint32_t layer;
    uint32_t rows;
    uint32_t n_cpu;    // CPU experts (ids at +64, ascending selection order: forced first, then misses)
    uint32_t n_miss;   // misses in the union (forced experts excluded)
    uint32_t n_unique; // experts left on the device
    uint32_t top_k;
    uint32_t pad[9];
};
static_assert(sizeof(BmLaneHdr) == 64u);

struct BmTraceEvent {
    uint32_t tag;
    uint32_t arg;
    uint32_t cyc_lo;
    uint32_t cyc_hi;
};
static_assert(sizeof(BmTraceEvent) == 16u);

struct BmTraceHeader {
    uint32_t count;
    uint32_t overflow;
    uint32_t chip_idx;
    uint32_t core_idx;
};
static_assert(sizeof(BmTraceHeader) == 16u);

struct BmGrDesc {
    uint32_t hc_norm_addr;   // DRAM ch 0..3: stream s holds 2560 BF16 w (5120 B)
    uint32_t down_dram_addr; // DRAM all 8 chs: down+inject 5 K-parts (ch = t % 8)
    uint32_t down_strips;    // 21 (with inject) or 20 (terminal)
    uint32_t up_dram_addr;   // DRAM all 8 chs: 40 blocks/chip x 4 strips K=320 BFP8 (ch = blk % 8)
};
static_assert(sizeof(BmGrDesc) == 16u);

struct BmLayerDesc {
    uint32_t is_qsa;
    uint32_t sub_idx;
    BmGrDesc attn_gr;
    BmGrDesc mlp_gr;

    uint32_t proj_dram_addr;
    uint32_t proj_strips;
    uint32_t out_dram_addr;
    uint32_t param0_addr;
    uint32_t gdn_conv_w_addr;
    uint32_t state_addr;        // GDN: [max_batch][12][8192] / QSA: [max_batch][blks_ch][blk_bytes]
    uint32_t aux_state_addr;    // GDN: [max_batch][conv_hist_ch] / QSA all-ch (uslot&7): [ceil(B/8)][10240 B]
    uint32_t idx_k_addr;        // QSA: [max_batch][blks_ch * 256 B]
    uint32_t state_ckpt_addr;   // GDN: [max_batch * 4][12][8192]
    uint32_t aux_ckpt_addr;     // GDN: [max_batch * 4][conv_hist_ch] / QSA all-ch (uslot&7): [ceil(B/8)*4][10240 B]
    uint32_t state_slot_stride; // per-batch-slot DRAM stride for state_addr
    uint32_t aux_slot_stride;   // per-batch-slot DRAM stride for aux_state_addr (GDN) or idx_k_addr (QSA)

    uint32_t router_dram_addr;
    uint32_t router_wfmt;
    uint32_t router_half_bytes;
    uint32_t sh_gu_dram_addr;
    uint32_t sh_gu_wfmt;
    uint32_t sh_gu_strip_bytes;
    uint32_t sh_dn_dram_addr;
    uint32_t sh_dn_wfmt;
    uint32_t sh_dn_strip_bytes;
    uint32_t moe_gu_dram_addr;
    uint32_t moe_dn_dram_addr;
    uint32_t moe_gu_half_addr; // 8-ch perfect-balance half-K region for s=8,9 (num_experts x 11,520 B/ch!)

    // Expert slot table (qwen38_expert_slots.h): the routed-expert addresses above take slot = row[expert id].
    uint32_t moe_slot_tab_addr;   // DRAM ch 0: generation 0's row of this layer (0 = no table: slot = expert id)
    uint32_t moe_slot_gen_stride; // bytes from generation 0's row to generation 1's
    uint32_t moe_ek;              // expert count | top-k << 16 (q38_moe_n_experts / q38_moe_top_k; 0 = 512, 10)
    uint32_t moe_n_slots;         // slots in this layer's expert region
    uint32_t host_layer_off64;    // Q-L B2: (byte offset from host_arena_base) >> 6; 0xFFFFFFFFu = no host backing
    uint32_t lane_pick_addr;      // Q-L B3: DRAM ch 0: generation 0's 128 B lane row (pick[64] + force mask[64]); 0 = no lane
};
static_assert(sizeof(BmLayerDesc) <= 160u);

struct BmPleDesc {
    uint32_t enabled;
    uint32_t norm_key_addr;   // DRAM ch 0..3: 5120 B BF16
    uint32_t norm_query_addr; // DRAM ch 0..3: 5120 B BF16
    uint32_t norm_conv_addr;  // DRAM ch 0..3: 5120 B BF16
    uint32_t conv_w_addr;     // DRAM ch 0..3: [4][2560] BF16 (20480 B)
    uint32_t conv_hist_addr;  // DRAM ch 0..3: [max_batch][9][2560] BF16 (46080 B/slot)
    uint32_t ple_ckpt_addr;   // DRAM ch 0..3: [max_batch * 4][9][2560] BF16
    uint32_t key_proj_addr;   // 160 strips/chip K=2560 BFP8 (ch = s & 7)
    uint32_t val_proj_addr;   // 40 strips/chip K=2560 BFP8 (ch = s & 7)
    uint32_t pad[3];
};

struct BmGlobalDesc {
    BmGrDesc term_gr;
    BmGrDesc mtp_term_gr;
    uint32_t mtp_pre_norm_emb; // DRAM ch 0: 5120 B BF16
    uint32_t mtp_pre_norm_hid; // DRAM ch 0..3: stream s holds 5120 B BF16
    uint32_t mtp_fc_emb_addr;  // DRAM all 8 chs: 40 strips/chip K=2560 BFP8 (sharded across 4 chips!)
    uint32_t mtp_fc_hid_addr;  // DRAM all 8 chs: 40 strips/chip K=2560 BFP8 (sharded across 4 chips!)
    uint32_t lm_head_addr;            // 3880 strips/chip K=2560 BFP8 (ch = s & 7)
    uint32_t lm_head_draft_addr;      // Hybrid MTP draft cold strips (TT_BM_DRAFT_COLD/chip BFP4)
    uint32_t lm_head_draft_bfp8_addr; // Hybrid MTP draft hot strips (TT_BM_DRAFT_HOT/chip BFP8)
    uint32_t lm_head_strips;
    uint32_t rope_addr;       // DRAM ch 0: [max_seq_len][64 F32]
    uint32_t embed_dram_addr; // DRAM all 8 chs: [248320 x 2560 BF16] striped by tok & 7
    uint32_t logits_dram_addr;
    uint32_t max_seq_len;
    uint32_t max_batch;
    uint32_t ttsim_hres_addr;    // 1-lead ttsim DRAM backing for H_res (0 on 8-lead silicon)
    uint32_t ttsim_norm_addr;    // 1-lead ttsim DRAM backing for norm_out (0 on 8-lead silicon)
    uint32_t gen_mask_dram_addr; // all 8 chs: [max_batch][1024 B] sharded seen-gen bitmask (8 KB/chip/user!)
    uint32_t ctx_mask_dram_addr; // all 8 chs: [max_batch][1024 B] sharded seen-ctx bitmask (8 KB/chip/user!)
    uint32_t top32_dram_addr;    // ch 0: fast BAR4 WC (VMOVNTDQA) top-32 + LSE readback staging (16 KB!)
    uint32_t grammar_mask_dram_addr; // all 8 chs: [TT_BM_MAX_ROWS][1024 B] sharded grammar allow-mask (256 KB/chip!)
    // Q-L B2: per-chip pinned host-RAM expert arena (58-bit direct PCIe IOVA) + Chip 0 compact routing log.
    uint32_t host_arena_lo;
    uint32_t host_arena_hi;
    uint32_t host_exp_stride;     // bytes per expert quarter in host arena (691,200 B on TP4)
    uint32_t route_log_dram_addr; // DRAM ch 0 (Chip 0): 48 x (128 or 640 B) packed routing log (0 = off)
    uint32_t lane_rec_dram_addr;  // Q-L B3: DRAM ch 0 (Chip 0): CPU-lane record + per-layer timing (TT_BM_LANE_REC_BYTES; 0 = off)
    uint32_t lane_rec_host_lo;    // Q-L B3: the record's host buffer (pinned device-writable, PCIe IOVA; 0:0 = use the DRAM copy)
    uint32_t lane_rec_host_hi;
};
constexpr uint32_t kBmLayersBytes = TT_Q38_TOTAL_LAYERS * sizeof(BmLayerDesc);
constexpr uint32_t kBmGlobalOff = (kBmLayersBytes + 63u) & ~63u;
constexpr uint32_t kBmPleOff = (kBmGlobalOff + sizeof(BmGlobalDesc) + 63u) & ~63u;
static_assert(kBmPleOff + sizeof(BmPleDesc) <= 0x6000u);

struct BmConfig {
    uint32_t chip_idx;
    uint32_t num_chips;
    uint32_t core_idx;
    uint32_t num_cores;
    uint32_t num_leads;
    uint32_t num_helpers;
    uint32_t is_lead;
    uint32_t helper_idx;
    uint32_t is_silicon;
    uint32_t my_noc0;
    uint32_t root_noc0;
    uint32_t cast_reserve;
    uint32_t mcast_rect[2];
    uint32_t mcast_count[2];
    uint32_t eth_coords[TT_QB2_ETH_LANES];
    uint32_t peer_bar_lo[TT_BM_MAX_CHIPS]; // PCIe P2P BAR0 base of chip c (0 for self)
    uint32_t peer_bar_hi[TT_BM_MAX_CHIPS];
    uint32_t dram_coord[TT_BM_DRAM_CHANNELS];
    uint32_t layers_dram_addr;
    uint32_t global_dram_addr;
    uint32_t ple_dram_addr;
    uint32_t lead_coords[TT_BM_MAX_LEADS];
    uint32_t helper_coords[TT_BM_MAX_HELPERS];
};
static_assert(sizeof(BmConfig) <= 0x1000u);

struct BmCmd {
    uint32_t seq;
    uint32_t op;
    uint32_t rows;       // Total active rows R (1..32)
    uint32_t batch_size; // B active users (1..8)
    uint32_t rows_per_u; // R_u tokens per user (1..5; rows == batch_size * rows_per_u)
    uint32_t layer_start;
    uint32_t layer_end;
    uint32_t flags;
    uint32_t arg0;
    uint32_t arg1;
    uint32_t arg2;
    uint32_t arg3;
    uint32_t arg4;
    uint32_t expert_gen; // expert slot table generation (0 or 1); before presence_penalty, so the short command write has it
    uint32_t user_slot[TT_BM_MAX_BATCH];    // DRAM slot index per user u (0..max_batch-1)
    uint32_t user_pos[TT_BM_MAX_BATCH];     // Starting sequence pos for user u
    uint32_t user_rb_slot[TT_BM_MAX_BATCH]; // Rollback checkpoint slot per user (0..3, or 0xFFFFFFFF = skip!)
    int32_t token_ids[TT_BM_MAX_ROWS];      // Row-major: row r = u * rows_per_u + t
    float presence_penalty;                 // Exact device-side presence penalty on gen_mask
    float repetition_penalty;               // Exact device-side repetition penalty (l <= 0) on ctx_mask
    float inv_repetition_penalty;           // Host-precomputed 1/repetition_penalty (l > 0, zero FDIV on BRISC!)
    float inv_temperature;                  // Host-precomputed 1/temperature (used only when TT_BM_FLAG_NEED_LSE)
    uint32_t spec_pen_cnt[TT_BM_MAX_BATCH]; // Speculative draft tokens preceding current MTP draft step
    int32_t spec_pen_toks[TT_BM_MAX_BATCH][TT_BM_MAX_MTP_K];
    uint32_t grammar_row_mask; // Bit r = 1 iff row r (0..31) has an active ShardedStripMask grammar allow-mask!
};
static_assert(sizeof(BmCmd) <= 0x400u);

struct BmStatus {
    uint32_t done_seq;
    uint32_t total_cycles;
    uint32_t bench_errors;
    uint32_t qsa_selected_blocks;
    uint32_t stage_cycles[8]; // [0]=gr,[1]=gdn,[2]=qsa,[3]=moe,[4]=ple,[5]=eth,[6]=head,[7]=mtp
    int32_t top1_tok[TT_BM_MAX_ROWS];
    float top1_logit[TT_BM_MAX_ROWS];
    uint32_t moe_unique_experts;
    uint32_t pad[3];
};
static_assert(sizeof(BmStatus) <= 0x400u);
