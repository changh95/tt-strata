// tt-strata Q-D D3: the DeepSeek decode image's L1 map, opcodes and limits (brisc_ds41_bm.cpp; docs/tt/deepseek-lab.md "D3-0").
// The image reuses batch_mtp's generic firmware (qwen38_bm_noc/eth/mvmul/mvmul_run/sfpu.h) and therefore its control map
// (config, command, status, round flags, ERISC slots, X_ACT, SUB_BUF, trace: qwen38_bm_fw.h). What changes is the helpers' private
// L1 (0x0CD000 .. 0x170000), which Qwen splits into 2 x 64 KB weight staging, a 64 KB prefetch and GDN state: DeepSeek has no GDN,
// and its BFP8 strips reach K = 8,192 (139,264 B: wo_b) and its BF16 router strips 163,840 B, so the staging slots are 160 KB.
#pragma once

#include <stdint.h>

#include "ds41_fw.h"
#include "qwen38_bm_fw.h"

// Opcodes for BmCmd::op (the same command block and status as batch_mtp; values distinct from TT_BM_OP_*).
#define TT_DS41_OP_PING TT_BM_OP_PING                 // shared: every image answers ping
#define TT_DS41_OP_BENCH_MVMUL 0x41u                  // strips from DRAM through the 160 KB staging slots (D3-3 a)
#define TT_DS41_OP_MHC_TEST 0x42u                     // one mHC sub-block: mixes, Sinkhorn, normed pre-mix, post (D3-3 b)
#define TT_DS41_OP_ATTN_WIN_TEST 0x43u                // one attention sub-block from the normed input to its output (D3-3 c, d)
#define TT_DS41_OP_MOE_TEST 0x44u                     // one MoE sub-block from the normed input to its output (D3-3 e)
#define TT_DS41_OP_TAIL_TEST 0x45u                    // the Engram add (arg1 0) or the final collapse + head + argmax (arg1 1) (D3-3 f, g)
#define TT_DS41_OP_PF_MM_TEST 0x46u                   // the prefill strip matmul over m tokens, 32 a pass (D3-5b-1)
#define TT_DS41_OP_PF_MHC_TEST 0x47u                  // mHC pre + post over n tokens (D3-5b-2): arg0 the Ds41PfMhc in DRAM
#define TT_DS41_OP_PF_KV_TEST 0x48u                   // attention's KV step over a chunk (D3-5b-3a): arg0 Ds41PfAttn, arg1 the misc block
#define TT_DS41_OP_PF_ATTN_TEST 0x49u                 // KV step + attention core over a chunk (D3-5b-3d): args as PF_KV_TEST
#define TT_DS41_OP_PF_MOE_TEST 0x4Au                  // MoE over a chunk (D3-5b-4): arg0 Ds41PfMoe, arg1 the MoE misc block
#define TT_DS41_OP_PF_COLD_TEST 0x4Bu                 // IQ strips pulled from a pinned arena, decoded, multiplied (D3-5b-5a)
#define TT_DS41_OP_FORWARD 0x50u                      // one token through the model (D3-4): arg0 the global desc, arg1 the position
#define TT_DS41_OP_FORWARD_PF 0x51u                   // a chunk of the prompt through the layers (D3-5b-6): arg0 the global desc, arg1 Ds41PfFwd
#define TT_DS41_OP_FORWARD_VERIFY 0x52u               // Wave 2-1: T <= 6 tokens verify window: arg0 gdesc, arg1 Ds41VerifyDesc, arg2 flags
#define TT_DS41_OP_ROLLBACK 0x53u                     // Wave 2-1: restore ring[keep..T-1] & ratio-2 state[keep-1]: arg0 gdesc, arg1 vdesc, arg2 keep
#define TT_DS41_OP_DSPARK_SEED 0x54u                  // Wave 2-2: seed DSpark 3 rings from trunk taps: arg0 gdesc, arg1 dspark_desc, arg2 n, layer_start p0, layer_end tap_dram
#define TT_DS41_OP_DSPARK_DRAFT 0x55u                 // Wave 2-2: DSpark draft (T<=5): arg0 gdesc, arg1 dspark_desc, arg2 y_tok, rows T, layer_start p0, layer_end flags
#define TT_DS41_OP_WARM_SWAP 0x56u                    // Phase S3: 112-helper PCIe DMA expert swap from pinned host staging -> GDDR6: arg0 desc_dram, arg1 n_ops

// Helpers' private map (never multicast; leads keep batch_mtp's lead map).
#define TT_DS41_L1_W_STAGE_ADDR 0x0CD000u             // 320 KB: 2 x 160 KB double-buffered weight staging
#define TT_DS41_W_SLOT_STRIDE 0x028000u               // 160 KB a slot: a BFP8 strip up to K = 9,637, BF16 up to K = 5,120
#define TT_DS41_L1_SCRATCH_ADDR 0x11D000u             // 332 KB: private compute scratch (matvec outputs, SFPU work)
#define TT_DS41_L1_SCRATCH_END TT_BM_L1_TRACE_ADDR

// Inside the helpers' scratch: general matvec outputs, then the mHC owners' buffers (ds41_mhc.h).
#define TT_DS41_L1_GEN_SCRATCH_ADDR TT_DS41_L1_SCRATCH_ADDR     // 64 KB
#define TT_DS41_L1_MHC_FN_ADDR 0x12D000u                        // 24 KB: the owner's hc_fn block [24][4][64] F32
#define TT_DS41_L1_MHC_H_ADDR 0x133000u                         // 1 KB: the owner's state h [4][64] F32 (persistent)
#define TT_DS41_L1_MHC_X_ADDR 0x133400u                         // 256 B: x [64] F32 (this sub-block's pre-mix)
#define TT_DS41_L1_MHC_W_ADDR 0x133500u                         // 256 B: norm weight [64] F32
#define TT_DS41_L1_MHC_Y_ADDR 0x133600u                         // 256 B: the sub-block output y [64] F32 (test op)
#define TT_DS41_L1_MHC_PART_ADDR 0x133700u                      // 128 B: the owner's partials
#define TT_DS41_L1_MHC_XN_ADDR 0x133780u                        // 128 B: normed x [64] BF16
#define TT_DS41_L1_MHC_PRE_ADDR 0x133800u                       // 16 B: the pre-mix the owner applies next (persistent)
#define TT_DS41_L1_MHC_MISC_ADDR 0x133840u                      // 192 B: root's copy of base[24], scale[3], eps, hc_eps
#define TT_DS41_L1_ENG_QK_ADDR 0x133A00u                        // 1 KB: the owner's Engram q * k weights [4][64] F32
#define TT_DS41_L1_MHC_END 0x134000u
// Window attention (ds41_attn.h), helpers' private buffers inside the general scratch (after the 8 x 64 B matvec outputs).
#define TT_DS41_L1_ATT_KV_ADDR 0x11E000u                        // 32 KB: up to 32 latent rows [32][512] BF16
#define TT_DS41_L1_ATT_Q_ADDR 0x126000u                         // 2 KB: q of the helper's head [512] F32
#define TT_DS41_L1_ATT_PART_ADDR 0x126800u                      // 2,112 B: the helper's partial [m, l, o[512], pad]
#define TT_DS41_L1_ATT_PARTS_ADDR 0x127100u                     // 14,784 B: a merger's 7 partials
#define TT_DS41_L1_ATT_OUT_ADDR 0x12AC00u                       // 2 KB: a merger's head output [512] F32, then BF16
#define TT_DS41_L1_ATT_END 0x12B400u
#define TT_DS41_L1_ATT_CMASK_ADDR 0x124000u                      // 8 KB (after the indexer's q and keys): layer 20's candidate bits
// Multicast destinations and root buffers inside SUB_BUF (the same address on every core).
#define TT_DS41_L1_ATT_QSTRIP_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x08000u)     // Phase 1-A: Q [16 heads][512] BF16 strip (16 KB; after step 3b)
#define TT_DS41_L1_ATT_ROOT_PARTS_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x10000u) // root: attention Step 4 workspace (240 KB up to HEADS_DBG)
#define TT_DS41_L1_ATT_SCORES_ADDR TT_DS41_L1_ATT_ROOT_PARTS_ADDR         // Phase 1-A: QK scores [<=80 chunks x 8][16] F32 (40 KB)
#define TT_DS41_L1_ATT_P_ADDR (TT_DS41_L1_ATT_ROOT_PARTS_ADDR + 0x0A000u) // Phase 1-A: P [16][640] BF16 + rden (16 x 1,344 B = 21.5 KB)
#define TT_DS41_L1_ATT_PVPART_ADDR (TT_DS41_L1_ATT_ROOT_PARTS_ADDR + 0x10000u) // Phase 1-A: PV partials [8 slices][5 blks][4 KB] (160 KB)
#define TT_DS41_L1_ATT_HEADS_DBG_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x4C000u)  // root (test op): the 16 heads' outputs, BF16 [8192]
#define TT_DS41_L1_ATT_TOPK_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x58000u)        // every core: the compressed rows attended [count][512] u32
#define TT_DS41_L1_MOE_PICKS_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x5A000u)       // every core: this token's routed experts (Ds41MoePicks)
#define TT_DS41_L1_MOE_H_AG_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x20000u)        // every core: the 7 experts' SwiGLU outputs, gathered [4][8 KB]
#define TT_DS41_L1_ATT_MISC_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x5C000u)        // every core: the layer's desc + norms + sinks + RoPE (16 KB)
#define TT_DS41_L1_HEAD_LOGITS_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x10000u)     // root: this chip's 32,320 logits (129,280 B)
#define TT_DS41_L1_HEAD_AG_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x8000u)          // every root: each chip's (logit, token) in 64 B
#define TT_DS41_L1_ATT_IXQ_AG_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x8000u)       // every core: the indexer's q, gathered [4][64][16] FP32
#define TT_DS41_L1_ATT_PAIRS_AG_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0xC000u)     // every core: each chip's top-512 (score, row), gathered
// The root's private scratch (lead 0's L1 above batch_mtp's P2P receive banks; no multicast lands here).
#define TT_DS41_L1_ROOT_VEC_ADDR 0x119000u           // 16 KB: qa [1280], kv [512], cmp kv [512], cmp score [512], latent [512], key [128]
#define TT_DS41_L1_ROOT_STATE_ADDR 0x11D000u         // 8 KB: a ratio-2 compressor's ks [2][512], ss [2][512] FP32
#define TT_DS41_CMP_STATE_BYTES 8192u
#define TT_DS41_L1_ROOT_IXK_ADDR 0x11F000u           // 16 KB: 16 rows of ix_wk (BF16 [16][512]) at a time
#define TT_DS41_L1_ROOT_SCORES_ADDR 0x123000u        // 64 KB: the root's selection scratch (a 1,024-value piece, a histogram, block
                                                     // scores, the candidate bits; D4a-1: the scores themselves are in DRAM)
#define TT_DS41_L1_ROOT_SEL_ADDR 0x133000u           // 16 KB: top-k pairs (local, then merged)
#define TT_DS41_L1_ROOT_BITS_ADDR 0x13C800u          // 20 KB (after ROOT_END): the ascending-rows bitmap (< 163,840 rows)
#define TT_DS41_L1_LANE_P3_ADDR 0x13B000u            // root: the CPU lane's partial for this chip [1280] FP32 (the host writes it)
#define TT_DS41_L1_LANE_SEQ_ADDR 0x13C400u           // root: the lane's sequence word (the host writes it after the partial)
// Phase 2B: ping-pong cold-arena streaming handshake during OP_FORWARD_PF (aliases LANE_SEQ, idle during prefill).
#define TT_DS41_L1_PF_COLD_RDY_ADDR (TT_DS41_L1_LANE_SEQ_ADDR + 0x00u)    // host writes (cmd_tag | layer) after filling slot (layer & 1)
#define TT_DS41_L1_PF_COLD_DONE_ADDR (TT_DS41_L1_LANE_SEQ_ADDR + 0x10u)   // root writes (cmd_tag | layer) after cold_dn finishes layer
#define TT_DS41_L1_ROPE_ADDR 0x13C500u               // root: this token's cos / sin: plain at pos, YaRN at pos, YaRN at pos - 1 (3 x 256 B)
#define TT_DS41_L1_ROOT_END 0x13C800u
#define TT_DS41_MAX_CMP_ROWS 1048576u                 // Phase 2B: full native 1M context (Shell sort + sorted cblks[2048] have no bitmap cap)
#define TT_DS41_L1_MHC_PARTS_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x60000u)   // root: 80 x 128 B owner partials
#define TT_DS41_L1_MHC_PARAMS_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x63000u)  // every core: Ds41MhcParams (128 B)
#define TT_DS41_L1_MHC_PSRC_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x63080u)    // root: the multicast source copy

static_assert(TT_DS41_L1_W_STAGE_ADDR == TT_BM_L1_W_STAGE_ADDR);
static_assert(TT_DS41_L1_GEN_SCRATCH_ADDR + 0x10000u == TT_DS41_L1_MHC_FN_ADDR);
static_assert(TT_DS41_L1_MHC_FN_ADDR + 24u * 1024u == TT_DS41_L1_MHC_H_ADDR);
static_assert(TT_DS41_L1_MHC_MISC_ADDR + 192u <= TT_DS41_L1_ENG_QK_ADDR && TT_DS41_L1_ENG_QK_ADDR + 1024u <= TT_DS41_L1_MHC_END);
static_assert(TT_DS41_L1_MHC_END <= TT_DS41_L1_SCRATCH_END);
static_assert(TT_DS41_L1_MHC_PARTS_ADDR + 80u * 128u <= TT_DS41_L1_MHC_PARAMS_ADDR);
static_assert(TT_DS41_L1_GEN_SCRATCH_ADDR + 8u * 64u <= TT_DS41_L1_ATT_KV_ADDR && TT_DS41_L1_ATT_END <= TT_DS41_L1_MHC_FN_ADDR);
static_assert(TT_DS41_L1_ATT_QSTRIP_ADDR + 16384u <= TT_DS41_L1_ATT_ROOT_PARTS_ADDR);
static_assert(TT_DS41_L1_ATT_SCORES_ADDR + 80u * 512u <= TT_DS41_L1_ATT_P_ADDR);
static_assert(TT_DS41_L1_ATT_P_ADDR + TT_DS41_HEADS_CHIP * 1344u <= TT_DS41_L1_ATT_PVPART_ADDR);
static_assert(TT_DS41_L1_ATT_PVPART_ADDR + 8u * 5u * 4096u <= TT_DS41_L1_ATT_HEADS_DBG_ADDR);
static_assert(TT_DS41_L1_ATT_ROOT_PARTS_ADDR + 112u * 2112u <= TT_DS41_L1_ATT_HEADS_DBG_ADDR);
static_assert(TT_DS41_L1_ATT_PART_ADDR + 2112u <= TT_DS41_L1_ATT_PARTS_ADDR);
static_assert(TT_DS41_L1_ATT_PARTS_ADDR + 7u * 2112u <= TT_DS41_L1_ATT_OUT_ADDR);
static_assert(TT_DS41_L1_ATT_OUT_ADDR + 2048u <= TT_DS41_L1_ATT_END);
static_assert(TT_DS41_L1_ATT_HEADS_DBG_ADDR + 16384u <= TT_DS41_L1_ATT_MISC_ADDR);
static_assert(TT_DS41_L1_ATT_MISC_ADDR + 16384u <= TT_DS41_L1_MHC_PARTS_ADDR);
static_assert(TT_DS41_L1_ATT_HEADS_DBG_ADDR + 16384u <= TT_DS41_L1_ATT_TOPK_ADDR && TT_DS41_L1_ATT_TOPK_ADDR + 2112u <= TT_DS41_L1_ATT_MISC_ADDR);
static_assert(TT_DS41_L1_ATT_IXQ_AG_ADDR + 4u * 4096u <= TT_DS41_L1_ATT_PAIRS_AG_ADDR);
static_assert(TT_DS41_L1_HEAD_LOGITS_ADDR + 2020u * 64u <= TT_DS41_L1_MOE_H_AG_ADDR + 0x20000u && TT_DS41_L1_HEAD_LOGITS_ADDR + 2020u * 64u <= TT_DS41_L1_ATT_HEADS_DBG_ADDR);
static_assert(TT_DS41_L1_ATT_TOPK_ADDR + 2112u <= TT_DS41_L1_MOE_PICKS_ADDR && TT_DS41_L1_MOE_PICKS_ADDR + 256u <= TT_DS41_L1_ATT_MISC_ADDR);
static_assert(TT_DS41_L1_MOE_H_AG_ADDR + 4u * 8192u <= TT_DS41_L1_ATT_HEADS_DBG_ADDR);
static_assert(TT_DS41_L1_ATT_PAIRS_AG_ADDR + 4u * 4096u <= TT_DS41_L1_ATT_ROOT_PARTS_ADDR);
static_assert(TT_BM_L1_P2P_RX_ADDR + 2u * TT_BM_P2P_BANK_BYTES <= TT_DS41_L1_ROOT_VEC_ADDR);
static_assert(TT_DS41_L1_ROOT_SCORES_ADDR + 0x10000u <= TT_DS41_L1_ROOT_SEL_ADDR);
static_assert(TT_DS41_L1_ATT_CMASK_ADDR >= TT_DS41_L1_ATT_KV_ADDR + 24576u && TT_DS41_L1_ATT_CMASK_ADDR + 8192u <= TT_DS41_L1_ATT_Q_ADDR);
static_assert(TT_DS41_L1_ROOT_STATE_ADDR + TT_DS41_CMP_STATE_BYTES <= TT_DS41_L1_ROOT_IXK_ADDR);
static_assert(TT_DS41_L1_ROOT_IXK_ADDR + 16u * 1024u <= TT_DS41_L1_ROOT_SCORES_ADDR);
static_assert(4u * 512u * 4u == TT_DS41_CMP_STATE_BYTES);
static_assert(TT_DS41_L1_LANE_P3_ADDR + 5120u <= TT_DS41_L1_LANE_SEQ_ADDR);
static_assert(TT_DS41_L1_ROOT_BITS_ADDR >= TT_DS41_L1_ROOT_END && TT_DS41_L1_ROOT_BITS_ADDR + 0x5000u <= TT_BM_L1_LEAD_GR_TMP_ADDR);
static_assert(TT_DS41_L1_PF_COLD_DONE_ADDR + 16u <= TT_DS41_L1_ROPE_ADDR && TT_DS41_L1_ROPE_ADDR + 768u <= TT_DS41_L1_ROOT_END);
static_assert(TT_DS41_L1_ROOT_END <= TT_BM_L1_LEAD_GR_TMP_ADDR);
static_assert(TT_DS41_L1_MHC_PSRC_ADDR + 128u <= TT_BM_L1_SUB_BUF_ADDR + 0x73000u);
static_assert(TT_DS41_L1_W_STAGE_ADDR + 2u * TT_DS41_W_SLOT_STRIDE == TT_DS41_L1_SCRATCH_ADDR);
static_assert(TT_DS41_L1_SCRATCH_ADDR + 0x50000u <= TT_DS41_L1_SCRATCH_END);
static_assert(8192u * 17u <= TT_DS41_W_SLOT_STRIDE && 5120u * 32u <= TT_DS41_W_SLOT_STRIDE);   // wo_b BFP8, router BF16

// Wave 2-1 / Phase S3 (ds41_verify.h): multi-row verify window (T <= 8) L1 map — strictly disjoint from decode & root maps.
// Persistent per-command descriptors inside TT_BM_L1_LAYERS_ADDR (24 KB, all cores; TT_DS41_FWD_DESC_BYTES = 2,816 B):
#define TT_DS41_L1_VER_VDESC_ADDR (TT_BM_L1_LAYERS_ADDR + 0x1000u)          // 256 B: Ds41VerifyDesc
#define TT_DS41_L1_VER_ROPE_ADDR (TT_BM_L1_LAYERS_ADDR + 0x1100u)           // 6,144 B: [8][3][64] F32 RoPE
// Helper private L1 above TT_DS41_L1_MHC_END (0x134000 .. 0x170000 = 240 KB free):
#define TT_DS41_L1_VER_H_ADDR 0x134000u                                     // 8,192 B: owner h[8][4][64] F32
#define TT_DS41_L1_VER_PRE_ADDR 0x136000u                                   // 256 B: owner pre[8][4] F32
#define TT_DS41_L1_VER_X_ADDR 0x136100u                                     // 2,048 B: owner x[8][64] F32
#define TT_DS41_L1_VER_XN_ADDR 0x136900u                                    // 1,024 B: owner xn[4 kt][8][16] BF16
#define TT_DS41_L1_VER_PART_ADDR 0x136D00u                                  // 1,024 B: owner part[8][32] F32
#define TT_DS41_L1_VER_XH_ADDR 0x137400u                                    // 36,864 B: M5 down slot 0 [144 kt][8][16] BF16
#define TT_DS41_L1_VER_END 0x140400u
// Phase S1/S3 helper private L1 (0x141000 .. 0x170000 = 188 KB free during decode/verify/dspark):
#define TT_DS41_L1_VER_Q_BUF_ADDR 0x141000u                                 // 4,096 B: helpers 0..31 [8][16][16] BF16 from wq_b
#define TT_DS41_L1_VER_ENG_KV_ADDR 0x141000u                                // 10,240 B: owners [8][5][64] F32 during Engram (disjoint from attn)
#define TT_DS41_L1_VER_V_CACHE_ADDR 0x144000u                               // 16,384 B: 4a helpers 2 x [32 kt][8][16] BF16 (n_tot <= 1024!)
#define TT_DS41_L1_VER_PV_OUT_ADDR 0x148000u                                // 32,768 B: 4c helpers 2 x [8][2 di][16][16] F32 (n_pv_blk <= 8!)
#define TT_DS41_L1_VER_XH1_ADDR 0x150000u                                   // 36,864 B: M5 down slot 1 [144 kt][8][16] BF16
#define TT_DS41_L1_VER_MHC_RX_ADDR 0x15A000u                                // 10,240 B: helpers 0..T-1 receive [80][128 B] mHC partials directly
#define TT_DS41_L1_VER_S1_END 0x15D000u
// Multicast regions at top of SUB_BUF (0x63000 .. 0x73000 = 64 KB, strictly outside 0x00000 .. 0x60000 work buffers):
#define TT_DS41_L1_VER_MHC_PARAMS_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x63000u)   // 1,024 B: [8] Ds41MhcParams
#define TT_DS41_L1_VER_MHC_PSRC_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x63400u)     // 1,024 B: root mcast source
#define TT_DS41_L1_VER_PICKS_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x63800u)        // 1,024 B: [8] Ds41MoePicks
#define TT_DS41_L1_VER_PICKS_SRC_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x63C00u)    // 1,024 B: root mcast source
#define TT_DS41_L1_VER_UNIQ_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x64000u)         // 1,536 B: unique res slots table (<=48 * 24 + 16 = 1,168 B)
#define TT_DS41_L1_VER_TOPK_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x64800u)         // 16,896 B: [8][2112 B] per-token shared topk
static_assert(TT_DS41_L1_VER_ROPE_ADDR + 8u * 768u <= TT_BM_L1_LAYERS_ADDR + 0x2A00u);
static_assert(TT_DS41_L1_VER_H_ADDR >= TT_DS41_L1_MHC_END && TT_DS41_L1_VER_END <= TT_DS41_L1_VER_Q_BUF_ADDR);
static_assert(TT_DS41_L1_VER_Q_BUF_ADDR + 8u * 512u <= TT_DS41_L1_VER_V_CACHE_ADDR);
static_assert(TT_DS41_L1_VER_ENG_KV_ADDR + 8u * 5u * 256u <= TT_DS41_L1_VER_V_CACHE_ADDR);
static_assert(TT_DS41_L1_VER_V_CACHE_ADDR + 16384u == TT_DS41_L1_VER_PV_OUT_ADDR);
static_assert(TT_DS41_L1_VER_PV_OUT_ADDR + 2u * 8u * 2048u <= TT_DS41_L1_VER_XH1_ADDR);
static_assert(TT_DS41_L1_VER_XH1_ADDR + 36864u <= TT_DS41_L1_VER_MHC_RX_ADDR);
static_assert(TT_DS41_L1_VER_MHC_RX_ADDR + 80u * 128u <= TT_DS41_L1_VER_S1_END && TT_DS41_L1_VER_S1_END <= TT_DS41_L1_SCRATCH_END);
static_assert(TT_DS41_L1_VER_TOPK_ADDR + 8u * 2112u <= TT_BM_L1_SUB_BUF_ADDR + 0x73000u);

// Wave 2-2 (ds41_dspark_fw.h): DSpark drafter L1 map (strictly disjoint from trunk decode & verify maps).
#define TT_DS41_L1_DSPARK_DESC_ADDR (TT_BM_L1_LAYERS_ADDR + 0x2A00u)        // 512 B: Ds41DsparkDesc
#define TT_DS41_L1_DSPARK_ROPE_ADDR (TT_BM_L1_LAYERS_ADDR + 0x2C00u)        // 2,048 B: [8][64] F32 plain RoPE
#define TT_DS41_L1_DSPARK_CURKV_ADDR TT_DS41_L1_VER_TOPK_ADDR               // 5,120 B: [5][512] BF16 current block KV (unused during DSpark)
#define TT_DS41_L1_DSPARK_MK_E_ADDR (TT_DS41_L1_VER_TOPK_ADDR + 0x1800u)    // 2,560 B: [5][256] BF16 Markov w1 rows (mcast)
static_assert(TT_DS41_L1_DSPARK_ROPE_ADDR + 8u * 256u <= TT_BM_L1_LAYERS_ADDR + 0x6000u);
static_assert(TT_DS41_L1_DSPARK_MK_E_ADDR + 5u * 512u <= TT_BM_L1_SUB_BUF_ADDR + 0x73000u);

// D5-0: the profile (docs/tt/deepseek-lab.md "D5-0"). cmd.flags TT_DS41_CMD_PROF on TT_DS41_OP_FORWARD / FORWARD_PF: every core zeroes
// its profile area at the command's start and the root adds the wall-clock cycles between its stage marks into (layer, stage) bins.
// The area is the trace ring's L1 (TT_BM_L1_TRACE_ADDR, free in this image unless TT_BM_FLAG_TRACE is set, which the host never sets
// with it). Root: a 64-byte header (u64 cycles at the command's start and end), then u64 bins [41][32] (rows 0..39 the layers, row 40
// before / after them). Helpers: u64 bins [16] (the prefill's cold tasks). Off, the marks cost one branch.
#define TT_DS41_CMD_PROF (1u << 16)
#define TT_DS41_L1_PROF_ADDR TT_BM_L1_TRACE_ADDR
#define TT_DS41_PROF_ROWS 41u
#define TT_DS41_PROF_OUTSIDE 40u
#define TT_DS41_PROF_STAGES 32u
#define TT_DS41_PROF_BINS_OFF 64u
#define TT_DS41_PROF_BYTES (TT_DS41_PROF_BINS_OFF + TT_DS41_PROF_ROWS * TT_DS41_PROF_STAGES * 8u)
#define TT_DS41_PROF_HBINS 16u
static_assert(TT_DS41_PROF_BYTES <= TT_BM_L1_TRACE_BYTES && TT_DS41_L1_SCRATCH_END <= TT_DS41_L1_PROF_ADDR);
static_assert(TT_DS41_PROF_ROWS == TT_DS41_LAYERS + 1u);

// Decode stages (TT_DS41_OP_FORWARD). A mark closes the interval since the root's previous mark.
enum Ds41ProfDecode : uint32_t {
    DS41_PD_START = 0,      // descriptors, RoPE rows, the embedding into the streams (row 40)
    DS41_PD_ENGRAM,         // layers 1 and 14
    DS41_PD_MHC_A,          // the previous sub-block's mHC post (owners), this one's owner load, misc and mHC pre
    DS41_PD_ATT_MISC,       // the attention misc block (read, patched, multicast)
    DS41_PD_A1,             // wq_a + wkv [+ compressor] [+ ix_proj], ETH gather
    DS41_PD_A2,             // root: norms, RoPE, the window row, the compressor, the selection when n <= 512
    DS41_PD_A3,             // wq_b
    DS41_PD_A3B_Q,          // the indexer's q (ix_wq_b), ETH gather (scoring layers)
    DS41_PD_A3B_SCORE,      // helpers score their quarter's rows into DRAM
    DS41_PD_A3B_CAND,       // root: layer 20's candidate blocks (past 16,384 rows)
    DS41_PD_A3B_RADIX,      // root: its quarter's radix top-512
    DS41_PD_A3B_AG,         // the 4 lists all-gathered
    DS41_PD_A3B_MERGE,      // root: the merge of the 4 x 512 pairs and the ascending rows, multicast
    DS41_PD_A4,             // helpers: the online partials over window + selected rows
    DS41_PD_A5,             // mergers: the 16 heads
    DS41_PD_A6,             // wo_a, ETH gather
    DS41_PD_A78,            // BF16 repack + wo_b, ETH gather
    DS41_PD_MHC_F,          // the attention's mHC post, the MoE's owner load, misc and mHC pre
    DS41_PD_MOE_MISC,       // the MoE misc block
    DS41_PD_M1,             // router + shared w1 / w3 (helpers)
    DS41_PD_M2,             // root: routing, slots, the lane record
    DS41_PD_M3,             // the resident picks' w1 / w3
    DS41_PD_M4_SWIGLU,      // root: SwiGLU of the picks and the shared expert
    DS41_PD_M4_AG,          // h all-gathered
    DS41_PD_M5,             // the down strips (helpers)
    DS41_PD_M5_LANE,        // root: waiting for the CPU lane's partial
    DS41_PD_M5_AG,          // the lane's slice added, y all-gathered
    DS41_PD_DUMP,           // the state dump (TT_DS41_FWD_DUMP)
    DS41_PD_HEAD,           // the final collapse, the head and the token (row 40)
    DS41_PD_N
};
static_assert(DS41_PD_N <= TT_DS41_PROF_STAGES);

// Prefill stages (TT_DS41_OP_FORWARD_PF), per chunk.
enum Ds41ProfPrefill : uint32_t {
    DS41_PP_START = 0,      // descriptors, the chunk's state init (row 40)
    DS41_PP_ENGRAM,
    DS41_PP_MHC_PRE_A,
    DS41_PP_ATT_MISC,
    DS41_PP_ATT_KV,         // wa (+ compressor, ix_proj) and the per-token KV step
    DS41_PP_ATT_SEL,        // the indexer: scoring, top-512 per query, candidate blocks
    DS41_PP_ATT_CORE,       // wq_b and the masked attention tasks
    DS41_PP_ATT_OUT,        // wo_a, BF16 repack, wo_b
    DS41_PP_MHC_POST_A,
    DS41_PP_MHC_PRE_F,
    DS41_PP_MOE_MISC,
    DS41_PP_MOE_A,          // router + shared w1 / w3 over the chunk
    DS41_PP_MOE_B,          // per token: routing, the resident picks' w1 / w3, SwiGLU
    DS41_PP_MOE_B2,         // the cold experts' w1 / w3 (IQ strips from the pinned arena)
    DS41_PP_MOE_C,          // h gathered
    DS41_PP_MOE_D2,         // the cold experts' w2
    DS41_PP_MOE_D,          // per token: the resident and shared down strips
    DS41_PP_MOE_E,          // y gathered
    DS41_PP_MHC_POST_F,
    DS41_PP_DUMP,
    DS41_PP_N
};
static_assert(DS41_PP_N <= TT_DS41_PROF_STAGES);

// Helper bins (prefill, chip 0's helpers read by the host): the cold tasks. Cycles unless "count".
enum Ds41ProfHelper : uint32_t {
    DS41_PH_B2_TASKS = 0,   // count
    DS41_PH_B2_XLOAD,       // the picks' token rows into the tile layout
    DS41_PH_B2_PULL,        // the strips' IQ codes over PCIe (read + wait)
    DS41_PH_B2_DECODE,      // IQ -> F32 -> BF16 strip
    DS41_PH_B2_FPU,         // wait, setup, the strip matvec over the batch, its copy out
    DS41_PH_B2_TAIL,        // pick records, SwiGLU, the h rows written
    DS41_PH_D2_TASKS,
    DS41_PH_D2_XLOAD,
    DS41_PH_D2_PULL,
    DS41_PH_D2_DECODE,
    DS41_PH_D2_FPU,
    DS41_PH_D2_TAIL,
    DS41_PH_LIST,           // the per-expert (token, pick) lists
    DS41_PH_N
};
static_assert(DS41_PH_N <= TT_DS41_PROF_HBINS);

#define TT_DS41_OP_ILP_TEST 0x4Cu                     // D5-0 (test image): cycles per multiply-add with 1, 2, 4, 8 independent chains
#define TT_DS41_OP_SFPU_IQ_TEST 0x4Eu                 // Phase S2-Fast (test image): 32-lane SFPU Fast-SIQ unpack + BF16 FPU gate
