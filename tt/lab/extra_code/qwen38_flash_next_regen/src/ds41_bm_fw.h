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
#define TT_DS41_L1_ATT_ROOT_PARTS_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x10000u)  // root: 112 helpers' partials (236,544 B)
#define TT_DS41_L1_ATT_HEADS_DBG_ADDR (TT_BM_L1_SUB_BUF_ADDR + 0x4C000u)   // root (test op): the 16 heads' outputs, BF16 [8192]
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
#define TT_DS41_L1_ROPE_ADDR 0x13C500u               // root: this token's cos / sin: plain at pos, YaRN at pos, YaRN at pos - 1 (3 x 256 B)
#define TT_DS41_L1_ROOT_END 0x13C800u
#define TT_DS41_MAX_CMP_ROWS 163839u                  // compressed rows a selection handles (the ascending-rows bitmap)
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
static_assert((TT_DS41_MAX_CMP_ROWS / 32u + 1u) * 4u <= 0x5000u);
static_assert(TT_DS41_L1_LANE_SEQ_ADDR + 64u <= TT_DS41_L1_ROPE_ADDR && TT_DS41_L1_ROPE_ADDR + 768u <= TT_DS41_L1_ROOT_END);
static_assert(TT_DS41_L1_ROOT_END <= TT_BM_L1_LEAD_GR_TMP_ADDR);
static_assert(TT_DS41_L1_MHC_PSRC_ADDR + 128u <= TT_BM_L1_SUB_BUF_ADDR + 0x73000u);
static_assert(TT_DS41_L1_W_STAGE_ADDR + 2u * TT_DS41_W_SLOT_STRIDE == TT_DS41_L1_SCRATCH_ADDR);
static_assert(TT_DS41_L1_SCRATCH_ADDR + 0x50000u <= TT_DS41_L1_SCRATCH_END);
static_assert(8192u * 17u <= TT_DS41_W_SLOT_STRIDE && 5120u * 32u <= TT_DS41_W_SLOT_STRIDE);   // wo_b BFP8, router BF16
