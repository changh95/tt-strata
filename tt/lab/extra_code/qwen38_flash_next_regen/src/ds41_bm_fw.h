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

// Helpers' private map (never multicast; leads keep batch_mtp's lead map).
#define TT_DS41_L1_W_STAGE_ADDR 0x0CD000u             // 320 KB: 2 x 160 KB double-buffered weight staging
#define TT_DS41_W_SLOT_STRIDE 0x028000u               // 160 KB a slot: a BFP8 strip up to K = 9,637, BF16 up to K = 5,120
#define TT_DS41_L1_SCRATCH_ADDR 0x11D000u             // 332 KB: private compute scratch (matvec outputs, SFPU work)
#define TT_DS41_L1_SCRATCH_END TT_BM_L1_TRACE_ADDR

static_assert(TT_DS41_L1_W_STAGE_ADDR == TT_BM_L1_W_STAGE_ADDR);
static_assert(TT_DS41_L1_W_STAGE_ADDR + 2u * TT_DS41_W_SLOT_STRIDE == TT_DS41_L1_SCRATCH_ADDR);
static_assert(TT_DS41_L1_SCRATCH_ADDR + 0x50000u <= TT_DS41_L1_SCRATCH_END);
static_assert(8192u * 17u <= TT_DS41_W_SLOT_STRIDE && 5120u * 32u <= TT_DS41_W_SLOT_STRIDE);   // wo_b BFP8, router BF16
