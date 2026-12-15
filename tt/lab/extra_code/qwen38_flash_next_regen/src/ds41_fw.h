// tt-strata Q-D D3: DeepSeek-V4.1-Flash-1017 model constants for the DeepSeek engine's firmware and host code (the `ds41_*` sources;
// docs/tt/deepseek-lab.md "D3-0"). Geometry from the 2.00 pack's metadata (tt/ref/ds_ref.py DsConfig, checked against config.json).
// Tensor parallel over TT_DS41_CHIPS chips: per-chip counts below are the slices each chip computes.
#pragma once

#include <stdint.h>

#define TT_DS41_CHIPS 4u
#define TT_DS41_DIM 5120u                 // hidden
#define TT_DS41_LAYERS 40u
#define TT_DS41_VOCAB 129280u
#define TT_DS41_HC 4u                     // mHC streams
#define TT_DS41_HC_MIX 24u                // (2 + hc) * hc mixes from hc_fn [24, hc * dim]
#define TT_DS41_HC_ITERS 20u              // Sinkhorn iterations
#define TT_DS41_HEADS 64u
#define TT_DS41_HEAD_DIM 512u             // the MQA latent (K = V)
#define TT_DS41_ROPE_DIM 64u              // RoPE on the last 64 values, adjacent pairs
#define TT_DS41_Q_LORA 1280u
#define TT_DS41_O_GROUPS 8u
#define TT_DS41_O_LORA 1024u
#define TT_DS41_WINDOW 128u
#define TT_DS41_INDEX_HEADS 32u
#define TT_DS41_INDEX_DIM 128u
#define TT_DS41_INDEX_TOPK 512u
#define TT_DS41_EXPERTS 384u
#define TT_DS41_TOP_K 6u
#define TT_DS41_MOE_INTER 2304u           // routed and shared expert intermediate
#define TT_DS41_ENGRAM_ROWS 24u           // gathered rows a token a layer (2-, 3-, 4-grams x 8 heads)
#define TT_DS41_ENGRAM_DIM 256u
#define TT_DS41_ENGRAM_IN (TT_DS41_ENGRAM_ROWS * TT_DS41_ENGRAM_DIM)     // 6,144: engram wkv input
#define TT_DS41_ENGRAM_OUT ((TT_DS41_HC + 1u) * TT_DS41_DIM)             // 25,600: engram wkv output

// Per chip (TP4).
#define TT_DS41_HEADS_CHIP (TT_DS41_HEADS / TT_DS41_CHIPS)                // 16 heads: wq_b rows 8,192, wo_a groups 2
#define TT_DS41_O_GROUPS_CHIP (TT_DS41_O_GROUPS / TT_DS41_CHIPS)          // 2
#define TT_DS41_DIM_CHIP (TT_DS41_DIM / TT_DS41_CHIPS)                    // 1,280: wo_b / down / MoE output rows
#define TT_DS41_INTER_CHIP (TT_DS41_MOE_INTER / TT_DS41_CHIPS)            // 576: w1 / w3 rows of every expert
#define TT_DS41_Q_LORA_CHIP (TT_DS41_Q_LORA / TT_DS41_CHIPS)              // 320: wq_a rows
#define TT_DS41_KV_CHIP (TT_DS41_HEAD_DIM / TT_DS41_CHIPS)                // 128: wkv rows
#define TT_DS41_VOCAB_CHIP (TT_DS41_VOCAB / TT_DS41_CHIPS)                // 32,320: head rows (2,020 strips)
#define TT_DS41_ENGRAM_OUT_CHIP (TT_DS41_ENGRAM_OUT / TT_DS41_CHIPS)      // 6,400

static_assert(TT_DS41_HEADS % TT_DS41_CHIPS == 0u && TT_DS41_O_GROUPS % TT_DS41_CHIPS == 0u);
static_assert(TT_DS41_HEADS_CHIP * TT_DS41_O_GROUPS == TT_DS41_HEADS * TT_DS41_O_GROUPS_CHIP);  // groups stay on one chip
static_assert(TT_DS41_DIM_CHIP % 16u == 0u && TT_DS41_INTER_CHIP % 16u == 0u && TT_DS41_Q_LORA_CHIP % 16u == 0u);
static_assert(TT_DS41_KV_CHIP % 16u == 0u && TT_DS41_VOCAB_CHIP % 16u == 0u && TT_DS41_ENGRAM_OUT_CHIP % 16u == 0u);
