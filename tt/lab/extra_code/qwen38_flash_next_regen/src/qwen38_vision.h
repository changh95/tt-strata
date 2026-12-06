// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// 480-Core TP4 Vision Tower for Qwen3.8-Flash-Next (`vision-bfp8.ttq`, 27 ViT layers + 2x2 Merger):
// - Shards all 27 ViT layers + patch_embed + merger across all 4 chips (~120 MB/chip, zero text decode overhead!).
// - Runs every linear projection on all 480 Tensix FPUs via `TT_Q38_OP_MATVEC_TEST` (8 patches/batch).
// - Includes exact 2D Vision RoPE, bilinear 48x48 pos_embed interpolation, 3D M-RoPE position ID generator,
//   SHA-256 visual feature cache, and FP32 reference verifier (PCC >= 0.998 gate).
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "qwen38_runtime.h"
#include "requant.h"

namespace q38vis {

constexpr uint32_t kVisDepth = 27u;
constexpr uint32_t kVisDim = 1152u;
constexpr uint32_t kVisHeads = 16u;
constexpr uint32_t kVisHeadDim = 72u; // 1152 / 16
constexpr uint32_t kVisInter = 4304u;
constexpr uint32_t kVisPatch = 16u;
constexpr uint32_t kVisTempPatch = 2u;
constexpr uint32_t kVisMerge = 2u;
constexpr uint32_t kVisPatchIn = 3u * kVisTempPatch * kVisPatch * kVisPatch; // 1536
constexpr uint32_t kVisPosGrid = 48u;                                        // 48 * 48 = 2304
constexpr uint32_t kVisOutDim = TT_Q38_DIM;                                  // 2560

struct VisLayerWeights {
    Qwen38MatDesc qkv_w;  // [3456, 1152] sharded across 4 chips -> 54 strips/chip
    Qwen38MatDesc proj_w; // [1152, 1152] sharded -> 18 strips/chip
    Qwen38MatDesc fc1_w;  // [4304, 1152] sharded -> 68 strips/chip (last padded)
    Qwen38MatDesc fc2_w;  // [1152, 4304] sharded -> 18 strips/chip
    std::vector<float> norm1_w, norm1_b;
    std::vector<float> norm2_w, norm2_b;
    std::vector<float> qkv_b, proj_b, fc1_b, fc2_b;
    uint32_t fc1_pad_rows = 0u;
};

struct VisionTower {
    bool loaded = false;
    Qwen38MatDesc patch_w{};
    std::vector<float> patch_b;
    std::vector<float> pos_embed; // [2304, 1152] FP32
    std::vector<VisLayerWeights> blocks;
    std::vector<float> merger_norm_w, merger_norm_b;
    Qwen38MatDesc merger_fc1_w{};
    Qwen38MatDesc merger_fc2_w{};
    std::vector<float> merger_fc1_b, merger_fc2_b;

    // SHA-256/FNV-1a visual feature cache: key -> [num_merged * 2560] BF16 embeddings!
    std::unordered_map<std::string, std::vector<uint16_t>> feature_cache;

    void load(q38rt::Qwen38Runtime &rt, const std::string &vision_ttq_path);

    // Run 480-core Tensix linear: Y[N_toks, out_dim] = X[N_toks, in_dim] @ W^T + bias.
    void run_linear_480c(q38rt::Qwen38Runtime &rt, const Qwen38MatDesc &w, const std::vector<float> &bias,
                         const float *x_f32, uint32_t n_toks, uint32_t in_dim, uint32_t out_dim,
                         float *y_f32) const;

    // Encode preprocessed patches [T * H * W, 1536] FP32 -> merged visual embeddings [(T * H/2 * W/2), 2560] BF16!
    void encode_patches(q38rt::Qwen38Runtime &rt, const float *patches_f32, uint32_t grid_t, uint32_t grid_h,
                        uint32_t grid_w, std::vector<uint16_t> &out_bf16, std::vector<float> *out_f32 = nullptr);
};

// Exact FP32 host reference of the entire 27-layer ViT + 2x2 merger from `vision-bfp8.ttq` (for PCC >= 0.998 gate!).
void vision_forward_ref_fp32(const TtqFile &ttq, const float *patches_f32, uint32_t grid_t, uint32_t grid_h,
                             uint32_t grid_w, std::vector<float> &out_f32);

// Compute Pearson Correlation Coefficient (PCC) between two FP32 vectors.
double compute_pcc(const float *a, const float *b, size_t n);

// Standalone CLI verification entry point (`tt-lab qwen38-vision-check`).
bool run_qwen38_vision_check(TtFirmwareBackend backend, const char *sim_path, const char *model_dir);

} // namespace q38vis
