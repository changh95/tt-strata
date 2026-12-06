// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "gguf.h"

#include <cstddef>
#include <cstdint>

constexpr uint32_t tensor_f32 = 0;
constexpr uint32_t tensor_q8_0 = 8;
constexpr uint32_t tensor_mxfp4 = 39;

// GGUF matrices are stored row by row. shape[0] is the number of inputs and
// shape[1] is the number of outputs.
size_t tensor_row_bytes(const GgufTensor &tensor);
size_t tensor_bytes(const GgufTensor &tensor);

float fp16_to_fp32(uint16_t half);
float mxfp4_scale(uint8_t exponent);

void load_token_embedding_q8_0(const GgufTensor &tensor, size_t row, float *output);
void matvec_add_f32(const GgufTensor &matrix, const GgufTensor &bias, const float *input, float *output);
void matvec_q8_0(const GgufTensor &matrix, const float *input, float *output);
void matvec_add_q8_0(const GgufTensor &matrix, const GgufTensor &bias, const float *input, float *output);
void matmul_add_f32(const GgufTensor &matrix, const GgufTensor &bias, const float *input, size_t token_count,
                    float *output, float *workspace, float *transposed_input);
void matmul_add_q8_0(const GgufTensor &matrix, const GgufTensor &bias, const float *input, size_t token_count,
                     float *output, float *workspace, float *transposed_input);
void rms_norm(const float *input, const GgufTensor &weights, float epsilon, float *output);
